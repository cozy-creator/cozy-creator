//! Weightless composable prompt-enhancer package (`_/prompt-enhancer/enhance`, `cl-1496`, `cl-1851`).
//!
//! Runs with **0 GPU lease** (`accelerator: false`, `slots: []`) on CPU:
//! 1. Builds Stage 1 [`PromptBundle`] (semantic `available_assets`, `locked_params`,
//!    `inferable_params`, `ref_limits`, `prompt_form`) without premature raw slot baking.
//! 2. Caps attached reference images at `1024 px` long edge via `strassen-media` and anchors them
//!    1:1 inline via `<__media__>` beside each semantic asset entry.
//! 3. Resolves the target model's `PROMPT_GUIDE.md` (or caller-supplied `guide` /
//!    [`DEFAULT_FALLBACK_GUIDE`]) or official native rewriter config (`mode == "official"`).
//! 4. Invokes `_/qwen4/ask` with byte-level `Grammar::JsonSchema` constrained decoding for
//!    `InvocationPlan ({ references, params, prompt })` in causal key order (or `_/qwen3.5/ask`
//!    for official native upsamplers) via a standard Engine child call (`req.spawn(...)`).
//! 5. Validates structural `PromptForm` validity, reference allowlist & modality limits, and
//!    protective invariants (empty/truncated output, unclosed `<think>`, leaked CoT/tool-calls,
//!    chatbot chatter) — NEVER scraping prose for raw media labels (`cl-1851`).
//! 6. Returns `{ prompt, references, params, rewriter, checkpoint, rewriter_label }`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod divide;
pub mod image_cap;
pub mod official;
pub mod schema;
mod size;
mod workflow;
pub mod validate;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use api::canonical_prompt::{CanonicalMedia, CanonicalPrompt, contains_media_label};
use api::invocation_plan::{
    AssetRole, AvailableAsset, InvocationPlan, PromptBody, PromptBundle, RefLimits, SelectedRef,
    edit_mode_requires_reference, effective_min_references, expand_semantic_tags,
    missing_selected_tags, resolve_plan_references,
};
use api::param_inference::{
    InferableParamSpec, extract_json_object_lenient, sanitize_param_value, strip_markdown_fence,
};
use cozy_model_catalog::models::{minimax_h3::subjects, prompt_enhancer, qwen3_5, qwen4};
use cozy_plugin_spec::{NativeOutputUnwrapSpec, PromptForm, PromptFormKind, StagedInputs, h3_sections, ph3_upsampler};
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
    format_official_prompts, resolve_form, resolve_guide, resolve_official_plan, split_target_model,
    unwrap_native_output, unwrap_native_output_structured,
};
pub use schema::build_invocation_plan_schema;
pub use workflow::WorkflowRead;
pub use validate::{
    ValidationError, holds_notes, read_rewrite, validate_enhanced_output, validate_prompt_body,
    validate_prompt_text, validate_semantic_tags_and_slots,
};

/// Typed output returned by `_/prompt-enhancer/enhance`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnhanceOutput {
    pub prompt: String,
    pub rewriter: String,
    pub checkpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Vec<SelectedRef>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    /// What the words were taken for, where they left it open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<WorkflowRead>,
    /// Why there are no words of Qwen4's: `prompt` is the person's then. It's no failure only where `workflow` was chosen, which holds all the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unwritten: Option<String>,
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
                { "name": "references", "schema": Option::<Vec<Value>>::wire_schema_json() },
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
                { "name": "workflow", "schema": Option::<Value>::wire_schema_json() },
                { "name": "unwritten", "schema": Option::<String>::wire_schema_json() },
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

/// Top-level director-intent, reference-judgement, semantic-tag, and Preserve-vs-Concretize
/// contract prepended ahead of every model's `PROMPT_GUIDE.md` (`cl-1851`).
const DIRECTOR_PREAMBLE: &str = "\
## Top-Level Director Contract
1. **Follow user instructions as director commands:** Read `human_prompt` as instructions addressed directly to you — NOT raw text to echo verbatim into the generative model. Actively execute every reference, compositional, styling, and parameter instruction inside the JSON object (`references`, `params`, `prompt`) and NEVER leak meta-instructions (such as \"you should design them to be unique\", \"make it 16:9\", or \"skip her face sheet\") into `prompt`.
2. **Causal JSON key order:** Emit keys in exact order: `\"references\"`, then `\"params\"`, then `\"prompt\"`.
3. **Reference judgement (zero forced inclusion):** In `\"references\"`, select ANY subset (down to `[]`) of `available_asset_ids` you judge genuinely helpful for the target model, and omit unhelpful or redundant ones (for example, omit `<char.face>` on a strict rear view, distant silhouette, or opaque full-helmet shot, and obey any target-model per-character image cap such as Qwen-Image 2.1's strict 1-image-per-character rule). Always include any IDs listed in `locked_references`.
4. **Semantic tags inside `prompt`:** Refer to selected assets ONLY via their semantic `<id>` or `<group>` tags (e.g. `<ashlyn>`, `<ashlyn.body>`, `<ashlyn.face>`, `<beach_photo>`). Never invent raw slot numbers (`image 1`, `<Picture 1>`, `<image1>`) — the deterministic runtime binder renders the target model's exact native labels from your semantic tags.
5. **Preserve vs. Concretize:**
   - **Edit preservation (`role: \"edit\"` present):** Never invent unrequested changes to untouched areas, props, backgrounds, or text of the edited image.
   - **Creative concretization:** Whenever the user explicitly asks for creative variety, multiple distinct subjects, or open-ended design (e.g. \"give each artisan a distinct patterned apron\", \"three ceramicists in unique studio outfits\"), NEVER echo abstract meta-phrases like \"unique aprons\" or \"designed to be unique\" into `prompt`. Instead, concretely invent and enumerate every individual subject left-to-right with vivid, distinct, specific visual details (exact garment cuts, colors, fabrics, patterns, accessories, hairstyles, poses, and expressions).";

/// Prepared staged image paths extracted once at prepare/resolve time.
#[derive(Clone, Debug, Default)]
struct PreparedEnhance {
    /// Ordered `(digest, local_path)` pairs from explicit `input.images`, `input.available_assets`,
    /// and legacy `input.media`.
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

fn parse_available_assets(raw_assets: &[Value]) -> Vec<AvailableAsset> {
    raw_assets
        .iter()
        .filter_map(|item| {
            item.is_object()
                .then(|| serde_json::from_value::<AvailableAsset>(item.clone()).ok())
                .flatten()
        })
        .filter(|asset| !asset.id.trim().is_empty())
        .collect()
}

fn media_to_available_assets(
    media: &[CanonicalMedia],
    lock_all_selectable: bool,
) -> (Vec<AvailableAsset>, HashMap<String, String>) {
    let mut legacy_labels = HashMap::new();
    let assets = media
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let trimmed_label = m.label.trim();
            let id = if !trimmed_label.is_empty() {
                trimmed_label
                    .strip_prefix('<')
                    .and_then(|s| s.strip_suffix('>'))
                    .unwrap_or(trimmed_label)
                    .trim()
                    .to_owned()
            } else {
                format!("{}_{}", m.kind.to_ascii_lowercase(), idx + 1)
            };
            let role = AssetRole::from_str_lenient(&m.role);
            let slot_only = trimmed_label.is_empty()
                && matches!(
                    role,
                    AssetRole::Edit
                        | AssetRole::FirstFrame
                        | AssetRole::LastFrame
                        | AssetRole::Keyframe
                );
            let locked_edit = role == AssetRole::Edit && !slot_only;
            let locked_include = locked_edit || (lock_all_selectable && !slot_only);
            if !slot_only && !trimmed_label.is_empty() {
                legacy_labels.insert(id.clone(), trimmed_label.to_owned());
            }
            AvailableAsset {
                id,
                group: None,
                kind: m.kind.clone(),
                role,
                asset: m.asset.clone(),
                description: m.description.clone(),
                mentioned: true,
                locked_edit,
                locked_include,
                slot_only,
                asset_type: None,
                metadata: Map::new(),
                raw_ref: None,
            }
        })
        .collect();
    (assets, legacy_labels)
}

fn raw_image_digests_from_input(input: &prompt_enhancer::EnhanceInput) -> Vec<String> {
    input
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
        .collect()
}

fn collect_ordered_image_digests(input: &prompt_enhancer::EnhanceInput, media: &[CanonicalMedia]) -> Vec<String> {
    if !input.images.is_empty() {
        return raw_image_digests_from_input(input);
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
        for asset in parse_available_assets(&input.available_assets) {
            if !asset.kind.eq_ignore_ascii_case("image") || asset.asset.is_empty() {
                continue;
            }
            if staged_paths.iter().any(|(d, _)| d == &asset.asset) {
                continue;
            }
            if let Some(resolved) = staged.get(&asset.asset)
                && let Some(path) = resolved.path()
            {
                staged_paths.push((asset.asset, path.to_path_buf()));
            }
        }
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

fn cap_one_image(
    req: &mut Request<'_>,
    digest: String,
    index_1based: usize,
    has_spool: bool,
    prepared: Option<&PreparedEnhance>,
    host_staged: Option<&StagedInputs>,
    saved_files: &mut Vec<SavedChildFile>,
) -> (String, Option<(u32, u32)>) {
    if has_spool
        && let Some(path) = lookup_staged_path(&digest, prepared, host_staged)
    {
        match cap_image_for_child(req, &path, &digest, ENHANCE_IMAGE_MAX_EDGE) {
            Ok(capped) => {
                if let Some(saved) = capped.saved {
                    saved_files.push(saved);
                }
                return (capped.digest, Some(capped.original_dims));
            }
            Err(_) => {
                req.warn(
                    "images",
                    format!(
                        "picture {index_1based} couldn't be made smaller beforehand, so the language model's run does it"
                    ),
                );
            }
        }
    }
    (digest, None)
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

fn is_grammar_truncation_error(err: &AuthorError) -> bool {
    let text = err.to_string().to_ascii_lowercase();
    text.contains("ended partway")
        || text.contains("reached its `max_tokens`")
        || (text.contains("grammar::jsonschema") && text.contains("not valid complete json"))
}

fn parse_inferable_params(raw: &[Value]) -> Vec<InferableParamSpec> {
    raw.iter()
        .filter_map(|v| serde_json::from_value::<InferableParamSpec>(v.clone()).ok())
        .filter(|spec| !spec.name.trim().is_empty() && !spec.ty.trim().is_empty())
        .collect()
}

fn parse_locked_params(raw: Option<&Value>) -> BTreeMap<String, Value> {
    raw.and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter(|(k, v)| !k.trim().is_empty() && !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn parse_ref_limits(raw: Option<&Value>) -> Option<RefLimits> {
    raw.filter(|v| v.is_object())
        .and_then(|v| serde_json::from_value::<RefLimits>(v.clone()).ok())
}

/// Refuses a prompt that holds what was chosen of `settings` before, or an object of prompt and settings: they're no words for the model
/// (cl-1844).
fn words_alone(prompt: &str, settings: &[InferableParamSpec]) -> std::result::Result<(), Unused> {
    if settings.is_empty() {
        return Ok(());
    }
    if official::holds_json_envelope(prompt, &["prompt", "params"]) {
        return Err("it's an object, where only the prompt's own text was asked for".into());
    }
    let named = |line: &str| {
        let (name, _) = line.split_once([':', '='])?;
        let name = name.trim_matches(|c: char| c.is_whitespace() || "`*\"'-".contains(c));
        settings.iter().find(|spec| spec.name == name || (spec.name == "edit" && name == "edit_mode"))
    };
    match prompt.lines().find_map(named) {
        Some(spec) => Err(format!("it has a line with the setting {}, which isn't part of the prompt", spec.name).as_str().into()),
        None => Ok(()),
    }
}

/// The question for the settings alone, asked before the plan. In one JSON object with the prompt, Qwen4 wrote them into its text and left
/// out the parts after them in half of the edits (cl-1844).
fn ask_for_settings(system: &str, specs: &[InferableParamSpec]) -> String {
    let mut out = format!(
        "{}\n\n## This time: the settings alone\n\
         Don't choose references and don't write the prompt yet. Read the request as the guide above says and choose its unset settings. Answer with ONLY one JSON object of settings, no fences and no commentary, as `{{\"name\": value}}`:\n\
         - Name a setting only where the user's words, or the guide's rule for it, call for a value; leave the others out (`{{}}` if none).\n\
         - Use exact valid values matching each setting's type, choices or bounds.\n\nSettings:\n",
        system.trim_end()
    );
    for spec in specs {
        out.push_str(&spec.format_prompt_line());
        out.push('\n');
    }
    out
}

/// The settings that `raw` names, those that may be chosen and fit. None: it isn't an object of settings.
fn chosen_settings(raw: &str, specs: &[InferableParamSpec]) -> Option<BTreeMap<String, Value>> {
    let cleaned = api::think::strip_think_blocks(raw);
    let text = strip_markdown_fence(&cleaned);
    let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
    let said = match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(said)) => said,
        _ => api::param_inference::extract_last_json_object_with_any_key(text, &names)?,
    };
    Some(specs.iter().filter_map(|spec| Some((spec.name.clone(), sanitize_param_value(said.get(&spec.name)?, spec)?))).collect())
}

/// `bundle` with each setting as it will be made: `chosen`, else its tool's own. Nothing is left to choose in it, and what the kind of edit
/// needs is asked of the references.
fn with_settings(mut bundle: PromptBundle, chosen: &BTreeMap<String, Value>) -> PromptBundle {
    for spec in std::mem::take(&mut bundle.inferable_params) {
        let Some(value) = chosen.get(&spec.name).or(spec.default.as_ref()) else { continue };
        let text = || value.as_str().map(str::to_owned);
        match spec.name.as_str() {
            "duration_s" | "duration" => bundle.duration_s = value.as_f64(),
            "generate_audio" => bundle.generate_audio = value.as_bool(),
            "hear_source_audio" => bundle.hear_source_audio = value.as_bool(),
            "edit" => bundle.edit_mode = text(),
            "aspect_ratio" => bundle.aspect_ratio = text(),
            _ => {}
        }
        bundle.locked_params.insert(spec.name, value.clone());
    }
    if let Some(min) = effective_min_references(&bundle, chosen) {
        bundle.ref_limits.get_or_insert_with(RefLimits::default).min_total = Some(min);
    }
    bundle.lock_required_single_reference();
    bundle
}

/// Assemble the Qwen-4 system prompt: concise director preamble + model's `PROMPT_GUIDE.md`. Does NOT duplicate the raw JSON Schema
/// (because `strassen_model::llm_entrypoint` already appends the schema automatically when `schema` is set).
fn build_qwen4_system_prompt(guide: &str) -> String {
    format!("{DIRECTOR_PREAMBLE}\n\n{}", guide.trim())
}

/// Build the Qwen-4 user turn with explicit 1:1 inline `<__media__>` vision anchoring ahead of the
/// semantic request JSON (never leaking raw `sha256:` hashes or unanchored prefix image dumps).
fn build_qwen4_user_prompt(
    bundle: &PromptBundle,
    attached_image_indices: &HashSet<usize>,
) -> String {
    let mut out = String::new();
    if !bundle.available_assets.is_empty() {
        out.push_str("Available assets:\n");
        for (idx, asset) in bundle.available_assets.iter().enumerate() {
            let mut tags: Vec<String> = Vec::new();
            if let Some(group) = &asset.group {
                let safe_group = group.replace("<__media__>", "");
                tags.push(format!("group: {}", safe_group.trim()));
            }
            if !asset.kind.eq_ignore_ascii_case("image") {
                let safe_kind = asset.kind.replace("<__media__>", "");
                tags.push(format!("kind: {}", safe_kind.trim()));
            }
            tags.push(format!("role: {}", asset.role.as_str()));
            if asset.locked_edit {
                tags.push("locked_edit: true".to_owned());
            } else if asset.locked_include {
                tags.push("locked_include: true".to_owned());
            }
            if asset.slot_only {
                tags.push("context_only: true".to_owned());
            } else if !asset.mentioned {
                tags.push("mentioned: false".to_owned());
            }
            let safe_id = asset.id.replace("<__media__>", "");
            // In angle brackets stands only what the prompt may cite: Qwen4 cites what it sees that way (cl-1851).
            let name = match asset.is_selectable_reference() {
                true => format!("<{}>", safe_id.trim()),
                false => safe_id.trim().to_owned(),
            };
            out.push_str(&format!("- {name} ({})", tags.join(", ")));
            if attached_image_indices.contains(&idx) {
                out.push_str(": <__media__>");
            }
            if let Some(desc) = asset
                .description
                .as_deref()
                .map(str::trim)
                .filter(|d| !d.is_empty())
            {
                let safe_desc = desc.replace("<__media__>", "");
                out.push_str(" — ");
                out.push_str(safe_desc.trim());
            }
            out.push('\n');
        }
        out.push('\n');
    }

    let selectable_ids = bundle.selectable_asset_ids();
    let locked_refs: Vec<&str> = bundle
        .available_assets
        .iter()
        .filter(|a| a.is_selectable_reference() && (a.locked_edit || a.locked_include))
        .map(|a| a.id.as_str())
        .collect();

    let mut req_obj = Map::new();
    req_obj.insert("human_prompt".into(), Value::String(bundle.human_prompt.clone()));
    if !bundle.target_model.trim().is_empty() {
        req_obj.insert("target_model".into(), Value::String(bundle.target_model.clone()));
    }
    req_obj.insert(
        "prompt_form".into(),
        Value::String(bundle.prompt_form.as_str().to_owned()),
    );
    if !selectable_ids.is_empty() {
        req_obj.insert("available_asset_ids".into(), json!(selectable_ids));
    }
    if !locked_refs.is_empty() {
        req_obj.insert("locked_references".into(), json!(locked_refs));
    }
    if let Some(limits) = &bundle.ref_limits {
        req_obj.insert("ref_limits".into(), json!(limits));
    }
    if !bundle.locked_params.is_empty() {
        req_obj.insert("locked_params".into(), json!(bundle.locked_params));
    }
    if let Some(ar) = &bundle.aspect_ratio {
        req_obj.insert("aspect_ratio".into(), json!(ar));
    }
    if let Some(neg) = &bundle.negative_prompt {
        req_obj.insert("negative_prompt".into(), json!(neg));
    }
    if let Some(edit_mode) = &bundle.edit_mode {
        req_obj.insert("edit_mode".into(), json!(edit_mode));
    }
    if let Some(duration_s) = bundle.duration_s {
        req_obj.insert("duration_s".into(), json!(duration_s));
    }
    if let Some(generate_audio) = bundle.generate_audio {
        req_obj.insert("generate_audio".into(), json!(generate_audio));
    }
    if let Some(hear_source_audio) = bundle.hear_source_audio {
        req_obj.insert("hear_source_audio".into(), json!(hear_source_audio));
    }
    let req_json = serde_json::to_string_pretty(&Value::Object(req_obj))
        .unwrap_or_else(|_| bundle.human_prompt.clone())
        .replace("<__media__>", "");
    out.push_str(&req_json);
    out
}

/// Concise retry guidance for Qwen-4 when Attempt 1 fails validation or hits truncation.
const ONCE_MORE_PLAN: &str = "Your last answer could not be used. Respond with ONLY one complete, valid JSON object matching the schema in key order {\"references\": [...], \"params\": {...}, \"prompt\": ...} (no commentary, no notes, no bold headings, no negative prompt). Keep descriptions concise so the JSON finishes cleanly within the token limit, cite only valid asset IDs from `available_asset_ids`, and keep quoted user text verbatim.";

/// Why an answer isn't used, as its writer is told.
struct Unused {
    why: String,
    /// The card had no room for the whole of it, which is the machine's failure and none of the answer's.
    by_machine: bool,
}

impl From<ValidationError> for Unused {
    fn from(error: ValidationError) -> Self {
        Self { why: error.to_string(), by_machine: false }
    }
}

impl From<&str> for Unused {
    fn from(why: &str) -> Self {
        Self { why: why.to_owned(), by_machine: false }
    }
}

impl From<String> for Unused {
    fn from(why: String) -> Self {
        Self { why, by_machine: false }
    }
}

impl Unused {
    /// After the second one. The person is told why in these words (`AuthorError::Refused`).
    fn ends(self, rewriter: &str) -> AuthorError {
        match self.by_machine {
            false => AuthorError::Refused(format!("{rewriter} gave no usable answer, twice: {}.", self.why)),
            true => AuthorError::InvalidOp { op: "enhance_failed".into(), detail: format!("{rewriter} failed: {}", self.why) },
        }
    }
}

fn whole(answer: &ChildCallResponse) -> std::result::Result<&str, Unused> {
    if let Some(cut) = answer
        .finish_reason
        .as_deref()
        .filter(|_| check_finish_reason(answer.finish_reason.as_deref()).is_err())
    {
        return Err(match cut.eq_ignore_ascii_case("capacity") {
            true => Unused {
                why: "the graphics card had no room for the whole answer".into(),
                by_machine: true,
            },
            false => "it was cut off at its token limit".into(),
        });
    }
    let raw = answer.raw_text();
    if api::think::has_unclosed_think_block(raw) {
        return Err(ValidationError::UnclosedThink.into());
    }
    Ok(raw)
}

/// `text` with two slips put right that need no second answer: a clip or frame that has no tag cited as if it had one (`<first_frame>`), and
/// a speaker's mark within the words they say (`<d>[English] (S1) Hello.</d>`).
fn without_slips(text: &str, bundle: &PromptBundle) -> String {
    let mut text = text.to_owned();
    for asset in bundle.available_assets.iter().filter(|asset| !asset.is_selectable_reference() && bundle.find_asset(&asset.id).is_none()) {
        let name = match asset.role {
            AssetRole::Edit if asset.kind.eq_ignore_ascii_case("video") => "the guide plate".to_owned(),
            AssetRole::Edit => "the source image".to_owned(),
            AssetRole::FirstFrame => "the first frame".to_owned(),
            AssetRole::LastFrame => "the last frame".to_owned(),
            _ => format!("the {}", asset.id.replace('_', " ")),
        };
        text = text.replace(&format!("<{}>", asset.id), &name);
    }
    let mut parts = text.split("<d>");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let (said, after) = part.split_once("</d>").map_or((part, None), |(said, after)| (said, Some(after)));
        let mut said = said.to_owned();
        for n in 1..=9 {
            said = said.replace(&format!("(S{n}) "), "");
        }
        out.push_str("<d>");
        out.push_str(&said);
        if let Some(after) = after {
            out.push_str("</d>");
            out.push_str(after);
        }
    }
    out
}

/// Whether each chosen Character has a line and a number of its own, as Cozy needs it to say to H3 who is who: it would send the prompt as
/// typed otherwise (`ground_six_section_rewrite`). Read as it is there, with the pictures' labels for their names.
fn tells_people_apart(prompt: &PromptBody, bundle: &PromptBundle, chosen: &[&AvailableAsset]) -> bool {
    let labels: HashMap<String, String> = chosen.iter().enumerate().map(|(i, asset)| (asset.id.clone(), format!("<Picture {}>", i + 1))).collect();
    let name = |asset: &AvailableAsset| asset.group.clone().unwrap_or_else(|| asset.id.clone());
    let mut people: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for asset in chosen.iter().filter(|asset| matches!(asset.role, AssetRole::CharacterBody | AssetRole::CharacterFace)) {
        people.entry(name(asset)).or_default().push(labels[&asset.id].clone());
    }
    if people.is_empty() {
        return true;
    }
    let mut prompt = prompt.clone();
    expand_semantic_tags(&mut prompt, bundle, chosen, &labels);
    let prompt = prompt.to_rendered_string();
    let Some(numbers) = subjects::numbers(&prompt, &people.values().cloned().collect::<Vec<_>>()) else { return false };
    let has_body = |who: &str| bundle.available_assets.iter().any(|asset| asset.role == AssetRole::CharacterBody && name(asset) == who);
    let faces: Vec<usize> = people.keys().zip(numbers).filter(|(who, _)| !has_body(who)).map(|(_, n)| n).collect();
    subjects::sanitize_face_retention(&prompt, &faces).is_some()
}

/// Parse and validate Qwen-4's `InvocationPlan` JSON (`{ references, params, prompt }`) against
/// `bundle` and `form`. Accepts BOTH native nested JSON objects and strings for `prompt`.
///
/// When `legacy_media_labels` is `Some` (caller sent the legacy `media` form without
/// `available_assets`, e.g. SDKs or in-flight runs during upgrades), semantic `<id>` tags are
/// expanded back to the caller's exact given native labels (e.g. `image 1`, NOT `<image 1>`, for
/// Klein and Ideogram) and EVERY given label must survive intact without omission.
fn read_qwen4_plan(
    bundle: &PromptBundle,
    form: PromptForm,
    answer: &ChildCallResponse,
    legacy_media_labels: Option<&HashMap<String, String>>,
    settings: &[InferableParamSpec],
) -> std::result::Result<(InvocationPlan, Vec<SelectedRef>), Unused> {
    let raw = whole(answer)?;
    let stripped = api::think::strip_think_blocks(raw);
    let trimmed = strip_markdown_fence(&stripped);

    let reply_obj = match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(obj)) => obj,
        _ => extract_json_object_lenient(trimmed)
            .ok_or_else(|| Unused::from("it isn't one valid JSON object"))?,
    };

    // 1. Parse `prompt` (either a string OR a native nested JSON object for PromptForm::Json).
    let raw_prompt = reply_obj
        .get("prompt")
        .ok_or_else(|| Unused::from("it has no \"prompt\", or an empty one"))?;
    let prompt_body = match raw_prompt {
        Value::String(s) => {
            if s.trim().is_empty() {
                return Err(Unused::from("it has no \"prompt\", or an empty one"));
            }
            PromptBody::Text(s.clone())
        }
        Value::Object(map) => {
            if map.is_empty() {
                return Err(Unused::from("it has no \"prompt\", or an empty one"));
            }
            match form {
                PromptForm::H3Sections => PromptBody::Text(h3_sections::written_out(map).ok_or("its \"prompt\" has something else than MiniMax-H3's sections, each with its text")?),
                _ => PromptBody::JsonObject(map.clone()),
            }
        }
        _ => return Err(Unused::from("its \"prompt\" must be text or a JSON object")),
    };

    // 1b. Detect `Grammar::JsonSchema` `maxLength` cap hits where constrained decoding forcibly
    //     closed the string mid-sentence with `finish_reason: "stop"` (must retry/refuse!).
    if let Some(trunc_reason) = schema::hit_max_length(&prompt_body) {
        return Err(Unused::from(trunc_reason));
    }

    if let PromptBody::Text(words) = &prompt_body {
        words_alone(words, settings)?;
    }

    // 2. Parse `references` (optional in legacy fallback; array of bare string IDs or `{id, role}` objects).
    let parsed_refs: Option<Vec<SelectedRef>> = match reply_obj.get("references") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let selected: SelectedRef = serde_json::from_value(item.clone())
                    .map_err(|_| Unused::from("its \"references\" list has an invalid entry"))?;
                if !selected.id.is_empty() {
                    out.push(selected);
                }
            }
            Some(out)
        }
        Some(_) => return Err(Unused::from("its \"references\" must be an array")),
    };

    // 3. Parse & sanitize `params` strictly against `bundle.inferable_params`.
    let params: BTreeMap<String, Value> = match reply_obj.get("params") {
        None | Some(Value::Null) => BTreeMap::new(),
        Some(Value::Object(raw_params)) => raw_params
            .iter()
            .filter_map(|(key, val)| {
                let spec = bundle.inferable_params.iter().find(|s| s.name == *key)?;
                Some((key.clone(), sanitize_param_value(val, spec)?))
            })
            .collect(),
        Some(_) => return Err(Unused::from("its \"params\" must be an object")),
    };

    // 4. Validate references against allowlist (`bundle.available_assets`) and `ref_limits`.
    let resolved = resolve_plan_references(bundle, parsed_refs.as_deref(), &prompt_body);
    if !resolved.unknown_ids.is_empty() {
        let valid = bundle.selectable_asset_ids();
        let detail = if valid.is_empty() {
            format!(
                "unknown reference(s) {}; no selectable references are available (use \"references\": [])",
                resolved.unknown_ids.join(", ")
            )
        } else {
            format!(
                "unknown reference(s) {} (valid IDs: {})",
                resolved.unknown_ids.join(", "),
                valid.join(", ")
            )
        };
        return Err(Unused::from(detail));
    }
    if let Some(limit_err) = resolved.exceeded_limits {
        return Err(ValidationError::RefLimitExceeded(limit_err).into());
    }
    let mut prompt_body = prompt_body;
    prompt_body.map_strings(&mut |text| without_slips(text, bundle));
    // 5. Validate `prompt` body against `form` and protective invariants.
    let has_selected_refs = !resolved.selected.is_empty();
    let mut validated_body =
        validate_prompt_body(prompt_body, form, has_selected_refs, &bundle.human_prompt)?;

    // 6. Enforce reference grounding & tag hygiene:
    //    - Legacy `media` callers cannot observe `references[]` or run Stage 3 expansion, so
    //      restore exact given native labels (e.g. `image 1`, NOT `<image 1>`) and require every
    //      given label to survive intact.
    //    - Modern semantic `PromptBundle` callers require every chosen asset to be cited, ZERO
    //      hallucinated/unknown `<...>` tags (`<Bob>`, `<mara.back>`, `<plate>`), and ZERO stray
    //      native slot labels (`image 3`, `Picture 1`, `<image1>`, `<Picture 1>`).
    let selected_assets: Vec<&AvailableAsset> = resolved.selected.iter().map(|(a, _)| *a).collect();
    if let Some(label_map) = legacy_media_labels {
        expand_semantic_tags(&mut validated_body, bundle, &selected_assets, label_map);
        let rendered = validated_body.to_rendered_string();
        for asset in &selected_assets {
            if let Some(expected_label) = label_map.get(&asset.id)
                && !expected_label.is_empty()
                && !contains_media_label(&rendered, expected_label)
            {
                return Err(ValidationError::MissingMediaLabel(expected_label.clone()).into());
            }
        }
    } else {
        let missing_tags = missing_selected_tags(&selected_assets, &validated_body);
        if !missing_tags.is_empty() {
            return Err(Unused::from(format!(
                "it selected reference(s) {} without citing them in `prompt` (cite each chosen semantic tag or omit unused optional references)",
                missing_tags.join(", ")
            )));
        }
        validate_semantic_tags_and_slots(
            &validated_body,
            &selected_assets,
            &bundle.target_model,
            form,
            &bundle.human_prompt,
            &bundle.available_assets,
        )?;
        if form == PromptForm::H3Sections && !tells_people_apart(&validated_body, bundle, &selected_assets) {
            return Err(Unused::from("it isn't clear who is who: `subject_definitions` and `retention_analysis` need one entry for each person, which begins with their own <Subject N> and tells of nobody else; the first names all their pictures"));
        }
    }

    let final_refs: Vec<SelectedRef> = resolved
        .selected
        .into_iter()
        .map(|(asset, role)| SelectedRef {
            id: asset.id.clone(),
            role,
        })
        .collect();

    Ok((
        InvocationPlan {
            workflow: None,
            references: Some(final_refs.clone()),
            params,
            prompt: validated_body,
        },
        final_refs,
    ))
}

/// The answer of a model's own rewriter, taken out of what its makers have it write. The shape some of them add stays out: nobody's words
/// asked for it (cl-1806).
fn read_official(
    canonical: &CanonicalPrompt,
    asked: &CanonicalPrompt,
    form: PromptForm,
    wrapped: NativeOutputUnwrapSpec,
    answer: &ChildCallResponse,
) -> std::result::Result<String, Unused> {
    let raw = whole(answer)?;
    let written = match wrapped {
        NativeOutputUnwrapSpec::Ph3Upsampler => NativeUnwrapResult {
            prompt: ph3_upsampler::validate_ph3_upsampler_output(
                raw,
                ph3_upsampler::edits_picture_1(asked.is_edit(), asked.media.len()),
            )
            .ok_or("it isn't in the form P-H3-Image reads")?,
            aspect_ratio: None,
        },
        _ => unwrap_native_output_structured(wrapped, raw),
    };
    let wants_json = matches!(
        wrapped,
        NativeOutputUnwrapSpec::JsonField(_) | NativeOutputUnwrapSpec::LastJsonObject { .. }
    );
    if wants_json
        && written.prompt.is_empty()
        && !api::think::strip_think_blocks(raw).trim().is_empty()
    {
        return Err("it isn't one valid JSON object".into());
    }
    Ok(read_rewrite(canonical, form, &written.prompt)?)
}

/// What `op` answers. Until then the run is where its call is: its model loading, or answering.
async fn answer_of(req: &mut Request<'_>, op: LlmAskChildOp, env: ChildCallEnvelope) -> Result<ChildCallResponse> {
    let call = req.spawn(op, env);
    let mut events = call.events();
    let mut said = String::new();
    while let Some(event) = events.next().await? {
        if let ChildEvent::Progress { message, .. } = event && !message.is_empty() && message != said {
            req.stage(&message);
            said = message;
        }
    }
    call.await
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
        for attempt in 0..2 {
            let wrong = best.as_ref().map(|(_, wrong)| wrong.clone()).unwrap_or_default();
            let mut payload = divide::asked(&input.prompt, &input.segments, &input.pictures, &wrong);
            payload.insert("seed".into(), attempt.into());
            let env = ChildCallEnvelope::new(Value::Object(payload))
                .with_models(build_child_model_override("model", checkpoint, &[]));
            let reply = answer_of(req, QWEN4_ASK_OP, env).await?;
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
        mut input: prompt_enhancer::EnhanceInput,
    ) -> Result<EnhanceOutput> {
        if input.prompt.trim().is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "enhance_empty_prompt".into(),
                detail: "prompt must be non-empty".into(),
            });
        }

        // What the words want done with a clip they name comes first: the request goes on as the one that it is then (cl-1912).
        let mut workflow = None;
        let offers = workflow::offers(&std::mem::take(&mut input.workflows));
        if input.mode == prompt_enhancer::EnhancerMode::Qwen4 && !offers.is_empty() {
            let names = parse_available_assets(&input.available_assets).into_iter()
                .map(|asset| match asset.group {
                    Some(group) => (group, "character".to_owned()),
                    None => (asset.id, asset.kind),
                })
                .collect();
            let checkpoint = input.checkpoint.as_deref().map(str::trim).filter(|named| !named.is_empty()).unwrap_or_else(|| default_qwen4_checkpoint());
            let env = ChildCallEnvelope::new(Value::Object(workflow::asked(input.prompt.trim(), &names, &offers)))
                .with_models(build_child_model_override("model", checkpoint, &input.loras));
            let answer = match answer_of(req, QWEN4_ASK_OP, env).await {
                Ok(answer) => whole(&answer).ok().map(str::to_owned),
                Err(canceled @ (AuthorError::Cancelled | AuthorError::ChildCancelled { .. })) => return Err(canceled),
                Err(_) => None,
            };
            let (chosen, read) = workflow::chosen(answer.as_deref(), &input.prompt, &offers);
            if let Some(chosen) = chosen {
                let request = chosen.request().map_err(|why| AuthorError::InvalidOp { op: "enhance_workflow".into(), detail: why.to_string() })?;
                let prompt_enhancer::EnhanceInput { images, mode, checkpoint, loras, guide, seed, .. } = input;
                input = prompt_enhancer::EnhanceInput { images, mode, checkpoint, loras, guide, seed, workflows: vec![], ..request };
            }
            workflow = Some(read);
        }
        let prompt_trimmed = input.prompt.trim();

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

        let prepared = req.prepared::<PreparedEnhance>();
        let host_staged = req.host_resource::<StagedInputs>(STAGED_INPUTS_RESOURCE_KEY);
        let has_spool = has_child_spool(req);
        let inferable_specs = parse_inferable_params(&input.inferable_params);
        let form = resolve_form(input.target_model.as_deref());

        // Check whether official mode applies BEFORE choosing Qwen-4 vs Official image layout.
        let official_raw_digests = collect_ordered_image_digests(&input, &media);
        let official_has_images = !official_raw_digests.is_empty();
        let official_canonical = if official_has_images
            && !canonical
                .media
                .iter()
                .any(|m| m.kind.eq_ignore_ascii_case("image"))
        {
            let mut with_slots = canonical.clone();
            with_slots.media = official_raw_digests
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
                official_has_images,
                input.checkpoint.as_deref(),
                &input.loras,
            )
            .ok(),
            prompt_enhancer::EnhancerMode::Qwen4 => None,
        };

        if let Some(plan) = official_plan {
            let mut capped_images: Vec<String> = Vec::with_capacity(official_raw_digests.len());
            let mut saved_files: Vec<SavedChildFile> = Vec::new();
            for (idx, digest) in official_raw_digests.into_iter().enumerate() {
                let (capped, _) = cap_one_image(
                    req,
                    digest,
                    idx + 1,
                    has_spool,
                    prepared.as_deref(),
                    host_staged.as_deref(),
                    &mut saved_files,
                );
                capped_images.push(capped);
            }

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
            if let Some(top_k) = plan.top_k {
                payload.insert("top_k".into(), json!(top_k));
            }
            if let Some(pp) = plan.presence_penalty {
                payload.insert("presence_penalty".into(), json!(f64::from(pp)));
            }
            if !plan.stop.is_empty() {
                payload.insert("stop".into(), json!(plan.stop));
            }
            let op = match plan.target {
                "qwen3.5/ask" | "_/qwen3.5/ask" => QWEN3_5_ASK_OP,
                "qwen4/ask" | "_/qwen4/ask" => QWEN4_ASK_OP,
                other => {
                    return Err(AuthorError::InvalidOp {
                        op: "official_enhancer_unsupported_target".into(),
                        detail: format!("unsupported official rewriter target {other:?}"),
                    });
                }
            };

            let mut unused = Unused::from("");
            for attempt in 0..2u64 {
                let seed = match attempt {
                    0 => input.seed,
                    more => Some(input.seed.unwrap_or(0).wrapping_add(more)),
                };
                let (temperature, top_p) = match plan.temperature <= 0.0 && seed.is_some_and(|seed| seed != 0) {
                    true => (0.35, Some(0.9)),
                    false => (f64::from(plan.temperature), plan.top_p.map(f64::from)),
                };
                let mut payload = payload.clone();
                payload.insert("temperature".into(), json!(temperature));
                if let Some(top_p) = top_p {
                    payload.insert("top_p".into(), json!(top_p));
                }
                if let Some(seed) = seed {
                    payload.insert("seed".into(), json!(seed));
                }
                api::builtins::plain_sampling(plan.target, &mut payload);
                let env = ChildCallEnvelope::new(Value::Object(payload))
                    .with_models(build_child_model_override("model", &plan.checkpoint, &plan.loras))
                    .with_saved(saved_files.clone());
                match read_official(&canonical, asked, form, plan.unwrap, &answer_of(req, op, env).await?) {
                    Ok(prompt) => {
                        return Ok(EnhanceOutput {
                            prompt,
                            rewriter: "official".to_owned(),
                            checkpoint: plan.checkpoint,
                            rewriter_label: Some(plan.label),
                            references: None,
                            params: BTreeMap::new(),
                            workflow: None,
                            unwritten: None,
                        });
                    }
                    Err(why) => unused = why,
                }
            }
            Err(unused.ends(&plan.label))
        } else {
            // Stage 2A (`qwen4` mode): Build semantic `PromptBundle`, attach 1:1 inline
            // `<__media__>` vision markers, constrain output with `Grammar::JsonSchema` for
            // `{ "references", "params", "prompt" }`, and validate cleanly without prose-scraping.
            let mut available_assets = parse_available_assets(&input.available_assets);
            let legacy_media_labels = if available_assets.is_empty() && !media.is_empty() {
                let (assets, labels) = media_to_available_assets(&media, true);
                available_assets = assets;
                Some(labels)
            } else {
                None
            };
            let input_image_digests = raw_image_digests_from_input(&input);
            if available_assets.is_empty() && !input_image_digests.is_empty() {
                available_assets = input_image_digests
                    .iter()
                    .enumerate()
                    .map(|(idx, digest)| AvailableAsset {
                        id: format!("image_{}", idx + 1),
                        group: None,
                        kind: "image".to_owned(),
                        role: if idx == 0 {
                            AssetRole::Edit
                        } else {
                            AssetRole::Reference
                        },
                        asset: digest.clone(),
                        description: None,
                        mentioned: true,
                        locked_edit: idx == 0,
                        locked_include: idx == 0,
                        slot_only: false,
                        asset_type: None,
                        metadata: Map::new(),
                        raw_ref: None,
                    })
                    .collect();
            }

            // Cap each image asset 1:1 in exact `available_assets` order so `<__media__>` markers
            // bind pixels unambiguously to semantic IDs (skipping video/audio).
            let mut capped_images: Vec<String> = Vec::new();
            let mut saved_files: Vec<SavedChildFile> = Vec::new();
            let mut attached_image_indices: HashSet<usize> = HashSet::new();
            let mut fallback_img_cursor = 0usize;
            // The size of the edited picture, for "same size as the original".
            let mut original = None;
            for (idx, asset) in available_assets.iter().enumerate() {
                if !asset.kind.eq_ignore_ascii_case("image") {
                    continue;
                }
                let digest = if !asset.asset.trim().is_empty() {
                    asset.asset.trim().to_owned()
                } else if let Some(d) = input_image_digests.get(fallback_img_cursor) {
                    fallback_img_cursor += 1;
                    d.clone()
                } else {
                    continue;
                };
                let (capped, size) = cap_one_image(
                    req,
                    digest,
                    capped_images.len() + 1,
                    has_spool,
                    prepared.as_deref(),
                    host_staged.as_deref(),
                    &mut saved_files,
                );
                if asset.role == AssetRole::Edit {
                    original = original.or(size);
                }
                capped_images.push(capped);
                attached_image_indices.insert(idx);
            }

            let prompt_form_kind = input
                .prompt_form
                .as_deref()
                .and_then(PromptFormKind::parse_lenient)
                .unwrap_or_else(|| form.kind());
            let target_model = input
                .target_model
                .as_deref()
                .map(str::trim)
                .unwrap_or_default()
                .to_owned();
            let mut ref_limits = parse_ref_limits(input.ref_limits.as_ref());
            let (target_pkg, target_ep) = split_target_model(&target_model);
            let needs_min_ref = (target_pkg == "minimax-h3"
                && target_ep.as_deref() == Some("edit")
                && edit_mode_requires_reference(canonical.edit_mode.as_deref()))
                || target_ep.as_deref() == Some("orbit");
            if needs_min_ref {
                let limits = ref_limits.get_or_insert_with(RefLimits::default);
                limits.min_total = Some(limits.min_total.unwrap_or(1).max(1));
            }
            if legacy_media_labels.is_some() {
                let selectable_count = available_assets
                    .iter()
                    .filter(|a| a.is_selectable_reference())
                    .count();
                if selectable_count > 0 {
                    let limits = ref_limits.get_or_insert_with(RefLimits::default);
                    limits.min_total = Some(
                        limits
                            .min_total
                            .unwrap_or(selectable_count)
                            .max(selectable_count),
                    );
                }
            }
            let (sizes, inferable_specs): (Vec<_>, Vec<_>) = inferable_specs.into_iter().partition(size::reads);
            let edits = available_assets.iter().any(|asset| asset.role == AssetRole::Edit && asset.kind.eq_ignore_ascii_case("image"));
            let mut bundle = PromptBundle {
                human_prompt: prompt_trimmed.to_owned(),
                available_assets,
                target_model,
                prompt_form: prompt_form_kind,
                locked_params: parse_locked_params(input.locked_params.as_ref()),
                inferable_params: inferable_specs,
                ref_limits,
                edit_mode: canonical.edit_mode.clone(),
                negative_prompt: canonical.negative_prompt.clone(),
                aspect_ratio: canonical.aspect_ratio.clone(),
                duration_s: canonical.duration_s,
                generate_audio: canonical.generate_audio,
                hear_source_audio: canonical.hear_source_audio,
            };
            let guide = resolve_guide(input.guide.as_deref(), input.target_model.as_deref());
            let system = build_qwen4_system_prompt(&guide);
            let checkpoint = input
                .checkpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| default_qwen4_checkpoint())
                .to_owned();

            let mut payload = Map::new();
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

            let base_seed = payload.get("seed").and_then(Value::as_u64).unwrap_or(0);
            let ask = |payload: &Map<String, Value>| {
                ChildCallEnvelope::new(Value::Object(payload.clone()))
                    .with_models(build_child_model_override("model", &checkpoint, &input.loras))
                    .with_saved(saved_files.clone())
            };

            // An image model's size and shape are read in a question of their own: short, and without the guide or a picture (cl-1806).
            let mut read = BTreeMap::new();
            if !sizes.is_empty() {
                let env = ChildCallEnvelope::new(Value::Object(size::asked(&bundle.human_prompt, edits, &sizes)))
                    .with_models(build_child_model_override("model", &checkpoint, &input.loras));
                let answer = match answer_of(req, QWEN4_ASK_OP, env).await {
                    Ok(answer) => whole(&answer).ok().and_then(|raw| size::read(raw, &bundle.human_prompt, original, &sizes).ok()),
                    Err(canceled @ (AuthorError::Cancelled | AuthorError::ChildCancelled { .. })) => return Err(canceled),
                    Err(_) => None,
                };
                match answer {
                    Some(answer) => read = answer,
                    None => req.warn("megapixels", "Qwen4's answer about the size and shape couldn't be read, so the usual ones go."),
                }
                // The plan is told of a shape as if it had been set by hand. It isn't of a size, as no words differ for it.
                if let Some(shape) = read.get("aspect_ratio") {
                    bundle.aspect_ratio = shape.as_str().map(str::to_owned);
                    bundle.locked_params.insert("aspect_ratio".to_owned(), shape.clone());
                }
            }

            // First what nobody has set, then the plan with it given. No usable answer to that, twice: it's made as its tool does.
            let mut params = BTreeMap::new();
            if !bundle.inferable_params.is_empty() {
                let mut question = payload.clone();
                question.insert("prompt".into(), Value::String(build_qwen4_user_prompt(&bundle, &attached_image_indices)));
                question.insert("system".into(), Value::String(ask_for_settings(&system, &bundle.inferable_params)));
                question.insert("schema".into(), schema::build_params_schema(&bundle.inferable_params));
                question.insert("max_tokens".into(), json!(200));
                for attempt in 0..2u64 {
                    question.insert("seed".into(), json!(base_seed.wrapping_add(attempt)));
                    let answer = match answer_of(req, QWEN4_ASK_OP, ask(&question)).await {
                        Ok(answer) => answer,
                        Err(err) if is_grammar_truncation_error(&err) => continue,
                        Err(err) => return Err(err),
                    };
                    match whole(&answer) {
                        Ok(raw) => if let Some(chosen) = chosen_settings(raw, &bundle.inferable_params) {
                            params = chosen;
                            break;
                        },
                        Err(unused) if unused.by_machine => return Err(unused.ends("Qwen-4")),
                        Err(_) => {}
                    }
                }
                // Nobody to swap in: then it's no swap, whatever the words sound like.
                if bundle.selectable_asset_ids().is_empty() && edit_mode_requires_reference(params.get("edit").and_then(Value::as_str)) {
                    params.remove("edit");
                }
            }
            let settings = bundle.inferable_params.clone();
            let bundle = with_settings(bundle, &params);
            payload.insert("prompt".into(), Value::String(build_qwen4_user_prompt(&bundle, &attached_image_indices)));
            payload.insert("schema".into(), build_invocation_plan_schema(&bundle, form));

            let mut unused = Unused::from("");
            for attempt in 0..2u64 {
                if attempt == 0 {
                    payload.insert("system".into(), Value::String(system.clone()));
                    payload.insert("seed".into(), json!(base_seed));
                } else {
                    payload.insert(
                        "system".into(),
                        Value::String(format!("{system}\n\n{ONCE_MORE_PLAN} Reason: {}.", unused.why)),
                    );
                    payload.insert("seed".into(), json!(base_seed.wrapping_add(attempt)));
                }
                let reply = match answer_of(req, QWEN4_ASK_OP, ask(&payload)).await {
                    Ok(reply) => reply,
                    Err(err) if is_grammar_truncation_error(&err) => {
                        unused = Unused::from("it was cut off at its token limit");
                        continue;
                    }
                    Err(err) => return Err(err),
                };
                match read_qwen4_plan(&bundle, form, &reply, legacy_media_labels.as_ref(), &settings) {
                    Ok((plan, selected_refs)) => {
                        params.extend(read);
                        return Ok(EnhanceOutput {
                            prompt: plan.prompt.into_rendered_string(),
                            rewriter: "qwen4".to_owned(),
                            checkpoint,
                            rewriter_label: Some("Qwen-4".to_owned()),
                            references: Some(selected_refs),
                            params,
                            workflow,
                            unwritten: None,
                        });
                    }
                    Err(why) => unused = why,
                }
            }
            // What's done with the clip is known all the same, and goes out with the person's own words.
            if !unused.by_machine && workflow.as_ref().is_some_and(|read| read.keyword.is_some()) {
                return Ok(EnhanceOutput {
                    prompt: prompt_trimmed.to_owned(),
                    rewriter: "qwen4".to_owned(),
                    checkpoint,
                    rewriter_label: Some("Qwen-4".to_owned()),
                    references: None,
                    params,
                    workflow,
                    unwritten: Some(unused.why),
                });
            }
            Err(unused.ends("Qwen-4"))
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
        CancelToken, ChildDispatcher, Grammar, OperationRegistry, PendingChild,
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
        fail_first_with: Mutex<Option<AuthorError>>,
    }

    impl MockAskDispatcher {
        fn new(response: Value) -> Arc<Self> {
            Arc::new(Self {
                captured: Mutex::new(Vec::new()),
                response: Mutex::new(response),
                fail_first_with: Mutex::new(None),
            })
        }

        fn with_first_error(response: Value, err: AuthorError) -> Arc<Self> {
            Arc::new(Self {
                captured: Mutex::new(Vec::new()),
                response: Mutex::new(response),
                fail_first_with: Mutex::new(Some(err)),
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
            let again = self.captured.lock().unwrap().len() > 1;
            let response = self.response.lock().unwrap();
            // The question about size is the one that may be answered with null; the one about what's done with a clip asks for its keyword.
            let schema = self.captured.lock().unwrap().last().unwrap().payload["payload"]["schema"].clone();
            let own = if schema["properties"].get("keyword").is_some() { Some("workflow") } else { schema.get("anyOf").map(|_| "size") };
            let answer = match own {
                Some(which) => response.get(which).map(Value::to_string).ok_or_else(|| AuthorError::ChildDispatch { code: "no_memory".into(), detail: "no room for a chat".into() }),
                None => Ok(response.get("again").filter(|_| again).unwrap_or(&response).to_string()),
            };
            let (call, completer) = PendingChild::channel(call_index, child_cancel, || {});
            for stage in CALLS_STAGES {
                completer.push_event(ChildEvent::Progress { step: 0, total: 0, message: stage.into() });
            }
            completer.complete(self.fail_first_with.lock().unwrap().take().map_or(answer, Err));
            Ok(call)
        }
    }

    /// Where Qwen4 is on the way to its answer. An enhancer's run says so for each of its calls.
    const CALLS_STAGES: [&str; 2] = ["loading qwen4 (23.3GB) on GPU 0", "answering"];

    fn run_enhance_with_dispatcher(
        input_json: Value,
        staged: StagedInputs,
        spool_dir: PathBuf,
        dispatcher: Arc<MockAskDispatcher>,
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
        assert_eq!(harness.sink.stages, CALLS_STAGES.repeat(captured.len()));
        (res, captured)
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
        run_enhance_with_dispatcher(
            input_json,
            staged,
            spool_dir,
            MockAskDispatcher::new(child_response),
        )
    }


    #[test]
    fn enhance_qwen4_uses_grammar_json_schema_inline_media_anchors_and_supports_ref_omission() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().join("spool");
        std::fs::create_dir(&spool).unwrap();

        let big_rgba = vec![200u8; 2048 * 1024 * 4];
        let big_webp = strassen_media::encode_webp_rgba(&big_rgba, 2048, 1024).unwrap();
        let body_path = dir.path().join("body.webp");
        std::fs::write(&body_path, &big_webp).unwrap();
        let body_digest = format!("sha256:{}", hex::encode(Sha256::digest(&big_webp)));

        let face_rgba = vec![120u8; 512 * 512 * 4];
        let face_webp = strassen_media::encode_webp_rgba(&face_rgba, 512, 512).unwrap();
        let face_path = dir.path().join("face.webp");
        std::fs::write(&face_path, &face_webp).unwrap();
        let face_digest = format!("sha256:{}", hex::encode(Sha256::digest(&face_webp)));

        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(
            body_digest.clone(),
            MediaKind::Image,
            body_path,
        ));
        staged.insert(ResolvedStagedMedia::from_path(
            face_digest.clone(),
            MediaKind::Image,
            face_path,
        ));

        let req = json!({
            "prompt": "Rear view of <ashlyn> walking away into a foggy pine forest",
            "available_assets": [
                {
                    "id": "ashlyn.body",
                    "group": "ashlyn",
                    "kind": "image",
                    "role": "character_body",
                    "asset": body_digest,
                    "description": "Full-body studio sheet of Ashlyn"
                },
                {
                    "id": "ashlyn.face",
                    "group": "ashlyn",
                    "kind": "image",
                    "role": "character_face",
                    "asset": face_digest,
                    "description": "Face expression sheet of Ashlyn"
                },
                {
                    "id": "forest_ambience",
                    "kind": "audio",
                    "role": "audio",
                    "asset": "sha256:aud1",
                    "description": "Wind in pine needles"
                }
            ],
            "target_model": "ideogram-4-6/generate",
            "prompt_form": "json"
        });

        // Qwen-4 deliberately omits `ashlyn.face` on a rear view and returns native nested JSON object!
        let plan_reply = json!({
            "references": ["ashlyn.body"],
            "params": {},
            "prompt": {
                "instruction_caption": {
                    "high_level_instruction": "Rear view of <ashlyn> walking away into a misty pine forest.",
                    "content_change_instructions": [
                        { "type": "character_add", "desc": "Back view of <ashlyn.body> walking down a mossy forest path." }
                    ],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }
        });
        let (ok, calls) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({ "texts": [plan_reply.to_string()], "finish_reason": "stop" }),
        );
        let out: EnhanceOutput =
            serde_json::from_value(ok.expect("enhance must succeed")).expect("decode output");
        assert_eq!(out.rewriter, "qwen4");
        assert_eq!(out.references, Some(vec![SelectedRef::new("ashlyn.body")]));
        assert!(out.params.is_empty());
        let parsed_prompt: Value = serde_json::from_str(&out.prompt).expect("compact JSON prompt");
        assert_eq!(
            parsed_prompt["instruction_caption"]["high_level_instruction"],
            json!("Rear view of <ashlyn> walking away into a misty pine forest.")
        );

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].module, "_/qwen4");
        assert_eq!(calls[0].export, "ask");
        assert_eq!(calls[0].schema_hash, qwen4_ask_schema_hash());

        // Verify Grammar::JsonSchema is attached and valid under Strassen's parser.
        let sent_schema = calls[0].payload["payload"]["schema"].clone();
        assert!(sent_schema.is_object(), "schema must be attached to qwen4/ask");
        Grammar::json_schema(sent_schema.to_string())
            .validate()
            .expect("sent schema must pass JsonSchema::parse");

        // Verify inline `<__media__>` anchoring matches image count 1:1 and skips audio!
        let sent_user = calls[0].payload["payload"]["prompt"].as_str().unwrap();
        assert_eq!(sent_user.matches("<__media__>").count(), 2);
        assert!(sent_user.contains("- <ashlyn.body> (group: ashlyn, role: character_body): <__media__> — Full-body studio sheet of Ashlyn"));
        assert!(sent_user.contains("- <ashlyn.face> (group: ashlyn, role: character_face): <__media__> — Face expression sheet of Ashlyn"));
        assert!(sent_user.contains("- <forest_ambience> (kind: audio, role: audio) — Wind in pine needles"));
        assert!(!sent_user.contains(&body_digest), "raw sha256 hashes must not leak into LLM prompt");

        // Verify oversized 2048x1024 body image was capped at 1024 px via __cozy_saved__.
        let saved = calls[0].payload[strassen_model::child_call::SERVING_SAVED_KEY]
            .as_array()
            .expect("resized image must be passed via __cozy_saved__");
        assert_eq!(saved.len(), 1);
        assert_ne!(calls[0].payload["payload"]["images"][0].as_str().unwrap(), body_digest);

        // Verify `<tool_call>` leaks inside prompt are still rejected.
        let bad_tool = json!({
            "references": ["ashlyn.body"],
            "params": {},
            "prompt": {
                "instruction_caption": {
                    "high_level_instruction": "<tool_call>leak</tool_call> Rear view.",
                    "content_change_instructions": [],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }
        });
        let (tool_err, _) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({ "texts": [bad_tool.to_string()], "finish_reason": "stop" }),
        );
        assert!(tool_err.is_err(), "enhance must reject <tool_call> leaks");

        // Verify unknown reference IDs trigger 1 self-correction retry naming valid IDs!
        let bad_ref = json!({
            "references": ["hallucinated_ref"],
            "params": {},
            "prompt": plan_reply["prompt"].clone()
        });
        let (retry_ok, retry_calls) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({
                "texts": [bad_ref.to_string()],
                "finish_reason": "stop",
                "again": { "texts": [plan_reply.to_string()], "finish_reason": "stop" }
            }),
        );
        assert!(retry_ok.is_ok(), "unknown ref retry must succeed: {retry_ok:?}");
        assert_eq!(retry_calls.len(), 2);
        let retry_sys = retry_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(retry_sys.contains("hallucinated_ref"));
        assert!(retry_sys.contains("ashlyn.body"));

        // Verify Grammar::JsonSchema "ended partway" truncation error retries cleanly!
        let trunc_disp = MockAskDispatcher::with_first_error(
            json!({ "texts": [plan_reply.to_string()], "finish_reason": "stop" }),
            AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: "generated output is not valid complete JSON: it ended partway; more `max_tokens` may finish it".into(),
            },
        );
        let (trunc_ok, trunc_calls) =
            run_enhance_with_dispatcher(req.clone(), staged.clone(), spool.clone(), trunc_disp);
        assert!(trunc_ok.is_ok(), "Grammar::JsonSchema ended partway must retry: {trunc_ok:?}");
        assert_eq!(trunc_calls.len(), 2);

        // Verify missing chosen-reference tag in `prompt` retries once naming the missing tag!
        let missing_tag_reply = json!({
            "references": ["ashlyn.body", "ashlyn.face"],
            "params": {},
            "prompt": {
                "instruction_caption": {
                    "high_level_instruction": "Rear view of <ashlyn.body> walking into a misty pine forest.",
                    "content_change_instructions": [],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }
        });
        let (missing_ok, missing_calls) = run_enhance_with_mock(
            req.clone(),
            staged.clone(),
            spool.clone(),
            json!({
                "texts": [missing_tag_reply.to_string()],
                "finish_reason": "stop",
                "again": { "texts": [plan_reply.to_string()], "finish_reason": "stop" }
            }),
        );
        assert!(missing_ok.is_ok(), "missing chosen-tag retry must succeed: {missing_ok:?}");
        assert_eq!(missing_calls.len(), 2);
        let missing_sys = missing_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(
            missing_sys.contains("<ashlyn.face>"),
            "retry reason must name missing chosen tag: {missing_sys}"
        );

        // Verify hitting the 6000-char maxLength cap is treated as truncated (retries & refuses if twice).
        let capped_text_req = json!({
            "prompt": "a quiet ceramic workshop at dawn",
            "target_model": "flux.3-klein/image"
        });
        let capped_reply = json!({
            "references": [],
            "params": {},
            "prompt": "x".repeat(schema::MAX_PROMPT_TEXT_LEN as usize)
        });
        let (cap_err, cap_calls) = run_enhance_with_mock(
            capped_text_req,
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [capped_reply.to_string()], "finish_reason": "stop" }),
        );
        assert!(cap_err.is_err(), "hitting maxLength cap twice must refuse");
        assert_eq!(cap_calls.len(), 2);
        assert!(
            cap_err.unwrap_err().to_string().contains("length cap"),
            "refusal must cite length cap"
        );

        // Verify `minimax-h3/edit` (`character_swap`) pins sole donor ref, emits `minItems: 1`,
        // and rejects empty `references: []` on multi-sheet character swap.
        let swap_req = json!({
            "prompt": "Replace the dancer in the guide plate with <ashlyn>",
            "edit_mode": "character_swap",
            "target_model": "minimax-h3/edit",
            "prompt_form": "h3_sections",
            "available_assets": [
                {
                    "id": "plate",
                    "kind": "video",
                    "role": "edit",
                    "asset": "sha256:vid1",
                    "locked_edit": true,
                    "locked_include": true,
                    "slot_only": true
                },
                {
                    "id": "ashlyn.face",
                    "group": "ashlyn",
                    "kind": "image",
                    "role": "character_face",
                    "asset": face_digest
                },
                {
                    "id": "ashlyn.body",
                    "group": "ashlyn",
                    "kind": "image",
                    "role": "character_body",
                    "asset": body_digest
                }
            ]
        });
        let empty_swap_reply = json!({
            "references": [],
            "params": {},
            "prompt": "integrated_multimodal_description:\n[Shot 1] A dancer moves across a studio."
        });
        let (swap_err, swap_calls) = run_enhance_with_mock(
            swap_req,
            staged,
            spool,
            json!({ "texts": [empty_swap_reply.to_string()], "finish_reason": "stop" }),
        );
        assert!(swap_err.is_err(), "character_swap with 0 selected refs must be rejected");
        assert_eq!(swap_calls.len(), 2);
        assert_eq!(
            swap_calls[0].payload["payload"]["schema"]["properties"]["references"]["minItems"],
            json!(1),
            "character_swap schema must require minItems: 1"
        );
    }

    #[test]
    fn official_rewriter_retries_and_refuses_dropped_media_label() {
        let dir = tempfile::tempdir().expect("tempdir");
        let request = json!({
            "prompt": "make the coat in <Picture 1> crimson red",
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
        // Dropping `<Picture 1>` twice must refuse with `"it leaves out"`.
        let (err, calls) = run_enhance_with_mock(
            request.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["Edit the coat to be crimson red. Keep everything else as it is."],
                "finish_reason": "stop"
            }),
        );
        assert_eq!(calls.len(), 2);
        let msg = err.expect_err("dropped label must refuse").to_string();
        assert!(
            msg.contains("it leaves out") || msg.contains("form P-H3-Image reads"),
            "unexpected official refusal: {msg}"
        );

        // Specifically test `qwen-image-2` official JSON upsampler dropping `<image1>` -> `it leaves out`.
        let qwen_official_req = json!({
            "prompt": "make the coat in <image1> crimson red",
            "mode": "official",
            "target_model": "qwen-image-2/image",
            "media": [{
                "slot": 1,
                "role": "edit",
                "kind": "image",
                "label": "<image1>",
                "asset": "sha256:1111"
            }]
        });
        let (q_err, q_calls) = run_enhance_with_mock(
            qwen_official_req.clone(),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["{\"rewritten_prompt\":\"Turn the wool coat deep crimson red.\"}"],
                "finish_reason": "stop"
            }),
        );
        assert_eq!(q_calls.len(), 2);
        let q_msg = q_err.expect_err("official qwen-image-2 dropping <image1> must refuse").to_string();
        assert!(q_msg.contains("it leaves out"), "expected MissingMediaLabel refusal, got: {q_msg}");

        // Attempt 2 restoring `<image1>` succeeds cleanly!
        let (q_ok, q_ok_calls) = run_enhance_with_mock(
            qwen_official_req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({
                "texts": ["{\"rewritten_prompt\":\"Turn the wool coat deep crimson red.\"}"],
                "finish_reason": "stop",
                "again": {
                    "texts": ["{\"rewritten_prompt\":\"Edit <image1> to turn the wool coat deep crimson red while keeping the background unchanged.\"}"],
                    "finish_reason": "stop"
                }
            }),
        );
        assert_eq!(q_ok_calls.len(), 2);
        let out: EnhanceOutput = serde_json::from_value(q_ok.expect("retry succeeds")).unwrap();
        assert!(out.prompt.contains("<image1>"));
    }

    #[test]
    fn enhance_official_mode_dispatches_to_qwen35_and_falls_back_to_qwen4_when_undeclared() {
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
        assert_eq!(out.references, None);
        assert_eq!(
            out.prompt,
            "A bustling neon-lit night street market with glowing lanterns."
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].module, "_/qwen3.5");
        assert_eq!(calls[0].schema_hash, qwen3_5_ask_schema_hash());

        // Fallback to Qwen-4 for minimax-h3/generate (no declared official upsampler).
        let h3_plan = json!({
            "references": [],
            "params": {},
            "prompt": "integrated_multimodal_description:\n[Shot 1] Wide tracking shot of a lone train crossing a misty bridge at dawn.\noverall_soundscape:\nRhythmic rail clatter.\nnon_diegetic_music:\nN/A"
        });
        let (fb_ok, fb_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a lone train crossing a misty bridge at dawn",
                "mode": "official",
                "target_model": "minimax-h3/generate"
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [h3_plan.to_string()], "finish_reason": "stop" }),
        );
        let fb_out: EnhanceOutput =
            serde_json::from_value(fb_ok.expect("official fallback succeeds")).unwrap();
        assert_eq!(fb_out.rewriter, "qwen4");
        assert_eq!(fb_out.references, Some(vec![]));
        assert_eq!(fb_calls[0].module, "_/qwen4");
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
        let plan = json!({
            "references": [],
            "params": {},
            "prompt": "integrated_multimodal_description: [Shot 1] One continuous unbroken single take. The woman remains silent with lips closed as she walks down the rain-slicked alley.\n\noverall_soundscape: Steady rain and soft footsteps.\n\nnon_diegetic_music: N/A"
        });
        let (ok, calls) = run_enhance_with_mock(
            req,
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [plan.to_string()], "finish_reason": "stop" }),
        );
        let out: EnhanceOutput = serde_json::from_value(ok.expect("valid silent 15s plan")).unwrap();
        assert!(out.prompt.contains("One continuous unbroken single take"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].payload["payload"]["max_tokens"], json!(2048));
        let sent_user: Value = serde_json::from_str(
            calls[0].payload["payload"]["prompt"].as_str().unwrap(),
        )
        .expect("parse bundle JSON");
        assert_eq!(sent_user["duration_s"], json!(15.0));
        assert_eq!(sent_user["generate_audio"], json!(true));
        assert_eq!(sent_user["hear_source_audio"], json!(false));
    }

    #[test]
    fn enhance_seed_override_replaces_plain_sampling_zero_on_qwen4_and_official_branches() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reply = json!({
            "references": [],
            "params": {},
            "prompt": "A red fox standing alert in crisp winter snow."
        });
        let (_, qwen_default_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "target_model": "minimax-h3-image/generate"
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [reply.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(qwen_default_calls[0].payload["payload"]["seed"], json!(0));

        let (_, qwen_seeded_calls) = run_enhance_with_mock(
            json!({
                "prompt": "a red fox in snow",
                "target_model": "minimax-h3-image/generate",
                "seed": 123
            }),
            StagedInputs::new(),
            dir.path().to_path_buf(),
            json!({ "texts": [reply.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(qwen_seeded_calls[0].payload["payload"]["seed"], json!(123));

        let ph3_reply = json!({
            "texts": ["A candid photograph of a red fox in winter snow."],
            "finish_reason": "stop"
        });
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
    }

    /// CI parity guard (`cl-1851` §6.1): parse every fenced ```json example across ALL built-in
    /// `PROMPT_GUIDE*.md` files and assert each example validates cleanly through `validate.rs`!
    #[test]
    fn every_prompt_guide_fenced_json_example_passes_validate_rs() {
        let guides: &[(&str, &str, PromptForm)] = &[
            (
                "flux-3-klein",
                include_str!("../../flux-3-klein/PROMPT_GUIDE.md"),
                resolve_form(Some("flux.3-klein/image")),
            ),
            (
                "ideogram-4-6",
                include_str!("../../ideogram-4-6/PROMPT_GUIDE.md"),
                resolve_form(Some("ideogram-4-6/generate")),
            ),
            (
                "qwen-image-2",
                include_str!("../../qwen-image-2/PROMPT_GUIDE.md"),
                resolve_form(Some("qwen-image-2/image")),
            ),
            (
                "minimax-h3",
                include_str!("../../minimax-h3/PROMPT_GUIDE.md"),
                resolve_form(Some("minimax-h3/generate")),
            ),
            (
                "minimax-h3-image",
                include_str!("../../minimax-h3/PROMPT_GUIDE_IMAGE.md"),
                resolve_form(Some("minimax-h3-image/generate")),
            ),
            (
                "p-h3-image",
                include_str!("../../minimax-h3/PROMPT_GUIDE_PH3.md"),
                resolve_form(Some("p-h3-image/generate")),
            ),
            (
                "ltx-2.5",
                include_str!("../../ltx-2.5/PROMPT_GUIDE.md"),
                resolve_form(Some("ltx-2.5/generate")),
            ),
        ];

        for &(name, md, form) in guides {
            let mut found = 0usize;
            let mut rest = md;
            while let Some(start) = rest.find("```json\n") {
                let after = &rest[start + "```json\n".len()..];
                let Some(end) = after.find("\n```") else {
                    panic!("{name}: unclosed ```json fenced block in PROMPT_GUIDE.md");
                };
                let block = after[..end].trim();
                found += 1;
                let plan: InvocationPlan = serde_json::from_str(block)
                    .unwrap_or_else(|e| panic!("{name} example #{found} invalid InvocationPlan JSON: {e}\n{block}"));
                let chosen_refs = plan.references.clone().unwrap_or_default();
                let has_refs = !chosen_refs.is_empty();
                let written = match (&plan.prompt, form) {
                    (PromptBody::JsonObject(parts), PromptForm::H3Sections) => PromptBody::Text(h3_sections::written_out(parts).expect("H3's own sections")),
                    _ => plan.prompt.clone(),
                };
                let validated = validate_prompt_body(written, form, has_refs, "example draft")
                    .unwrap_or_else(|e| panic!("{name} example #{found} failed validate_prompt_body: {e}\n{block}"));
                let mock_assets: Vec<AvailableAsset> = chosen_refs
                    .iter()
                    .map(|r| {
                        let group = r
                            .id
                            .rsplit_once('.')
                            .filter(|(_, sheet)| matches!(*sheet, "face" | "body" | "front" | "back" | "face_neutral" | "face_smile"))
                            .map(|(g, _)| g.to_owned());
                        AvailableAsset {
                            id: r.id.clone(),
                            group,
                            kind: "image".into(),
                            role: AssetRole::Reference,
                            asset: "sha256:0000".into(),
                            description: None,
                            mentioned: true,
                            locked_edit: false,
                            locked_include: false,
                            slot_only: false,
                            asset_type: None,
                            metadata: Map::new(),
                            raw_ref: None,
                        }
                    })
                    .collect();
                let asset_refs: Vec<&AvailableAsset> = mock_assets.iter().collect();
                let missing = missing_selected_tags(&asset_refs, &validated);
                assert!(
                    missing.is_empty(),
                    "{name} example #{found} missing semantic tag(s) {missing:?} in prompt:\n{block}"
                );
                validate_semantic_tags_and_slots(
                    &validated,
                    &asset_refs,
                    name,
                    form,
                    "example draft",
                    &mock_assets,
                )
                .unwrap_or_else(|e| {
                    panic!("{name} example #{found} failed validate_semantic_tags_and_slots: {e}\n{block}")
                });
                rest = &after[end + "\n```".len()..];
            }
            assert!(
                found >= 1,
                "{name}: PROMPT_GUIDE.md must include at least one validated ```json InvocationPlan example"
            );
        }
    }

    #[test]
    fn unknown_tags_stray_slots_and_valid_h3_structural_tags_enforced_in_read_qwen4_plan() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().to_path_buf();

        let mara_req = json!({
            "prompt": "<mara> standing on a lantern-lit bridge",
            "target_model": "flux.3-klein/image",
            "available_assets": [
                {
                    "id": "mara.face",
                    "group": "mara",
                    "kind": "image",
                    "role": "character_face",
                    "asset": "sha256:aaaa"
                },
                {
                    "id": "mara.body",
                    "group": "mara",
                    "kind": "image",
                    "role": "character_body",
                    "asset": "sha256:bbbb"
                }
            ]
        });

        // 1. Unknown name `<Bob>` -> retries once with exact reason naming `<Bob>`, then refuses.
        let bob_reply = json!({
            "references": ["mara.face", "mara.body"],
            "params": {},
            "prompt": "<mara> chats with <Bob> on a lantern-lit stone bridge at dusk."
        });
        let (bob_err, bob_calls) = run_enhance_with_mock(
            mara_req.clone(),
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [bob_reply.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(bob_calls.len(), 2);
        let bob_retry_sys = bob_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(bob_retry_sys.contains("<Bob>"), "retry must cite <Bob>: {bob_retry_sys}");
        let bob_msg = bob_err.expect_err("<Bob> must refuse").to_string();
        assert!(bob_msg.contains("<Bob>"), "refusal must cite <Bob>: {bob_msg}");

        // 2. Unknown sheet `<mara.back>` -> retries once naming `<mara.back>`, then refuses.
        let back_reply = json!({
            "references": ["mara.body"],
            "params": {},
            "prompt": "Rear view of <mara.body> matching the collar in <mara.back> on a bridge."
        });
        let (back_err, back_calls) = run_enhance_with_mock(
            mara_req.clone(),
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [back_reply.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(back_calls.len(), 2);
        let back_retry_sys = back_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(back_retry_sys.contains("<mara.back>"), "retry must cite <mara.back>: {back_retry_sys}");
        assert!(back_err.expect_err("<mara.back> must refuse").to_string().contains("<mara.back>"));

        // 3. Stray native slot label `image 3` -> retries once naming `image 3`, then refuses.
        let stray_reply = json!({
            "references": ["mara.face", "mara.body"],
            "params": {},
            "prompt": "<mara> standing beside image 3 on a lantern-lit stone bridge at dusk."
        });
        let (stray_err, stray_calls) = run_enhance_with_mock(
            mara_req.clone(),
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [stray_reply.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(stray_calls.len(), 2);
        let stray_retry_sys = stray_calls[1].payload["payload"]["system"].as_str().unwrap();
        assert!(stray_retry_sys.contains("image 3"), "retry must cite image 3: {stray_retry_sys}");
        assert!(stray_err.expect_err("stray image 3 must refuse").to_string().contains("image 3"));

        // A tag the person wrote themselves stays. That of a slot, which has no place in the prompt, becomes its name, though they wrote it.
        let mut own_req = mara_req.clone();
        own_req["prompt"] = json!("<mara.face> in <s0> style, as in <plate>");
        own_req["available_assets"].as_array_mut().unwrap().push(json!({"id": "plate", "kind": "image", "role": "reference", "asset": "sha256:cccc", "slot_only": true}));
        for (words, told) in [("<mara.face> on a bridge in <s0> style.", "in <s0> style."), ("<mara.face> on a bridge as in <plate>.", "as in the plate.")] {
            let reply = json!({"references": ["mara.face"], "params": {}, "prompt": words});
            let (made, calls) = run_enhance_with_mock(own_req.clone(), StagedInputs::new(), spool.clone(), json!({ "texts": [reply.to_string()], "finish_reason": "stop" }));
            assert!(calls.len() == 1 && made.unwrap()["prompt"].as_str().unwrap().ends_with(told), "{words}");
        }

        // 4. Valid H3 prompt with `<Subject 1>` and `<d>...</d>` passes cleanly!
        let h3_req = json!({
            "prompt": "<mara> says 'Welcome aboard.' on a pier",
            "target_model": "minimax-h3/generate",
            "prompt_form": "h3_sections",
            "available_assets": [
                {
                    "id": "mara.face",
                    "group": "mara",
                    "kind": "image",
                    "role": "character_face",
                    "asset": "sha256:aaaa"
                },
                {
                    "id": "mara.body",
                    "group": "mara",
                    "kind": "image",
                    "role": "character_body",
                    "asset": "sha256:bbbb"
                }
            ]
        });
        let h3_valid_reply = json!({
            "references": ["mara.face", "mara.body"],
            "params": {},
            "prompt": "subject_definitions:\n<Subject 1> is the woman shown in <mara>.\n\nsummary:\n[reference generation] <Subject 1> greets the camera on a pier.\n\nretention_analysis:\n<Subject 1>: partially_preserved - natural outdoor lighting.\n\ndetailed_description:\nWarm dusk 35mm film. [Shot 1] Medium shot of <Subject 1> (S1) smiling as she says: <d>[English] Welcome aboard.</d> As the line finishes, her lips close calmly.\n\noverall_soundscape:\nSoft water lapping against wooden pilings.\n\nnon_diegetic_music:\nN/A"
        });
        let (h3_ok, h3_calls) = run_enhance_with_mock(
            h3_req,
            StagedInputs::new(),
            spool,
            json!({ "texts": [h3_valid_reply.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(h3_calls.len(), 1);
        let out: EnhanceOutput =
            serde_json::from_value(h3_ok.expect("valid H3 <Subject 1> + <d> must pass")).unwrap();
        assert!(out.prompt.contains("<Subject 1>"));
        assert!(out.prompt.contains("<d>[English] Welcome aboard.</d>"));
    }

    #[test]
    fn legacy_media_form_returns_native_labels_and_forbids_omission_for_klein_and_ideogram() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spool = dir.path().to_path_buf();

        let media = json!([
            { "slot": 1, "role": "reference", "kind": "image", "label": "image 1", "asset": "sha256:1111" },
            { "slot": 2, "role": "reference", "kind": "image", "label": "image 2", "asset": "sha256:2222" }
        ]);

        // 1. FLUX.3 Klein legacy `media` form: `<image 1>` / `<image 2>` emitted by Qwen-4 are
        //    returned as bare `image 1` and `image 2` (NEVER `<image 1>`!), and dropping `image 2`
        //    is retried and refused.
        let klein_req = json!({
            "prompt": "Put image 1 beside image 2 on a sunlit boardwalk",
            "target_model": "flux.3-klein/image",
            "media": media
        });
        let klein_bracketed = json!({
            "references": ["image 1", "image 2"],
            "params": {},
            "prompt": "A warm afternoon photograph of <image 1> walking beside <image 2> along a weathered cedar boardwalk."
        });
        let (klein_ok, klein_calls) = run_enhance_with_mock(
            klein_req.clone(),
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [klein_bracketed.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(klein_calls.len(), 1);
        assert_eq!(
            klein_calls[0].payload["payload"]["schema"]["properties"]["references"]["minItems"],
            json!(2),
            "legacy media mode must lock all selectable media items"
        );
        let klein_out: EnhanceOutput =
            serde_json::from_value(klein_ok.expect("klein legacy media succeeds")).unwrap();
        assert_eq!(
            klein_out.prompt,
            "A warm afternoon photograph of image 1 walking beside image 2 along a weathered cedar boardwalk."
        );
        assert!(!klein_out.prompt.contains("<image 1>"));

        let klein_dropped = json!({
            "references": ["image 1"],
            "params": {},
            "prompt": "A warm afternoon photograph of <image 1> walking alone on a cedar boardwalk."
        });
        let (klein_err, klein_drop_calls) = run_enhance_with_mock(
            klein_req,
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [klein_dropped.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(klein_drop_calls.len(), 2);
        assert!(
            klein_err
                .expect_err("legacy Klein dropping image 2 must refuse")
                .to_string()
                .contains("image 2")
        );

        // 2. Ideogram 4.6 legacy `media` form: native labels inside JSON leaf strings stay bare
        //    `image 1` / `image 2` (NOT `<image 1>`), and dropping a label refuses.
        let ideo_req = json!({
            "prompt": "Place image 1 and image 2 in a ceramic studio",
            "target_model": "ideogram-4-6/generate",
            "media": media
        });
        let ideo_bracketed = json!({
            "references": ["image 1", "image 2"],
            "params": {},
            "prompt": {
                "instruction_caption": {
                    "high_level_instruction": "Compose <image 1> beside <image 2> inside a sunlit pottery studio.",
                    "content_change_instructions": [],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }
        });
        let (ideo_ok, ideo_calls) = run_enhance_with_mock(
            ideo_req.clone(),
            StagedInputs::new(),
            spool.clone(),
            json!({ "texts": [ideo_bracketed.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(ideo_calls.len(), 1);
        let ideo_out: EnhanceOutput =
            serde_json::from_value(ideo_ok.expect("ideogram legacy media succeeds")).unwrap();
        let parsed: Value = serde_json::from_str(&ideo_out.prompt).unwrap();
        assert_eq!(
            parsed["instruction_caption"]["high_level_instruction"],
            json!("Compose image 1 beside image 2 inside a sunlit pottery studio.")
        );
        assert!(!ideo_out.prompt.contains("<image 1>"));

        let ideo_dropped = json!({
            "references": ["image 1"],
            "params": {},
            "prompt": {
                "instruction_caption": {
                    "high_level_instruction": "Place <image 1> inside a sunlit pottery studio.",
                    "content_change_instructions": [],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": []
                }
            }
        });
        let (ideo_err, ideo_drop_calls) = run_enhance_with_mock(
            ideo_req,
            StagedInputs::new(),
            spool,
            json!({ "texts": [ideo_dropped.to_string()], "finish_reason": "stop" }),
        );
        assert_eq!(ideo_drop_calls.len(), 2);
        assert!(
            ideo_err
                .expect_err("legacy Ideogram dropping image 2 must refuse")
                .to_string()
                .contains("image 2")
        );
    }

    #[test]
    fn inferred_character_swap_edit_mode_with_empty_references_retries_and_refuses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let req = json!({
            "prompt": "Swap the dancer in the guide plate with <ashlyn>",
            "target_model": "minimax-h3/edit",
            "prompt_form": "h3_sections",
            "inferable_params": [{
                "name": "edit",
                "type": "choice",
                "choices": ["character_swap", "head_swap", "motion_transfer", "style_transfer"]
            }],
            "available_assets": [
                {
                    "id": "plate",
                    "kind": "video",
                    "role": "edit",
                    "asset": "sha256:vid1",
                    "locked_edit": true,
                    "locked_include": true,
                    "slot_only": true
                },
                {
                    "id": "ashlyn.face",
                    "group": "ashlyn",
                    "kind": "image",
                    "role": "character_face",
                    "asset": "sha256:aaaa"
                },
                {
                    "id": "ashlyn.body",
                    "group": "ashlyn",
                    "kind": "image",
                    "role": "character_body",
                    "asset": "sha256:bbbb"
                }
            ]
        });
        let bad_swap = json!({
            "references": [],
            "params": {},
            "prompt": "integrated_multimodal_description:\n[Shot 1] A dancer moves across a studio."
        });
        let answers = |settings: &str| {
            json!({ "texts": [settings], "finish_reason": "stop", "again": { "texts": [bad_swap.to_string()], "finish_reason": "stop" } })
        };
        let swap = r#"{"edit": "character_swap"}"#;
        let (err, calls) = run_enhance_with_mock(req.clone(), StagedInputs::new(), dir.path().to_path_buf(), answers(swap));
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[1].payload["payload"]["schema"]["properties"]["references"]["minItems"], json!(1), "the grammar asks for somebody to swap in");
        let retry_sys = calls[2].payload["payload"]["system"].as_str().unwrap();
        assert!(
            retry_sys.contains("below required minimum of 1"),
            "retry must cite required min ref for inferred character_swap: {retry_sys}"
        );
        assert!(
            err.expect_err("inferred character_swap with references: [] must refuse")
                .to_string()
                .contains("below required minimum of 1")
        );

        // With nobody to swap in it's no swap.
        let mut nobody = req;
        nobody["available_assets"].as_array_mut().unwrap().truncate(1);
        let (made, calls) = run_enhance_with_mock(nobody, StagedInputs::new(), dir.path().to_path_buf(), answers(swap));
        assert_eq!(calls.len(), 2);
        assert_eq!(made.expect("goes as its tool does")["params"].get("edit"), None);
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
    fn enhance_official_mode_leaves_out_the_shape_its_rewriter_adds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let reply = json!({
            "texts": ["{\"rewritten_prompt\":\"A sweeping panoramic neon skyline.\",\"wh_ratio\":\"16:9\",\"ratio_follow\":\"1:1\"}"],
            "finish_reason": "stop"
        });

        // 1. Nobody has set `aspect_ratio`, and nobody's words asked for one.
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
        assert!(out_infer.params.is_empty());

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
    fn enhance_official_minimax_h3_image_recovers_quotes_and_rejects_broken_json() {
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
        assert!(out.params.is_empty());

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
            err_msg.contains("it isn't one valid JSON object"),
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
            empty_msg.contains("it's empty"),
            "think-only response must report empty output, got {empty_msg}"
        );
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
        //    are no rewrite.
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

    /// An answer with `references`, as Qwen4 gives it.
    fn planned(references: &[&str], prompt: Value) -> String {
        json!({"references": references, "params": {}, "prompt": prompt}).to_string()
    }

    /// Two that must pass at the first go: lines spoken in any language, and a model without a rewriter of its own, asked for that one.
    #[test]
    fn spoken_lines_in_any_language_pass_and_qwen4_stands_in_for_an_official_rewriter() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (mode, prompt, line) in [
            ("qwen4", "Un homme crie « Au revoir, Paris ! » sur un toit, dix secondes, format carré", "[French] Au revoir, Paris !"),
            ("qwen4", "Мужчина говорит: «Привет, я дома!»", "[Russian] Привет, я дома!"),
            ("official", "a man calls: \"Dinner!\"", "[English] Dinner!"),
        ] {
            let rewrite = format!("integrated_multimodal_description: [Shot 1] A man (S1) calls out: <d>{line}</d> He lowers his arms.\n\noverall_soundscape: Wind.\n\nnon_diegetic_music: N/A");
            let (made, calls) = run_enhance_with_mock(
                json!({"prompt": prompt, "mode": mode, "target_model": "minimax-h3/generate", "generate_audio": true}),
                StagedInputs::new(),
                dir.path().to_path_buf(),
                json!({"texts": [planned(&[], json!(rewrite))], "finish_reason": "stop"}),
            );
            let made: EnhanceOutput = serde_json::from_value(made.expect(prompt)).unwrap();
            assert_eq!((made.prompt, made.rewriter.as_str(), made.rewriter_label.as_deref(), made.checkpoint.as_str()), (rewrite, "qwen4", Some("Qwen-4"), default_qwen4_checkpoint()), "{prompt}");
            assert_eq!((calls.len(), calls[0].module.as_str(), calls[0].export.as_str(), calls[0].schema_hash), (1, "_/qwen4", "ask", qwen4_ask_schema_hash()), "{prompt}");
        }
    }

    /// Refused is what the writer got wrong. A card without room for the answer is the machine's failure, in both questions, and says so.
    #[test]
    fn an_answer_that_cant_be_used_is_refused_and_a_full_card_is_not() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ask = |mode: &str, target: &str, settings: Value, answers: Value| {
            let mut request = json!({"prompt": "make the coat in <Picture 1> red", "mode": mode, "target_model": target, "inferable_params": settings});
            if mode == "official" {
                request["media"] = json!([{"slot": 1, "role": "edit", "kind": "image", "label": "<Picture 1>", "asset": "sha256:1111"}]);
            }
            let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), answers);
            (made.map(|made| made["prompt"].as_str().unwrap().to_owned()).map_err(|error| error.to_string()), calls.len())
        };
        let said = |text: &str, finish: &str| json!({"texts": [text], "finish_reason": finish});
        let sound = json!([{"name": "generate_audio", "type": "bool", "default": true}]);
        let mut chosen_then_full = said("{}", "stop");
        chosen_then_full["again"] = said("{\"references\": [], \"pa", "capacity");
        for (mode, target, settings, answer, why, refused, asked) in [
            ("qwen4", "ideogram-4-6/generate", json!([]), said("{\"references\": [], \"pa", "capacity"), "no room for the whole answer", false, 2),
            ("qwen4", "minimax-h3/generate", sound.clone(), said("{\"gene", "capacity"), "no room for the whole answer", false, 1),
            ("qwen4", "minimax-h3/generate", sound, chosen_then_full, "no room for the whole answer", false, 3),
            ("qwen4", "ideogram-4-6/generate", json!([]), said("{\"references\": [], \"pa", "length"), "its token limit", true, 2),
            ("qwen4", "minimax-h3/generate", json!([]), said(&planned(&[], json!("I cannot fulfill this request")), "stop"), "it talks to the person", true, 2),
            ("official", "p-h3-image/generate", json!([]), said("The coat in <Picture 1> is red now, and so is the hat.", "stop"), "form P-H3-Image reads", true, 2),
        ] {
            let (none, calls) = ask(mode, target, settings, answer);
            let none = none.unwrap_err();
            assert!(calls == asked && none.contains(why) && none.contains(AuthorError::REFUSED) == refused, "{target}, asked {calls} times: {none}");
        }
        let edit = "Edit <Picture 1>. Make the coat red. Keep everything else as it is.";
        let mut second = said("The coat in <Picture 1> is red now.", "stop");
        second["again"] = said(edit, "stop");
        assert_eq!(ask("official", "p-h3-image/generate", json!([]), second), (Ok(edit.to_owned()), 2));
    }

    #[test]
    fn a_rewrite_is_in_the_form_its_model_reads_or_there_is_none() {
        let dir = tempfile::tempdir().expect("tempdir");
        let picture = |id: &str, role: &str| json!([{"id": id, "kind": "image", "role": role, "asset": "sha256:1111", "locked_edit": role == "edit", "locked_include": true}]);
        let poster = json!({"high_level_description": "A summer poster.", "compositional_deconstruction": {"background": "A lake.", "elements": []}});
        let edit = json!({"instruction_caption": {"high_level_instruction": "Make the coat in <coat> red.", "content_change_instructions": []}});
        let shot = "integrated_multimodal_description: [Shot 1] A fox crosses a snowy road at dusk.\noverall_soundscape: Wind.\nnon_diegetic_music: N/A";
        let film = "subject_definitions:\n<Subject 1> is the woman in <woman>.\nsummary:\n[reference generation] She waves.\nretention_analysis:\n<Subject 1>: fully_preserved - Her face.\n\
            detailed_description:\n[Shot 1] <Subject 1> waves.\noverall_soundscape:\nN/A\nnon_diegetic_music:\nN/A";
        let (none, coat, woman): (&[&str], &[&str], &[&str]) = (&[], &["coat"], &["woman"]);
        let caption = |words: &str| json!({"expanded_caption": words}).to_string();
        let cases = [
            ("qwen4", "ideogram-4-6/generate", "A poster for a swim club", json!([]), planned(none, poster.clone()), planned(none, json!("A poster for a swim club, with a lake.")), planned(none, json!("A poster for a swim club")), "high_level_description"),
            ("qwen4", "ideogram-4-6/generate", "Make the coat in <coat> red", picture("coat", "edit"), planned(coat, edit), planned(coat, poster), planned(coat, json!("Make the coat in <coat> red")), "instruction_caption"),
            ("qwen4", "minimax-h3/generate", "A fox crosses a road", json!([]), planned(none, json!(shot)), planned(none, json!("A fox crosses a snowy road at dusk.")), planned(none, json!("A fox crosses a road")), "no part under"),
            ("qwen4", "minimax-h3/generate", "<woman> waves", picture("woman", "reference"), planned(woman, json!(film)), planned(woman, json!("[summary]\n<woman> waves at the camera.")), planned(woman, json!("<woman> waves")), "no part under"),
            ("qwen4", "flux.3-klein/image", "a red moth", json!([]), planned(none, json!("A red moth rests on black velvet.")), planned(none, json!("A red moth!")), planned(none, json!("a red moth")), "it only repeats the request"),
            ("official", "minimax-h3-image/generate", "a red moth", json!([]), caption("A red moth rests on black velvet."), caption("a red moth"), caption("A red moth."), "it only repeats the request"),
        ];
        for (mode, target, prompt, assets, right, wrong, echo, why) in cases {
            let ask = |first: &str, again: &str| {
                let request = json!({"prompt": prompt, "mode": mode, "target_model": target, "available_assets": assets, "seed": 41});
                let said = |text: &str| json!({"texts": [text], "finish_reason": "stop"});
                let mut answers = said(first);
                answers["again"] = said(again);
                let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), answers);
                (made.map(|made| serde_json::from_value::<EnhanceOutput>(made).unwrap().prompt).map_err(|error| error.to_string()), calls)
            };
            let (at_once, calls) = ask(&right, &wrong);
            assert_eq!((at_once.is_ok(), calls.len()), (true, 1), "{target}: {at_once:?}");
            let (second, calls) = ask(&wrong, &right);
            assert_eq!((&second, calls.len()), (&at_once, 2), "{target}");
            // Only Qwen4 is told: a model's own rewriter is asked the same with another seed.
            let (first, again) = (&calls[0].payload["payload"], &calls[1].payload["payload"]);
            assert_eq!((again["seed"].as_u64(), again["prompt"] == first["prompt"]), (Some(42), true), "{target}");
            let told = again["system"].as_str().unwrap_or_default().split_once("Reason: ").map(|(_, told)| told);
            assert_eq!(told.map(|told| told.contains(why)), (mode == "qwen4").then_some(true), "{target}: {told:?}");
            for (wrong, why) in [(&wrong, why), (&echo, "it only repeats the request")] {
                let (none, calls) = ask(wrong, wrong);
                let none = none.unwrap_err();
                assert!(calls.len() == 2 && none.contains(AuthorError::REFUSED) && none.contains("gave no usable answer, twice") && none.contains(why), "{target}: {none}");
            }
        }
        // Written in the form by the person, the same words back are fine.
        let request = json!({"prompt": shot, "target_model": "minimax-h3/generate"});
        let (kept, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [planned(none, json!(shot))], "finish_reason": "stop"}));
        assert_eq!((kept.expect("kept")["prompt"].as_str(), calls.len()), (Some(shot), 1));
    }

    /// A prompt that comes as text for a model that reads an object, with its last brackets miscounted.
    #[test]
    fn brackets_miscounted_at_the_end_are_put_right() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ask = |prompt: &str| {
            let request = json!({"prompt": "a chalkboard with tomorrow's weather", "target_model": "ideogram-4-6/image"});
            let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [planned(&[], json!(prompt))], "finish_reason": "stop"}));
            (made.map(|made| serde_json::from_str::<Value>(made["prompt"].as_str().unwrap()).unwrap()).ok(), calls.len())
        };
        let text = r#"{"high_level_description":"A chalkboard displaying tomorrow's weather.","compositional_deconstruction":{"background":"Slate, a \"{\" in chalk.","elements":[{"type":"text","text":"SUN ]","desc":"Loose lettering."}"#;
        let whole: Value = serde_json::from_str(&format!("{text}]}}}}")).unwrap();
        for end in ["]}}", "]}", "]}]}", "]", "", "]}}}", "]}\n"] {
            assert_eq!(ask(&format!("{text}{end}")), (Some(whole.clone()), 1), "{end:?}");
        }
        for broken in [text.replace(r#"chalk.","#, r#"chalk."],"#), text[..text.len() - 6].to_owned()] {
            assert_eq!(ask(&broken), (None, 2), "{broken}");
        }
    }

    /// A prompt that says nothing about size is rewritten by the very question it's always been. One that asks for a shape is rewritten for
    /// that, as if it had been set by hand, and the size it asks for is told to nobody but the render (cl-1806).
    #[test]
    fn what_the_words_do_with_a_clip_is_read_first_and_goes_on_as_its_keyword() {
        let dir = tempfile::tempdir().unwrap();
        let spool = dir.path().join("spool");
        std::fs::create_dir(&spool).unwrap();
        let words = "Mach die Haustür in <Clip> blau";
        let setting = |name: &str, default: bool| json!({"name": name, "type": "bool", "default": default});
        let clip = |role: &str, slot: bool| json!({"id": if slot { "plate" } else { "Clip" }, "kind": "video", "role": role, "asset": "sha256:0123", "mentioned": true, "locked_edit": slot, "locked_include": slot, "slot_only": slot});
        let film = json!({"prompt": words, "target_model": "minimax-h3/generate", "prompt_form": "h3_sections", "available_assets": [clip("reference", false)],
            "inferable_params": [{"name": "duration_s", "type": "float", "min": 5.0, "max": 15.0, "default": 5.0}, setting("generate_audio", true)]});
        let edit = json!({"prompt": "Mach die Haustür in <edit:Clip> blau", "target_model": "minimax-h3/edit", "prompt_form": "h3_sections", "edit_mode": "vfx_edit",
            "available_assets": [clip("edit", true)], "locked_params": {"edit": "vfx_edit"}, "inferable_params": [setting("generate_audio", false)]});
        let ask = |request: &Value, answer: Value| {
            let sections = json!({"integrated_multimodal_description": "[Shot 1] The door is blue.", "overall_soundscape": "Wind.", "non_diegetic_music": "N/A"});
            let mut response = json!({"texts": [json!({"references": [], "params": {}, "prompt": sections}).to_string()], "finish_reason": "stop"});
            if answer != json!("fails") { response["workflow"] = json!({"texts": [answer.to_string()], "finish_reason": "stop"}); }
            let (answer, calls) = run_enhance_with_mock(request.clone(), StagedInputs::new(), spool.clone(), response);
            (serde_json::from_value::<EnhanceOutput>(answer.unwrap()).unwrap().workflow, calls.into_iter().map(|call| call.payload["payload"].clone()).collect::<Vec<_>>())
        };
        let (nothing, plain) = ask(&film, json!("not asked"));
        let (_, typed) = ask(&edit, json!("not asked"));
        assert_eq!((nothing, plain.len(), typed.len()), (None, 2, 2));
        assert_ne!(plain, typed);

        let mut open = film.clone();
        open["workflows"] = json!([{"keyword": "Edit", "does": "Changes something in the clip.", "on": "Clip", "request": edit}]);
        // A new video: the same questions as if nothing had been open, after one that has neither the guide nor much to read.
        let (read, calls) = ask(&open, json!({"keyword": "New", "on": "Clip", "said": ""}));
        assert_eq!((read, &calls[1..]), (Some(WorkflowRead::default()), &plain[..]));
        assert_eq!(calls[0]["prompt"], json!(json!({"prompt": words, "names": {"Clip": "video"}, "clips": ["Clip"]}).to_string()));
        assert!(calls[0]["system"].as_str().unwrap().ends_with("- `Edit`: Changes something in the clip.") && calls[0]["system"].as_str().unwrap().len() < 4500);
        // Its keyword: the same questions as if it had been typed.
        let (read, calls) = ask(&open, json!({"said": "Haustür in <Clip> blau", "keyword": "Edit", "on": "Clip"}));
        assert_eq!((read.unwrap().keyword.as_deref(), &calls[1..]), (Some("Edit"), &typed[..]));
        // Its text fails twice: what's done with the clip holds, with the person's words and why.
        let offer = json!({"said": "Haustür in <Clip> blau", "keyword": "Edit", "on": "Clip"});
        let broken = json!({"texts": ["no plan"], "finish_reason": "stop", "workflow": {"texts": [offer.to_string()], "finish_reason": "stop"}});
        let (answer, _) = run_enhance_with_mock(open.clone(), StagedInputs::new(), spool.clone(), broken.clone());
        let output: EnhanceOutput = serde_json::from_value(answer.unwrap()).unwrap();
        assert_eq!((output.workflow.unwrap().keyword.as_deref(), output.prompt.as_str()), (Some("Edit"), edit["prompt"].as_str().unwrap()));
        assert!(output.unwritten.is_some_and(|why| !why.is_empty()));
        assert!(run_enhance_with_mock(film.clone(), StagedInputs::new(), spool.clone(), broken).0.is_err());
        // Without the person's words for it, or without an answer, it's a new video, and that's said.
        for answer in [json!({"said": "make the door blue", "keyword": "Edit", "on": "Clip"}), json!("fails")] {
            let (read, calls) = ask(&open, answer);
            assert_eq!((read, &calls[1..]), (Some(WorkflowRead { unsure: true, ..Default::default() }), &plain[..]));
        }
    }

    #[test]
    fn size_and_shape_are_read_in_a_question_of_their_own() {
        let dir = tempfile::tempdir().unwrap();
        let spool = dir.path().join("spool");
        std::fs::create_dir(&spool).unwrap();
        let picture = strassen_media::encode_webp_rgba(&vec![90; 1200 * 675 * 4], 1200, 675).unwrap();
        let path = dir.path().join("harbour.webp");
        std::fs::write(&path, &picture).unwrap();
        let digest = format!("sha256:{}", hex::encode(Sha256::digest(&picture)));
        let mut staged = StagedInputs::new();
        staged.insert(ResolvedStagedMedia::from_path(digest.clone(), MediaKind::Image, path));

        let shape = json!({"name": "aspect_ratio", "type": "aspect_ratio", "min_ratio": 0.25, "max_ratio": 4.0});
        let size = json!({"name": "megapixels", "type": "float", "min": 0.5, "max": 4.0, "default": 4});
        let keep = |megapixels: f64| json!({"name": "keep_size", "type": "bool", "default": false, "keeps": {"megapixels": megapixels, "side": 4096}});
        let sizes = json!([shape, size, keep(4.0)]);
        let ask = |prompt: &str, unset: &Value, answer: Value| {
            let request = json!({"prompt": prompt, "target_model": "qwen-image-2/image", "images": [digest], "inferable_params": unset,
                "available_assets": [{"id": "Wide pier", "kind": "image", "role": "edit", "asset": digest, "mentioned": true, "locked_edit": true, "locked_include": true}]});
            let plan = json!({"references": ["Wide pier"], "params": {}, "prompt": "Snow lies on the planks of <Wide pier>."});
            let mut response = json!({"texts": [plan.to_string()], "finish_reason": "stop"});
            if answer != json!("fails") { response["size"] = json!({"texts": [answer.to_string()], "finish_reason": "stop"}); }
            let (answer, calls) = run_enhance_with_mock(request, staged.clone(), spool.clone(), response);
            (json!(serde_json::from_value::<EnhanceOutput>(answer.unwrap()).unwrap().params), calls.into_iter().map(|call| call.payload["payload"].clone()).collect::<Vec<_>>())
        };

        let snow = "Make it snow in <edit:Wide pier>, in the same colours";
        let (params, plain) = ask(snow, &json!([]), Value::Null);
        assert_eq!((params, plain.len()), (json!({}), 1));
        let (params, calls) = ask(snow, &sizes, Value::Null);
        assert_eq!((params, calls.len(), &calls[1]), (json!({}), 2, &plain[0]));
        assert_eq!(calls[0]["prompt"], json!(json!({"prompt": snow, "edits": true}).to_string()));
        assert_eq!(calls[0]["schema"]["anyOf"][1]["required"], json!(["aspect_ratio", "megapixels"]));
        // It's put without a picture and the guide. One that fails, an answer that can't be read and one whose words stand only in a name take no
        // rewrite with them, and set nothing.
        assert!(calls[0].get("images").is_none() && calls[0]["system"].as_str().unwrap().len() < 5000);
        for answer in [json!("fails"), json!("fifteen"), json!({"aspect_ratio": {"said": "Wide", "value": "16:9"}, "megapixels": null})] {
            assert_eq!(ask(snow, &sizes, answer.clone()).0, json!({}), "{answer}");
        }

        // As large as the original, and the same question as without. Not one that's larger than the model makes.
        let original = json!({"aspect_ratio": null, "megapixels": {"said": "same size as the original", "value": "original"}});
        let kept = "Make it snow in <edit:Wide pier>, same size as the original";
        let own = 1200.0 * 675.0 / 1048576.0;
        let (params, calls) = ask(kept, &sizes, original.clone());
        assert_eq!((params, &calls[1]), (json!({"megapixels": own, "keep_size": true}), &ask(kept, &json!([]), Value::Null).1[0]));
        for sizes in [json!([shape, size, keep(0.5)]), json!([shape, size])] {
            assert_eq!(ask(kept, &sizes, original.clone()).0, json!({"megapixels": own}));
        }
        // Another shape can't have it.
        let both = json!({"aspect_ratio": {"said": "square", "value": "1:1"}, "megapixels": original["megapixels"]});
        assert_eq!(ask("Make it snow in <edit:Wide pier>, square, same size as the original", &sizes, both).0, json!({"aspect_ratio": "1:1", "megapixels": own}));

        let (params, calls) = ask("Make it snow in <edit:Wide pier>, square, 2 megapixels", &sizes, json!({"aspect_ratio": {"said": "square", "value": "1:1"}, "megapixels": {"said": "2 megapixels", "value": 2}}));
        assert_eq!((params, calls.len()), (json!({"aspect_ratio": "1:1", "megapixels": 2.0}), 2));
        // The plan is told of the shape just as of one that was set by hand, and of no size.
        let told = calls[1]["prompt"].as_str().unwrap();
        let told: Value = serde_json::from_str(&told[told.find("\n{").unwrap()..]).unwrap();
        assert_eq!((&told["aspect_ratio"], &told["locked_params"]), (&json!("1:1"), &json!({"aspect_ratio": "1:1"})));
        // A width and a height that stand in the words are the shape too. "In 4K" is only a size, here the most the model makes.
        for (words, value, read) in [("1920 x 1080", "1920x1080", json!({"aspect_ratio": "16:9", "megapixels": 1920.0 * 1080.0 / 1048576.0})), ("in 4K", "3840x2160", json!({"megapixels": 4.0}))] {
            assert_eq!(ask(&format!("Make it snow in <edit:Wide pier>, {words}"), &sizes, json!({"aspect_ratio": null, "megapixels": {"said": words, "value": value}})).0, read, "{words}");
        }
    }

    /// H3 reads what it's sent as words, LTX any text: a prompt with the settings in it is asked for again, and then not sent (cl-1844).
    #[test]
    fn a_prompt_with_the_settings_in_it_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ask = |target: &str, prompt: &str| {
            let request = json!({"prompt": "Waves roll onto a beach.", "target_model": target, "inferable_params": [{"name": "duration_s", "type": "float", "min": 1.0, "max": 20.0, "default": 5.0}, {"name": "generate_audio", "type": "bool", "default": true}]});
            let said = |text: String| json!({"texts": [text], "finish_reason": "stop"});
            let mut answers = said("{}".to_owned());
            answers["again"] = said(json!({"references": [], "params": {}, "prompt": prompt}).to_string());
            let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), answers);
            (made.map(|made| made["prompt"].as_str().unwrap().to_owned()).map_err(|error| error.to_string()), calls.len())
        };
        let shot = "integrated_multimodal_description: [Shot 1] Long waves roll onto a wide beach at dusk.\noverall_soundscape: Surf.\nnon_diegetic_music: N/A";
        let words = "Long waves roll onto a wide beach at dusk, foam hissing over the sand.";
        for (target, prompt) in [("minimax-h3/generate", shot), ("ltx-2.5/generate", words)] {
            assert_eq!(ask(target, prompt), (Ok(prompt.to_owned()), 2), "{target}");
            for line in ["generate_audio: false", "`duration_s`: 15", "duration_s = 8"] {
                let (made, calls) = ask(target, &format!("{prompt}\n\n{line}"));
                assert!(calls == 3 && made.as_ref().is_err_and(|why| why.contains("a line with the setting")), "{target} {line}: {made:?}");
            }
        }
        let (made, calls) = ask("ltx-2.5/generate", &json!({"prompt": words, "params": {"duration_s": 8}}).to_string());
        assert!(calls == 3 && made.as_ref().is_err_and(|why| why.contains("it's an object")), "{made:?}");
    }

    /// Two people in one line can't be told apart, and their film would be made from the words as typed: Qwen4 is asked again, and told why.
    #[test]
    fn two_people_in_one_entry_are_asked_for_again() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sheet = |id: &str, group: &str, role: &str| json!({"id": id, "group": group, "kind": "image", "role": role, "asset": "sha256:1111"});
        let request = json!({
            "prompt": "<Aunt Ilse> gives <dario> a letter.", "target_model": "minimax-h3/generate", "prompt_form": "h3_sections",
            "available_assets": [sheet("Aunt Ilse.face", "Aunt Ilse", "character_face"), sheet("Aunt Ilse.body", "Aunt Ilse", "character_body"), sheet("dario.body", "dario", "character_body")],
        });
        let (ilse, dario) = ("<Subject 1> is the woman in <Aunt Ilse.face> and <aunt_ilse.body>.", "<Subject 2> is the man in <dario.body>.");
        let answer = |people: Value| json!({"references": ["Aunt Ilse.face", "Aunt Ilse.body", "dario.body"], "params": {}, "prompt": {
            "subject_definitions": people, "summary": "[reference generation] A letter.", "retention_analysis": ["<Subject 1>: fully_preserved", "<Subject 2>: fully_preserved"],
            "detailed_description": "[Shot 1] <Subject 1> gives <Subject 2> a letter.", "overall_soundscape": "Paper.", "non_diegetic_music": "N/A",
        }}).to_string();
        let answers = json!({"texts": [answer(json!([format!("{ilse} {dario}")]))], "finish_reason": "stop", "again": {"texts": [answer(json!([ilse, dario]))], "finish_reason": "stop"}});
        let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), answers);
        assert!(made.unwrap()["prompt"].as_str().unwrap().starts_with(&format!("subject_definitions:\n{ilse}\n{dario}\n\nsummary:")));
        assert!(calls.len() == 2 && calls[1].payload["payload"]["system"].as_str().unwrap().contains("it isn't clear who is who"));
        assert_eq!(calls[0].payload["payload"]["schema"]["properties"]["prompt"]["anyOf"][0]["properties"]["subject_definitions"]["type"], "array");

        // One known by their face alone mustn't share a line in `retention_analysis` either: they'd get somebody's clothes.
        let face = |id: &str| AvailableAsset { id: format!("{id}.face"), group: Some(id.into()), kind: "image".into(), role: AssetRole::CharacterFace, asset: "sha256:1111".into(), description: None, mentioned: true, locked_edit: false, locked_include: false, slot_only: false, asset_type: None, metadata: Map::new(), raw_ref: None };
        let faces = [face("ilse"), face("dario")];
        let bundle: PromptBundle = serde_json::from_value(json!({"human_prompt": "", "available_assets": faces, "target_model": "minimax-h3/generate", "prompt_form": "h3_sections"})).unwrap();
        let told = |kept: &str| {
            let text = format!("subject_definitions:\n<Subject 1> is <ilse.face>.\n<Subject 2> is <dario.face>.\n\nretention_analysis:\n{kept}\n\ndetailed_description:\n[Shot 1] They wave.");
            tells_people_apart(&PromptBody::Text(text), &bundle, &faces.iter().collect::<Vec<_>>())
        };
        assert!(told("<Subject 1>: her face.\n<Subject 2>: his face.") && !told("<Subject 1> and <Subject 2>: both faces."));
    }

    /// A first frame or a speaker's mark in the wrong place needs no second answer, whatever name the frame's slot has.
    #[test]
    fn a_frame_cited_like_a_picture_and_a_mark_within_a_line_are_put_right() {
        let dir = tempfile::tempdir().expect("tempdir");
        let request = json!({
            "prompt": "She says: \"Hello.\"", "target_model": "minimax-h3/generate", "prompt_form": "h3_sections",
            "available_assets": [{"id": "slot.first_frame", "kind": "image", "role": "first_frame", "asset": "sha256:1111", "locked_include": true, "slot_only": true}],
        });
        let prompt = json!({"integrated_multimodal_description": "[Shot 1] The woman in <slot.first_frame> (S1) says: <d>[English] (S1) Hello.</d>", "overall_soundscape": "Wind.", "non_diegetic_music": "N/A"});
        let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), json!({"texts": [planned(&[], prompt)], "finish_reason": "stop"}));
        assert_eq!(made.unwrap()["prompt"], "integrated_multimodal_description: [Shot 1] The woman in the first frame (S1) says: <d>[English] Hello.</d>\n\noverall_soundscape: Wind.\n\nnon_diegetic_music: N/A");
        assert_eq!(calls.len(), 1);
    }

    /// The settings are asked for by themselves; the plan is then asked for with them given (cl-1844).
    #[test]
    fn the_settings_nobody_set_are_chosen_first_and_the_plan_is_made_for_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ask = |settings: &str| {
            let request = json!({
                "prompt": "Head swap with <r1>.", "target_model": "minimax-h3/edit", "prompt_form": "h3_sections", "seed": 41,
                "available_assets": [
                    {"id": "plate", "kind": "video", "role": "edit", "asset": "sha256:1111", "locked_edit": true, "locked_include": true, "slot_only": true},
                    {"id": "r1", "kind": "image", "role": "reference", "asset": "sha256:2222"}
                ],
                "inferable_params": [
                    {"name": "edit", "type": "choice", "choices": ["head_swap", "vfx_edit"], "default": "vfx_edit"},
                    {"name": "hear_source_audio", "type": "bool", "default": true},
                    {"name": "generate_audio", "type": "bool", "default": false}
                ],
            });
            let said = |text: String| json!({"texts": [text], "finish_reason": "stop"});
            // The main part last and out of place: each by its name, and the prompt has them in H3's order.
            let prompt = json!({
                "subject_definitions": "<Subject 1> is the man in <r1>.", "summary": "[video editing] A head swap.", "retention_analysis": "<Subject 1>: fully_preserved - his head.",
                "overall_soundscape": "His voice.", "non_diegetic_music": "N/A", "detailed_description": "[Shot 1] <Subject 1> sings on.",
            });
            let mut answers = said(settings.to_owned());
            answers["again"] = said(json!({"references": ["r1"], "params": {}, "prompt": prompt}).to_string());
            let (made, calls) = run_enhance_with_mock(request, StagedInputs::new(), dir.path().to_path_buf(), answers);
            (made.map(|made| serde_json::from_value::<EnhanceOutput>(made).unwrap()), calls)
        };
        let shot = "subject_definitions:\n<Subject 1> is the man in <r1>.\n\nsummary:\n[video editing] A head swap.\n\nretention_analysis:\n<Subject 1>: fully_preserved - his head.\n\ndetailed_description:\n[Shot 1] <Subject 1> sings on.\n\noverall_soundscape:\nHis voice.\n\nnon_diegetic_music:\nN/A";
        for settings in [r#"{"edit": "head_swap", "generate_audio": "loud", "steps": 4}"#, "```json\n{\"edit\": \"head_swap\"}\n```", "<think>his head</think>It's {\"edit\": \"head_swap\"}"] {
            let (made, calls) = ask(settings);
            let made = made.unwrap();
            assert_eq!((made.prompt.as_str(), made.params), (shot, BTreeMap::from([("edit".to_owned(), json!("head_swap"))])), "{settings}");
            assert_eq!(calls.len(), 2);
            let (first, second) = (&calls[0].payload["payload"], &calls[1].payload["payload"]);
            assert!(first["system"].as_str().unwrap().contains("- edit (choice, choices: head_swap | vfx_edit"));
            assert!(first["schema"]["properties"]["edit"].is_object() && first["schema"]["properties"].get("prompt").is_none());
            let (system, asked) = (second["system"].as_str().unwrap(), second["prompt"].as_str().unwrap());
            assert!(!system.contains("the settings alone") && first["system"].as_str().unwrap().starts_with(system.trim_end()));
            for given in ["\"edit_mode\": \"head_swap\"", "\"hear_source_audio\": true", "\"generate_audio\": false"] {
                assert!(asked.contains(given) && !first["prompt"].as_str().unwrap().contains(given), "{given}: {asked}");
            }
            assert_eq!(second["schema"]["properties"]["params"]["properties"], json!({}), "nothing is left to choose");
            assert_eq!(second["schema"]["properties"]["prompt"]["required"], json!(h3_sections::REF2VA_SECTIONS), "an edit has all six");
            assert!(asked.contains("- plate (kind: video") && asked.contains("- <r1> (") && !asked.contains("<plate>"), "in brackets stands only what may be cited: {asked}");
        }
        // Nothing to choose, or no answer to it, twice: as the tool does by itself.
        for (settings, asked) in [("{}", 0), ("I'd say a head swap.", 1)] {
            let (made, calls) = ask(settings);
            assert_eq!(calls[1..].iter().filter(|call| call.payload["payload"]["system"].as_str().unwrap().contains("the settings alone")).count(), asked, "{settings}");
            assert!(made.unwrap().params.is_empty(), "{settings}");
        }
    }
}
