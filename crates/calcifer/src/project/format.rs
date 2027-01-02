//! The project's boxes as Calcifer reads them (design/tools.md): each box a name, the tool that makes it, its fields, the file you approved,
//! and words for whatever mentions it. The platform reads `tool`, `approved`, `description`, `models`, `lora` and `<name>` in any text, and
//! knows no field's meaning, but for the reserved package `cozy`, which it runs itself. Every other key is a field: the binder gives it to
//! the tool by its type, and it counts in the key. What one box gets wrong is said, and that box does the best it can.
mod character;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

use api::{
    canonical_prompt::EnhancerMode,
    error::{Error, Kind},
    calcifer::project::{Read, Timeline, Warning, WrittenBy},
    calcifer::tool::EDIT,
};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    written::Written,
    folder::{self, Files, Folder, Lock},
    graph::{self, Graph, SELF, as_name, can_take, edits, is_name, mentions, mentions_in, mentions_replaced, name_key, version_of},
};

/// The name that cancels every asset's work.
pub(crate) const ALL: &str = "all";
/// What the platform reads of an asset. Any other key is an input.
const PLATFORM: [&str; 15] = ["tool", "approved", "description", "models", "lora", NODE_KIND, ASSET_TYPE, VIDEO_TIMELINE, SCENE, SELECTED_VERSION, SELECTED_VERSION_ID, STARRED, ENHANCED, REWRITER, DRAFTS];
/// What's said of what a newer Cozy wrote.
const UPDATE: &str = "Update Cozy to use it.";
/// What goes on a function's first call, beside its input.
const MADE: [&str; 2] = ["models", "lora"];
pub(super) const KINDS: [&str; 3] = ["image", "video", "audio"];
/// What a text asset holds, and what it is.
pub(super) const TEXT: &str = "text";
/// Persistent container identity; this is project metadata, never a tool input.
pub(super) const NODE_KIND: &str = "node_kind";
/// Semantic asset category (`character`, `prop`, `environment`); project metadata, never a tool input.
pub(super) const ASSET_TYPE: &str = "asset_type";
/// An editable plan on a video, independent of the model used to make a take.
pub(super) const VIDEO_TIMELINE: &str = "video_timeline";
/// A box's Scene (`scene_plan`), and the kind of box that holds one.
pub(super) const SCENE: &str = super::scene_plan::FIELD;
/// A cutout an earlier Cozy cached on a version (automatic BiRefNet, removed by xs-261): no input, sent only when a mention names it.
pub(super) const CLEANED: &str = "cleaned";
/// The exact current media version, independently of whether two versions contain identical bytes.
pub(super) const SELECTED_VERSION: &str = "selected_version";
pub(super) const SELECTED_VERSION_ID: &str = "selected_version_id";
/// A person's star on an asset, to find it again (cl-892): no input, so it's in no key.
pub(super) const STARRED: &str = "starred";
/// What the box's next takes would be made of (`draft_takes`): in no key, as a take is made of what the box says.
pub(super) const DRAFTS: &str = "drafts";
/// Per-model enhanced prompt map (`enhanced[model_key] -> { prompt, negative_prompt }`).
pub(super) const ENHANCED: &str = "enhanced";
/// Optional prompt rewriter override (`"native"` or explicit model ref; absent/null means default Qwen-4).
pub(super) const REWRITER: &str = "rewriter";
/// Primary positive prompt field names recognized by `Doc` without a loaded tool schema.
pub(super) const PRIMARY_PROMPT_FIELDS: [&str; 1] = [PROMPT];
/// Negative prompt field name recognized by `Doc` and `Binder`.
pub(super) const NEGATIVE_PROMPT_FIELD: &str = "negative_prompt";

/// Per-model Enhanced draft stored under `enhanced[model_key]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EnhancedPrompt {
    pub prompt: Option<String>,
    pub negative_prompt: Option<String>,
    /// The box shows this draft instead of Original, so a render sends it while `basis` holds.
    pub active: bool,
    /// The `Doc::basis` of the Original and references it was written from.
    pub basis: Option<String>,
    /// Resolved enhancer id (`"native"`, `"qwen4"`, or explicit model ref; `cl-1425`).
    pub rewriter: Option<String>,
    /// Human-readable enhancer label (`"MiniMax-H3-Image PE"`, `"Qwen-4"`, ...; `cl-1425`).
    pub rewriter_label: Option<String>,
    /// Exact enhancer checkpoint ref used for provenance (`cl-1425`).
    pub checkpoint: Option<String>,
    /// Whether this enhanced prompt came from a warm/joined speculative preparation (`cl-1426`).
    pub reused: Option<bool>,
    /// Preparation latency in milliseconds (`cl-1425` / `cl-1426`).
    pub timing_ms: Option<u64>,
    /// Invocation parameters inferred by the enhancer for user-unset inferable fields (`xs-291`).
    pub inferred_params: BTreeMap<String, Value>,
    /// The workflow the enhancer chose for words that name none (`cl-1912`).
    pub workflow: Option<::api::workflow::WorkflowChoice>,
    /// Semantic reference IDs chosen by the enhancer (`cl-1851`).
    pub selected_references: Vec<String>,
    /// Semantic reference IDs omitted by the enhancer (`cl-1851`).
    pub omitted_references: Vec<String>,
    /// Semantic reference IDs explicitly pinned by the user (`locked_include: true`, `cl-1851`).
    pub pinned_references: Vec<String>,
}

impl EnhancedPrompt {
    pub(crate) fn prompt_non_empty(&self) -> Option<&str> {
        self.prompt.as_deref().filter(|s| !s.trim().is_empty())
    }

    pub(crate) fn negative_non_empty(&self) -> Option<&str> {
        self.negative_prompt.as_deref().filter(|s| !s.trim().is_empty())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.prompt_non_empty().is_none() && self.negative_non_empty().is_none()
    }

    /// Only the assistant writes one as it plans (`vlm_routes::keep_expansion`).
    pub(crate) fn by(&self) -> WrittenBy {
        if self.basis.as_deref().is_some_and(|basis| basis.starts_with(PLANNED)) { WrittenBy::Assistant } else { WrittenBy::Rewriter }
    }

    /// Whether it's sent while `mode` rewrites prompts, once it holds. The assistant's goes with any but `off`: it's no rewrite, somebody asked for it.
    pub(crate) fn goes_with(&self, mode: &EnhancerMode) -> bool {
        *mode != EnhancerMode::Off && (self.by() == WrittenBy::Assistant || self.rewriter.as_deref() == Some(mode.as_str()))
    }

    pub(crate) fn to_value(&self) -> Value {
        let mut map = Map::new();
        if let Some(prompt) = self.prompt_non_empty() {
            map.insert("prompt".to_owned(), json!(prompt.trim_end()));
        }
        if let Some(neg) = self.negative_non_empty() {
            map.insert(NEGATIVE_PROMPT_FIELD.to_owned(), json!(neg.trim_end()));
        }
        if self.active {
            map.insert(ACTIVE.to_owned(), json!(true));
        }
        if let Some(basis) = &self.basis {
            map.insert(BASIS.to_owned(), json!(basis));
        }
        if let Some(rewriter) = self.rewriter.as_deref().filter(|s| !s.trim().is_empty()) {
            map.insert("rewriter".to_owned(), json!(rewriter));
        }
        if let Some(label) = self.rewriter_label.as_deref().filter(|s| !s.trim().is_empty()) {
            map.insert("rewriter_label".to_owned(), json!(label));
        }
        if let Some(ckpt) = self.checkpoint.as_deref().filter(|s| !s.trim().is_empty()) {
            map.insert("checkpoint".to_owned(), json!(ckpt));
        }
        if let Some(reused) = self.reused {
            map.insert("reused".to_owned(), json!(reused));
        }
        if let Some(ms) = self.timing_ms {
            map.insert("timing_ms".to_owned(), json!(ms));
        }
        if !self.inferred_params.is_empty() {
            map.insert("inferred_params".to_owned(), json!(self.inferred_params));
        }
        if let Some(workflow) = &self.workflow {
            map.insert("workflow".to_owned(), json!(workflow));
        }
        if !self.selected_references.is_empty() {
            map.insert("selected_references".to_owned(), json!(self.selected_references));
        }
        if !self.omitted_references.is_empty() {
            map.insert("omitted_references".to_owned(), json!(self.omitted_references));
        }
        if !self.pinned_references.is_empty() {
            map.insert("pinned_references".to_owned(), json!(self.pinned_references));
        }
        Value::Object(map)
    }
}

/// `enhanced[model_key].active`: the box shows the draft, not Original.
const ACTIVE: &str = "active";
pub(super) const BY: &str = "by";
/// How the basis of an expansion written with a plan begins (`Doc::planned_basis`).
const PLANNED: &str = "plan:";
/// `enhanced[model_key].basis`: what the draft was written from (`Doc::basis`).
const BASIS: &str = "basis";

/// Ends the basis of a box whose megapixels are set by hand. Nobody read those from its words, so given back to Auto it needs another rewrite.
/// One written before they were set stands: no words differ for them (cl-1806).
const SIZED: &str = "+sized";

/// Whether a rewrite written from `held` is one of what the box says `now`. One that was saved without a length and sound stands whatever they
/// are: else finished takes of it would look outdated, and rendered again they'd be other videos (xs-291).
pub(super) fn basis_holds(held: Option<&str>, now: Option<&str>) -> bool {
    let without = |part: &str| now.and_then(|now| Some(now.split_once(part)?.0));
    held == now || held.is_some() && (held == without("+") || held == without(SIZED))
}

/// The rewrites somebody sends. A field that this Cozy doesn't know is a slip there, and said.
pub(super) fn enhanced_map(value: Option<&Value>) -> Result<BTreeMap<String, EnhancedPrompt>, Error> {
    let mut out = BTreeMap::new();
    let Some(value) = value.filter(|value| !value.is_null()) else { return Ok(out) };
    let Some(entries) = value.as_object() else {
        return Err(invalid(
            ENHANCED,
            "enhanced must be an object mapping model keys to { prompt, negative_prompt }.".into(),
        ));
    };
    for (model_key, entry) in entries {
        if model_key.trim().is_empty() {
            return Err(invalid(ENHANCED, "enhanced model keys must be non-empty strings.".into()));
        }
        let mut unknown = vec![];
        let rewrite = rewrite_in(model_key, entry, &mut unknown)?;
        if let Some(said) = unknown.pop() {
            return Err(invalid(ENHANCED, said));
        }
        out.extend(rewrite.map(|rewrite| (model_key.clone(), rewrite)));
    }
    Ok(out)
}

/// The rewrites a box holds, as far as this Cozy can read them, and the models of those it can't: a newer one may have written them (cl-1692).
pub(super) fn enhanced_held(value: Option<&Value>) -> (BTreeMap<String, EnhancedPrompt>, Vec<String>) {
    let (mut out, mut unread) = (BTreeMap::new(), vec![]);
    for (model_key, entry) in value.and_then(Value::as_object).into_iter().flatten() {
        match rewrite_in(model_key, entry, &mut vec![]) {
            Ok(rewrite) => out.extend(rewrite.map(|rewrite| (model_key.clone(), rewrite))),
            Err(_) => unread.push(model_key.clone()),
        }
    }
    (out, unread)
}

/// `next`, a box's rewrites, written over those it `held`, with what a newer Cozy said of each that's still the same rewrite.
pub(super) fn enhanced_over(held: &Value, mut next: Value) -> Value {
    let known = enhanced_to_value(&enhanced_held(Some(held)).0);
    for (model_key, next) in next.as_object_mut().into_iter().flatten() {
        if let (Some(was), Some(known)) = (held.get(model_key), known.get(model_key))
            && known.get("prompt") == next.get("prompt")
        {
            super::unknown::keep(was, known, next);
        }
    }
    // Nobody could send one that isn't read here.
    if let Some(next) = next.as_object_mut() {
        for model_key in enhanced_held(Some(held)).1 {
            next.entry(&model_key).or_insert_with(|| held[&model_key].clone());
        }
    }
    next
}

/// One rewrite, None for an empty one that isn't shown, and in `unknown` what's said of its fields that this Cozy doesn't know.
fn rewrite_in(model_key: &str, entry: &Value, unknown: &mut Vec<String>) -> Result<Option<EnhancedPrompt>, Error> {
    if entry.is_null() {
        return Ok(None);
    }
    let Some(fields) = entry.as_object() else {
        return Err(invalid(
            ENHANCED,
            format!("enhanced.{model_key} must be an object with optional prompt and negative_prompt strings."),
        ));
    };
    let mut ep = EnhancedPrompt::default();
    for (k, v) in fields {
        match k.as_str() {
            "prompt" => match v {
                Value::Null => {}
                Value::String(s) => {
                    if !s.trim().is_empty() {
                        ep.prompt = Some(s.trim_end().to_owned());
                    }
                }
                _ => {
                    return Err(invalid(
                        ENHANCED,
                        format!("enhanced.{model_key}.prompt must be a string or null."),
                    ));
                }
            },
            "negative_prompt" => match v {
                Value::Null => {}
                Value::String(s) => {
                    if !s.trim().is_empty() {
                        ep.negative_prompt = Some(s.trim_end().to_owned());
                    }
                }
                _ => {
                    return Err(invalid(
                        ENHANCED,
                        format!("enhanced.{model_key}.negative_prompt must be a string or null."),
                    ));
                }
            },
            // Said of it as it's read (`EnhancedPrompt::by`), and never kept.
            BY => {}
            ACTIVE => match v {
                Value::Null => {}
                Value::Bool(on) => ep.active = *on,
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.active must be true, false or null."))),
            },
            BASIS => match v {
                Value::Null => {}
                Value::String(basis) if !basis.trim().is_empty() => ep.basis = Some(basis.trim().to_owned()),
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.basis must be a string or null."))),
            },
            "rewriter" => match v {
                Value::Null => {}
                Value::String(s) if !s.trim().is_empty() => ep.rewriter = Some(s.trim().to_owned()),
                Value::String(_) => {}
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.rewriter must be a string or null."))),
            },
            "rewriter_label" => match v {
                Value::Null => {}
                Value::String(s) if !s.trim().is_empty() => ep.rewriter_label = Some(s.trim().to_owned()),
                Value::String(_) => {}
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.rewriter_label must be a string or null."))),
            },
            "checkpoint" => match v {
                Value::Null => {}
                Value::String(s) if !s.trim().is_empty() => ep.checkpoint = Some(s.trim().to_owned()),
                Value::String(_) => {}
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.checkpoint must be a string or null."))),
            },
            "reused" => match v {
                Value::Null => {}
                Value::Bool(b) => ep.reused = Some(*b),
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.reused must be a boolean or null."))),
            },
            "timing_ms" => match v {
                Value::Null => {}
                Value::Number(n) if n.as_u64().is_some() => ep.timing_ms = n.as_u64(),
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.timing_ms must be an integer or null."))),
            },
            "inferred_params" => match v {
                Value::Null => {}
                Value::Object(obj) => {
                    for (pk, pv) in obj {
                        if !pk.trim().is_empty() && !pv.is_null() {
                            ep.inferred_params.insert(pk.clone(), pv.clone());
                        }
                    }
                }
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.inferred_params must be an object or null."))),
            },
            "workflow" => match v {
                Value::Null => {}
                chosen => {
                    ep.workflow = Some(serde_json::from_value(chosen.clone()).map_err(|_| {
                        invalid(ENHANCED, format!("enhanced.{model_key}.workflow must be an object with a keyword, or null."))
                    })?);
                }
            },
            "selected_references" | "omitted_references" | "pinned_references" => match v {
                Value::Null => {}
                Value::Array(items) => {
                    let target = match k.as_str() {
                        "selected_references" => &mut ep.selected_references,
                        "omitted_references" => &mut ep.omitted_references,
                        _ => &mut ep.pinned_references,
                    };
                    for item in items {
                        let Some(s) = item.as_str().map(str::trim) else {
                            return Err(invalid(
                                ENHANCED,
                                format!("enhanced.{model_key}.{k} must be an array of strings or null."),
                            ));
                        };
                        if !s.is_empty() && !target.iter().any(|held| held == s) {
                            target.push(s.to_owned());
                        }
                    }
                }
                _ => return Err(invalid(ENHANCED, format!("enhanced.{model_key}.{k} must be an array of strings or null."))),
            },
            // Fields earlier builds stored: pre-#5100 `beats`, and `manual` on a rewrite edited by hand (cl-1476).
            // Ignore and drop them on read so existing projects open cleanly instead of failing `Doc::of`.
            "beats" | "manual" => {}
            other => unknown.push(format!("enhanced.{model_key} has unknown field `{other}`.")),
        }
    }
    // A shown draft emptied by hand stays shown: the box shows it, and Original's words go.
    Ok((!ep.is_empty() || ep.active).then_some(ep))
}

pub(crate) fn enhanced_to_value(map: &BTreeMap<String, EnhancedPrompt>) -> Value {
    let obj: Map<String, Value> = map
        .iter()
        .filter(|(_, ep)| !ep.is_empty() || ep.active)
        .map(|(k, ep)| (k.clone(), ep.to_value()))
        .collect();
    Value::Object(obj)
}

pub(super) fn node_kind(value: Option<&Value>) -> Result<Option<&str>, Error> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(kind)) if kind == "video_edit" => Ok(Some("video")),
        Some(Value::String(kind)) if matches!(kind.as_str(), "text" | "image" | "video" | "audio" | SCENE) => Ok(Some(kind)),
        _ => Err(invalid("node_kind", "node_kind must be text, image, video, audio or scene.".into())),
    }
}

pub(super) fn asset_type(value: Option<&Value>) -> Result<Option<&'static str>, Error> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(kind)) => match kind.trim().to_ascii_lowercase().as_str() {
            "character" => Ok(Some("character")),
            "prop" => Ok(Some("prop")),
            "environment" => Ok(Some("environment")),
            _ => Err(invalid(ASSET_TYPE, "asset_type must be character, prop or environment.".into())),
        },
        _ => Err(invalid(ASSET_TYPE, "asset_type must be character, prop or environment.".into())),
    }
}

pub(super) fn selected_version(value: Option<&Value>) -> Result<Option<u32>, Error> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().and_then(|number| u32::try_from(number).ok()).filter(|number| *number > 0)
            .map(Some).ok_or_else(|| invalid(SELECTED_VERSION, "selected_version must be a version number above 0.".into())),
    }
}

pub(super) fn selected_version_id(value: Option<&Value>) -> Result<Option<String>, Error> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(id)) if !id.trim().is_empty() => Ok(Some(id.clone())),
        Some(_) => Err(invalid(SELECTED_VERSION_ID, "selected_version_id must be a non-empty string.".into())),
    }
}

pub(super) fn rewriter_choice(value: Option<&Value>) -> Result<Option<String>, Error> {
    let refused = |value: &Value| invalid(REWRITER, format!("rewriter is off, qwen4, native or null, not {value}: off sends the prompt as you wrote it"));
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let lower = trimmed.to_ascii_lowercase();
            match lower.as_str() {
                "auto" | "default" => Ok(None),
                "off" | "raw" | "none" => Ok(Some("off".to_owned())),
                "native" | "official" => Ok(Some(lower)),
                "qwen4" | "qwen-4" | "_/prompt-enhancer/enhance" | "prompt-enhancer/enhance" => {
                    Ok(Some("qwen4".to_owned()))
                }
                _ if matches!(EnhancerMode::parse_lenient(trimmed), Some(EnhancerMode::Custom(_))) => {
                    Ok(Some(trimmed.to_owned()))
                }
                _ => Err(refused(&json!(raw))),
            }
        }
        // How YAML 1.1 reads `rewriter: off`.
        Some(Value::Bool(false)) => Ok(Some("off".to_owned())),
        Some(value) => Err(refused(value)),
    }
}

fn model_ref_of(entry: &Value) -> Option<String> {
    match entry {
        Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Value::Object(obj) => obj
            .get("ref")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        _ => None,
    }
}

/// The slots of `callable` that a box's `models` choose for. A slot's own default, which a box may hold too, is no choice.
pub(crate) fn slots_chosen<'a>(made: &'a Map<String, Value>, callable: &'a api::interface::Callable) -> impl Iterator<Item = &'a str> {
    let models = made.get("models").and_then(Value::as_object).into_iter().flatten();
    models.filter_map(|(slot, held)| {
        let default = callable.models.iter().find(|own| own.param == api::model_ref::slot_leaf(slot)).and_then(|own| own.default.as_deref());
        let other = held.get("ref").and_then(Value::as_str).is_some_and(|held| default.is_none_or(|default| held != default && default.split_once('@').map(|(model, _)| model) != Some(held)));
        let lora = held.get("lora").and_then(Value::as_array).is_some_and(|lora| !lora.is_empty());
        (other || lora).then_some(slot.as_str())
    })
}

/// Extracts the explicit primary checkpoint/model reference from a box's `models` field,
/// ignoring auxiliary slots (`vae`, `lora`, `controlnet`, `text_encoder`, `clip`, `mmproj`, etc.).
pub(crate) fn primary_model_ref(models_field: Option<&Value>) -> Option<String> {
    let models = models_field?;
    if let Some(direct) = model_ref_of(models) {
        return Some(direct);
    }
    let Value::Object(map) = models else {
        return None;
    };
    let mut entries: Vec<(&str, String)> = map
        .iter()
        .filter_map(|(slot, entry)| Some((slot.as_str(), model_ref_of(entry)?)))
        .collect();
    entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    ::api::model_ref::find_primary_slot(&entries, |(slot, _)| *slot).map(|(_, model)| model.clone())
}

fn plain_tool_id(tool: &str) -> &str {
    let trimmed = tool.trim();
    let without_release = trimmed.split('@').next().unwrap_or(trimmed).trim();
    without_release
        .strip_prefix("_/")
        .or_else(|| without_release.strip_prefix("local/"))
        .unwrap_or(without_release)
        .trim()
}

/// Deterministic per-model key (`<tool>` or `<tool>@<checkpoint>`).
pub(crate) fn model_key(tool: &str, models_field: Option<&Value>) -> String {
    let plain_tool = plain_tool_id(tool);
    if plain_tool.is_empty() {
        return String::new();
    }
    if let Some(raw_model) = primary_model_ref(models_field) {
        let slug = raw_model.trim().split('@').next().unwrap_or(raw_model.trim()).trim();
        if !slug.is_empty() {
            return format!("{plain_tool}@{slug}");
        }
    }
    plain_tool.to_owned()
}
/// The reserved package Calcifer runs itself.
const COZY: &str = "cozy";
const FRAME: &str = "cozy/frame";
/// A box's primary prompt field for its tool.
pub(super) const PROMPT: &str = "prompt";
/// What `cozy` reads of an edit or a frame.
const TOOL_INPUTS: [&str; 7] = ["tracks", "fps", "aspect_ratio", "framing", "resolution", "video", "at"];

/// Whether `tool` names what Calcifer makes itself: a function of the package `cozy`
/// (excluding `cozy/auto`, which routes to a concrete generative tool at render time).
pub(crate) fn made_here(tool: &str) -> bool {
    let tool = tool.trim();
    if api::calcifer::tool::is_auto(tool) {
        return false;
    }
    let path = api::target::written_as_path(tool) || tool.ends_with(".py");
    !path && tool.split(['@', '/']).find(|part| *part != "_") == Some(COZY)
}

/// What a box of `plain` is: what its function makes, as its interface last said, else what its model does.
pub(super) fn tool_kind(lock: &Lock, plain: &str, node_kind: Option<&str>) -> Option<&'static str> {
    let made = lock.makes.get(plain).map(String::as_str).or_else(|| super::workflows::makes(lock, plain, node_kind))?;
    KINDS.iter().copied().find(|known| *known == made)
}

/// What `plain` makes, if Calcifer makes it: `cozy/edit` a video, `cozy/frame` a picture.
pub(super) fn kind_made_here(plain: &str) -> Option<&'static str> {
    match plain {
        EDIT => Some("video"),
        FRAME => Some("image"),
        _ => None,
    }
}

/// A new project's boxes: a short film that renders as it stands.
pub(crate) fn starter() -> Written {
    const SHEET: &str = "The whole body from the front on the left, with nothing added to the body described and no ground under it. On the right, the same character has been spun a half turn, at the same size, so its back faces the viewer and nothing on its front can be seen. Two separate views, with no text.";
    let boxed = |name: &str, fields: Vec<(&str, Value)>| super::written::Boxed { name: name.to_owned(), fields: fields.into_iter().map(|(field, value)| (field.to_owned(), value)).collect(), ..Default::default() };
    let still = |name: &str, description: &str, prompt: String| boxed(name, vec![
        ("tool", json!("qwen-image-2/image")), ("aspect_ratio", json!("16:9")), ("prompt", json!(prompt)), ("description", json!(description)),
    ]);
    let character = |name: &str, description: &str| still(name, description, format!("<style> {description} {SHEET}"));
    let shot = |name: &str, duration_s: u64, summary: &str, description: &str, soundscape: &str| boxed(name, vec![
        ("tool", json!("minimax-h3/generate")),
        ("aspect_ratio", json!("16:9")),
        ("duration_s", json!(duration_s)),
        ("prompt", json!(format!("<style>\n[summary]\n{summary}\n\n[detailed_description]\n{description}\n\n[overall_soundscape]\n{soundscape}"))),
    ]);
    let coast = "A volcanic coast under a storm sky, with a dark sea on the left, lava cliffs on the right, and a small white crater city far away at the center.";
    let boxes = vec![
        boxed("style", vec![("text", json!("High-quality Unreal Engine graphics in a bright, hand-painted, cel-shaded anime style."))]),
        character("kyogre", "Kyogre, the colossal blue whale-like legendary Pokémon with huge fins, no legs, and glowing red lines."),
        character("groudon", "Groudon, the colossal red legendary Pokémon with grey stone plates and huge claws."),
        still("coast", coast, format!("<style> {coast}")),
        boxed("edit", vec![("tool", json!("cozy/edit")), ("fps", json!(24)), ("tracks", json!([{"clips": ["<awaken>", "<erupt>", "<clash>"]}]))]),
        shot(
            "awaken",
            6,
            "<kyogre> bursts out of the stormy sea of <coast>.",
            "A wide shot from the water's edge looks out over the stormy sea of <coast>, with lightning flickering behind the clouds. The water bulges at the center of the frame, and <kyogre> bursts out of it, facing right, with sheets of white water pouring off its fins. The camera tilts up at slow speed as heavy rain starts to fall.",
            "Howling wind, crashing waves, and rolling thunder.",
        ),
        shot(
            "erupt",
            6,
            "<groudon> claws its way out of the lava cliffs of <coast> and roars.",
            "A wide shot from the rocks looks up at the lava cliffs of <coast>. The rock face cracks at the center of the frame, and <groudon> claws its way out, lava sliding off its stone plates in glowing strings. It rears up and roars toward the left. The camera pushes in at slow speed and shakes with each step.",
            "Cracking rock, hissing lava, heavy footfalls, and a deep roar.",
        ),
        shot(
            "clash",
            15,
            "<kyogre> and <groudon> fight on <coast> in one continuous shot with no cuts.",
            "A wide shot shows <kyogre> in the surf on the left, facing right, and <groudon> on the rocks on the right, facing left. <kyogre> surges forward and fires a thick column of water across the frame, bursting into white steam against the stone plates of <groudon>. <groudon> answers with a wide torrent of orange fire across the surf as <kyogre> erupts from the water at the shoreline; the two crash together chest to chest, sending a wall of water and steam rushing toward the camera.",
            "Crashing surf, roaring fire, bursts of steam, and deep impacts.",
        ),
    ];
    Written { head: vec![], boxes }
}

/// One asset as its box says it, after defaults.
#[derive(PartialEq)]
pub(crate) struct Asset {
    pub name: String,
    /// Its box's stable identity (`Boxed::id`), when the document stores one: what finds the row a delete of it set aside.
    pub id: String,
    /// What its file is: what it holds or last made, else what its tool's interface last said, else a picture. No more than what to call it.
    pub kind: String,
    /// Explicit container identity, preserved independently of its selected tool.
    pub node_kind: Option<String>,
    /// Semantic asset category (`character`, `prop`, `environment`), when tagged.
    pub asset_type: Option<String>,
    pub video_timeline: Option<Value>,
    pub scene: Option<Value>,
    /// The exact version selected by navigation; `pin` retains compatibility with existing file pins.
    pub selected_version: Option<u32>,
    /// Stable take identity paired with `selected_version` so pins survive offline renumbering cleanly.
    pub selected_version_id: Option<String>,
    /// Whether anything said that.
    pub tool_makes: bool,
    /// What makes it, as the memo holds it: no release, no root namespace, and local code by its directory's name.
    pub tool: Option<String>,
    /// What makes it, as its box says it.
    pub target: String,
    /// Its `models` and `lora`, after defaults.
    pub made: Map<String, Value>,
    /// Its inputs, after defaults, each mention of a text asset replaced by its words: what its function is given.
    pub inputs: Map<String, Value>,
    /// Its inputs as its box says them, when that isn't `inputs`: what the page shows, and what its key holds.
    pub written: Option<Map<String, Value>>,
    /// What its box says, where its words asked for a function (`workflows`): `target` and the fields above are that function's then.
    pub said: Option<super::workflows::Said>,
    /// The function that runs, and why. None: this project knows no workflows of what makes it.
    pub runs: Option<api::workflow::Runs>,
    /// Its prompt where no language model writes one.
    pub told: Option<String>,
    /// Why its words can't be made, and what to do.
    pub refused: Option<(String, Option<String>)>,
    /// Per-model Enhanced drafts (`enhanced[model_key] -> { prompt, negative_prompt, active, basis }`), as authored.
    pub enhanced: BTreeMap<String, EnhancedPrompt>,
    /// Optional prompt rewriter override (`"native"` or explicit model reference; `None` = default Qwen-4).
    pub rewriter: Option<String>,
    /// `shown_enhanced()` after `<text_box>` mention inlining, when that differs.
    pub shown_enhanced_inlined: Option<EnhancedPrompt>,
    /// The text assets `inputs` took in, those they mention too: each is a part of its key, as a read is.
    pub inlined: Vec<usize>,
    /// A text asset's words: what a mention of it says, in place.
    pub text: Option<String>,
    /// The inputs it wrote itself.
    pub own: BTreeSet<String>,
    /// The words for whatever mentions it.
    pub description: String,
    /// `approved`: the sha256 it holds. Its tool and inputs stay in its box.
    pub pin: Option<String>,
    /// `starred: true`.
    pub starred: bool,
    /// It has no operation: no `tool` that can make it, or its box says nothing.
    pub hollow: bool,
    /// What it reads, in the order its text mentions them.
    pub reads: Vec<Reading>,
}

impl Asset {
    /// Deterministic per-model key for this asset's currently selected tool and primary checkpoint.
    pub(crate) fn active_model_key(&self) -> Option<String> {
        let tool = self.holds()?;
        if made_here(tool) {
            return None;
        }
        let key = model_key(tool, self.made_said().get("models"));
        (!key.is_empty()).then_some(key)
    }

    /// The box says its prompt goes as written, whatever Settings say.
    pub(crate) fn skips_rewrite(&self) -> bool {
        self.rewriter.as_deref().and_then(EnhancerMode::parse_lenient) == Some(EnhancerMode::Off)
    }

    /// The active model's Enhanced draft when the box shows it instead of Original (raw, un-inlined).
    pub(crate) fn shown_enhanced(&self) -> Option<&EnhancedPrompt> {
        let key = self.active_model_key()?;
        self.enhanced.get(&key).filter(|ep| ep.active && !ep.is_empty())
    }

    /// `shown_enhanced()` with `<text_box>` mentions inlined.
    pub(crate) fn shown_enhanced_effective(&self) -> Option<&EnhancedPrompt> {
        self.shown_enhanced_inlined.as_ref().or_else(|| self.shown_enhanced())
    }
}

/// One thing a text reads.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Reading {
    pub asset: usize,
    /// One version of it, which nothing moves: `<abr.2>`, `<self.1>`. None: whatever it stands on, its approved version else its newest.
    pub number: Option<u32>,
    /// What the mention says, the name a function hears it by.
    pub said: String,
}

impl Reading {
    /// Only `<after:Quay>` or a frame kept of it names it: it's waited for where both are made, and not needed.
    pub(crate) fn only_after(&self) -> bool {
        self.number.is_none() && graph::mention(&self.said).is_some_and(|read| super::kept::looks_back(&read))
    }
}

/// A function Calcifer runs itself, free, with no machine.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Tool {
    Cut,
    Frame,
}

/// The project as Calcifer reads it: its boxes, what each reads, and in what order they can be made.
pub(crate) struct Doc {
    pub(super) vocab: u64,
    pub assets: Vec<Asset>,
    /// What each reads.
    pub upstream: Vec<Vec<usize>>,
    /// Each asset after what it reads.
    pub order: Vec<usize>,
    pub warnings: Vec<Warning>,
    index: HashMap<String, usize>,
    /// Each package's own tags, as the lock last read them. A package not here hasn't been read yet.
    reserved: BTreeMap<String, Vec<String>>,
    /// What each tool makes, as the lock last read it.
    pub(super) makes: BTreeMap<String, String>,
    /// What each package of others declares of its words, as the lock last read it.
    pub(super) workflows: BTreeMap<String, api::workflow::Workflows>,
    /// Mentions naming nothing and no tag its package is known to have. Until a package is read its tags may be among them, so
    /// nothing is made of these before then.
    unread: Vec<(usize, String)>,
    /// The project's folder, which says what is on this computer.
    dir: PathBuf,
    /// Boxes written with a dotted name, read as their `_` form: by the dotted name's key, as a mention may still say it.
    dotted: HashMap<String, usize>,
}

/// Why an asset has the state it has, or none. Nothing is out of date (cl-1192, Paul 11-18): a box stands on its approved version, else
/// its newest, whatever changed since either was made.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum State {
    /// A hash its box approves: the version it is, if one, with its whole file set.
    Pinned { version: Option<u32> },
    /// Its newest version.
    Current(u32),
    /// Only words, for what mentions it: no file, and nothing to make.
    Words,
    /// No version yet.
    #[default]
    Missing,
}

/// An asset's state now, and the memo key it stands on.
#[derive(Clone, Default, PartialEq)]
pub(crate) struct Standing {
    pub state: State,
    /// Its files; None is no state.
    pub files: Option<Files>,
    /// Its key: what it would be made from now. None while something it reads has no state.
    pub inputs: Option<String>,
    pub reads: Vec<ReadNow>,
    /// What an Enhanced draft written now is written from (`Doc::basis`). None while something it reads has no state.
    pub basis: Option<String>,
    /// Its shown Enhanced draft was written from `basis`, so a render sends it instead of Original's words.
    pub enhanced: bool,
}

impl Standing {
    /// The version that is its state, if one is.
    pub(crate) fn version(&self) -> Option<u32> {
        match self.state {
            State::Pinned { version } => version,
            State::Current(version) => Some(version),
            _ => None,
        }
    }
}

/// What an operation reads now.
#[derive(Clone, PartialEq)]
pub(crate) struct ReadNow {
    pub name: String,
    pub asset: usize,
    pub files: Files,
    /// The version a mention fixes: `<abr.2>`.
    pub number: Option<u32>,
}

impl Doc {
    /// The project as its rows say now.
    pub(crate) fn load(folder: &Folder) -> Result<Self, Error> {
        let lock = folder.lock()?;
        folder.reading_boxes(|written| Self::of(folder, written, &lock))?
    }

    /// The project a render was asked with: its snapshot, of the files and tags the project holds now.
    pub(crate) fn asked(folder: &Folder, written: &Written) -> Result<Self, Error> {
        Self::of(folder, written, &folder.lock()?)
    }

    /// The project `written` says, of the files and tags `lock` holds.
    pub(super) fn of(folder: &Folder, written: &Written, lock: &Lock) -> Result<Self, Error> {
        let (top, listed) = written.reading();
        let written_boxes = &written.boxes;
        let mut warnings = vec![];
        let empty = Map::new();
        let mut defaults = Map::new();
        for (section, value) in top.get("defaults").and_then(Value::as_object).unwrap_or(&empty) {
            if !KINDS.contains(&section.as_str()) {
                warnings.push(Warning::of_project(format!("defaults.{section} was ignored: the only keys allowed are image, video and audio.")));
                continue;
            }
            let mut filled = value.as_object().cloned().unwrap_or_default();
            for word in PLATFORM.iter().filter(|word| !MADE.contains(word)) {
                if filled.remove(*word).is_some() {
                    warnings.push(Warning::of_project(format!("defaults.{section}.{word} was ignored: defaults only fill in a box's inputs.")));
                }
            }
            defaults.insert(section.clone(), Value::Object(filled));
        }
        let declared = top.get("assets").and_then(Value::as_object).unwrap_or(&empty);
        for name in &listed {
            named(&read_as(name))?;
        }
        let mut seen: HashMap<String, String> = HashMap::new();
        for name in &listed {
            if let Some(first) = seen.insert(name_key(&read_as(name)), name.clone()) {
                return Err(one_name_twice(&first, name));
            }
        }
        let mut doc = Self { vocab: written.vocab(), assets: vec![], upstream: vec![], order: vec![], warnings, index: HashMap::new(), reserved: lock.reserved.clone(), makes: lock.makes.clone(), workflows: lock.workflows.clone(), unread: vec![], dir: folder.dir.clone(), dotted: HashMap::new() };
        for name in &listed {
            let Some(written) = declared.get(name) else { continue };
            let shown = read_as(name);
            if shown != *name {
                doc.dotted.insert(name_key(name), doc.assets.len());
                doc.warn(&shown, format!("{name}: names can't contain `.`, so Cozy reads it as {shown}. Rename it {shown}."));
            }
            doc.declare(&shown, written, &defaults, folder, lock);
        }
        let ids: HashMap<String, &str> = written_boxes.iter().map(|held| (name_key(&read_as(&held.name)), held.id.as_str())).collect();
        for asset in &mut doc.assets {
            if let Some(id) = ids.get(&name_key(&asset.name)) {
                (*id).clone_into(&mut asset.id);
            }
        }
        for i in 0..doc.assets.len() {
            let asset = &doc.assets[i];
            if asset.tool.is_none() && asset.kind == "image" && asset.character().is_some() {
                continue;
            }
            if asset.hollow && asset.pin.is_none() && asset.description.is_empty() && asset.text.is_none() && lock.asset(&asset.name).is_none_or(|held| !held.has_succeeded()) {
                let (name, said) = (doc.assets[i].name.clone(), doc.nothing_to_make(i));
                doc.warn(&name, said);
            }
        }
        for i in 0..doc.assets.len() {
            let unread = lock.asset(&doc.assets[i].name).map_or(0, |held| held.unread.len());
            if unread > 0 {
                let (name, takes) = (doc.assets[i].name.clone(), if unread == 1 { "a take that this Cozy can't read, so it isn't shown. It's kept as it is.".to_owned() } else { format!("{unread} takes that this Cozy can't read, so they aren't shown. They're kept as they are.") });
                doc.warn(&name, format!("{name} has {takes} {UPDATE}"));
            }
        }
        doc.inline();
        doc.decide();
        doc.resolve();
        // The assistant is asked about boxes that aren't made yet, too: it waits for none of them.
        if let Some(i) = doc.assets.iter().position(|asset| asset.id == super::assistant::ID) {
            let there: Vec<usize> = doc.upstream[i].iter().copied().filter(|&j| {
                let of = &doc.assets[j];
                of.pin.is_some() || of.character().is_some() || lock.asset(&of.name).is_some_and(folder::Asset::has_succeeded)
            }).collect();
            doc.assets[i].reads.retain(|read| read.number.is_some() || there.contains(&read.asset));
            doc.upstream[i] = there;
        }
        Ok(doc)
    }

    /// What `read` makes of a word of box `name`. One that this Cozy doesn't know is said, and the box goes on without it.
    fn known<'v>(&mut self, name: &str, what: &str, value: Option<&'v Value>, read: impl Fn(Option<&'v Value>) -> Result<Option<&'v str>, Error>) -> Option<&'v str> {
        read(value).unwrap_or_else(|_| {
            self.warn(name, format!("{name}'s {what} is {}, which this Cozy doesn't know. It's kept as it is. {UPDATE}", text_of(value)));
            None
        })
    }

    /// An asset of the project, after defaults, what it approved read. A name taken: the first stands.
    fn declare(&mut self, name: &str, written: &Value, defaults: &Map<String, Value>, folder: &Folder, lock: &Lock) {
        let key = name_key(name);
        if key == ALL {
            self.warn(name, format!("{name} is called `{ALL}`, which means every box when you cancel, so canceling it cancels everything."));
        }
        let body = match written {
            Value::Object(body) => body.clone(),
            Value::Null => Map::new(),
            _ => {
                self.warn(name, format!("{name} is empty: it has no fields."));
                Map::new()
            }
        };
        let target = text_of(body.get("tool")).trim().to_owned();
        let tool = (!target.is_empty()).then(|| plain_tool(&target, folder));
        let node_kind = if tool.as_deref() == Some(EDIT) { Some("video".to_owned()) }
            else { self.known(name, "kind", body.get(NODE_KIND), |value| node_kind(value)).map(str::to_owned) };
        let asset_type = self.known(name, "type", body.get(ASSET_TYPE), |value| asset_type(value)).map(str::to_owned);
        let selected_version = selected_version(body.get(SELECTED_VERSION)).ok().flatten();
        let selected_version_id = selected_version_id(body.get(SELECTED_VERSION_ID)).ok().flatten();
        let mut pin = None;
        match body.get("approved") {
            None | Some(Value::Null) => {}
            Some(value) => match file_named(&text_of(Some(value)), lock) {
                Ok(sha256) => {
                    // One on another machine is fetched by whatever reads it.
                    if !lock.files.get(&sha256).is_some_and(|file| file.here || file.stays()) {
                        self.warn(name, format!("{name}'s approved file {} isn't on this computer. Open the project in the browser to download it.", folder::prefix_of(&sha256)));
                    }
                    pin = Some(sha256);
                }
                Err(why) => self.warn(name, format!("{name}'s approved{why}")),
            },
        }
        let held = lock.asset(name).and_then(folder::Asset::latest_succeeded);
        let made = held.and_then(|version| KINDS.iter().copied().find(|kind| version.files.contains_key(*kind)));
        let of_file = pin.as_ref().and_then(|sha256| lock.files.get(sha256)).and_then(folder::File::media);
        let makes = tool.as_ref().and_then(|tool| tool_kind(lock, tool, node_kind.as_deref()));
        // No tool and no images: it's words, in whichever field they stayed. A Text box keeps what a tool wrote on it once it's off (xs-204).
        let words = match node_kind.as_deref() { Some(TEXT) => true, Some(_) => false, None => held.is_none() };
        let text = (tool.is_none() && pin.is_none() && words).then(|| body.get(TEXT).or_else(|| body.get(PROMPT))).flatten().map(|words| text_of(Some(words)).trim_end().to_owned());
        let said = tool.as_deref().and_then(kind_made_here).or(node_kind.as_deref()).or(of_file).or(made).or(makes).or(text.as_ref().map(|_| TEXT));
        let kind = said.unwrap_or("image").to_owned();
        let description = text_of(body.get("description")).trim().to_owned();
        for mention in mentions(&description) {
            self.warn(name, format!("{name}'s description mentions <{mention}>, but a description is only words, so it stays as text and nothing is read."));
        }
        let own: BTreeSet<String> = body.keys().filter(|key| !PLATFORM.contains(&key.as_str())).cloned().collect();
        let (mut made, mut inputs) = (Map::new(), Map::new());
        // What Calcifer makes reads no style, and an edit's shape is its own to say.
        // By what its tool makes, never by what a version or an approved file is, or its key would move when it had one.
        if let Some(makes) = makes.filter(|_| tool.as_deref().is_some_and(|tool| !made_here(tool))) {
            for (field, value) in defaults.get(makes).and_then(Value::as_object).unwrap_or(&Map::new()) {
                match MADE.contains(&field.as_str()) {
                    true => drop(made.insert(field.clone(), value.clone())),
                    false => drop(inputs.insert(field.clone(), value.clone())),
                }
            }
        }
        for (field, value) in &body {
            match field.as_str() {
                field if MADE.contains(&field) => drop(made.insert(field.to_owned(), value.clone())),
                field if PLATFORM.contains(&field) || (field == TEXT && text.is_some()) => {}
                field => drop(inputs.insert(field.to_owned(), value.clone())),
            }
        }
        // `null` is no value, and takes back what defaults gave.
        inputs.retain(|_, value| !value.is_null());
        made.retain(|_, value| !value.is_null());
        let hollow = body.is_empty() || tool.as_deref().is_none_or(|tool| made_here(tool) && kind_made_here(tool).is_none());
        self.index.insert(key, self.assets.len());
        let starred = body.get(STARRED).and_then(Value::as_bool).unwrap_or(false);
        let (enhanced, unread) = enhanced_held(body.get(ENHANCED));
        for model_key in unread {
            self.warn(name, format!("{name} has a rewritten prompt for {model_key} that this Cozy can't read, so it isn't used. It's kept as it is. {UPDATE}"));
        }
        let rewriter = rewriter_choice(body.get(REWRITER)).ok().flatten();
        self.assets.push(Asset { name: name.to_owned(), id: String::new(), kind, node_kind, asset_type, video_timeline: body.get(VIDEO_TIMELINE).cloned(), scene: body.get(SCENE).cloned(), selected_version, selected_version_id, tool_makes: tool.as_ref().is_some_and(|tool| lock.makes.contains_key(tool)), tool, target, made, inputs, written: None, said: None, runs: None, told: None, refused: None, enhanced, rewriter, shown_enhanced_inlined: None, inlined: vec![], text, own, description, pin, starred, hollow, reads: vec![] });
    }

    /// Each mention of a text asset in what a tool is given replaced by its words, and theirs in turn. Only here: what's read, what's sent and
    /// the key all come from this. A mention that closes a cycle stays plain text, and a tag of its package stays that tag.
    fn inline(&mut self) {
        let texts: HashMap<String, usize> = self.assets.iter().enumerate().filter(|(_, asset)| asset.text.is_some()).map(|(i, asset)| (name_key(&asset.name), i)).collect();
        if texts.is_empty() {
            return;
        }
        let mut said = vec![];
        for i in 0..self.assets.len() {
            let has_timeline = self.assets[i].video_timeline.as_ref().is_some_and(|v| !v.is_null());
            let runs_tool = self.assets[i].tool.as_deref().is_some_and(|t| !made_here(t));
            if !runs_tool && !has_timeline {
                continue;
            }
            let tags = self.tags(i).cloned().unwrap_or_default();
            let active_enh = runs_tool.then(|| self.assets[i].shown_enhanced().cloned()).flatten();
            let override_neg = active_enh.as_ref().is_some_and(|ep| ep.negative_non_empty().is_some());
            let (mut inputs, mut took) = (self.assets[i].inputs.clone(), vec![]);
            if runs_tool {
                for (field, value) in &mut inputs {
                    // Original owns attachments even when Enhanced supplies the rendered words.
                    // Expand text boxes here so nested references and slots join the same graph.
                    if override_neg && field == NEGATIVE_PROMPT_FIELD {
                        continue;
                    }
                    self.inline_in(value, &tags, &texts, &mut took, &mut said);
                }
            }
            let mut inlined_enh = None;
            if let Some(mut ep) = active_enh {
                let mut enh_changed = false;
                if let Some(prompt) = ep.prompt.as_mut().filter(|s| !s.trim().is_empty()) {
                    let next = self.with_words(prompt, &tags, &texts, &mut vec![], &mut took, &mut said);
                    if next != *prompt {
                        *prompt = next;
                        enh_changed = true;
                    }
                }
                if let Some(neg) = ep.negative_prompt.as_mut().filter(|s| !s.trim().is_empty()) {
                    let next = self.with_words(neg, &tags, &texts, &mut vec![], &mut took, &mut said);
                    if next != *neg {
                        *neg = next;
                        enh_changed = true;
                    }
                }
                if enh_changed {
                    inlined_enh = Some(ep);
                }
            }
            if let Some(timeline) = self.assets[i].video_timeline.as_ref().filter(|v| !v.is_null()) {
                for text in timeline_prompt_strings(timeline) {
                    let _ = self.with_words(text, &tags, &texts, &mut vec![], &mut took, &mut said);
                }
            }
            if !took.is_empty() {
                let asset = &mut self.assets[i];
                if runs_tool && inputs != asset.inputs {
                    asset.written = Some(std::mem::replace(&mut asset.inputs, inputs));
                }
                asset.shown_enhanced_inlined = inlined_enh;
                asset.inlined = took;
            }
        }
        self.warnings.extend(said);
    }

    /// `fields` with each text box they mention put in as its words, as a box's are: `cozy run`'s, written outside the project.
    pub(super) fn worded(&self, fields: &mut Map<String, Value>, tags: &[String]) {
        let texts: HashMap<String, usize> = self.assets.iter().enumerate().filter(|(_, asset)| asset.text.is_some()).map(|(i, asset)| (name_key(&asset.name), i)).collect();
        let (mut took, mut said) = (vec![], vec![]);
        fields.values_mut().for_each(|value| self.inline_in(value, tags, &texts, &mut took, &mut said));
    }

    fn inline_in(&self, value: &mut Value, tags: &[String], texts: &HashMap<String, usize>, took: &mut Vec<usize>, said: &mut Vec<Warning>) {
        match value {
            Value::String(text) => *text = self.with_words(text, tags, texts, &mut vec![], took, said),
            Value::Array(items) => items.iter_mut().for_each(|item| self.inline_in(item, tags, texts, took, said)),
            Value::Object(fields) => fields.values_mut().for_each(|item| self.inline_in(item, tags, texts, took, said)),
            _ => {}
        }
    }

    fn with_words(&self, text: &str, tags: &[String], texts: &HashMap<String, usize>, inside: &mut Vec<usize>, took: &mut Vec<usize>, said: &mut Vec<Warning>) -> String {
        mentions_replaced(text, &mut |mention| {
            let &j = texts.get(&name_key(mention)).filter(|_| !is_tag(tags, mention))?;
            let name = &self.assets[j].name;
            if inside.contains(&j) {
                let line = Warning::of(name, format!("{name} mentions itself through what it mentions, so that mention stays plain text."));
                if !said.contains(&line) {
                    said.push(line);
                }
                return None;
            }
            if !took.contains(&j) {
                took.push(j);
            }
            inside.push(j);
            let words = self.with_words(self.assets[j].text.as_deref().unwrap_or_default(), tags, texts, inside, took, said);
            inside.pop();
            Some(words)
        })
    }

    /// Expands plain `<text_box>` mentions inside `text` (cycle-safe, matching `Doc::inline`)
    /// without mutating `Doc` or emitting warnings, so carried-over Original prompts expose any
    /// nested media references, `<edit:...>` targets, and `<slot:...>` attachments wrapped inside
    /// text boxes when called on a draft outside the document's expanded input fields.
    pub(crate) fn expand_text_mentions(&self, text: &str, tags: &[String]) -> String {
        let mut inside = Vec::new();
        self.expand_text_mentions_inner(text, tags, &mut inside)
    }

    fn expand_text_mentions_inner(
        &self,
        text: &str,
        tags: &[String],
        inside: &mut Vec<usize>,
    ) -> String {
        mentions_replaced(text, &mut |mention| {
            if is_tag(tags, mention) {
                return None;
            }
            let parsed = graph::mention(mention)?;
            if !parsed.role.is_reference()
                || parsed.version.is_some()
                || parsed.part.is_some()
                || parsed.span.is_some()
            {
                return None;
            }
            let j = self.find(parsed.name)?;
            let words = self.assets[j].text.as_deref()?;
            if inside.contains(&j) {
                return None;
            }
            inside.push(j);
            let expanded = self.expand_text_mentions_inner(words, tags, inside);
            inside.pop();
            Some(expanded)
        })
    }

    /// Collect canvas mentions referenced inside `asset.video_timeline` (shots' `prompt`,
    /// `refs`, `keyframes`, `edit_sources[].source_mention`, `audio_tracks[].source_mention`,
    /// and legacy v1 `generate` spans), paired with their field paths. Local v2 shot IDs shadow
    /// canvas box names inside `shots[]` (`cl-1845` §2.3) and are excluded.
    fn timeline_mentions_of(&self, i: usize, include_raw_text: bool) -> Vec<(String, String)> {
        let Some(timeline) = self.assets[i].video_timeline.as_ref().filter(|v| !v.is_null()) else {
            return Vec::new();
        };
        // A box that goes the ordinary way reads what its own fields say, and one shot's words are put there as it's rendered (`shoot`).
        if !include_raw_text && !super::video_timeline::uses_timeline_executor(Some(timeline), None) {
            return Vec::new();
        }
        let tags = self.tags(i).cloned().unwrap_or_default();
        let shot_ids: BTreeSet<String> = timeline
            .get("shots")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|s| s.get("id").and_then(Value::as_str))
            .map(name_key)
            .collect();
        let is_local_shot = |inner: &str| {
            graph::mention(inner).is_some_and(|m| shot_ids.contains(&name_key(m.name)))
        };
        let mut out = Vec::new();
        let push_text = |out: &mut Vec<(String, String)>, text: &str, place: String, filter_local: bool| {
            if include_raw_text {
                for raw in mentions(text) {
                    if !filter_local || !is_local_shot(raw) {
                        out.push((raw.to_owned(), place.clone()));
                    }
                }
            }
            let expanded = self.expand_text_mentions(text, &tags);
            for raw in mentions(&expanded) {
                if !filter_local || !is_local_shot(raw) {
                    out.push((raw.to_owned(), place.clone()));
                }
            }
        };

        // Legacy v1 spans (`generate[].prompt`, `generate[].segments[].prompt`, `generate[].same`)
        if let Some(spans) = timeline.get("generate").and_then(Value::as_array) {
            for (si, span) in spans.iter().enumerate() {
                if let Some(prompt) = span.get("prompt").and_then(Value::as_str) {
                    push_text(&mut out, prompt, format!("{VIDEO_TIMELINE}.generate[{si}].prompt"), false);
                }
                if let Some(segs) = span.get("segments").and_then(Value::as_array) {
                    for (pi, seg) in segs.iter().enumerate() {
                        if let Some(prompt) = seg.get("prompt").and_then(Value::as_str) {
                            push_text(&mut out, 
                                prompt,
                                format!("{VIDEO_TIMELINE}.generate[{si}].segments[{pi}].prompt"),
                                false,
                            );
                        }
                    }
                }
                if let Some(same) = span.get("same").filter(|v| !v.is_null()) {
                    for raw in mentions_in(same) {
                        out.push((raw, format!("{VIDEO_TIMELINE}.generate[{si}].same")));
                    }
                }
            }
        }

        // Canonical v2 shots (`prompt`, `refs` mention items, `keyframes[].image`)
        if let Some(shots) = timeline.get("shots").and_then(Value::as_array) {
            for (si, shot) in shots.iter().enumerate() {
                if let Some(prompt) = shot.get("prompt").and_then(Value::as_str) {
                    let its = out.len();
                    push_text(&mut out, prompt, format!("{VIDEO_TIMELINE}.shots[{si}].prompt"), true);
                    // Whom it takes over from another shot is no box.
                    let refs = shot.get("refs").and_then(Value::as_array).into_iter().flatten();
                    let whom: BTreeSet<String> = refs.filter(|one| one.get("subject").is_some_and(Value::is_string)).filter_map(|one| one.get("label")?.as_str()).map(name_key).collect();
                    let read: Vec<_> = out.drain(its..).filter(|(raw, _)| !whom.contains(&name_key(raw))).collect();
                    out.extend(read);
                }
                if let Some(refs) = shot.get("refs").and_then(Value::as_array) {
                    for (ri, r) in refs.iter().enumerate() {
                        if r.get("kind").and_then(Value::as_str) == Some("mention")
                            && let Some(m) = r.get("mention").and_then(Value::as_str)
                        {
                            for raw in mentions(m) {
                                if !is_local_shot(raw) {
                                    out.push((
                                        raw.to_owned(),
                                        format!("{VIDEO_TIMELINE}.shots[{si}].refs[{ri}].mention"),
                                    ));
                                }
                            }
                        }
                    }
                }
                if let Some(kfs) = shot.get("keyframes").and_then(Value::as_array) {
                    for (ki, kf) in kfs.iter().enumerate() {
                        if let Some(img) = kf.get("image").and_then(Value::as_str) {
                            for raw in mentions(img) {
                                if !is_local_shot(raw) {
                                    out.push((
                                        raw.to_owned(),
                                        format!("{VIDEO_TIMELINE}.shots[{si}].keyframes[{ki}].image"),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Time-aligned Edit Sources & Audio Tracks always name canvas boxes (`source_mention`).
        for key in ["edit_sources", "audio_tracks"] {
            if let Some(clips) = timeline.get(key).and_then(Value::as_array) {
                for (ci, clip) in clips.iter().enumerate() {
                    if let Some(m) = clip.get("source_mention").and_then(Value::as_str) {
                        for raw in mentions(m) {
                            out.push((
                                raw.to_owned(),
                                format!("{VIDEO_TIMELINE}.{key}[{ci}].source_mention"),
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    /// The Original inputs (including expanded text boxes and `video_timeline` shots/refs/keyframes/tracks)
    /// own all media references, edit targets and slots. Enhanced contains model text such as `<image1>`,
    /// which must never invent a dependency, even if a project box has the same name.
    pub(super) fn effective_mentions_of(&self, i: usize) -> Vec<String> {
        let asset = &self.assets[i];
        let override_neg = asset.shown_enhanced_effective().is_some_and(|ep| ep.negative_non_empty().is_some());
        let mut out: Vec<String> = asset.inputs.iter()
            .filter(|(field, _)| !(override_neg && field.as_str() == NEGATIVE_PROMPT_FIELD))
            .flat_map(|(field, value)| match field.as_str() {
                // Editorial notes and captions cannot create render dependencies.
                "character" if asset.character().is_some() => mentions_in(&value["raws"]),
                _ => mentions_in(value),
            })
            .collect();
        out.extend(self.timeline_mentions_of(i, false).into_iter().map(|(m, _)| m));
        out
    }

    /// Reserved spellings in Original are literal only if they do not name media.
    /// This also applies to projects opened with a previously cached reserved list.
    pub(crate) fn literal_tag(&self, tags: &[String], mention: &str) -> bool {
        is_tag(tags, mention) && self.find(mention).is_none_or(|j| self.assets[j].text.is_some())
    }

    /// Each asset's reads, and the order. A mention of nothing stays text; one that closes a cycle too.
    fn resolve(&mut self) {
        let n = self.assets.len();
        let (mut upstream, mut said) = (vec![vec![]; n], vec![]);
        let mut reads = vec![vec![]; n];
        let mut unread = vec![];
        for asset in self.assets.iter().filter(|asset| asset.text.is_some()) {
            if let Some((tool, _)) = self.reserved.iter().find(|(_, tags)| is_tag(tags, &asset.name)) {
                said.push(Warning::of(&asset.name, format!("{0} is a tag of {tool}, so a text box can't use that name. Rename {0}.", asset.name)));
            }
        }
        for i in 0..self.assets.len() {
            let asset = &self.assets[i];
            let tags = self.tags(i);
            for mention in self.effective_mentions_of(i) {
                if tags.is_some_and(|tags| self.literal_tag(tags, &mention)) {
                    continue;
                }
                match self.mentioned(i, &mention) {
                    None => {
                        let line = Warning::of(&asset.name, no_bare_self(&mention));
                        if graph::mention(&mention).is_some_and(|read| name_key(read.name) == SELF) && !said.contains(&line) {
                            said.push(line);
                        }
                        unread.push((i, mention));
                    }
                    // A version is a file that is already there, so it holds nothing up and closes no cycle.
                    Some((j, Some(number))) => {
                        if !reads[i].iter().any(|read: &Reading| read.asset == j && read.number == Some(number)) {
                            reads[i].push(Reading { asset: j, number: Some(number), said: mention });
                        }
                    }
                    // Left by a cycle of text assets. What has no tool sends its words nowhere, so it reads nothing by them.
                    // A Character's unpinned raw photos track their source boxes as reads without creating upstream render edges.
                    Some((j, None)) if self.assets[j].text.is_some() => {}
                    Some((j, None)) if asset.tool.is_none() && asset.video_timeline.as_ref().is_none_or(Value::is_null) => {
                        if asset.character().is_some()
                            && j != i
                            && !reads[i].iter().any(|read: &Reading| read.asset == j && read.number.is_none())
                        {
                            reads[i].push(Reading { asset: j, number: None, said: self.assets[j].name.clone() });
                        }
                    }
                    Some((j, None)) => {
                        let after = graph::mention(&mention).is_some_and(|read| super::kept::looks_back(&read));
                        let said = if after || self.assets[j].character().is_some() { mention } else { self.assets[j].name.clone() };
                        if j != i && !upstream[i].contains(&j) {
                            upstream[i].push(j);
                            reads[i].push(Reading { asset: j, number: None, said });
                        } else if !after && let Some(read) = reads[i].iter_mut().find(|read| read.asset == j && read.only_after()) {
                            // Named for itself as well, it's needed.
                            read.said = said;
                        }
                    }
                }
            }
        }
        let fixed = vec![vec![]; n];
        let graph = Graph::new(upstream, &fixed);
        for &(reader, read) in &graph.closing {
            reads[reader].retain(|held| held.asset != read || held.number.is_some());
            said.push(Warning::of(&self.assets[reader].name, format!("{} mentions {}, which is made from it, so that mention stays plain text.", self.assets[reader].name, self.assets[read].name)));
        }
        for (asset, reads) in self.assets.iter_mut().zip(reads) {
            asset.reads = reads;
        }
        self.order = graph.order;
        self.upstream = graph.upstream;
        self.unread = unread;
        self.warnings.extend(said);
    }

    /// The words a version of words holds, from its file here (xs-204). None: it isn't here.
    pub(super) fn words(&self, file: &folder::File) -> Option<String> {
        folder::words(&self.dir, file)
    }

    /// The box a mention names by the dotted name it was written with, read as its `_` form.
    pub(super) fn dotted_box(&self, mention: &str) -> Option<usize> {
        self.dotted.get(&name_key(mention)).copied()
    }

    pub(crate) fn find(&self, name: &str) -> Option<usize> {
        self.index.get(&name_key(name)).copied()
    }

    /// What `mention` in asset `i`'s text names: a box, and a version of it.
    pub(super) fn mentioned(&self, i: usize, mention: &str) -> Option<(usize, Option<u32>)> {
        let (_, stripped) = graph::strip_role(mention);
        if let Some(j) = self.dotted_box(stripped) {
            return Some((j, None));
        }
        let read = graph::mention(mention)?;
        let j = self.find(read.name).or((name_key(read.name) == SELF && read.version.is_some()).then_some(i))?;
        Some((j, read.version))
    }

    fn warn(&mut self, name: &str, message: String) {
        self.warnings.push(Warning::of(name, message));
    }

    /// The box asset `i` goes on from, with its take if one is named: its words say `<pickup:Quay>`.
    pub(super) fn picks_up(&self, i: usize, callable: &api::interface::Callable) -> Option<(usize, Option<u32>)> {
        let key = graph::slot_field_key(&super::binder::pickup_field(callable)?.name);
        let said = graph::mentions_in(&Value::Object(self.assets[i].inputs.clone()));
        let slot = |inner: &&String| graph::mention(inner).and_then(|read| read.slot_key()).as_deref() == Some(&key);
        said.iter().filter(slot).find_map(|inner| self.mentioned(i, inner)).filter(|(j, _)| *j != i)
    }

    /// Asset `i`'s inputs as its function is given them: a text's last newline is no one's words.
    pub(crate) fn inputs_of(&self, i: usize) -> Map<String, Value> {
        let mut inputs = self.assets[i].inputs.clone();
        super::migrate::request_vocab::omit_inherited_aliases(&self.assets[i], &mut inputs);
        inputs.values_mut().for_each(end_trimmed);
        inputs
    }

    /// [`Self::inputs_of`] for `callable`, with the settings that asset `i`'s models name by themselves (`choices::named`).
    pub(crate) fn inputs_for(&self, i: usize, callable: &api::interface::Callable) -> Map<String, Value> {
        let mut inputs = self.inputs_of(i);
        let named = api::choices::named(callable, slots_chosen(&self.assets[i].made, callable), &inputs);
        inputs.extend(named);
        inputs
    }

    /// The Enhanced draft a render of asset `i` sends (text boxes inlined): the one its box shows, written from its Original and
    /// references as they stand now. Else Original's words go.
    pub(crate) fn enhanced_in_force(&self, i: usize, stand: &[Standing]) -> Option<&EnhancedPrompt> {
        stand.get(i).filter(|now| now.enhanced).and_then(|_| self.assets[i].shown_enhanced_effective())
    }

    /// Asset `i` has a rewrite of another Original or other references, which a render doesn't send.
    pub(crate) fn enhanced_stale(&self, i: usize, stand: &[Standing]) -> bool {
        !self.assets[i].skips_rewrite() && self.assets[i].shown_enhanced().is_some() && !stand.get(i).is_some_and(|now| now.enhanced)
    }

    /// What an Enhanced draft of asset `i` is written from: its Original prompt,
    /// negative prompt, aspect ratio, edit_frame, tool/model/LoRA/rewriter settings,
    /// each box it mentions numbered as the key numbers it, and what each of those sends now (`reads`).
    /// A rename of a referenced box changes nothing; changing any prompt/setting/model/rewriter
    /// or referenced version/order invalidates the basis (`cl-1425` / `cl-1426`).
    /// After a `+` stand the length and sound that are set, as a rewrite is written for them too (`basis_holds`, cr-675), and [`SIZED`].
    pub(crate) fn basis(&self, i: usize, reads: &[ReadNow]) -> Option<String> {
        let asset = &self.assets[i];
        let written = asset.written.as_ref().unwrap_or(&asset.inputs);
        let mut prompt = PRIMARY_PROMPT_FIELDS
            .iter()
            .find_map(|field| written.get(*field).filter(|value| value.as_str().is_some_and(|text| !text.trim().is_empty())))
            .cloned()?;
        let mut order = vec![];
        self.numbered(i, &mut prompt, &mut order);
        // These media reach the enhancer outside the prose. Number their
        // mentions before collecting the versions, just like inline inputs.
        let mut payload = Map::new();
        for key in ["plate", "first_frame", "last_frame", "edit"] {
            if let Some(mut value) = written.get(key).filter(|v| !v.is_null()).cloned() {
                self.numbered(i, &mut value, &mut order);
                payload.insert(key.to_owned(), value);
            }
        }
        let parts: Vec<String> = self.parts(i, reads, &mut order).into_iter().map(|(_, part)| part).collect();
        payload.insert("prompt".to_owned(), prompt);
        payload.insert("parts".to_owned(), json!(parts));
        if let Some(neg) = written.get(NEGATIVE_PROMPT_FIELD).filter(|v| !v.is_null()) {
            payload.insert(NEGATIVE_PROMPT_FIELD.to_owned(), neg.clone());
        }
        if let Some(ar) = written.get("aspect_ratio").filter(|v| !v.is_null()) {
            payload.insert("aspect_ratio".to_owned(), ar.clone());
        }
        if let Some(ef) = written.get("edit_frame").filter(|v| !v.is_null()) {
            payload.insert("edit_frame".to_owned(), ef.clone());
        }
        if let Some(tool) = asset.tool.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert("tool".to_owned(), json!(tool));
        }
        if !asset.made.is_empty() {
            payload.insert("made".to_owned(), json!(asset.made));
        }
        if let Some(rewriter) = asset.rewriter.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert("rewriter".to_owned(), json!(rewriter));
        }
        let set = |field: &str| [field, field.trim_end_matches("_s")].into_iter().find_map(|name| written.get(name).filter(|value| !value.is_null()));
        let heard = ["duration_s", "generate_audio", "hear_source_audio"].into_iter().filter_map(|field| {
            let value = set(field)?;
            Some(value.as_f64().map_or_else(|| format!("{field}={value}"), |number| format!("{field}={number}")))
        });
        let sized = if set("megapixels").is_some() { SIZED } else { "" };
        Some(format!("{}+{}{sized}", &digest(&Value::Object(payload))[..BASIS_PART], heard.collect::<Vec<_>>().join(",")))
    }

    /// The basis of an expansion that the assistant wrote as it planned, before the boxes named in it have takes: asset `i`'s own words and settings,
    /// and the words of the boxes it shows, begins on or ends on. So it holds once those are made, and is out of date when any of these words change. What
    /// it goes on from counts by its name alone: else each change of a shot would throw away what the next one says.
    pub(crate) fn planned_basis(&self, i: usize) -> Option<String> {
        let words = |asset: &Asset| {
            let typed = asset.typed();
            PRIMARY_PROMPT_FIELDS.iter().find_map(|field| typed.get(*field)?.as_str().map(str::trim).filter(|text| !text.is_empty()).map(str::to_owned))
        };
        let (asset, own) = (&self.assets[i], words(&self.assets[i])?);
        let shown = graph::mentions(&own).into_iter().filter(|inner| graph::mention(inner).is_some_and(|read| read.slot_key().is_none_or(|slot| slot != "pickup" && read.span.is_none()) && !super::kept::looks_back(&read)));
        let shown: BTreeMap<String, Value> = shown.filter_map(|inner| self.mentioned(i, inner)).map(|(j, _)| {
            let other = &self.assets[j];
            (other.name.clone(), words(other).map_or_else(|| json!([other.description, other.text]), Value::from))
        }).collect();
        let set: Map<String, Value> = asset.typed().iter().filter(|(field, value)| ["duration_s", "aspect_ratio", "generate_audio", "hear_source_audio"].contains(&field.as_str()) && !value.is_null()).map(|(field, value)| (field.clone(), value.clone())).collect();
        Some(format!("{PLANNED}{}", &digest(&json!([own, shown, set, asset.tool, asset.made, asset.rewriter]))[..BASIS_PART]))
    }

    /// The full text that the assistant planned for asset `i`, while the words it was planned from stand.
    pub(crate) fn planned(&self, i: usize) -> Option<&str> {
        let planned = self.assets[i].shown_enhanced_effective().filter(|text| text.by() == WrittenBy::Assistant)?;
        (planned.basis == self.planned_basis(i)).then(|| planned.prompt_non_empty()).flatten()
    }

    /// Editable inputs from this frozen document, before binding or text-asset expansion.
    pub(crate) fn authoring_fields(&self, i: usize) -> Map<String, Value> {
        let asset = &self.assets[i];
        let mut fields = asset.typed().clone();
        super::migrate::request_vocab::omit_inherited_aliases(asset, &mut fields);
        fields.values_mut().for_each(end_trimmed);
        fields.extend(asset.made_said().iter().map(|(field, value)| (field.clone(), value.clone())));
        if !asset.enhanced.is_empty() {
            fields.insert(ENHANCED.to_owned(), enhanced_to_value(&asset.enhanced));
        }
        if let Some(rewriter) = &asset.rewriter {
            fields.insert(REWRITER.to_owned(), json!(rewriter));
        }
        fields
    }

    /// What asset `i` says, flat, by each control's `field`: its inputs, defaults too, and the platform's words. An edit's tracks are the wire's `timeline`.
    pub(crate) fn flat_fields(&self, i: usize) -> Map<String, Value> {
        let asset = &self.assets[i];
        let mut flat = asset.typed().clone();
        if asset.written.is_none() {
            super::migrate::request_vocab::omit_inherited_aliases(asset, &mut flat);
        }
        flat.values_mut().for_each(end_trimmed);
        flat.extend(asset.made_said().iter().map(|(field, value)| (field.clone(), value.clone())));
        flat.extend(asset.text.iter().map(|text| (TEXT.to_owned(), json!(text))));
        if let Some(kind) = &asset.node_kind { flat.insert(NODE_KIND.to_owned(), json!(kind)); }
        if let Some(timeline) = &asset.video_timeline { flat.insert(VIDEO_TIMELINE.to_owned(), super::video_timeline::served(timeline)); }
        if let Some(scene) = &asset.scene { flat.insert(SCENE.to_owned(), scene.clone()); }
        if let Some(asset_type) = &asset.asset_type { flat.insert(ASSET_TYPE.to_owned(), json!(asset_type)); }
        if !asset.description.is_empty() {
            flat.insert("description".to_owned(), json!(asset.description));
        }
        if !asset.enhanced.is_empty() {
            flat.insert(ENHANCED.to_owned(), enhanced_to_value(&asset.enhanced));
        }
        if let Some(rewriter) = &asset.rewriter {
            flat.insert(REWRITER.to_owned(), json!(rewriter));
        }
        if let Some(tracks) = flat.remove("tracks") {
            let timeline = Timeline { tracks: super::tools::tracks_of(super::tools::clips_of(&tracks)) };
            flat.insert("timeline".to_owned(), serde_json::to_value(timeline).expect("clips serialize"));
        }
        flat
    }

    /// What asset `i` reads by a mention, each with the places its text says so and what it sends now (`now`, as `stamped` read it).
    pub(crate) fn reads_of(&self, i: usize, now: &[ReadNow]) -> Vec<Read> {
        let asset = &self.assets[i];
        let mut said = vec![];
        let active_enh = asset.shown_enhanced();
        let override_neg = active_enh.is_some_and(|ep| ep.negative_non_empty().is_some());
        for (field, value) in asset.inputs.iter().chain(asset.written.iter().flatten()) {
            if override_neg && field == NEGATIVE_PROMPT_FIELD {
                continue;
            }
            match field.as_str() {
                "character" if asset.character().is_some() => said_in(&value["raws"], "character.raws".into(), &mut said),
                _ => said_in(value, field.clone(), &mut said),
            }
        }
        said.extend(self.timeline_mentions_of(i, true));
        // Show where Enhanced actually inlined a text box. Native labels and media-like
        // words from the rewriter are never places where an attachment was authored.
        if let (Some(model_key), Some(ep)) = (asset.active_model_key(), active_enh) {
            for (field, text) in [("prompt", ep.prompt_non_empty()), (NEGATIVE_PROMPT_FIELD, ep.negative_non_empty())] {
                if let Some(text) = text {
                    for raw in mentions(text) {
                        if self.find(raw).is_some_and(|j| asset.inlined.contains(&j)) {
                            said.push((raw.to_owned(), format!("{ENHANCED}.{model_key}.{field}")));
                        }
                    }
                }
            }
        }
        said.sort();
        said.dedup();
        let norm = |mention: &str| graph::mention(mention).map_or_else(|| name_key(mention), |read| name_key(&read.spelled(read.name)));
        let at = |key: &str| {
            let mut places: Vec<String> = said.iter().filter(|(mention, _)| norm(mention) == key).map(|(_, place)| place.clone()).collect();
            places.sort();
            places.dedup();
            places
        };
        let tool = self.tool(i).is_some();
        let sent = |read: &Reading| {
            let held = now.iter().find(|held| held.asset == read.asset && held.number == read.number
                && (self.assets[read.asset].character().is_none() || held.name == read.said))?;
            let sends = self.read_signature(i, held, tool);
            Some(digest(&sends)[..READ_PART].to_owned())
        };
        let read = |read: &Reading| {
            let key = if read.number.is_some() || self.assets[read.asset].character().is_some() { norm(&read.said) } else { name_key(&self.assets[read.asset].name) };
            Read { name: self.assets[read.asset].name.clone(), version: read.number, at: at(&key), key: sent(read) }
        };
        let words = asset.inlined.iter().map(|&j| {
            let key = Some(digest(&json!({"text": self.assets[j].text}))[..READ_PART].to_owned());
            Read { name: self.assets[j].name.clone(), version: None, at: at(&name_key(&self.assets[j].name)), key }
        });
        asset.reads.iter().map(read).chain(words).collect()
    }

    /// The assets whose text fixes version `number` of asset `i`, itself aside: what a person deleting it is told.
    pub(crate) fn read_by(&self, i: usize, number: u32) -> Vec<String> {
        let names = (0..self.assets.len()).filter(|&j| j != i && self.assets[j].reads.iter().any(|read| read.asset == i && read.number == Some(number)));
        names.map(|j| self.assets[j].name.clone()).collect()
    }

    /// Each version a text names, by its asset's name key: a deleted asset's too, as `reclaim` keeps what they'd bring back.
    pub(crate) fn versions_named(&self) -> BTreeMap<String, BTreeSet<u32>> {
        let fixed = self.assets.iter().flat_map(|asset| &asset.reads).filter_map(|read| Some((name_key(&self.assets[read.asset].name), read.number?)));
        let gone = self.unread.iter().filter_map(|(_, mention)| version_of(mention).map(|(name, number)| (name_key(name), number)));
        let mut named: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        fixed.chain(gone).for_each(|(key, number)| {
            named.entry(key).or_default().insert(number);
        });
        named
    }

    /// The tags of the function that makes asset `i`, once it has been read.
    pub(crate) fn tags(&self, i: usize) -> Option<&Vec<String>> {
        self.reserved.get(self.assets[i].tool.as_deref().unwrap_or_default())
    }

    /// What is said of a name that is nothing in the project, and no tag of `tags`.
    /// What's said of `mention` in a box's text, which names nothing and is no tag of `tags`.
    pub(super) fn not_there(&self, mention: &str, tags: &[String], lock: &Lock) -> String {
        self.no_longer(mention, tags, lock, OUT)
    }

    /// Why `mention` names nothing, and what helps. `out`: how it's taken out, `Take it out of the prompt`.
    pub(super) fn missing_reason(&self, own: Option<usize>, mention: &str, tags: &[String], lock: &Lock, out: &str) -> String {
        if is_bare_self(mention) {
            return no_bare_self(mention);
        }
        if let Some(read) = graph::mention(mention) {
            let j = if name_key(read.name) == SELF {
                own
            } else {
                self.find(read.name)
            };
            if let Some(j) = j {
                if let Some(number) = read.version
                    && self.live_version_files(j, number, lock).is_none()
                {
                    return self.version_gone_reason(j, number, lock, out);
                }
                if let Some(part) = read.part {
                    return format!("{} has no `{part}`. {out}.", self.assets[j].name);
                }
            }
        }
        self.no_longer(mention, tags, lock, out)
    }

    /// Whether `mention`, which names nothing now, is a name that was one: of a box that was deleted, or of a take that a box here has no more.
    pub(super) fn was_named(&self, mention: &str, lock: &Lock) -> bool {
        graph::mention(mention).is_some_and(|read| name_key(read.name) == SELF || self.find(read.name).is_some() || lock.was_deleted(read.name, super::now_ms()))
    }

    fn no_longer(&self, name: &str, tags: &[String], lock: &Lock, out: &str) -> String {
        let read = graph::mention(name);
        if is_bare_self(name) {
            return no_bare_self(name);
        }
        let named = read.map_or(name, |read| read.name);
        // A box deleted is named as deleted until Undo brings it back (cl-919): no other box stands in for it.
        if lock.was_deleted(named, super::now_ms()) {
            return format!("{named} was deleted. {out}, or bring it back with Undo.");
        }
        match self.near(named, tags) {
            Some(close) => format!("There's no {named} in this project. Did you mean {close}?"),
            None => format!("There's no {named} in this project. {out}, or add a box with that name."),
        }
    }

    /// Bare `<self>` cycle guard error, if asset `i` mentions `<self>` without a fixed version.
    pub(crate) fn bare_self_error(&self, i: usize, tags: &[String]) -> Option<String> {
        let mut said: Vec<String> = vec![];
        for mention in self.unread_of(i, tags).filter(|mention| is_bare_self(mention)) {
            let line = no_bare_self(mention);
            if !said.contains(&line) {
                said.push(line);
            }
        }
        (!said.is_empty()).then(|| format!("{}: {}", self.assets[i].name, said.join("; ")))
    }

    /// What asset `i` mentions that names nothing or a missing version, given its package's `tags`, which a render of it is refused for.
    pub(crate) fn missing_inputs(&self, i: usize, tags: &[String], lock: &Lock) -> Option<String> {
        let mut said: Vec<String> = vec![];
        let nothing = self.mentions_of_nothing(i, tags, lock).map(|mention| self.no_longer(mention, tags, lock, OUT));
        nothing.chain(self.versions_gone(i, lock).into_iter().map(|(_, why)| why)).for_each(|line| if !said.contains(&line) { said.push(line) });
        (!said.is_empty()).then(|| format!("{}: {}", self.assets[i].name, said.join(" ")))
    }

    /// The names in `missing_inputs`, each once.
    pub(crate) fn missing_names(&self, i: usize, tags: &[String], lock: &Lock) -> Vec<String> {
        let mut names: Vec<String> = vec![];
        let gone = self.versions_gone(i, lock);
        self.mentions_of_nothing(i, tags, lock).chain(gone.iter().map(|(mention, _)| *mention)).for_each(|name| if !names.iter().any(|there| there == name) { names.push(name.to_owned()) });
        names
    }

    /// The versions asset `i`'s text fixes that a render can't read: known with no package read.
    pub(crate) fn versions_missing(&self, i: usize, lock: &Lock) -> Vec<String> {
        self.versions_gone(i, lock).into_iter().map(|(mention, _)| mention.to_owned()).collect()
    }

    /// The same, each with why: deleted, failed, or never made.
    fn versions_gone(&self, i: usize, lock: &Lock) -> Vec<(&str, String)> {
        let mut gone = vec![];
        for read in &self.assets[i].reads {
            let Some(number) = read.number else { continue };
            if self.live_version_files(read.asset, number, lock).is_some() {
                continue;
            }
            let why = self.version_gone_reason(read.asset, number, lock, OUT);
            gone.push((read.said.as_str(), why));
        }
        gone
    }

    fn version_gone_reason(&self, j: usize, number: u32, lock: &Lock, out: &str) -> String {
        let of = &self.assets[j];
        let held = self.held(j, lock);
        let deleted = held.is_some_and(|held| held.discarded.iter().any(|version| version.number == number));
        let failed = held.is_some_and(|held| held.version(number).is_some_and(folder::Version::is_failed));
        let listed: Vec<String> = held.into_iter().flat_map(folder::Asset::succeeded_versions).map(|version| version.number.to_string()).collect();
        match (deleted, failed, listed.as_slice()) {
            (true, _, _) => format!("{}.{number} was deleted. {out}, or bring it back with Undo.", of.name),
            (_, true, _) => format!("{}.{number} failed, so there's nothing of it. Name another take.", of.name),
            (_, _, []) => format!("{} has no takes yet. Render it first.", of.name),
            (_, _, listed) => format!("{} has no take {number}, only {}. Name one of those.", of.name, listed.join(", ")),
        }
    }

    fn unread_of<'a>(&'a self, i: usize, tags: &'a [String]) -> impl Iterator<Item = &'a str> {
        self.unread.iter().filter(move |(asset, mention)| *asset == i && !is_tag(tags, mention)).map(|(_, mention)| mention.as_str())
    }

    /// A chat's own words may hold angle brackets (`binder::asks_for_words`).
    fn mentions_of_nothing<'a>(&'a self, i: usize, tags: &'a [String], lock: &'a Lock) -> impl Iterator<Item = &'a str> {
        self.unread_of(i, tags).filter(move |mention| self.assets[i].kind != TEXT || self.was_named(mention, lock))
    }

    /// What is said ahead of a run of asset `i`, given its package's `tags`. A pin runs nothing, so it says nothing, whatever its text says.
    pub(crate) fn said_once_read(&self, i: usize, tags: &[String], lock: &Lock) -> Option<Warning> {
        let said = self.missing_inputs(i, tags, lock).filter(|_| self.assets[i].pin.is_none())?;
        Some(Warning::of(&self.assets[i].name, said))
    }

    /// `said_once_read` of each asset whose package the lock knows.
    pub(crate) fn said_of_known(&self, lock: &Lock) -> Vec<Warning> {
        (0..self.assets.len()).filter(|&i| self.makes(i) && self.tool(i).is_none()).filter_map(|i| self.said_once_read(i, self.tags(i)?, lock)).collect()
    }

    /// The name `mention`, which names nothing, is likely a typo of: within two edits, neither of them short, and no tag of `tags`.
    fn near(&self, mention: &str, tags: &[String]) -> Option<&str> {
        const SHORTEST: usize = 4;
        let key = name_key(mention);
        let names = self.assets.iter().filter(|asset| !self.literal_tag(tags, &asset.name)).map(|asset| (name_key(&asset.name), asset.name.as_str()));
        let close = names.filter(|(other, _)| key.chars().count() >= SHORTEST && other.chars().count() >= SHORTEST).map(|(other, name)| (edits(&key, &other), name));
        close.filter(|(apart, _)| *apart <= 2).min_by_key(|(apart, _)| *apart).map(|(_, name)| name)
    }

    /// The function that makes asset `i`, as its box says it.
    pub(crate) fn target(&self, i: usize) -> String {
        self.assets[i].target.clone()
    }

    /// Asset `i`'s operation when Calcifer runs it itself: a function of the reserved package `cozy`.
    pub(crate) fn tool(&self, i: usize) -> Option<Tool> {
        match self.assets[i].tool.as_deref()? {
            EDIT => Some(Tool::Cut),
            FRAME => Some(Tool::Frame),
            _ => None,
        }
    }

    /// The one line that says why asset `i` has no operation.
    pub(crate) fn nothing_to_make(&self, i: usize) -> String {
        let asset = &self.assets[i];
        match asset.tool.as_deref() {
            None if asset.own.is_empty() => format!("{} is empty, so there's nothing to make.", asset.name),
            None => format!("{} has no tool, so there's nothing to make.", asset.name),
            Some(tool) => format!("{}: {COZY} makes {EDIT} and {FRAME}, not {tool}, so there's nothing to make.", asset.name),
        }
    }

    /// How many pictures and videos asset `i`'s fields read: the boxes they mention that aren't text, each once (cl-1004).
    pub(crate) fn media_read(&self, i: usize) -> u32 {
        let mut read: Vec<usize> = (mentions_in(&Value::Object(self.assets[i].made.clone())).iter())
            .filter_map(|mention| self.mentioned(i, mention))
            .map(|(j, _)| j)
            .filter(|&j| self.assets[j].kind != "text")
            .collect();
        read.sort_unstable();
        read.dedup();
        read.len() as u32
    }

    /// Whether asset `i` has an operation that can make it.
    pub(crate) fn makes(&self, i: usize) -> bool {
        !self.assets[i].hollow
    }

    /// Every asset's state, in the project's terms.
    /// Whether this was read with the package tags `lock` knows now.
    pub(crate) fn knows_tags_of(&self, lock: &Lock) -> bool {
        self.reserved == lock.reserved && self.makes == lock.makes && self.workflows == lock.workflows
    }

    pub(crate) fn stand(&self, lock: &Lock) -> Vec<Standing> {
        let mut done = vec![Standing::default(); self.assets.len()];
        for &i in &self.order {
            done[i] = self.standing(i, lock, &done);
        }
        done
    }

    fn standing_state(&self, i: usize, lock: &Lock) -> (State, Option<Files>) {
        let asset = &self.assets[i];
        if asset.character().is_some() {
            return match asset.select_look(None) {
                Ok(view) => (State::Pinned { version: None }, Some(view.files())),
                Err(_) => (State::Missing, None),
            };
        }
        let held = self.held(i, lock);
        let versions = held.map(|held| held.versions.as_slice()).unwrap_or_default();
        if let Some(sha256) = &asset.pin {
            return match asset.selected_version_id.as_deref()
                .and_then(|id| versions.iter().find(|version| !version.is_failed() && version.id == id && version.main() == Some(sha256)))
                .or_else(|| asset.selected_version.and_then(|number| versions.iter().find(|version| !version.is_failed() && version.number == number && version.main() == Some(sha256))))
                .or_else(|| versions.iter().rev().find(|version| !version.is_failed() && version.main() == Some(sha256))) {
                Some(version) => (State::Pinned { version: Some(version.number) }, Some(version.files.clone())),
                None => (State::Pinned { version: None }, Some(Files::from([(asset.kind.clone(), sha256.clone())]))),
            };
        }
        if let Some(version) = held.and_then(folder::Asset::latest_succeeded) {
            return (State::Current(version.number), Some(version.files.clone()));
        }
        if asset.hollow && (!asset.description.is_empty() || asset.text.is_some()) {
            return (State::Words, Some(Files::new()));
        }
        (State::Missing, None)
    }

    /// The hash its box approves, else its newest version, else none. A hash that is a version's main file brings the version's whole file
    /// set; one that is none's is just that file.
    pub(crate) fn standing(&self, i: usize, lock: &Lock, done: &[Standing]) -> Standing {
        let asset = &self.assets[i];
        let reads = self.reading(i, lock, done);
        let basis = reads.as_ref().and_then(|reads| self.basis(i, reads));
        let enhanced = !asset.skips_rewrite()
            && asset
                .shown_enhanced()
                .is_some_and(|ep| match ep.basis.as_deref() {
                    None => false,
                    // Written before the shot it comes after was there: once that's known, it's written out again from what it showed.
                    Some(held) if held.starts_with(PLANNED) => self.planned_basis(i).as_deref() == Some(held) && !super::kept::seen(self, lock, done, i),
                    held => basis_holds(held, basis.as_deref()) && self.mentions_chosen(i, ep),
                });
        let inputs = reads.as_ref().map(|reads| self.key(i, reads, enhanced));
        let reads = reads.unwrap_or_default();
        let (state, files) = self.standing_state(i, lock);
        Standing { state, files, inputs, reads, basis, enhanced }
    }

    /// Whether asset `i` mentions each box that `rewrite` chose, by the name it has there. Else it was written for other names, and is made anew.
    /// By its mentions and not its `reads`: a mention that closes a cycle is sent too.
    pub(super) fn mentions_chosen(&self, i: usize, rewrite: &EnhancedPrompt) -> bool {
        if rewrite.selected_references.is_empty() {
            return true;
        }
        let mentioned: BTreeSet<usize> = self.effective_mentions_of(i).iter().filter_map(|mention| self.mentioned(i, mention)).map(|(j, _)| j).collect();
        rewrite.selected_references.iter().all(|id| {
            let mut names = id.match_indices(['.', ':']).map(|(at, _)| at).chain([id.len()]).map(|end| &id[..end]);
            names.any(|name| self.find(name).is_some_and(|j| mentioned.contains(&j)))
        })
    }

    /// What asset `i` reads now: what each it reads stands on. None while one has nothing; a tool skips what has nothing, and with nothing
    /// to read at all, it waits.
    fn reading(&self, i: usize, lock: &Lock, done: &[Standing]) -> Option<Vec<ReadNow>> {
        let tool = self.tool(i).is_some();
        let is_character = self.assets[i].character().is_some();
        let mut reads = vec![];
        for read in &self.assets[i].reads {
            let j = read.asset;
            if self.assets[j].character().is_some() {
                // Report invalid selections in the binder rather than waiting
                // for a tool-less node to render its missing take.
                let files = self.assets[j].select_look(graph::mention(&read.said))
                    .map(|view| view.files()).unwrap_or_default();
                reads.push(ReadNow { name: read.said.clone(), asset: j, files, number: read.number });
                continue;
            }
            // A deleted/missing fixed version is skipped here; the binder warns and continues without it
            // (Owner decision 2026-12-18).
            if let Some(number) = read.number {
                reads.extend(self.live_version_files(j, number, lock).map(|files| ReadNow { name: read.said.clone(), asset: j, files, number: Some(number) }));
                continue;
            }
            let name = self.assets[j].name.clone();
            if is_character {
                if let Some(files) = self.standing_state(j, lock).1 {
                    reads.push(ReadNow { name, asset: j, files, number: None });
                }
                continue;
            }
            match &done[j].files {
                Some(files) => reads.push(ReadNow { name, asset: j, files: files.clone(), number: None }),
                // What it only comes after isn't needed: it's made without.
                None if tool || read.only_after() => {}
                None => return None,
            }
        }
        // A timeline shows a take as its person picked it: larger. All else reads the take itself.
        if self.tool(i) == Some(Tool::Cut) {
            for read in &mut reads {
                let number = read.number.or_else(|| done[read.asset].version());
                let picked = number.and_then(|number| { let held = self.held(read.asset, lock)?; held.picked(held.version(number)?) });
                if let Some(upscale) = picked { read.files.clone_from(&upscale.files); }
            }
        }
        // Of the pictures kept with a take, those that are mentioned by name.
        for said in self.effective_mentions_of(i) {
            let Some((part, (j, number))) = graph::mention(&said).and_then(|read| read.part).zip(self.mentioned(i, &said)) else { continue };
            let Some(read) = reads.iter_mut().find(|read| read.asset == j && read.number == number) else { continue };
            if let Some(picture) = super::kept::picture(self, lock, done, j, number, part) {
                read.files.entry(part.to_owned()).or_insert(picture);
            }
        }
        (!tool || !reads.is_empty()).then_some(reads)
    }

    /// Version `number` of asset `j`, on record though deleted. A file it holds with no version of any yet is its first.
    /// Box `j`'s row in `lock`: under its name, else the row a delete of it set aside, while that keeps it. A render asked before the
    /// delete reads it as it was asked (a pickup from a take deleted since, a mention of a box deleted since), as long as it waits.
    pub(super) fn held<'a>(&self, j: usize, lock: &'a Lock) -> Option<&'a folder::Asset> {
        let asset = &self.assets[j];
        lock.asset(&asset.name).or_else(|| lock.set_aside_of(&asset.name, &asset.id))
    }

    /// Version `number` of asset `j`, only while it is live (not discarded/deleted and not failed).
    pub(super) fn live_version_files(&self, j: usize, number: u32, lock: &Lock) -> Option<Files> {
        let held = self.held(j, lock);
        if held.is_some_and(|held| {
            held.discarded.iter().any(|version| version.number == number)
                || held.version(number).is_some_and(folder::Version::is_failed)
        }) {
            return None;
        }
        self.version_files(j, number, lock)
    }

    pub(super) fn version_files(&self, j: usize, number: u32, lock: &Lock) -> Option<Files> {
        let asset = &self.assets[j];
        let held = self.held(j, lock);
        if let Some(version) = held.and_then(|held| held.on_record().find(|version| version.number == number && !version.is_failed())) {
            return Some(version.files.clone());
        }
        let none_yet = number == 1 && held.is_none_or(|held| held.own_takes().all(folder::Version::is_failed));
        asset.pin.as_ref().filter(|_| none_yet).map(|sha256| Files::from([(asset.kind.clone(), sha256.clone())]))
    }

    /// Its key, blind to names: eight hex digits of what makes it and its written fields, each box they mention numbered by first mention,
    /// then twelve for each of those boxes in that order (`parts`). So a rename changes no key.
    fn key(&self, i: usize, reads: &[ReadNow], enhanced: bool) -> String {
        let active_enh = (self.tool(i).is_none() && enhanced)
            .then(|| self.assets[i].shown_enhanced_effective())
            .flatten();
        self.key_with_enhanced(i, reads, active_enh)
    }

    /// Like [`Self::key`], parameterized on the exact [`EnhancedPrompt`] active for this render
    /// (`None` for `--no-enhance` / raw, `Some(ep)` for auto-prepared or explicit `--rewriter`
    /// drafts). Ensures fixed-seed memoization distinguishes `--no-enhance`, `native`, and `qwen4`,
    /// while matching exact replays before and after persisting `enhanced` onto the asset.
    pub(crate) fn key_with_enhanced(
        &self,
        i: usize,
        reads: &[ReadNow],
        active_enh: Option<&EnhancedPrompt>,
    ) -> String {
        let asset = &self.assets[i];
        let mut own = asset.made.clone();
        if let Some(tool) = &asset.tool {
            own.insert("tool".into(), json!(tool));
        }
        // A tool's key holds what it reads of its inputs.
        let tool = self.tool(i).is_some();
        let active_enh = (!tool).then_some(active_enh).flatten();
        // A rewrite that splits a Character falls back to Original. Its words
        // must still distinguish such requests in the render cache.
        let override_pos = active_enh.is_some_and(|ep| ep.prompt_non_empty().is_some())
            && !asset.reads.iter().any(|r| self.assets[r.asset].character().is_some());
        let override_neg = active_enh.is_some_and(|ep| ep.negative_non_empty().is_some());
        let mut inputs: Value = Value::Object(
            (asset.written.as_ref().unwrap_or(&asset.inputs).iter())
                .filter(|(field, _)| !tool || TOOL_INPUTS.contains(&field.as_str()))
                .filter(|(field, _)| !(override_pos && PRIMARY_PROMPT_FIELDS.contains(&field.as_str())))
                .filter(|(field, _)| !(override_neg && field.as_str() == NEGATIVE_PROMPT_FIELD))
                .map(|(field, value)| (field.clone(), value.clone()))
                .collect(),
        );
        let mut order = vec![];
        self.numbered(i, &mut inputs, &mut order);
        let step = inputs.as_object().and_then(|v| super::migrate::request_vocab::meaning_step(&asset.target, v));
        if let Some(step) = step.filter(|step| *step <= self.vocab) {
            own.insert("request_vocab".into(), json!(step));
        }
        own.insert("inputs".into(), inputs);
        if override_pos {
            let tags = self.tags(i).cloned().unwrap_or_default();
            let mut carried_refs: Vec<Value> = Vec::new();
            for (field, value) in &asset.inputs {
                if !PRIMARY_PROMPT_FIELDS.contains(&field.as_str()) {
                    continue;
                }
                for raw in mentions_in(value) {
                    if self.literal_tag(&tags, &raw) {
                        continue;
                    }
                    if let Some((j, None)) = self.mentioned(i, &raw)
                        && self.assets[j].text.is_some()
                    {
                        continue;
                    }
                    carried_refs.push(Value::String(format!("<{raw}>")));
                }
            }
            if !carried_refs.is_empty() {
                let mut carried_val = Value::Array(carried_refs);
                self.numbered(i, &mut carried_val, &mut order);
                own.insert("original_refs".into(), carried_val);
            }
        }
        if let Some(told) = asset.told.as_ref().filter(|_| !override_pos) {
            own.insert("told".into(), json!(told));
        }
        if let Some(ep) = active_enh {
            // Preserve model-native labels literally. Number only Original bindings above. Its words alone: `basis` is in the parts.
            let words = EnhancedPrompt {
                prompt: ep.prompt.clone(),
                negative_prompt: ep.negative_prompt.clone(),
                inferred_params: ep.inferred_params.clone(),
                selected_references: ep.selected_references.clone(),
                omitted_references: ep.omitted_references.clone(),
                pinned_references: ep.pinned_references.clone(),
                ..Default::default()
            };
            own.insert(ENHANCED.into(), words.to_value());
        }
        let parts: String = self.parts(i, reads, &mut order).into_iter().map(|(_, part)| part).collect();
        format!("{}{parts}", &digest(&Value::Object(own))[..OWN_PART])
    }

    /// Each mention under `value` with its box by number, first mentioned first, as `order` holds them: `<Amy.2>` is `<#0.2>`. A mention of
    /// nothing is numbered too, by its name, so a read that's gone moves nothing else. A tag stays as written.
    fn numbered(&self, i: usize, value: &mut Value, order: &mut Vec<Result<usize, String>>) {
        let tags = self.tags(i).cloned().unwrap_or_default();
        let mut walk = |text: &mut String| {
            *text = mentions_replaced(text, &mut |inner| {
                if self.literal_tag(&tags, inner) {
                    return None;
                }
                let (role, stripped) = graph::strip_role(inner);
                let (named, prefix, rest) = match (self.mentioned(i, inner), self.dotted_box(stripped)) {
                    (Some((j, _)), Some(_)) => (Ok(j), role.canonical_prefix(), ""),
                    (Some((j, _)), None) => {
                        let read = graph::mention(inner)?;
                        (Ok(j), read.canonical_prefix(), read.suffix(inner))
                    }
                    (None, _) => {
                        let read = graph::mention(inner)?;
                        (Err(name_key(read.name)), read.canonical_prefix(), read.suffix(inner))
                    }
                };
                let k = order.iter().position(|held| *held == named).unwrap_or_else(|| {
                    order.push(named);
                    order.len() - 1
                });
                Some(format!("<{prefix}#{k}{rest}>"))
            });
        };
        each_text(value, &mut walk);
    }

    fn read_signature(&self, i: usize, read: &ReadNow, tool: bool) -> Value {
        let of = &self.assets[read.asset];
        if of.character().is_some() {
            return of.select_look(graph::mention(&read.name)).map_or(Value::Null, |view| view.signature(of));
        }
        let files: Vec<_> = read.files.iter().filter(|(role, _)| role.as_str() != CLEANED).map(|(_, sha)| sha).collect();
        if tool || read.asset == i { json!({"files": files}) } else { json!({"description": of.description, "files": files}) }
    }

    /// What each box asset `i` mentions sends, in `order`, by name: a text box its words, numbered on, and a box its files and description,
    /// of each version read. Calcifer's own tools read files alone.
    fn parts(&self, i: usize, reads: &[ReadNow], order: &mut Vec<Result<usize, String>>) -> Vec<(String, String)> {
        let tool = self.tool(i).is_some();
        let mut parts = vec![];
        let mut k = 0;
        while k < order.len() {
            let j = match &order[k] {
                Ok(j) => *j,
                Err(name) => {
                    parts.push((name.clone(), GONE.to_owned()));
                    k += 1;
                    continue;
                }
            };
            let of = &self.assets[j];
            let held = match of.text.as_ref().filter(|_| self.assets[i].inlined.contains(&j)) {
                Some(text) => {
                    let mut words = json!(text);
                    self.numbered(i, &mut words, order);
                    json!({"text": words})
                }
                None => {
                    let mut read: Vec<(Option<u32>, Value)> = reads.iter().filter(|read| read.asset == j).map(|read| {
                        (read.number, self.read_signature(i, read, tool))
                    }).collect();
                    read.sort_by_key(|(number, _)| *number);
                    json!(read)
                }
            };
            parts.push((of.name.clone(), digest(&held)[..READ_PART].to_owned()));
            k += 1;
        }
        parts
    }

    /// The words asset `i` is made from, its text assets' in them, what leads first, as a version keeps them: its Enhanced draft's when
    /// `enhanced` (`Standing::enhanced`). Calcifer's own tools have none.
    pub(crate) fn text(&self, i: usize, enhanced: bool) -> Option<String> {
        if self.tool(i).is_some() {
            return None;
        }
        let asset = &self.assets[i];
        let active_enh = enhanced.then(|| asset.shown_enhanced_effective()).flatten();
        let override_neg = active_enh.is_some_and(|ep| ep.negative_non_empty().is_some());
        let inputs = &asset.inputs;
        let mut words = vec![];
        if let Some(prompt) = active_enh.and_then(EnhancedPrompt::prompt_non_empty) {
            let trimmed = prompt.trim();
            if trimmed.contains(char::is_whitespace) {
                words.push(trimmed);
            }
        } else if let Some(value) = inputs.get(PROMPT) {
            words_in(value, &mut words);
        }
        for (field, value) in inputs {
            if field == PROMPT {
                continue;
            }
            if override_neg && field == NEGATIVE_PROMPT_FIELD {
                continue;
            }
            words_in(value, &mut words);
        }
        if let Some(neg) = active_enh.and_then(EnhancedPrompt::negative_non_empty) {
            let trimmed = neg.trim();
            if trimmed.contains(char::is_whitespace) {
                words.push(trimmed);
            }
        }
        (!words.is_empty()).then(|| words.join("\n\n"))
    }

}

/// Every string of `value` that holds more than a word, in order: what's said, not a shape or a mention.
fn words_in<'a>(value: &'a Value, words: &mut Vec<&'a str>) {
    match value {
        Value::String(text) if text.trim().contains(char::is_whitespace) => words.push(text.trim()),
        Value::Array(items) => items.iter().for_each(|item| words_in(item, words)),
        Value::Object(fields) => fields.values().for_each(|field| words_in(field, words)),
        _ => {}
    }
}

/// `tool` as the key holds it: no release, no root namespace, and local code by its directory's name, with the function it names, so moving
/// from a checkout to the published package changes no key.
pub(crate) fn plain_tool(tool: &str, folder: &Folder) -> String {
    let with = tool.trim();
    if api::target::written_as_path(with) || with.ends_with(".py") {
        let dir_name = |path: &str| {
            let name = path.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or(path).to_owned();
            name.strip_suffix(".py").map(str::to_owned).unwrap_or(name)
        };
        let home = platform::paths::login_home().unwrap_or_default();
        return match api::target::local(with, &folder.dir, &home).and_then(|path| api::code::split(&path)) {
            Some((path, Some(function))) => format!("{}/{function}", dir_name(&path.to_string_lossy())),
            _ => dir_name(with),
        };
    }
    let path = with.split('@').next().unwrap_or(with);
    path.strip_prefix("_/").unwrap_or(path).to_owned()
}

/// Each mention under `value`, with where: `prompt`, `tracks.0.clips.1`.
fn said_in(value: &Value, place: String, found: &mut Vec<(String, String)>) {
    match value {
        Value::String(text) => found.extend(mentions(text).into_iter().map(|mention| (mention.to_owned(), place.clone()))),
        Value::Array(items) => items.iter().enumerate().for_each(|(n, item)| said_in(item, format!("{place}.{n}"), found)),
        Value::Object(fields) => fields.iter().for_each(|(field, item)| said_in(item, format!("{place}.{field}"), found)),
        _ => {}
    }
}

/// Prompt strings inside a `video_timeline` (v1 spans/segments or v2 shots) that can reference text boxes.
fn timeline_prompt_strings(timeline: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    for span in timeline.get("generate").and_then(Value::as_array).into_iter().flatten() {
        if let Some(p) = span.get("prompt").and_then(Value::as_str) {
            out.push(p);
        }
        for seg in span.get("segments").and_then(Value::as_array).into_iter().flatten() {
            if let Some(p) = seg.get("prompt").and_then(Value::as_str) {
                out.push(p);
            }
        }
    }
    for shot in timeline.get("shots").and_then(Value::as_array).into_iter().flatten() {
        if let Some(p) = shot.get("prompt").and_then(Value::as_str) {
            out.push(p);
        }
    }
    out
}

/// Each text under `value` with nothing after its last word.
pub(super) fn end_trimmed(value: &mut Value) {
    match value {
        Value::String(text) => text.truncate(text.trim_end().len()),
        Value::Array(items) => items.iter_mut().for_each(end_trimmed),
        Value::Object(fields) => fields.values_mut().for_each(end_trimmed),
        _ => {}
    }
}

fn text_of(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => String::new(),
    }
}

/// Stored `name` as a project reads it. A name holds no `.` (decision 4): one written with one, from before that, reads as its `_` form.
pub(super) fn read_as(name: &str) -> String {
    name.replace('.', "_")
}

/// `name`, refused unless it can be a name: the project is wrong, and nothing is rendered from it.
pub(crate) fn named(name: &str) -> Result<(), Error> {
    if is_name(name) {
        return Ok(());
    }
    let why = match name.contains([' ', ',']) {
        true => "names can't contain spaces or commas",
        false if name.contains('.') => "names can't contain `.`, because `<name.2>` means a version of a box and `<name.word>` one of its extras",
        false => "names can only contain letters, digits, `_` and `-`",
    };
    Err(invalid("project_name", format!("`{name}` won't work: {why}. Use `{}` instead.", as_name(name))))
}

/// Whether something new can go by `name`, a person having typed it.
pub(crate) fn new_name(name: &str) -> Result<(), Error> {
    named(name)?;
    match can_take(name) {
        true => Ok(()),
        false => Err(invalid("project_name", format!("`{name}` is what a box calls itself in its own text. Use `{name}_2` instead."))),
    }
}

/// Whether `mention` is a bare `<self>` (no fixed version), which is refused as a cycle guard.
pub(crate) fn is_bare_self(mention: &str) -> bool {
    graph::mention(mention).is_some_and(|read| name_key(read.name) == SELF && read.version.is_none())
        || name_key(mention) == SELF
}

/// How a name is taken out, where nobody knows which of a box's words has it.
pub(super) const OUT: &str = "Take it out";

fn no_bare_self(said: &str) -> String {
    let prefix = graph::strip_role(said).0.written_prefix();
    format!("<{said}> would read its own newest version, which changes with every render. Write <{prefix}self.1> to name the version to start from.")
}

/// The sha256 a box's `approved` names, as its Doc reads it: none where it names none, or none that reads.
pub(super) fn approved_file(approved: Option<&Value>, lock: &Lock) -> Option<String> {
    match approved {
        None | Some(Value::Null) => None,
        Some(value) => file_named(&text_of(Some(value)), lock).ok(),
    }
}

/// Only its first media may initialize an approval. An explicit unpin stays unpinned.
pub(super) fn can_initialize_approval(folder: &Folder, name: &str) -> Result<bool, Error> {
    let approved = folder.reading_boxes(|written| written.get(name).and_then(|held| held.get("approved")).cloned())?;
    folder.reading_lock(|lock| approved_file(approved.as_ref(), lock).is_none() && lock.asset(name).is_none_or(|held| !held.has_versions()))
}

/// The sha256 a file pin's value names, or how it fails, to follow "{name}'s {field}".
fn file_named(written: &str, lock: &Lock) -> Result<String, String> {
    if written.is_empty() || !written.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(" isn't a file hash, so Cozy ignored {written}. Import {} in the browser instead.", quoted(written)));
    }
    match lock.matching(&written.to_ascii_lowercase()).as_slice() {
        [file] => Ok(file.sha256.clone()),
        [] => Err(format!(": no file's hash starts with {written}. Import the file in the browser.")),
        several => Err(format!(": {written} matches {} files. Approve the version you mean again.", several.len())),
    }
}

/// `text` as one word on a command line.
fn quoted(text: &str) -> String {
    match text.bytes().any(|byte| byte.is_ascii_whitespace() || b"'\"$&;|<>()*?#`".contains(&byte)) {
        true => format!("'{}'", text.replace('\'', r"'\''")),
        false => text.to_owned(),
    }
}

/// `text` as it calls something new, if it can: through `as_name`, so a `.` is `_`.
pub(crate) fn plain_name(text: &str) -> Option<String> {
    let name = as_name(text);
    (!name_key(&name).is_empty()).then_some(name)
}

/// `wanted`, or counting up if something in the project goes by it, or versions wait in the lock for it: `hero_2`, and `shot_1` is `shot_2`.
pub(crate) fn free_name(doc: &Doc, lock: &Lock, wanted: &str) -> String {
    free_of(|name| doc.find(name).is_some(), lock, wanted)
}

/// `free_name`, of what `holds` says the project goes by.
pub(super) fn free_of(holds: impl Fn(&str) -> bool, lock: &Lock, wanted: &str) -> String {
    let taken = |name: &str| {
        [ALL, SELF].contains(&name_key(name).as_str())
            || holds(name)
            || lock.assets.get(&name_key(name)).is_some_and(|held| !held.versions.is_empty())
    };
    if !taken(wanted) {
        return wanted.to_owned();
    }
    let counted = wanted.rsplit_once('_').filter(|(stem, _)| !stem.is_empty()).and_then(|(stem, number)| Some((stem, number.parse::<u32>().ok()?)));
    let (stem, from) = counted.map_or((wanted, 2), |(stem, number)| (stem, u64::from(number) + 1));
    (from..).map(|n| format!("{stem}_{n}")).find(|name| !taken(name)).expect("a free name")
}

/// What a person who typed `name` is told when the project has it.
pub(crate) fn name_taken(doc: &Doc, name: &str) -> Error {
    let there = doc.find(name).map_or(name, |i| doc.assets[i].name.as_str());
    Error::new(Kind::Conflict, "asset_exists", format!("There's already a box called {there} in this project.")).remedy(format!("Use another name, or edit {there} instead."))
}

/// Whether a text asset can go by `name`: not a tag of a package this project uses.
pub(crate) fn refuse_tag(lock: &Lock, name: &str) -> Result<(), Error> {
    match lock.reserved.iter().find(|(_, tags)| is_tag(tags, name)) {
        Some((tool, _)) => Err(Error::new(Kind::Validation, "asset_name_reserved", format!("{name} is a tag of {tool}, so <{name}> in a prompt means that tag.")).remedy("Call it something else.")),
        None => Ok(()),
    }
}

/// Text trimmed, numbers as floats, keys sorted: a comment, a reformat or key order changes nothing.
pub(super) fn canonical(value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(text.trim().to_owned()),
        Value::Number(number) => number.as_f64().map_or_else(|| value.clone(), |float| json!(float)),
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        Value::Object(fields) => {
            let sorted: BTreeMap<&String, Value> = fields.iter().map(|(field, value)| (field, canonical(value))).collect();
            Value::Object(sorted.into_iter().map(|(field, value)| (field.clone(), value)).collect())
        }
        _ => value.clone(),
    }
}

pub(super) fn digest(value: &Value) -> String {
    hex::encode(Sha256::digest(canonical(value).to_string().as_bytes()))
}

/// How much of a key says what makes it and its inputs, and how much says each read.
const OWN_PART: usize = 8;
const BASIS_PART: usize = 16;
const READ_PART: usize = 12;
/// A part for a box a mention names that's gone.
const GONE: &str = "------------";

/// Each text under `value`, changed by `with`.
pub(super) fn each_text(value: &mut Value, with: &mut dyn FnMut(&mut String)) {
    match value {
        Value::String(text) => with(text),
        Value::Array(items) => items.iter_mut().for_each(|item| each_text(item, with)),
        Value::Object(fields) => fields.values_mut().for_each(|item| each_text(item, with)),
        _ => {}
    }
}

/// `first` and `second` as the project spells them: one name, as names match by `name_key`.
fn one_name_twice(first: &str, second: &str) -> Error {
    let said = format!("{first} and {second} count as the same name, because names ignore case and treat `_` and `-` alike.");
    invalid("project_name_twice", said).remedy(format!("Rename {second}."))
}

pub(super) fn invalid(code: &str, message: String) -> Error {
    Error::new(Kind::Validation, code, message)
}

/// Whether `name` is one of a package's `tags`, in any case.
fn is_tag(tags: &[String], name: &str) -> bool {
    // `<d>[German] Guten Tag.</d>`, a line that's spoken, as H3's own form has it.
    name == "d" || tags.iter().any(|tag| name_key(tag) == name_key(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::folder::Version;
    use super::super::written::{Boxed, Written};

    #[test]
    fn asset_type_validation_normalizes_valid_values_and_rejects_invalid() {
        assert_eq!(asset_type(None).unwrap(), None);
        assert_eq!(asset_type(Some(&Value::Null)).unwrap(), None);
        assert_eq!(asset_type(Some(&json!("character"))).unwrap(), Some("character"));
        assert_eq!(asset_type(Some(&json!("Character"))).unwrap(), Some("character"));
        assert_eq!(asset_type(Some(&json!(" PROP "))).unwrap(), Some("prop"));
        assert_eq!(asset_type(Some(&json!("ENVIRONMENT"))).unwrap(), Some("environment"));

        for bad in [json!(""), json!("background"), json!("scene"), json!(123), json!(true)] {
            let err = asset_type(Some(&bad)).unwrap_err();
            assert_eq!(err.code, ASSET_TYPE, "expected validation error for {bad}");
        }
    }

    #[test]
    fn doc_persists_asset_type_as_platform_metadata_outside_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    fields: vec![
                        ("tool".into(), json!("qwen-image-2/image")),
                        ("asset_type".into(), json!("Character")),
                        ("prompt".into(), json!("A red fox")),
                    ],
                    at: None,
                },
                Boxed {
                    id: "plain-id".into(),
                    name: "plain".into(),
                    fields: vec![
                        ("tool".into(), json!("qwen-image-2/image")),
                        ("prompt".into(), json!("Untagged box")),
                    ],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &written, &Lock::default()).unwrap();
        let hero = doc.find("hero").unwrap();
        assert_eq!(doc.assets[hero].asset_type.as_deref(), Some("character"));
        assert!(!doc.inputs_of(hero).contains_key(ASSET_TYPE));
        assert!(!doc.assets[hero].own.contains(ASSET_TYPE));
        assert_eq!(doc.flat_fields(hero).get(ASSET_TYPE), Some(&json!("character")));

        let plain = doc.find("plain").unwrap();
        assert_eq!(doc.assets[plain].asset_type, None);
        assert!(!doc.flat_fields(plain).contains_key(ASSET_TYPE));

        let invalid_written = Written {
            head: vec![],
            boxes: vec![Boxed {
                id: "bad-id".into(),
                name: "bad".into(),
                fields: vec![("asset_type".into(), json!("invalid_kind"))],
                at: None,
            }],
        };
        let doc = Doc::of(&Folder::at(dir.path()), &invalid_written, &Lock::default()).unwrap();
        assert_eq!(doc.assets[0].asset_type, None);
        assert!(doc.warnings.iter().any(|warning| warning.message.contains("invalid_kind")), "it's said on its box");
    }

    #[test]
    fn caching_cleaned_variant_preserves_downstream_inputs_and_reads_digests() {
        let dir = tempfile::tempdir().unwrap();
        let orig = format!("sha256:{}", "a".repeat(64));
        let cleaned = format!("sha256:{}", "b".repeat(64));
        let written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "hero-id".into(),
                    name: "hero".into(),
                    fields: vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))],
                    at: None,
                },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![
                        ("tool".into(), json!("minimax-h3/generate")),
                        ("prompt".into(), json!("<hero> walks down the street")),
                    ],
                    at: None,
                },
            ],
        };

        let mut lock_before = Lock::default();
        lock_before.asset_mut("hero", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig.clone())]),
            ..Default::default()
        });
        let doc = Doc::of(&Folder::at(dir.path()), &written, &lock_before).unwrap();
        let shot = doc.find("shot").unwrap();
        let stand_before = doc.stand(&lock_before);
        let reads_before = doc.reads_of(shot, &stand_before[shot].reads);

        let mut lock_after = lock_before.clone();
        lock_after.asset_mut("hero", "image").versions[0]
            .files
            .insert(CLEANED.to_owned(), cleaned);
        let stand_after = doc.stand(&lock_after);
        let reads_after = doc.reads_of(shot, &stand_after[shot].reads);

        assert_eq!(stand_before[shot].inputs, stand_after[shot].inputs);
        assert_eq!(reads_before, reads_after);
    }

    #[test]
    fn edit_mention_separates_memo_keys_and_preserves_reads_and_typo_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let orig = format!("sha256:{}", "a".repeat(64));
        let mut lock = Lock::default();
        lock.asset_mut("studio", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig.clone())]),
            ..Default::default()
        });

        let make_doc = |box_name: &str, prompt: &str| {
            let written = Written {
                head: vec![],
                boxes: vec![
                    Boxed { id: "s-id".into(), name: box_name.into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                    Boxed {
                        id: "e-id".into(),
                        name: "relight".into(),
                        fields: vec![("tool".into(), json!("qwen-image-2/image")), ("prompt".into(), json!(prompt))],
                        at: None,
                    },
                ],
            };
            Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap()
        };

        let doc_plain = make_doc("studio", "<studio> warm sunlight");
        let doc_edit = make_doc("studio", "<edit:studio> warm sunlight");
        let doc_upper = make_doc("studio", "<EDIT:studio> warm sunlight");

        let stand_plain = doc_plain.stand(&lock);
        let stand_edit = doc_edit.stand(&lock);
        let stand_upper = doc_upper.stand(&lock);
        let r_plain = doc_plain.find("relight").unwrap();
        let r_edit = doc_edit.find("relight").unwrap();
        let r_upper = doc_upper.find("relight").unwrap();

        // `<studio>` vs `<edit:studio>` MUST produce distinct memo keys (`<#0>` vs `<edit:#0>`)
        assert_ne!(stand_plain[r_plain].inputs, stand_edit[r_edit].inputs);
        // Case-insensitive `<EDIT:studio>` normalizes to the same `<edit:#0>` memo key
        assert_eq!(stand_edit[r_edit].inputs, stand_upper[r_upper].inputs);

        // Renaming `studio` -> `stage` preserves the memo key for `<edit:stage>`
        let mut lock_renamed = Lock::default();
        lock_renamed.asset_mut("stage", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig)]),
            ..Default::default()
        });
        let doc_renamed = Doc::of(
            &Folder::at(dir.path()),
            &Written {
                head: vec![],
                boxes: vec![
                    Boxed { id: "s-id".into(), name: "stage".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                    Boxed {
                        id: "e-id".into(),
                        name: "relight".into(),
                        fields: vec![("tool".into(), json!("qwen-image-2/image")), ("prompt".into(), json!("<edit:stage> warm sunlight"))],
                        at: None,
                    },
                ],
            },
            &lock_renamed,
        )
        .unwrap();
        let stand_renamed = doc_renamed.stand(&lock_renamed);
        assert_eq!(stand_edit[r_edit].inputs, stand_renamed[doc_renamed.find("relight").unwrap()].inputs);

        // `reads_of` includes `prompt` when referencing `<edit:studio>`
        let reads = doc_edit.reads_of(r_edit, &stand_edit[r_edit].reads);
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].name, "studio");
        assert_eq!(reads[0].at, vec!["prompt".to_owned()]);

        // Typo suggestion and bare `<edit:self>` preserve `edit:`
        assert!(doc_edit.not_there("edit:studo", &[], &lock).contains("Did you mean studio?"));
        assert!(doc_edit.not_there("edit:studo.1", &[], &lock).contains("Did you mean studio?"));
        let self_doc = make_doc("studio", "<edit:self> warm sunlight");
        assert!(self_doc.warnings.iter().any(|w| w.message.contains("<edit:self>") && w.message.contains("<edit:self.1>")));
    }

    #[test]
    fn slot_mentions_separate_memo_keys_normalize_case_and_preserve_reads_and_typos() {
        let dir = tempfile::tempdir().unwrap();
        let orig = format!("sha256:{}", "a".repeat(64));
        let mut lock = Lock::default();
        lock.asset_mut("opening", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig.clone())]),
            ..Default::default()
        });

        let make_doc = |box_name: &str, prompt: &str| {
            let written = Written {
                head: vec![],
                boxes: vec![
                    Boxed { id: "o-id".into(), name: box_name.into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                    Boxed {
                        id: "s-id".into(),
                        name: "shot".into(),
                        fields: vec![("tool".into(), json!("minimax-h3/generate")), ("prompt".into(), json!(prompt))],
                        at: None,
                    },
                ],
            };
            Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap()
        };

        let doc_plain = make_doc("opening", "<opening> camera pans");
        let doc_ff = make_doc("opening", "<first-frame:opening> camera pans");
        let doc_ff_snake = make_doc("opening", "<FIRST_FRAME:opening> camera pans");
        let doc_lf = make_doc("opening", "<last-frame:opening> camera pans");

        let stand_plain = doc_plain.stand(&lock);
        let stand_ff = doc_ff.stand(&lock);
        let stand_ff_snake = doc_ff_snake.stand(&lock);
        let stand_lf = doc_lf.stand(&lock);

        let s_plain = doc_plain.find("shot").unwrap();
        let s_ff = doc_ff.find("shot").unwrap();
        let s_ff_snake = doc_ff_snake.find("shot").unwrap();
        let s_lf = doc_lf.find("shot").unwrap();

        // Plain vs first-frame vs last-frame MUST produce distinct memo keys
        assert_ne!(stand_plain[s_plain].inputs, stand_ff[s_ff].inputs);
        assert_ne!(stand_ff[s_ff].inputs, stand_lf[s_lf].inputs);
        // Kebab-case / snake_case / uppercase slot prefixes normalize to the same memo key
        assert_eq!(stand_ff[s_ff].inputs, stand_ff_snake[s_ff_snake].inputs);

        // `reads_of` tracks dependency edges cleanly for slot mentions
        let reads = doc_ff.reads_of(s_ff, &stand_ff[s_ff].reads);
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].name, "opening");
        assert_eq!(reads[0].at, vec!["prompt".to_owned()]);
        assert_eq!(doc_ff.upstream[s_ff], vec![doc_ff.find("opening").unwrap()]);

        // Typo suggestion and bare `<first-frame:self>` preserve the slot prefix
        assert!(doc_ff.not_there("first-frame:openng", &[], &lock).contains("Did you mean opening?"));
        assert!(doc_ff.not_there("last-frame:openng.1", &[], &lock).contains("Did you mean opening?"));
        let self_doc = make_doc("opening", "<first-frame:self> camera pans");
        assert!(self_doc.warnings.iter().any(|w| w.message.contains("<first-frame:self>") && w.message.contains("<first-frame:self.1>")));
    }

    #[test]
    fn changing_asset_description_updates_downstream_reads_and_memo_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let orig = format!("sha256:{}", "a".repeat(64));
        let mut lock = Lock::default();
        lock.asset_mut("hero", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig)]),
            ..Default::default()
        });

        let build_doc = |desc: Option<&str>| {
            let mut hero_fields = vec![("node_kind".into(), json!("image")), ("asset_type".into(), json!("character"))];
            if let Some(d) = desc {
                hero_fields.push(("description".into(), json!(d)));
            }
            let written = Written {
                head: vec![],
                boxes: vec![
                    Boxed { id: "hero-id".into(), name: "hero".into(), fields: hero_fields, at: None },
                    Boxed {
                        id: "shot-id".into(),
                        name: "shot".into(),
                        fields: vec![
                            ("tool".into(), json!("minimax-h3/generate")),
                            ("prompt".into(), json!("<hero> walks across the bridge")),
                        ],
                        at: None,
                    },
                ],
            };
            Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap()
        };

        let doc_empty = build_doc(None);
        let doc_desc1 = build_doc(Some("Red-haired ranger in a green cloak."));
        let doc_desc2 = build_doc(Some("Silver-haired knight in dark steel armor."));

        let hero_idx = doc_desc1.find("hero").unwrap();
        assert_eq!(doc_desc1.flat_fields(hero_idx).get("description"), Some(&json!("Red-haired ranger in a green cloak.")));

        let shot_empty = doc_empty.find("shot").unwrap();
        let shot_desc1 = doc_desc1.find("shot").unwrap();
        let shot_desc2 = doc_desc2.find("shot").unwrap();

        let stand_empty = doc_empty.stand(&lock);
        let stand_desc1 = doc_desc1.stand(&lock);
        let stand_desc2 = doc_desc2.stand(&lock);

        assert_ne!(stand_empty[shot_empty].inputs, stand_desc1[shot_desc1].inputs);
        assert_ne!(stand_desc1[shot_desc1].inputs, stand_desc2[shot_desc2].inputs);
        assert_ne!(
            doc_empty.reads_of(shot_empty, &stand_empty[shot_empty].reads),
            doc_desc1.reads_of(shot_desc1, &stand_desc1[shot_desc1].reads),
        );
    }

    #[test]
    fn enhanced_prompts_scope_by_model_key_inline_text_resolve_mentions_and_isolate_memo_keys() {
        let dir = tempfile::tempdir().unwrap();
        let orig_a = format!("sha256:{}", "a".repeat(64));
        let orig_b = format!("sha256:{}", "b".repeat(64));
        let mut lock = Lock::default();
        lock.asset_mut("hero", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig_a)]),
            ..Default::default()
        });
        lock.asset_mut("other", "image").versions.push(Version {
            number: 1,
            files: Files::from([("image".to_owned(), orig_b)]),
            ..Default::default()
        });

        let build = |tool: &str, models: Option<Value>, enhanced: Value, original: &str| {
            let mut fields = vec![
                ("tool".into(), json!(tool)),
                ("prompt".into(), json!(original)),
                ("enhanced".into(), enhanced),
            ];
            if let Some(m) = models {
                fields.push(("models".into(), m));
            }
            let written = Written {
                head: vec![],
                boxes: vec![
                    Boxed { id: "style-id".into(), name: "style".into(), fields: vec![("text".into(), json!("cinematic 35mm grain"))], at: None },
                    Boxed { id: "hero-id".into(), name: "hero".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                    Boxed { id: "other-id".into(), name: "other".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                    Boxed { id: "shot-id".into(), name: "shot".into(), fields, at: None },
                ],
            };
            Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap()
        };

        let pony_models = json!({ "model": { "ref": "purplesmartai/pony-diffusion-v6-xl@0.1.0" } });
        let pony = |negative: &str, basis: &Value| json!({
            "sdxl/image@purplesmartai/pony-diffusion-v6-xl": {
                "prompt": "score_9, <style>, <edit:hero> in moonlight",
                "negative_prompt": negative,
                "active": true,
                "basis": basis
            },
            "flux.3-klein/image": {
                "prompt": "Natural photo of <other> at noon"
            }
        });
        // Shown but written from nothing known: Original's words go.
        let unstamped = build("sdxl/image", Some(pony_models.clone()), pony("score_4, blurry", &Value::Null), "Original intent referencing <other>");
        let shot0 = unstamped.find("shot").unwrap();
        let stand0 = unstamped.stand(&lock);
        assert!(unstamped.enhanced_stale(shot0, &stand0));
        assert!(unstamped.enhanced_in_force(shot0, &stand0).is_none());
        let basis = json!(stand0[shot0].basis.clone().expect("basis"));
        let doc1 = build("sdxl/image", Some(pony_models.clone()), pony("score_4, blurry", &basis), "Original intent referencing <other>");
        let shot1 = doc1.find("shot").unwrap();
        let stand1 = doc1.stand(&lock);
        assert!(!doc1.enhanced_stale(shot1, &stand1));
        let active = doc1.enhanced_in_force(shot1, &stand1).expect("Enhanced in force for Pony");
        assert_eq!(active.prompt.as_deref(), Some("score_9, cinematic 35mm grain, <edit:hero> in moonlight"));
        assert_eq!(active.negative_prompt.as_deref(), Some("score_4, blurry"));
        assert!(!doc1.inputs_of(shot1).contains_key(ENHANCED));
        assert!(doc1.flat_fields(shot1).contains_key(ENHANCED));
        assert!(doc1.authoring_fields(shot1).contains_key(ENHANCED));
        // Under cl-1386 (#4784, 61314bcad), Original owns all media dependencies while Enhanced
        // text (such as `<edit:hero>` or `<image1>`) must never invent an upstream edge; `<style>`
        // text boxes are still inlined into Enhanced.
        let hero_idx = doc1.find("hero").unwrap();
        let other_idx = doc1.find("other").unwrap();
        let style_idx = doc1.find("style").unwrap();
        assert_eq!(doc1.upstream[shot1], vec![other_idx]);
        assert!(!doc1.upstream[shot1].contains(&hero_idx));
        assert_eq!(doc1.assets[shot1].inlined, vec![style_idx]);
        assert!(doc1.text(shot1, true).unwrap().contains("score_9, cinematic 35mm grain"));
        assert!(!doc1.text(shot1, true).unwrap().contains("Original intent"));
        // A new Original makes the draft stale.
        let mut edited = build("sdxl/image", Some(pony_models.clone()), pony("score_4, blurry", &basis), "Edited intent referencing <other>");
        let shot_edited = edited.find("shot").unwrap();
        assert!(edited.enhanced_stale(shot_edited, &edited.stand(&lock)));
        // Nothing to say of it where the box skips the rewrite.
        edited.assets[shot_edited].rewriter = Some("off".into());
        assert!(!edited.enhanced_stale(shot_edited, &edited.stand(&lock)));

        // Non-bracket Enhanced prompt still preserves Original's `<hero>` in `upstream`, `reads`,
        // and the memo key so regenerating `<hero>` marks the shot stale.
        let doc_no_brackets = build(
            "ideogram-4-6/image",
            None,
            json!({
                "ideogram-4-6/image": {
                    "prompt": "Portrait of the woman from Image 1 in warm afternoon sunlight",
                    "active": true
                }
            }),
            "<hero> in warm afternoon sunlight",
        );
        let shot_nb = doc_no_brackets.find("shot").unwrap();
        let hero_nb = doc_no_brackets.find("hero").unwrap();
        assert_eq!(doc_no_brackets.upstream[shot_nb], vec![hero_nb]);
        let stand_nb_before = doc_no_brackets.stand(&lock);
        let mut lock_updated = lock.clone();
        lock_updated.asset_mut("hero", "image").versions.push(Version {
            number: 2,
            files: Files::from([("image".to_owned(), format!("sha256:{}", "c".repeat(64)))]),
            ..Default::default()
        });
        let stand_nb_after = doc_no_brackets.stand(&lock_updated);
        assert_ne!(stand_nb_before[shot_nb].inputs, stand_nb_after[shot_nb].inputs);

        // Text box in Original wrapping media/edit mentions (`<cast>` -> `"<hero> beside <edit:other>"`)
        // still exposes `<hero>` and `<other>` in `upstream`, `reads_of`, and memo keys when Enhanced
        // is active with zero `<...>` brackets (and cyclic text boxes terminate cleanly).
        let cast_written = Written {
            head: vec![],
            boxes: vec![
                Boxed {
                    id: "cast-id".into(),
                    name: "cast".into(),
                    fields: vec![("text".into(), json!("<hero> in a blue coat beside <edit:other> and <cycle>"))],
                    at: None,
                },
                Boxed {
                    id: "cycle-id".into(),
                    name: "cycle".into(),
                    fields: vec![("text".into(), json!("loop <cast>"))],
                    at: None,
                },
                Boxed { id: "hero-id".into(), name: "hero".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                Boxed { id: "other-id".into(), name: "other".into(), fields: vec![("node_kind".into(), json!("image"))], at: None },
                Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![
                        ("tool".into(), json!("ideogram-4-6/image")),
                        ("prompt".into(), json!("<cast> at sunset")),
                        (
                            "enhanced".into(),
                            json!({
                                "ideogram-4-6/image": {
                                    "prompt": "Warm sunset edit of Image 1 placing the person from Image 2 on the terrace",
                                    "active": true
                                }
                            }),
                        ),
                    ],
                    at: None,
                },
            ],
        };
        let doc_cast = Doc::of(&Folder::at(dir.path()), &cast_written, &lock).unwrap();
        let shot_cast = doc_cast.find("shot").unwrap();
        let hero_cast = doc_cast.find("hero").unwrap();
        let other_cast = doc_cast.find("other").unwrap();
        assert_eq!(doc_cast.upstream[shot_cast], vec![hero_cast, other_cast]);
        let stand_cast_before = doc_cast.stand(&lock);
        let stand_cast_after = doc_cast.stand(&lock_updated);
        assert_ne!(stand_cast_before[shot_cast].inputs, stand_cast_after[shot_cast].inputs);

        // Editing an INACTIVE model slot (`flux.3-klein/image`) must NOT bust the active memo key!
        let mut other_slot = pony("score_4, blurry", &basis);
        other_slot["flux.3-klein/image"]["prompt"] = json!("COMPLETELY DIFFERENT INACTIVE PROMPT");
        let doc2 = build("sdxl/image", Some(pony_models.clone()), other_slot, "Original intent referencing <other>");
        let stand2 = doc2.stand(&lock);
        assert_eq!(stand1[shot1].inputs, stand2[doc2.find("shot").unwrap()].inputs);

        // Editing the ACTIVE model's negative_prompt DOES change the memo key.
        let doc3 = build("sdxl/image", Some(pony_models), pony("score_4, blurry, watermark", &basis), "Original intent referencing <other>");
        let stand3 = doc3.stand(&lock);
        assert_ne!(stand1[shot1].inputs, stand3[doc3.find("shot").unwrap()].inputs);

        // Switching to a tool with NO enhanced entry (or cleared enhanced) falls back cleanly to Original.
        let doc_fallback = build(
            "qwen-image-2/image",
            None,
            json!({
                "sdxl/image@purplesmartai/pony-diffusion-v6-xl": {
                    "prompt": "score_9, <hero>"
                }
            }),
            "Original intent referencing <other>",
        );
        let shot_fb = doc_fallback.find("shot").unwrap();
        assert!(doc_fallback.enhanced_in_force(shot_fb, &doc_fallback.stand(&lock)).is_none());
        assert_eq!(doc_fallback.upstream[shot_fb], vec![doc_fallback.find("other").unwrap()]);
        assert_eq!(doc_fallback.text(shot_fb, false).as_deref(), Some("Original intent referencing <other>"));

        // Invalid `enhanced` shapes are rejected loudly.
        assert!(enhanced_map(Some(&json!("not-an-object"))).is_err());
        assert!(enhanced_map(Some(&json!({"sdxl/image": {"prompt": 42}}))).is_err());
        assert!(enhanced_map(Some(&json!({"sdxl/image": {"bogus": "x"}}))).is_err());
    }

    #[test]
    fn a_rewrite_stands_for_the_length_and_sound_it_was_written_for() {
        let dir = tempfile::tempdir().unwrap();
        let basis = |more: Vec<(&str, Value)>| {
            let fields = [("node_kind", json!("video")), ("tool", json!("minimax-h3/generate")), ("prompt", json!("she runs over the bridge"))];
            let fields = fields.into_iter().chain(more).map(|(field, value)| (field.to_owned(), value)).collect();
            let written = Written { head: vec![], boxes: vec![Boxed { id: "s".into(), name: "shot".into(), fields, at: None }] };
            let lock = Lock::default();
            Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap().stand(&lock)[0].basis.clone().unwrap()
        };
        let holds = |held: &str, now: &str| basis_holds(Some(held), Some(now));
        let (unset, silent) = (basis(vec![]), basis(vec![("generate_audio", json!(false))]));
        assert!(holds(&unset, &unset) && holds(&silent, &silent));
        assert!(!holds(&silent, &basis(vec![("generate_audio", json!(true))])) && !holds(&silent, &unset) && !holds(&unset, &silent));
        assert!(!holds(&unset, &basis(vec![("hear_source_audio", json!(true))])) && !holds(&unset, &basis(vec![("duration_s", json!(8))])));
        // Megapixels change no words, but one that was written while they were set by hand hasn't read them (cl-1806).
        let sized = |megapixels: u32| basis(vec![("megapixels", json!(megapixels))]);
        assert!(holds(&unset, &sized(4)) && holds(&sized(2), &sized(4)) && !holds(&sized(4), &unset));
        assert!(!holds(&silent, &sized(4)));
        // Set and unset again, by its other name, and as another kind of number.
        assert_eq!(basis(vec![("generate_audio", Value::Null)]), unset);
        assert_eq!(basis(vec![("duration", json!(15))]), basis(vec![("duration_s", json!(15.0))]));
        // Else a box whose rewrite an earlier build saved gets another one, and with it another video for the same seed (xs-291).
        let earlier = unset.split_once('+').unwrap().0;
        assert!(holds(earlier, &unset) && holds(earlier, &silent) && holds(earlier, &basis(vec![("duration_s", json!(8))])));
        let square = basis(vec![("aspect_ratio", json!("1:1"))]);
        assert!(!holds(&unset, &square) && !holds(earlier, &square) && !basis_holds(None, Some(&unset)));
    }

    #[test]
    fn legacy_enhanced_beats_is_ignored_and_dropped_while_unknown_keys_fail() {
        let legacy = enhanced_map(Some(&json!({
            "minimax-h3/generate": {
                "prompt": "Enhanced summary",
                "beats": ["Beat 1 enhanced", "Beat 2 enhanced"],
                "active": true
            },
            "minimax-h3/edit": {
                "beats": ["Only legacy beats"]
            }
        })))
        .expect("legacy enhanced.<key>.beats must not block project load");
        assert_eq!(
            legacy.get("minimax-h3/generate").and_then(|e| e.prompt.as_deref()),
            Some("Enhanced summary")
        );
        assert!(legacy.get("minimax-h3/generate").is_some_and(|e| e.active));
        assert!(
            !legacy.contains_key("minimax-h3/edit"),
            "beats-only inactive entry should drop cleanly once beats is ignored"
        );
        assert!(enhanced_map(Some(&json!({"sdxl/image": {"bogus": "x"}}))).is_err());
    }

    /// A box's approved file that no machine has is said. One that's only on another machine isn't: whatever reads it fetches it.
    #[test]
    fn an_approved_file_on_another_machine_is_not_missing() {
        let dir = tempfile::tempdir().unwrap();
        let sha256 = format!("sha256:{}", "a".repeat(64));
        let fields = vec![(NODE_KIND.into(), json!("image")), ("approved".into(), json!("a".repeat(12)))];
        let written = Written { head: vec![], boxes: vec![Boxed { id: "pic".into(), name: "Pic".into(), fields, at: None }] };
        for (machine, said) in [("", 1), ("desk", 0)] {
            let mut lock = Lock::default();
            lock.away(&sha256, machine, 9, "pic.png", false);
            let doc = Doc::of(&Folder::at(dir.path()), &written, &lock).unwrap();
            assert_eq!(doc.warnings.len(), said, "{machine}: {:?}", doc.warnings.iter().map(|warning| &warning.message).collect::<Vec<_>>());
        }
    }

    #[test]
    fn cozy_auto_is_not_made_here_and_doc_makes_returns_true() {
        assert!(!made_here("cozy/auto"));
        assert!(!made_here("_/cozy/auto"));
        assert!(made_here("cozy/edit"));
        assert!(made_here("cozy/frame"));

        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let lock = Lock::default();
        let written = Written {
            head: vec![],
            boxes: vec![
                super::super::written::Boxed {
                    id: "style-id".into(),
                    name: "style".into(),
                    fields: vec![("text".into(), json!("cinematic lighting"))],
                    at: None,
                },
                super::super::written::Boxed {
                    id: "auto-id".into(),
                    name: "hero".into(),
                    fields: vec![
                        ("node_kind".into(), json!("image")),
                        ("tool".into(), json!("cozy/auto")),
                        ("prompt".into(), json!("<style> portrait of a ranger")),
                    ],
                    at: None,
                },
            ],
        };
        let doc = Doc::of(&folder, &written, &lock).unwrap();
        let idx = doc.find("hero").unwrap();
        assert!(doc.makes(idx));
        assert!(doc.tool(idx).is_none());
        assert_eq!(doc.assets[idx].kind, "image");
        assert_eq!(doc.assets[idx].inputs["prompt"], json!("cinematic lighting portrait of a ranger"));
    }

    #[test]
    fn starter_project_uses_canonical_prompt_and_duration_s_with_zero_retired_fields() {
        let written = starter();
        let retired = ["instructions", "summary", "beats", "soundscape", "music"];
        let mut h3_shots = 0usize;
        let mut stills = 0usize;
        for b in &written.boxes {
            for key in retired {
                assert!(
                    b.get(key).is_none(),
                    "starter box {} must not contain retired key {key}",
                    b.name
                );
            }
            match b.get("tool").and_then(Value::as_str) {
                Some("qwen-image-2/image") => {
                    stills += 1;
                    assert!(
                        b.get("prompt").and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty()),
                        "starter still {} must have non-empty prompt",
                        b.name
                    );
                }
                Some("minimax-h3/generate") => {
                    h3_shots += 1;
                    let prompt = b.get("prompt").and_then(Value::as_str).unwrap_or_default();
                    assert!(prompt.contains("[summary]"), "starter shot {} missing [summary]", b.name);
                    let dur = b.get("duration_s").and_then(Value::as_f64).unwrap_or_default();
                    assert!((5.0..=15.0).contains(&dur), "starter shot {} duration_s {dur} out of 5..=15", b.name);
                }
                _ => {}
            }
        }
        assert_eq!(stills, 3);
        assert_eq!(h3_shots, 3);
    }
}
