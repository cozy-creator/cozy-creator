//! Model-agnostic native LLM checkpoint inspection, `CheckpointWeightStore` mounting (HF↔GGUF
//! aliases via [`LlmArchSpec`], headless LM-head stripping, retained-layer detection, generic
//! preprocessor/tokenizer loading), and block-layout extraction (`cr-445`, `cr-470`).
//!
//! Shared by [`crate::HostAuthorSession`], [`crate::WorkerLlmHost`], and `cozy-runtime`'s
//! `NativeTeAdapter`. Contains **ZERO** Qwen or concrete model-crate imports — all architecture
//! specifics are supplied via [`LlmArchSpec`] registered in [`LlmArchRegistry`].
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;
use strassen::author::{
    CheckpointMount, CheckpointWeightStore, GgufMetadata, GgufMountOptions, GgufValue,
    WeightResolver, is_lm_head_key,
};
use strassen::prelude::Lm;
use strassen::tokenizer::{GgufTokenizerMetadata, Tokenizer};
use strassen::{Error, Result};
use tensorfs::format::{
    Body, COZY_ARCH_QWEN3_VL_VISION, Component as CozyComponent, Dtype as CozyDtype,
    V2_REQUIRED_ERROR,
};
use tensorfs::store::Checkpoint;
use tensorfs::ExecLayout;

pub use crate::llm_arch::{
    CheckpointPromptAssetLoader, CheckpointTurnFormatter, CozytensorsConfigCtx,
    DEFAULT_VIDEO_SAMPLE_FPS, GgufConfigCtx, LLM_RUNTIME_RESOURCE_KEY, LlmArchRegistry,
    LlmArchSpec, LlmSamplingDefaults, LlmWeightKeyMap, MountedArchFacts, MountedLlmRuntime,
    ParsedLlmConfig, compact_arch_tag, config_arch_tags, default_resolve_reasoning,
    extract_eos_token_ids, global_llm_arch_by_id, global_llm_arch_for_config,
    global_llm_arch_for_tag, register_global_llm_arch, register_global_llm_archs,
    register_global_prompt_asset_loader, with_global_llm_arch_registry,
};

/// In every config handed to an [`LlmArchSpec`]: whether the weights hold llama.cpp's converter's values
/// (`tensorfs::format::Component::gguf_values`) or Hugging Face's.
pub use tensorfs::format::GGUF_VALUES;

/// Summary returned after mounting a native LLM / text-encoder checkpoint into a
/// [`CheckpointWeightStore`] slot.
#[derive(Clone)]
pub struct MountedNativeLlm {
    pub spec: &'static dyn LlmArchSpec,
    pub arch_id: &'static str,
    pub model: &'static Lm,
    pub config_json: Json,
    pub tokenizer: Tokenizer,
    pub facts: MountedArchFacts,
    pub declared_layers: usize,
    pub retained_layers: usize,
    pub hidden_size: usize,
    pub has_vision: bool,
    pub has_output_norm: bool,
    pub approx_weight_bytes: u64,
}

impl std::fmt::Debug for MountedNativeLlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MountedNativeLlm")
            .field("arch_id", &self.arch_id)
            .field("declared_layers", &self.declared_layers)
            .field("retained_layers", &self.retained_layers)
            .field("hidden_size", &self.hidden_size)
            .field("has_vision", &self.has_vision)
            .field("has_output_norm", &self.has_output_norm)
            .field("approx_weight_bytes", &self.approx_weight_bytes)
            .finish()
    }
}

impl MountedNativeLlm {
    pub(crate) fn runtime(
        &self,
        slot: &str,
        default_system_prompt: Option<String>,
        prompt_formatter: Option<Arc<dyn CheckpointTurnFormatter>>,
    ) -> MountedLlmRuntime {
        MountedLlmRuntime {
            spec: self.spec,
            slot: slot.to_owned(),
            has_vision: self.has_vision,
            default_system_prompt,
            prompt_formatter,
            vision_sample_fps: self.effective_video_sample_fps(),
            retained_layers: self.retained_layers,
        }
    }

    /// Return a slot-config JSON value clamped to `depth` layers (`1..=self.retained_layers`) so
    /// early-exit requests only record, stage, and execute layers `0..depth`.
    pub fn config_json_for_depth(&self, depth: usize) -> Json {
        let clamped = depth.clamp(1, self.retained_layers.max(1));
        if clamped == self.retained_layers {
            return self.config_json.clone();
        }
        self.spec.clamp_config_depth(&self.config_json, clamped)
    }

    /// Resolve the effective default video sampling rate (FPS) from mounted facts -> arch spec ->
    /// generic fallback [`DEFAULT_VIDEO_SAMPLE_FPS`].
    pub fn effective_video_sample_fps(&self) -> f64 {
        self.facts
            .video_sample_fps
            .or_else(|| self.spec.default_video_sample_fps())
            .filter(|&f| f.is_finite() && f > 0.0)
            .unwrap_or(DEFAULT_VIDEO_SAMPLE_FPS)
    }
}

/// Select the text-encoder / LLM component inside a TensorFS [`Checkpoint`].
pub fn select_llm_component<'a>(
    ckpt: &'a Checkpoint,
    requested: Option<&str>,
) -> Result<&'a CozyComponent> {
    let header = ckpt.header();
    if let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return header.component(name).ok_or_else(|| {
            Error::Unsupported(format!(
                "cozytensors checkpoint missing requested TE component {name:?}"
            ))
        });
    }
    header
        .components()
        .iter()
        .find(|c| {
            !c.tensors.is_empty()
                && header.is_v2()
                && header
                    .component_arch(&c.name)
                    .is_some_and(|arch| arch.contains(".lm/"))
        })
        .or_else(|| {
            header.components().iter().find(|c| {
                if c.tensors.is_empty() {
                    return false;
                }
                let n = c.name.to_ascii_lowercase();
                n.contains("text_encoder")
                    || n.contains("prompt_upsampler")
                    || n.contains("llm")
                    || n.contains("language")
                    || n == "model"
            })
        })
        .or_else(|| header.components().iter().find(|c| !c.tensors.is_empty()))
        .or_else(|| header.components().first())
        .ok_or_else(|| Error::Unsupported("cozytensors checkpoint contains 0 components".into()))
}

/// Check whether `ckpt` / `component` stores any non-LM-head tensor using GGML block quantization.
pub fn cozytensors_uses_ggml_encoding(ckpt: &Checkpoint, component: Option<&str>) -> bool {
    let Ok(comp) = select_llm_component(ckpt, component) else {
        return false;
    };
    comp.tensors.iter().any(|t| {
        if is_lm_head_key(&t.key) {
            return false;
        }
        matches!(
            &t.body,
            Body::Encoded { .. }
                if matches!(ExecLayout::validate_canonical(t), Ok(ExecLayout::Ggml(_)))
        )
    })
}

fn validate_cozytensors_component_encodings(comp: &CozyComponent, headless: bool) -> Result<()> {
    for t in &comp.tensors {
        if headless && is_lm_head_key(&t.key) {
            continue;
        }
        match &t.body {
            Body::Data(_) => match t.dtype {
                CozyDtype::F8_E4M3 | CozyDtype::F8_E5M2 | CozyDtype::I8 => {
                    return Err(Error::Unsupported(format!(
                        "cozytensors tensor '{}' has unencoded quantized dtype {:?}",
                        t.key, t.dtype
                    )));
                }
                _ => {}
            },
            Body::Encoded { encoding, .. } => {
                let layout = ExecLayout::validate_canonical(t)
                    .map_err(|e| Error::Unsupported(format!("component {:?}: {e}", comp.name)))?;
                match layout {
                    ExecLayout::Int8ConvRot
                    | ExecLayout::Fp8Rowwise
                    | ExecLayout::Nvfp4
                    | ExecLayout::Ggml(_) => {}
                    other => {
                        return Err(Error::Unsupported(format!(
                            "cozytensors tensor '{}' uses encoded layout {:?} ({}) which has no native LLM exec kernel",
                            t.key, other, encoding.scheme
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Flatten TensorFS v3 GGUF metadata JSON (`{"version": 3, "kv": [[key, type_tag, value], ...]}`)
/// into a flat `{ key: value }` JSON map, unwrapping typed GGUF array payloads
/// `["array", [elem_type, items]]` -> `items`. Used solely to read embedded GGUF tokenizer tables
/// left in `*.gguf.json` record assets by `tfs migrate-v2` (not for model config sniffing).
fn normalize_gguf_kv_json(val: Json) -> Json {
    let Json::Object(mut obj) = val else {
        return val;
    };
    let Some(Json::Array(kv_entries)) = obj.get("kv") else {
        return Json::Object(obj);
    };
    let mut flat = serde_json::Map::with_capacity(kv_entries.len());
    for entry in kv_entries {
        let Some(tuple) = entry.as_array() else {
            continue;
        };
        if tuple.len() < 3 {
            continue;
        }
        let Some(key) = tuple[0].as_str() else {
            continue;
        };
        let ty = tuple[1].as_str().unwrap_or("");
        let raw_val = &tuple[2];
        let unpacked = if ty == "array"
            && let Some(arr_pair) = raw_val.as_array()
            && arr_pair.len() == 2
            && arr_pair[0].is_string()
            && arr_pair[1].is_array()
        {
            arr_pair[1].clone()
        } else {
            raw_val.clone()
        };
        flat.insert(key.to_owned(), unpacked);
    }
    if flat.is_empty() {
        return Json::Object(obj);
    }
    obj.remove("kv");
    for (k, v) in obj {
        flat.entry(k).or_insert(v);
    }
    Json::Object(flat)
}

/// Resolve canonical JSON config from a `cozytensors/2` component without reading weight tensors
/// or sniffing legacy GGUF KV assets (`tfs-324` Phase 3).
fn resolve_cozytensors_raw_config(ckpt: &Checkpoint, comp: &CozyComponent) -> Result<Json> {
    if !comp.config.is_empty() {
        let val = comp
            .config_as::<Json>()
            .map_err(|e| Error::Config(format!("invalid v2 component config: {e}")))?;
        let is_canonical = val
            .get("cozy_canonical")
            .and_then(Json::as_bool)
            == Some(true);
        let has_arch_tags = config_arch_tags(&val)
            .into_iter()
            .any(|tag| !tag.trim().is_empty());
        if is_canonical || has_arch_tags {
            return Ok(val);
        }
    }

    let direct_bytes = if let Ok(bytes) = ckpt.asset(&comp.name, "config.json") {
        Some(bytes)
    } else if comp.config_name() != "config.json"
        && let Ok(bytes) = ckpt.asset(&comp.name, comp.config_name())
    {
        Some(bytes)
    } else {
        None
    };
    if let Some(bytes) = direct_bytes {
        let val: Json = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid component config.json: {e}")))?;
        return Ok(val);
    }

    if !comp.config.is_empty()
        && let Ok(val) = comp.config_as::<Json>()
    {
        return Ok(val);
    }

    Err(Error::Unsupported(format!(
        "cozytensors/2 component {:?} has no canonical component config or config.json asset",
        comp.name
    )))
}

/// Result of inspecting a text encoder without reading tensor payloads.
/// Only the runtime interprets unregistered names for qualification diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmArchProbe {
    Registered(&'static str),
    Unregistered(String),
}

impl LlmArchProbe {
    pub fn is_registered(&self) -> bool {
        matches!(self, Self::Registered(_))
    }
}

/// What `comp` is, or the name of what nothing here loads. In `cozytensors/2` its architecture
/// says so, and nothing is guessed from its config (`tfs-324` Phase 3).
fn identify(
    registry: &LlmArchRegistry,
    ckpt: &Checkpoint,
    comp: &CozyComponent,
) -> Result<std::result::Result<&'static dyn LlmArchSpec, String>> {
    if !ckpt.header().is_v2() {
        return Err(Error::Weights(V2_REQUIRED_ERROR.to_owned()));
    }
    let arch = ckpt.header().component_arch(&comp.name).unwrap_or_default();
    Ok(registry.by_arch(arch).ok_or_else(|| arch.to_owned()))
}

/// Whether `component` is a language model, or one its import didn't recognize: this loader then says why it can't run.
pub fn names_language_model(ckpt: &Checkpoint, component: Option<&str>) -> bool {
    with_global_llm_arch_registry(|registry| {
        let Some(comp) = select_llm_component(ckpt, component).ok().filter(|comp| !comp.tensors.is_empty()) else { return false };
        match identify(registry, ckpt, comp) {
            Ok(known) => known.map_or_else(|arch| arch == UNRECOGNIZED, |_| true),
            Err(_) => false,
        }
    })
}

/// A model nothing knew when it was imported.
const UNRECOGNIZED: &str = "cozy.unrecognized/1";

/// What a person reads when their model's `component` is `arch`, which nothing here loads.
pub fn no_llm_loader(registry: &LlmArchRegistry, component: &str, arch: &str) -> String {
    let loads = registry.iter().map(|spec| spec.arch()).collect::<Vec<_>>().join(", ");
    match arch {
        UNRECOGNIZED => format!(
            "its {component} wasn't recognized when it was imported, so nothing here can run it. If it is one of these \
             language models, import it again and say which, with --arch {component}=<one of them>: {loads}"
        ),
        _ => format!("its {component} is {arch}, and the language models that run here are {loads}"),
    }
}

fn probe_component(
    registry: &LlmArchRegistry,
    ckpt: &Checkpoint,
    component: Option<&str>,
    headless: bool,
) -> Result<LlmArchProbe> {
    if !ckpt.header().is_v2() {
        return Err(Error::Weights(V2_REQUIRED_ERROR.to_owned()));
    }
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "cozytensors component {:?} has 0 tensors (opaque bundled asset; no native loader)",
            comp.name
        )));
    }
    match identify(registry, ckpt, comp)? {
        Ok(spec) => {
            validate_cozytensors_component_encodings(comp, headless)?;
            Ok(LlmArchProbe::Registered(spec.id()))
        }
        Err(tag) => Ok(LlmArchProbe::Unregistered(tag)),
    }
}

pub fn inspect_cozytensors_te_arch_with_registry(
    registry: &LlmArchRegistry,
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<LlmArchProbe> {
    probe_component(registry, ckpt, component, true)
}

pub fn inspect_cozytensors_te_arch(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<LlmArchProbe> {
    with_global_llm_arch_registry(|reg| {
        inspect_cozytensors_te_arch_with_registry(reg, ckpt, component)
    })
}

pub fn inspect_cozytensors_llm_arch_with_registry(
    registry: &LlmArchRegistry,
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<&'static str> {
    match probe_component(registry, ckpt, component, false)? {
        LlmArchProbe::Registered(id) => Ok(id),
        LlmArchProbe::Unregistered(tag) if ckpt.header().is_v2() => {
            Err(Error::Weights(no_llm_loader(registry, &select_llm_component(ckpt, component)?.name, &tag)))
        }
        LlmArchProbe::Unregistered(tag) => Err(Error::Unsupported(format!(
            "unregistered LLM architecture {tag:?}"
        ))),
    }
}

pub fn inspect_cozytensors_llm_arch(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<&'static str> {
    with_global_llm_arch_registry(|reg| {
        inspect_cozytensors_llm_arch_with_registry(reg, ckpt, component)
    })
}

pub fn inspect_gguf_te_arch(gguf_path: &Path) -> Result<LlmArchProbe> {
    let meta = GgufMetadata::from_file(gguf_path)
        .map_err(|e| Error::Unsupported(format!("inspect GGUF '{}': {e}", gguf_path.display())))?;
    if meta.architecture.trim().is_empty() {
        return Err(Error::Unsupported(format!(
            "GGUF '{}' metadata missing general.architecture",
            gguf_path.display()
        )));
    }
    Ok(match global_llm_arch_for_tag(&meta.architecture) {
        Some(spec) => LlmArchProbe::Registered(spec.id()),
        None => LlmArchProbe::Unregistered(meta.architecture),
    })
}

/// Build an HF-compatible config JSON payload from standard [`GgufMetadata`] fields (shared by
/// standalone `.gguf` [`LlmArchSpec`] parsers).
pub fn gguf_meta_to_common_hf_json(meta: &GgufMetadata) -> Result<Json> {
    let mut val: Json = serde_json::from_slice(
        &meta
            .to_hf_config_json()
            .map_err(|e| Error::Config(e.to_string()))?,
    )
    .map_err(|e| Error::Config(format!("parse synthesized GGUF config json: {e}")))?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert(GGUF_VALUES.into(), Json::Bool(true));
        if let Some(sections) = meta.rope_dimension_sections() {
            obj.insert(
                "rope_scaling".into(),
                serde_json::json!({ "mrope_section": sections }),
            );
        }
        if let Some(v) = meta
            .arch_get("full_attention_interval")
            .and_then(GgufValue::as_u64)
        {
            obj.insert("full_attention_interval".into(), Json::from(v));
        }
        if let Some(v) = meta.arch_get("ssm.conv_kernel").and_then(GgufValue::as_u64) {
            obj.insert("linear_conv_kernel_dim".into(), Json::from(v));
        }
        if let Some(v) = meta.arch_get("ssm.group_count").and_then(GgufValue::as_u64) {
            obj.insert("linear_num_key_heads".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("ssm.time_step_rank")
            .and_then(GgufValue::as_u64)
        {
            obj.insert("linear_num_value_heads".into(), Json::from(v));
        }
        if let Some(v) = meta.arch_get("ssm.state_size").and_then(GgufValue::as_u64) {
            obj.insert("linear_key_head_dim".into(), Json::from(v));
        }
        if let Some(rot_dim) = meta
            .arch_get("rope.dimension_count")
            .and_then(GgufValue::as_u64)
            && let Some(hd) = meta.key_length
            && hd > 0
        {
            obj.insert(
                "partial_rotary_factor".into(),
                Json::from((rot_dim as f64) / (hd as f64)),
            );
            obj.insert("partial_rotary_dim".into(), Json::from(rot_dim));
        }
        if let Some(v) = meta.arch_get("expert_count").and_then(GgufValue::as_u64) {
            obj.insert("num_experts".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("expert_used_count")
            .and_then(GgufValue::as_u64)
        {
            obj.insert("num_experts_per_tok".into(), Json::from(v));
        }
        if let Some(v) = meta.arch_get("expert_feed_forward_length").and_then(|val| {
            val.as_u64().or_else(|| {
                val.as_i32_slice()
                    .and_then(|s| s.iter().copied().find(|&x| x > 0).map(|x| x as u64))
            })
        }) {
            obj.insert("moe_intermediate_size".into(), Json::from(v));
        }
        if let Some(v) = meta
            .arch_get("expert_shared_feed_forward_length")
            .and_then(GgufValue::as_u64)
        {
            obj.insert("shared_expert_intermediate_size".into(), Json::from(v));
        }
    }
    Ok(val)
}

fn unwrap_preprocessor_json_object(
    mut map: serde_json::Map<String, Json>,
) -> serde_json::Map<String, Json> {
    for nested_key in ["image_processor", "media_proc_cfg"] {
        if let Some(Json::Object(nested)) = map.remove(nested_key) {
            for (k, v) in nested {
                map.entry(k).or_insert(v);
            }
        }
    }
    map
}

/// Load a HuggingFace `preprocessor_config.json` / `processor_config.json` JSON object from a
/// single TensorFS component (zero weight reads).
pub fn load_preprocessor_map_from_component(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
) -> Option<serde_json::Map<String, Json>> {
    if let Some(obj) = comp
        .config
        .get("preprocessor_config")
        .and_then(Json::as_object)
    {
        return Some(unwrap_preprocessor_json_object(obj.clone()));
    }
    let suffix_matches = |key: &str, filename: &str| {
        key == filename
            || key
                .strip_suffix(filename)
                .is_some_and(|prefix| prefix.ends_with('/'))
    };
    for filename in ["preprocessor_config.json", "processor_config.json"] {
        if comp.assets.contains_key(filename)
            && let Ok(bytes) = ckpt.asset(&comp.name, filename)
            && let Ok(Json::Object(map)) = serde_json::from_slice::<Json>(&bytes)
        {
            return Some(unwrap_preprocessor_json_object(map));
        }
        for key in comp.assets.keys() {
            if key != filename
                && suffix_matches(key.as_str(), filename)
                && let Ok(bytes) = ckpt.asset(&comp.name, key.as_str())
                && let Ok(Json::Object(map)) = serde_json::from_slice::<Json>(&bytes)
            {
                return Some(unwrap_preprocessor_json_object(map));
            }
        }
    }
    if !comp.config.is_empty()
        && (matches!(
            comp.config_name(),
            "preprocessor_config.json" | "processor_config.json"
        ) || comp.config.contains_key("min_pixels")
            || comp.config.contains_key("max_pixels")
            || comp.config.contains_key("image_processor")
            || comp.config.contains_key("media_proc_cfg")
            || comp.config.contains_key("size"))
        && let Ok(Json::Object(map)) = comp.config_as::<Json>()
    {
        return Some(unwrap_preprocessor_json_object(map));
    }
    None
}

/// Load the scoped preprocessor JSON map for `comp` (`comp` -> `{comp}_processor` -> `processor`
/// only when no scoped `{comp}_processor` component exists).
pub fn load_scoped_preprocessor_map(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
) -> Option<serde_json::Map<String, Json>> {
    let scoped_processor = format!("{}_processor", comp.name);
    let has_scoped = ckpt.header().component(&scoped_processor).is_some();
    load_preprocessor_map_from_component(ckpt, comp)
        .or_else(|| {
            ckpt.header()
                .component(&scoped_processor)
                .and_then(|p| load_preprocessor_map_from_component(ckpt, p))
        })
        .or_else(|| {
            (!has_scoped)
                .then(|| ckpt.header().component("processor"))
                .flatten()
                .and_then(|p| load_preprocessor_map_from_component(ckpt, p))
        })
}

/// Prioritized component list for resolving an LLM's tokenizer assets without accidentally picking
/// up a secondary non-LLM tokenizer (such as Anima's `t5_tokenizer`) or a sibling component's
/// processor (such as `prunaai/p-h3-image`'s `text_encoder` `processor` when loading
/// `prompt_upsampler` with `prompt_upsampler_processor`).
fn prioritized_tokenizer_components<'a>(
    ckpt: &'a Checkpoint,
    primary_comp: &'a CozyComponent,
) -> Vec<&'a CozyComponent> {
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut push = |c: &'a CozyComponent| {
        if seen.insert(c.name.as_str()) {
            out.push(c);
        }
    };
    push(primary_comp);
    let comps = ckpt.header().components();
    let scoped_processor = format!("{}_processor", primary_comp.name);
    let scoped_tokenizer = format!("{}_tokenizer", primary_comp.name);
    for scoped in [scoped_processor.as_str(), scoped_tokenizer.as_str()] {
        if let Some(c) = comps.iter().find(|c| c.name == scoped) {
            push(c);
        }
    }
    for preferred in ["tokenizer", "processor", "tokenizer_config"] {
        if let Some(c) = comps.iter().find(|c| c.name == preferred) {
            push(c);
        }
    }
    for c in comps {
        let name_lc = c.name.to_ascii_lowercase();
        if (c.config.contains_key("tokenizer_class")
            || c.class.name.to_ascii_lowercase().contains("tokenizer"))
            && !name_lc.contains("t5")
            && name_lc != "tokenizer_2"
        {
            push(c);
        }
    }
    for c in comps {
        let name_lc = c.name.to_ascii_lowercase();
        if !name_lc.contains("t5") && name_lc != "tokenizer_2" {
            push(c);
        }
    }
    out
}

fn find_asset_in_components(
    ckpt: &Checkpoint,
    comps: &[&CozyComponent],
    candidates: &[&str],
) -> Option<Vec<u8>> {
    for c in comps {
        for &name in candidates {
            if let Ok(bytes) = ckpt.asset(&c.name, name) {
                return Some(bytes);
            }
        }
    }
    None
}

fn load_cozytensors_llm_tokenizer(
    ckpt: &Checkpoint,
    comp: &CozyComponent,
    raw_cfg: &Json,
) -> Result<Tokenizer> {
    let comps = prioritized_tokenizer_components(ckpt, comp);
    let tok_cfg_bytes = find_asset_in_components(
        ckpt,
        &comps,
        &["tokenizer_config.json", "processor/tokenizer_config.json"],
    )
    .or_else(|| {
        comps.iter().find_map(|c| {
            if !c.config.is_empty()
                && (c.config_name() == "tokenizer_config.json"
                    || c.config.contains_key("tokenizer_class")
                    || c.config.contains_key("added_tokens_decoder")
                    || c.config.contains_key("chat_template"))
            {
                serde_json::to_vec(&c.config).ok()
            } else {
                None
            }
        })
    });
    let chat_template_bytes = find_asset_in_components(
        ckpt,
        &comps,
        &[
            "chat_template.jinja",
            "processor/chat_template.jinja",
            "chat_template.json",
            "processor/chat_template.json",
        ],
    );

    let apply_extras = |mut tok: Tokenizer| -> Result<Tokenizer> {
        if let Some(ref cfg_bytes) = tok_cfg_bytes {
            tok = tok.with_hf_tokenizer_config_json(cfg_bytes)?;
        }
        if tok.chat_template().is_none()
            && let Some(ref ct_bytes) = chat_template_bytes
            && let Ok(ct_str) = std::str::from_utf8(ct_bytes)
        {
            if let Ok(val) = serde_json::from_str::<Json>(ct_str)
                && let Some(s) = val.get("chat_template").and_then(Json::as_str)
                && !s.trim().is_empty()
            {
                tok = tok.with_chat_template(s);
            } else if !ct_str.trim().is_empty() {
                tok = tok.with_chat_template(ct_str);
            }
        }
        Ok(tok)
    };

    // 1. Primary path: HuggingFace `tokenizer.json`
    if let Some(tok_bytes) = find_asset_in_components(
        ckpt,
        &comps,
        &["tokenizer.json", "processor/tokenizer.json"],
    ) {
        let tok = Tokenizer::from_hf_tokenizer_json(&tok_bytes)?;
        return apply_extras(tok);
    }

    // 2. Fallback path: HuggingFace `vocab.json` + `merges.txt`
    if let (Some(vocab_bytes), Some(merges_bytes)) = (
        find_asset_in_components(ckpt, &comps, &["vocab.json", "processor/vocab.json"]),
        find_asset_in_components(ckpt, &comps, &["merges.txt", "processor/merges.txt"]),
    ) {
        let tok = Tokenizer::from_hf_vocab_and_merges(
            &vocab_bytes,
            &merges_bytes,
            tok_cfg_bytes.as_deref(),
        )?;
        return apply_extras(tok);
    }

    // 3. Fallback path: the tokenizer in a GGUF's own metadata, which a v2 config leaves to the import's record
    let record = (comp.assets.keys())
        .filter(|_| raw_cfg.get("tokenizer.ggml.tokens").is_none())
        .find(|name| tensorfs::format::is_gguf_record(name))
        .and_then(|name| serde_json::from_slice(&ckpt.asset(&comp.name, name).ok()?).ok())
        .map(normalize_gguf_kv_json);
    let raw_cfg = record.as_ref().unwrap_or(raw_cfg);
    if let Some(tokens_arr) = raw_cfg
        .get("tokenizer.ggml.tokens")
        .and_then(Json::as_array)
    {
        let tokens: Vec<String> = tokens_arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        if !tokens.is_empty() {
            let merges: Vec<String> = raw_cfg
                .get("tokenizer.ggml.merges")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let token_types: Vec<i32> = raw_cfg
                .get("tokenizer.ggml.token_type")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_i64().map(|x| x as i32))
                        .collect()
                })
                .unwrap_or_default();
            let meta = GgufTokenizerMetadata {
                model: raw_cfg
                    .get("tokenizer.ggml.model")
                    .and_then(Json::as_str)
                    .unwrap_or("gpt2")
                    .to_owned(),
                pre: raw_cfg
                    .get("tokenizer.ggml.pre")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                tokens,
                merges,
                token_types,
                scores: Vec::new(),
                bos_token_id: raw_cfg
                    .get("tokenizer.ggml.bos_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                eos_token_id: raw_cfg
                    .get("tokenizer.ggml.eos_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                eot_token_id: raw_cfg
                    .get("tokenizer.ggml.eot_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                pad_token_id: raw_cfg
                    .get("tokenizer.ggml.padding_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                unk_token_id: raw_cfg
                    .get("tokenizer.ggml.unknown_token_id")
                    .and_then(Json::as_u64)
                    .map(|v| v as u32),
                add_bos_token: raw_cfg
                    .get("tokenizer.ggml.add_bos_token")
                    .and_then(Json::as_bool),
                add_eos_token: raw_cfg
                    .get("tokenizer.ggml.add_eos_token")
                    .and_then(Json::as_bool),
                add_space_prefix: raw_cfg
                    .get("tokenizer.ggml.add_space_prefix")
                    .and_then(Json::as_bool),
                chat_template: raw_cfg
                    .get("tokenizer.chat_template")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
            };
            let tok = Tokenizer::from_gguf_metadata(&meta)?;
            return apply_extras(tok);
        }
    }

    Err(Error::Unsupported(format!(
        "cozytensors component {:?} missing tokenizer.json, vocab.json+merges.txt, and embedded GGUF tokenizer metadata",
        comp.name
    )))
}

/// Count retained transformer blocks physically present in `store` under `slot` (up to `declared`).
pub fn count_retained_layers(store: &CheckpointWeightStore, slot: &str, declared: usize) -> usize {
    let mut n = 0usize;
    while n < declared {
        if store.contains(slot, &format!("blk.{n}.attn_norm.weight"))
            || store.contains(slot, &format!("blk.{n}.hc_attn_norm.weight"))
        {
            n += 1;
        } else {
            break;
        }
    }
    if n == 0 { declared } else { n }
}

/// Verify that physical NextN / MTP draft-head weights exist in `store` under `slot`
/// (either GGUF `blk.{retained}.nextn.{enorm,eh_proj}.weight` or HF-aliased
/// `mtp.{enorm,eh_proj}.weight`), so configs declaring `mtp_num_hidden_layers > 0`
/// whose MTP weights were stripped never claim `has_mtp_draft = true`.
pub fn has_mtp_draft_weights(store: &CheckpointWeightStore, slot: &str, retained: usize) -> bool {
    (store.contains(slot, &format!("blk.{retained}.nextn.enorm.weight"))
        && store.contains(slot, &format!("blk.{retained}.nextn.eh_proj.weight")))
        || (store.contains(slot, "mtp.enorm.weight") && store.contains(slot, "mtp.eh_proj.weight"))
}

/// Whether to draft with the MTP head that the config declares: `false` if its weights aren't there. An error if
/// a GGUF counts the head's layer otherwise than `block_count` does, which includes it: a layer of the model would
/// be lost, or the head would run as one.
pub fn resolve_mtp_draft(
    store: &CheckpointWeightStore,
    slot: &str,
    declares_head: bool,
    declared: usize,
    retained: usize,
) -> Result<bool> {
    let has = |n: usize, part: &str| store.contains(slot, &format!("blk.{n}.{part}.weight"));
    let is_layer = |n| has(n, "attn_norm") || has(n, "hc_attn_norm");
    let is_head = |n| has(n, "nextn.enorm") || has(n, "nextn.eh_proj");
    if retained == declared {
        if declares_head && is_layer(declared) && !is_head(declared) {
            return Err(Error::Config(format!(
                "this model file's header is wrong: it says that blk.{declared} is the MTP head, but that is a layer \
                 of the model. `block_count` has to include the head's layers"
            )));
        }
        if let Some(last) = declared.checked_sub(1).filter(|&n| is_head(n)) {
            return Err(Error::Config(format!(
                "this model file's header is wrong: it counts blk.{last} as a layer of the model, but that is an MTP \
                 head. `nextn_predict_layers` has to say how many layers the head has"
            )));
        }
    }
    Ok(declares_head && has_mtp_draft_weights(store, slot, retained))
}

/// Mount a TensorFS `cozytensors/2` LLM / text-encoder checkpoint into `store` under `slot` using
/// an explicit [`LlmArchRegistry`] (`cr-445`, `cr-470`, `tfs-324` Phase 3).
pub fn mount_cozytensors_llm_into_store_with_registry(
    registry: &LlmArchRegistry,
    store: &CheckpointWeightStore,
    slot: &str,
    ckpt: &Arc<Checkpoint>,
    component: Option<&str>,
    headless: bool,
) -> Result<MountedNativeLlm> {
    if !ckpt.header().is_v2() {
        return Err(Error::Weights(V2_REQUIRED_ERROR.to_owned()));
    }
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "cozytensors component {:?} has 0 tensors (opaque bundled asset; no native loader)",
            comp.name
        )));
    }
    let spec = identify(registry, ckpt, comp)?
        .map_err(|arch| Error::Weights(no_llm_loader(registry, &comp.name, &arch)))?;
    validate_cozytensors_component_encodings(comp, headless)?;

    let mut raw_cfg = resolve_cozytensors_raw_config(ckpt, comp)?;
    let gguf_values = comp.gguf_values();
    if let Some(config) = raw_cfg.as_object_mut() {
        config.insert(GGUF_VALUES.into(), gguf_values.into());
    }

    let approx_weight_bytes: u64 = comp
        .tensors
        .iter()
        .filter(|t| {
            (!headless || !is_lm_head_key(&t.key))
                && !tensorfs::precision::is_cpu_resident_tensor(&t.key)
        })
        .map(|t| match &t.body {
            Body::Data(loc) => loc.length,
            Body::Encoded { parts, .. } => parts.iter().map(|p| p.length).sum(),
        })
        .sum();

    let key_map = spec.weight_key_map();
    let mut mount = CheckpointMount::new(slot, Arc::clone(ckpt), &comp.name);
    if let Some(mapper) = key_map {
        mount = mount.with_key_map(move |raw| {
            let key = mapper(raw)?;
            // `tfs import` calls a GGUF's `ssm_a`, which is `-exp(A_log)`, `A_log`.
            match key.strip_suffix(".ssm_a_log") {
                Some(block) if gguf_values => Some(format!("{block}.ssm_a")),
                _ => Some(key),
            }
        });
    }
    if headless {
        mount = mount.without_lm_head();
    }
    store
        .mount(mount)
        .map_err(|e| Error::Weights(format!("mount native TE slot '{slot}': {e}")))?;

    // If the checkpoint splits vision weights into a sibling `visual` / `vision` / `mmproj`
    // component and `comp` itself does not already carry vision patch weights, mount it into the
    // same slot without overwriting `comp`'s own vision tower in multi-component bundles.
    let mut sibling_mmproj_json: Option<Json> = None;
    let already_has_vision = store.contains(slot, "v.patch_embd.weight")
        || store.contains(slot, "v.patch_embd.0.weight");
    if !already_has_vision {
        for sibling in ckpt.header().components() {
            if sibling.name == comp.name || sibling.tensors.is_empty() {
                continue;
            }
            let n = sibling.name.to_ascii_lowercase();
            let is_v2_vision =
                ckpt.header().component_arch(&sibling.name) == Some(COZY_ARCH_QWEN3_VL_VISION);
            if (is_v2_vision
                || n == "visual"
                || n == "vision"
                || n == "vision_tower"
                || n == "mmproj")
                && validate_cozytensors_component_encodings(sibling, false).is_ok()
            {
                let mut sib_mount = CheckpointMount::new(slot, Arc::clone(ckpt), &sibling.name);
                if let Some(mapper) = key_map {
                    sib_mount = sib_mount.with_key_map(mapper);
                }
                let _ = store.mount(sib_mount);
                if sibling_mmproj_json.is_none()
                    && let Ok(mm_raw) = resolve_cozytensors_raw_config(ckpt, sibling)
                    && mm_raw.get("clip.vision.block_count").is_some()
                {
                    sibling_mmproj_json = Some(mm_raw);
                }
            }
        }
    }

    let tokenizer = load_cozytensors_llm_tokenizer(ckpt, comp, &raw_cfg)?;

    let parsed = spec.parse_cozytensors_config(&CozytensorsConfigCtx {
        store,
        slot,
        checkpoint: ckpt,
        component: comp,
        raw_config: &raw_cfg,
        sibling_mmproj_json: sibling_mmproj_json.as_ref(),
        tokenizer: &tokenizer,
    })?;

    let has_output_norm =
        store.contains(slot, "output_norm.weight") || store.contains(slot, "output_hc_norm.weight");

    Ok(MountedNativeLlm {
        spec,
        arch_id: spec.id(),
        model: spec.model(),
        config_json: parsed.config_json,
        tokenizer,
        declared_layers: parsed.facts.declared_layers,
        retained_layers: parsed.facts.retained_layers,
        hidden_size: parsed.facts.hidden_size,
        has_vision: parsed.facts.has_vision,
        facts: parsed.facts,
        has_output_norm,
        approx_weight_bytes,
    })
}

/// Mount a TensorFS `.cozytensors` LLM / text-encoder checkpoint into `store` under `slot` using
/// the process-wide default [`LlmArchRegistry`] (`cr-445`, `cr-470`).
pub fn mount_cozytensors_llm_into_store(
    store: &CheckpointWeightStore,
    slot: &str,
    ckpt: &Arc<Checkpoint>,
    component: Option<&str>,
    headless: bool,
) -> Result<MountedNativeLlm> {
    with_global_llm_arch_registry(|reg| {
        mount_cozytensors_llm_into_store_with_registry(reg, store, slot, ckpt, component, headless)
    })
}

/// Locate a sibling `mmproj*.gguf` vision projector alongside `gguf_path`, if present.
pub fn find_sibling_mmproj_gguf(gguf_path: &Path) -> Option<std::path::PathBuf> {
    let parent = gguf_path.parent()?;
    let mut candidates: Vec<std::path::PathBuf> = std::fs::read_dir(parent)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    let lower = n.to_ascii_lowercase();
                    lower.contains("mmproj") && lower.ends_with(".gguf")
                })
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

/// Mount a standalone `.gguf` (+ optional sibling `mmproj*.gguf`) checkpoint lazily into `store`
/// under `slot` using an explicit [`LlmArchRegistry`] (`cr-445`, `cr-470`).
pub fn mount_gguf_llm_into_store_with_registry(
    registry: &LlmArchRegistry,
    store: &CheckpointWeightStore,
    slot: &str,
    gguf_path: &Path,
    mmproj_path: Option<&Path>,
    headless: bool,
) -> Result<MountedNativeLlm> {
    let (meta, spec) = store
        .mount_gguf_file_resolving(slot, gguf_path, |meta| {
            let spec = registry.match_tag(&meta.architecture).ok_or_else(|| {
                strassen::author::AuthorError::InvalidOp {
                    op: "mount_gguf_llm".into(),
                    detail: format!("unregistered GGUF architecture {:?}", meta.architecture),
                }
            })?;
            let mut opts = GgufMountOptions::new();
            if let Some(mapper) = spec.weight_key_map() {
                opts = opts.with_key_map(mapper);
            }
            if headless {
                opts = opts.without_lm_head();
            }
            Ok((opts, spec))
        })
        .map_err(|e| Error::Unsupported(format!("mount GGUF '{}': {e}", gguf_path.display())))?;

    let mm_meta = if let Some(mp) = mmproj_path.filter(|p| p.is_file()) {
        Some(
            store
                .mount_gguf_mmproj_file(slot, mp, GgufMountOptions::new())
                .map_err(|e| {
                    Error::Weights(format!("mount mmproj GGUF '{}': {e}", mp.display()))
                })?,
        )
    } else {
        None
    };

    let sibling_cfg_bytes = gguf_path
        .parent()
        .map(|p| p.join("config.json"))
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(&p).ok());

    let tokenizer = if let Some(parent) = gguf_path.parent()
        && parent.join("tokenizer.json").is_file()
    {
        Tokenizer::from_hf_dir(parent)?
    } else {
        meta.build_tokenizer()
            .map_err(|e| Error::Unsupported(format!("GGUF tokenizer load: {e}")))?
    };

    let parsed = spec.parse_gguf_config(&GgufConfigCtx {
        store,
        slot,
        meta: &meta,
        mmproj_meta: mm_meta.as_ref(),
        sibling_config_json: sibling_cfg_bytes.as_deref(),
        tokenizer: &tokenizer,
    })?;

    let mut approx_weight_bytes = std::fs::metadata(gguf_path).map(|m| m.len()).unwrap_or(0);
    if let Some(mp) = mmproj_path.filter(|p| p.is_file()) {
        approx_weight_bytes =
            approx_weight_bytes.saturating_add(std::fs::metadata(mp).map(|m| m.len()).unwrap_or(0));
    }

    Ok(MountedNativeLlm {
        spec,
        arch_id: spec.id(),
        model: spec.model(),
        config_json: parsed.config_json,
        tokenizer,
        declared_layers: parsed.facts.declared_layers,
        retained_layers: parsed.facts.retained_layers,
        hidden_size: parsed.facts.hidden_size,
        has_vision: parsed.facts.has_vision,
        facts: parsed.facts,
        has_output_norm: store.contains(slot, "output_norm.weight")
            || store.contains(slot, "output_hc_norm.weight"),
        approx_weight_bytes,
    })
}

/// Mount a standalone `.gguf` (+ optional sibling `mmproj*.gguf`) checkpoint lazily into `store`
/// under `slot` using the process-wide default [`LlmArchRegistry`] (`cr-445`, `cr-470`).
pub fn mount_gguf_llm_into_store(
    store: &CheckpointWeightStore,
    slot: &str,
    gguf_path: &Path,
    mmproj_path: Option<&Path>,
    headless: bool,
) -> Result<MountedNativeLlm> {
    with_global_llm_arch_registry(|reg| {
        mount_gguf_llm_into_store_with_registry(reg, store, slot, gguf_path, mmproj_path, headless)
    })
}

/// Prioritized component list for resolving checkpoint-bundled prompt assets without leaking
/// prompts from unrelated sibling weight-bearing components in multi-component checkpoints.
pub fn prompt_asset_search_components<'a>(
    ckpt: &'a Checkpoint,
    component: Option<&str>,
) -> Vec<&'a CozyComponent> {
    let header = ckpt.header();
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut push = |c: &'a CozyComponent| {
        if seen.insert(c.name.as_str()) {
            out.push(c);
        }
    };
    if let Some(name) = component.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(c) = header.component(name) {
            push(c);
        }
        let scoped_processor = format!("{name}_processor");
        let scoped_tokenizer = format!("{name}_tokenizer");
        for scoped in [scoped_processor.as_str(), scoped_tokenizer.as_str()] {
            if let Some(c) = header.component(scoped) {
                push(c);
            }
        }
        // Single-model LLM checkpoints (`component == "model"`) may keep prompt assets in a
        // tensorless companion `processor`/`tokenizer` component; never scan sibling weight-bearing
        // components (such as `text_encoder` when loading `prompt_upsampler`).
        if name == "model" {
            for companion in ["processor", "tokenizer"] {
                if let Some(c) = header.component(companion)
                    && c.tensors.is_empty()
                {
                    push(c);
                }
            }
        }
        return out;
    }
    for preferred in ["model", "prompt_upsampler", "text_encoder"] {
        if let Some(c) = header.component(preferred) {
            push(c);
        }
    }
    for c in header.components() {
        push(c);
    }
    out
}

/// Optional checkpoint-bundled default system prompt (`system_prompt.txt`) read from checkpoint
/// assets (zero weight I/O).
pub fn load_checkpoint_system_prompt(ckpt: &Checkpoint, component: Option<&str>) -> Option<String> {
    for comp in prompt_asset_search_components(ckpt, component) {
        for name in ["system_prompt.txt", "processor/system_prompt.txt"] {
            if let Ok(bytes) = ckpt.asset(&comp.name, name)
                && let Ok(text) = std::str::from_utf8(&bytes)
            {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
    }
    None
}

/// Resolve an optional checkpoint-bundled [`CheckpointTurnFormatter`] via registered
/// [`CheckpointPromptAssetLoader`]s on `registry` (zero weight I/O).
pub fn load_checkpoint_prompt_formatter_with_registry(
    registry: &LlmArchRegistry,
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Option<Arc<dyn CheckpointTurnFormatter>> {
    let comps = prompt_asset_search_components(ckpt, component);
    registry.load_prompt_formatter(ckpt, &comps)
}

/// Resolve an optional checkpoint-bundled [`CheckpointTurnFormatter`] via the process-wide default
/// [`LlmArchRegistry`] (zero weight I/O).
pub fn load_checkpoint_prompt_formatter(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Option<Arc<dyn CheckpointTurnFormatter>> {
    with_global_llm_arch_registry(|reg| {
        load_checkpoint_prompt_formatter_with_registry(reg, ckpt, component)
    })
}

/// Detect an encode-only checkpoint (e.g. a unified diffusion text encoder lacking an LM head)
/// before any GPU work, returning a clear user-facing explanation with zero tracker IDs.
pub fn check_generative_llm_checkpoint_header_with_registry(
    registry: &LlmArchRegistry,
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<(&'static dyn LlmArchSpec, String)> {
    if !ckpt.header().is_v2() {
        return Err(Error::Weights(V2_REQUIRED_ERROR.to_owned()));
    }
    let comp = select_llm_component(ckpt, component)?;
    if comp.tensors.is_empty() {
        return Err(Error::Unsupported(format!(
            "checkpoint component `{}` contains 0 weight tensors",
            comp.name
        )));
    }
    let spec = identify(registry, ckpt, comp)?
        .map_err(|arch| Error::Weights(no_llm_loader(registry, &comp.name, &arch)))?;
    let has_lm_head = comp.tensors.iter().any(|t| is_lm_head_key(&t.key));
    let raw_cfg = resolve_cozytensors_raw_config(ckpt, comp)?;
    let tied = raw_cfg
        .get("tie_word_embeddings")
        .and_then(Json::as_bool)
        .or_else(|| {
            raw_cfg
                .get("text_config")
                .and_then(|tc| tc.get("tie_word_embeddings"))
                .and_then(Json::as_bool)
        })
        .unwrap_or(false);
    validate_cozytensors_component_encodings(comp, false)?;
    let arch_label = spec.id();

    if !has_lm_head && !tied {
        return Err(Error::Config(format!(
            "checkpoint component `{}` ({arch_label}) is encode-only (missing lm_head weights and tie_word_embeddings is false) and cannot be used for generative chat",
            comp.name,
        )));
    }
    Ok((spec, comp.name.clone()))
}

/// Detect an encode-only checkpoint against the process-wide default [`LlmArchRegistry`].
pub fn check_generative_llm_checkpoint_header(
    ckpt: &Checkpoint,
    component: Option<&str>,
) -> Result<(&'static dyn LlmArchSpec, String)> {
    with_global_llm_arch_registry(|reg| {
        check_generative_llm_checkpoint_header_with_registry(reg, ckpt, component)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use strassen::prelude::{Kv, LmOut, Ops, Pos, Toks};
    use tensorfs::format::{
        COZY_ARCH_PROCESSOR, ClassRef, Component, ComponentV2, Config, Dtype, GROUP_PINNED_SHARED,
        GroupKind, GroupMeta, Header, Location, Metadata, ObjectRef, Tensor,
    };
    use tensorfs::store::Store;

    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn make_v2_component(
        store: &Store,
        chunks: &mut Vec<ObjectRef>,
        name: &str,
        class: ClassRef,
        arch: &str,
        config: Config,
        tensor_keys: &[&str],
        assets: BTreeMap<String, ObjectRef>,
    ) -> ComponentV2 {
        let mut tensors = Vec::with_capacity(tensor_keys.len());
        let mut groups = BTreeMap::new();
        let mut tensor_groups = Vec::with_capacity(tensor_keys.len());
        if !tensor_keys.is_empty() {
            let chunk_idx = chunks.len() as u64;
            let align = tensorfs::format::ALIGN as usize;
            let chunk_ref = store
                .put_bytes(&vec![0u8; tensor_keys.len() * align])
                .unwrap();
            for (i, key) in tensor_keys.iter().enumerate() {
                tensors.push(Tensor {
                    key: (*key).to_owned(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 4],
                    body: Body::Data(Location {
                        chunk: chunk_idx,
                        offset: (i as u64) * tensorfs::format::ALIGN,
                        length: 32,
                    }),
                });
                tensor_groups.push(GROUP_PINNED_SHARED);
            }
            groups.insert(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk_ref.length,
                },
            );
            chunks.push(chunk_ref);
        }
        ComponentV2 {
            component: Component {
                name: name.to_owned(),
                class,
                config,
                tensors,
                assets,
                config_file: None,
            },
            arch: arch.to_owned(),
            groups,
            tensor_groups,
        }
    }

    fn put_wordlevel_tokenizer_json(
        store: &Store,
        marker_token: &str,
    ) -> tensorfs::format::ObjectRef {
        let bytes = serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, marker_token: 1 },
                "unk_token": "<unk>"
            }
        }))
        .unwrap();
        store.put_bytes(&bytes).unwrap()
    }

    fn make_dummy_tensor(key: &str, slot_idx: u64) -> Tensor {
        Tensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            body: Body::Data(Location {
                chunk: 0,
                offset: slot_idx * tensorfs::format::ALIGN,
                length: 32,
            }),
        }
    }

    fn mock_forward<'g>(
        _o: &Ops<'g>,
        _t: &Toks<'g>,
        _p: &Pos<'g>,
        _kv: &mut Kv<'g>,
    ) -> strassen::prelude::Result<LmOut<'g>> {
        Ok(LmOut {
            logits: None,
            hidden: None,
        })
    }

    const MOCK_LM: Lm = Lm {
        forward: mock_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    struct MockArchSpec;

    impl LlmArchSpec for MockArchSpec {
        fn id(&self) -> &'static str {
            "mock_lm"
        }

        fn arch(&self) -> &'static str {
            "test.mock_lm/1"
        }

        fn matches_tag(&self, raw_tag: &str) -> bool {
            compact_arch_tag(raw_tag) == "mocklm"
        }

        fn model(&self) -> &'static Lm {
            &MOCK_LM
        }

        fn parse_cozytensors_config(
            &self,
            ctx: &CozytensorsConfigCtx<'_>,
        ) -> Result<ParsedLlmConfig> {
            let declared = ctx
                .raw_config
                .get("num_hidden_layers")
                .and_then(Json::as_u64)
                .unwrap_or(2) as usize;
            let retained = count_retained_layers(ctx.store, ctx.slot, declared);
            let mtp = has_mtp_draft_weights(ctx.store, ctx.slot, retained);
            Ok(ParsedLlmConfig {
                config_json: json!({
                    "layers": retained,
                    "has_mtp_draft": mtp,
                    "gguf_values": ctx.raw_config.get(GGUF_VALUES).cloned().unwrap_or(Json::Null),
                    "cozy_canonical": ctx.raw_config.get("cozy_canonical").cloned().unwrap_or(Json::Null),
                }),
                facts: MountedArchFacts {
                    declared_layers: declared,
                    retained_layers: retained,
                    hidden_size: 16,
                    kv_heads: 2,
                    vocab_size: 32,
                    has_vision: false,
                    video_sample_fps: None,
                    eos_token_ids: extract_eos_token_ids(ctx.raw_config, ctx.tokenizer),
                    has_mtp_draft: mtp,
                },
            })
        }

        fn parse_gguf_config(&self, _ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig> {
            Err(Error::Unsupported("mock gguf unsupported".into()))
        }
    }

    static MOCK_ARCH: MockArchSpec = MockArchSpec;

    #[test]
    fn system_prompt_respects_selected_component_without_sibling_leaks() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let mut te_assets = BTreeMap::new();
        te_assets.insert(
            "system_prompt.txt".into(),
            store.put_bytes(b"TE diffusion system prompt").unwrap(),
        );
        let mut proc_assets = BTreeMap::new();
        proc_assets.insert(
            "system_prompt.txt".into(),
            store.put_bytes(b"Generic processor prompt").unwrap(),
        );
        let mut pup_assets = BTreeMap::new();
        pup_assets.insert(
            "system_prompt.txt".into(),
            store.put_bytes(b"  Prompt upsampler system  \n").unwrap(),
        );

        let mut chunks_a = Vec::new();
        let comps_a = vec![
            make_v2_component(
                &store,
                &mut chunks_a,
                "text_encoder",
                ClassRef::new("transformers", "5", "MockVLModel"),
                "test.mock_lm/1",
                Config::new(),
                &["token_embd.weight"],
                te_assets.clone(),
            ),
            make_v2_component(
                &store,
                &mut chunks_a,
                "processor",
                ClassRef::new("transformers", "5", "MockProcessor"),
                COZY_ARCH_PROCESSOR,
                Config::new(),
                &[],
                proc_assets,
            ),
            make_v2_component(
                &store,
                &mut chunks_a,
                "prompt_upsampler",
                ClassRef::new("transformers", "5", "MockCausalLM"),
                "test.mock_lm/1",
                Config::new(),
                &["token_embd.weight", "output.weight"],
                BTreeMap::new(),
            ),
        ];
        let hdr_no_pup_sys = Header::new_v2(chunks_a, None, comps_a, Metadata::new()).unwrap();
        let href = store.put_bytes(&hdr_no_pup_sys.to_cbor().unwrap()).unwrap();
        let ck_no_pup_sys = store.checkpoint(&href).unwrap();
        assert_eq!(
            load_checkpoint_system_prompt(&ck_no_pup_sys, Some("prompt_upsampler")),
            None
        );
        assert_eq!(
            load_checkpoint_system_prompt(&ck_no_pup_sys, Some("text_encoder")).as_deref(),
            Some("TE diffusion system prompt")
        );

        let mut chunks_b = Vec::new();
        let comps_b = vec![
            make_v2_component(
                &store,
                &mut chunks_b,
                "text_encoder",
                ClassRef::new("transformers", "5", "MockVLModel"),
                "test.mock_lm/1",
                Config::new(),
                &["token_embd.weight"],
                te_assets,
            ),
            make_v2_component(
                &store,
                &mut chunks_b,
                "prompt_upsampler",
                ClassRef::new("transformers", "5", "MockCausalLM"),
                "test.mock_lm/1",
                Config::new(),
                &["token_embd.weight", "output.weight"],
                BTreeMap::new(),
            ),
            make_v2_component(
                &store,
                &mut chunks_b,
                "prompt_upsampler_processor",
                ClassRef::new("transformers", "5", "MockProcessor"),
                COZY_ARCH_PROCESSOR,
                Config::new(),
                &[],
                pup_assets,
            ),
        ];
        let hdr_scoped_sys = Header::new_v2(chunks_b, None, comps_b, Metadata::new()).unwrap();
        let href_scoped = store.put_bytes(&hdr_scoped_sys.to_cbor().unwrap()).unwrap();
        let ck_scoped = store.checkpoint(&href_scoped).unwrap();
        assert_eq!(
            load_checkpoint_system_prompt(&ck_scoped, Some("prompt_upsampler")).as_deref(),
            Some("Prompt upsampler system")
        );
    }

    #[test]
    fn scoped_processor_wins_for_tokenizer_and_preprocessor_map() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let te_tok = put_wordlevel_tokenizer_json(&store, "te_tok");
        let pup_tok = put_wordlevel_tokenizer_json(&store, "pup_tok");
        let te_pre = store
            .put_bytes(
                &serde_json::to_vec(&json!({ "min_pixels": 1111, "max_pixels": 2222 })).unwrap(),
            )
            .unwrap();
        let pup_proc = store
            .put_bytes(
                &serde_json::to_vec(&json!({
                    "image_processor": {
                        "min_pixels": 131072,
                        "max_pixels": 1003520,
                        "image_mean": [0.4, 0.4, 0.4],
                        "image_std": [0.2, 0.2, 0.2]
                    }
                }))
                .unwrap(),
            )
            .unwrap();

        let mut chunks = Vec::new();
        let comps = vec![
            make_v2_component(
                &store,
                &mut chunks,
                "processor",
                ClassRef::new("transformers", "5", "MockProcessor"),
                COZY_ARCH_PROCESSOR,
                Config::new(),
                &[],
                BTreeMap::from([
                    ("tokenizer.json".into(), te_tok),
                    ("preprocessor_config.json".into(), te_pre),
                ]),
            ),
            make_v2_component(
                &store,
                &mut chunks,
                "prompt_upsampler",
                ClassRef::new("transformers", "5", "MockCausalLM"),
                "test.mock_lm/1",
                Config::new(),
                &["token_embd.weight", "output.weight"],
                BTreeMap::new(),
            ),
            make_v2_component(
                &store,
                &mut chunks,
                "prompt_upsampler_processor",
                ClassRef::new("transformers", "5", "MockProcessor"),
                COZY_ARCH_PROCESSOR,
                Config::new(),
                &[],
                BTreeMap::from([
                    ("tokenizer.json".into(), pup_tok),
                    ("processor_config.json".into(), pup_proc),
                ]),
            ),
        ];
        let hdr = Header::new_v2(chunks, None, comps, Metadata::new()).unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&href).unwrap();
        let pup = ck.header().component("prompt_upsampler").unwrap();

        let tok = load_cozytensors_llm_tokenizer(&ck, pup, &Json::Null)
            .expect("must load prompt_upsampler_processor tokenizer");
        assert!(tok.token_to_id("pup_tok").is_some());
        assert!(tok.token_to_id("te_tok").is_none());

        let pre = load_scoped_preprocessor_map(&ck, pup).expect("scoped preprocessor map");
        assert_eq!(pre["min_pixels"], json!(131072));
        assert_eq!(pre["max_pixels"], json!(1003520));
    }

    #[test]
    fn inline_architecture_is_not_overridden_by_secondary_metadata_assets() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let metadata = store.put_bytes(br#"{"model_type":"mock_lm"}"#).unwrap();
        let mut chunks = Vec::new();
        let comp = make_v2_component(
            &store,
            &mut chunks,
            "model",
            ClassRef::new("transformers", "5", "MockLM"),
            "test.unknown_moe/1",
            json!({"architectures": ["UnsupportedMoe"]})
                .as_object()
                .unwrap()
                .clone(),
            &["output.weight"],
            BTreeMap::from([("metadata.json".into(), metadata)]),
        );
        let hdr = Header::new_v2(chunks, None, vec![comp], Metadata::new()).unwrap();
        let ck = store
            .checkpoint(&store.put_bytes(&hdr.to_cbor().unwrap()).unwrap())
            .unwrap();
        let mut registry = LlmArchRegistry::new();
        registry.register(&MOCK_ARCH);
        let comp_ref = ck.header().component("model").unwrap();
        let cfg = resolve_cozytensors_raw_config(&ck, comp_ref).unwrap();
        assert!(registry.match_config_json(&cfg).is_none());
    }

    #[test]
    fn registry_mounts_custom_llm_arch_and_refuses_encode_only_header() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let tok_ref = put_wordlevel_tokenizer_json(&store, "hello");
        let cfg: Config = json!({
            "architectures": ["MockLM"],
            "model_type": "mock_lm",
            "num_hidden_layers": 2
        })
        .as_object()
        .unwrap()
        .clone();

        let mut reg = LlmArchRegistry::new();
        reg.register(&MOCK_ARCH);

        // Generative v2 checkpoint with lm_head + MTP weights mounts cleanly via MockArchSpec.
        let mut chunks_gen = Vec::new();
        let comp_gen = make_v2_component(
            &store,
            &mut chunks_gen,
            "model",
            ClassRef::new("transformers", "5", "MockLM"),
            "test.mock_lm/1",
            cfg.clone(),
            &[
                "token_embd.weight",
                "blk.0.attn_norm.weight",
                "blk.1.attn_norm.weight",
                "output.weight",
                "mtp.enorm.weight",
                "mtp.eh_proj.weight",
            ],
            BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
        );
        let hdr_gen = Header::new_v2(chunks_gen, None, vec![comp_gen], Metadata::new()).unwrap();
        let ck_gen = Arc::new(
            store
                .checkpoint(&store.put_bytes(&hdr_gen.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let (spec, comp) =
            check_generative_llm_checkpoint_header_with_registry(&reg, &ck_gen, None).unwrap();
        assert_eq!(spec.id(), "mock_lm");
        assert_eq!(comp, "model");

        let ws = CheckpointWeightStore::new();
        let mounted = mount_cozytensors_llm_into_store_with_registry(
            &reg, &ws, "model", &ck_gen, None, false,
        )
        .unwrap();
        assert_eq!(mounted.arch_id, "mock_lm");
        assert_eq!(mounted.retained_layers, 2);
        assert!(mounted.facts.has_mtp_draft);
        assert_eq!(mounted.config_json_for_depth(1)["layers"], json!(1));

        // Encode-only v2 checkpoint (no lm_head and tie_word_embeddings=false) is refused loudly.
        let mut chunks_enc = Vec::new();
        let comp_enc = make_v2_component(
            &store,
            &mut chunks_enc,
            "text_encoder",
            ClassRef::new("transformers", "5", "MockLM"),
            "test.mock_lm/1",
            cfg,
            &["token_embd.weight", "blk.0.attn_norm.weight"],
            BTreeMap::from([("tokenizer.json".into(), tok_ref)]),
        );
        let hdr_enc = Header::new_v2(chunks_enc, None, vec![comp_enc], Metadata::new()).unwrap();
        let ck_enc = Arc::new(
            store
                .checkpoint(&store.put_bytes(&hdr_enc.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let err = check_generative_llm_checkpoint_header_with_registry(&reg, &ck_enc, None)
            .err()
            .expect("encode-only checkpoint must fail");
        assert!(err.to_string().contains("encode-only"), "got: {err}");
    }

    #[test]
    fn normalize_gguf_kv_json_unwraps_tensorfs_v3_tokenizer_arrays() {
        let v3_record = json!({
            "version": 3,
            "kv": [
                ["tokenizer.ggml.model", "string", "gpt2"],
                ["tokenizer.ggml.tokens", "array", ["string", ["<|endoftext|>", "hello"]]],
                ["tokenizer.ggml.eos_token_id", "u32", 248044]
            ]
        });
        let flat = normalize_gguf_kv_json(v3_record);
        assert_eq!(
            flat["tokenizer.ggml.tokens"],
            json!(["<|endoftext|>", "hello"])
        );
        assert_eq!(flat["tokenizer.ggml.eos_token_id"], json!(248044));
    }

    #[test]
    fn v2_hf_canonicalized_blk_keys_preserve_non_gguf_flag_and_v1_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let chunk_bytes = vec![0u8; (3 * tensorfs::format::ALIGN) as usize];
        let chunk_ref = store.put_bytes(&chunk_bytes).unwrap();
        let tok_ref = put_wordlevel_tokenizer_json(&store, "hello");

        let mut reg = LlmArchRegistry::new();
        reg.register(&MOCK_ARCH);

        let build_v2 = |cfg: Config| -> Arc<Checkpoint> {
            let tensors = vec![
                make_dummy_tensor("token_embd.weight", 0),
                make_dummy_tensor("blk.0.attn_norm.weight", 1),
                make_dummy_tensor("output.weight", 2),
            ];
            let groups = BTreeMap::from([(
                0u32,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk_ref.length,
                },
            )]);
            let comp_v2 = ComponentV2 {
                component: Component {
                    name: "model".into(),
                    class: ClassRef::new("transformers", "5", "MockLM"),
                    config: cfg,
                    tensors,
                    assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
                    config_file: None,
                },
                arch: "test.mock_lm/1".into(),
                groups,
                tensor_groups: vec![0, 0, 0],
            };
            let hdr =
                Header::new_v2(vec![chunk_ref.clone()], None, vec![comp_v2], Metadata::new())
                    .unwrap();
            Arc::new(
                store
                    .checkpoint(&store.put_bytes(&hdr.to_cbor().unwrap()).unwrap())
                    .unwrap(),
            )
        };

        // 1. Migrated cozytensors/2 HF checkpoint with canonicalized `blk.*` keys and
        //    `cozy_gguf_canonical: false` (or omitted) MUST report `gguf_values = false`.
        for extra in [Some(false), None] {
            let mut cfg: Config = json!({
                "architectures": ["MockLM"],
                "model_type": "mock_lm",
                "num_hidden_layers": 1,
                "cozy_canonical": true
            })
            .as_object()
            .unwrap()
            .clone();
            if let Some(flag) = extra {
                cfg.insert("cozy_gguf_canonical".into(), json!(flag));
            }
            let ck = build_v2(cfg);
            let ws = CheckpointWeightStore::new();
            let mounted =
                mount_cozytensors_llm_into_store_with_registry(&reg, &ws, "m", &ck, None, false)
                    .unwrap();
            assert_eq!(
                mounted.config_json["gguf_values"],
                json!(false),
                "v2 HF checkpoint with cozy_gguf_canonical={extra:?} must not set gguf_values"
            );
            assert_eq!(mounted.config_json["cozy_canonical"], json!(true));
        }

        // 2. Migrated cozytensors/2 GGUF checkpoint with `cozy_gguf_canonical: true` reports true.
        let cfg_v2_gguf: Config = json!({
            "architectures": ["MockLM"],
            "model_type": "mock_lm",
            "num_hidden_layers": 1,
            "cozy_canonical": true,
            "cozy_gguf_canonical": true
        })
        .as_object()
        .unwrap()
        .clone();
        let ck_v2_gguf = build_v2(cfg_v2_gguf);
        let ws = CheckpointWeightStore::new();
        let mounted_v2_gguf = mount_cozytensors_llm_into_store_with_registry(
            &reg,
            &ws,
            "m",
            &ck_v2_gguf,
            None,
            false,
        )
        .unwrap();
        assert_eq!(mounted_v2_gguf.config_json["gguf_values"], json!(true));

        // 3. Non-canonical v2 component with only auxiliary metadata in `comp.config` still falls
        //    back to its `config.json` asset.
        let cfg_asset = store
            .put_bytes(
                &serde_json::to_vec(&json!({
                    "architectures": ["MockLM"],
                    "model_type": "mock_lm",
                    "num_hidden_layers": 1
                }))
                .unwrap(),
            )
            .unwrap();
        let aux_comp = ComponentV2 {
            component: Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "MockLM"),
                config: Config::from_iter([("custom_note".into(), json!("aux-only"))]),
                tensors: vec![
                    make_dummy_tensor("token_embd.weight", 0),
                    make_dummy_tensor("blk.0.attn_norm.weight", 1),
                    make_dummy_tensor("output.weight", 2),
                ],
                assets: BTreeMap::from([
                    ("tokenizer.json".into(), tok_ref.clone()),
                    ("config.json".into(), cfg_asset),
                ]),
                config_file: Some("aux_config.json".into()),
            },
            arch: "test.mock_lm/1".into(),
            groups: BTreeMap::from([(
                0u32,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk_ref.length,
                },
            )]),
            tensor_groups: vec![0, 0, 0],
        };
        let hdr_aux =
            Header::new_v2(vec![chunk_ref.clone()], None, vec![aux_comp], Metadata::new()).unwrap();
        let ck_aux = Arc::new(
            store
                .checkpoint(&store.put_bytes(&hdr_aux.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let ws_aux = CheckpointWeightStore::new();
        let mounted_aux = mount_cozytensors_llm_into_store_with_registry(
            &reg,
            &ws_aux,
            "m",
            &ck_aux,
            None,
            false,
        )
        .unwrap();
        assert_eq!(mounted_aux.config_json["gguf_values"], json!(false));
        assert_eq!(mounted_aux.config_json["cozy_canonical"], json!(null));

        // 4. Unmigrated cozytensors/1 checkpoints (both GGUF and HF) are refused loudly with
        //    `V2_REQUIRED_ERROR` (`tfs-324` Phase 3).
        let gguf_record_ref = store.put_bytes(b"{}").unwrap();
        let cfg_v1: Config = json!({
            "architectures": ["MockLM"],
            "model_type": "mock_lm",
            "num_hidden_layers": 1
        })
        .as_object()
        .unwrap()
        .clone();
        let hdr_v1_gguf = Header::new(
            vec![chunk_ref.clone()],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "MockLM"),
                config: cfg_v1.clone(),
                tensors: vec![
                    make_dummy_tensor("token_embd.weight", 0),
                    make_dummy_tensor("blk.0.attn_norm.weight", 1),
                    make_dummy_tensor("output.weight", 2),
                ],
                assets: BTreeMap::from([
                    ("tokenizer.json".into(), tok_ref.clone()),
                    ("model.gguf.json".into(), gguf_record_ref),
                ]),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ck_v1_gguf = Arc::new(
            store
                .checkpoint(&store.put_bytes(&hdr_v1_gguf.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let ws_v1_gguf = CheckpointWeightStore::new();
        let err_v1_gguf = mount_cozytensors_llm_into_store_with_registry(
            &reg,
            &ws_v1_gguf,
            "m",
            &ck_v1_gguf,
            None,
            false,
        )
        .unwrap_err();
        assert!(
            err_v1_gguf.to_string().contains(V2_REQUIRED_ERROR),
            "expected v2-required refusal for v1 GGUF checkpoint, got: {err_v1_gguf}"
        );

        let hdr_v1_hf = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "5", "MockLM"),
                config: cfg_v1,
                tensors: vec![
                    make_dummy_tensor("token_embd.weight", 0),
                    make_dummy_tensor("blk.0.attn_norm.weight", 1),
                    make_dummy_tensor("output.weight", 2),
                ],
                assets: BTreeMap::from([("tokenizer.json".into(), tok_ref)]),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ck_v1_hf = Arc::new(
            store
                .checkpoint(&store.put_bytes(&hdr_v1_hf.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        let ws_v1_hf = CheckpointWeightStore::new();
        let err_v1_hf = mount_cozytensors_llm_into_store_with_registry(
            &reg, &ws_v1_hf, "m", &ck_v1_hf, None, false,
        )
        .unwrap_err();
        assert!(
            err_v1_hf.to_string().contains(V2_REQUIRED_ERROR),
            "expected v2-required refusal for v1 HF checkpoint, got: {err_v1_hf}"
        );
        let probe_err =
            inspect_cozytensors_te_arch_with_registry(&reg, &ck_v1_hf, None).unwrap_err();
        assert!(
            probe_err.to_string().contains(V2_REQUIRED_ERROR),
            "expected v2-required refusal on probe, got: {probe_err}"
        );
        let check_err =
            check_generative_llm_checkpoint_header_with_registry(&reg, &ck_v1_hf, None)
                .err()
                .expect("legacy v1 header must be refused on generative check");
        assert!(
            check_err.to_string().contains(V2_REQUIRED_ERROR),
            "expected v2-required refusal on generative check, got: {check_err}"
        );
    }
}
