//! Model-agnostic native LLM architecture registration & checkpoint prompt hooks (`cr-470`).
//!
//! Decouples `strassen-model` from every concrete LLM model crate (`qwen-lm`, future `gemma-lm`,
//! `llama-lm`, `deepseek-lm`, etc.):
//! - Model crates implement [`LlmArchSpec`] and register themselves into [`LlmArchRegistry`] (and
//!   the process-wide default registry via [`register_global_llm_archs`]).
//! - Architecture lookup (`&'static Lm` + typed slot config + [`MountedArchFacts`]) happens ONLY
//!   at checkpoint mount / session prepare time — NEVER per token or inside prefill/decode loops.
//! - Prompt-expander model crates (e.g. `minimax-h3`) register optional
//!   [`CheckpointPromptAssetLoader`]s without leaking model-specific constants into `strassen-model`.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock, RwLock};

use serde_json::Value as Json;
use strassen::author::{CheckpointWeightStore, GgufMetadata};
use strassen::prelude::{Lm, Reasoning};
use strassen::tokenizer::Tokenizer;
use strassen::Result;
use tensorfs::format::Component as CozyComponent;
use tensorfs::store::Checkpoint;

/// Generic fallback video sampling rate (FPS) when neither the mounted checkpoint's vision config
/// nor its [`LlmArchSpec::default_video_sample_fps`] specifies one.
pub const DEFAULT_VIDEO_SAMPLE_FPS: f64 = 2.0;

/// Typed session host-resource key storing [`MountedLlmRuntime`] for pure `#[entrypoint]` LLM ops
/// (zero per-token lookup, zero JSON round-trip for `&'static dyn LlmArchSpec` or prompt formatters).
pub const LLM_RUNTIME_RESOURCE_KEY: &str = "strassen_model.llm_runtime";

/// Immutable per-session native LLM runtime metadata resolved ONCE at checkpoint mount time and
/// injected into `Request::host_resource::<MountedLlmRuntime>(LLM_RUNTIME_RESOURCE_KEY)`.
#[derive(Clone)]
pub struct MountedLlmRuntime {
    pub spec: &'static dyn LlmArchSpec,
    pub slot: String,
    pub has_vision: bool,
    pub default_system_prompt: Option<String>,
    pub prompt_formatter: Option<Arc<dyn CheckpointTurnFormatter>>,
    pub vision_sample_fps: f64,
    pub retained_layers: usize,
}

impl std::fmt::Debug for MountedLlmRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MountedLlmRuntime")
            .field("arch_id", &self.spec.id())
            .field("slot", &self.slot)
            .field("has_vision", &self.has_vision)
            .field(
                "has_default_system_prompt",
                &self.default_system_prompt.is_some(),
            )
            .field("has_prompt_formatter", &self.prompt_formatter.is_some())
            .field("vision_sample_fps", &self.vision_sample_fps)
            .field("retained_layers", &self.retained_layers)
            .finish()
    }
}

/// Architecture detected from checkpoint metadata (covers both registered native LLM families
/// and recognized-but-unqualified / unsupported families for honest fail-closed diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectedTeArch {
    Qwen3,
    Qwen25Vl,
    Qwen3Vl,
    Qwen35,
    Mistral3,
    Gemma4,
    Qwen3Moe,
    Qwen3VlMoe,
    Qwen35Moe,
    Qwen4Exp,
}

impl DetectedTeArch {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen25Vl => "qwen25vl",
            Self::Qwen3Vl => "qwen3vl",
            Self::Qwen35 => "qwen35",
            Self::Mistral3 => "mistral3",
            Self::Gemma4 => "gemma4",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3VlMoe => "qwen3vlmoe",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen4Exp => "qwen4exp",
        }
    }

    /// Canonical [`LlmArchSpec::id`] corresponding to this detected family, if one exists.
    #[inline]
    pub const fn canonical_arch_id(self) -> Option<&'static str> {
        match self {
            Self::Qwen3 => Some("qwen3"),
            Self::Qwen3Vl => Some("qwen3_vl"),
            Self::Qwen35 => Some("qwen3_5"),
            Self::Qwen4Exp => Some("qwen4"),
            Self::Qwen25Vl => Some("qwen25_vl"),
            Self::Mistral3 => Some("mistral3"),
            Self::Gemma4 => Some("gemma4"),
            Self::Qwen3Moe => Some("qwen3_moe"),
            Self::Qwen3VlMoe => Some("qwen3_vl_moe"),
            Self::Qwen35Moe => Some("qwen3_5_moe"),
        }
    }

    /// Map a canonical [`LlmArchSpec::id`] back to its [`DetectedTeArch`] tag when known.
    pub fn from_arch_id(id: &str) -> Option<Self> {
        match id {
            "qwen3" => Some(Self::Qwen3),
            "qwen3_vl" | "qwen3vl" => Some(Self::Qwen3Vl),
            "qwen3_5" | "qwen35" => Some(Self::Qwen35),
            "qwen4" | "qwen4exp" => Some(Self::Qwen4Exp),
            "qwen25_vl" | "qwen25vl" => Some(Self::Qwen25Vl),
            "mistral3" => Some(Self::Mistral3),
            "gemma4" => Some(Self::Gemma4),
            "qwen3_moe" | "qwen3moe" => Some(Self::Qwen3Moe),
            "qwen3_vl_moe" | "qwen3vlmoe" => Some(Self::Qwen3VlMoe),
            "qwen3_5_moe" | "qwen35moe" => Some(Self::Qwen35Moe),
            _ => Self::from_tag(id),
        }
    }

    /// Parse a HuggingFace `architectures[]` / `model_type` or GGUF `general.architecture` tag.
    pub fn from_tag(raw: &str) -> Option<Self> {
        let compact = compact_arch_tag(raw);
        match compact.as_str() {
            "qwen4" | "qwen4exp" => Some(Self::Qwen4Exp),
            "qwen35moe" | "qwen36moe" => Some(Self::Qwen35Moe),
            "qwen35" | "qwen36" | "qwen35text" | "qwen35model" | "qwen35forcausallm"
            | "qwen35forconditionalgeneration" => Some(Self::Qwen35),
            "qwen3vlmoe" | "qwen3vlmoeforconditionalgeneration" => Some(Self::Qwen3VlMoe),
            "qwen3vl" | "qwen3vltext" | "qwen3vlmodel" | "qwen3vlforconditionalgeneration" => {
                Some(Self::Qwen3Vl)
            }
            "qwen3moe" | "qwen3moemodel" | "qwen3moeforcausallm" => Some(Self::Qwen3Moe),
            "qwen3" | "qwen3model" | "qwen3forcausallm" => Some(Self::Qwen3),
            "qwen25vl" | "qwen25vltext" | "qwen25vlforconditionalgeneration" => {
                Some(Self::Qwen25Vl)
            }
            "mistral3" | "ministral3" | "mistral3model" => Some(Self::Mistral3),
            "gemma4" | "gemma4unified" | "gemma4forconditionalgeneration" | "gemma4forcausallm" => {
                Some(Self::Gemma4)
            }
            _ => {
                if compact.contains("qwen4") {
                    Some(Self::Qwen4Exp)
                } else if (compact.contains("qwen35") || compact.contains("qwen36"))
                    && compact.contains("moe")
                {
                    Some(Self::Qwen35Moe)
                } else if compact.contains("qwen35") || compact.contains("qwen36") {
                    Some(Self::Qwen35)
                } else if compact.contains("qwen3vl") && compact.contains("moe") {
                    Some(Self::Qwen3VlMoe)
                } else if compact.contains("qwen3vl") {
                    Some(Self::Qwen3Vl)
                } else if compact.contains("qwen3") && compact.contains("moe") {
                    Some(Self::Qwen3Moe)
                } else if compact.starts_with("qwen3") {
                    Some(Self::Qwen3)
                } else if compact.contains("qwen25vl") {
                    Some(Self::Qwen25Vl)
                } else if compact.contains("mistral3") || compact.contains("ministral3") {
                    Some(Self::Mistral3)
                } else if compact.starts_with("gemma4") {
                    Some(Self::Gemma4)
                } else {
                    None
                }
            }
        }
    }

    /// Detect architecture from a parsed HuggingFace `config.json` or GGUF KV JSON document.
    pub fn from_config_json(root: &Json) -> Option<Self> {
        for tag in config_arch_tags(root) {
            if let Some(found) = Self::from_tag(tag) {
                return Some(found);
            }
        }
        None
    }
}

/// Normalize an HF `architectures[]` / `model_type` or GGUF `general.architecture` tag to compact
/// ASCII lowercase alphanumerics for consistent matching across [`LlmArchSpec`] implementations.
pub fn compact_arch_tag(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect()
}

/// Extract ordered candidate architecture tags from a HuggingFace `config.json` or flattened GGUF
/// KV JSON document (`general.architecture`, `architectures[]`, `model_type`, `text_config.model_type`).
pub fn config_arch_tags(root: &Json) -> Vec<&str> {
    let mut tags = Vec::new();
    if let Some(arch) = root.get("general.architecture").and_then(Json::as_str) {
        tags.push(arch);
        return tags;
    }
    if let Some(arches) = root.get("architectures").and_then(Json::as_array) {
        for entry in arches {
            if let Some(s) = entry.as_str() {
                tags.push(s);
            }
        }
    }
    if let Some(mt) = root.get("model_type").and_then(Json::as_str) {
        tags.push(mt);
    }
    if let Some(tc_mt) = root
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(Json::as_str)
    {
        tags.push(tc_mt);
    }
    tags
}

/// Model-agnostic architecture facts extracted once when mounting an LLM checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct MountedArchFacts {
    pub declared_layers: usize,
    pub retained_layers: usize,
    pub hidden_size: usize,
    pub kv_heads: usize,
    pub vocab_size: usize,
    pub has_vision: bool,
    pub video_sample_fps: Option<f64>,
    pub eos_token_ids: Vec<u32>,
    pub has_mtp_draft: bool,
}

/// Serialized architecture-specific slot config JSON paired with generic [`MountedArchFacts`].
#[derive(Debug, Clone)]
pub struct ParsedLlmConfig {
    pub config_json: Json,
    pub facts: MountedArchFacts,
}

/// Read-only context passed to [`LlmArchSpec::parse_cozytensors_config`] at checkpoint mount time.
pub struct CozytensorsConfigCtx<'a> {
    pub store: &'a CheckpointWeightStore,
    pub slot: &'a str,
    pub checkpoint: &'a Checkpoint,
    pub component: &'a CozyComponent,
    pub raw_config: &'a Json,
    pub sibling_mmproj_json: Option<&'a Json>,
    pub tokenizer: &'a Tokenizer,
    pub uses_gguf_keys: bool,
    pub retained_hint: Option<usize>,
}

/// Read-only context passed to [`LlmArchSpec::parse_gguf_config`] at checkpoint mount time.
pub struct GgufConfigCtx<'a> {
    pub store: &'a CheckpointWeightStore,
    pub slot: &'a str,
    pub meta: &'a GgufMetadata,
    pub mmproj_meta: Option<&'a GgufMetadata>,
    pub sibling_config_json: Option<&'a [u8]>,
    pub tokenizer: &'a Tokenizer,
}

/// Standard `(thinking, reasoning_effort)` -> [`Reasoning`] resolver shared by [`LlmArchSpec`]s.
pub fn default_resolve_reasoning(
    thinking: bool,
    effort: Option<&str>,
    when_off: Reasoning,
) -> Reasoning {
    if let Some(raw) = effort.map(str::trim).filter(|s| !s.is_empty()) {
        return match raw.to_ascii_lowercase().as_str() {
            "minimal" => Reasoning::Minimal,
            "low" => Reasoning::Low,
            "medium" => Reasoning::Medium,
            "high" => Reasoning::High,
            "xhigh" => Reasoning::XHigh,
            _ => {
                if thinking {
                    Reasoning::On
                } else {
                    Reasoning::Off
                }
            }
        };
    }
    if thinking { Reasoning::On } else { when_off }
}

/// Model-published default sampling parameters for a given `(thinking, chat_template)` mode.
///
/// Resolved ONCE per request before generation begins — never per token (`cr-445` / `cr-470`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlmSamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
}

impl Default for LlmSamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 0.0,
        }
    }
}

/// Pure function pointer mapping a raw checkpoint tensor key (e.g. HF) to an optional logical
/// alias key (e.g. GGUF canonical).
pub type LlmWeightKeyMap = fn(&str) -> Option<String>;

/// Model-agnostic native LLM architecture specification registered with [`LlmArchRegistry`].
///
/// Lookup happens ONLY at checkpoint mount / session prepare time — NEVER per token or inside
/// prefill/decode loops (`cr-470` zero-overhead hot-path invariant).
pub trait LlmArchSpec: Send + Sync + 'static {
    /// Canonical architecture ID (e.g. `"qwen3"`, `"qwen3_vl"`, `"qwen3_5"`, `"qwen4"`).
    fn id(&self) -> &'static str;

    /// Return `true` if a raw HF `architectures[]` / `model_type` or GGUF `general.architecture`
    /// tag identifies this architecture.
    fn matches_tag(&self, raw_tag: &str) -> bool;

    /// Linked pure-math Strassen language model definition (`&'static Lm`).
    fn model(&self) -> &'static Lm;

    /// Optional default video sampling FPS for multimodal checkpoints of this architecture.
    fn default_video_sample_fps(&self) -> Option<f64> {
        None
    }

    /// Optional HF↔GGUF weight-alias mapper applied when mounting checkpoints into
    /// [`CheckpointWeightStore`] and canonicalizing LLM LoRAs.
    fn weight_key_map(&self) -> Option<LlmWeightKeyMap> {
        Some(strassen::author::hf_llm_to_gguf_key)
    }

    /// Parse a TensorFS `.cozytensors` checkpoint's config (+ optional sibling vision component
    /// metadata) into serialized slot config JSON + generic [`MountedArchFacts`].
    fn parse_cozytensors_config(&self, ctx: &CozytensorsConfigCtx<'_>) -> Result<ParsedLlmConfig>;

    /// Parse a standalone `.gguf` (+ optional sibling `mmproj*.gguf`) into serialized slot config
    /// JSON + generic [`MountedArchFacts`].
    fn parse_gguf_config(&self, ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig>;

    /// Clamp a serialized slot config JSON to `depth` retained layers (`1..=retained_layers`) for
    /// early-exit text encoding.
    fn clamp_config_depth(&self, config_json: &Json, depth: usize) -> Json {
        let mut val = config_json.clone();
        if let Some(obj) = val.as_object_mut() {
            if obj.contains_key("trunk_layers") {
                obj.insert("trunk_layers".into(), Json::from(depth));
                if let Some(arr) = obj.get_mut("layer_is_recurrent").and_then(Json::as_array_mut)
                    && arr.len() > depth
                {
                    arr.truncate(depth);
                }
            } else {
                obj.insert("layers".into(), Json::from(depth));
            }
        }
        val
    }

    /// Resolve `(thinking, reasoning_effort)` wire parameters into Strassen's [`Reasoning`] mode.
    fn resolve_reasoning(&self, thinking: bool, effort: Option<&str>) -> Reasoning {
        default_resolve_reasoning(thinking, effort, Reasoning::Off)
    }

    /// Model-published default sampling settings used when a request leaves sampling knobs unset
    /// (`temperature`, `top_p`, `top_k`, `presence_penalty`).
    fn default_sampling(
        &self,
        thinking: bool,
        _chat_template: Option<&str>,
    ) -> LlmSamplingDefaults {
        if thinking {
            LlmSamplingDefaults {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0,
            }
        } else {
            LlmSamplingDefaults::default()
        }
    }
}

/// Optional checkpoint-bundled turn formatter loaded once at mount time (e.g. prompt-expander
/// checkpoints that ship verbatim task/system templates alongside weights and format turns when
/// the caller leaves `system` empty).
pub trait CheckpointTurnFormatter: Send + Sync {
    fn format_turn(&self, text: &str, media_sizes: &[(u32, u32)]) -> (String, String);
}

/// Factory registered on [`LlmArchRegistry`] that inspects a checkpoint's prioritized asset
/// components (zero weight I/O) and optionally produces a [`CheckpointTurnFormatter`].
pub trait CheckpointPromptAssetLoader: Send + Sync {
    /// Stable deduplication ID for this loader (e.g. `"minimax_h3_image_pe"`).
    fn id(&self) -> &'static str;

    fn load(
        &self,
        ckpt: &Checkpoint,
        search_components: &[&CozyComponent],
    ) -> Option<Arc<dyn CheckpointTurnFormatter>>;
}

/// Registry mapping checkpoint architecture tags & canonical IDs to registered [`LlmArchSpec`]s
/// and optional [`CheckpointPromptAssetLoader`]s.
#[derive(Default)]
pub struct LlmArchRegistry {
    archs: Vec<&'static dyn LlmArchSpec>,
    prompt_loaders: Vec<Arc<dyn CheckpointPromptAssetLoader>>,
}

impl std::fmt::Debug for LlmArchRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let arch_ids: Vec<&'static str> = self.archs.iter().map(|a| a.id()).collect();
        let loader_ids: Vec<&'static str> = self.prompt_loaders.iter().map(|l| l.id()).collect();
        f.debug_struct("LlmArchRegistry")
            .field("archs", &arch_ids)
            .field("prompt_loaders", &loader_ids)
            .finish()
    }
}

impl LlmArchRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one [`LlmArchSpec`] idempotently (deduplicated by `spec.id()`).
    pub fn register(&mut self, spec: &'static dyn LlmArchSpec) {
        if !self.archs.iter().any(|existing| existing.id() == spec.id()) {
            self.archs.push(spec);
        }
    }

    /// Register a slice of [`LlmArchSpec`]s idempotently.
    pub fn register_all(&mut self, specs: &[&'static dyn LlmArchSpec]) {
        for &spec in specs {
            self.register(spec);
        }
    }

    /// Register a [`CheckpointPromptAssetLoader`] idempotently (deduplicated by `loader.id()`).
    pub fn register_prompt_loader(&mut self, loader: Arc<dyn CheckpointPromptAssetLoader>) {
        if !self
            .prompt_loaders
            .iter()
            .any(|existing| existing.id() == loader.id())
        {
            self.prompt_loaders.push(loader);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.archs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.archs.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &'static dyn LlmArchSpec> + '_ {
        self.archs.iter().copied()
    }

    /// Look up a registered [`LlmArchSpec`] by canonical ID (e.g. `"qwen3_5"`).
    pub fn by_id(&self, id: &str) -> Option<&'static dyn LlmArchSpec> {
        self.archs.iter().copied().find(|spec| spec.id() == id)
    }

    /// Match a raw HF `architectures[]` / `model_type` or GGUF `general.architecture` tag.
    pub fn match_tag(&self, raw_tag: &str) -> Option<&'static dyn LlmArchSpec> {
        self.archs
            .iter()
            .copied()
            .find(|spec| spec.matches_tag(raw_tag))
    }

    /// Match a parsed HF `config.json` or flattened GGUF KV JSON document.
    pub fn match_config_json(&self, root: &Json) -> Option<&'static dyn LlmArchSpec> {
        for tag in config_arch_tags(root) {
            if let Some(spec) = self.match_tag(tag) {
                return Some(spec);
            }
        }
        None
    }

    /// Resolve a [`DetectedTeArch`] against registered native [`LlmArchSpec`]s.
    pub fn resolve_detected(&self, detected: DetectedTeArch) -> Option<&'static dyn LlmArchSpec> {
        detected
            .canonical_arch_id()
            .and_then(|id| self.by_id(id))
            .or_else(|| self.match_tag(detected.as_str()))
    }

    /// Invoke registered [`CheckpointPromptAssetLoader`]s in registration order (zero weight I/O).
    pub fn load_prompt_formatter(
        &self,
        ckpt: &Checkpoint,
        search_components: &[&CozyComponent],
    ) -> Option<Arc<dyn CheckpointTurnFormatter>> {
        self.prompt_loaders
            .iter()
            .find_map(|loader| loader.load(ckpt, search_components))
    }
}

static GLOBAL_LLM_ARCH_REGISTRY: OnceLock<RwLock<LlmArchRegistry>> = OnceLock::new();

fn global_registry_lock() -> &'static RwLock<LlmArchRegistry> {
    GLOBAL_LLM_ARCH_REGISTRY.get_or_init(|| RwLock::new(LlmArchRegistry::new()))
}

/// Register one [`LlmArchSpec`] in the process-wide default [`LlmArchRegistry`] (idempotent).
pub fn register_global_llm_arch(spec: &'static dyn LlmArchSpec) {
    global_registry_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .register(spec);
}

/// Register a slice of [`LlmArchSpec`]s in the process-wide default [`LlmArchRegistry`] (idempotent).
pub fn register_global_llm_archs(specs: &[&'static dyn LlmArchSpec]) {
    global_registry_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .register_all(specs);
}

/// Register a [`CheckpointPromptAssetLoader`] in the process-wide default [`LlmArchRegistry`]
/// (idempotent).
pub fn register_global_prompt_asset_loader(loader: Arc<dyn CheckpointPromptAssetLoader>) {
    global_registry_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .register_prompt_loader(loader);
}

/// Borrow the process-wide default [`LlmArchRegistry`] for read-only lookups.
pub fn with_global_llm_arch_registry<R>(f: impl FnOnce(&LlmArchRegistry) -> R) -> R {
    let guard = global_registry_lock()
        .read()
        .unwrap_or_else(|e| e.into_inner());
    f(&guard)
}

/// Look up a registered [`LlmArchSpec`] in the process-wide default registry by canonical ID.
pub fn global_llm_arch_by_id(id: &str) -> Option<&'static dyn LlmArchSpec> {
    with_global_llm_arch_registry(|reg| reg.by_id(id))
}

/// Match a raw HF/GGUF architecture tag against the process-wide default registry.
pub fn global_llm_arch_for_tag(raw_tag: &str) -> Option<&'static dyn LlmArchSpec> {
    with_global_llm_arch_registry(|reg| reg.match_tag(raw_tag))
}

/// Match a parsed HF/GGUF config JSON document against the process-wide default registry.
pub fn global_llm_arch_for_config(root: &Json) -> Option<&'static dyn LlmArchSpec> {
    with_global_llm_arch_registry(|reg| reg.match_config_json(root))
}

/// Check whether `detected` has a registered [`LlmArchSpec`] in the process-wide default registry.
pub fn global_llm_arch_for_detected(detected: DetectedTeArch) -> Option<&'static dyn LlmArchSpec> {
    with_global_llm_arch_registry(|reg| reg.resolve_detected(detected))
}

/// Extract standard EOS token IDs from an HF config JSON + tokenizer (shared helper for
/// [`LlmArchSpec`] implementors).
pub fn extract_eos_token_ids(raw_cfg: &Json, tokenizer: &Tokenizer) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut push_unique = |id: u32| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };
    let inspect_val = |v: &Json, push: &mut dyn FnMut(u32)| {
        if let Some(id) = v.as_u64().and_then(|u| u32::try_from(u).ok()) {
            push(id);
        } else if let Some(arr) = v.as_array() {
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|u| u32::try_from(u).ok()) {
                    push(id);
                }
            }
        }
    };
    if let Some(v) = raw_cfg.get("eos_token_id") {
        inspect_val(v, &mut push_unique);
    }
    if let Some(v) = raw_cfg.get("text_config").and_then(|tc| tc.get("eos_token_id")) {
        inspect_val(v, &mut push_unique);
    }
    if let Some(v) = raw_cfg.get("tokenizer.ggml.eos_token_id") {
        inspect_val(v, &mut push_unique);
    }
    if let Some((_, id)) = tokenizer.special_tokens().eos {
        push_unique(id);
    }
    ids
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use strassen::prelude::{Kv, LmOut, Ops, Pos, Toks};

    use super::*;

    fn dummy_forward<'g>(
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

    const DUMMY_MODEL: Lm = Lm {
        forward: dummy_forward,
        media: None,
        draft: None,
    };

    struct FakeArchSpec;

    impl LlmArchSpec for FakeArchSpec {
        fn id(&self) -> &'static str {
            "fake_lm"
        }

        fn matches_tag(&self, raw_tag: &str) -> bool {
            compact_arch_tag(raw_tag) == "fakelm"
        }

        fn model(&self) -> &'static Lm {
            &DUMMY_MODEL
        }

        fn default_video_sample_fps(&self) -> Option<f64> {
            Some(3.5)
        }

        fn parse_cozytensors_config(
            &self,
            _ctx: &CozytensorsConfigCtx<'_>,
        ) -> Result<ParsedLlmConfig> {
            Ok(ParsedLlmConfig {
                config_json: json!({ "layers": 2 }),
                facts: MountedArchFacts {
                    declared_layers: 2,
                    retained_layers: 2,
                    hidden_size: 16,
                    kv_heads: 2,
                    vocab_size: 32,
                    has_vision: false,
                    video_sample_fps: self.default_video_sample_fps(),
                    eos_token_ids: vec![1],
                    has_mtp_draft: false,
                },
            })
        }

        fn parse_gguf_config(&self, _ctx: &GgufConfigCtx<'_>) -> Result<ParsedLlmConfig> {
            Ok(ParsedLlmConfig {
                config_json: json!({ "layers": 2 }),
                facts: MountedArchFacts {
                    declared_layers: 2,
                    retained_layers: 2,
                    hidden_size: 16,
                    kv_heads: 2,
                    vocab_size: 32,
                    has_vision: false,
                    video_sample_fps: self.default_video_sample_fps(),
                    eos_token_ids: vec![1],
                    has_mtp_draft: false,
                },
            })
        }
    }

    static FAKE_ARCH: FakeArchSpec = FakeArchSpec;

    #[test]
    fn registry_deduplicates_matches_tags_and_resolves_reasoning() {
        let mut reg = LlmArchRegistry::new();
        reg.register(&FAKE_ARCH);
        reg.register(&FAKE_ARCH);
        assert_eq!(reg.len(), 1);
        assert!(reg.by_id("fake_lm").is_some());
        assert!(reg.match_tag("Fake_LM").is_some());
        assert!(reg.match_tag("unknown_arch").is_none());
        let cfg = json!({ "architectures": ["Fake_LM"] });
        assert_eq!(reg.match_config_json(&cfg).map(LlmArchSpec::id), Some("fake_lm"));
        assert_eq!(
            FAKE_ARCH.resolve_reasoning(false, None),
            Reasoning::Off
        );
        assert_eq!(
            FAKE_ARCH.resolve_reasoning(true, None),
            Reasoning::On
        );
        assert_eq!(
            FAKE_ARCH.resolve_reasoning(false, Some("xhigh")),
            Reasoning::XHigh
        );
        assert_eq!(
            default_resolve_reasoning(false, None, Reasoning::Default),
            Reasoning::Default
        );
        assert_eq!(
            FAKE_ARCH.default_sampling(false, None),
            LlmSamplingDefaults::default()
        );
        assert_eq!(
            FAKE_ARCH.default_sampling(true, None),
            LlmSamplingDefaults {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                presence_penalty: 0.0,
            }
        );
    }

    #[test]
    fn detected_te_arch_identifies_known_and_unqualified_families_fail_closed() {
        assert_eq!(DetectedTeArch::from_tag("Qwen3Model"), Some(DetectedTeArch::Qwen3));
        assert_eq!(
            DetectedTeArch::from_tag("Qwen3VLForConditionalGeneration"),
            Some(DetectedTeArch::Qwen3Vl)
        );
        assert_eq!(
            DetectedTeArch::from_tag("Qwen3_5ForConditionalGeneration"),
            Some(DetectedTeArch::Qwen35)
        );
        assert_eq!(DetectedTeArch::from_tag("qwen4exp"), Some(DetectedTeArch::Qwen4Exp));
        assert_eq!(DetectedTeArch::from_tag("gemma4"), Some(DetectedTeArch::Gemma4));
        assert_eq!(DetectedTeArch::from_tag("mistral3"), Some(DetectedTeArch::Mistral3));
        assert_eq!(DetectedTeArch::from_tag("qwen2_5_vl"), Some(DetectedTeArch::Qwen25Vl));
        assert_eq!(DetectedTeArch::from_tag("qwen3_5_moe"), Some(DetectedTeArch::Qwen35Moe));
        assert_eq!(DetectedTeArch::from_tag("gemma3"), None);
    }
}
