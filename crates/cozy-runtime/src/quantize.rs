//! Native Rust `quantize` entrypoint execution for `cozy model quantize` over
//! `tensorfs::Writer::quantize` (zero Python).
//!
//! Reads the package's declarative `recipes` from `Start.package_interface`
//! (`cozy.package.interface/1`), matches the recipe for the requested `lane` (and optional
//! `recipe` name) against the source checkpoint's components and tensor keys, runs TensorFS's
//! pure-Rust quantizer (Strassen `int8.convrot`, `fp8.rowwise`, `nvfp4`, `w4a8.convrot` for
//! DiT/UNet components; native `ggml.q8_0`, `ggml.q4_k`, `ggml.q5_k`, `ggml.q6_k` via
//! `ggml-ref/1` for `cozy-llama` LLMs, VLMs, text encoders, and prompt expanders), writes
//! `metadata.provenance`, commits the resulting local tree in the machine's TensorFS store, and
//! returns the tree digest for `Request::CheckpointItem` publication.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use executor_api::{Event, Frame, TensorFSOptions, write_frame};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use tensorfs::format::{
    Body, Dtype, Encoding, GlobalScale, NibbleOrder, Provenance, ScaleLayout, Value as TfsValue,
    encode,
};
use tensorfs::{
    Checkpoint, Client, Component, Config, ConversionControl, Open, Quantization, QuantizeTensor,
    WriterOptions,
};

/// Normalized request parameters for the `quantize` entrypoint (`cozy model quantize`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizeRequest {
    pub lane: String,
    pub package: String,
    pub release: String,
    pub recipe: String,
}

impl QuantizeRequest {
    pub fn from_payload(payload: &JsonValue) -> Result<Self, String> {
        let Some(obj) = payload.as_object() else {
            return Err("quantize payload must be a JSON object".into());
        };
        let lane = obj
            .get("lane")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        if lane.is_empty() {
            return Err("quantize request requires a non-empty `lane`".into());
        }
        let package = obj
            .get("package")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        let release = obj
            .get("release")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        let recipe = obj
            .get("recipe")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        Ok(Self {
            lane,
            package,
            release,
            recipe,
        })
    }
}

/// Summary of a completed quantization commit ready for Engine `CheckpointItem` publication.
#[derive(Clone, Debug)]
pub struct QuantizeOutput {
    pub lane: String,
    pub recipe_name: String,
    pub tree_id: String,
    pub header_id: String,
    pub encoded_keys: usize,
    pub reused_keys: usize,
    pub source_bytes_read: u64,
    pub new_bytes_written: u64,
    pub worst_relative_frobenius: Option<f64>,
    pub cancelled: bool,
}

/// Default tensor key globs excluded whenever encoding with any `ggml.*` scheme so vision/audio
/// encoders & projectors (synthesized separately into `mmproj`) and MoE router/shared-expert
/// gates (required in F32 by `llama.cpp`) always stay plain BF16/F32.
const GGML_DEFAULT_EXCLUDES: &[&str] = &[
    "*visual.*",
    "*vision_tower.*",
    "*vision_model.*",
    "*multi_modal_projector.*",
    "*mm_projector.*",
    "*embed_vision.*",
    "*embed_audio.*",
    "*mlp.gate.weight",
    "*shared_expert_gate.weight",
    "*block_sparse_moe.gate.weight",
];

/// Additional excludes for 256-element super-block `ggml.*` schemes (`ggml.q4_k`, `ggml.q5_k`,
/// `ggml.q6_k`), keeping Qwen3.5 linear-attention output projections plain because their V-head
/// column reorder (`head_dim = 128`) cannot permute half of a 256-element block in place.
const GGML_BLOCK256_EXTRA_EXCLUDES: &[&str] = &["*linear_attn.out_proj.weight", "*ssm_out.weight"];

/// Standalone `cozy-llama`-only recipe model classes that must always use native `ggml.*`
/// encodings (`ggml.q8_0` / `ggml.q4_k`), never Strassen `int8.convrot`, `fp8.rowwise`, `nvfp4`,
/// or `w4a8.convrot`.
fn is_cozy_llama_model_class(class: &str) -> bool {
    matches!(
        class,
        "VisionLM" | "Captioner" | "Upsampler" | "H3ImagePE" | "H3TextEncoder"
    )
}

fn is_cozy_llama_arch_tag(tag: &str) -> bool {
    matches!(
        tag,
        "Qwen2_5_VLForConditionalGeneration"
            | "Qwen2_5_VLModel"
            | "Qwen2_5_VLTextModel"
            | "qwen2_5_vl"
            | "qwen2_5_vl_text"
            | "qwen25vl"
            | "Qwen3VLForConditionalGeneration"
            | "Qwen3VLModel"
            | "Qwen3VLTextModel"
            | "qwen3_vl"
            | "qwen3_vl_text"
            | "qwen3vl"
            | "Qwen3_5ForConditionalGeneration"
            | "Qwen3_5ForCausalLM"
            | "Qwen3_5Model"
            | "Qwen3_5TextModel"
            | "OpenJevModel"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen35"
            | "Qwen3_5MoeForConditionalGeneration"
            | "Qwen3_5MoeForCausalLM"
            | "Qwen3_5MoeModel"
            | "Qwen3_5MoeTextModel"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen35moe"
            | "Qwen3ForCausalLM"
            | "Qwen3Model"
            | "qwen3"
            | "Mistral3ForConditionalGeneration"
            | "Mistral3Model"
            | "Ministral3ForCausalLM"
            | "Ministral3Model"
            | "mistral3"
            | "ministral3"
            | "Gemma3ForConditionalGeneration"
            | "Gemma3ForCausalLM"
            | "Gemma3TextModel"
            | "Gemma3Model"
            | "gemma3"
            | "gemma3_text"
            | "Gemma4ForConditionalGeneration"
            | "Gemma4UnifiedForConditionalGeneration"
            | "Gemma4ForCausalLM"
            | "Gemma4TextModel"
            | "Gemma4Model"
            | "gemma4"
            | "gemma4_text"
            | "LlamaForCausalLM"
            | "LlamaModel"
            | "llama"
    )
}

/// Whether `comp` is a `cozy-llama`-only LLM/VLM/text-encoder component (as opposed to a native
/// Strassen DiT, UNet, VAE, CLIP, HiDream-O1, or Hunyuan-Image-3 component).
fn is_cozy_llama_component(comp: &Component) -> bool {
    // HiDream-O1 is a pure-Strassen unified diffusion model whose checkpoint component reuses
    // HuggingFace's `Qwen3VLForConditionalGeneration` class name; detect it via its diffusion keys.
    if comp.tensors().iter().any(|t| {
        matches!(
            t.key.as_str(),
            "model.x_embedder.proj1.weight"
                | "model.t_embedder1.mlp.0.weight"
                | "model.final_layer2.linear.weight"
        )
    }) {
        return false;
    }
    let cls = comp.cls();
    if cls.library == "cozy" && cls.name == "ggml" {
        return true;
    }
    if is_cozy_llama_arch_tag(&cls.name) {
        return true;
    }
    let cfg = comp.config();
    if cfg
        .get("architectures")
        .and_then(JsonValue::as_array)
        .is_some_and(|arches| {
            arches
                .iter()
                .filter_map(JsonValue::as_str)
                .any(is_cozy_llama_arch_tag)
        })
    {
        return true;
    }
    if cfg
        .get("model_type")
        .and_then(JsonValue::as_str)
        .is_some_and(is_cozy_llama_arch_tag)
    {
        return true;
    }
    cfg.get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(JsonValue::as_str)
        .is_some_and(is_cozy_llama_arch_tag)
}

#[derive(Clone, Debug)]
struct SchemeSpec {
    encoding: Encoding,
    strategy: &'static str,
    block: u64,
}

impl SchemeSpec {
    fn is_ggml(&self) -> bool {
        self.encoding.scheme.starts_with("ggml.")
    }

    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "int8.convrot" => Ok(Self {
                encoding: Encoding::int8_convrot(256),
                strategy: encode::CONVROT_STRATEGY,
                block: 256,
            }),
            "fp8.rowwise" => Ok(Self {
                encoding: Encoding::fp8_rowwise(),
                strategy: encode::FP8_ROWWISE_STRATEGY,
                block: 1,
            }),
            "nvfp4" => Ok(Self {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                strategy: encode::MIN_SSE_STRATEGY,
                block: 16,
            }),
            "w4a8.convrot" => Ok(Self {
                encoding: Encoding::w4a8_convrot(256),
                strategy: encode::W4A8_STRATEGY,
                block: 256,
            }),
            "ggml.q8_0" | "ggml.q4_k" | "ggml.q5_k" | "ggml.q6_k" | "ggml.q5_0" | "ggml.q5_1" => {
                let ty = encode::ggml_written(name)
                    .ok_or_else(|| format!("unsupported ggml quantization encoding {name:?}"))?;
                Ok(Self {
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                })
            }
            other => Err(format!(
                "unsupported quantization encoding {other:?} in native quantizer"
            )),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct RecipeEntry {
    #[serde(default)]
    name: String,
    #[serde(default)]
    lane: String,
    #[serde(default)]
    fingerprint: String,
    #[serde(default)]
    calibrate: Option<String>,
    #[serde(default)]
    model: RecipeModelSpec,
    #[serde(default)]
    plan: JsonValue,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct RecipeModelSpec {
    #[serde(default)]
    class: String,
    #[serde(default)]
    component_use: BTreeMap<String, Vec<String>>,
}

#[derive(Clone, Debug, Deserialize)]
struct EncodingOverride {
    pattern: String,
    encoding: String,
}

#[derive(Clone, Debug, Deserialize)]
struct QuantizationPlan {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    components: Vec<String>,
    #[serde(default)]
    encoding: String,
    #[serde(default)]
    encodings: Vec<EncodingOverride>,
    #[serde(default)]
    include: Vec<String>,
    #[serde(default)]
    exclude: Vec<String>,
    #[serde(default)]
    output_precision: String,
}

fn check_cozy_llama_recipe_policy(
    entry: &RecipeEntry,
    default_scheme: &SchemeSpec,
    overrides: &[(&str, SchemeSpec)],
) -> Result<(), String> {
    if !is_cozy_llama_model_class(&entry.model.class) {
        return Ok(());
    }
    if !default_scheme.is_ggml() {
        return Err(format!(
            "recipe {:?} targets cozy-llama model class {:?} with non-ggml encoding {:?}; use ggml.q8_0 or ggml.q4_k",
            entry.name, entry.model.class, default_scheme.encoding.scheme
        ));
    }
    for (_, ov) in overrides {
        if !ov.is_ggml() {
            return Err(format!(
                "recipe {:?} targets cozy-llama model class {:?} with non-ggml override encoding {:?}; use ggml.q8_0 or ggml.q4_k",
                entry.name, entry.model.class, ov.encoding.scheme
            ));
        }
    }
    Ok(())
}

/// Validate that `package_interface` declares at least one recipe matching `req.lane`
/// (and `req.recipe` when specified), and reject legacy non-GGML `cozy-llama` recipes early.
pub fn validate_request(
    package_interface: Option<&JsonValue>,
    req: &QuantizeRequest,
) -> Result<(), String> {
    let recipes = parse_recipes(package_interface)?;
    let matching: Vec<&RecipeEntry> = recipes
        .iter()
        .filter(|r| r.lane == req.lane && (req.recipe.is_empty() || r.name == req.recipe))
        .collect();
    if matching.is_empty() {
        return Err(format!(
            "package declares no quantization recipe for lane {:?}{}",
            req.lane,
            if req.recipe.is_empty() {
                String::new()
            } else {
                format!(" (recipe {:?})", req.recipe)
            }
        ));
    }
    let mut last_policy_err: Option<String> = None;
    let mut any_valid = false;
    for entry in &matching {
        let Ok(plan) = serde_json::from_value::<QuantizationPlan>(entry.plan.clone()) else {
            any_valid = true;
            continue;
        };
        if plan.kind != "quantization" {
            any_valid = true;
            continue;
        }
        let Ok(default_scheme) = SchemeSpec::parse(&plan.encoding) else {
            any_valid = true;
            continue;
        };
        let Ok(overrides) = plan
            .encodings
            .iter()
            .map(|ov| Ok((ov.pattern.as_str(), SchemeSpec::parse(&ov.encoding)?)))
            .collect::<Result<Vec<_>, String>>()
        else {
            any_valid = true;
            continue;
        };
        match check_cozy_llama_recipe_policy(entry, &default_scheme, &overrides) {
            Ok(()) => any_valid = true,
            Err(err) => last_policy_err = Some(err),
        }
    }
    if !any_valid && let Some(err) = last_policy_err {
        return Err(err);
    }
    Ok(())
}

fn parse_recipes(package_interface: Option<&JsonValue>) -> Result<Vec<RecipeEntry>, String> {
    let Some(doc) = package_interface else {
        return Err("quantize requires Start.package_interface with declared recipes".into());
    };
    let Some(raw) = doc.get("recipes").and_then(JsonValue::as_array) else {
        return Err("package interface declares no `recipes`".into());
    };
    raw.iter()
        .map(|entry| {
            serde_json::from_value::<RecipeEntry>(entry.clone())
                .map_err(|e| format!("invalid recipe in package_interface: {e}"))
        })
        .collect()
}

/// Glob matcher matching `fnmatch`-style `*`, `?`, and `[...]` character classes.
#[derive(Debug)]
enum GlobToken {
    Star,
    Any,
    Literal(char),
    Class {
        negated: bool,
        chars: Vec<char>,
        ranges: Vec<(char, char)>,
    },
}

impl GlobToken {
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Star | Self::Any => true,
            Self::Literal(expected) => *expected == ch,
            Self::Class {
                negated,
                chars,
                ranges,
            } => {
                let hit =
                    chars.contains(&ch) || ranges.iter().any(|&(lo, hi)| lo <= ch && ch <= hi);
                if *negated { !hit } else { hit }
            }
        }
    }
}

fn parse_char_class(chars: &[char], open: usize) -> Option<(GlobToken, usize)> {
    let mut i = open + 1;
    if i >= chars.len() {
        return None;
    }
    let negated = matches!(chars[i], '!' | '^');
    if negated {
        i += 1;
    }
    let mut singles = Vec::new();
    let mut ranges = Vec::new();
    let start = i;
    while i < chars.len() {
        let c = chars[i];
        if c == ']' && i > start {
            return Some((
                GlobToken::Class {
                    negated,
                    chars: singles,
                    ranges,
                },
                i + 1,
            ));
        }
        if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
            let hi = chars[i + 2];
            if c <= hi {
                ranges.push((c, hi));
            }
            i += 3;
        } else {
            singles.push(c);
            i += 1;
        }
    }
    None
}

fn parse_glob(pattern: &str) -> Vec<GlobToken> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if !matches!(tokens.last(), Some(GlobToken::Star)) {
                    tokens.push(GlobToken::Star);
                }
                i += 1;
            }
            '?' => {
                tokens.push(GlobToken::Any);
                i += 1;
            }
            '[' => {
                if let Some((token, next_i)) = parse_char_class(&chars, i) {
                    tokens.push(token);
                    i = next_i;
                } else {
                    tokens.push(GlobToken::Literal('['));
                    i += 1;
                }
            }
            ch => {
                tokens.push(GlobToken::Literal(ch));
                i += 1;
            }
        }
    }
    tokens
}

pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let tokens = parse_glob(pattern);
    let m = tokens.len();
    let mut dp = vec![false; m + 1];
    dp[0] = true;
    for j in 0..m {
        if matches!(tokens[j], GlobToken::Star) {
            dp[j + 1] = dp[j];
        }
    }
    for ch in text.chars() {
        let mut next = vec![false; m + 1];
        for j in 0..m {
            match &tokens[j] {
                GlobToken::Star => {
                    next[j + 1] = next[j] || dp[j + 1];
                }
                tok => {
                    if dp[j] && tok.matches(ch) {
                        next[j + 1] = true;
                    }
                }
            }
        }
        dp = next;
    }
    dp[m]
}

fn matches_key(glob: &str, full_key: &str, key: &str) -> bool {
    glob_match(glob, full_key) || glob_match(glob, key)
}

fn resolve_output_dtype(source_dtype: &Dtype, output_precision: &str) -> Result<Dtype, String> {
    match output_precision.trim() {
        "" | "preserve" => Ok(source_dtype.clone()),
        "bf16" | "BF16" => Ok(Dtype::BF16),
        "f16" | "F16" | "fp16" => Ok(Dtype::F16),
        "f32" | "F32" | "fp32" => Ok(Dtype::F32),
        other => Err(format!("unsupported recipe output_precision {other:?}")),
    }
}

struct SelectedRecipe {
    entry: RecipeEntry,
    tensors: Vec<QuantizeTensor>,
    covered_components: usize,
    planned_components: usize,
}

fn select_for_recipe(
    source: &Checkpoint,
    entry: &RecipeEntry,
) -> Result<Option<SelectedRecipe>, String> {
    if entry.calibrate.is_some() {
        return Err(format!(
            "recipe {:?} requires calibration ({:?}), which is not yet supported by native Strassen quantize",
            entry.name, entry.calibrate
        ));
    }
    let plan: QuantizationPlan = serde_json::from_value(entry.plan.clone())
        .map_err(|e| format!("recipe {:?} has invalid plan: {e}", entry.name))?;
    if plan.kind != "quantization" {
        return Err(format!(
            "recipe {:?} has unsupported plan kind {:?} (expected \"quantization\")",
            entry.name, plan.kind
        ));
    }
    let known_components: BTreeSet<&str> = source.components().iter().map(|c| c.name()).collect();
    // Every component declared in `model.component_use` must exist in the source checkpoint.
    let needed_by_model: BTreeSet<&str> = entry
        .model
        .component_use
        .values()
        .flatten()
        .map(String::as_str)
        .collect();
    if !needed_by_model.iter().all(|c| known_components.contains(c)) {
        return Ok(None);
    }
    if !plan.components.is_empty()
        && !plan
            .components
            .iter()
            .all(|c| known_components.contains(c.as_str()))
    {
        return Ok(None);
    }
    let default_scheme = SchemeSpec::parse(&plan.encoding)?;
    let overrides: Vec<(&str, SchemeSpec)> = plan
        .encodings
        .iter()
        .map(|ov| Ok((ov.pattern.as_str(), SchemeSpec::parse(&ov.encoding)?)))
        .collect::<Result<Vec<_>, String>>()?;
    check_cozy_llama_recipe_policy(entry, &default_scheme, &overrides)?;

    let component_filter: Option<BTreeSet<&str>> = (!plan.components.is_empty())
        .then(|| plan.components.iter().map(String::as_str).collect());

    let mut selected = Vec::new();
    let mut hit_components = BTreeSet::new();

    for comp in source.components() {
        if let Some(filter) = &component_filter
            && !filter.contains(comp.name())
        {
            continue;
        }
        let comp_is_cozy_llama = entry.model.class != "HiDreamO1" && is_cozy_llama_component(comp);
        for tensor in comp.tensors() {
            let full_key = format!("{}.{}", comp.name(), tensor.key);
            if plan
                .exclude
                .iter()
                .any(|g| matches_key(g, &full_key, &tensor.key))
            {
                continue;
            }
            if !plan.include.is_empty()
                && !plan
                    .include
                    .iter()
                    .any(|g| matches_key(g, &full_key, &tensor.key))
            {
                continue;
            }
            if !matches!(tensor.body, Body::Data(_)) {
                continue;
            }
            if !matches!(tensor.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                continue;
            }
            let [rows, cols] = tensor.shape.as_slice() else {
                continue;
            };
            let scheme = overrides
                .iter()
                .find(|(pat, _)| matches_key(pat, &full_key, &tensor.key))
                .map_or(&default_scheme, |(_, s)| s);
            if comp_is_cozy_llama && !scheme.is_ggml() {
                return Err(format!(
                    "recipe {:?} would encode cozy-llama component {:?} ({}) tensor {:?} with non-ggml scheme {:?}; use ggml.q8_0 or ggml.q4_k",
                    entry.name,
                    comp.name(),
                    comp.cls().name,
                    tensor.key,
                    scheme.encoding.scheme
                ));
            }
            if scheme.is_ggml() {
                if GGML_DEFAULT_EXCLUDES
                    .iter()
                    .any(|g| matches_key(g, &full_key, &tensor.key))
                {
                    continue;
                }
                if scheme.block >= 256
                    && GGML_BLOCK256_EXTRA_EXCLUDES
                        .iter()
                        .any(|g| matches_key(g, &full_key, &tensor.key))
                {
                    continue;
                }
            }
            if *rows == 0 || *cols == 0 || cols % scheme.block != 0 {
                continue;
            }
            let out_dtype = resolve_output_dtype(&tensor.dtype, &plan.output_precision)?;
            hit_components.insert(comp.name().to_owned());
            selected.push(QuantizeTensor {
                component: comp.name().to_owned(),
                key: tensor.key.clone(),
                source_dtype: tensor.dtype.clone(),
                shape: tensor.shape.clone(),
                dtype: out_dtype,
                encoding: scheme.encoding.clone(),
                strategy: scheme.strategy.to_owned(),
                fit: None,
            });
        }
    }

    if selected.is_empty() {
        return Ok(None);
    }
    let planned_components = if plan.components.is_empty() {
        source.components().len()
    } else {
        plan.components.len()
    };
    Ok(Some(SelectedRecipe {
        entry: entry.clone(),
        tensors: selected,
        covered_components: hit_components.len(),
        planned_components,
    }))
}

fn pick_recipe(
    source: &Checkpoint,
    package_interface: Option<&JsonValue>,
    req: &QuantizeRequest,
) -> Result<SelectedRecipe, String> {
    let recipes = parse_recipes(package_interface)?;
    let candidates: Vec<RecipeEntry> = recipes
        .into_iter()
        .filter(|r| r.lane == req.lane && (req.recipe.is_empty() || r.name == req.recipe))
        .collect();
    if candidates.is_empty() {
        return Err(format!(
            "package declares no recipe for lane {:?}{}",
            req.lane,
            if req.recipe.is_empty() {
                String::new()
            } else {
                format!(" (recipe {:?})", req.recipe)
            }
        ));
    }

    let mut matched = Vec::new();
    let mut last_err: Option<String> = None;
    for candidate in &candidates {
        match select_for_recipe(source, candidate) {
            Ok(Some(sel)) => matched.push(sel),
            Ok(None) => {}
            Err(err) => last_err = Some(err),
        }
    }
    if matched.is_empty() {
        if let Some(err) = last_err {
            return Err(err);
        }
        return Err(format!(
            "no recipe for lane {:?} matched any quantizable tensors in source checkpoint",
            req.lane
        ));
    }
    // Prefer recipes that cover every declared target component (e.g., `klein_int8` covers both
    // `transformer` and `text_encoder` for Klein checkpoints, whereas `dev_int8` misses Klein's
    // Qwen3 `text_encoder`), breaking ties by total covered components then matched tensor count.
    matched.sort_by(|a, b| {
        let a_full = a.covered_components >= a.planned_components;
        let b_full = b.covered_components >= b.planned_components;
        b_full
            .cmp(&a_full)
            .then_with(|| b.covered_components.cmp(&a.covered_components))
            .then_with(|| b.tensors.len().cmp(&a.tensors.len()))
    });
    Ok(matched.remove(0))
}

fn json_to_tfs_value(value: &JsonValue) -> Option<TfsValue> {
    match value {
        JsonValue::Null => None,
        JsonValue::Bool(b) => Some(TfsValue::Bool(*b)),
        JsonValue::Number(n) => n
            .as_i64()
            .map(|i| TfsValue::Int(i128::from(i)))
            .or_else(|| n.as_u64().map(|u| TfsValue::Int(i128::from(u))))
            .or_else(|| Some(TfsValue::Str(n.to_string()))),
        JsonValue::String(s) => Some(TfsValue::Str(s.clone())),
        JsonValue::Array(items) => Some(TfsValue::List(
            items.iter().filter_map(json_to_tfs_value).collect(),
        )),
        JsonValue::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                if let Some(tv) = json_to_tfs_value(v) {
                    out.insert(k.clone(), tv);
                }
            }
            Some(TfsValue::Map(out))
        }
    }
}

fn provenance_value(
    req: &QuantizeRequest,
    recipe: &RecipeEntry,
    source_header_id: &str,
) -> TfsValue {
    let mut map = BTreeMap::new();
    map.insert("package".into(), TfsValue::Str(req.package.clone()));
    map.insert("release".into(), TfsValue::Str(req.release.clone()));
    map.insert("recipe".into(), TfsValue::Str(recipe.name.clone()));
    map.insert(
        "fingerprint".into(),
        TfsValue::Str(recipe.fingerprint.clone()),
    );
    map.insert("source".into(), TfsValue::Str(source_header_id.to_owned()));
    if let Some(plan) = json_to_tfs_value(&recipe.plan) {
        map.insert("plan".into(), plan);
    }
    TfsValue::Map(map)
}

fn build_client_config(
    cache_dir: Option<&Path>,
    tensorfs_opts: Option<&TensorFSOptions>,
) -> Config {
    let mut cfg = Config::from_env();
    if let Some(dir) = cache_dir
        && !dir.as_os_str().is_empty()
    {
        cfg.cache_dir = dir.to_path_buf();
    }
    if let Some(opts) = tensorfs_opts {
        if !opts.endpoint.is_empty() {
            cfg.endpoint = opts.endpoint.clone();
        }
        if !opts.token.is_empty() {
            cfg.token = Some(tensorfs::bearer(opts.token.clone()));
        }
        if !opts.ca_der.is_empty() {
            cfg.ca_der = Some(opts.ca_der.clone());
        }
    }
    cfg
}

/// Execute a declarative quantization recipe over `tensorfs::Writer::quantize` and commit the
/// resulting checkpoint tree locally into the target TensorFS store.
#[allow(clippy::too_many_arguments)]
pub fn execute<W: Write + Send>(
    request_id: &str,
    req: &QuantizeRequest,
    package_interface: Option<&JsonValue>,
    source_ref: &str,
    source_store: Option<&Path>,
    output_store: Option<&Path>,
    tensorfs_opts: Option<&TensorFSOptions>,
    max_new_bytes: u64,
    cancel_flag: Arc<AtomicBool>,
    writer: &mut W,
) -> Result<QuantizeOutput, String> {
    let source_cfg = build_client_config(source_store, tensorfs_opts);
    let output_cfg = build_client_config(output_store.or(source_store), tensorfs_opts);
    let source_client =
        Client::new(source_cfg).map_err(|e| format!("open source tensorfs store: {e}"))?;
    let output_client =
        Client::new(output_cfg).map_err(|e| format!("open output tensorfs store: {e}"))?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("build tokio runtime for quantize: {e}"))?;

    let source = rt
        .block_on(source_client.open(
            source_ref,
            &Open {
                lane: None,
                gpus: Some(vec![]),
                local_files_only: false,
                lazy: true,
                ..Open::default()
            },
        ))
        .map_err(|e| format!("open source checkpoint {source_ref:?}: {e}"))?;

    let selected = pick_recipe(&source, package_interface, req)?;
    let total_tensors = selected.tensors.len() as u64;
    let recipe_name = selected.entry.name.clone();

    let mut tfs_writer = output_client
        .writer(WriterOptions {
            base: Some(&source),
            ..WriterOptions::default()
        })
        .map_err(|e| format!("create tensorfs writer: {e}"))?;

    let source_header_id = source.id().id();
    tfs_writer
        .set_metadata(
            Provenance::KEY,
            provenance_value(req, &selected.entry, &source_header_id),
        )
        .map_err(|e| format!("set provenance metadata: {e}"))?;

    let control = Arc::new(ConversionControl::default());

    // Emit initial progress frame before starting quantization.
    let _ = write_frame(
        &mut *writer,
        &Frame {
            event: Some(Event::Progress),
            request_id: request_id.to_owned(),
            stage: format!("quantizing ({recipe_name})"),
            position: Some(0),
            total: Some(total_tensors),
            ..Frame::default()
        },
    );

    // Run `writer.quantize` on the tokio runtime while polling cancellation & streaming progress
    // back to Engine on the calling thread (so `writer: &mut W` never crosses threads).
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let quant_control = Arc::clone(&control);
    let quant_source = source.clone();
    let quant_tensors = selected.tensors;
    let quant_handle = rt.spawn(async move {
        let res = tfs_writer
            .quantize(
                &quant_source,
                &Quantization {
                    tensors: &quant_tensors,
                    calibration: None,
                    component: None,
                    max_buffer_bytes: 128 * 1024 * 1024,
                    max_new_bytes: if max_new_bytes == 0 {
                        u64::MAX
                    } else {
                        max_new_bytes
                    },
                    max_relative_frobenius: None,
                    control: &quant_control,
                },
            )
            .await;
        let out = match res {
            Ok(report) => match tfs_writer.commit().await {
                Ok(committed) => Ok((report, committed)),
                Err(e) => Err(format!("commit quantized checkpoint: {e}")),
            },
            Err(e) => Err(format!("quantize tensors: {e}")),
        };
        let _ = done_tx.send(out);
    });

    let mut last_written = 0u64;
    let quant_result = loop {
        if cancel_flag.load(Ordering::Acquire) {
            control.cancel();
        }
        match done_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(res) => break res,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                let (_read_b, written_tensors, _written_b) = control.progress();
                if written_tensors != last_written {
                    last_written = written_tensors;
                    let _ = write_frame(
                        &mut *writer,
                        &Frame {
                            event: Some(Event::Progress),
                            request_id: request_id.to_owned(),
                            stage: format!("quantizing ({recipe_name})"),
                            position: Some(written_tensors.min(total_tensors)),
                            total: Some(total_tensors),
                            ..Frame::default()
                        },
                    );
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                break Err("quantization worker exited unexpectedly".into());
            }
        }
    };
    let _ = rt.block_on(quant_handle);

    if cancel_flag.load(Ordering::Acquire) {
        return Ok(QuantizeOutput {
            lane: req.lane.clone(),
            recipe_name,
            tree_id: String::new(),
            header_id: String::new(),
            encoded_keys: 0,
            reused_keys: 0,
            source_bytes_read: 0,
            new_bytes_written: 0,
            worst_relative_frobenius: None,
            cancelled: true,
        });
    }

    let (report, committed) = quant_result?;
    let tree_id = committed
        .tree()
        .map(tensorfs::format::ObjectRef::id)
        .ok_or_else(|| "committed quantized checkpoint has no local tree id".to_owned())?;
    let header_id = committed.id().id();

    let _ = write_frame(
        &mut *writer,
        &Frame {
            event: Some(Event::Progress),
            request_id: request_id.to_owned(),
            stage: format!("uploading ({recipe_name})"),
            position: Some(total_tensors),
            total: Some(total_tensors),
            ..Frame::default()
        },
    );

    Ok(QuantizeOutput {
        lane: req.lane.clone(),
        recipe_name,
        tree_id,
        header_id,
        encoded_keys: report.encoded_keys,
        reused_keys: report.reused_keys,
        source_bytes_read: report.source_bytes_read,
        new_bytes_written: report.new_bytes_written,
        worst_relative_frobenius: report.worst_relative_frobenius,
        cancelled: false,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use executor_api::{
        Answer, Binding, Command, Invoke, Json, Load, PrepareRequest, Start, read_frame,
        write_frame,
    };
    use serde_json::json;
    use tempfile::tempdir;
    use tensorfs::format::{Body, ClassRef, Dtype, Provenance};

    use super::*;
    use crate::server::{ExecutorSession, ServerConfig, serve_stream_split};

    fn synthetic_bf16_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for i in 0..(rows * cols) {
            let x = ((((i * 31 + seed * 17) % 199) as f32) - 99.0) * 0.015;
            let bits = (x.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn glob_matches_flux2_klein_patterns() {
        assert!(glob_match(
            "transformer.*blocks.*.attn.to_*.weight",
            "transformer.transformer_blocks.0.attn.to_q.weight"
        ));
        assert!(glob_match(
            "transformer.*blocks.*.attn.to_*.weight",
            "transformer.single_transformer_blocks.19.attn.to_qkv_mlp_proj.weight"
        ));
        assert!(glob_match(
            "transformer.*blocks.*.attn.to_*.weight",
            "transformer.single_transformer_blocks.19.attn.to_out.weight"
        ));
        assert!(glob_match(
            "transformer.*blocks.*.attn.add_*_proj.weight",
            "transformer.transformer_blocks.4.attn.add_k_proj.weight"
        ));
        assert!(glob_match(
            "transformer.*blocks.*.ff*.linear_*.weight",
            "transformer.transformer_blocks.4.ff_context.linear_out.weight"
        ));
        assert!(glob_match(
            "text_encoder.model.layers.*_proj.weight",
            "text_encoder.model.layers.35.self_attn.q_proj.weight"
        ));
        assert!(glob_match(
            "text_encoder.model.layers.*_proj.weight",
            "text_encoder.model.layers.35.mlp.down_proj.weight"
        ));
        assert!(!glob_match(
            "text_encoder.language_model.model.layers.*_proj.weight",
            "text_encoder.model.layers.35.self_attn.q_proj.weight"
        ));
    }

    #[test]
    fn end_to_end_ipc_quantize_disambiguates_klein_int8_and_publishes_checkpoint_item() {
        let tmp = tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        let spool_dir = tmp.path().join("spool");
        std::fs::create_dir_all(&store_dir).unwrap();
        std::fs::create_dir_all(&spool_dir).unwrap();

        // Build a real synthetic BF16 Flux2 Klein checkpoint in `store_dir`.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let client = Client::new(Config {
            cache_dir: store_dir.clone(),
            ..Config::from_env()
        })
        .unwrap();
        let source_ckpt = rt.block_on(async {
            let mut w = client.writer(WriterOptions::default()).unwrap();
            {
                let mut tr = w
                    .component(
                        "transformer",
                        ClassRef::new("diffusers", "0.37.0", "Flux2Transformer2DModel"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                let q = synthetic_bf16_bytes(16, 256, 1);
                tr.put(
                    "transformer_blocks.0.attn.to_q.weight",
                    Dtype::BF16,
                    &[16, 256],
                    &mut Cursor::new(q),
                )
                .unwrap();
                let single = synthetic_bf16_bytes(16, 256, 2);
                tr.put(
                    "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
                    Dtype::BF16,
                    &[16, 256],
                    &mut Cursor::new(single),
                )
                .unwrap();
                let norm = synthetic_bf16_bytes(1, 128, 3);
                tr.put(
                    "transformer_blocks.0.attn.norm_q.weight",
                    Dtype::BF16,
                    &[128],
                    &mut Cursor::new(norm),
                )
                .unwrap();
            }
            {
                let mut te = w
                    .component(
                        "text_encoder",
                        ClassRef::new("transformers", "4.56.1", "Qwen3ForCausalLM"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                let q = synthetic_bf16_bytes(16, 256, 4);
                te.put(
                    "model.layers.0.self_attn.q_proj.weight",
                    Dtype::BF16,
                    &[16, 256],
                    &mut Cursor::new(q),
                )
                .unwrap();
            }
            {
                let mut vae = w
                    .component(
                        "vae",
                        ClassRef::new("diffusers", "0.37.0", "AutoencoderKLFlux2"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                let v = synthetic_bf16_bytes(16, 256, 5);
                vae.put("decoder.conv_out.weight", Dtype::BF16, &[16, 256], &mut Cursor::new(v))
                    .unwrap();
            }
            w.commit().await.unwrap()
        });
        let source_header_id = source_ckpt.id().id();

        // Run ExecutorSession over a real Unix socket pair via `serve_stream_split`.
        #[cfg(unix)]
        {
            let (mut engine_stream, runtime_stream) =
                std::os::unix::net::UnixStream::pair().unwrap();
            let runtime_reader = runtime_stream.try_clone().unwrap();
            let mut runtime_writer = runtime_stream;
            let cfg = ServerConfig {
                root: Some(store_dir.clone()),
                cpu_smoke_mode: true,
                ..ServerConfig::default()
            };
            let server_thread = std::thread::spawn(move || {
                let mut session = ExecutorSession::new(cfg);
                serve_stream_split(runtime_reader, &mut runtime_writer, &mut session).unwrap();
            });

            // 1. Hello
            write_frame(&mut engine_stream, &Command::Hello).unwrap();
            let hello: JsonValue =
                serde_json::from_slice(&read_frame(&mut engine_stream).unwrap().unwrap()).unwrap();
            assert_eq!(hello["ok"], true);

            // 2. Start (loads embedded `flux_2:app` interface with `dev_int8` + `klein_int8`)
            write_frame(
                &mut engine_stream,
                &Command::Start(Start {
                    devices: String::new(),
                    application: "flux_2:app".into(),
                    package_interface: Default::default(),
                    sequence_parallel_degree: 1,
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: None,
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                    wasm_module: None,
                    wasm_sha256: None,
                }),
            )
            .unwrap();
            let start: JsonValue =
                serde_json::from_slice(&read_frame(&mut engine_stream).unwrap().unwrap()).unwrap();
            assert_eq!(start["ok"], true);

            // 3. Weightless Load (what Engine sends for `quantize` `weights: true` slots)
            write_frame(
                &mut engine_stream,
                &Command::Load(Box::new(Load {
                    construction: "c-quant-1".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    sequence_parallel_degree: 1,
                    models: vec![Binding::default()],
                    attention_pin: String::new(),
                })),
            )
            .unwrap();
            let load: JsonValue =
                serde_json::from_slice(&read_frame(&mut engine_stream).unwrap().unwrap()).unwrap();
            assert_eq!(load["ok"], true, "weightless load must succeed: {load}");

            // 4. PrepareRequest
            write_frame(
                &mut engine_stream,
                &Command::PrepareRequest(PrepareRequest {
                    request_id: "req-quant-1".into(),
                    construction: "c-quant-1".into(),
                    entrypoint: "quantize".into(),
                    payload: Json(json!({
                        "lane": "int8",
                        "package": "_/flux-2",
                        "release": "0.13.2",
                        "recipe": ""
                    })),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                }),
            )
            .unwrap();
            let prep: JsonValue =
                serde_json::from_slice(&read_frame(&mut engine_stream).unwrap().unwrap()).unwrap();
            assert_eq!(prep["ok"], true, "prepare_request failed: {prep}");

            // 5. Invoke + handle Progress and Request::CheckpointItem -> Answer::ok
            let mut sources = BTreeMap::new();
            sources.insert("source".into(), source_header_id.clone());
            let mut weights = BTreeMap::new();
            weights.insert("int8".into(), u64::MAX);
            write_frame(
                &mut engine_stream,
                &Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 0,
                    request_id: "req-quant-1".into(),
                    construction: "c-quant-1".into(),
                    entrypoint: "quantize".into(),
                    spool: spool_dir.clone(),
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 0,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources,
                    unbound: BTreeMap::new(),
                    weights,
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: vec![],
                    scratch: None,
                    store: Some(store_dir.clone()),
                    target_devices: Vec::new(),
                })),
            )
            .unwrap();

            let mut published_tree: Option<String> = None;
            let invoke_reply = loop {
                let raw = read_frame(&mut engine_stream).unwrap().unwrap();
                let frame: JsonValue = serde_json::from_slice(&raw).unwrap();
                match frame.get("event").and_then(JsonValue::as_str) {
                    Some("progress") => continue,
                    Some("request") => {
                        assert_eq!(frame["kind"], "checkpoint_item");
                        assert_eq!(frame["output"], "int8");
                        let rev = frame["revision"].as_str().unwrap().to_owned();
                        assert!(rev.starts_with("sha256:"));
                        published_tree = Some(rev);
                        let seq = frame["seq"].as_u64().unwrap();
                        write_frame(&mut engine_stream, &Answer::ok(seq)).unwrap();
                    }
                    _ => break frame,
                }
            };
            assert_eq!(invoke_reply["reply"], "invoke");
            assert_eq!(invoke_reply["ok"], true);
            assert_eq!(invoke_reply["outcome"]["terminal"], "succeeded");
            assert!(invoke_reply["result_ref"]["digest"].as_str().unwrap().starts_with("sha256:"));

            drop(engine_stream);
            server_thread.join().unwrap();

            // 6. Verify the committed quantized checkpoint in the TensorFS store!
            let tree_id = published_tree.expect("checkpoint_item must be sent");
            let quantized = rt
                .block_on(client.open(
                    &tree_id,
                    &Open {
                        gpus: Some(vec![]),
                        local_files_only: true,
                        lazy: true,
                        ..Open::default()
                    },
                ))
                .unwrap();
            let tr = quantized.component("transformer").unwrap();
            let to_q = tr
                .tensors()
                .iter()
                .find(|t| t.key == "transformer_blocks.0.attn.to_q.weight")
                .unwrap();
            assert!(
                matches!(&to_q.body, Body::Encoded { encoding, .. } if encoding.scheme == "int8.convrot"),
                "transformer to_q must be int8.convrot"
            );
            let norm_q = tr
                .tensors()
                .iter()
                .find(|t| t.key == "transformer_blocks.0.attn.norm_q.weight")
                .unwrap();
            assert!(matches!(norm_q.body, Body::Data(_)), "1D norm must stay plain");

            let te = quantized.component("text_encoder").unwrap();
            let te_q = te
                .tensors()
                .iter()
                .find(|t| t.key == "model.layers.0.self_attn.q_proj.weight")
                .unwrap();
            assert!(
                matches!(&te_q.body, Body::Encoded { encoding, .. } if encoding.scheme == "ggml.q8_0"),
                "Klein Qwen3 text_encoder q_proj must be native ggml.q8_0 (never int8.convrot)"
            );

            let vae = quantized.component("vae").unwrap();
            let conv = vae
                .tensors()
                .iter()
                .find(|t| t.key == "decoder.conv_out.weight")
                .unwrap();
            assert!(matches!(conv.body, Body::Data(_)), "vae must stay plain BF16");

            let prov = quantized.header().metadata.get(Provenance::KEY).expect("provenance");
            let TfsValue::Map(pmap) = prov else { panic!("provenance must be a map") };
            assert_eq!(pmap.get("recipe").and_then(TfsValue::as_str), Some("klein_int8"));
            assert_eq!(pmap.get("package").and_then(TfsValue::as_str), Some("_/flux-2"));
            assert_eq!(pmap.get("release").and_then(TfsValue::as_str), Some("0.13.2"));
            assert_eq!(
                pmap.get("source").and_then(TfsValue::as_str),
                Some(source_header_id.as_str())
            );
        }
    }

    #[test]
    fn qwen3_q8_0_and_q4_k_recipes_encode_ggml_and_preserve_vision_and_moe_gates() {
        let tmp = tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        std::fs::create_dir_all(&store_dir).unwrap();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let client = Client::new(Config {
            cache_dir: store_dir.clone(),
            ..Config::from_env()
        })
        .unwrap();

        let source_ckpt = rt.block_on(async {
            let mut w = client.writer(WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new(
                            "transformers",
                            "4.56.1",
                            "Qwen3_5MoeForConditionalGeneration",
                        ),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                for (key, seed) in [
                    (
                        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                        1,
                    ),
                    (
                        "model.language_model.layers.0.linear_attn.out_proj.weight",
                        2,
                    ),
                    ("model.language_model.layers.0.self_attn.q_proj.weight", 3),
                    (
                        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                        4,
                    ),
                    ("model.language_model.layers.0.mlp.gate.weight", 5),
                    (
                        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                        6,
                    ),
                    ("model.visual.blocks.0.attn.qkv.weight", 7),
                    ("model.embed_vision.weight", 8),
                ] {
                    let bytes = synthetic_bf16_bytes(16, 256, seed);
                    model
                        .put(key, Dtype::BF16, &[16, 256], &mut Cursor::new(bytes))
                        .unwrap();
                }
            }
            w.commit().await.unwrap()
        });
        let source_header_id = source_ckpt.id().id();
        let iface = api::builtins::find("qwen3")
            .expect("qwen3 builtin")
            .interface_value();

        // 1. q8_0 lane: language_model linears -> ggml.q8_0; vision + embed_vision + MoE gates stay plain.
        let mut sink = Vec::new();
        let q8_req = QuantizeRequest {
            lane: "q8_0".into(),
            package: "_/qwen3".into(),
            release: "0.13.1".into(),
            recipe: String::new(),
        };
        validate_request(Some(&iface), &q8_req).expect("q8_0 recipe must validate");
        let q8_out = execute(
            "req-qwen3-q8",
            &q8_req,
            Some(&iface),
            &source_header_id,
            Some(&store_dir),
            Some(&store_dir),
            None,
            0,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .expect("qwen3 q8_0 quantize must succeed");
        assert_eq!(q8_out.recipe_name, "q8_0");
        assert_eq!(q8_out.encoded_keys, 4);

        let q8_ckpt = rt
            .block_on(client.open(
                &q8_out.tree_id,
                &Open {
                    gpus: Some(vec![]),
                    local_files_only: true,
                    lazy: true,
                    ..Open::default()
                },
            ))
            .unwrap();
        let q8_model = q8_ckpt.component("model").unwrap();
        let scheme_of = |comp: &Component, key: &str| -> Option<String> {
            let t = comp.tensors().iter().find(|t| t.key == key).unwrap();
            match &t.body {
                Body::Data(_) => None,
                Body::Encoded { encoding, .. } => Some(encoding.scheme.clone()),
            }
        };
        assert_eq!(
            scheme_of(
                q8_model,
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
            )
            .as_deref(),
            Some("ggml.q8_0")
        );
        assert_eq!(
            scheme_of(
                q8_model,
                "model.language_model.layers.0.linear_attn.out_proj.weight"
            )
            .as_deref(),
            Some("ggml.q8_0")
        );
        assert_eq!(
            scheme_of(
                q8_model,
                "model.language_model.layers.0.self_attn.q_proj.weight"
            )
            .as_deref(),
            Some("ggml.q8_0")
        );
        assert_eq!(
            scheme_of(
                q8_model,
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
            )
            .as_deref(),
            Some("ggml.q8_0")
        );
        assert_eq!(
            scheme_of(q8_model, "model.language_model.layers.0.mlp.gate.weight"),
            None,
            "MoE router gate must stay plain BF16/F32"
        );
        assert_eq!(
            scheme_of(
                q8_model,
                "model.language_model.layers.0.mlp.shared_expert_gate.weight"
            ),
            None,
            "MoE shared expert gate must stay plain BF16/F32"
        );
        assert_eq!(
            scheme_of(q8_model, "model.visual.blocks.0.attn.qkv.weight"),
            None,
            "vision tower must stay plain BF16/F32"
        );
        assert_eq!(
            scheme_of(q8_model, "model.embed_vision.weight"),
            None,
            "embed_vision must stay plain BF16/F32"
        );

        // 2. q4_k lane: MLP experts -> ggml.q4_k; attention & linear_attn.out_proj -> ggml.q8_0;
        //    vision, embed_vision, and MoE gates stay plain BF16/F32.
        let mut sink_q4 = Vec::new();
        let q4_req = QuantizeRequest {
            lane: "q4_k".into(),
            package: "_/qwen3".into(),
            release: "0.13.1".into(),
            recipe: String::new(),
        };
        validate_request(Some(&iface), &q4_req).expect("q4_k recipe must validate");
        let q4_out = execute(
            "req-qwen3-q4",
            &q4_req,
            Some(&iface),
            &source_header_id,
            Some(&store_dir),
            Some(&store_dir),
            None,
            0,
            Arc::new(AtomicBool::new(false)),
            &mut sink_q4,
        )
        .expect("qwen3 q4_k quantize must succeed");
        assert_eq!(q4_out.recipe_name, "q4_k");
        assert_eq!(q4_out.encoded_keys, 4);

        let q4_ckpt = rt
            .block_on(client.open(
                &q4_out.tree_id,
                &Open {
                    gpus: Some(vec![]),
                    local_files_only: true,
                    lazy: true,
                    ..Open::default()
                },
            ))
            .unwrap();
        let q4_model = q4_ckpt.component("model").unwrap();
        assert_eq!(
            scheme_of(
                q4_model,
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
            )
            .as_deref(),
            Some("ggml.q4_k")
        );
        assert_eq!(
            scheme_of(
                q4_model,
                "model.language_model.layers.0.linear_attn.out_proj.weight"
            )
            .as_deref(),
            Some("ggml.q8_0")
        );
        assert_eq!(
            scheme_of(
                q4_model,
                "model.language_model.layers.0.self_attn.q_proj.weight"
            )
            .as_deref(),
            Some("ggml.q8_0")
        );
        assert_eq!(
            scheme_of(q4_model, "model.language_model.layers.0.mlp.gate.weight"),
            None
        );
        assert_eq!(
            scheme_of(
                q4_model,
                "model.language_model.layers.0.mlp.shared_expert_gate.weight"
            ),
            None
        );
        assert_eq!(
            scheme_of(q4_model, "model.visual.blocks.0.attn.qkv.weight"),
            None
        );
        assert_eq!(scheme_of(q4_model, "model.embed_vision.weight"), None);
    }

    #[test]
    fn refuses_non_ggml_recipe_on_cozy_llama_models_and_components() {
        // 1. Standalone cozy-llama model class with legacy int8.convrot / nvfp4 / w4a8.convrot /
        //    fp8.rowwise is refused early in `validate_request`.
        for (lane, enc) in [
            ("int8", "int8.convrot"),
            ("fp8", "fp8.rowwise"),
            ("nvfp4", "nvfp4"),
            ("w4a8", "w4a8.convrot"),
        ] {
            let legacy_iface = json!({
                "recipes": [{
                    "name": lane,
                    "lane": lane,
                    "model": { "class": "VisionLM", "component_use": { "ask": ["model"] } },
                    "plan": {
                        "kind": "quantization",
                        "components": ["model"],
                        "encoding": enc,
                        "include": ["model.model.language_model.layers.*.self_attn.q_proj.weight"],
                        "output_precision": "preserve"
                    }
                }]
            });
            let req = QuantizeRequest {
                lane: lane.into(),
                package: "_/qwen3".into(),
                release: "0.13.1".into(),
                recipe: String::new(),
            };
            let err = validate_request(Some(&legacy_iface), &req)
                .expect_err("legacy non-ggml VisionLM recipe must be refused");
            assert!(
                err.contains("ggml.q8_0"),
                "refusal should mention ggml.q8_0, got: {err}"
            );
        }

        // 2. Mixed checkpoint recipe that tries to encode a Qwen3ForCausalLM `text_encoder`
        //    component with `int8.convrot` instead of `ggml.q8_0` is refused by `pick_recipe`.
        let tmp = tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        std::fs::create_dir_all(&store_dir).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let client = Client::new(Config {
            cache_dir: store_dir,
            ..Config::from_env()
        })
        .unwrap();
        let ckpt = rt.block_on(async {
            let mut w = client.writer(WriterOptions::default()).unwrap();
            {
                let mut te = w
                    .component(
                        "text_encoder",
                        ClassRef::new("transformers", "4.56.1", "Qwen3ForCausalLM"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                let bytes = synthetic_bf16_bytes(16, 256, 9);
                te.put(
                    "model.layers.0.self_attn.q_proj.weight",
                    Dtype::BF16,
                    &[16, 256],
                    &mut Cursor::new(bytes),
                )
                .unwrap();
            }
            w.commit().await.unwrap()
        });
        let mixed_legacy_iface = json!({
            "recipes": [{
                "name": "legacy_int8",
                "lane": "int8",
                "model": { "class": "Flux2", "component_use": { "encode": ["text_encoder"] } },
                "plan": {
                    "kind": "quantization",
                    "components": ["text_encoder"],
                    "encoding": "int8.convrot",
                    "include": ["text_encoder.model.layers.*_proj.weight"],
                    "output_precision": "preserve"
                }
            }]
        });
        let req = QuantizeRequest {
            lane: "int8".into(),
            package: "_/flux-2".into(),
            release: "0.13.2".into(),
            recipe: String::new(),
        };
        let err = pick_recipe(&ckpt, Some(&mixed_legacy_iface), &req)
            .err()
            .expect("non-ggml encoding on cozy-llama text_encoder must be refused");
        assert!(
            err.contains("cozy-llama component") && err.contains("ggml.q8_0"),
            "unexpected refusal message: {err}"
        );
    }

    #[test]
    fn hidream_o1_int8_recipe_allows_int8_convrot_on_qwen3vl_class_component() {
        let tmp = tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        std::fs::create_dir_all(&store_dir).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let client = Client::new(Config {
            cache_dir: store_dir.clone(),
            ..Config::from_env()
        })
        .unwrap();

        // 1. Real HiDream-O1 layout: `Qwen3VLForConditionalGeneration` + diffusion keys
        //    (`model.x_embedder.proj1.weight`, etc.) must not be treated as a cozy-llama component.
        let hidream_ckpt = rt.block_on(async {
            let mut w = client.writer(WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("transformers", "5.17.0", "Qwen3VLForConditionalGeneration"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                for (key, seed) in [
                    ("model.language_model.layers.0.self_attn.q_proj.weight", 1),
                    ("model.language_model.layers.0.mlp.gate_proj.weight", 2),
                    ("model.x_embedder.proj1.weight", 3),
                ] {
                    let bytes = synthetic_bf16_bytes(16, 256, seed);
                    model
                        .put(key, Dtype::BF16, &[16, 256], &mut Cursor::new(bytes))
                        .unwrap();
                }
            }
            w.commit().await.unwrap()
        });
        assert!(
            !is_cozy_llama_component(hidream_ckpt.component("model").unwrap()),
            "HiDream-O1 component carrying diffusion keys must not be classified as cozy-llama"
        );

        // 2. Minimal synthetic checkpoint without diffusion keys still succeeds via
        //    `hidream-o1`'s builtin `HiDreamO1` recipe class exemption.
        let minimal_ckpt = rt.block_on(async {
            let mut w = client.writer(WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("transformers", "5.17.0", "Qwen3VLForConditionalGeneration"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                let bytes = synthetic_bf16_bytes(16, 256, 4);
                model
                    .put(
                        "model.language_model.layers.0.self_attn.q_proj.weight",
                        Dtype::BF16,
                        &[16, 256],
                        &mut Cursor::new(bytes),
                    )
                    .unwrap();
            }
            w.commit().await.unwrap()
        });
        let iface = api::builtins::find("hidream-o1")
            .expect("hidream-o1 builtin")
            .interface_value();
        let req = QuantizeRequest {
            lane: "int8".into(),
            package: "_/hidream-o1".into(),
            release: "0.13.2".into(),
            recipe: String::new(),
        };
        validate_request(Some(&iface), &req).expect("hidream-o1 int8 must validate");
        let mut sink = Vec::new();
        let out = execute(
            "req-hidream-int8",
            &req,
            Some(&iface),
            &minimal_ckpt.id().id(),
            Some(&store_dir),
            Some(&store_dir),
            None,
            0,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .expect("hidream-o1 int8.convrot quantize must succeed");
        assert_eq!(out.recipe_name, "int8");
        assert_eq!(out.encoded_keys, 1);

        let quantized = rt
            .block_on(client.open(
                &out.tree_id,
                &Open {
                    gpus: Some(vec![]),
                    local_files_only: true,
                    lazy: true,
                    ..Open::default()
                },
            ))
            .unwrap();
        let q_proj = quantized
            .component("model")
            .unwrap()
            .tensors()
            .iter()
            .find(|t| t.key == "model.language_model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert!(
            matches!(&q_proj.body, Body::Encoded { encoding, .. } if encoding.scheme == "int8.convrot"),
            "HiDream-O1 q_proj must encode as int8.convrot"
        );
    }

    #[test]
    fn ggml_block256_default_q4_k_excludes_linear_attn_out_proj_and_ssm_out() {
        let tmp = tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        std::fs::create_dir_all(&store_dir).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let client = Client::new(Config {
            cache_dir: store_dir.clone(),
            ..Config::from_env()
        })
        .unwrap();

        let ckpt = rt.block_on(async {
            let mut w = client.writer(WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("transformers", "4.56.1", "Qwen3_5ForConditionalGeneration"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                for (key, seed) in [
                    ("model.language_model.layers.0.self_attn.q_proj.weight", 1),
                    (
                        "model.language_model.layers.0.linear_attn.out_proj.weight",
                        2,
                    ),
                    ("model.language_model.layers.0.ssm_out.weight", 3),
                ] {
                    let bytes = synthetic_bf16_bytes(16, 256, seed);
                    model
                        .put(key, Dtype::BF16, &[16, 256], &mut Cursor::new(bytes))
                        .unwrap();
                }
            }
            w.commit().await.unwrap()
        });

        let iface = json!({
            "recipes": [{
                "name": "pure_q4_k",
                "lane": "q4_k",
                "model": { "class": "VisionLM", "component_use": { "ask": ["model"] } },
                "plan": {
                    "kind": "quantization",
                    "components": ["model"],
                    "encoding": "ggml.q4_k",
                    "include": ["model.model.language_model.layers.*.weight"],
                    "output_precision": "preserve"
                }
            }]
        });
        let req = QuantizeRequest {
            lane: "q4_k".into(),
            package: "_/qwen3.5".into(),
            release: "0.13.1".into(),
            recipe: String::new(),
        };
        let mut sink = Vec::new();
        let out = execute(
            "req-q4k-block256",
            &req,
            Some(&iface),
            &ckpt.id().id(),
            Some(&store_dir),
            Some(&store_dir),
            None,
            0,
            Arc::new(AtomicBool::new(false)),
            &mut sink,
        )
        .expect("block-256 ggml.q4_k quantize must succeed");
        assert_eq!(out.encoded_keys, 1);

        let quantized = rt
            .block_on(client.open(
                &out.tree_id,
                &Open {
                    gpus: Some(vec![]),
                    local_files_only: true,
                    lazy: true,
                    ..Open::default()
                },
            ))
            .unwrap();
        let model = quantized.component("model").unwrap();
        let scheme_of = |key: &str| -> Option<String> {
            let t = model.tensors().iter().find(|t| t.key == key).unwrap();
            match &t.body {
                Body::Data(_) => None,
                Body::Encoded { encoding, .. } => Some(encoding.scheme.clone()),
            }
        };
        assert_eq!(
            scheme_of("model.language_model.layers.0.self_attn.q_proj.weight").as_deref(),
            Some("ggml.q4_k")
        );
        assert_eq!(
            scheme_of("model.language_model.layers.0.linear_attn.out_proj.weight"),
            None,
            "block-256 ggml.q4_k must keep linear_attn.out_proj.weight plain BF16"
        );
        assert_eq!(
            scheme_of("model.language_model.layers.0.ssm_out.weight"),
            None,
            "block-256 ggml.q4_k must keep ssm_out.weight plain BF16"
        );
    }
}
