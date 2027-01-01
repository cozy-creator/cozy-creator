//! Native Rust `quantize` entrypoint execution for `cozy model quantize` over
//! `tensorfs::Writer::quantize` (zero Python).
//!
//! Reads the package's declarative `recipes` from `Start.package_interface`
//! (`cozy.package.interface/1`), matches the recipe for the requested `lane` (and optional
//! `recipe` name) against the source checkpoint's components and tensor keys, runs TensorFS's
//! pure-Rust quantizer (Strassen `int8.convrot`, `fp8.rowwise`, `nvfp4`, `w4a8.convrot` for
//! DiT/UNet components; native `ggml.q8_0`, `ggml.q4_k`, `ggml.q5_k`, `ggml.q6_k` via
//! `ggml-ref/1` for LLMs, VLMs, text encoders, and prompt expanders), writes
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
use tensorfs::format::{Provenance, Value as TfsValue};
use tensorfs::{Checkpoint, Client, Component, Config, Kind, Open};
use tensorfs_tools::quantize::{SchemeSpec, SelectionOptions, select_tensors_with_policy};
use tensorfs_tools::{ConversionControl, Quantization, QuantizeTensor, WriterOptions, open_writer};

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

/// LLM-only recipe model classes that must always use native `ggml.*`
/// encodings (`ggml.q8_0` / `ggml.q4_k`), never Strassen `int8.convrot`, `fp8.rowwise`, `nvfp4`,
/// or `w4a8.convrot`.
fn is_llm_model_class(class: &str) -> bool {
    matches!(
        class,
        "VisionLM" | "Captioner" | "Upsampler" | "H3ImagePE" | "H3TextEncoder"
    )
}

fn is_llm_arch_tag(tag: &str) -> bool {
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
            | "Qwen4ExpForCausalLM"
            | "Qwen4ExpForConditionalGeneration"
            | "Qwen4ExpModel"
            | "Qwen4ForCausalLM"
            | "Qwen4ForConditionalGeneration"
            | "Qwen4Model"
            | "Qwen4MoeForConditionalGeneration"
            | "Qwen4MoeForCausalLM"
            | "Qwen4MoeModel"
            | "qwen4"
            | "qwen4exp"
            | "qwen4_moe"
            | "qwen4moe"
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

/// Whether `comp` is an LLM/VLM/text-encoder component (as opposed to a native
/// Strassen DiT, UNet, VAE, CLIP, HiDream-O1, or Hunyuan-Image-3 component).
fn is_llm_component(comp: &Component) -> bool {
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
    if is_llm_arch_tag(&cls.name) {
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
                .any(is_llm_arch_tag)
        })
    {
        return true;
    }
    if cfg
        .get("model_type")
        .and_then(JsonValue::as_str)
        .is_some_and(is_llm_arch_tag)
    {
        return true;
    }
    cfg.get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(JsonValue::as_str)
        .is_some_and(is_llm_arch_tag)
}

#[derive(Clone, Debug, Deserialize)]
struct RecipeEntry {
    #[serde(default)]
    name: String,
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

fn check_llm_recipe_policy(
    entry: &RecipeEntry,
    default_scheme: &SchemeSpec,
    overrides: &[SchemeSpec],
) -> Result<(), String> {
    if !is_llm_model_class(&entry.model.class) {
        return Ok(());
    }
    if !default_scheme.is_ggml() {
        return Err(format!(
            "recipe {:?} targets LLM model class {:?} with non-ggml encoding {:?}; use ggml.q8_0 or ggml.q4_k",
            entry.name, entry.model.class, default_scheme.encoding.scheme
        ));
    }
    for ov in overrides {
        if !ov.is_ggml() {
            return Err(format!(
                "recipe {:?} targets LLM model class {:?} with non-ggml override encoding {:?}; use ggml.q8_0 or ggml.q4_k",
                entry.name, entry.model.class, ov.encoding.scheme
            ));
        }
    }
    Ok(())
}

/// A source-independent plan validated before either store is opened.
struct NativeRecipe {
    entry: RecipeEntry,
    plan: QuantizationPlan,
    default_scheme: SchemeSpec,
    overrides: Vec<SchemeSpec>,
}

fn native_recipe(entry: RecipeEntry) -> Result<NativeRecipe, String> {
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
    let parse = |encoding: &str| {
        SchemeSpec::parse(encoding).map_err(|e| format!("recipe {:?}: {e}", entry.name))
    };
    let default_scheme = parse(&plan.encoding)?;
    let overrides = plan
        .encodings
        .iter()
        .map(|ov| parse(&ov.encoding))
        .collect::<Result<Vec<_>, _>>()?;
    check_llm_recipe_policy(&entry, &default_scheme, &overrides)?;
    // For "preserve" the source dtype is immaterial to validation. Selection
    // resolves the actual output dtype against each tensor in the checkpoint.
    tensorfs_tools::quantize::resolve_output_dtype(
        &tensorfs::format::Dtype::F32,
        &plan.output_precision,
    )
    .map_err(|e| format!("recipe {:?}: {e}", entry.name))?;
    Ok(NativeRecipe {
        entry,
        plan,
        default_scheme,
        overrides,
    })
}

fn compatible_recipes(
    package_interface: Option<&JsonValue>,
    req: &QuantizeRequest,
) -> Result<Vec<NativeRecipe>, String> {
    let Some(doc) = package_interface else {
        return Err("quantize requires Start.package_interface with declared recipes".into());
    };
    let Some(raw) = doc.get("recipes").and_then(JsonValue::as_array) else {
        return Err("package interface declares no `recipes`".into());
    };
    let mut supported = Vec::new();
    let mut errors = Vec::new();
    // Several checkpoint families may share a lane. One invalid sibling must
    // neither hide a supported candidate nor qualify an unsupported pinned recipe.
    for value in raw {
        if value.get("lane").and_then(JsonValue::as_str) != Some(req.lane.as_str())
            || (!req.recipe.is_empty()
                && value.get("name").and_then(JsonValue::as_str) != Some(req.recipe.as_str()))
        {
            continue;
        }
        match serde_json::from_value::<RecipeEntry>(value.clone())
            .map_err(|e| format!("invalid recipe in package_interface: {e}"))
            .and_then(native_recipe)
        {
            Ok(recipe) => supported.push(recipe),
            Err(detail) => errors.push(detail),
        }
    }
    if !supported.is_empty() {
        return Ok(supported);
    }
    if !errors.is_empty() {
        return Err(errors.join(" / "));
    }
    Err(format!(
        "package declares no quantization recipe for lane {:?}{}",
        req.lane,
        if req.recipe.is_empty() {
            String::new()
        } else {
            format!(" (recipe {:?})", req.recipe)
        }
    ))
}

/// Validate at least one native recipe before dispatch. Source-dependent
/// checks and ranking still take place after the checkpoint header resolves.
pub fn validate_request(
    package_interface: Option<&JsonValue>,
    req: &QuantizeRequest,
) -> Result<(), String> {
    compatible_recipes(package_interface, req).map(|_| ())
}

#[cfg(test)]
pub(crate) use tensorfs_tools::quantize::glob_match;

struct SelectedRecipe {
    entry: RecipeEntry,
    tensors: Vec<QuantizeTensor>,
    covered_components: usize,
    planned_components: usize,
}

fn select_for_recipe(
    source: &Checkpoint,
    candidate: NativeRecipe,
) -> Result<Option<SelectedRecipe>, String> {
    let NativeRecipe {
        entry,
        plan,
        default_scheme,
        overrides,
    } = candidate;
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
    let overrides: Vec<_> = plan
        .encodings
        .iter()
        .zip(overrides)
        .map(|(ov, scheme)| (ov.pattern.as_str(), scheme))
        .collect();
    let components: Vec<&str> = plan.components.iter().map(String::as_str).collect();
    let includes: Vec<&str> = plan.include.iter().map(String::as_str).collect();
    let excludes: Vec<&str> = plan.exclude.iter().map(String::as_str).collect();

    let selected = select_tensors_with_policy(
        source,
        &SelectionOptions {
            default_scheme: &default_scheme,
            overrides: &overrides,
            components: &components,
            includes: &includes,
            excludes: &excludes,
            output_precision: &plan.output_precision,
            strict_includes: false,
            always_apply_scheme_default_excludes: true,
            require_all_components: false,
        },
        |comp, tensor, scheme| {
            let comp_is_llm =
                entry.model.class != "HiDreamO1" && is_llm_component(comp);
            if comp_is_llm && !scheme.is_ggml() {
                return tensorfs::failure::fail(
                    Kind::Invalid,
                    format!(
                        "recipe {:?} would encode LLM component {:?} ({}) tensor {:?} with non-ggml scheme {:?}; use ggml.q8_0 or ggml.q4_k",
                        entry.name,
                        comp.name(),
                        comp.cls().name,
                        tensor.key,
                        scheme.encoding.scheme
                    ),
                );
            }
            Ok(())
        },
    )
    .map_err(|e| e.detail)?;

    if let Some(missed) = plan.components.iter().find(|c| !selected.named_components.contains(*c)) {
        let component = source.components().iter().find(|c| c.name() == missed);
        let first = component.and_then(|c| c.tensors().first()).map_or("", |t| t.key.as_str());
        return Err(format!(
            "recipe {:?} names no tensor of {missed:?}, so it would leave it as it is (its tensors have names like {first:?})",
            entry.name
        ));
    }
    if selected.tensors.is_empty() {
        return Ok(None);
    }
    let planned_components = if plan.components.is_empty() {
        source.components().len()
    } else {
        plan.components.len()
    };
    Ok(Some(SelectedRecipe {
        entry,
        tensors: selected.tensors,
        covered_components: selected.covered_components.len(),
        planned_components,
    }))
}

fn pick_recipe(
    source: &Checkpoint,
    candidates: Vec<NativeRecipe>,
    req: &QuantizeRequest,
) -> Result<SelectedRecipe, String> {
    let mut matched = Vec::new();
    let mut last_err: Option<String> = None;
    for candidate in candidates {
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
    let candidates = compatible_recipes(package_interface, req)?;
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

    let selected = pick_recipe(&source, candidates, req)?;
    let total_tensors = selected.tensors.len() as u64;
    let recipe_name = selected.entry.name.clone();

    let mut tfs_writer = open_writer(
        &output_client,
        WriterOptions {
            base: Some(&source),
            ..WriterOptions::default()
        },
    )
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
    fn preflight_rejects_unsupported_plans_before_opening_stores() {
        let req = QuantizeRequest::from_payload(&json!({"lane":"int8"})).unwrap();
        let tmp = tempdir().unwrap();
        let blocked = tmp.path().join("regular-file");
        std::fs::write(&blocked, b"not a store").unwrap();
        let valid = json!({"kind":"quantization", "encoding":"int8.convrot"});
        for (plan, calibration, expected) in [
            (valid.clone(), json!("calibration"), "calibration"),
            (
                json!({"kind":"selection","encoding":"int8.convrot"}),
                JsonValue::Null,
                "kind",
            ),
            (
                json!({"kind":"derivation","encoding":"int8.convrot"}),
                JsonValue::Null,
                "kind",
            ),
            (
                json!({"kind":"quantization","encoding":"unknown"}),
                JsonValue::Null,
                "unknown",
            ),
            (
                json!({"kind":"quantization","encoding":"int8.convrot","encodings":[{"pattern":"*", "encoding":"typo"}]}),
                JsonValue::Null,
                "typo",
            ),
            (
                json!({"kind":"quantization","encoding":"int8.convrot","output_precision":"garbage"}),
                JsonValue::Null,
                "output_precision",
            ),
            (
                json!({"kind":"quantization","encoding":true}),
                JsonValue::Null,
                "invalid plan",
            ),
        ] {
            let iface = json!({"recipes":[{"lane":"int8","name":"bad","calibrate":calibration,"plan":plan}]});
            let refusal =
                validate_request(Some(&iface), &req).expect_err("must refuse before dispatch");
            assert!(refusal.contains(expected), "{refusal}");
            let direct = execute(
                "test",
                &req,
                Some(&iface),
                "local/unavailable",
                Some(&blocked),
                None,
                None,
                0,
                Arc::new(AtomicBool::new(false)),
                &mut Vec::new(),
            )
            .unwrap_err();
            assert_eq!(direct, refusal);
        }
    }

    #[test]
    fn preflight_keeps_a_compatible_candidate_and_honors_explicit_names() {
        let valid = json!({"name":"supported", "lane":"int8", "plan":{
            "kind":"quantization","encoding":"int8.convrot","output_precision":"preserve",
            "encodings":[{"pattern":"te.*","encoding":"ggml.q8_0"}]
        }});
        let invalid = json!({"name":"unsupported","lane":"int8","plan":{"kind":"selection"}});
        let malformed = json!({"name":"broken","lane":"int8","calibrate":{}});
        let mut req = QuantizeRequest::from_payload(&json!({"lane":"int8"})).unwrap();
        for entries in [
            json!([invalid, malformed, valid]),
            json!([valid, invalid, malformed]),
        ] {
            let iface = json!({"recipes":entries});
            req.recipe.clear();
            validate_request(Some(&iface), &req).unwrap();
            req.recipe = "supported".into();
            validate_request(Some(&iface), &req).unwrap();
            req.recipe = "unsupported".into();
            assert!(
                validate_request(Some(&iface), &req)
                    .unwrap_err()
                    .contains("kind")
            );
            req.recipe = "absent".into();
            assert!(
                validate_request(Some(&iface), &req)
                    .unwrap_err()
                    .contains("absent")
            );
        }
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
            let mut w = open_writer(&client, WriterOptions::default()).unwrap();
            {
                let mut tr = w
                    .component(
                        "transformer",
                        ClassRef::new("diffusers", "0.37.0", "Flux2Transformer2DModel"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                tr.set_arch("cozy.test/1").unwrap();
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
                te.set_arch("cozy.test/1").unwrap();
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
                vae.set_arch("cozy.test/1").unwrap();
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

            // Supply an external/renamed package interface without a built-in runtime registration
            // containing both `dev_int8` and `klein_int8` quantization recipes.
            let package_interface = tmp.path().join("flux_quant.json");
            let mut manifest = cozy_model_catalog::models::p_h3_image::SPEC.to_package_manifest_json();
            manifest["package"] = json!("acme/flux-quant-fixture");
            manifest["family"] = json!("flux-quant-fixture");
            manifest["recipes"] = json!([
                {
                    "name": "dev_int8",
                    "lane": "int8",
                    "export": "INT8",
                    "model": {
                        "class": "Flux2",
                        "component_use": { "generate": ["transformer", "text_encoder", "vae"] }
                    },
                    "plan": {
                        "kind": "quantization",
                        "encoding": "int8.convrot",
                        "components": ["transformer", "text_encoder"],
                        "include": [
                            "transformer.*blocks.*.attn.to_*.weight",
                            "transformer.*blocks.*.attn.add_*_proj.weight",
                            "transformer.*blocks.*.ff*.linear_*.weight",
                            "text_encoder.language_model.model.layers.*_proj.weight",
                            "text_encoder.language_model.lm_head.weight"
                        ],
                        "encodings": [{ "pattern": "text_encoder.*", "encoding": "ggml.q8_0" }],
                        "output_precision": "preserve"
                    }
                },
                {
                    "name": "klein_int8",
                    "lane": "int8",
                    "export": "INT8",
                    "model": {
                        "class": "Flux2",
                        "component_use": { "generate": ["transformer", "text_encoder", "vae"] }
                    },
                    "plan": {
                        "kind": "quantization",
                        "encoding": "int8.convrot",
                        "components": ["transformer", "text_encoder"],
                        "include": [
                            "transformer.*blocks.*.attn.to_*.weight",
                            "transformer.*blocks.*.attn.add_*_proj.weight",
                            "transformer.*blocks.*.ff*.linear_*.weight",
                            "text_encoder.model.layers.*_proj.weight"
                        ],
                        "encodings": [{ "pattern": "text_encoder.*", "encoding": "ggml.q8_0" }],
                        "output_precision": "preserve"
                    }
                }
            ]);
            std::fs::write(&package_interface, serde_json::to_vec(&manifest).unwrap()).unwrap();
            write_frame(
                &mut engine_stream,
                &Command::Start(Start {
                    devices: String::new(),
                    application: "flux_quant_fixture:app".into(),
                    package_interface,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: None,
                    external_vram_cap_bytes: None,
                    shared: false,
                    display_limit: vec![],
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
                    models: vec![Binding::default()],
                    attention_pin: String::new(),
                    store_leases: Vec::new(),
                })),
            )
            .unwrap();
            let load: JsonValue = loop {
                let f: JsonValue = serde_json::from_slice(&read_frame(&mut engine_stream).unwrap().unwrap()).unwrap();
                if f.get("event").and_then(JsonValue::as_str) == Some("residency_report") { continue; }
                break f;
            };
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
                        "package": "acme/flux-quant-fixture",
                        "release": "0.13.2",
                        "recipe": ""
                    })),
                    attention_kernel: String::new(),
                    bits: 0,
                    input_metadata: BTreeMap::new(),
                    project_scope: None,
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
                    strengths: BTreeMap::new(),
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
                    project_scope: None,
                    attempt_id: None,
                    scope_id: None,
                    worker_incarnation: 0,
                    gpus: Vec::new(),
                    group_generation: 0,
                    vram_budget: None,
                    host_ram_credit_bytes: None,
                    nccl_bootstrap: None,
                    store_leases: Vec::new(),
                    resume_checkpoint: false,
                })),
            )
            .unwrap();

            let mut published_tree: Option<String> = None;
            let invoke_reply = loop {
                let raw = read_frame(&mut engine_stream).unwrap().unwrap();
                let frame: JsonValue = serde_json::from_slice(&raw).unwrap();
                match frame.get("event").and_then(JsonValue::as_str) {
                    Some("progress" | "residency_report") => continue,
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
            assert_eq!(pmap.get("package").and_then(TfsValue::as_str), Some("acme/flux-quant-fixture"));
            assert_eq!(pmap.get("release").and_then(TfsValue::as_str), Some("0.13.2"));
            assert_eq!(
                pmap.get("source").and_then(TfsValue::as_str),
                Some(source_header_id.as_str())
            );
        }
    }

    /// `files` (a config, or `[16, 256]` BF16 tensors by name) as an import stores them in `store`: its header.
    fn imported(dir: &Path, store: &Path, files: &[(&str, JsonValue)]) -> tensorfs::format::ObjectRef {
        for (path, holds) in files {
            let path = dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let Some(keys) = holds.as_array() else {
                std::fs::write(path, holds.to_string()).unwrap();
                continue;
            };
            let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
            for (i, key) in keys.iter().enumerate() {
                let begin = data.len();
                data.extend(synthetic_bf16_bytes(16, 256, i));
                head.insert(
                    key.as_str().unwrap().into(),
                    json!({"dtype": "BF16", "shape": [16, 256], "data_offsets": [begin, data.len()]}),
                );
            }
            let head = JsonValue::from(head).to_string();
            std::fs::write(path, [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &data].concat()).unwrap();
        }
        let store = tensorfs::store::Store::shared(store).unwrap();
        let request = tensorfs_tools::import::Request {
            sources: &[dir.display().to_string()],
            converter: None,
            source_variant: None,
            trained_on: None,
            to_run: None,
            archs: &Default::default(),
            access: &Default::default(),
            tmp: &store.root().join("tmp"),
            progress: &|_, _, _| {},
            stop: None,
        };
        tensorfs_tools::import::into_store(&store, &request, None).unwrap().0
    }

    /// Runs the recipe of `iface` for `lane` on `source`: each component's tensors by name, with their encodings.
    fn quantized(store: &Path, source: &str, iface: &JsonValue, lane: &str) -> Result<BTreeMap<String, Option<String>>, String> {
        let req = QuantizeRequest { lane: lane.into(), package: "_/any".into(), release: "0.30.0".into(), recipe: String::new() };
        validate_request(Some(iface), &req)?;
        let stop = Arc::new(AtomicBool::new(false));
        let out = execute("req", &req, Some(iface), source, Some(store), Some(store), None, 0, stop, &mut Vec::<u8>::new())?;
        let client = Client::new(Config { cache_dir: store.to_path_buf(), ..Config::from_env() }).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let open = Open { gpus: Some(vec![]), local_files_only: true, lazy: true, ..Open::default() };
        let checkpoint = rt.block_on(client.open(&out.tree_id, &open)).unwrap();
        Ok((checkpoint.components().iter())
            .flat_map(|c| c.tensors().iter().map(move |t| (format!("{}.{}", c.name(), t.key), t)))
            .map(|(name, t)| match &t.body {
                Body::Data(_) => (name, None),
                Body::Encoded { encoding, .. } => (name, Some(encoding.scheme.clone())),
            })
            .collect())
    }

    /// The recipes name a language model's tensors as an import stores them, whatever its source calls them.
    #[test]
    fn recipes_quantize_an_imported_language_model_but_for_its_vision_and_expert_gates() {
        let tmp = tempdir().unwrap();
        let (source, store) = (tmp.path().join("source"), tmp.path().join("store"));
        let layer = "model.language_model.layers.0";
        // Its name at Hugging Face, as it is stored, and its encoding as q8_0 and q4_k.
        let tensors = [
            (format!("{layer}.linear_attn.in_proj_qkv"), "blk.0.attn_qkv", Some("ggml.q8_0"), Some("ggml.q8_0")),
            (format!("{layer}.linear_attn.in_proj_z"), "blk.0.attn_gate", Some("ggml.q8_0"), Some("ggml.q8_0")),
            (format!("{layer}.linear_attn.out_proj"), "blk.0.ssm_out", Some("ggml.q8_0"), Some("ggml.q8_0")),
            (format!("{layer}.self_attn.q_proj"), "blk.0.attn_q", Some("ggml.q8_0"), Some("ggml.q8_0")),
            (format!("{layer}.mlp.experts.0.gate_proj"), "layers.0.mlp.experts.0.gate_proj", Some("ggml.q8_0"), Some("ggml.q4_k")),
            (format!("{layer}.mlp.shared_expert.up_proj"), "blk.0.ffn_up_shexp", Some("ggml.q8_0"), Some("ggml.q4_k")),
            (format!("{layer}.mlp.gate"), "blk.0.ffn_gate_inp", None, None),
            (format!("{layer}.mlp.shared_expert_gate"), "blk.0.ffn_gate_inp_shexp", None, None),
            ("mtp.layers.0.self_attn.q_proj".into(), "mtp.attn_q", Some("ggml.q8_0"), Some("ggml.q8_0")),
            ("mtp.layers.0.mlp.up_proj".into(), "mtp.ffn_up", Some("ggml.q8_0"), Some("ggml.q4_k")),
            ("model.language_model.embed_tokens".into(), "token_embd", None, None),
            ("model.visual.blocks.0.attn.qkv".into(), "v.blk.0.attn_qkv", None, None),
            ("model.visual.merger.linear_fc1".into(), "mm.fc1", None, None),
        ];
        let id = imported(&source, &store, &[
            ("config.json", json!({"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe"})),
            ("model.safetensors", tensors.iter().map(|t| format!("{}.weight", t.0)).collect()),
        ]).id();
        let iface = api::builtins::find("qwen3").unwrap().interface_value();
        for (lane, q4) in [("q8_0", false), ("q4_k", true)] {
            let want: BTreeMap<String, Option<String>> = (tensors.iter())
                .map(|t| (format!("model.{}.weight", t.1), if q4 { t.3 } else { t.2 }.map(str::to_owned)))
                .collect();
            assert_eq!(quantized(&store, &id, &iface, lane).unwrap(), want, "{lane}");
        }
    }

    #[test]
    fn a_pipelines_recipe_quantizes_its_text_encoder_or_says_that_it_would_not() {
        let tmp = tempdir().unwrap();
        let (source, store) = (tmp.path().join("source"), tmp.path().join("store"));
        let id = imported(&source, &store, &[
            ("model_index.json", json!({
                "_class_name": "ToyPipeline",
                "transformer": ["diffusers", "ToyTransformer"],
                "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
            })),
            ("transformer/config.json", json!({"_class_name": "ToyTransformer"})),
            ("transformer/diffusion_pytorch_model.safetensors", json!(["transformer_blocks.0.attn.to_q.weight"])),
            ("text_encoder/config.json", json!({"architectures": ["Qwen3VLForConditionalGeneration"], "model_type": "qwen3_vl"})),
            ("text_encoder/model.safetensors", json!([
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.layers.0.self_attn.o_proj.weight",
                "model.language_model.layers.0.self_attn.q_norm.weight",
                "model.language_model.layers.0.self_attn.k_norm.weight",
                "model.language_model.layers.0.mlp.down_proj.weight",
                "model.language_model.embed_tokens.weight",
                "model.visual.blocks.0.attn.qkv.weight",
            ])),
        ]).id();
        let mut iface = api::builtins::find("qwen-image-2").unwrap().interface_value();
        let want = [
            ("text_encoder.blk.0.attn_k_norm.weight", None),
            ("text_encoder.blk.0.attn_output.weight", Some("ggml.q8_0")),
            ("text_encoder.blk.0.attn_q.weight", Some("ggml.q8_0")),
            ("text_encoder.blk.0.attn_q_norm.weight", None),
            ("text_encoder.blk.0.ffn_down.weight", Some("ggml.q8_0")),
            ("text_encoder.token_embd.weight", None),
            ("text_encoder.v.blk.0.attn_qkv.weight", None),
            ("transformer.transformer_blocks.0.attn.to_q.weight", Some("int8.convrot")),
        ];
        let want = want.map(|(name, scheme)| (name.to_owned(), scheme.map(str::to_owned)));
        assert_eq!(quantized(&store, &id, &iface, "int8").unwrap(), BTreeMap::from(want));

        for recipe in iface["recipes"].as_array_mut().unwrap() {
            recipe["plan"]["include"] =
                json!(["transformer.*.attn.to_[qkv].weight", "text_encoder.model.language_model.layers.*_proj.weight"]);
        }
        let refused = quantized(&store, &id, &iface, "int8").unwrap_err();
        assert!(refused.contains(r#"names no tensor of "text_encoder""#), "{refused}");
    }

    #[test]
    fn a_whole_model_its_import_didnt_recognize_says_so_when_it_loads() {
        let tmp = tempdir().unwrap();
        let root = tmp.path().join("store");
        let header = imported(&tmp.path().join("source"), &root, &[
            ("config.json", json!({"architectures": ["ToyForCausalLM"], "model_type": "toy"})),
            ("model.safetensors", json!(["model.embed_tokens.weight"])),
        ]);
        let checkpoint = tensorfs::store::Store::shared(&root).unwrap().checkpoint(&header).unwrap();
        for app in [true, false] {
            let refused = crate::plugin_host::resolve_checkpoint_for_binding(&checkpoint, app, &[]).err().unwrap().to_string();
            assert!(refused.contains("its model wasn't recognized when it was imported"), "{refused}");
        }
    }

    #[test]
    fn refuses_non_ggml_recipe_on_llm_models_and_components() {
        // 1. LLM model class with legacy int8.convrot / nvfp4 / w4a8.convrot /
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
            let mut w = open_writer(&client, WriterOptions::default()).unwrap();
            {
                let mut te = w
                    .component(
                        "text_encoder",
                        ClassRef::new("transformers", "4.56.1", "Qwen3ForCausalLM"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                te.set_arch("cozy.test/1").unwrap();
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
        let candidates = compatible_recipes(Some(&mixed_legacy_iface), &req).unwrap();
        let err = pick_recipe(&ckpt, candidates, &req)
            .err()
            .expect("non-ggml encoding on an LLM text_encoder must be refused");
        assert!(
            err.contains("LLM component") && err.contains("ggml.q8_0"),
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
        //    (`model.x_embedder.proj1.weight`, etc.) must not be treated as an LLM component.
        let hidream_ckpt = rt.block_on(async {
            let mut w = open_writer(&client, WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("transformers", "5.17.0", "Qwen3VLForConditionalGeneration"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                model.set_arch("cozy.test/1").unwrap();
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
            !is_llm_component(hidream_ckpt.component("model").unwrap()),
            "HiDream-O1 component carrying diffusion keys must not be classified as an LLM"
        );

        // 2. Minimal synthetic checkpoint without diffusion keys still succeeds via
        //    `hidream-o1`'s builtin `HiDreamO1` recipe class exemption.
        let minimal_ckpt = rt.block_on(async {
            let mut w = open_writer(&client, WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("transformers", "5.17.0", "Qwen3VLForConditionalGeneration"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                model.set_arch("cozy.test/1").unwrap();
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
        let iface = json!({
            "format": "cozy.package/1",
            "package": "acme/hidream-fixture",
            "release": "0.13.2",
            "family": "hidream-o1",
            "functions": [],
            "recipes": [{
                "name": "int8",
                "lane": "int8",
                "model": {
                    "class": "HiDreamO1",
                    "component_use": { "generate": ["model"] }
                },
                "plan": {
                    "kind": "quantization",
                    "encoding": "int8.convrot",
                    "components": ["model"],
                    "include": ["model.language_model.layers.*.self_attn.[qkvo]_proj.weight"],
                    "exclude": [],
                    "output_precision": "preserve"
                }
            }]
        });
        let req = QuantizeRequest {
            lane: "int8".into(),
            package: "acme/hidream-fixture".into(),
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
            let mut w = open_writer(&client, WriterOptions::default()).unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("transformers", "4.56.1", "Qwen3_5ForConditionalGeneration"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                model.set_arch("cozy.test/1").unwrap();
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

    #[test]
    fn qwen4_and_qwen3_5_recipes_quantize_packed_moe_and_protect_sensitive_weights() {
        // cr-672 [P1-4]: Verify `is_llm_arch_tag` covers Qwen4, `_/qwen4` exposes canonical
        // `_/qwen3.5`'s `q8_0`/`q4_k` recipes, and that these quantize rank-3 packed MoE experts and
        // leave `hc_*`, `indexer.*`, `ple_*`, `per_layer_token_embd`, `ssm_beta`/`ssm_alpha`/`ssm_ba`,
        // `token_embd`, `output`/`lm_head` and the draft head plain.
        for tag in [
            "qwen4",
            "qwen4exp",
            "qwen4_moe",
            "qwen4moe",
            "Qwen4ExpForCausalLM",
            "Qwen4ExpModel",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
            "Qwen4MoeModel",
        ] {
            assert!(is_llm_arch_tag(tag), "{tag} must be recognized as an LLM arch tag");
        }

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tmp = tempdir().unwrap();
        let store_dir = tmp.path().join("store");
        let client = Client::new(Config {
            cache_dir: store_dir.clone(),
            ..Config::from_env()
        })
        .unwrap();

        let ckpt = rt.block_on(async {
            let mut w = open_writer(
                &client,
                WriterOptions {
                    model_id: Some("local/qwen4-test"),
                    lane: Some("bf16"),
                    ..WriterOptions::default()
                },
            )
            .unwrap();
            {
                let mut model = w
                    .component(
                        "model",
                        ClassRef::new("cozy", "1", "Qwen4ExpForCausalLM"),
                        json!({"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4exp"})
                            .as_object()
                            .unwrap()
                            .clone(),
                        None,
                    )
                    .unwrap();
                model.set_arch("cozy.qwen4.lm/1").unwrap();
                // Rank-3 packed MoE experts `[E=4, out=8, in=256]`
                let moe_bytes = synthetic_bf16_bytes(4 * 8, 256, 7);
                for key in [
                    "blk.0.ffn_gate_exps.weight",
                    "blk.0.ffn_up_exps.weight",
                    "blk.0.ffn_down_exps.weight",
                    "mtp.ffn_gate_exps.weight",
                    "mtp.ffn_up_exps.weight",
                    "mtp.ffn_down_exps.weight",
                ] {
                    model
                        .put(key, Dtype::BF16, &[4, 8, 256], &mut Cursor::new(moe_bytes.clone()))
                        .unwrap();
                }
                // Rank-2 tensors: attention, GDN, shared expert, MTP, and sensitive protected weights
                for (seed, key) in [
                    (1usize, "blk.0.attn_qkv.weight"),
                    (2, "blk.0.ssm_out.weight"),
                    (3, "blk.0.ffn_gate_shexp.weight"),
                    (4, "blk.0.ffn_up_shexp.weight"),
                    (5, "blk.0.ffn_down_shexp.weight"),
                    (6, "blk.3.attn_q.weight"),
                    (7, "blk.3.attn_output.weight"),
                    (8, "mtp.attn_q.weight"),
                    (9, "mtp.ffn_up.weight"),
                    (10, "mtp.ffn_up_shexp.weight"),
                    // Sensitive protected keys:
                    (11, "token_embd.weight"),
                    (12, "output.weight"),
                    (13, "lm_head.weight"),
                    (14, "blk.0.ssm_beta.weight"),
                    (15, "blk.0.ssm_alpha.weight"),
                    (16, "blk.0.ssm_ba.weight"),
                    (17, "blk.0.hc_attn_down_inject.weight"),
                    (18, "blk.0.hc_ffn.up.weight"),
                    (19, "output_hc_down.weight"),
                    (20, "blk.3.indexer.q_proj.weight"),
                    (21, "blk.3.indexer.k_proj.weight"),
                    (22, "blk.1.ple_key.weight"),
                    (23, "blk.1.ple_value.weight"),
                    (24, "blk.1.ple.key.weight"),
                    (25, "per_layer_token_embd.weight"),
                    (26, "model.embed_tokens_per_layer.weight"),
                    (27, "blk.0.ffn_gate_inp.weight"),
                    (28, "blk.0.ffn_gate_inp_shexp.weight"),
                    (29, "v.blk.0.attn_qkv.weight"),
                    (30, "mm.fc1.weight"),
                ] {
                    let bytes = synthetic_bf16_bytes(8, 256, seed);
                    model
                        .put(key, Dtype::BF16, &[8, 256], &mut Cursor::new(bytes))
                        .unwrap();
                }
            }
            w.commit().await.unwrap()
        });

        for pkg in ["qwen4", "qwen3.5", "qwen3"] {
            // Qwen3's recipes quantize the draft head too.
            let head = |scheme: &'static str| (pkg == "qwen3").then_some(scheme);
            let iface = api::builtins::find(pkg).unwrap().interface_value();
            for (lane, exp_moe) in [("q8_0", "ggml.q8_0"), ("q4_k", "ggml.q4_k")] {
                let req = QuantizeRequest {
                    lane: lane.into(),
                    package: format!("_/{pkg}"),
                    release: "0.1.0".into(),
                    recipe: String::new(),
                };
                let mut sink = Vec::new();
                let out = execute(
                    "req-qwen4",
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
                .unwrap_or_else(|e| panic!("{pkg} {lane} quantize failed: {e}"));
                let q = rt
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
                let model = q.component("model").unwrap();
                let scheme_of = |key: &str| -> Option<String> {
                    let t = model.tensors().iter().find(|t| t.key == key).unwrap();
                    match &t.body {
                        Body::Data(_) => None,
                        Body::Encoded { encoding, .. } => Some(encoding.scheme.clone()),
                    }
                };
                assert_eq!(scheme_of("blk.0.ffn_gate_exps.weight").as_deref(), Some(exp_moe), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.ffn_up_exps.weight").as_deref(), Some(exp_moe), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.ffn_down_exps.weight").as_deref(), Some(exp_moe), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.ffn_gate_shexp.weight").as_deref(), Some(exp_moe), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.ffn_up_shexp.weight").as_deref(), Some(exp_moe), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.ffn_down_shexp.weight").as_deref(), Some(exp_moe), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.attn_qkv.weight").as_deref(), Some("ggml.q8_0"), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.0.ssm_out.weight").as_deref(), Some("ggml.q8_0"), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.3.attn_q.weight").as_deref(), Some("ggml.q8_0"), "{pkg} {lane}");
                assert_eq!(scheme_of("blk.3.attn_output.weight").as_deref(), Some("ggml.q8_0"), "{pkg} {lane}");
                assert_eq!(scheme_of("mtp.attn_q.weight").as_deref(), head("ggml.q8_0"), "{pkg} {lane}");
                for ffn in ["ffn_up", "ffn_up_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                    assert_eq!(scheme_of(&format!("mtp.{ffn}.weight")).as_deref(), head(exp_moe), "{pkg} {lane} {ffn}");
                }
                for protected in [
                    "token_embd.weight",
                    "output.weight",
                    "lm_head.weight",
                    "blk.0.ssm_beta.weight",
                    "blk.0.ssm_alpha.weight",
                    "blk.0.ssm_ba.weight",
                    "blk.0.hc_attn_down_inject.weight",
                    "blk.0.hc_ffn.up.weight",
                    "output_hc_down.weight",
                    "blk.3.indexer.q_proj.weight",
                    "blk.3.indexer.k_proj.weight",
                    "blk.1.ple_key.weight",
                    "blk.1.ple_value.weight",
                    "blk.1.ple.key.weight",
                    "per_layer_token_embd.weight",
                    "model.embed_tokens_per_layer.weight",
                    "blk.0.ffn_gate_inp.weight",
                    "blk.0.ffn_gate_inp_shexp.weight",
                    "v.blk.0.attn_qkv.weight",
                    "mm.fc1.weight",
                ] {
                    assert_eq!(scheme_of(protected), None, "{pkg} {lane}: {protected} must stay plain");
                }
            }
        }
    }
}
