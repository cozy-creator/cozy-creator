//! PEFT LoRA adapter baking for `cozy-llama` (both LLM weights in [`crate::loader`] and
//! `libmtmd` vision projector weights in [`crate::mmproj`]).
//!
//! Merges low-rank PEFT adapters (`<module>.lora_A.weight` `[r, in]` and
//! `<module>.lora_B.weight` `[out, r]`, scaling `W' = W + (alpha / r) * (B @ A)` or
//! `alpha / sqrt(r)` under `use_rslora`) directly in FP32 during TensorFS -> GGUF
//! transcoding / tensor-fill. Combined with [`crate::gguf_cache`] and [`crate::mmproj`]'s
//! content-addressed disk caches, the merged weights are baked once and reused via `mmap`
//! on every subsequent reload with zero runtime LoRA overhead.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use serde::Deserialize;
use serde_json::Value;
use tensorfs::format::{Body, Component, Dtype, Tensor};
use tensorfs::sha256::{Sha256, hex as sha256_hex};
use tensorfs::store::{Checkpoint, component_weights_fingerprint};

/// Asset filename placed by Cozy's composed adapter view (`engine::adapter::compose`) on adapted
/// checkpoint components where base `<path>.weight`/`.bias` tensors were renamed to
/// `<path>.base_layer.weight`/`.bias` and factors were grafted as
/// `<path>.lora_{A,B}.<adapter>.weight`.
pub const COMPOSED_ADAPTER_GRAPH_ASSET: &str = "model_adapters.json";

/// Strip the composed PEFT `.base_layer` infix (`"<path>.base_layer.weight"` -> `"<path>.weight"`,
/// `"<path>.base_layer.bias"` -> `"<path>.bias"`).
pub fn strip_base_layer_alias_key(key: &str) -> Option<String> {
    if let Some(stem) = key.strip_suffix(".base_layer.weight") {
        return Some(format!("{stem}.weight"));
    }
    if let Some(stem) = key.strip_suffix(".base_layer.bias") {
        return Some(format!("{stem}.bias"));
    }
    None
}

/// Returns `true` when `key` is a grafted adapter factor tensor inside a Cozy composed adapter
/// view (`<path>.lora_A.<adapter>.weight`, `<path>.lora_B.<adapter>.weight`,
/// `<path>.lora_magnitude_vector.<adapter>.weight`, or `<path>.lokr_<role>.<adapter>.weight`).
pub fn is_composed_adapter_factor_key(key: &str) -> bool {
    let Some(without_weight) = key.strip_suffix(".weight") else {
        return false;
    };
    let Some((prefix, adapter)) = without_weight.rsplit_once('.') else {
        return false;
    };
    if adapter.is_empty() {
        return false;
    }
    [
        ".lora_A",
        ".lora_B",
        ".lora_magnitude_vector",
        ".lokr_w1",
        ".lokr_w2",
        ".lokr_w1_a",
        ".lokr_w1_b",
        ".lokr_w2_a",
        ".lokr_w2_b",
        ".lokr_rows",
    ]
    .iter()
    .any(|suffix| prefix.ends_with(suffix))
}

#[derive(Deserialize)]
struct ComposedAdapterGraph {
    format: String,
    #[serde(default)]
    layers: Vec<ComposedAdapterLayer>,
}

#[derive(Deserialize)]
struct ComposedAdapterLayer {
    component: String,
    target: String,
    adapter: String,
    rank: u64,
    alpha: f64,
    strength: f64,
    #[serde(default)]
    dora: bool,
    #[serde(default)]
    kron: Option<Value>,
}

use crate::engine::f16_to_f32;

/// Error produced while loading or baking a PEFT LoRA overlay.
#[derive(Debug)]
pub enum LoraError {
    /// Invalid or missing LoRA metadata / component / tensor structure.
    Metadata(String),
    /// Missing TensorFS object chunk.
    MissingObject(String),
    /// Shape mismatch between base tensor and LoRA factors.
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// Unsupported factor dtype.
    UnsupportedDtype { tensor: String, dtype: Dtype },
}

impl fmt::Display for LoraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metadata(msg) => write!(f, "LoRA metadata error: {msg}"),
            Self::MissingObject(msg) => write!(f, "LoRA missing object: {msg}"),
            Self::ShapeMismatch {
                tensor,
                expected,
                found,
            } => write!(
                f,
                "LoRA shape mismatch for `{tensor}`: base={expected:?}, factor={found:?}"
            ),
            Self::UnsupportedDtype { tensor, dtype } => {
                write!(f, "unsupported LoRA factor dtype {dtype} for `{tensor}`")
            }
        }
    }
}

impl std::error::Error for LoraError {}

/// Convenience result alias for [`LoraOverlay`] operations.
pub type Result<T> = std::result::Result<T, LoraError>;

/// One LoRA module factor pair (`lora_A` + `lora_B`) targeting a normalized module path.
#[derive(Clone, Debug)]
struct LoraModuleEntry {
    adapter_idx: usize,
    a_key: String,
    b_key: String,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
}

/// One or more TensorFS PEFT LoRA checkpoints baked on top of a base LLM + vision projector.
#[derive(Clone)]
pub struct LoraOverlay {
    adapters: Vec<(Checkpoint, String)>,
    modules: HashMap<String, Vec<LoraModuleEntry>>,
    weights_fingerprint: String,
    total_modules: usize,
}

impl fmt::Debug for LoraOverlay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoraOverlay")
            .field("adapters", &self.adapters.len())
            .field("total_modules", &self.total_modules)
            .field("weights_fingerprint", &self.weights_fingerprint)
            .finish()
    }
}

/// Normalize a HuggingFace / PEFT / TensorFS tensor or module key into a canonical module path
/// for matching LoRA factors against base weights.
///
/// Strips repeated `base_model.model.` / `model.` prefixes, trailing `.weight`, and composed
/// PEFT `.base_layer` infix so all of:
/// - `base_model.model.model.language_model.layers.0.self_attn.q_proj`
/// - `model.language_model.layers.0.self_attn.q_proj.weight`
/// - `model.language_model.layers.0.self_attn.q_proj.base_layer.weight`
/// normalize to `language_model.layers.0.self_attn.q_proj`.
pub fn normalize_lora_module_key(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(stripped) = s.strip_suffix(".weight") {
        s = stripped;
    }
    if let Some(stripped) = s.strip_suffix(".base_layer") {
        s = stripped;
    }
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    s.to_owned()
}

/// One role in a PEFT module. Alpha scales the pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraFactorKind {
    A,
    B,
    Alpha,
}

fn parse_peft_factor_key(key: &str) -> Option<(String, LoraFactorKind, Option<&str>)> {
    if let Some(stem) = key
        .strip_suffix(".alpha")
        .or_else(|| key.strip_suffix(".lora_alpha"))
    {
        return Some((normalize_lora_module_key(stem), LoraFactorKind::Alpha, None));
    }
    let without_weight = key.strip_suffix(".weight").unwrap_or(key);
    for (suffix, kind) in [
        (".lora_A", LoraFactorKind::A),
        (".lora_down", LoraFactorKind::A),
        (".lora_B", LoraFactorKind::B),
        (".lora_up", LoraFactorKind::B),
    ] {
        if let Some(stem) = without_weight.strip_suffix(suffix) {
            return Some((normalize_lora_module_key(stem), kind, None));
        }
        // Named PEFT adapter spelling: `<module>.lora_A.<adapter_name>.weight`.
        if let Some((prefix, adapter_name)) = without_weight.rsplit_once('.')
            && !adapter_name.is_empty()
            && let Some(stem) = prefix.strip_suffix(suffix)
        {
            return Some((normalize_lora_module_key(stem), kind, Some(adapter_name)));
        }
    }
    None
}

#[derive(Default)]
struct PeftFactors<'a> {
    a: Option<&'a Tensor>,
    b: Option<&'a Tensor>,
    alpha: Option<&'a Tensor>,
    adapter: Option<&'a str>,
}

/// One direct adapter checkpoint contributes at most one pair per normalized module.
/// Separate sources and explicit composed graphs can still stack their own pairs.
fn index_peft_factors(comp: &Component) -> Result<BTreeMap<String, PeftFactors<'_>>> {
    let mut modules = BTreeMap::<String, PeftFactors<'_>>::new();
    for tensor in &comp.tensors {
        let Some((name, kind, adapter)) = parse_peft_factor_key(&tensor.key) else {
            continue;
        };
        let factors = modules.entry(name).or_default();
        if kind != LoraFactorKind::Alpha {
            if let Some(first) = factors.a.or(factors.b) {
                if factors.adapter != adapter {
                    return Err(LoraError::Metadata(format!(
                        "LoRA factors `{}` and `{}` name different adapters in component {:?}",
                        first.key, tensor.key, comp.name
                    )));
                }
            } else {
                factors.adapter = adapter;
            }
        }
        let role = match kind {
            LoraFactorKind::A => &mut factors.a,
            LoraFactorKind::B => &mut factors.b,
            LoraFactorKind::Alpha => &mut factors.alpha,
        };
        if let Some(previous) = role.replace(tensor) {
            return Err(LoraError::Metadata(format!(
                "duplicate LoRA {kind:?} in component {:?}: `{}` and `{}`",
                comp.name, previous.key, tensor.key
            )));
        }
    }
    Ok(modules)
}

/// Read an optional JSON asset from `ck` (trying bare name and `<component>/<name>`).
fn read_adapter_config_json(ck: &Checkpoint, comp: &Component) -> Option<Value> {
    let qualified = format!("{}/adapter_config.json", comp.name);
    for candidate in ["adapter_config.json", qualified.as_str()] {
        if let Ok(bytes) = ck.asset(&comp.name, candidate)
            && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
        {
            return Some(val);
        }
    }
    None
}

fn resolve_component_lora_config(ck: &Checkpoint, comp: &Component) -> Result<(Option<f64>, bool)> {
    let alpha = |value: Option<&Value>| match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| {
            LoraError::Metadata(format!(
                "LoRA component {:?} requires a scalar numeric lora_alpha",
                comp.name
            ))
        }),
    };
    let cfg_alpha = alpha(comp.config.get("lora_alpha"))?;
    let cfg_rslora = comp.config.get("use_rslora").and_then(Value::as_bool);
    if cfg_alpha.is_some() && cfg_rslora.is_some() {
        return Ok((cfg_alpha, cfg_rslora.unwrap_or(false)));
    }
    if let Some(asset) = read_adapter_config_json(ck, comp) {
        let asset_alpha = match cfg_alpha {
            Some(a) => Some(a),
            None => alpha(asset.get("lora_alpha"))?,
        };
        let asset_rslora = cfg_rslora
            .or_else(|| asset.get("use_rslora").and_then(Value::as_bool))
            .unwrap_or(false);
        return Ok((asset_alpha, asset_rslora));
    }
    Ok((cfg_alpha, cfg_rslora.unwrap_or(false)))
}

fn wrap_lora_store_err(
    ck: &Checkpoint,
    comp: &str,
    key: &str,
    err: tensorfs::store::Error,
) -> LoraError {
    let ck_id = &ck.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    match err {
        tensorfs::store::Error::Absent(sha) => LoraError::MissingObject(format!(
            "missing LoRA chunk for component {comp:?}, tensor {key:?} in checkpoint {ck_short} (object {sha})"
        )),
        other => LoraError::Metadata(format!(
            "failed reading LoRA tensor {key:?} from component {comp:?} in checkpoint {ck_short}: {other}"
        )),
    }
}

fn decode_f32_bytes(dtype: &Dtype, raw: &[u8], tensor_name: &str) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(LoraError::Metadata(format!(
                    "F32 LoRA tensor `{tensor_name}` byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        Dtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(LoraError::Metadata(format!(
                    "BF16 LoRA tensor `{tensor_name}` byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect())
        }
        Dtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(LoraError::Metadata(format!(
                    "F16 LoRA tensor `{tensor_name}` byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(LoraError::UnsupportedDtype {
            tensor: tensor_name.to_owned(),
            dtype: other.clone(),
        }),
    }
}

fn read_scalar_f32(ck: &Checkpoint, comp: &str, tensor: &Tensor) -> Result<f32> {
    let key = &tensor.key;
    let invalid = || {
        LoraError::Metadata(format!(
            "LoRA alpha tensor `{key}` in component {comp:?} must have one element"
        ))
    };
    if tensor.shape.iter().any(|&dim| dim != 1) {
        return Err(invalid());
    }
    let raw = ck
        .read(comp, key)
        .map_err(|e| wrap_lora_store_err(ck, comp, key, e))?;
    match decode_f32_bytes(&tensor.dtype, &raw, key)?.as_slice() {
        [value] => Ok(*value),
        _ => Err(invalid()),
    }
}

impl LoraOverlay {
    /// Build a [`LoraOverlay`] from one or more `(checkpoint, optional_component_name)` pairs.
    ///
    /// Returns an error if any adapter checkpoint contains zero valid `(lora_A, lora_B)` module
    /// pairs or malformed shapes/config.
    pub fn from_checkpoints(sources: Vec<(Checkpoint, Option<String>)>) -> Result<Self> {
        if sources.is_empty() {
            return Err(LoraError::Metadata(
                "LoraOverlay::from_checkpoints requires at least one LoRA checkpoint".into(),
            ));
        }

        let mut adapters: Vec<(Checkpoint, String)> = Vec::with_capacity(sources.len());
        let mut modules: HashMap<String, Vec<LoraModuleEntry>> = HashMap::new();
        let mut total_modules = 0usize;
        let mut fp_hasher = Sha256::new();
        fp_hasher.update(b"cozy-llm-lora-overlay-v1\0");

        for (adapter_idx, (ck, requested_comp)) in sources.into_iter().enumerate() {
            let comp = if let Some(ref name) = requested_comp {
                ck.component(name).map_err(|e| {
                    LoraError::Metadata(format!(
                        "LoRA checkpoint {} missing requested component {name:?}: {e}",
                        ck.id().sha256
                    ))
                })?
            } else {
                ck.header()
                    .component("model")
                    .or_else(|| ck.header().component("lora"))
                    .or_else(|| ck.header().components().first())
                    .ok_or_else(|| {
                        LoraError::Metadata(format!(
                            "LoRA checkpoint {} contains no components",
                            ck.id().sha256
                        ))
                    })?
            };
            let comp_name = comp.name.clone();
            let (config_alpha, use_rslora) = resolve_component_lora_config(&ck, comp)?;

            let comp_fp = component_weights_fingerprint(&ck, &comp_name)
                .unwrap_or_else(|_| ck.id().sha256.clone());
            fp_hasher.update(&(comp_name.len() as u64).to_le_bytes());
            fp_hasher.update(comp_name.as_bytes());
            fp_hasher.update(&(comp_fp.len() as u64).to_le_bytes());
            fp_hasher.update(comp_fp.as_bytes());
            if let Some(a) = config_alpha {
                fp_hasher.update(&[1u8]);
                fp_hasher.update(&a.to_bits().to_le_bytes());
            } else {
                fp_hasher.update(&[0u8]);
            }
            fp_hasher.update(&[u8::from(use_rslora)]);

            let factors = index_peft_factors(comp)?;
            let adapter_modules = factors.len();
            for (norm_mod, pair) in factors {
                let missing = |role: &str| {
                    LoraError::Metadata(format!(
                        "LoRA module `{norm_mod}` in component {comp_name:?} missing matching {role} tensor"
                    ))
                };
                let a = pair.a.ok_or_else(|| missing("lora_A"))?;
                let b = pair.b.ok_or_else(|| missing("lora_B"))?;
                let (a_shape, b_shape) = (&a.shape, &b.shape);
                if a_shape.len() != 2 || b_shape.len() != 2 {
                    return Err(LoraError::Metadata(format!(
                        "LoRA module `{norm_mod}` requires 2D lora_A/lora_B tensors, got A={a_shape:?}, B={b_shape:?}"
                    )));
                }
                let rank = usize::try_from(a_shape[0]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA rank overflow for `{norm_mod}`"))
                })?;
                let in_dim = usize::try_from(a_shape[1]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA in_dim overflow for `{norm_mod}`"))
                })?;
                let out_dim = usize::try_from(b_shape[0]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA out_dim overflow for `{norm_mod}`"))
                })?;
                let b_rank = usize::try_from(b_shape[1]).map_err(|_| {
                    LoraError::Metadata(format!("LoRA B rank overflow for `{norm_mod}`"))
                })?;
                if rank == 0 || rank != b_rank || in_dim == 0 || out_dim == 0 {
                    return Err(LoraError::Metadata(format!(
                        "invalid LoRA factor dimensions for `{norm_mod}`: A={a_shape:?}, B={b_shape:?}"
                    )));
                }

                let alpha = if let Some(tensor) = pair.alpha {
                    f64::from(read_scalar_f32(&ck, &comp_name, tensor)?)
                } else if let Some(a) = config_alpha {
                    a
                } else {
                    rank as f64
                };
                if !alpha.is_finite() {
                    return Err(LoraError::Metadata(format!(
                        "non-finite LoRA alpha {alpha} for `{norm_mod}`"
                    )));
                }
                let denom = if use_rslora {
                    (rank as f64).sqrt()
                } else {
                    rank as f64
                };
                let scale = (alpha / denom) as f32;

                modules.entry(norm_mod).or_default().push(LoraModuleEntry {
                    adapter_idx,
                    a_key: a.key.clone(),
                    b_key: b.key.clone(),
                    rank,
                    in_dim,
                    out_dim,
                    scale,
                });
            }
            if adapter_modules == 0 {
                return Err(LoraError::Metadata(format!(
                    "LoRA checkpoint {} component {comp_name:?} contains zero PEFT lora_A/lora_B pairs",
                    ck.id().sha256
                )));
            }
            total_modules += adapter_modules;
            adapters.push((ck, comp_name));
        }

        Ok(Self {
            adapters,
            modules,
            weights_fingerprint: sha256_hex(&fp_hasher.finish()),
            total_modules,
        })
    }

    /// Extract a [`LoraOverlay`] directly from a Cozy composed adapter view (`model_adapters.json`
    /// created by `engine::adapter::compose` when `--lora` adapts an LLM/VLM checkpoint).
    ///
    /// Returns `Ok(None)` when the selected component does not carry `model_adapters.json`.
    pub fn from_composed_view(
        ck: &Checkpoint,
        component_name: Option<&str>,
    ) -> Result<Option<Self>> {
        let comp = if let Some(name) = component_name {
            ck.component(name).map_err(|e| {
                LoraError::Metadata(format!(
                    "composed view {} missing requested component {name:?}: {e}",
                    ck.id().sha256
                ))
            })?
        } else {
            ck.header()
                .component("model")
                .or_else(|| ck.header().component("prompt_upsampler"))
                .or_else(|| ck.header().component("text_encoder"))
                .or_else(|| ck.header().components().first())
                .ok_or_else(|| {
                    LoraError::Metadata(format!(
                        "composed view {} contains no components",
                        ck.id().sha256
                    ))
                })?
        };
        if !comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET) {
            return Ok(None);
        }
        let comp_name = comp.name.clone();
        let raw_graph = ck
            .asset(&comp_name, COMPOSED_ADAPTER_GRAPH_ASSET)
            .map_err(|e| wrap_lora_store_err(ck, &comp_name, COMPOSED_ADAPTER_GRAPH_ASSET, e))?;
        let graph: ComposedAdapterGraph = serde_json::from_slice(&raw_graph).map_err(|e| {
            LoraError::Metadata(format!(
                "invalid `{COMPOSED_ADAPTER_GRAPH_ASSET}` in component {comp_name:?}: {e}"
            ))
        })?;
        if graph.format != "cozy.model.lora/1" {
            return Err(LoraError::Metadata(format!(
                "unsupported `{COMPOSED_ADAPTER_GRAPH_ASSET}` format `{}` (expected `cozy.model.lora/1`)",
                graph.format
            )));
        }

        let mut modules: HashMap<String, Vec<LoraModuleEntry>> = HashMap::new();
        let mut total_modules = 0usize;

        for layer in graph.layers {
            if layer.component != comp_name {
                continue;
            }
            if layer.dora || layer.kron.is_some() {
                return Err(LoraError::Metadata(format!(
                    "composed adapter layer `{}` ({}) uses DoRA/LoKr which is not supported by cozy-llama LoRA baking",
                    layer.target, layer.adapter
                )));
            }
            let a_key = format!("{}.lora_A.{}.weight", layer.target, layer.adapter);
            let b_key = format!("{}.lora_B.{}.weight", layer.target, layer.adapter);
            let a_tensor = ck.tensor(&comp_name, &a_key).map_err(|e| {
                LoraError::Metadata(format!(
                    "composed view component {comp_name:?} missing grafted factor `{a_key}`: {e}"
                ))
            })?;
            let b_tensor = ck.tensor(&comp_name, &b_key).map_err(|e| {
                LoraError::Metadata(format!(
                    "composed view component {comp_name:?} missing grafted factor `{b_key}`: {e}"
                ))
            })?;
            if a_tensor.shape.len() != 2 || b_tensor.shape.len() != 2 {
                return Err(LoraError::Metadata(format!(
                    "composed LoRA module `{}` requires 2D lora_A/lora_B tensors, got A={:?}, B={:?}",
                    layer.target, a_tensor.shape, b_tensor.shape
                )));
            }
            let rank = usize::try_from(a_tensor.shape[0]).map_err(|_| {
                LoraError::Metadata(format!("LoRA rank overflow for `{}`", layer.target))
            })?;
            let in_dim = usize::try_from(a_tensor.shape[1]).map_err(|_| {
                LoraError::Metadata(format!("LoRA in_dim overflow for `{}`", layer.target))
            })?;
            let out_dim = usize::try_from(b_tensor.shape[0]).map_err(|_| {
                LoraError::Metadata(format!("LoRA out_dim overflow for `{}`", layer.target))
            })?;
            let b_rank = usize::try_from(b_tensor.shape[1]).map_err(|_| {
                LoraError::Metadata(format!("LoRA B rank overflow for `{}`", layer.target))
            })?;
            if rank == 0
                || rank != b_rank
                || layer.rank as usize != rank
                || in_dim == 0
                || out_dim == 0
            {
                return Err(LoraError::Metadata(format!(
                    "invalid composed LoRA factor dimensions for `{}`: graph rank={}, A={:?}, B={:?}",
                    layer.target, layer.rank, a_tensor.shape, b_tensor.shape
                )));
            }
            let scale_f64 = (layer.alpha / rank as f64) * layer.strength;
            if !scale_f64.is_finite() {
                return Err(LoraError::Metadata(format!(
                    "non-finite composed LoRA scale for `{}` (alpha={}, rank={}, strength={})",
                    layer.target, layer.alpha, rank, layer.strength
                )));
            }
            let norm_mod = normalize_lora_module_key(&layer.target);
            modules.entry(norm_mod).or_default().push(LoraModuleEntry {
                adapter_idx: 0,
                a_key,
                b_key,
                rank,
                in_dim,
                out_dim,
                scale: scale_f64 as f32,
            });
            total_modules += 1;
        }

        if total_modules == 0 {
            return Ok(None);
        }

        let comp_fp = component_weights_fingerprint(ck, &comp_name)
            .unwrap_or_else(|_| ck.id().sha256.clone());
        let mut fp_hasher = Sha256::new();
        fp_hasher.update(b"cozy-llm-composed-lora-view-v1\0");
        fp_hasher.update(&(comp_name.len() as u64).to_le_bytes());
        fp_hasher.update(comp_name.as_bytes());
        fp_hasher.update(&(comp_fp.len() as u64).to_le_bytes());
        fp_hasher.update(comp_fp.as_bytes());
        fp_hasher.update(&(raw_graph.len() as u64).to_le_bytes());
        fp_hasher.update(&raw_graph);

        Ok(Some(Self {
            adapters: vec![(ck.clone(), comp_name)],
            modules,
            weights_fingerprint: sha256_hex(&fp_hasher.finish()),
            total_modules,
        }))
    }

    /// Combine two [`LoraOverlay`] instances (e.g. a Cozy composed view's grafted adapters plus
    /// additional trailing `load.models[1..]` PEFT checkpoints) in order.
    pub fn merge(mut self, other: Self) -> Self {
        let base_adapter_count = self.adapters.len();
        self.adapters.extend(other.adapters);
        for (norm_mod, entries) in other.modules {
            let slot = self.modules.entry(norm_mod).or_default();
            for mut entry in entries {
                entry.adapter_idx += base_adapter_count;
                slot.push(entry);
            }
        }
        self.total_modules += other.total_modules;
        let mut fp_hasher = Sha256::new();
        fp_hasher.update(b"cozy-llm-merged-lora-v1\0");
        fp_hasher.update(&(self.weights_fingerprint.len() as u64).to_le_bytes());
        fp_hasher.update(self.weights_fingerprint.as_bytes());
        fp_hasher.update(&(other.weights_fingerprint.len() as u64).to_le_bytes());
        fp_hasher.update(other.weights_fingerprint.as_bytes());
        self.weights_fingerprint = sha256_hex(&fp_hasher.finish());
        self
    }

    /// Content-addressed SHA-256 hex digest of all LoRA adapter weights and scaling factors.
    pub fn weights_fingerprint(&self) -> &str {
        &self.weights_fingerprint
    }

    /// Total number of `(lora_A, lora_B)` module entries across all adapters.
    pub fn total_modules(&self) -> usize {
        self.total_modules
    }

    /// Returns `true` when this overlay has at least one LoRA module targeting `source_key`.
    pub fn matches_key(&self, source_key: &str) -> bool {
        let norm = normalize_lora_module_key(source_key);
        self.modules.contains_key(&norm)
    }

    /// Iterate over every unique normalized module key present in this overlay.
    pub fn module_keys(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    /// Return the number of adapter entries targeting `normalized_key` (0 if absent).
    pub fn entry_count_for_normalized(&self, normalized_key: &str) -> usize {
        self.modules.get(normalized_key).map_or(0, Vec::len)
    }

    /// Combine a base model's `weights_fingerprint` with this LoRA overlay's fingerprint so
    /// resident GPU slots, disk-cached GGUFs, and cached `mmproj` files never alias unmodified
    /// base weights.
    pub fn combine_weights_fingerprint(&self, base_weights_fingerprint: &str) -> String {
        let mut h = Sha256::new();
        h.update(b"cozy-llm-base+lora-v1\0");
        h.update(&(base_weights_fingerprint.len() as u64).to_le_bytes());
        h.update(base_weights_fingerprint.as_bytes());
        h.update(&(self.weights_fingerprint.len() as u64).to_le_bytes());
        h.update(self.weights_fingerprint.as_bytes());
        sha256_hex(&h.finish())
    }
}

/// Preloaded FP32 LoRA factor pairs `(B [rows, rank], A [rank, cols], rank, scale)` for a
/// single base weight matrix, ready to be applied across either the full matrix or arbitrary
/// row strips without re-reading or re-decoding LoRA tensors.
#[derive(Clone, Debug)]
pub(crate) struct LoadedLoraFactors {
    rows: usize,
    cols: usize,
    entries: Vec<LoadedLoraFactor>,
}

#[derive(Clone, Debug)]
struct LoadedLoraFactor {
    b: Vec<f32>,
    a: Vec<f32>,
    rank: usize,
    scale: f32,
}

impl LoadedLoraFactors {
    /// Bake all loaded LoRA factor pairs into row strip `row_start .. row_start + strip_rows` of
    /// row-major FP32 `w_strip` (`len == strip_rows * cols`).
    pub(crate) fn apply_row_range(
        &self,
        row_start: usize,
        strip_rows: usize,
        w_strip: &mut [f32],
        allow_parallel: bool,
    ) {
        debug_assert!(row_start.saturating_add(strip_rows) <= self.rows);
        debug_assert_eq!(w_strip.len(), strip_rows.saturating_mul(self.cols));
        if strip_rows == 0 || self.cols == 0 {
            return;
        }
        for factor in &self.entries {
            let b_start = row_start * factor.rank;
            let b_end = (row_start + strip_rows) * factor.rank;
            add_scaled_low_rank_f32(
                w_strip,
                &factor.b[b_start..b_end],
                &factor.a,
                strip_rows,
                self.cols,
                factor.rank,
                factor.scale,
                allow_parallel,
            );
        }
    }
}

/// Read `(lora_A, lora_B)` raw bytes in a single batched `read_targets_host` call when both are
/// plain `Body::Data` tensors, falling back to individual `ck.read` calls for encoded factors.
fn read_lora_pair_raw(
    ck: &Checkpoint,
    comp_name: &str,
    a_key: &str,
    a_tensor: &tensorfs::format::Tensor,
    b_key: &str,
    b_tensor: &tensorfs::format::Tensor,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if let (Body::Data(a_loc), Body::Data(b_loc)) = (&a_tensor.body, &b_tensor.body)
        && let (Ok(a_len), Ok(b_len)) = (usize::try_from(a_loc.length), usize::try_from(b_loc.length))
    {
        let mut a_raw = vec![0u8; a_len];
        let mut b_raw = vec![0u8; b_len];
        ck.read_targets_host(&mut [
            (a_loc, a_raw.as_mut_slice()),
            (b_loc, b_raw.as_mut_slice()),
        ])
        .map_err(|e| wrap_lora_store_err(ck, comp_name, a_key, e))?;
        return Ok((a_raw, b_raw));
    }

    let a_raw = ck
        .read(comp_name, a_key)
        .map_err(|e| wrap_lora_store_err(ck, comp_name, a_key, e))?;
    let b_raw = ck
        .read(comp_name, b_key)
        .map_err(|e| wrap_lora_store_err(ck, comp_name, b_key, e))?;
    Ok((a_raw, b_raw))
}

impl LoraOverlay {
    /// Validate shapes and preload all matching FP32 `(lora_A, lora_B)` pairs for `source_key`.
    ///
    /// Returns `Ok(None)` when `source_key` is not adapted by this overlay.
    pub(crate) fn load_factors_for_tensor(
        &self,
        source_key: &str,
        base_shape: &[u64],
    ) -> Result<Option<LoadedLoraFactors>> {
        let norm = normalize_lora_module_key(source_key);
        let Some(entries) = self.modules.get(&norm) else {
            return Ok(None);
        };
        if base_shape.len() != 2 {
            return Err(LoraError::ShapeMismatch {
                tensor: source_key.to_owned(),
                expected: base_shape.to_vec(),
                found: vec![entries[0].out_dim as u64, entries[0].in_dim as u64],
            });
        }
        let rows = usize::try_from(base_shape[0]).map_err(|_| {
            LoraError::Metadata(format!("base rows overflow for `{source_key}`"))
        })?;
        let cols = usize::try_from(base_shape[1]).map_err(|_| {
            LoraError::Metadata(format!("base cols overflow for `{source_key}`"))
        })?;
        let _ = rows.checked_mul(cols).ok_or_else(|| {
            LoraError::Metadata(format!("base numel overflow for `{source_key}`"))
        })?;

        let mut loaded = Vec::with_capacity(entries.len());
        for entry in entries {
            if entry.out_dim != rows || entry.in_dim != cols {
                return Err(LoraError::ShapeMismatch {
                    tensor: source_key.to_owned(),
                    expected: vec![rows as u64, cols as u64],
                    found: vec![entry.out_dim as u64, entry.in_dim as u64],
                });
            }
            if entry.scale == 0.0 {
                continue;
            }
            let (ref ck, ref comp_name) = self.adapters[entry.adapter_idx];
            let a_tensor = ck.tensor(comp_name, &entry.a_key).map_err(|e| {
                LoraError::Metadata(format!(
                    "missing LoRA A tensor `{}`: {e}",
                    entry.a_key
                ))
            })?;
            let b_tensor = ck.tensor(comp_name, &entry.b_key).map_err(|e| {
                LoraError::Metadata(format!(
                    "missing LoRA B tensor `{}`: {e}",
                    entry.b_key
                ))
            })?;
            let (a_raw, b_raw) =
                read_lora_pair_raw(ck, comp_name, &entry.a_key, a_tensor, &entry.b_key, b_tensor)?;
            let a_f32 = decode_f32_bytes(&a_tensor.dtype, &a_raw, &entry.a_key)?;
            let b_f32 = decode_f32_bytes(&b_tensor.dtype, &b_raw, &entry.b_key)?;
            let expected_a = entry.rank.checked_mul(cols).ok_or_else(|| {
                LoraError::Metadata(format!("LoRA A element count overflow for `{}`", entry.a_key))
            })?;
            let expected_b = rows.checked_mul(entry.rank).ok_or_else(|| {
                LoraError::Metadata(format!("LoRA B element count overflow for `{}`", entry.b_key))
            })?;
            if a_f32.len() != expected_a {
                return Err(LoraError::Metadata(format!(
                    "LoRA A `{}` decoded {} elements, expected {expected_a} ([{}, {cols}])",
                    entry.a_key,
                    a_f32.len(),
                    entry.rank
                )));
            }
            if b_f32.len() != expected_b {
                return Err(LoraError::Metadata(format!(
                    "LoRA B `{}` decoded {} elements, expected {expected_b} ([{rows}, {}])",
                    entry.b_key,
                    b_f32.len(),
                    entry.rank
                )));
            }

            loaded.push(LoadedLoraFactor {
                b: b_f32,
                a: a_f32,
                rank: entry.rank,
                scale: entry.scale,
            });
        }

        Ok(Some(LoadedLoraFactors {
            rows,
            cols,
            entries: loaded,
        }))
    }

    /// Bake all matching LoRA deltas into row-major FP32 `weights` of shape `[out_dim, in_dim]`,
    /// optionally spawning worker threads across row blocks when `allow_parallel` is `true`.
    pub(crate) fn apply_delta_f32_with_parallelism(
        &self,
        source_key: &str,
        base_shape: &[u64],
        weights: &mut [f32],
        allow_parallel: bool,
    ) -> Result<bool> {
        let Some(factors) = self.load_factors_for_tensor(source_key, base_shape)? else {
            return Ok(false);
        };
        let expected_elems = factors.rows.checked_mul(factors.cols).ok_or_else(|| {
            LoraError::Metadata(format!("base numel overflow for `{source_key}`"))
        })?;
        if weights.len() != expected_elems {
            return Err(LoraError::Metadata(format!(
                "base buffer length {} != expected {expected_elems} for `{source_key}`",
                weights.len()
            )));
        }
        factors.apply_row_range(0, factors.rows, weights, allow_parallel);
        Ok(true)
    }
}

impl LoraOverlay {
    /// Bake all matching LoRA deltas into row-major FP32 `weights` of shape `[out_dim, in_dim]`.
    ///
    /// Returns `Ok(true)` if at least one LoRA delta was applied, or `Ok(false)` if `source_key`
    /// is not adapted by this overlay.
    pub fn apply_delta_f32(
        &self,
        source_key: &str,
        base_shape: &[u64],
        weights: &mut [f32],
    ) -> Result<bool> {
        self.apply_delta_f32_with_parallelism(source_key, base_shape, weights, true)
    }
}

const LORA_TILE_MR: usize = 4;
const LORA_TILE_KC: usize = 32;
const LORA_TILE_NC: usize = 128;

#[inline]
#[allow(clippy::too_many_arguments)]
fn microkernel_4x128(
    w0: &mut [f32; LORA_TILE_NC],
    w1: &mut [f32; LORA_TILE_NC],
    w2: &mut [f32; LORA_TILE_NC],
    w3: &mut [f32; LORA_TILE_NC],
    b0: &[f32],
    b1: &[f32],
    b2: &[f32],
    b3: &[f32],
    a_block: &[[f32; LORA_TILE_NC]],
    scale: f32,
) {
    let mut acc0 = *w0;
    let mut acc1 = *w1;
    let mut acc2 = *w2;
    let mut acc3 = *w3;
    for (((&bv0, &bv1), (&bv2, &bv3)), a_row) in b0
        .iter()
        .zip(b1.iter())
        .zip(b2.iter().zip(b3.iter()))
        .zip(a_block.iter())
    {
        let s0 = scale * bv0;
        let s1 = scale * bv1;
        let s2 = scale * bv2;
        let s3 = scale * bv3;
        if s0 == 0.0 && s1 == 0.0 && s2 == 0.0 && s3 == 0.0 {
            continue;
        }
        for i in 0..LORA_TILE_NC {
            let av = a_row[i];
            acc0[i] += s0 * av;
            acc1[i] += s1 * av;
            acc2[i] += s2 * av;
            acc3[i] += s3 * av;
        }
    }
    *w0 = acc0;
    *w1 = acc1;
    *w2 = acc2;
    *w3 = acc3;
}

#[inline]
fn microkernel_1x128(
    w0: &mut [f32; LORA_TILE_NC],
    b0: &[f32],
    a_block: &[[f32; LORA_TILE_NC]],
    scale: f32,
) {
    let mut acc0 = *w0;
    for (&bv0, a_row) in b0.iter().zip(a_block.iter()) {
        let s0 = scale * bv0;
        if s0 == 0.0 {
            continue;
        }
        for i in 0..LORA_TILE_NC {
            acc0[i] += s0 * a_row[i];
        }
    }
    *w0 = acc0;
}

/// Apply `W_chunk += scale * (B_chunk @ A)` for a contiguous row slice of `W` (`chunk_rows × cols`)
/// and `B` (`chunk_rows × rank`) using L1/L2 cache blocking (`KC=32`, `NC=128`) and 4-row register
/// tiling (`MR=4`) with zero heap allocations.
fn add_scaled_low_rank_chunk_f32(
    w_chunk: &mut [f32],
    b_chunk: &[f32],
    a: &[f32],
    cols: usize,
    rank: usize,
    scale: f32,
) {
    if w_chunk.is_empty() || cols == 0 || rank == 0 || scale == 0.0 {
        return;
    }

    // Stack-allocated L1-resident contiguous tile of `A[k0..k1, c0..c1]` (16 KiB).
    // Packing once per `(k0, c0)` block eliminates power-of-2 L1 set conflicts (e.g. `cols=4096`)
    // and gives LLVM fixed-width `[f32; 128]` loops with zero inner bounds checks.
    let mut a_tile = [[0.0f32; LORA_TILE_NC]; LORA_TILE_KC];

    for k0 in (0..rank).step_by(LORA_TILE_KC) {
        let k1 = (k0 + LORA_TILE_KC).min(rank);
        let k_len = k1 - k0;

        for c0 in (0..cols).step_by(LORA_TILE_NC) {
            let c1 = (c0 + LORA_TILE_NC).min(cols);
            let c_len = c1 - c0;

            for kk in 0..k_len {
                let src_row = &a[(k0 + kk) * cols + c0..(k0 + kk) * cols + c1];
                let dst_row = &mut a_tile[kk];
                dst_row[..c_len].copy_from_slice(src_row);
                if c_len < LORA_TILE_NC {
                    dst_row[c_len..].fill(0.0);
                }
            }
            let a_block = &a_tile[..k_len];

            let mut w_groups = w_chunk.chunks_exact_mut(LORA_TILE_MR * cols);
            let mut b_groups = b_chunk.chunks_exact(LORA_TILE_MR * rank);

            if c_len == LORA_TILE_NC {
                for (w_grp, b_grp) in (&mut w_groups).zip(&mut b_groups) {
                    let (r0, rest) = w_grp.split_at_mut(cols);
                    let (r1, rest) = rest.split_at_mut(cols);
                    let (r2, r3) = rest.split_at_mut(cols);
                    let b0 = &b_grp[k0..k1];
                    let b1 = &b_grp[rank + k0..rank + k1];
                    let b2 = &b_grp[2 * rank + k0..2 * rank + k1];
                    let b3 = &b_grp[3 * rank + k0..3 * rank + k1];

                    let w0: &mut [f32; LORA_TILE_NC] = (&mut r0[c0..c1]).try_into().unwrap();
                    let w1: &mut [f32; LORA_TILE_NC] = (&mut r1[c0..c1]).try_into().unwrap();
                    let w2: &mut [f32; LORA_TILE_NC] = (&mut r2[c0..c1]).try_into().unwrap();
                    let w3: &mut [f32; LORA_TILE_NC] = (&mut r3[c0..c1]).try_into().unwrap();
                    microkernel_4x128(w0, w1, w2, w3, b0, b1, b2, b3, a_block, scale);
                }

                for (w_row, b_row) in w_groups
                    .into_remainder()
                    .chunks_exact_mut(cols)
                    .zip(b_groups.remainder().chunks_exact(rank))
                {
                    let w0: &mut [f32; LORA_TILE_NC] = (&mut w_row[c0..c1]).try_into().unwrap();
                    microkernel_1x128(w0, &b_row[k0..k1], a_block, scale);
                }
            } else {
                for (w_grp, b_grp) in (&mut w_groups).zip(&mut b_groups) {
                    let (r0, rest) = w_grp.split_at_mut(cols);
                    let (r1, rest) = rest.split_at_mut(cols);
                    let (r2, r3) = rest.split_at_mut(cols);
                    let b0 = &b_grp[k0..k1];
                    let b1 = &b_grp[rank + k0..rank + k1];
                    let b2 = &b_grp[2 * rank + k0..2 * rank + k1];
                    let b3 = &b_grp[3 * rank + k0..3 * rank + k1];

                    let mut acc0 = [0.0f32; LORA_TILE_NC];
                    let mut acc1 = [0.0f32; LORA_TILE_NC];
                    let mut acc2 = [0.0f32; LORA_TILE_NC];
                    let mut acc3 = [0.0f32; LORA_TILE_NC];
                    acc0[..c_len].copy_from_slice(&r0[c0..c1]);
                    acc1[..c_len].copy_from_slice(&r1[c0..c1]);
                    acc2[..c_len].copy_from_slice(&r2[c0..c1]);
                    acc3[..c_len].copy_from_slice(&r3[c0..c1]);
                    microkernel_4x128(
                        &mut acc0, &mut acc1, &mut acc2, &mut acc3, b0, b1, b2, b3, a_block, scale,
                    );
                    r0[c0..c1].copy_from_slice(&acc0[..c_len]);
                    r1[c0..c1].copy_from_slice(&acc1[..c_len]);
                    r2[c0..c1].copy_from_slice(&acc2[..c_len]);
                    r3[c0..c1].copy_from_slice(&acc3[..c_len]);
                }

                for (w_row, b_row) in w_groups
                    .into_remainder()
                    .chunks_exact_mut(cols)
                    .zip(b_groups.remainder().chunks_exact(rank))
                {
                    let mut acc0 = [0.0f32; LORA_TILE_NC];
                    acc0[..c_len].copy_from_slice(&w_row[c0..c1]);
                    microkernel_1x128(&mut acc0, &b_row[k0..k1], a_block, scale);
                    w_row[c0..c1].copy_from_slice(&acc0[..c_len]);
                }
            }
        }
    }
}

/// Compute `W += scale * (B @ A)` where `W` is `[rows, cols]`, `B` is `[rows, rank]`,
/// and `A` is `[rank, cols]`, using L1/L2 cache blocking + 4-row register tiling and optional
/// multi-threading across row blocks (`allow_parallel = false` for strip callers).
#[allow(clippy::too_many_arguments)]
fn add_scaled_low_rank_f32(
    w: &mut [f32],
    b: &[f32],
    a: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
    allow_parallel: bool,
) {
    if rows == 0 || cols == 0 || rank == 0 || scale == 0.0 {
        return;
    }
    let flops = rows.saturating_mul(cols).saturating_mul(rank);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);
    let threads = if allow_parallel && flops >= 2_000_000 {
        max_threads.min(rows).max(1)
    } else {
        1
    };

    if threads <= 1 {
        add_scaled_low_rank_chunk_f32(w, b, a, cols, rank, scale);
    } else {
        let rows_per_thread = rows.div_ceil(threads).next_multiple_of(LORA_TILE_MR);
        std::thread::scope(|s| {
            let mut w_rem = w;
            let mut b_rem = b;
            while !w_rem.is_empty() {
                let take_rows = rows_per_thread.min(w_rem.len() / cols);
                let (w_head, w_tail) = w_rem.split_at_mut(take_rows * cols);
                let (b_head, b_tail) = b_rem.split_at(take_rows * rank);
                w_rem = w_tail;
                b_rem = b_tail;
                s.spawn(move || add_scaled_low_rank_chunk_f32(w_head, b_head, a, cols, rank, scale));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tensorfs::format::{Body, ClassRef, Component, Config, Header, Location, Tensor};
    use tensorfs::store::Store;

    fn write_f32_tensor(buf: &mut Vec<u8>, vals: &[f32]) -> Location {
        let align = 4096usize;
        let pad = (align - (buf.len() % align)) % align;
        buf.resize(buf.len() + pad, 0);
        let offset = buf.len() as u64;
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        Location {
            chunk: 0,
            offset,
            length: (vals.len() * 4) as u64,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_lora_checkpoint(
        dir: &std::path::Path,
        lora_alpha: f64,
        use_rslora: bool,
        a_key: &str,
        b_key: &str,
        a_vals: &[f32],
        a_shape: Vec<u64>,
        b_vals: &[f32],
        b_shape: Vec<u64>,
    ) -> Checkpoint {
        let store = Store::shared(dir).expect("open store");
        let mut chunk = Vec::new();
        let loc_a = write_f32_tensor(&mut chunk, a_vals);
        let loc_b = write_f32_tensor(&mut chunk, b_vals);
        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let mut cfg = Config::new();
        cfg.insert("peft_type".into(), serde_json::json!("LORA"));
        cfg.insert("r".into(), serde_json::json!(a_shape[0]));
        cfg.insert("lora_alpha".into(), serde_json::json!(lora_alpha));
        if use_rslora {
            cfg.insert("use_rslora".into(), serde_json::json!(true));
        }

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::default(),
                config_file: Some("adapter_config.json".into()),
                config: cfg,
                tensors: vec![
                    Tensor {
                        key: a_key.into(),
                        dtype: Dtype::F32,
                        shape: a_shape,
                        body: Body::Data(loc_a),
                    },
                    Tensor {
                        key: b_key.into(),
                        dtype: Dtype::F32,
                        shape: b_shape,
                        body: Body::Data(loc_b),
                    },
                ],
                assets: BTreeMap::new(),
            }],
            BTreeMap::new(),
        )
        .expect("build header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("encode header"))
            .expect("put header");
        store.checkpoint(&header_ref).expect("open checkpoint")
    }

    #[test]
    fn normalize_key_matches_ideogram_4_6_llm_and_vision_modules() {
        assert_eq!(
            normalize_lora_module_key(
                "base_model.model.model.language_model.layers.0.self_attn.q_proj"
            ),
            "language_model.layers.0.self_attn.q_proj"
        );
        assert_eq!(
            normalize_lora_module_key("model.language_model.layers.0.self_attn.q_proj.weight"),
            "language_model.layers.0.self_attn.q_proj"
        );
        assert_eq!(
            normalize_lora_module_key("base_model.model.model.visual.blocks.26.attn.qkv"),
            "visual.blocks.26.attn.qkv"
        );
        assert_eq!(
            normalize_lora_module_key("model.visual.blocks.26.attn.qkv.weight"),
            "visual.blocks.26.attn.qkv"
        );
        assert_eq!(
            normalize_lora_module_key(
                "base_model.model.model.visual.deepstack_merger_list.2.linear_fc2"
            ),
            "visual.deepstack_merger_list.2.linear_fc2"
        );
        assert_eq!(
            normalize_lora_module_key("model.visual.deepstack_merger_list.2.linear_fc2.weight"),
            "visual.deepstack_merger_list.2.linear_fc2"
        );
    }

    type Factor<'a> = (&'a str, &'a [u64], &'a [f32]);

    fn raw_peft(store: &Store, factors: &[Factor<'_>], config: Config) -> Checkpoint {
        let mut data = Vec::new();
        let tensors = factors
            .iter()
            .map(|&(name, shape, values)| Tensor {
                key: name.into(),
                dtype: Dtype::F32,
                shape: shape.to_vec(),
                body: Body::Data(write_f32_tensor(&mut data, values)),
            })
            .collect();
        // A zero-rank fixture still needs a backing object.
        data.push(0);
        let component = Component {
            name: "model".into(),
            config,
            tensors,
            ..Default::default()
        };
        let header = Header::new(
            vec![store.put_bytes(&data).unwrap()],
            None,
            vec![component],
            BTreeMap::new(),
        )
        .unwrap();
        let object = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        store.checkpoint(&object).unwrap()
    }

    const A_RED: Factor<'static> = ("proj.lora_A.red.weight", &[1, 1], &[2.]);
    const B_RED: Factor<'static> = ("proj.lora_B.red.weight", &[1, 1], &[3.]);
    const A_BLUE: Factor<'static> = ("proj.lora_A.blue.weight", &[1, 1], &[5.]);
    const B_BLUE: Factor<'static> = ("proj.lora_B.blue.weight", &[1, 1], &[7.]);

    #[test]
    fn named_peft_collisions_never_select_the_last_factor_per_role() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        for factors in [
            [A_RED, A_BLUE, B_BLUE, B_RED],
            [B_RED, B_BLUE, A_BLUE, A_RED],
            [A_RED, B_RED, A_BLUE, B_BLUE],
        ] {
            let ck = raw_peft(&store, &factors, Config::new());
            match LoraOverlay::from_checkpoints(vec![(ck, None)]) {
                Err(LoraError::Metadata(msg)) => assert!(msg.contains("proj"), "{msg}"),
                Err(err) => panic!("unexpected refusal: {err}"),
                Ok(overlay) => {
                    let mut base = [0.0];
                    overlay
                        .apply_delta_f32("proj.weight", &[1, 1], &mut base)
                        .unwrap();
                    panic!("two adapters silently produced a delta of {}", base[0]);
                }
            }
        }
    }

    #[test]
    fn named_peft_mixed_identities_and_normalized_duplicate_roles_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let unnamed: Factor<'_> = ("proj.lora_up.weight", &[1, 1], &[3.]);
        let duplicate_a: Factor<'_> = ("model.proj.lora_down.red.weight", &[1, 1], &[1.]);
        let duplicate_b: Factor<'_> = ("base_model.model.proj.lora_B.red.weight", &[1, 1], &[1.]);
        let alpha: Factor<'_> = ("proj.alpha", &[], &[0.5]);
        let duplicate_alpha: Factor<'_> = ("model.proj.lora_alpha", &[1], &[2.]);
        for factors in [
            vec![A_RED, B_BLUE],
            vec![A_RED, unnamed],
            vec![A_RED, B_RED, duplicate_a],
            vec![B_RED, duplicate_b, A_RED],
            vec![alpha, B_RED, A_RED, duplicate_alpha],
        ] {
            let ck = raw_peft(&store, &factors, Config::new());
            let err = LoraOverlay::from_checkpoints(vec![(ck, None)]).unwrap_err();
            assert!(
                matches!(err, LoraError::Metadata(ref msg) if msg.contains("proj")),
                "{err}"
            );
        }
    }

    #[test]
    fn named_peft_rejects_non_scalar_alpha_and_zero_rank() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let vector: Factor<'_> = ("proj.alpha", &[2], &[2.0, 4.0]);
        let invalid_cfg = Config::from_iter([("lora_alpha".into(), serde_json::json!([2.0, 4.0]))]);
        let zero_a: Factor<'_> = (A_RED.0, &[0, 1], &[]);
        let zero_b: Factor<'_> = (B_RED.0, &[1, 0], &[]);
        for ck in [
            raw_peft(&store, &[A_RED, vector, B_RED], Config::new()),
            raw_peft(&store, &[A_RED, B_RED], invalid_cfg),
            raw_peft(&store, &[zero_a, zero_b], Config::new()),
        ] {
            assert!(matches!(
                LoraOverlay::from_checkpoints(vec![(ck, None)]),
                Err(LoraError::Metadata(_))
            ));
        }
    }

    #[test]
    fn named_peft_one_pair_is_order_independent_and_separate_sources_still_stack() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let alpha: Factor<'_> = ("proj.alpha", &[1], &[0.5]);
        for factors in [[A_RED, B_RED, alpha], [alpha, B_RED, A_RED]] {
            let ck = raw_peft(&store, &factors, Config::new());
            let mut value = [0.0];
            let overlay = LoraOverlay::from_checkpoints(vec![(ck.clone(), None)]).unwrap();
            assert!(
                overlay
                    .apply_delta_f32("proj.weight", &[1, 1], &mut value)
                    .unwrap()
            );
            assert_eq!(value, [3.0]);
            let other = raw_peft(&store, &[B_BLUE, A_BLUE], Config::new());
            let stacked = LoraOverlay::from_checkpoints(vec![(ck, None), (other, None)]).unwrap();
            let mut value = [0.0];
            assert!(
                stacked
                    .apply_delta_f32("proj.weight", &[1, 1], &mut value)
                    .unwrap()
            );
            assert_eq!(value, [38.0]);
        }
    }

    #[test]
    fn named_peft_identity_is_scoped_to_the_normalized_module() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let factors: [Factor<'_>; 5] = [
            ("proj.lora_alpha", &[], &[0.5]),
            ("other.lora_down.blue.weight", &[1, 1], &[5.]),
            B_RED,
            ("model.other.lora_up.blue.weight", &[1, 1], &[7.]),
            A_RED,
        ];
        let ck = raw_peft(&store, &factors, Config::new());
        let overlay = LoraOverlay::from_checkpoints(vec![(ck, None)]).unwrap();
        for (key, expected) in [("proj.weight", 3.), ("other.weight", 35.)] {
            let mut value = [0.0];
            assert!(overlay.apply_delta_f32(key, &[1, 1], &mut value).unwrap());
            assert_eq!(value, [expected]);
        }
    }

    #[test]
    fn lora_overlay_bakes_exact_scaled_low_rank_delta() {
        let dir = tempfile::tempdir().unwrap();
        // r = 2, alpha = 32 -> scale = 16.0 (or test r=4, alpha=1 -> scale=0.25 like Ideogram 32/128)
        // A: [2, 3], B: [2, 2], scale = 0.25 (alpha = 0.5, r = 2)
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![2.0, 0.5, -1.0, 3.0];
        let ck = make_lora_checkpoint(
            dir.path(),
            0.5,
            false,
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
            &a,
            vec![2, 3],
            &b,
            vec![2, 2],
        );

        let overlay = LoraOverlay::from_checkpoints(vec![(ck, None)]).expect("build overlay");
        assert_eq!(overlay.total_modules(), 1);
        assert!(overlay.matches_key("model.language_model.layers.0.self_attn.q_proj.weight"));
        assert!(!overlay.matches_key("model.language_model.layers.0.self_attn.k_proj.weight"));

        // Base W: [2, 3] = [[10, 20, 30], [40, 50, 60]]
        // B @ A:
        //   row 0: 2*[1,2,3] + 0.5*[4,5,6] = [4, 6.5, 9] -> * 0.25 = [1.0, 1.625, 2.25]
        //   row 1: -1*[1,2,3] + 3*[4,5,6] = [11, 13, 15] -> * 0.25 = [2.75, 3.25, 3.75]
        let mut w = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let applied = overlay
            .apply_delta_f32(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                &[2, 3],
                &mut w,
            )
            .expect("apply delta");
        assert!(applied);
        let expected = [11.0, 21.625, 32.25, 42.75, 53.25, 63.75];
        for (got, exp) in w.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-6, "got={got}, exp={exp}");
        }

        // Combined fingerprint differs from base fingerprint.
        let combined = overlay.combine_weights_fingerprint("base_fp_abc");
        assert_ne!(combined, "base_fp_abc");
        assert_eq!(combined.len(), 64);
    }

    #[test]
    fn lora_overlay_supports_rslora_scaling_and_rejects_shape_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        // r = 4, alpha = 8, use_rslora = true -> scale = 8 / sqrt(4) = 4.0
        let a = vec![1.0; 4 * 2];
        let b = vec![0.5; 3 * 4];
        let ck = make_lora_checkpoint(
            dir.path(),
            8.0,
            true,
            "model.visual.blocks.0.attn.qkv.lora_A.weight",
            "model.visual.blocks.0.attn.qkv.lora_B.weight",
            &a,
            vec![4, 2],
            &b,
            vec![3, 4],
        );
        let overlay = LoraOverlay::from_checkpoints(vec![(ck, None)]).expect("build overlay");
        let mut w = vec![0.0; 3 * 2];
        overlay
            .apply_delta_f32("model.visual.blocks.0.attn.qkv.weight", &[3, 2], &mut w)
            .unwrap();
        // Each entry of (B @ A) is 4 * 0.5 * 1.0 = 2.0; * scale 4.0 = 8.0.
        for &val in &w {
            assert!((val - 8.0).abs() < 1e-6, "got {val}");
        }

        let mut bad_w = vec![0.0; 2 * 2];
        let err = overlay
            .apply_delta_f32("model.visual.blocks.0.attn.qkv.weight", &[2, 2], &mut bad_w)
            .unwrap_err();
        assert!(matches!(err, LoraError::ShapeMismatch { .. }));

        // Zero in_dim / out_dim must be rejected at load time.
        let dir_zero = tempfile::tempdir().unwrap();
        let ck_zero = make_lora_checkpoint(
            dir_zero.path(),
            8.0,
            false,
            "model.visual.blocks.0.attn.qkv.lora_A.weight",
            "model.visual.blocks.0.attn.qkv.lora_B.weight",
            &[],
            vec![4, 0],
            &[0.0; 12],
            vec![3, 4],
        );
        assert!(matches!(
            LoraOverlay::from_checkpoints(vec![(ck_zero, None)]),
            Err(LoraError::Metadata(_))
        ));
    }

    #[test]
    fn blocked_add_scaled_low_rank_matches_naive_across_shapes_and_parallelism() {
        fn naive_add_scaled_low_rank(
            w: &mut [f32],
            b: &[f32],
            a: &[f32],
            rows: usize,
            cols: usize,
            rank: usize,
            scale: f32,
        ) {
            for r in 0..rows {
                for k in 0..rank {
                    let s_b = scale * b[r * rank + k];
                    for c in 0..cols {
                        w[r * cols + c] += s_b * a[k * cols + c];
                    }
                }
            }
        }

        // Deterministic pseudo-random generator (LCG) with mixed signs & zeros.
        let fill_vals = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|i| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if i % 19 == 0 {
                        0.0
                    } else {
                        let bits = ((s >> 33) as i32) as f32 / (i32::MAX as f32);
                        bits * 0.5
                    }
                })
                .collect()
        };

        let cases = [
            // Non-multiple of MR=4, KC=32, NC=128 (prompt requirement)
            (13usize, 263usize, 37usize, 0.25f32),
            // Large multi-threaded power-of-two case (exercises L1 set conflict packing + threads)
            (256, 1024, 64, 0.125),
            // Small tail shapes (< MR, < NC, < KC)
            (1, 3, 1, 1.5),
            (3, 129, 33, -0.75),
            (5, 128, 32, 0.5),
        ];

        for &(rows, cols, rank, scale) in &cases {
            let base = fill_vals(rows * cols, 0x1234_5678 + (rows as u64) * 31);
            let b = fill_vals(rows * rank, 0x9abc_def0 + (rank as u64) * 17);
            let a = fill_vals(rank * cols, 0xfedc_ba98 + (cols as u64) * 13);

            let mut expected = base.clone();
            naive_add_scaled_low_rank(&mut expected, &b, &a, rows, cols, rank, scale);

            for allow_parallel in [false, true] {
                let mut got = base.clone();
                add_scaled_low_rank_f32(&mut got, &b, &a, rows, cols, rank, scale, allow_parallel);
                let mut max_diff = 0.0f32;
                for (&g, &e) in got.iter().zip(expected.iter()) {
                    let diff = (g - e).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                }
                assert!(
                    max_diff <= 1e-5,
                    "shape=({rows},{cols},r={rank}) allow_parallel={allow_parallel}: max_diff={max_diff} > 1e-5"
                );
            }
        }
    }

    #[test]
    fn lora_overlay_from_composed_view_reads_graph_and_matches_base_layer_keys() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        // A: [2, 3], B: [2, 2], alpha = 4, rank = 2, strength = 0.5 -> scale = (4/2)*0.5 = 1.0
        let a_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_vals: Vec<f32> = vec![1.0, 0.0, 0.0, 2.0];
        let mut blob = Vec::new();
        let a_off = 0u64;
        for &v in &a_vals {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        let a_len = blob.len() as u64;
        let align = tensorfs::format::ALIGN as usize;
        let padded = blob.len().div_ceil(align) * align;
        blob.resize(padded, 0);
        let b_off = blob.len() as u64;
        for &v in &b_vals {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        let b_len = (blob.len() as u64) - b_off;

        let chunk_ref = store.put_bytes(&blob).unwrap();
        let graph_bytes = serde_json::to_vec(&serde_json::json!({
            "format": "cozy.model.lora/1",
            "layers": [{
                "component": "model",
                "target": "model.visual.merger.linear_fc1",
                "adapter": "adapter_0",
                "rank": 2,
                "alpha": 4.0,
                "strength": 0.5,
                "dtype": "F32"
            }],
            "adapters": []
        }))
        .unwrap();
        let graph_ref = store.put_bytes(&graph_bytes).unwrap();

        let mut assets = BTreeMap::new();
        assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_ref);

        let comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::new(),
            config_file: None,
            assets,
            tensors: vec![
                Tensor {
                    key: "model.visual.merger.linear_fc1.lora_A.adapter_0.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 3],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: a_off,
                        length: a_len,
                    }),
                },
                Tensor {
                    key: "model.visual.merger.linear_fc1.lora_B.adapter_0.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 2],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: b_off,
                        length: b_len,
                    }),
                },
            ],
        };
        let hdr = Header::new(vec![chunk_ref], None, vec![comp], BTreeMap::new()).unwrap();
        let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();

        assert!(is_composed_adapter_factor_key(
            "model.visual.merger.linear_fc1.lora_A.adapter_0.weight"
        ));
        assert!(!is_composed_adapter_factor_key(
            "model.visual.merger.linear_fc1.base_layer.weight"
        ));
        assert_eq!(
            strip_base_layer_alias_key("model.visual.merger.linear_fc1.base_layer.weight")
                .as_deref(),
            Some("model.visual.merger.linear_fc1.weight")
        );
        assert_eq!(
            strip_base_layer_alias_key("model.visual.merger.linear_fc1.base_layer.bias").as_deref(),
            Some("model.visual.merger.linear_fc1.bias")
        );
        assert_eq!(
            normalize_lora_module_key("model.visual.merger.linear_fc1.base_layer.weight"),
            "visual.merger.linear_fc1"
        );

        let overlay = LoraOverlay::from_composed_view(&ck, Some("model"))
            .expect("parse composed view")
            .expect("composed overlay present");
        assert_eq!(overlay.total_modules(), 1);
        assert!(overlay.matches_key("model.visual.merger.linear_fc1.base_layer.weight"));

        let mut w = vec![10.0; 6];
        let applied = overlay
            .apply_delta_f32(
                "model.visual.merger.linear_fc1.base_layer.weight",
                &[2, 3],
                &mut w,
            )
            .expect("apply composed delta");
        assert!(applied);
        // row 0: + 1.0 * [1, 2, 3] -> [11, 12, 13]
        // row 1: + 2.0 * [4, 5, 6] -> [18, 20, 22]
        let expected = [11.0, 12.0, 13.0, 18.0, 20.0, 22.0];
        for (got, exp) in w.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-6, "got={got}, exp={exp}");
        }
    }
}
