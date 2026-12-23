//! Bounded warm adapter state and PEFT / DoRA / composed-view checkpoint loading.
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, canonicalize_module_key,
    f16_bits_to_f32, parse_lora_key,
};
use strassen::author::HostTensor;
use strassen::diffusion::bf16_bits_to_f32;
use strassen::prelude::DType;
use strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{Error, Result};
use tensorfs::format::Dtype as TensorFsDtype;
use tensorfs::store::Checkpoint;

/// A small LRU of *inactive* stacks. The key must include slot order,
/// checkpoint identities and strengths. The active stack stays in the session.
pub struct AdapterStackCache<K, V> {
    capacity: usize,
    entries: Vec<(K, V)>,
}

impl<K: Eq, V> AdapterStackCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Vec::new(),
        }
    }
    pub fn take(&mut self, key: &K) -> Option<V> {
        let idx = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(idx).1)
    }
    pub fn stash(&mut self, key: K, state: V) {
        if self.capacity == 0 {
            return;
        }
        self.take(&key);
        if self.entries.len() == self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, state));
    }

    /// Load first. A failed load must leave both the active key and state intact.
    pub fn swap<E>(
        &mut self,
        active: &mut (K, V),
        key: K,
        load: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<bool, E> {
        if active.0 == key {
            return Ok(true);
        }
        let cached = self.take(&key);
        let hit = cached.is_some();
        let next = match cached {
            Some(v) => v,
            None => load()?,
        };
        let (prev, old) = std::mem::replace(active, (key, next));
        self.stash(prev, old);
        Ok(hit)
    }
}

fn floats(dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "f32" | "F32" if raw.len().is_multiple_of(4) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect()),
        "f64" | "F64" if raw.len().is_multiple_of(8) => Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| f64::from_le_bytes(v) as f32)
            .collect()),
        "bf16" | "BF16" | "f16" | "F16" if raw.len().is_multiple_of(2) => {
            let convert = if dtype.eq_ignore_ascii_case("bf16") {
                bf16_bits_to_f32
            } else {
                f16_bits_to_f32
            };
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&v| convert(u16::from_le_bytes(v)))
                .collect())
        }
        "i32" | "I32" if raw.len().is_multiple_of(4) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| i32::from_le_bytes(v) as f32)
            .collect()),
        "i64" | "I64" if raw.len().is_multiple_of(8) => Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| i64::from_le_bytes(v) as f32)
            .collect()),
        _ => Err(Error::Weights(format!(
            "invalid PEFT tensor {dtype}, {} bytes",
            raw.len()
        ))),
    }
}

#[derive(Default)]
struct Pair {
    down: Option<(Vec<u64>, Vec<f32>)>,
    up: Option<(Vec<u64>, Vec<f32>)>,
    alpha: Option<f32>,
    config_alpha: Option<f32>,
    dora_mag: Option<Vec<f32>>,
}

fn component_config_alpha(ck: &Checkpoint, comp: &tensorfs::format::Component) -> Option<f32> {
    comp.config
        .get("lora_alpha")
        .and_then(|v| v.as_f64())
        .map(|a| a as f32)
        .or_else(|| {
            for asset_name in [
                "adapter_config.json",
                "transformer/adapter_config.json",
                "model/adapter_config.json",
            ] {
                if let Ok(bytes) = ck.asset(&comp.name, asset_name)
                    && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Some(a) = val.get("lora_alpha").and_then(Value::as_f64)
                {
                    return Some(a as f32);
                }
            }
            None
        })
}

/// Load one standard PEFT adapter. Specialized overlays (e.g. modules_to_save)
/// are left to the model. Reject incomplete or ambiguous low-rank pairs.
pub fn load_peft_lora_from_checkpoint(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
) -> Result<Option<LoraAdapter>> {
    load_peft(name, ck, strength, normalize_target, None)
}

/// Some ordered overlays use the first checkpoint-wide lora_alpha, even if
/// the matrices are in later components. Scalar tensors override that value.
/// Preserve their last-wins ordering and allow additional non-LoRA tensors.
pub fn load_peft_overlay(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
    label: &str,
) -> Result<Option<LoraAdapter>> {
    load_peft(name, ck, strength, normalize_target, Some(label))
}

fn load_peft(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
    overlay: Option<&str>,
) -> Result<Option<LoraAdapter>> {
    if !strength.is_finite() {
        return Err(Error::Weights("non-finite LoRA strength".into()));
    }
    let shared_alpha = overlay.and_then(|_| {
        ck.components()
            .iter()
            .find_map(|comp| component_config_alpha(ck, comp))
    });
    let mut pairs = BTreeMap::<String, Pair>::new();
    for comp in ck.components() {
        let comp_alpha = if overlay.is_some() {
            shared_alpha
        } else {
            component_config_alpha(ck, comp)
        };
        for tensor in &comp.tensors {
            let Some(key) = parse_lora_key(&tensor.key) else {
                continue;
            };
            let target = normalize_target(&key.target_module);
            let pair = pairs.entry(target.clone()).or_default();
            pair.config_alpha = if overlay.is_some() {
                shared_alpha
            } else {
                comp.config
                    .get("modules")
                    .and_then(|mods| mods.get(&target))
                    .and_then(|cfg| cfg.get("alpha"))
                    .and_then(|v| v.as_f64())
                    .map(|a| a as f32)
                    .or(comp_alpha)
                    .or(pair.config_alpha)
            };
            let data = ck.read(&comp.name, &tensor.key).map_err(|e| {
                strassen::weights::describe_checkpoint_read_error(
                    ck,
                    &comp.name,
                    Some(&format!("{} {name}", overlay.unwrap_or("LoRA"))),
                    Some(&tensor.key),
                    None,
                    e,
                )
            })?;
            let vals = floats(tensor.dtype.name(), &data)
                .map_err(|e| Error::Weights(format!("decode {name} {}: {e}", tensor.key)))?;
            let invalid = || {
                Error::Weights(format!(
                    "duplicate or unsupported PEFT tensor {}",
                    tensor.key
                ))
            };
            match key.role {
                LoraTensorRole::Down if overlay.is_some() || pair.down.is_none() => {
                    pair.down = Some((tensor.shape.clone(), vals))
                }
                LoraTensorRole::Up if overlay.is_some() || pair.up.is_none() => {
                    pair.up = Some((tensor.shape.clone(), vals))
                }
                LoraTensorRole::Alpha
                    if vals.len() == 1 && (overlay.is_some() || pair.alpha.is_none()) =>
                {
                    pair.alpha = Some(vals[0])
                }
                LoraTensorRole::DoraMagnitude if overlay.is_some() || pair.dora_mag.is_none() => {
                    pair.dora_mag = Some(vals)
                }
                _ if overlay.is_some() => {}
                _ => return Err(invalid()),
            }
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    let mut layers = Vec::with_capacity(pairs.len());
    let mut adapter_format = LoraFormat::DiffusersLora;
    for (target, pair) in pairs {
        let invalid = || {
            Error::Weights(format!(
                "expected matching PEFT A/B matrices for {name} {target}"
            ))
        };
        let (ds, down) = pair.down.ok_or_else(invalid)?;
        let (us, up) = pair.up.ok_or_else(invalid)?;
        if ds.len() != 2 || us.len() != 2 || ds[0] != us[1] || ds.contains(&0) || us.contains(&0) {
            return Err(invalid());
        }
        let rank = ds[0] as usize;
        let alpha = pair.alpha.or(pair.config_alpha).unwrap_or(rank as f32);
        if !alpha.is_finite() {
            return Err(invalid());
        }
        let layer_format = if pair.dora_mag.is_some() {
            adapter_format = LoraFormat::Dora;
            LoraFormat::Dora
        } else {
            LoraFormat::DiffusersLora
        };
        layers.push(LoraLayerDelta::new(
            target,
            ds[1] as usize,
            us[0] as usize,
            rank,
            alpha,
            down,
            up,
            pair.dora_mag,
            layer_format,
        )?);
    }
    Ok(Some(LoraAdapter::from_layers(
        name,
        adapter_format,
        strength,
        layers,
    )))
}

/// Decode raw TensorFS tensor bytes (`F32` / `BF16` / `F16`) into `(shape, f32_values)`.
pub fn decode_checkpoint_tensor_f32(
    key: &str,
    dtype: &TensorFsDtype,
    raw_shape: &[u64],
    raw: &[u8],
) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape: Vec<usize> = raw_shape.iter().map(|&d| d as usize).collect();
    let expected_elems: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::Weights(format!("tensor {key:?} shape {shape:?} overflow")))?;
    let vals = floats(dtype.name(), raw)
        .map_err(|e| Error::Weights(format!("decode tensor {key:?}: {e}")))?;
    if vals.len() != expected_elems {
        return Err(Error::Weights(format!(
            "tensor {key:?} decoded {} elems != shape {shape:?} ({expected_elems})",
            vals.len()
        )));
    }
    Ok((shape, vals))
}

/// One adapter loaded from a composed TensorFS view (`model_adapters.json`).
#[derive(Debug, Clone)]
pub struct ComposedCheckpointLora {
    pub name: String,
    pub is_pdd: bool,
    pub adapter: LoraAdapter,
}

/// Load a LoRA or DoRA adapter from a single `component` of a TensorFS [`Checkpoint`], supporting
/// standard LoRA, Diffusers LoRA, and DoRA `lora_magnitude_vector` tensors while optionally
/// excluding target modules (e.g. `&["proj_out"]` for PDD overlays).
pub fn load_checkpoint_lora_component(
    ck: &Checkpoint,
    component: &str,
    name: impl Into<String>,
    strength: f32,
    exclude_targets: &[&str],
) -> Result<LoraAdapter> {
    if !strength.is_finite() {
        return Err(Error::Weights("non-finite LoRA strength".into()));
    }
    let name = name.into();
    let comp = ck
        .component(component)
        .map_err(|e| Error::Weights(format!("checkpoint missing `{component}` component: {e}")))?;
    let default_alpha = comp
        .config
        .get("lora_alpha")
        .and_then(|v| v.as_f64())
        .map(|a| a as f32);

    #[derive(Default)]
    struct ComponentPair {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        dora_mag: Option<Vec<f32>>,
        format: Option<LoraFormat>,
    }

    let mut pairs: BTreeMap<String, ComponentPair> = BTreeMap::new();
    for tensor in &comp.tensors {
        let Some(parsed) = parse_lora_key(&tensor.key) else {
            continue;
        };
        let target = canonicalize_module_key(&parsed.target_module);
        if exclude_targets.iter().any(|&ex| ex == target) {
            continue;
        }
        let raw = ck.read(component, &tensor.key).map_err(|e| {
            strassen::weights::describe_checkpoint_read_error(
                ck,
                component,
                Some(&format!("LoRA {name}")),
                Some(&tensor.key),
                None,
                e,
            )
        })?;
        let (shape, vals) =
            decode_checkpoint_tensor_f32(&tensor.key, &tensor.dtype, &tensor.shape, &raw)?;
        let entry = pairs.entry(target).or_default();
        entry.format.get_or_insert(parsed.format);
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            LoraTensorRole::DoraMagnitude => entry.dora_mag = Some(vals),
            _ => {}
        }
    }

    if pairs.is_empty() {
        return Err(Error::Weights(format!(
            "LoRA {name:?} in `{component}` contained zero valid A/B pairs"
        )));
    }
    let mut layers = Vec::with_capacity(pairs.len());
    let mut adapter_fmt = LoraFormat::StandardLora;
    for (target, pair) in pairs {
        let (ds, down) = pair.down.ok_or_else(|| {
            Error::Weights(format!(
                "LoRA {name:?} target {target:?} missing down matrix"
            ))
        })?;
        let (us, up) = pair.up.ok_or_else(|| {
            Error::Weights(format!("LoRA {name:?} target {target:?} missing up matrix"))
        })?;
        if ds.len() != 2 || us.len() != 2 || ds[0] != us[1] || ds.contains(&0) || us.contains(&0) {
            return Err(Error::Weights(format!(
                "LoRA {name:?} target {target:?} invalid shapes down={ds:?} up={us:?}"
            )));
        }
        let rank = ds[0];
        let cfg_alpha = comp
            .config
            .get("modules")
            .and_then(|m| m.get(&target))
            .and_then(|c| c.get("alpha"))
            .and_then(|v| v.as_f64())
            .map(|a| a as f32)
            .or(default_alpha);
        let alpha = pair.alpha.or(cfg_alpha).unwrap_or(rank as f32);
        let fmt = if pair.dora_mag.is_some() {
            LoraFormat::Dora
        } else {
            pair.format.unwrap_or(LoraFormat::StandardLora)
        };
        adapter_fmt = fmt;
        layers.push(LoraLayerDelta::new(
            target,
            ds[1],
            us[0],
            rank,
            alpha,
            down,
            up,
            pair.dora_mag,
            fmt,
        )?);
    }
    Ok(LoraAdapter::from_layers(
        name,
        adapter_fmt,
        strength,
        layers,
    ))
}

/// Load ordered LoRA/DoRA adapters (and optional PDD Turbo adapter) grafted into a composed
/// TensorFS view (`model_adapters.json`).
pub fn load_composed_checkpoint_loras(
    ck: &Checkpoint,
    component: &str,
    has_pdd_markers: bool,
) -> Result<Vec<ComposedCheckpointLora>> {
    #[derive(Deserialize)]
    struct ComposedGraph {
        #[serde(default)]
        layers: Vec<ComposedLayer>,
        #[serde(default)]
        adapters: Vec<ComposedRef>,
    }
    #[derive(Deserialize)]
    struct ComposedLayer {
        component: String,
        target: String,
        adapter: String,
        rank: usize,
        alpha: f64,
        strength: f64,
        #[serde(default)]
        dora: bool,
        #[serde(default)]
        kron: Option<Value>,
    }
    #[derive(Deserialize)]
    struct ComposedRef {
        #[serde(rename = "ref", default)]
        reference: String,
        strength: f64,
        #[serde(default)]
        component: String,
        #[serde(default)]
        pdd: bool,
    }

    let comp = ck.component(component).map_err(|e| {
        Error::Weights(format!(
            "composed view missing `{component}` component: {e}"
        ))
    })?;
    let graph_bytes = ck
        .asset(component, COMPOSED_ADAPTER_GRAPH_ASSET)
        .map_err(|e| {
            Error::Weights(format!(
                "composed view missing `{component}/{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}"
            ))
        })?;
    let graph: ComposedGraph = serde_json::from_slice(&graph_bytes)
        .map_err(|e| Error::Weights(format!("invalid `{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}")))?;

    let mut layers_by_alias: BTreeMap<String, Vec<&ComposedLayer>> = BTreeMap::new();
    for layer in &graph.layers {
        if layer.component != component {
            continue;
        }
        if layer.kron.is_some() {
            return Err(Error::Weights(format!(
                "composed view layer {:?} ({}) uses unsupported LoKr",
                layer.target, layer.adapter
            )));
        }
        layers_by_alias
            .entry(layer.adapter.clone())
            .or_default()
            .push(layer);
    }
    let tensor_meta: BTreeMap<&str, &tensorfs::format::Tensor> =
        comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();

    let mut ordered_aliases: Vec<(String, String, bool, f32)> = Vec::new();
    for (idx, ad) in graph.adapters.iter().enumerate() {
        if !ad.component.is_empty() && ad.component != component {
            continue;
        }
        let alias = format!("adapter_{idx}");
        if layers_by_alias.contains_key(&alias) {
            let label = if ad.reference.is_empty() {
                alias.clone()
            } else {
                ad.reference.clone()
            };
            ordered_aliases.push((alias, label, ad.pdd, ad.strength as f32));
        }
    }
    for alias in layers_by_alias.keys() {
        if !ordered_aliases.iter().any(|(a, _, _, _)| a == alias) {
            let strength = layers_by_alias[alias]
                .first()
                .map_or(1.0, |l| l.strength as f32);
            ordered_aliases.push((alias.clone(), alias.clone(), false, strength));
        }
    }

    // A composed checkpoint has one schedule and one bank of output heads.
    // Resolve active aliases before reading any factors, never last-writer-wins.
    let mut owners = ordered_aliases.iter().filter(|(_, _, is_pdd, _)| *is_pdd);
    let mut pdd_alias = owners.next().map(|(alias, ..)| alias.clone());
    if let (Some(first), Some((second, ..))) = (&pdd_alias, owners.next()) {
        return Err(Error::Weights(format!(
            "multiple PDD owners in {component}: {first} and {second}"
        )));
    }
    if has_pdd_markers && pdd_alias.is_none() {
        let candidates: Vec<&str> = ordered_aliases
            .iter()
            .filter(|(a, _, _, _)| {
                layers_by_alias
                    .get(a)
                    .is_some_and(|ls| !ls.iter().any(|l| l.target == "proj_out"))
            })
            .map(|(a, _, _, _)| a.as_str())
            .collect();
        if candidates.len() == 1 {
            pdd_alias = Some(candidates[0].to_owned());
        }
    }

    let mut out = Vec::with_capacity(ordered_aliases.len());
    for (alias, label, explicit_pdd, adapter_strength) in ordered_aliases {
        let is_pdd = explicit_pdd || pdd_alias.as_deref() == Some(alias.as_str());
        let Some(entries) = layers_by_alias.get(&alias) else {
            continue;
        };
        let mut deltas = Vec::with_capacity(entries.len());
        let mut any_dora = false;
        for entry in entries {
            let target = canonicalize_module_key(&entry.target);
            if is_pdd && target == "proj_out" {
                continue;
            }
            let read_tensor = |suffix: &str| -> Result<(Vec<usize>, Vec<f32>)> {
                // Engine grafts target.role.adapter_N.weight. Older composed
                // checkpoints may put the alias before the role.
                let role = suffix.strip_suffix(".weight").unwrap_or(suffix);
                let candidates = [
                    format!("{}.{role}.{alias}.weight", entry.target),
                    format!("{}.{}.{suffix}", entry.target, alias),
                    format!("{}.{}.{suffix}", target, alias),
                    format!("{component}.{}.{}.{suffix}", target, alias),
                ];
                let key = candidates
                    .iter()
                    .find(|k| tensor_meta.contains_key(k.as_str()))
                    .ok_or_else(|| {
                        Error::Weights(format!(
                            "composed view missing tensor for {target:?} ({alias}.{suffix})"
                        ))
                    })?;
                let meta = tensor_meta[key.as_str()];
                let raw = ck
                    .read(component, key)
                    .map_err(|e| Error::Weights(format!("read composed tensor {key:?}: {e}")))?;
                decode_checkpoint_tensor_f32(key, &meta.dtype, &meta.shape, &raw)
            };
            let (ds, down) =
                read_tensor("lora_A.weight").or_else(|_| read_tensor("lora_down.weight"))?;
            let (us, up) =
                read_tensor("lora_B.weight").or_else(|_| read_tensor("lora_up.weight"))?;
            if ds.len() != 2 || us.len() != 2 || ds[0] != us[1] || ds[0] != entry.rank {
                return Err(Error::Weights(format!(
                    "composed view {target:?} ({alias}) shape mismatch: down={ds:?} up={us:?} rank={}",
                    entry.rank
                )));
            }
            let dora_mag = if entry.dora {
                any_dora = true;
                Some(read_tensor("lora_magnitude_vector")?.1)
            } else {
                None
            };
            let fmt = if dora_mag.is_some() {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            let eff_alpha = if adapter_strength.abs() > 1e-12 {
                (entry.alpha * entry.strength / f64::from(adapter_strength)) as f32
            } else {
                entry.alpha as f32
            };
            deltas.push(LoraLayerDelta::new(
                target, ds[1], us[0], entry.rank, eff_alpha, down, up, dora_mag, fmt,
            )?);
        }
        if !deltas.is_empty() {
            let fmt = if any_dora {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            let strength = if adapter_strength.is_finite() && adapter_strength != 0.0 {
                adapter_strength
            } else {
                1.0
            };
            out.push(ComposedCheckpointLora {
                name: label.clone(),
                is_pdd,
                adapter: LoraAdapter::from_layers(label, fmt, strength, deltas),
            });
        }
    }
    Ok(out)
}

/// Canonical tensor key for Fun-Acc per-step PDD output heads (`[steps, out_c, hidden_dim]`).
pub const PDD_HEADS_KEY: &str = "transformer.proj_out.heads";

/// Weight slot name holding per-step bound PDD output heads (`pdd_head.0..{steps-1}.weight`).
pub const PDD_SLOT: &str = "pdd";

/// Parsed `pdd_config.json` schedule and head tensor shape for a Fun-Acc PDD overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PddPlan {
    pub steps: usize,
    pub sigmas: Vec<f64>,
    pub heads_shape: [usize; 3],
}

/// Loaded Fun-Acc PDD overlay (`pdd_config.json` + stacked BF16 `heads` + LoRA excluding `proj_out`).
#[derive(Debug, Clone)]
pub struct LoadedPddOverlay {
    pub plan: PddPlan,
    pub heads: HostTensor,
    pub lora: Arc<LoraSet>,
}

/// Loaded composed adapter view (`model_adapters.json`) carrying an optional PDD overlay + LoRAs.
#[derive(Debug, Clone, Default)]
pub struct LoadedComposedPddAdapters {
    pub pdd: Option<LoadedPddOverlay>,
    pub loras: Vec<(String, Arc<LoraSet>)>,
}

/// Parse a `pdd_config.json` asset into a validated [`PddPlan`].
pub fn read_pdd_plan(raw_json: &[u8]) -> Result<PddPlan> {
    #[derive(Deserialize)]
    struct RawPdd {
        pdd_num_steps: usize,
        #[serde(default = "default_one")]
        pdd_block_size: usize,
        pdd_sigmas: Vec<f64>,
    }
    fn default_one() -> usize {
        1
    }
    let parsed: RawPdd = serde_json::from_slice(raw_json)
        .map_err(|e| Error::Weights(format!("invalid pdd_config.json: {e}")))?;
    if parsed.pdd_num_steps == 0
        || parsed.pdd_num_steps.checked_add(1) != Some(parsed.pdd_sigmas.len())
        || parsed.pdd_block_size != 1
    {
        return Err(Error::Weights(format!(
            "pdd_config.json has {} sigmas for {} steps (block_size={})",
            parsed.pdd_sigmas.len(),
            parsed.pdd_num_steps,
            parsed.pdd_block_size
        )));
    }
    Ok(PddPlan {
        steps: parsed.pdd_num_steps,
        sigmas: parsed.pdd_sigmas,
        heads_shape: [parsed.pdd_num_steps, 64, 4096],
    })
}

/// Returns `true` when `ck` carries Fun-Acc PDD markers (`proj_out.heads` or `pdd_config.json`).
pub fn checkpoint_has_pdd_markers(ck: &Checkpoint) -> bool {
    let Some(tf) = ck.header().component("transformer") else {
        return false;
    };
    tf.tensors
        .iter()
        .any(|t| t.key == "proj_out.heads" || t.key == PDD_HEADS_KEY)
        || tf.assets.contains_key("pdd_config.json")
        || tf.assets.contains_key("transformer/pdd_config.json")
}

fn read_pdd_heads_from_checkpoint(ck: &Checkpoint) -> Result<HostTensor> {
    let comp = ck
        .component("transformer")
        .map_err(|e| Error::Weights(format!("PDD checkpoint missing `transformer`: {e}")))?;
    let t = comp
        .tensors
        .iter()
        .find(|t| t.key == "proj_out.heads" || t.key == PDD_HEADS_KEY)
        .ok_or_else(|| {
            Error::Weights(format!(
                "PDD checkpoint missing heads tensor ({PDD_HEADS_KEY:?} or \"proj_out.heads\")"
            ))
        })?;
    let raw = ck
        .read("transformer", &t.key)
        .map_err(|e| Error::Weights(format!("read PDD heads {:?}: {e}", t.key)))?;
    let (shape, vals) = decode_checkpoint_tensor_f32(&t.key, &t.dtype, &t.shape, &raw)?;
    if shape.len() != 3 || shape.contains(&0) {
        return Err(Error::Weights(format!(
            "{:?}: expected non-empty 3D [steps, out_c, hidden_dim], got {shape:?}",
            t.key
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::Weights(
            "PDD output heads contain non-finite weights".into(),
        ));
    }
    HostTensor::from_f32_as(&vals, shape, DType::Bf16)
        .map_err(|e| Error::Weights(e.to_string()))
}

fn read_pdd_plan_from_checkpoint(ck: &Checkpoint) -> Result<PddPlan> {
    for candidate in ["pdd_config.json", "transformer/pdd_config.json"] {
        if let Ok(raw) = ck.asset("transformer", candidate) {
            return read_pdd_plan(&raw);
        }
    }
    for comp in ck.components() {
        for candidate in ["pdd_config.json", "transformer/pdd_config.json"] {
            if comp.assets.contains_key(candidate) {
                let raw = ck.asset(&comp.name, candidate).map_err(|e| {
                    Error::Weights(format!("read `{}/{candidate}`: {e}", comp.name))
                })?;
                return read_pdd_plan(&raw);
            }
        }
    }
    Err(Error::Weights(
        "PDD checkpoint missing required asset `transformer/pdd_config.json`".into(),
    ))
}

/// Load a standalone Fun-Acc PDD overlay (`pdd_config.json` + `proj_out.heads` + LoRA excluding
/// `proj_out`) from a TensorFS [`Checkpoint`].
pub fn load_pdd_overlay_from_checkpoint(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> Result<LoadedPddOverlay> {
    let mut plan = read_pdd_plan_from_checkpoint(ck)?;
    let heads = read_pdd_heads_from_checkpoint(ck)?;
    let shape = heads.shape();
    if shape[0] != plan.steps {
        return Err(Error::Weights(format!(
            "PDD heads step count ({}) != plan steps ({})",
            shape[0], plan.steps
        )));
    }
    plan.heads_shape = [shape[0], shape[1], shape[2]];
    let adapter = load_checkpoint_lora_component(ck, "transformer", name, strength, &["proj_out"])?;
    Ok(LoadedPddOverlay {
        plan,
        heads,
        lora: Arc::new(LoraSet::empty().with_adapter(adapter)),
    })
}

/// Load grafted LoRA/DoRA adapters (and optional PDD overlay) from a composed TensorFS view.
pub fn load_composed_pdd_adapters(ck: &Checkpoint) -> Result<LoadedComposedPddAdapters> {
    let has_pdd = checkpoint_has_pdd_markers(ck);
    let loaded = load_composed_checkpoint_loras(ck, "transformer", has_pdd)?;
    let mut out = LoadedComposedPddAdapters::default();
    for item in loaded {
        let lora = Arc::new(LoraSet::empty().with_adapter(item.adapter));
        if item.is_pdd {
            let mut plan = read_pdd_plan_from_checkpoint(ck)?;
            let heads = read_pdd_heads_from_checkpoint(ck)?;
            let hs = heads.shape();
            if hs[0] != plan.steps {
                return Err(Error::Weights(format!(
                    "PDD heads step count ({}) != plan steps ({})",
                    hs[0], plan.steps
                )));
            }
            plan.heads_shape = [hs[0], hs[1], hs[2]];
            out.pdd = Some(LoadedPddOverlay { plan, heads, lora });
        } else {
            out.loras.push((item.name, lora));
        }
    }
    if has_pdd && out.pdd.is_none() {
        return Err(Error::Weights(
            "composed view carries PDD markers but no matching PDD LoRA adapter could be resolved"
                .into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
    };

    #[test]
    fn failed_swap_preserves_active_stack_and_eviction_order() {
        let mut cache = AdapterStackCache::new(1);
        let mut active = ("a", 1);
        assert!(cache.swap(&mut active, "b", || Err("absent")).is_err());
        assert_eq!(active, ("a", 1));
        assert_eq!(cache.swap(&mut active, "b", || Ok::<_, ()>(2)), Ok(false));
        assert_eq!(cache.swap(&mut active, "a", || Err(())), Ok(true));
        assert_eq!(active, ("a", 1));
        cache.stash("c", 3);
        assert_eq!(cache.take(&"b"), None);
        assert_eq!(cache.take(&"c"), Some(3));
    }

    #[test]
    fn checkpoint_component_tokenizer_and_module_alpha() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let obj = store.put_bytes(&vec![0; 4096 + 8]).unwrap();
        let matrix = |key: &str, shape: Vec<u64>, offset| Tensor {
            key: key.into(),
            shape,
            dtype: Dtype::F32,
            body: Body::Data(Location {
                chunk: 0,
                offset,
                length: 8,
            }),
        };
        let mut config = Config::new();
        config.insert("lora_alpha".into(), serde_json::json!(6.));
        config.insert(
            "modules".into(),
            serde_json::json!({"linear":{"alpha":12.}}),
        );
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config,
            tensors: vec![
                matrix("linear.lora_A.weight", vec![1, 2], 0),
                matrix("linear.lora_B.weight", vec![2, 1], 4096),
            ],
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap());
        let lora = load_peft_lora_from_checkpoint("linear", &ck, -0.5, str::to_owned)
            .unwrap()
            .unwrap();
        let set = strassen::adapter::LoraSet::empty().with_adapter(lora);
        assert_eq!(set.deltas_for("linear")[0].effective_scale, -6.);
        let overlay = load_peft_overlay("linear", &ck, -0.5, str::to_owned, "test")
            .unwrap()
            .unwrap();
        let set = strassen::adapter::LoraSet::empty().with_adapter(overlay);
        assert_eq!(set.deltas_for("linear")[0].effective_scale, -3.);
        let mut weights = crate::WeightSlots::new();
        let tok = Arc::new(
            strassen::internal::tokenizer::Tokenizer::from_whitespace_vocab(&["required"]),
        );
        weights.insert_resource("tokenizer", Arc::clone(&tok));
        assert!(Arc::ptr_eq(
            &tok,
            &crate::load_checkpoint_tokenizer(&ck, &weights, "model", Some("required")).unwrap()
        ));
        assert!(crate::load_checkpoint_tokenizer(&ck, &weights, "model", Some("absent")).is_err());
        let harness = crate::LocalRunHarness::new();
        assert!(
            crate::open_component_loader(
                &harness.engine,
                &ck,
                "absent",
                strassen::adapter::QuantPolicy::auto()
            )
            .is_err()
        );
    }

    #[test]
    fn peft_loader_supports_adapter_config_alpha_int_alpha_and_dora_magnitude() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let mut chunk = vec![0u8; 4096 * 4];
        // offset 0: down [1, 2] F32 = [1.0, 2.0]
        for (i, v) in [1.0f32, 2.0].into_iter().enumerate() {
            chunk[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // offset 4096: up [2, 1] F32 = [3.0, 4.0]
        for (i, v) in [3.0f32, 4.0].into_iter().enumerate() {
            chunk[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // offset 8192: dora magnitude [2] F32 = [0.5, 1.5]
        for (i, v) in [0.5f32, 1.5].into_iter().enumerate() {
            chunk[8192 + i * 4..8192 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        // offset 12288: I32 alpha scalar = 8
        chunk[12288..12292].copy_from_slice(&8i32.to_le_bytes());
        let obj = store.put_bytes(&chunk).unwrap();
        let cfg_obj = store.put_bytes(br#"{"lora_alpha": 16}"#).unwrap();

        let make_t = |key: &str, dtype: Dtype, shape: Vec<u64>, offset: u64, length: u64| Tensor {
            key: key.into(),
            shape,
            dtype,
            body: Body::Data(Location {
                chunk: 0,
                offset,
                length,
            }),
        };

        let mut assets = BTreeMap::new();
        assets.insert("adapter_config.json".into(), cfg_obj);
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config: Config::new(),
            tensors: vec![
                make_t("proj_a.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
                make_t("proj_a.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
                make_t(
                    "proj_a.lora_magnitude_vector.weight",
                    Dtype::F32,
                    vec![2],
                    8192,
                    8,
                ),
                make_t("proj_b.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
                make_t("proj_b.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
                make_t("proj_b.alpha", Dtype::I32, vec![1], 12288, 4),
            ],
            assets,
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap());

        let lora = load_peft_lora_from_checkpoint("plate", &ck, 0.5, str::to_owned)
            .unwrap()
            .unwrap();
        assert_eq!(lora.format, LoraFormat::Dora);
        let set = LoraSet::empty().with_adapter(lora);
        assert!(set.has_dora());
        // `proj_a` falls back to `adapter_config.json` lora_alpha=16 -> 0.5 * 16 / 1 = 8.0
        assert_eq!(set.deltas_for("proj_a")[0].effective_scale, 8.0);
        // `proj_b` uses I32 scalar tensor alpha=8 -> 0.5 * 8 / 1 = 4.0
        assert_eq!(set.deltas_for("proj_b")[0].effective_scale, 4.0);
    }

    #[test]
    fn composed_view_requires_adapter_strength_and_rejects_retired_scale() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let mut chunk = vec![0u8; 4096 * 2];
        for (i, v) in [1.0f32, 2.0].into_iter().enumerate() {
            chunk[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [3.0f32, 4.0].into_iter().enumerate() {
            chunk[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let obj = store.put_bytes(&chunk).unwrap();
        let make_ck = |graph: Value| {
            let graph_obj = store
                .put_bytes(&serde_json::to_vec(&graph).unwrap())
                .unwrap();
            let mut assets = BTreeMap::new();
            assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_obj);
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "1", "Transformer"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "proj_a.lora_A.adapter_0.weight".into(),
                        shape: vec![1, 2],
                        dtype: Dtype::F32,
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 8,
                        }),
                    },
                    Tensor {
                        key: "proj_a.lora_B.adapter_0.weight".into(),
                        shape: vec![2, 1],
                        dtype: Dtype::F32,
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 4096,
                            length: 8,
                        }),
                    },
                ],
                assets,
                ..Default::default()
            };
            let header =
                Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap())
        };

        let layer = serde_json::json!({
            "component": "transformer",
            "target": "proj_a",
            "adapter": "adapter_0",
            "rank": 1,
            "alpha": 2.0,
            "strength": 0.75
        });

        // Current graph with `strength` loads cleanly.
        let ok_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/look@0.1.0", "strength": 0.75, "component": "transformer"}],
            "layers": [layer.clone()]
        }));
        let loaded = load_composed_checkpoint_loras(&ok_ck, "transformer", false).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!((loaded[0].adapter.strength - 0.75).abs() < 1e-6);

        // Legacy graph with `scale` (missing `strength`) fails loudly instead of defaulting to 0.0.
        let bad_ck = make_ck(serde_json::json!({
            "adapters": [{"ref": "a/look@0.1.0", "scale": 0.75, "component": "transformer"}],
            "layers": [layer]
        }));
        let err = load_composed_checkpoint_loras(&bad_ck, "transformer", false).unwrap_err();
        assert!(
            err.to_string().contains("strength"),
            "missing `strength` must fail loudly, got: {err}"
        );
    }
}
