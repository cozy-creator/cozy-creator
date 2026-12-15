//! MOSS-Image PEFT / Diffusers / Kohya LoRA and Cozy composed adapter view (`model_adapters.json`)
//! checkpoint loaders.
//!
//! Supports:
//! - Standalone PEFT / Diffusers / Kohya LoRA checkpoints targeting `"transformer"` (e.g.
//!   `chinoll/moss-image-edit` bound on `edit_lora`, plus caller LoRAs), honoring both per-tensor
//!   `.alpha` / `.lora_alpha` scalar tensors and component config / `adapter_config.json`
//!   `lora_alpha` (falling back to `rank` when omitted).
//! - Cozy composed adapter views (`transformer/model_adapters.json` created by `--lora ...`),
//!   loading every grafted `adapter_N` with its exact `rank`, `alpha`, `strength`, and optional
//!   DoRA magnitude vector.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraTensorRole, parse_lora_key,
};
use strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen_components::fixture::convert_bytes_to_f32;
use tensorfs::format::{Component, config_json};
use tensorfs::store::Checkpoint;

fn component_has_moss_lora_payload(comp: &Component) -> bool {
    comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)
        || comp.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
}

/// Resolve the TensorFS component carrying MOSS-Image LoRA factors or a composed adapter view
/// (`model_adapters.json`).
///
/// Preference order:
/// 1. `"transformer"` when present and carrying LoRA tensors / `model_adapters.json` (handles
///    composed views and control LoRAs such as `thedeoxen/moss-image-*-controlnet@0.1.0`, whose
///    empty `"model"` component holds only workflow JSON).
/// 2. `"model"` when present and carrying LoRA tensors / `model_adapters.json` (handles
///    standalone LoRA checkpoints such as `chinoll/moss-image-edit@0.1.0`, which store all 504
///    `moss-edit-lora` factors under `"model"`).
/// 3. First remaining component containing LoRA tensors / `model_adapters.json`.
pub fn resolve_moss_lora_component(checkpoint: &Checkpoint) -> Option<&Component> {
    let hdr = checkpoint.header();
    for preferred in ["transformer", "model"] {
        if let Some(comp) = hdr.component(preferred)
            && component_has_moss_lora_payload(comp)
        {
            return Some(comp);
        }
    }
    hdr.components()
        .iter()
        .find(|comp| component_has_moss_lora_payload(comp))
}

#[derive(Debug, Deserialize)]
struct ComposedAdapterGraph {
    #[serde(default)]
    layers: Vec<ComposedAdapterLayer>,
    #[serde(default)]
    adapters: Vec<ComposedAdapterRef>,
}

#[derive(Debug, Deserialize)]
struct ComposedAdapterLayer {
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

#[derive(Debug, Deserialize)]
struct ComposedAdapterRef {
    #[serde(rename = "ref", default)]
    reference: String,
    #[serde(default)]
    scale: f64,
    #[serde(default)]
    component: String,
}

fn decode_lora_tensor_f32(dtype_name: &str, raw: &[u8]) -> strassen::Result<Vec<f32>> {
    match dtype_name {
        "F64" | "f64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(strassen::Error::Weights(format!(
                    "F64 tensor byte length {} is not a multiple of 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b) as f32)
                .collect())
        }
        "I32" | "i32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(strassen::Error::Weights(format!(
                    "I32 tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b) as f32)
                .collect())
        }
        "I64" | "i64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(strassen::Error::Weights(format!(
                    "I64 tensor byte length {} is not a multiple of 8",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b) as f32)
                .collect())
        }
        other => convert_bytes_to_f32(other, raw)
            .map_err(|e| strassen::Error::Weights(e.to_string())),
    }
}

/// Load all grafted LoRA adapters from a Cozy composed adapter view (`transformer/model_adapters.json`).
///
/// Each adapter's recorded strength is multiplied by `strength_scale` (pass `1.0` to preserve the
/// exact composed strengths).
pub fn load_moss_composed_view_loras(
    checkpoint: &Checkpoint,
    strength_scale: f32,
) -> strassen::Result<Vec<LoraAdapter>> {
    if !strength_scale.is_finite() {
        return Err(strassen::Error::Weights(format!(
            "MOSS-Image composed LoRA view: non-finite strength scale {strength_scale}"
        )));
    }
    let comp = resolve_moss_lora_component(checkpoint)
        .filter(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
        .or_else(|| checkpoint.header().component("transformer"))
        .ok_or_else(|| {
            strassen::Error::Weights(
                "MOSS-Image composed adapter view missing 'transformer'/'model' LoRA component"
                    .to_owned(),
            )
        })?;
    let comp_name = comp.name.as_str();
    let graph_bytes = checkpoint
        .asset(comp_name, COMPOSED_ADAPTER_GRAPH_ASSET)
        .map_err(|e| {
            strassen::Error::Weights(format!(
                "MOSS-Image composed adapter view missing '{comp_name}/{COMPOSED_ADAPTER_GRAPH_ASSET}': {e}"
            ))
        })?;
    let graph: ComposedAdapterGraph = serde_json::from_slice(&graph_bytes).map_err(|e| {
        strassen::Error::Weights(format!(
            "invalid `{COMPOSED_ADAPTER_GRAPH_ASSET}` in MOSS-Image composed view: {e}"
        ))
    })?;

    let mut layers_by_alias: BTreeMap<String, Vec<&ComposedAdapterLayer>> = BTreeMap::new();
    for layer in &graph.layers {
        if layer.component != comp_name && layer.component != "transformer" {
            continue;
        }
        if layer.kron.is_some() {
            return Err(strassen::Error::Weights(format!(
                "MOSS-Image composed view layer {:?} ({}) uses LoKr which is not supported by MossImagePipeline",
                layer.target, layer.adapter
            )));
        }
        layers_by_alias
            .entry(layer.adapter.clone())
            .or_default()
            .push(layer);
    }
    if layers_by_alias.is_empty() {
        return Err(strassen::Error::Weights(
            "MOSS-Image composed adapter view contains no 'transformer' LoRA layers".into(),
        ));
    }

    let tensor_meta: BTreeMap<&str, &tensorfs::format::Tensor> =
        comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();

    let mut ordered_aliases: Vec<(String, String, f32)> = Vec::new();
    for (idx, ad) in graph.adapters.iter().enumerate() {
        if !ad.component.is_empty() && ad.component != comp_name && ad.component != "transformer" {
            continue;
        }
        let alias = format!("adapter_{idx}");
        if layers_by_alias.contains_key(&alias) {
            ordered_aliases.push((alias, ad.reference.clone(), ad.scale as f32));
        }
    }
    for alias in layers_by_alias.keys() {
        if !ordered_aliases.iter().any(|(a, _, _)| a == alias) {
            let strength = layers_by_alias[alias]
                .first()
                .map_or(1.0, |l| l.strength as f32);
            ordered_aliases.push((alias.clone(), alias.clone(), strength));
        }
    }

    let mut out = Vec::with_capacity(ordered_aliases.len());
    for (alias, reference, fallback_strength) in ordered_aliases {
        let Some(entries) = layers_by_alias.get(&alias) else {
            continue;
        };
        let raw_strength = entries
            .first()
            .map_or(fallback_strength, |l| l.strength as f32);
        let eff_strength = raw_strength * strength_scale;
        if !eff_strength.is_finite() {
            return Err(strassen::Error::Weights(format!(
                "MOSS-Image composed adapter {alias:?} has non-finite strength {eff_strength}"
            )));
        }

        let mut layer_deltas = Vec::with_capacity(entries.len());
        let mut adapter_format = LoraFormat::StandardLora;
        for entry in entries {
            let a_key = format!("{}.lora_A.{alias}.weight", entry.target);
            let b_key = format!("{}.lora_B.{alias}.weight", entry.target);
            let a_t = tensor_meta.get(a_key.as_str()).ok_or_else(|| {
                strassen::Error::Weights(format!(
                    "MOSS-Image composed view missing grafted tensor {a_key:?}"
                ))
            })?;
            let b_t = tensor_meta.get(b_key.as_str()).ok_or_else(|| {
                strassen::Error::Weights(format!(
                    "MOSS-Image composed view missing grafted tensor {b_key:?}"
                ))
            })?;
            let a_raw = checkpoint.read(comp_name, &a_key).map_err(|e| {
                strassen::Error::Weights(format!("read composed tensor {a_key:?}: {e}"))
            })?;
            let b_raw = checkpoint.read(comp_name, &b_key).map_err(|e| {
                strassen::Error::Weights(format!("read composed tensor {b_key:?}: {e}"))
            })?;
            let a_vals = decode_lora_tensor_f32(a_t.dtype.name(), &a_raw)?;
            let b_vals = decode_lora_tensor_f32(b_t.dtype.name(), &b_raw)?;
            let a_shape: Vec<usize> = a_t.shape.iter().map(|&d| d as usize).collect();
            let b_shape: Vec<usize> = b_t.shape.iter().map(|&d| d as usize).collect();
            if a_shape.len() != 2 || b_shape.len() != 2 {
                return Err(strassen::Error::Weights(format!(
                    "MOSS-Image composed LoRA target {:?} ({alias}): expected 2D A/B shapes, got {a_shape:?} and {b_shape:?}",
                    entry.target
                )));
            }
            let (rank, in_features) = (a_shape[0], a_shape[1]);
            let out_features = b_shape[0];
            if b_shape[1] != rank || (entry.rank > 0 && entry.rank != rank) {
                return Err(strassen::Error::Weights(format!(
                    "MOSS-Image composed LoRA target {:?} ({alias}): rank mismatch A={a_shape:?} B={b_shape:?} declared={}",
                    entry.target, entry.rank
                )));
            }
            let dora_mag = if entry.dora {
                let m_key = format!("{}.lora_magnitude_vector.{alias}.weight", entry.target);
                let m_t = tensor_meta.get(m_key.as_str()).ok_or_else(|| {
                    strassen::Error::Weights(format!(
                        "MOSS-Image composed DoRA view missing magnitude tensor {m_key:?}"
                    ))
                })?;
                let m_raw = checkpoint.read(comp_name, &m_key).map_err(|e| {
                    strassen::Error::Weights(format!("read composed DoRA tensor {m_key:?}: {e}"))
                })?;
                let m_vals = decode_lora_tensor_f32(m_t.dtype.name(), &m_raw)?;
                adapter_format = LoraFormat::Dora;
                Some(m_vals)
            } else {
                None
            };
            let layer_fmt = if dora_mag.is_some() {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            layer_deltas.push(LoraLayerDelta::new(
                entry.target.clone(),
                in_features,
                out_features,
                rank,
                entry.alpha as f32,
                a_vals,
                b_vals,
                dora_mag,
                layer_fmt,
            )?);
        }

        let adapter_name = if reference.is_empty() {
            format!("composed:{alias}")
        } else {
            format!("composed:{alias}:{reference}")
        };
        out.push(LoraAdapter::from_layers(
            adapter_name,
            adapter_format,
            eff_strength,
            layer_deltas,
        ));
    }

    Ok(out)
}

/// Load a standalone MOSS-Image PEFT / Diffusers / Kohya LoRA from a TensorFS [`Checkpoint`]'s
/// LoRA component (`"transformer"` or `"model"`, e.g. `chinoll/moss-image-edit@0.1.0` which stores
/// its 504 `moss-edit-lora` factors under `"model"`, or caller / control LoRAs).
///
/// Honors per-tensor `.alpha` / `.lora_alpha` first, then `moss-edit-lora` per-module
/// `modules.<target>.alpha`, then component config `lora_alpha` (or `adapter_config.json` asset
/// `lora_alpha`), falling back to `rank` when omitted. If the checkpoint is a single-adapter Cozy
/// composed view (`model_adapters.json`), loads that adapter transparently; for multi-adapter
/// composed views use [`load_moss_loras_from_checkpoint`].
pub fn load_moss_lora_from_checkpoint(
    checkpoint: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> strassen::Result<LoraAdapter> {
    let adapter_name = name.into();
    if !strength.is_finite() {
        return Err(strassen::Error::Weights(format!(
            "MOSS-Image LoRA {adapter_name:?}: non-finite strength {strength}"
        )));
    }
    let comp = resolve_moss_lora_component(checkpoint).ok_or_else(|| {
        let names: Vec<&str> = checkpoint
            .header()
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        strassen::Error::Weights(format!(
            "MOSS-Image LoRA {adapter_name:?} has no component with LoRA factors or composed adapter graph (components={names:?})"
        ))
    })?;
    let comp_name = comp.name.as_str();

    if comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET) {
        let mut adapters = load_moss_composed_view_loras(checkpoint, strength)?;
        if adapters.len() == 1 {
            return Ok(adapters.remove(0));
        }
        return Err(strassen::Error::Weights(format!(
            "MOSS-Image composed view {adapter_name:?} contains {} adapters; use load_moss_loras_from_checkpoint",
            adapters.len()
        )));
    }

    let cfg_json: Value = serde_json::from_slice(&config_json(&comp.config))
        .unwrap_or_else(|_| Value::Object(Default::default()));
    let qualified_adapter_cfg = format!("{comp_name}/adapter_config.json");
    let config_alpha = cfg_json
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .or_else(|| {
            for asset_name in ["adapter_config.json", qualified_adapter_cfg.as_str()] {
                if let Ok(bytes) = checkpoint.asset(comp_name, asset_name)
                    && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Some(a) = val.get("lora_alpha").and_then(Value::as_f64)
                {
                    return Some(a as f32);
                }
            }
            None
        });
    let module_alphas = cfg_json.get("modules").and_then(Value::as_object);

    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        dora_mag: Option<Vec<f32>>,
        format: LoraFormat,
    }

    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    for t in &comp.tensors {
        let Some(parsed) = parse_lora_key(&t.key) else {
            continue;
        };
        let raw = checkpoint
            .read(comp_name, &t.key)
            .map_err(|e| strassen::Error::Weights(format!("read {comp_name}/{}: {e}", t.key)))?;
        let vals = decode_lora_tensor_f32(t.dtype.name(), &raw)
            .map_err(|e| strassen::Error::Weights(format!("decode {}: {e}", t.key)))?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let entry = partials.entry(parsed.target_module).or_insert(Partial {
            down: None,
            up: None,
            alpha: None,
            dora_mag: None,
            format: parsed.format,
        });
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            LoraTensorRole::DoraMagnitude => {
                entry.dora_mag = Some(vals);
                entry.format = LoraFormat::Dora;
            }
            _ => {}
        }
    }

    if partials.is_empty() {
        return Err(strassen::Error::Weights(format!(
            "MOSS-Image LoRA {adapter_name:?}: checkpoint 'transformer' component has no LoRA factors"
        )));
    }

    let mut layers = Vec::with_capacity(partials.len());
    let mut adapter_format = LoraFormat::DiffusersLora;
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            strassen::Error::Weights(format!(
                "MOSS-Image LoRA {adapter_name:?} target {target:?} has no stored lora_A/lora_down factor"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            strassen::Error::Weights(format!(
                "MOSS-Image LoRA {adapter_name:?} target {target:?} has no stored lora_B/lora_up factor"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(strassen::Error::Weights(format!(
                "MOSS-Image LoRA {adapter_name:?} target {target:?} has invalid factor shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let per_module_alpha = module_alphas
            .and_then(|mods| mods.get(&target))
            .and_then(|m| m.get("alpha"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let alpha = p
            .alpha
            .or(per_module_alpha)
            .or(config_alpha)
            .unwrap_or(rank as f32);
        let layer_fmt = if p.dora_mag.is_some() {
            adapter_format = LoraFormat::Dora;
            LoraFormat::Dora
        } else {
            p.format
        };
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            p.dora_mag,
            layer_fmt,
        )?);
    }

    Ok(LoraAdapter::from_layers(
        adapter_name,
        adapter_format,
        strength,
        layers,
    ))
}

/// Load one or more MOSS-Image LoRA adapters from a TensorFS [`Checkpoint`]'s resolved LoRA
/// component (`"transformer"` or `"model"`), transparently handling both Cozy composed views
/// (`model_adapters.json`) and standalone PEFT / Diffusers / Kohya / `moss-edit-lora` checkpoints.
pub fn load_moss_loras_from_checkpoint(
    checkpoint: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> strassen::Result<Vec<LoraAdapter>> {
    let is_composed = resolve_moss_lora_component(checkpoint)
        .is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET));
    if is_composed {
        load_moss_composed_view_loras(checkpoint, strength)
    } else {
        Ok(vec![load_moss_lora_from_checkpoint(
            checkpoint, name, strength,
        )?])
    }
}
