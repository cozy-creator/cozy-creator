//! Shared runtime/baked LoRA overlay guards and TensorFS LoRA slot resolution
//! (`strassen::toolkit::lora`, `cr-402`).
//!
//! Replaces copy-pasted per-plugin LoRA checkpoint parsing, target-key prefix normalization,
//! active-adapter diffing, and manual save/restore blocks around per-stage or mode-specific
//! LoRAs (turbo, detailing, restore, control, and plate overlays).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;
use tensorfs::format::{Component, config_json};
use tensorfs::store::Checkpoint;

use crate::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, f16_bits_to_f32,
    parse_lora_key,
};
use crate::ctx::StepCtx;
use crate::raw_weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use crate::{Error, Result};

const COMPOSED_VIEW_COMPONENTS: &[&str] =
    &["transformer", "unet", "text_encoder", "text_encoder_2"];

// ============================================================================
// Pure Checkpoint -> LoraSet Resolution
// ============================================================================

/// Canonical IEEE-754 bit encoding for a strength multiplier (`-0.0` normalized to `+0.0`).
#[inline]
pub fn canonical_strength_bits(strength: f32) -> u32 {
    if strength == 0.0 {
        0.0_f32.to_bits()
    } else {
        strength.to_bits()
    }
}

/// One bound LoRA / adapter checkpoint slot paired with its requested strength multiplier.
#[derive(Clone)]
pub struct LoraSlotSpec {
    pub slot_name: String,
    pub checkpoint: Arc<Checkpoint>,
    pub strength: f32,
}

impl LoraSlotSpec {
    pub fn new(
        slot_name: impl Into<String>,
        checkpoint: Arc<Checkpoint>,
        strength: f32,
    ) -> Self {
        Self {
            slot_name: slot_name.into(),
            checkpoint,
            strength,
        }
    }

    /// Deterministic cache key identifying this slot, checkpoint content digest, and strength.
    pub fn active_key(&self) -> ActiveLoraKey {
        ActiveLoraKey::new(
            self.slot_name.clone(),
            self.checkpoint.id().sha256.clone(),
            self.strength,
        )
    }
}

impl std::fmt::Debug for LoraSlotSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraSlotSpec")
            .field("slot_name", &self.slot_name)
            .field("sha256", &self.checkpoint.id().sha256)
            .field("strength", &self.strength)
            .finish()
    }
}

/// Deterministic fingerprint of one active LoRA checkpoint slot for warm-session diffing and
/// CUDA-graph invalidation (`active_keys != requested_keys`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActiveLoraKey {
    pub slot_name: String,
    pub sha256: String,
    pub strength_bits: u32,
}

impl ActiveLoraKey {
    pub fn new(slot_name: impl Into<String>, sha256: impl Into<String>, strength: f32) -> Self {
        Self {
            slot_name: slot_name.into(),
            sha256: sha256.into(),
            strength_bits: canonical_strength_bits(strength),
        }
    }

    /// Reconstructed strength multiplier.
    #[inline]
    pub fn strength(&self) -> f32 {
        f32::from_bits(self.strength_bits)
    }
}

/// Parsing and target-key normalization options for [`resolve_lora_slots`] and
/// [`load_lora_checkpoint`].
#[derive(Debug, Clone)]
pub struct LoraLoadOptions {
    /// Leading module-path prefixes stripped in order from parsed LoRA target keys.
    pub strip_prefixes: Vec<String>,
    /// Component names whose parsed target keys are qualified as `<component>.<target>`
    /// (e.g., `"text_encoder"`, `"text_encoder_2"` for multi-component SDXL LoRAs).
    pub qualify_components: Vec<String>,
    /// Optional allowlist of TensorFS component names to inspect (`None` inspects all
    /// LoRA-carrying components).
    pub components: Option<Vec<String>>,
    /// When `true`, fail with [`Error::Weights`] if a requested slot contains zero LoRA tensors
    /// or composed-view layers; when `false`, non-LoRA companion slots are skipped cleanly.
    pub strict_empty: bool,
}

impl Default for LoraLoadOptions {
    fn default() -> Self {
        Self {
            strip_prefixes: vec![
                "diffusion_model.".to_owned(),
                "transformer.".to_owned(),
                "base_model.model.".to_owned(),
                "model.".to_owned(),
            ],
            qualify_components: vec!["text_encoder".to_owned(), "text_encoder_2".to_owned()],
            components: None,
            strict_empty: false,
        }
    }
}

impl LoraLoadOptions {
    /// Strict options requiring every supplied slot to carry at least one LoRA layer.
    pub fn strict() -> Self {
        Self {
            strict_empty: true,
            ..Self::default()
        }
    }

    /// Restrict LoRA extraction to an explicit list of TensorFS component names.
    pub fn with_components(
        mut self,
        components: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.components = Some(components.into_iter().map(Into::into).collect());
        self
    }

    /// Override the leading module-key prefixes stripped during normalization.
    pub fn with_strip_prefixes(
        mut self,
        prefixes: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.strip_prefixes = prefixes.into_iter().map(Into::into).collect();
        self
    }

    /// Control whether empty/non-LoRA slots fail loudly (`true`) or are skipped (`false`).
    #[inline]
    pub fn with_strict_empty(mut self, strict: bool) -> Self {
        self.strict_empty = strict;
        self
    }

    fn allows_component(&self, comp_name: &str) -> bool {
        match &self.components {
            Some(allowed) => allowed.iter().any(|c| c == comp_name),
            None => true,
        }
    }

    fn normalize_target(&self, comp_name: &str, raw_target: &str) -> String {
        let mut target = raw_target;
        for prefix in &self.strip_prefixes {
            if let Some(stripped) = target.strip_prefix(prefix.as_str()) {
                target = stripped;
            }
        }
        if self.qualify_components.iter().any(|c| c == comp_name) {
            let prefix = format!("{comp_name}.");
            if target.starts_with(&prefix) {
                target.to_owned()
            } else {
                format!("{prefix}{target}")
            }
        } else {
            target.to_owned()
        }
    }
}

/// Returns `true` when `checkpoint` contains at least one Cozy composed adapter view
/// (`model_adapters.json`) or recognized LoRA factor tensor.
pub fn checkpoint_has_lora_payload(checkpoint: &Checkpoint) -> bool {
    checkpoint.header().components().iter().any(|comp| {
        (COMPOSED_VIEW_COMPONENTS.contains(&comp.name.as_str())
            && comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
            || comp
                .tensors
                .iter()
                .any(|t| parse_lora_key(&t.key).is_some())
    })
}

/// Returns `true` when `checkpoint` contains ONLY LoRA adapter tensors (or a composed adapter
/// view) and zero non-LoRA base weight tensors.
pub fn checkpoint_is_lora_only(checkpoint: &Checkpoint) -> bool {
    let mut saw_lora = false;
    for comp in checkpoint.header().components() {
        if comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET) {
            saw_lora = true;
            continue;
        }
        for t in &comp.tensors {
            if parse_lora_key(&t.key).is_some() {
                saw_lora = true;
            } else {
                return false;
            }
        }
    }
    saw_lora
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

fn decode_lora_tensor_f32(key: &str, dtype_name: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype_name {
        "F32" | "f32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Weights(format!(
                    "LoRA tensor {key:?}: F32 byte length {} not divisible by 4",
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
        "BF16" | "bf16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Weights(format!(
                    "LoRA tensor {key:?}: BF16 byte length {} not divisible by 2",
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
        "F16" | "f16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Weights(format!(
                    "LoRA tensor {key:?}: F16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        "F64" | "f64" => {
            if !raw.len().is_multiple_of(8) {
                return Err(Error::Weights(format!(
                    "LoRA tensor {key:?}: F64 byte length {} not divisible by 8",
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
                return Err(Error::Weights(format!(
                    "LoRA tensor {key:?}: I32 byte length {} not divisible by 4",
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
                return Err(Error::Weights(format!(
                    "LoRA tensor {key:?}: I64 byte length {} not divisible by 8",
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
        other => Err(Error::Weights(format!(
            "LoRA tensor {key:?}: unsupported dtype {other:?} (expected F32/BF16/F16/F64/I32/I64)"
        ))),
    }
}

fn load_composed_component_loras(
    checkpoint: &Checkpoint,
    comp_name: &str,
    model_label: &str,
    strength_scale: f32,
    opts: &LoraLoadOptions,
) -> Result<Vec<LoraAdapter>> {
    let comp = checkpoint.component(comp_name).map_err(|e| {
        Error::Weights(format!(
            "{model_label} composed adapter view missing '{comp_name}' component: {e}"
        ))
    })?;
    let graph_bytes = checkpoint
        .asset(comp_name, COMPOSED_ADAPTER_GRAPH_ASSET)
        .map_err(|e| {
            Error::Weights(format!(
                "{model_label} composed adapter view missing '{comp_name}/{COMPOSED_ADAPTER_GRAPH_ASSET}': {e}"
            ))
        })?;
    let graph: ComposedAdapterGraph = serde_json::from_slice(&graph_bytes).map_err(|e| {
        Error::Weights(format!(
            "invalid `{COMPOSED_ADAPTER_GRAPH_ASSET}` in {model_label} composed view: {e}"
        ))
    })?;

    let mut layers_by_alias: BTreeMap<String, Vec<&ComposedAdapterLayer>> = BTreeMap::new();
    for layer in &graph.layers {
        if layer.component != comp_name {
            continue;
        }
        if layer.kron.is_some() {
            return Err(Error::Weights(format!(
                "{model_label} composed view layer {:?} ({}) uses LoKr which is not supported",
                layer.target, layer.adapter
            )));
        }
        layers_by_alias
            .entry(layer.adapter.clone())
            .or_default()
            .push(layer);
    }
    if layers_by_alias.is_empty() {
        let relevant = graph
            .adapters
            .iter()
            .filter(|a| a.component.is_empty() || a.component == comp_name)
            .collect::<Vec<_>>();
        if !relevant.is_empty() && relevant.iter().all(|a| a.scale == 0.0) {
            return Ok(Vec::new());
        }
        return Err(Error::Weights(format!(
            "{model_label} composed adapter view contains no '{comp_name}' LoRA layers"
        )));
    }

    let tensor_meta: BTreeMap<&str, &tensorfs::format::Tensor> =
        comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();

    let mut ordered_aliases: Vec<(String, String, f32)> = Vec::new();
    for (idx, ad) in graph.adapters.iter().enumerate() {
        if !ad.component.is_empty() && ad.component != comp_name {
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
            return Err(Error::Weights(format!(
                "{model_label} composed adapter {alias:?} has non-finite strength {eff_strength}"
            )));
        }

        let mut layer_deltas = Vec::with_capacity(entries.len());
        let mut adapter_format = LoraFormat::StandardLora;
        for entry in entries {
            let a_key = format!("{}.lora_A.{alias}.weight", entry.target);
            let b_key = format!("{}.lora_B.{alias}.weight", entry.target);
            let a_t = tensor_meta.get(a_key.as_str()).ok_or_else(|| {
                Error::Weights(format!(
                    "{model_label} composed view missing grafted tensor {a_key:?}"
                ))
            })?;
            let b_t = tensor_meta.get(b_key.as_str()).ok_or_else(|| {
                Error::Weights(format!(
                    "{model_label} composed view missing grafted tensor {b_key:?}"
                ))
            })?;
            let a_raw = checkpoint
                .read(comp_name, &a_key)
                .map_err(|e| Error::Weights(format!("read composed tensor {a_key:?}: {e}")))?;
            let b_raw = checkpoint
                .read(comp_name, &b_key)
                .map_err(|e| Error::Weights(format!("read composed tensor {b_key:?}: {e}")))?;
            let a_vals = decode_lora_tensor_f32(&a_key, a_t.dtype.name(), &a_raw)?;
            let b_vals = decode_lora_tensor_f32(&b_key, b_t.dtype.name(), &b_raw)?;
            let a_shape: Vec<usize> = a_t.shape.iter().map(|&d| d as usize).collect();
            let b_shape: Vec<usize> = b_t.shape.iter().map(|&d| d as usize).collect();
            if a_shape.len() != 2 || b_shape.len() != 2 {
                return Err(Error::Weights(format!(
                    "{model_label} composed LoRA target {:?} ({alias}): expected 2D A/B shapes, got {a_shape:?} and {b_shape:?}",
                    entry.target
                )));
            }
            let (rank, in_features) = (a_shape[0], a_shape[1]);
            let out_features = b_shape[0];
            if b_shape[1] != rank || (entry.rank > 0 && entry.rank != rank) {
                return Err(Error::Weights(format!(
                    "{model_label} composed LoRA target {:?} ({alias}): rank mismatch A={a_shape:?} B={b_shape:?} declared={}",
                    entry.target, entry.rank
                )));
            }
            let dora_mag = if entry.dora {
                let m_key = format!("{}.lora_magnitude_vector.{alias}.weight", entry.target);
                let m_t = tensor_meta.get(m_key.as_str()).ok_or_else(|| {
                    Error::Weights(format!(
                        "{model_label} composed DoRA view missing magnitude tensor {m_key:?}"
                    ))
                })?;
                let m_raw = checkpoint.read(comp_name, &m_key).map_err(|e| {
                    Error::Weights(format!("read composed DoRA tensor {m_key:?}: {e}"))
                })?;
                let m_vals = decode_lora_tensor_f32(&m_key, m_t.dtype.name(), &m_raw)?;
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
            let target = opts.normalize_target(comp_name, &entry.target);
            layer_deltas.push(LoraLayerDelta::new(
                target,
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
            format!("composed:{comp_name}:{alias}")
        } else {
            format!("composed:{comp_name}:{alias}:{reference}")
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

fn load_standalone_component_lora(
    checkpoint: &Checkpoint,
    comp: &Component,
    model_label: &str,
    adapter_name: &str,
    strength: f32,
    opts: &LoraLoadOptions,
) -> Result<Option<LoraAdapter>> {
    let comp_name = comp.name.as_str();
    let cfg_json: Value = serde_json::from_slice(&config_json(&comp.config))
        .unwrap_or_else(|_| Value::Object(Default::default()));
    let config_alpha = cfg_json
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .or_else(|| {
            for asset_name in [
                "adapter_config.json",
                "transformer/adapter_config.json",
                "unet/adapter_config.json",
                "model/adapter_config.json",
            ] {
                if let Ok(bytes) = checkpoint.asset(comp_name, asset_name)
                    && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Some(a) = val.get("lora_alpha").and_then(Value::as_f64)
                {
                    return Some(a as f32);
                }
            }
            None
        });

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
            .map_err(|e| Error::Weights(format!("read {comp_name}/{}: {e}", t.key)))?;
        let vals = decode_lora_tensor_f32(&t.key, t.dtype.name(), &raw)?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let target = opts.normalize_target(comp_name, &parsed.target_module);
        let entry = partials.entry(target).or_insert(Partial {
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
        return Ok(None);
    }

    let mut layers = Vec::with_capacity(partials.len());
    let mut adapter_format = LoraFormat::DiffusersLora;
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?} target {target:?} missing lora_A/lora_down"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?} target {target:?} missing lora_B/lora_up"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?} target {target:?} invalid shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let module_alpha = cfg_json
            .get("modules")
            .and_then(Value::as_object)
            .and_then(|m| m.get(&target))
            .and_then(|m| m.get("alpha"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let alpha = p
            .alpha
            .or(module_alpha)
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

    Ok(Some(LoraAdapter::from_layers(
        adapter_name.to_owned(),
        adapter_format,
        strength,
        layers,
    )))
}

/// Load all LoRA adapters from a single TensorFS [`Checkpoint`] (supporting both Cozy composed
/// `model_adapters.json` views and standalone PEFT / Diffusers / Kohya checkpoints).
pub fn load_lora_checkpoint(
    model_label: &str,
    adapter_name: &str,
    checkpoint: &Checkpoint,
    strength: f32,
    opts: &LoraLoadOptions,
) -> Result<Vec<LoraAdapter>> {
    if !strength.is_finite() {
        return Err(Error::Weights(format!(
            "{model_label} LoRA {adapter_name:?}: non-finite strength {strength}"
        )));
    }

    let mut out = Vec::new();
    let mut handled_composed = BTreeSet::new();

    for &comp_name in COMPOSED_VIEW_COMPONENTS {
        if opts.allows_component(comp_name)
            && checkpoint
                .header()
                .component(comp_name)
                .is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
        {
            out.extend(load_composed_component_loras(
                checkpoint,
                comp_name,
                model_label,
                strength,
                opts,
            )?);
            handled_composed.insert(comp_name);
        }
    }

    let mut comps: Vec<&Component> = checkpoint
        .header()
        .components()
        .iter()
        .filter(|c| {
            opts.allows_component(&c.name) && !handled_composed.contains(c.name.as_str())
        })
        .collect();
    comps.sort_by(|a, b| a.name.cmp(&b.name));

    let multi_comp = comps
        .iter()
        .filter(|c| c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some()))
        .count()
        > 1;

    for comp in comps {
        let name = if multi_comp {
            format!("{adapter_name}:{}", comp.name)
        } else {
            adapter_name.to_owned()
        };
        if let Some(ad) =
            load_standalone_component_lora(checkpoint, comp, model_label, &name, strength, opts)?
        {
            out.push(ad);
        }
    }

    if out.is_empty() && opts.strict_empty {
        return Err(Error::Weights(format!(
            "{model_label} LoRA {adapter_name:?} contains no recognized LoRA tensors"
        )));
    }
    Ok(out)
}

/// Resolve an ordered list of [`LoraSlotSpec`] entries into a merged `(Arc<LoraSet>, Vec<ActiveLoraKey>)`.
///
/// Deduplicates identical `(slot_name, sha256, strength)` entries, skips zero-strength slots, and
/// returns deterministically sorted [`ActiveLoraKey`]s for warm-session diffing.
pub fn resolve_lora_slots(
    model_label: &str,
    slots: &[LoraSlotSpec],
    opts: &LoraLoadOptions,
) -> Result<(Arc<LoraSet>, Vec<ActiveLoraKey>)> {
    if slots.is_empty() {
        return Ok((LoraSet::empty_arc(), Vec::new()));
    }

    let mut ordered: Vec<(ActiveLoraKey, &LoraSlotSpec)> = Vec::with_capacity(slots.len());
    for slot in slots {
        if !slot.strength.is_finite() {
            return Err(Error::Weights(format!(
                "{model_label} LoRA slot {:?} has non-finite strength {}",
                slot.slot_name, slot.strength
            )));
        }
        if slot.strength == 0.0 {
            continue;
        }
        ordered.push((slot.active_key(), slot));
    }
    ordered.sort_by(|a, b| a.0.cmp(&b.0));

    let mut set = LoraSet::empty();
    let mut active_keys = Vec::with_capacity(ordered.len());
    let mut seen = BTreeSet::new();

    for (key, slot) in ordered {
        if !seen.insert(key.clone()) {
            continue;
        }
        let adapter_name = format!("{}:{}", slot.slot_name, key.sha256);
        let adapters = load_lora_checkpoint(
            model_label,
            &adapter_name,
            &slot.checkpoint,
            slot.strength,
            opts,
        )?;
        if adapters.is_empty() {
            continue;
        }
        for ad in adapters {
            set.push(ad);
        }
        active_keys.push(key);
    }

    if active_keys.is_empty() {
        Ok((LoraSet::empty_arc(), Vec::new()))
    } else {
        Ok((Arc::new(set), active_keys))
    }
}

/// Combine a base [`LoraSet`] and an overlay [`LoraSet`] into a single `Arc<LoraSet>`.
pub fn merge_lora_sets(base: &LoraSet, overlay: &LoraSet) -> Arc<LoraSet> {
    if base.is_empty() && overlay.is_empty() {
        return LoraSet::empty_arc();
    }
    if overlay.is_empty() {
        return Arc::new(base.clone());
    }
    if base.is_empty() {
        return Arc::new(overlay.clone());
    }
    let mut merged = base.clone();
    for adapter in overlay.adapters() {
        merged.push(adapter.clone());
    }
    Arc::new(merged)
}

// ============================================================================
// LoraOverlayGuard & LoraStageHelper (RAII Scoped LoRA Apply / Bake / Restore)
// ============================================================================

/// How [`LoraStageHelper`] combines a stage overlay with the currently active [`LoraSet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraOverlayMode {
    /// Temporarily replace the active [`LoraSet`] with the stage overlay.
    Replace,
    /// Temporarily stack the stage overlay on top of the active [`LoraSet`].
    MergeWithCurrent,
}

/// RAII guard that temporarily replaces, merges, or clears the active [`LoraSet`] on a
/// [`StepCtx`] and **unconditionally restores** the previous [`LoraSet`] on drop (including on
/// error, cancellation, or unwind).
pub struct LoraOverlayGuard<'a> {
    ctx: &'a mut StepCtx,
    previous: Arc<LoraSet>,
    restored: bool,
}

impl<'a> LoraOverlayGuard<'a> {
    /// Temporarily replace `ctx`'s active [`LoraSet`] with `next`, restoring the previous stack
    /// on drop.
    pub fn replace(ctx: &'a mut StepCtx, next: Arc<LoraSet>) -> Self {
        let previous = Arc::clone(ctx.loras());
        ctx.set_loras(next);
        Self {
            ctx,
            previous,
            restored: false,
        }
    }

    /// Temporarily merge `overlay` on top of `ctx`'s current [`LoraSet`], restoring the previous
    /// stack on drop.
    pub fn overlay(ctx: &'a mut StepCtx, overlay: &LoraSet) -> Self {
        let previous = Arc::clone(ctx.loras());
        let combined = merge_lora_sets(&previous, overlay);
        ctx.set_loras(combined);
        Self {
            ctx,
            previous,
            restored: false,
        }
    }

    /// Temporarily clear LoRAs (`LoraSet::empty_arc()`) for a clean pass (e.g., base or VAE
    /// stage), restoring the previous stack on drop.
    pub fn clear(ctx: &'a mut StepCtx) -> Self {
        Self::replace(ctx, LoraSet::empty_arc())
    }

    /// Borrow the guarded [`StepCtx`].
    #[inline]
    pub fn step_ctx(&self) -> &StepCtx {
        self.ctx
    }

    /// Mutably borrow the guarded [`StepCtx`].
    #[inline]
    pub fn step_ctx_mut(&mut self) -> &mut StepCtx {
        self.ctx
    }

    /// Borrow the saved [`LoraSet`] that will be restored on drop.
    #[inline]
    pub fn previous(&self) -> &Arc<LoraSet> {
        &self.previous
    }

    /// Explicitly restore the previous [`LoraSet`] now.
    pub fn restore(mut self) {
        self.restore_in_place();
    }

    fn restore_in_place(&mut self) {
        if !self.restored {
            self.ctx.set_loras(Arc::clone(&self.previous));
            self.restored = true;
        }
    }
}

impl Drop for LoraOverlayGuard<'_> {
    fn drop(&mut self) {
        self.restore_in_place();
    }
}

/// Reusable per-stage LoRA state tracker and RAII apply/bake/restore helper.
///
/// Supports two patterns across image and video plugins:
/// 1. **Warm slot syncing (`sync_slots`)**: caches `(active_keys, loras, epoch)` and only reloads
///    checkpoints & bumps `epoch` when the requested slot set or strengths actually change.
/// 2. **Scoped stage overlays (`with_step_ctx`, `with_baked_scope`)**: applies or bakes a
///    mode/stage LoRA and guarantees cleanup on normal return, error, cancellation, or unwind.
#[derive(Debug, Clone)]
pub struct LoraStageHelper {
    active_keys: Vec<ActiveLoraKey>,
    loras: Arc<LoraSet>,
    epoch: u64,
}

impl Default for LoraStageHelper {
    fn default() -> Self {
        Self::new()
    }
}

impl LoraStageHelper {
    pub fn new() -> Self {
        Self {
            active_keys: Vec::new(),
            loras: LoraSet::empty_arc(),
            epoch: 0,
        }
    }

    /// Currently active adapter keys in canonical sorted order.
    #[inline]
    pub fn active_keys(&self) -> &[ActiveLoraKey] {
        &self.active_keys
    }

    /// Currently active runtime [`LoraSet`].
    #[inline]
    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    /// Monotonic epoch incremented whenever [`Self::sync_slots`] or [`Self::set_loras`] changes
    /// the active adapter stack (suitable for `GraphKey::lora_epoch`).
    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Replace the cached [`LoraSet`] directly and bump [`Self::epoch`] if changed.
    ///
    /// Returns `true` when the active LoRA stack changed.
    pub fn set_loras(&mut self, next: Arc<LoraSet>) -> bool {
        let unchanged = Arc::ptr_eq(&self.loras, &next)
            || (self.loras.is_empty() && next.is_empty())
            || self.loras.fingerprint() == next.fingerprint();
        self.loras = next;
        self.active_keys.clear();
        if !unchanged {
            self.epoch = self.epoch.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Diff `slots` against [`Self::active_keys`], reloading checkpoints ONLY when the active slot
    /// set or strengths changed. Returns `Ok(true)` when adapters changed (and [`Self::epoch`] was
    /// bumped), or `Ok(false)` on a warm no-op hit.
    pub fn sync_slots(
        &mut self,
        model_label: &str,
        slots: &[LoraSlotSpec],
        opts: &LoraLoadOptions,
    ) -> Result<bool> {
        let mut requested_keys: Vec<ActiveLoraKey> = slots
            .iter()
            .filter(|s| s.strength.is_finite() && s.strength != 0.0)
            .map(LoraSlotSpec::active_key)
            .collect();
        requested_keys.sort();
        requested_keys.dedup();

        // Validate finite strengths even if the filtered set matches `active_keys`.
        for s in slots {
            if !s.strength.is_finite() {
                return Err(Error::Weights(format!(
                    "{model_label} LoRA slot {:?} has non-finite strength {}",
                    s.slot_name, s.strength
                )));
            }
        }

        if requested_keys == self.active_keys && (!slots.is_empty() || self.loras.is_empty()) {
            return Ok(false);
        }

        let (lora_set, resolved_keys) = resolve_lora_slots(model_label, slots, opts)?;
        let changed = resolved_keys != self.active_keys
            || self.loras.fingerprint() != lora_set.fingerprint();
        self.active_keys = resolved_keys;
        self.loras = lora_set;
        if changed {
            self.epoch = self.epoch.wrapping_add(1);
        }
        Ok(changed)
    }

    /// Execute `f` with `overlay` temporarily applied to `ctx` according to `mode`, restoring the
    /// previous [`LoraSet`] unconditionally on exit.
    pub fn with_step_ctx<R>(
        ctx: &mut StepCtx,
        overlay: Arc<LoraSet>,
        mode: LoraOverlayMode,
        f: impl FnOnce(&mut StepCtx) -> Result<R>,
    ) -> Result<R> {
        Self::with_step_ctx_try(ctx, overlay, mode, f)
    }

    /// Error-generic variant of [`Self::with_step_ctx`] (e.g., for `strassen_model::Result<R>`).
    pub fn with_step_ctx_try<R, E>(
        ctx: &mut StepCtx,
        overlay: Arc<LoraSet>,
        mode: LoraOverlayMode,
        f: impl FnOnce(&mut StepCtx) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E> {
        let mut guard = match mode {
            LoraOverlayMode::Replace => LoraOverlayGuard::replace(ctx, overlay),
            LoraOverlayMode::MergeWithCurrent => LoraOverlayGuard::overlay(ctx, &overlay),
        };
        f(guard.step_ctx_mut())
    }

    /// Execute `run` inside an RAII baked-LoRA scope on `target`:
    /// 1. Invokes `apply(target)` to bake/install the stage overlay and capture any saved restore
    ///    token `S` (e.g., original unbaked weights, previous `LoraSet`, or `img_in` override).
    /// 2. Invokes `run(target)`.
    /// 3. Unconditionally invokes `restore(target, saved)` on exit — whether `run` returns `Ok`,
    ///    returns `Err` (error/cancellation), or panics.
    pub fn with_baked_scope<T, S, R, E>(
        target: &mut T,
        apply: impl FnOnce(&mut T) -> std::result::Result<S, E>,
        run: impl FnOnce(&mut T) -> std::result::Result<R, E>,
        restore: impl FnOnce(&mut T, S),
    ) -> std::result::Result<R, E> {
        let saved = apply(target)?;
        let guard = BakedScopeGuard {
            target,
            saved: Some(saved),
            restore: Some(restore),
        };
        run(guard.target)
    }
}

struct BakedScopeGuard<'a, T, S, Restore: FnOnce(&mut T, S)> {
    target: &'a mut T,
    saved: Option<S>,
    restore: Option<Restore>,
}

impl<T, S, Restore: FnOnce(&mut T, S)> Drop for BakedScopeGuard<'_, T, S, Restore> {
    fn drop(&mut self) {
        if let (Some(saved), Some(restore)) = (self.saved.take(), self.restore.take()) {
            restore(self.target, saved);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_adapter(name: &str, target: &str, strength: f32) -> LoraAdapter {
        let delta = LoraLayerDelta::new(
            target.to_owned(),
            2,
            2,
            1,
            1.0,
            vec![1.0, 0.5],
            vec![0.25, -0.5],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        LoraAdapter::from_layers(name, LoraFormat::StandardLora, strength, vec![delta])
    }

    fn build_standalone_lora_checkpoint(
        dir: &std::path::Path,
        tensor_prefix: &str,
        alpha: f32,
    ) -> Arc<Checkpoint> {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let store = Store::open(dir).unwrap();
        let down_vals: [f32; 2] = [1.0, -0.5];
        let up_vals: [f32; 2] = [0.25, 0.75];
        let alpha_val: [f32; 1] = [alpha];

        let mut chunk = Vec::new();
        let align_4k = |buf: &mut Vec<u8>| {
            let rem = buf.len() % 4096;
            if rem != 0 {
                buf.resize(buf.len() + (4096 - rem), 0);
            }
        };

        let down_off = 0u64;
        for v in down_vals {
            chunk.extend_from_slice(&v.to_le_bytes());
        }
        let down_len = (chunk.len() as u64) - down_off;

        align_4k(&mut chunk);
        let up_off = chunk.len() as u64;
        for v in up_vals {
            let bf16 = (v.to_bits() >> 16) as u16;
            chunk.extend_from_slice(&bf16.to_le_bytes());
        }
        let up_len = (chunk.len() as u64) - up_off;

        align_4k(&mut chunk);
        let alpha_off = chunk.len() as u64;
        for v in alpha_val {
            chunk.extend_from_slice(&v.to_le_bytes());
        }
        let alpha_len = (chunk.len() as u64) - alpha_off;

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("peft", "0.14.0", "LoraModel"),
                config: Config::new(),
                tensors: vec![
                    TfsTensor {
                        key: format!("{tensor_prefix}blocks.0.attn.to_q.lora_A.weight"),
                        dtype: Dtype::F32,
                        shape: vec![1, 2],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: down_off,
                            length: down_len,
                        }),
                    },
                    TfsTensor {
                        key: format!("{tensor_prefix}blocks.0.attn.to_q.lora_B.weight"),
                        dtype: Dtype::BF16,
                        shape: vec![2, 1],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: up_off,
                            length: up_len,
                        }),
                    },
                    TfsTensor {
                        key: format!("{tensor_prefix}blocks.0.attn.to_q.alpha"),
                        dtype: Dtype::F32,
                        shape: vec![1],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: alpha_off,
                            length: alpha_len,
                        }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        Arc::new(
            store
                .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
                .unwrap(),
        )
    }

    #[test]
    fn lora_overlay_guard_restores_previous_on_ok_and_err() {
        let base_set = Arc::new(LoraSet::empty().with_adapter(synthetic_adapter(
            "base",
            "blocks.0.to_q",
            1.0,
        )));
        let turbo_set = Arc::new(LoraSet::empty().with_adapter(synthetic_adapter(
            "turbo",
            "blocks.0.to_k",
            0.8,
        )));

        let mut ctx = StepCtx::new(64 * 1024).with_loras(Arc::clone(&base_set));
        assert_eq!(ctx.loras().len(), 1);
        assert_eq!(ctx.loras().adapters()[0].name, "base");

        // 1. Overlay mode merges base + turbo during scope, then restores base on Ok.
        let res: Result<usize> = LoraStageHelper::with_step_ctx(
            &mut ctx,
            Arc::clone(&turbo_set),
            LoraOverlayMode::MergeWithCurrent,
            |c| {
                assert_eq!(c.loras().len(), 2);
                assert!(c.loras().has_unbaked_deltas_for("blocks.0.to_q"));
                assert!(c.loras().has_unbaked_deltas_for("blocks.0.to_k"));
                Ok(c.loras().len())
            },
        );
        assert_eq!(res.unwrap(), 2);
        assert!(Arc::ptr_eq(ctx.loras(), &base_set));
        assert_eq!(ctx.loras().len(), 1);

        // 2. Replace mode returning Err MUST unconditionally restore base on exit.
        let err: Result<()> = LoraStageHelper::with_step_ctx(
            &mut ctx,
            Arc::clone(&turbo_set),
            LoraOverlayMode::Replace,
            |c| {
                assert_eq!(c.loras().len(), 1);
                assert_eq!(c.loras().adapters()[0].name, "turbo");
                Err(Error::Cancelled)
            },
        );
        assert!(matches!(err, Err(Error::Cancelled)));
        assert!(
            Arc::ptr_eq(ctx.loras(), &base_set),
            "LoraOverlayGuard must restore previous LoraSet on Err/Cancelled"
        );

        // 3. Clear guard temporarily removes LoRAs and restores on drop.
        {
            let guard = LoraOverlayGuard::clear(&mut ctx);
            assert!(guard.step_ctx().loras().is_empty());
        }
        assert!(Arc::ptr_eq(ctx.loras(), &base_set));
    }

    #[test]
    fn lora_stage_helper_with_baked_scope_restores_weights_on_error() {
        #[derive(Debug, PartialEq)]
        struct FakeWeights {
            values: Vec<f32>,
            baked_tag: Option<String>,
        }

        let mut weights = FakeWeights {
            values: vec![1.0, 2.0, 3.0],
            baked_tag: None,
        };

        let err: Result<()> = LoraStageHelper::with_baked_scope(
            &mut weights,
            |w| {
                let prev = w.values.clone();
                for v in &mut w.values {
                    *v += 10.0;
                }
                w.baked_tag = Some("detail_lora".to_owned());
                Ok(prev)
            },
            |w| {
                assert_eq!(w.values, vec![11.0, 12.0, 13.0]);
                assert_eq!(w.baked_tag.as_deref(), Some("detail_lora"));
                Err(Error::Runtime("stage aborted mid-denoise".into()))
            },
            |w, prev| {
                w.values = prev;
                w.baked_tag = None;
            },
        );

        assert!(err.is_err());
        assert_eq!(
            weights,
            FakeWeights {
                values: vec![1.0, 2.0, 3.0],
                baked_tag: None,
            },
            "with_baked_scope must unconditionally restore saved weights on error"
        );
    }

    #[test]
    fn resolve_lora_slots_and_sync_slots_parse_real_checkpoint_and_track_epochs() {
        let dir = tempfile::tempdir().unwrap();
        let ck = build_standalone_lora_checkpoint(dir.path(), "diffusion_model.", 2.0);
        assert!(checkpoint_has_lora_payload(&ck));
        assert!(checkpoint_is_lora_only(&ck));

        let opts = LoraLoadOptions::default();
        let slots = vec![
            LoraSlotSpec::new("turbo_lora", Arc::clone(&ck), 0.75),
            // Duplicate identical entry must be deduplicated cleanly.
            LoraSlotSpec::new("turbo_lora", Arc::clone(&ck), 0.75),
            // Zero-strength slot must be ignored cleanly.
            LoraSlotSpec::new("disabled_lora", Arc::clone(&ck), 0.0),
        ];

        let (set, keys) = resolve_lora_slots("test-model", &slots, &opts).unwrap();
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].slot_name, "turbo_lora");
        assert_eq!(keys[0].strength(), 0.75);
        assert_eq!(set.len(), 1);
        let deltas = set.deltas_for("blocks.0.attn.to_q");
        assert_eq!(deltas.len(), 1);
        assert!((deltas[0].effective_scale - 1.5).abs() < 1e-6); // alpha(2.0)/rank(1) * strength(0.75)

        // LoraStageHelper::sync_slots bumps epoch ONLY when slots or strengths change.
        let mut helper = LoraStageHelper::new();
        assert_eq!(helper.epoch(), 0);
        assert!(helper.sync_slots("test-model", &slots, &opts).unwrap());
        assert_eq!(helper.epoch(), 1);
        assert!(!helper.sync_slots("test-model", &slots, &opts).unwrap());
        assert_eq!(helper.epoch(), 1);

        let updated = vec![LoraSlotSpec::new("turbo_lora", Arc::clone(&ck), 1.0)];
        assert!(helper.sync_slots("test-model", &updated, &opts).unwrap());
        assert_eq!(helper.epoch(), 2);
        assert_eq!(helper.active_keys()[0].strength(), 1.0);
    }

    #[test]
    fn resolve_lora_slots_parses_composed_adapter_view_checkpoint() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let align_4k = |buf: &mut Vec<u8>| {
            let rem = buf.len() % 4096;
            if rem != 0 {
                buf.resize(buf.len() + (4096 - rem), 0);
            }
        };

        let mut chunk = Vec::new();
        let a_off = 0u64;
        for v in [1.0_f32, -0.5] {
            chunk.extend_from_slice(&v.to_le_bytes());
        }
        let a_len = (chunk.len() as u64) - a_off;
        align_4k(&mut chunk);
        let b_off = chunk.len() as u64;
        for v in [0.5_f32, 0.25] {
            chunk.extend_from_slice(&v.to_le_bytes());
        }
        let b_len = (chunk.len() as u64) - b_off;

        let chunk_ref = store.put_bytes(&chunk).unwrap();
        let graph_json = serde_json::json!({
            "adapters": [
                { "ref": "org/style@0.1.0", "scale": 0.5, "component": "transformer" }
            ],
            "layers": [
                {
                    "component": "transformer",
                    "target": "transformer.blocks.0.to_q",
                    "adapter": "adapter_0",
                    "rank": 1,
                    "alpha": 2.0,
                    "strength": 0.5,
                    "dora": false
                }
            ]
        });
        let graph_ref = store
            .put_bytes(&serde_json::to_vec(&graph_json).unwrap())
            .unwrap();
        let mut assets = BTreeMap::new();
        assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_ref);

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "FluxTransformer2DModel"),
                config: Config::new(),
                tensors: vec![
                    TfsTensor {
                        key: "transformer.blocks.0.to_q.lora_A.adapter_0.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![1, 2],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: a_off,
                            length: a_len,
                        }),
                    },
                    TfsTensor {
                        key: "transformer.blocks.0.to_q.lora_B.adapter_0.weight".into(),
                        dtype: Dtype::F32,
                        shape: vec![2, 1],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: b_off,
                            length: b_len,
                        }),
                    },
                ],
                assets,
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let ck = Arc::new(
            store
                .checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap())
                .unwrap(),
        );
        assert!(checkpoint_has_lora_payload(&ck));

        let slots = vec![LoraSlotSpec::new("__composed_view__", ck, 1.0)];
        let (set, keys) =
            resolve_lora_slots("composed-test", &slots, &LoraLoadOptions::default()).unwrap();
        assert_eq!(keys.len(), 1);
        assert_eq!(set.len(), 1);
        assert!(set.adapters()[0].name.contains("org/style@0.1.0"));
        let deltas = set.deltas_for("blocks.0.to_q");
        assert_eq!(deltas.len(), 1);
        assert!((deltas[0].effective_scale - 1.0).abs() < 1e-6); // alpha(2)/rank(1) * strength(0.5)
    }
}
