//! Shared TensorFS `"transformer"` LoRA slot extraction and loading for DiT apps
//! (e.g. `minimax-h3-image`, `flux-3-klein`).
//!
//! Transparently supports BOTH:
//! - Cozy composed adapter views (`transformer/model_adapters.json` created by UI/CLI `--lora`),
//!   loading every grafted `adapter_N` with its exact `rank`, `alpha`, `strength`, and optional
//!   DoRA magnitude vector.
//! - Standalone bound PEFT / Diffusers / Kohya LoRA checkpoints in `Load.models`, honoring
//!   per-tensor `.alpha` / `.lora_alpha` first, then component config / `adapter_config.json`
//!   `lora_alpha`, falling back to `rank`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, parse_lora_key};
use strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET;
use strassen::{Error, Result};
use strassen_model::{PeftParseOptions, decode_checkpoint_tensor_f32, parse_checkpoint_peft_lora};
use tensorfs::store::Checkpoint;

use crate::warm_cache::{WarmAdapterKey, canonical_f32_bits};

#[derive(Debug, Deserialize)]
struct ComposedAdapterGraph {
    #[serde(default)]
    format: String,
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
    strength: f64,
    #[serde(default)]
    component: String,
    #[serde(default)]
    pdd: bool,
    #[serde(default)]
    kind: String,
}

const COMPOSED_VIEW_COMPONENTS: &[&str] = &[
    "transformer",
    "unet",
    "text_encoder",
    "text_encoder_2",
    "model",
    "language_model",
];

fn component_has_lora_payload(comp: &tensorfs::format::Component) -> bool {
    (COMPOSED_VIEW_COMPONENTS.contains(&comp.name.as_str())
        && comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
        || comp.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
}

fn has_composed_view_asset(ck: &Checkpoint) -> bool {
    COMPOSED_VIEW_COMPONENTS.iter().any(|name| {
        ck.header()
            .component(name)
            .is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
    })
}

fn qualify_lora_target(comp_name: &str, target: String) -> String {
    if matches!(comp_name, "text_encoder" | "text_encoder_2") {
        let prefix = format!("{comp_name}.");
        if target.starts_with(&prefix) {
            target
        } else {
            format!("{prefix}{target}")
        }
    } else {
        target
    }
}

/// Resolve the TensorFS component carrying LoRA factors in a standalone or composed adapter
/// checkpoint.
///
/// Prefers `"transformer"` (matching Cozy composed views and standard Diffusers / `thedeoxen`
/// control LoRA checkpoints that also carry an empty `"model"` component), then `"unet"`
/// (SDXL LoRAs), then `"model"` (matching `chinoll/moss-image-edit@0.1.0` and
/// `fal/flux-2-dev-turbo@0.2.0`), then falls back to any other component containing LoRA tensors.
pub fn resolve_lora_component(ck: &Checkpoint) -> Option<&tensorfs::format::Component> {
    for preferred in ["transformer", "unet", "model"] {
        if let Some(c) = ck.header().component(preferred)
            && component_has_lora_payload(c)
        {
            return Some(c);
        }
    }
    ck.header()
        .components()
        .iter()
        .find(|c| component_has_lora_payload(c))
}

fn normalized_slot_leaf(slot_name: &str) -> String {
    slot_name
        .rsplit('.')
        .next()
        .unwrap_or(slot_name)
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
}

/// Canonical companion activation key for model-controlled companion LoRA slots (`turbo_lora`,
/// `edit_lora`, or MOSS-Image control LoRAs) that must ONLY be loaded when explicitly activated in
/// `PreparedInvocation::lora_activations`.
fn canonical_companion_lora_key(slot_name: &str) -> Option<&'static str> {
    let leaf = normalized_slot_leaf(slot_name);
    match leaf.as_str() {
        "edit_lora" => Some("edit_lora"),
        "restore_lora" => Some("restore_lora"),
        "canny" | "control_canny" | "canny_control" => Some("canny"),
        "depth" | "control_depth" | "depth_control" => Some("depth"),
        "lineart" | "control_lineart" | "lineart_control" => Some("lineart"),
        "pose" | "control_pose" | "pose_control" => Some("pose"),
        "sketch" | "scribble" | "control_sketch" | "sketch_control" => Some("sketch"),
        _ if leaf.contains("turbo") => Some("turbo_lora"),
        _ => None,
    }
}

/// `activations`, each at the strength the request asks for in `asked`: the package says whether a companion LoRA runs, the request
/// how strongly.
pub(crate) fn at_strengths_asked(activations: &BTreeMap<String, f32>, asked: &BTreeMap<String, f64>) -> BTreeMap<String, f32> {
    let mut all = activations.clone();
    for (slot, strength) in asked {
        let (leaf, canonical) = (normalized_slot_leaf(slot), canonical_companion_lora_key(slot));
        let runs = [slot.as_str(), leaf.as_str()].into_iter().chain(canonical).find_map(|key| activations.get(key)).map(|on| *on != 0.0);
        if runs.unwrap_or(canonical.is_none() && !crate::server::is_optional_companion_slot(slot)) {
            all.insert(slot.clone(), *strength as f32);
        }
    }
    all
}

/// Extract active LoRA slots `(slot_name, checkpoint, strength)` for one package run,
/// combining:
/// 1. A Cozy composed `--lora` adapter view (`transformer/model_adapters.json`) on `primary_checkpoint`.
/// 2. Model-controlled companion LoRA slots (`turbo_lora`, `edit_lora`, `canny`/`depth`/`lineart`/
///    `pose`/`sketch`, or any slot explicitly named in `companion_activations`) armed strictly
///    according to `companion_activations` with their requested strength.
/// 3. Ambient caller-supplied LoRA slots bound in `Load.models` / `Invoke.sources` at strength `1.0`.
///
/// Deduplicates across `Load.models` + `Invoke.sources` so a companion checkpoint bound in both
/// maps is never double-applied.
pub fn extract_plugin_lora_slots<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
    companion_activations: &BTreeMap<String, f32>,
) -> Vec<(String, Arc<Checkpoint>, f32)> {
    let primary_sha = &primary_checkpoint.id().sha256;
    let mut out: Vec<(String, Arc<Checkpoint>, f32)> = Vec::new();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();

    if has_composed_view_asset(primary_checkpoint) {
        out.push((
            "__composed_view__".to_owned(),
            Arc::clone(primary_checkpoint),
            1.0,
        ));
    }

    for (slot_name, ck) in slots {
        let leaf = normalized_slot_leaf(slot_name);
        if Arc::ptr_eq(ck, primary_checkpoint)
            || &ck.id().sha256 == primary_sha
            || matches!(leaf.as_str(), "full" | "model")
        {
            continue;
        }

        let canonical_key = canonical_companion_lora_key(slot_name);
        let explicit_activation = companion_activations
            .get(slot_name)
            .or_else(|| companion_activations.get(leaf.as_str()))
            .or_else(|| canonical_key.and_then(|k| companion_activations.get(k)))
            .copied();

        let strength = if let Some(s) = explicit_activation {
            if !(s.is_finite() && s != 0.0) {
                continue;
            }
            s
        } else if canonical_key.is_some() || crate::server::is_optional_companion_slot(slot_name) {
            continue;
        } else {
            1.0
        };

        let has_lora = resolve_lora_component(ck).is_some()
            || ck.header().components().iter().any(|c| {
                c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)
                    || c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
            });
        if !has_lora {
            if explicit_activation.is_some() {
                let comp_names: Vec<&str> = ck
                    .header()
                    .components()
                    .iter()
                    .map(|c| c.name.as_str())
                    .collect();
                tracing::warn!(
                    slot = slot_name,
                    sha256 = %ck.id().sha256,
                    components = ?comp_names,
                    "companion LoRA slot has no recognized LoRA component (expected 'transformer' or 'model' with LoRA factors)"
                );
            }
            continue;
        }

        let dedup_key = (
            canonical_key.unwrap_or(slot_name).to_owned(),
            ck.id().sha256.clone(),
        );
        if !seen.insert(dedup_key) {
            continue;
        }
        out.push((slot_name.to_owned(), Arc::clone(ck), strength));
    }

    out.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.id().sha256.cmp(&b.1.id().sha256))
            .then_with(|| canonical_f32_bits(a.2).cmp(&canonical_f32_bits(b.2)))
    });
    out
}

/// Extract active `"transformer"` LoRA slots `(slot_name, checkpoint, strength)` from
/// `primary_checkpoint` (when it is a Cozy composed `--lora` adapter view carrying
/// `transformer/model_adapters.json`) and bound `Load.models` slots.
///
/// Callers in `server.rs` should filter out unbound slots (`!is_slot_unbound(invoke, k)`) before
/// passing `slots`.
pub fn extract_transformer_lora_slots<'a>(
    primary_checkpoint: &Arc<Checkpoint>,
    slots: impl IntoIterator<Item = (&'a str, &'a Arc<Checkpoint>)>,
) -> Vec<(String, Arc<Checkpoint>, f32)> {
    let primary_sha = &primary_checkpoint.id().sha256;
    let mut out: Vec<(String, Arc<Checkpoint>, f32)> = Vec::new();

    if has_composed_view_asset(primary_checkpoint) {
        out.push((
            "__composed_view__".to_owned(),
            Arc::clone(primary_checkpoint),
            1.0,
        ));
    }

    for (slot_name, ck) in slots {
        let leaf = slot_name.rsplit('.').next().unwrap_or(slot_name);
        if Arc::ptr_eq(ck, primary_checkpoint)
            || &ck.id().sha256 == primary_sha
            || matches!(leaf, "full" | "model")
            || crate::server::is_optional_companion_slot(slot_name)
        {
            continue;
        }
        let Some(tf) = ck.header().component("transformer") else {
            continue;
        };
        let has_lora = tf.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)
            || tf.tensors.iter().any(|t| parse_lora_key(&t.key).is_some());
        if !has_lora {
            continue;
        }
        out.push((slot_name.to_owned(), Arc::clone(ck), 1.0));
    }

    out.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.id().sha256.cmp(&b.1.id().sha256))
            .then_with(|| canonical_f32_bits(a.2).cmp(&canonical_f32_bits(b.2)))
    });
    out
}

/// Returns `true` when `checkpoint` contains ONLY LoRA adapter tensors (or a composed adapter
/// view) and no base model weight tensors. Used by `PluginHost` to avoid baking hot-swappable
/// LoRA slots into `WarmRunnerKey` while still keying non-LoRA companion checkpoints
/// (e.g. `text_conditioner`, `decoder`).
pub fn checkpoint_is_lora_only(checkpoint: &Checkpoint) -> bool {
    let mut saw_lora = false;
    for comp in checkpoint.header().components() {
        if comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET) {
            saw_lora = true;
            continue;
        }
        let is_pdd_comp = comp.name == "transformer"
            && (comp.assets.contains_key("pdd_config.json")
                || comp.assets.contains_key("transformer/pdd_config.json")
                || comp
                    .tensors
                    .iter()
                    .any(|t| t.key == "proj_out.heads" || t.key == strassen_model::PDD_HEADS_KEY));
        for t in &comp.tensors {
            if parse_lora_key(&t.key).is_some() {
                saw_lora = true;
            } else if is_pdd_comp
                && (t.key == "proj_out.heads" || t.key == strassen_model::PDD_HEADS_KEY)
            {
                continue;
            } else {
                return false;
            }
        }
    }
    saw_lora
}

/// Build deterministic [`WarmAdapterKey`] fingerprints for hot-swapping `Arc<LoraSet>` (and
/// optional Fun-Acc PDD per-step heads) on a warm base runner without reloading base weights.
pub fn transformer_adapter_keys(
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
) -> Vec<WarmAdapterKey> {
    lora_slots
        .iter()
        .map(|(slot_name, ck, strength)| {
            let kind = if strassen_model::checkpoint_has_pdd_markers(ck) {
                "fun_acc_pdd"
            } else {
                "lora"
            };
            WarmAdapterKey::new(slot_name.clone(), ck.id().sha256.clone(), kind, *strength)
        })
        .collect()
}

/// Caller `--lora` attachments live in the mounted base's graph. The remaining
/// slots are package-owned (e.g. plate and Turbo) and must not be applied twice.
/// A package may mount a different primary from the first promoted child.
fn custom_caller_view<'a>(
    plan: &'a strassen_model::EntrypointMountPlan,
    weights: &'a strassen_model::WeightSlots,
) -> Result<Option<(&'a Checkpoint, &'a str)>> {
    let mut selected = None;
    for (bound, ck) in weights.checkpoints() {
        for comp in ck
            .components()
            .iter()
            .filter(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
        {
            let Some((slot, Some(component))) = &plan.primary_quant_slot else {
                return Err(Error::Weights(
                    "caller LoRA has no declared primary component".into(),
                ));
            };
            let primary_sha = plan
                .warm_key
                .as_ref()
                .and_then(|k| k.primary_sha.as_deref())
                .or_else(|| weights.checkpoint(slot).map(|c| c.base_sha256()));
            if Some(ck.base_sha256()) != primary_sha || &comp.name != component {
                return Err(Error::Weights(format!(
                    "caller LoRA on {bound}:{} is outside the selected primary {slot}:{component}",
                    comp.name
                )));
            }
            // Several promoted names may point at exactly the same view.
            selected = Some((ck.as_ref(), component.as_str()));
        }
    }
    Ok(selected)
}

/// The engine emits one ordered graph and one pair of grafted tensors per
/// nonzero layer. Check it before loading any factors into a package stack.
fn validate_caller_graph(
    graph: &ComposedAdapterGraph,
    comp: &tensorfs::format::Component,
    weights: &strassen_model::WeightSlots,
) -> Result<()> {
    if graph.format != "cozy.model.lora/1" || graph.adapters.is_empty() {
        return Err(Error::Weights("invalid or empty caller LoRA graph".into()));
    }
    let mut aliases = BTreeMap::new();
    let mut refs = BTreeSet::new();
    for (index, ad) in graph.adapters.iter().enumerate() {
        let strength = ad.strength as f32;
        if ad.component != comp.name
            || ad.kind != "lora"
            || ad.pdd
            || !ad
                .reference
                .strip_prefix("sha256:")
                .is_some_and(tensorfs::format::is_digest)
            || !strength.is_finite()
            || (strength == 0.0 && ad.strength != 0.0)
        {
            return Err(Error::Weights(format!(
                "unsupported caller adapter {index} for {:?}: expected a finite ordinary LoRA on that component",
                comp.name
            )));
        }
        if strength == 0.0 {
            continue;
        }
        // Graph refs are immutable checkpoint IDs. Do not infer identity from
        // display names or compare the caller with an arbitrary name suffix.
        if !refs.insert(&ad.reference)
            || weights
                .checkpoints()
                .any(|(_, ck)| ck.id().id() == ad.reference)
        {
            return Err(Error::Weights(format!(
                "duplicate caller adapter {}",
                ad.reference
            )));
        }
        aliases.insert(format!("adapter_{index}"), ad.strength);
    }
    let mut used = BTreeSet::new();
    let mut expected = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for layer in &graph.layers {
        if layer.component != comp.name
            || aliases.get(&layer.adapter) != Some(&layer.strength)
            || layer.dora
            || layer.kron.is_some()
            || layer.rank == 0
            || !((layer.alpha as f32) * (layer.strength as f32)).is_finite()
        {
            return Err(Error::Weights(format!(
                "unsupported or inconsistent caller LoRA layer {}:{}",
                layer.adapter, layer.target
            )));
        }
        let target = strassen::adapter::canonicalize_module_key(&layer.target);
        if !targets.insert((&layer.adapter, target.replace('.', "_"))) {
            return Err(Error::Weights(format!(
                "duplicate caller LoRA target {}",
                layer.target
            )));
        }
        used.insert(&layer.adapter);
        for role in ["lora_A", "lora_B"] {
            expected.insert(format!("{}.{role}.{}.weight", layer.target, layer.adapter));
        }
    }
    if used.len() != aliases.len() {
        return Err(Error::Weights("caller adapter has no active layers".into()));
    }
    for t in &comp.tensors {
        if !expected.remove(&t.key)
            && (t.key.contains(".adapter_") || parse_lora_key(&t.key).is_some())
        {
            return Err(Error::Weights(format!(
                "unexpected caller LoRA factor {}",
                t.key
            )));
        }
    }
    if let Some(key) = expected.first() {
        return Err(Error::Weights(format!("missing caller LoRA factor {key}")));
    }
    Ok(())
}

/// A package's adapters for one request with the caller's LoRAs on top, and the key of the caller's; None: what the warm
/// session holds (those keys and the package's fingerprint) still serves.
pub(crate) fn request_adapters(
    label: &str,
    resolve: strassen_model::ResolveRequestAdaptersFn,
    hints: &strassen_model::EntrypointPrepareHints,
    plan: &strassen_model::EntrypointMountPlan,
    weights: &strassen_model::WeightSlots,
    store: &dyn strassen::author::WeightResolver,
    caller_held: &[WarmAdapterKey],
    held: &mut strassen_model::HeldAdapters<'_>,
) -> Result<Option<(strassen_model::ResolvedRequestAdapters, Vec<WarmAdapterKey>)>> {
    let caller = custom_caller_view(plan, weights)?;
    // The composed header hashes the ordered graph (including exact strengths)
    // and its tensors. Any change, including removal, needs a fresh package set.
    let key: Vec<_> = caller
        .iter()
        .map(|(ck, component)| WarmAdapterKey::new(*component, &ck.id().sha256, "composed", 1.0))
        .collect();
    let changed = key != caller_held;
    if changed {
        held.let_go();
    }
    let resolved = resolve(hints, weights, held)
        .map_err(crate::plugin_host::model_error_to_strassen)?;
    let Some(mut resolved) = resolved else {
        return if changed {
            Err(Error::Weights("package reused its adapter stack after a caller LoRA change".into()))
        } else {
            Ok(None)
        };
    };
    if let Some((ck, component)) = caller {
        append_caller_loras(label, ck, component, &mut resolved.loras, store, &plan.default_slot, weights)?;
    }
    Ok(Some((resolved, key)))
}

fn append_caller_loras(
    label: &str,
    ck: &Checkpoint,
    component: &str,
    stack: &mut Arc<LoraSet>,
    store: &dyn strassen::author::WeightResolver,
    slot: &str,
    weights: &strassen_model::WeightSlots,
) -> Result<()> {
    let adapters =
        load_composed_view_loras_for_component(ck, component, label, 1.0, Some(weights))?;
    if stack.is_empty() && !adapters.is_empty() {
        *stack = LoraSet::empty_arc();
    }
    for mut adapter in adapters {
        for target in adapter.target_modules() {
            let layer = adapter
                .get(target)
                .ok_or_else(|| Error::Weights(format!("invalid caller LoRA target {target:?}")))?;
            let meta = store
                .resolve(slot, &format!("{target}.weight"))
                .map_err(|e| Error::Weights(format!("caller LoRA target {slot}:{target}: {e}")))?;
            if meta.shape.as_deref() != Some(&[layer.out_features, layer.in_features]) {
                return Err(Error::Weights(format!(
                    "caller LoRA target {slot}:{target} shape mismatch"
                )));
            }
        }
        adapter.name = format!("caller:{}:{}", ck.id().sha256, adapter.name);
        Arc::get_mut(stack)
            .ok_or_else(|| Error::Weights("package returned a shared adapter set".into()))?
            .push(adapter);
    }
    Ok(())
}

fn load_composed_view_loras_for_component(
    checkpoint: &Checkpoint,
    comp_name: &str,
    model_label: &str,
    strength_scale: f32,
    custom: Option<&strassen_model::WeightSlots>,
) -> Result<Vec<LoraAdapter>> {
    if !strength_scale.is_finite() {
        return Err(Error::Weights(format!(
            "{model_label} composed LoRA view: non-finite strength scale {strength_scale}"
        )));
    }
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

    if let Some(weights) = custom {
        validate_caller_graph(&graph, comp, weights)?;
    }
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
        let relevant_adapters: Vec<&ComposedAdapterRef> = graph
            .adapters
            .iter()
            .filter(|a| a.component.is_empty() || a.component == comp_name)
            .collect();
        if !relevant_adapters.is_empty()
            && relevant_adapters.iter().all(|a| a.strength == 0.0)
        {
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
            ordered_aliases.push((alias, ad.reference.clone(), ad.strength as f32));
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
            let name = if reference.is_empty() { &alias } else { &reference };
            return Err(Error::Weights(format!(
                "{model_label} can't use LoRA {name} at strength {:?}. Render with a smaller strength.",
                entries.first().map_or(f64::from(fallback_strength), |l| l.strength)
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
            let (a_shape, a_vals) =
                decode_checkpoint_tensor_f32(&a_key, &a_t.dtype, &a_t.shape, &a_raw)?;
            let (b_shape, b_vals) =
                decode_checkpoint_tensor_f32(&b_key, &b_t.dtype, &b_t.shape, &b_raw)?;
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
                let (_, m_vals) =
                    decode_checkpoint_tensor_f32(&m_key, &m_t.dtype, &m_t.shape, &m_raw)?;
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
            let target = qualify_lora_target(comp_name, entry.target.clone());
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

fn load_composed_view_loras(
    checkpoint: &Checkpoint,
    model_label: &str,
    strength_scale: f32,
) -> Result<Vec<LoraAdapter>> {
    let mut out = Vec::new();
    for &comp_name in COMPOSED_VIEW_COMPONENTS {
        if checkpoint
            .header()
            .component(comp_name)
            .is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET))
        {
            out.extend(load_composed_view_loras_for_component(
                checkpoint,
                comp_name,
                model_label,
                strength_scale,
                None,
            )?);
        }
    }
    Ok(out)
}

fn load_standalone_component_lora(
    checkpoint: &Checkpoint,
    comp: &tensorfs::format::Component,
    model_label: &str,
    adapter_name: &str,
    strength: f32,
) -> Result<LoraAdapter> {
    let label = format!("{model_label} LoRA");
    let opts = PeftParseOptions {
        component: Some(comp.name.as_str()),
        qualify_text_encoders: true,
        label: &label,
        ..Default::default()
    };
    parse_checkpoint_peft_lora(adapter_name, checkpoint, strength, &opts, str::to_owned)?
        .ok_or_else(|| {
            Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?}: checkpoint '{}' component has no LoRA factors",
                comp.name
            ))
        })
}

fn load_standalone_lora_all_components(
    checkpoint: &Checkpoint,
    model_label: &str,
    adapter_name: &str,
    strength: f32,
) -> Result<Vec<LoraAdapter>> {
    let mut matching: Vec<&tensorfs::format::Component> = checkpoint
        .header()
        .components()
        .iter()
        .filter(|c| c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some()))
        .collect();
    if matching.is_empty() {
        let comp_names: Vec<&str> = checkpoint
            .header()
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        return Err(Error::Weights(format!(
            "{model_label} LoRA {adapter_name:?} missing LoRA component (found components {comp_names:?})"
        )));
    }
    if matching.len() == 1 {
        return Ok(vec![load_standalone_component_lora(
            checkpoint,
            matching[0],
            model_label,
            adapter_name,
            strength,
        )?]);
    }
    matching.sort_by(|a, b| a.name.cmp(&b.name));
    matching
        .into_iter()
        .map(|comp| {
            let name = format!("{adapter_name}:{}", comp.name);
            load_standalone_component_lora(checkpoint, comp, model_label, &name, strength)
        })
        .collect()
}

fn load_lora_slots_with(
    model_label: &str,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    load_standalone: impl Fn(&Checkpoint, &str, &str, f32) -> Result<Vec<LoraAdapter>>,
) -> Result<Arc<LoraSet>> {
    if lora_slots.is_empty() {
        return Ok(LoraSet::empty_arc());
    }
    let mut set = LoraSet::empty();
    for (slot_name, ck, strength) in lora_slots {
        let sha = &ck.id().sha256;
        let adapters = if has_composed_view_asset(ck) {
            load_composed_view_loras(ck, model_label, *strength)?
        } else {
            load_standalone(ck, model_label, slot_name.as_str(), *strength)?
        };
        for (idx, mut adapter) in adapters.into_iter().enumerate() {
            // Globally distinct `adapter.name` so `Engine::lora_cache` never collides across slots.
            adapter.name = if idx == 0 && !adapter.name.starts_with("composed:") {
                format!("{slot_name}:{sha}")
            } else {
                format!("{slot_name}:{sha}:{idx}:{}", adapter.name)
            };
            set.push(adapter);
        }
    }
    Ok(Arc::new(set))
}

/// Load all active TensorFS LoRA slots (Cozy composed `model_adapters.json`
/// views and/or standalone PEFT/Diffusers/Kohya LoRA checkpoints across `transformer`, `unet`,
/// `text_encoder`, `text_encoder_2`, and `model`) into a runtime `Arc<LoraSet>`.
pub fn load_transformer_lora_set(
    model_label: &str,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
) -> Result<Arc<LoraSet>> {
    load_lora_slots_with(model_label, lora_slots, load_standalone_lora_all_components)
}

/// Load a standalone LoRA checkpoint whose factor tensors live in any component(s)
/// (`"transformer"`, `"model"`, `"text_conditioner"`, etc.).
fn load_standalone_multi_component_lora(
    checkpoint: &Checkpoint,
    model_label: &str,
    adapter_name: &str,
    strength: f32,
) -> Result<LoraAdapter> {
    let label = format!("{model_label} LoRA");
    let opts = PeftParseOptions {
        qualify_text_encoders: true,
        label: &label,
        ..Default::default()
    };
    parse_checkpoint_peft_lora(adapter_name, checkpoint, strength, &opts, str::to_owned)?
        .ok_or_else(|| {
            Error::Weights(format!(
                "{model_label} LoRA {adapter_name:?}: checkpoint has no recognized LoRA factors"
            ))
        })
}

/// Generic multi-component LoRA loader for [`crate::plugin_host::PluginHost`] supporting composed
/// `model_adapters.json` views AND standalone checkpoints across `"transformer"`, `"model"`,
/// `"text_conditioner"`, etc.
pub fn load_model_lora_set(
    model_label: &str,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
) -> Result<Arc<LoraSet>> {
    load_lora_slots_with(model_label, lora_slots, |ck, label, name, strength| {
        Ok(vec![load_standalone_multi_component_lora(ck, label, name, strength)?])
    })
}

/// Optional Fun-Acc PDD per-step head tensor (`[steps, out_c, hidden_dim]` BF16) + serialized
/// [`strassen_model::PddPlan`] JSON extracted alongside active LoRA/DoRA adapters.
pub type LoadedPddBundle = (strassen::prelude::HostTensor, Value);

/// Load all active adapter slots (standard LoRAs, DoRAs, composed views, and Fun-Acc PDD
/// overlays) into one combined `Arc<LoraSet>` plus an optional [`LoadedPddBundle`].
///
/// For any Fun-Acc PDD slot (or composed view carrying PDD markers), excludes `proj_out` from the
/// base LoRA stack and returns its validated per-step `proj_out.heads` + `PddPlan` JSON for
/// atomic commit through `HostAuthorSession::sync_loras_with_dim0_slices`.
pub fn load_model_adapter_bundle(
    model_label: &str,
    lora_slots: &[(String, Arc<Checkpoint>, f32)],
    weights: &dyn strassen::author::WeightResolver,
    default_slot: &str,
) -> Result<(Arc<LoraSet>, Option<LoadedPddBundle>)> {
    if lora_slots.is_empty() {
        return Ok((LoraSet::empty_arc(), None));
    }
    let mut owners = lora_slots
        .iter()
        .filter(|(_, ck, _)| strassen_model::checkpoint_has_pdd_markers(ck));
    let Some((owner, _, _)) = owners.next() else {
        return Ok((load_model_lora_set(model_label, lora_slots)?, None));
    };
    if let Some((other, _, _)) = owners.next() {
        return Err(Error::Weights(format!(
            "{model_label} multiple PDD owners: {owner} and {other}"
        )));
    }

    let mut set = LoraSet::empty();
    let mut pdd_bundle: Option<LoadedPddBundle> = None;

    for (slot_name, ck, strength) in lora_slots {
        let sha = &ck.id().sha256;
        let is_composed = has_composed_view_asset(ck);
        let has_pdd = strassen_model::checkpoint_has_pdd_markers(ck);

        if is_composed && has_pdd {
            let composed = strassen_model::load_composed_pdd_adapters(ck)?;
            if let Some(overlay) = composed.pdd {
                let plan_json = serde_json::to_value(&overlay.plan).map_err(|e| {
                    Error::Weights(format!("{model_label} serialize PddPlan: {e}"))
                })?;
                for mut ad in overlay.lora.adapters().iter().cloned() {
                    ad.name = format!("{slot_name}:{sha}:pdd:{}", ad.name);
                    set.push(ad);
                }
                pdd_bundle = Some((overlay.heads, plan_json));
            }
            for (idx, (name, loras)) in composed.loras.into_iter().enumerate() {
                for mut ad in loras.adapters().iter().cloned() {
                    ad.name = format!("{slot_name}:{sha}:composed:{idx}:{name}");
                    set.push(ad);
                }
            }
        } else if has_pdd {
            let overlay = strassen_model::load_pdd_overlay_from_checkpoint(
                ck,
                format!("{slot_name}:{sha}"),
                *strength,
            )?;
            let plan_json = serde_json::to_value(&overlay.plan)
                .map_err(|e| Error::Weights(format!("{model_label} serialize PddPlan: {e}")))?;
            for mut ad in overlay.lora.adapters().iter().cloned() {
                ad.name = format!("{slot_name}:{sha}:pdd");
                set.push(ad);
            }
            pdd_bundle = Some((overlay.heads, plan_json));
        } else {
            let single = load_model_lora_set(model_label, &[(slot_name.clone(), Arc::clone(ck), *strength)])?;
            for ad in single.adapters() {
                set.push(ad.clone());
            }
        }
    }

    let (heads, plan) = pdd_bundle.ok_or_else(|| {
        Error::Weights(format!("{model_label} missing PDD heads for {owner}"))
    })?;
    // Both loaders validate the leading dimension against the schedule. Check
    // every head against the mounted projection before committing any overlay.
    let projection = weights
        .resolve(default_slot, "proj_out.weight")
        .map_err(|e| Error::Weights(format!("{model_label} PDD projection: {e}")))?;
    if projection.shape.as_deref() != Some(&heads.shape()[1..]) {
        return Err(Error::Weights(format!(
            "{model_label} PDD heads {:?} do not match {default_slot}:proj_out.weight {:?}",
            heads.shape(), projection.shape
        )));
    }
    Ok((Arc::new(set), Some((heads, plan))))
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
        Tensor as TfTensor,
    };
    use tensorfs::store::Store;

    use super::*;

    #[test]
    fn the_package_says_whether_its_lora_runs_and_the_request_how_strongly() {
        let package = BTreeMap::from([("turbo_lora".to_owned(), 1.0), ("pose".to_owned(), 0.0)]);
        let asked = BTreeMap::from(["my_turbo", "pose", "depth", "style"].map(|slot| (slot.to_owned(), 0.7)));
        let expected = [("my_turbo", 0.7), ("pose", 0.0), ("style", 0.7), ("turbo_lora", 1.0)].map(|(slot, strength)| (slot.to_owned(), strength));
        assert_eq!(at_strengths_asked(&package, &asked), BTreeMap::from(expected));
        assert_eq!(at_strengths_asked(&package, &BTreeMap::new()), package);
    }

    #[test]
    fn extract_and_load_standalone_and_composed_loras_for_h3_image_and_flux3_klein() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let d = 8usize;
        let r = 2usize;
        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&vec![0.1f32; d * d]);
        let (a_off, a_len) = push_f32(&vec![0.25f32; r * d]);
        let (b_off, b_len) = push_f32(&vec![0.5f32; d * r]);
        let (alpha_off, alpha_len) = push_f32(&[16.0f32]);
        let slab = tensorfs::format::SLAB_ALIGN as usize;
        if !chunk.len().is_multiple_of(slab) {
            chunk.resize(chunk.len() + (slab - (chunk.len() % slab)), 0);
        }
        let obj = store.put_bytes(&chunk).unwrap();

        let make_ck = |comp: Component| -> Arc<Checkpoint> {
            use tensorfs::format::{
                COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_DIT, ComponentV2, GROUP_PINNED_SHARED,
                GroupKind, GroupMeta,
            };
            let arch = if comp.class.library.contains("lora") {
                COZY_ARCH_LORA
            } else {
                COZY_ARCH_MINIMAX_H3_DIT
            };
            let tensor_groups = vec![GROUP_PINNED_SHARED; comp.tensors.len()];
            let groups = BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: obj.length,
                },
            )]);
            let hdr = Header::new_v2(
                vec![obj.clone()],
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: arch.into(),
                    groups,
                    tensor_groups,
                }],
                Metadata::new(),
            )
            .unwrap();
            let r = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r.sha256).unwrap())
        };

        let loc = |offset, length| Body::Data(Location { chunk: 0, offset, length });

        // Plain base checkpoint without LoRAs.
        let base_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("h3.image", "1", "MiniMaxH3ImageTransformer2DModel"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "transformer_blocks.0.attn.to_q.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        // Standalone LoRA matching `banyenbkk/h3-image-reference-fidelity@0.1.1` keys + per-tensor alpha.
        let mut h3_cfg = Config::new();
        h3_cfg.insert("lora_alpha".into(), json!(16));
        let h3_lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("h3.lora", "1", "H3ImageRefFidelity"),
            config: h3_cfg,
            tensors: vec![
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.alpha".into(),
                    dtype: TfDtype::F32,
                    shape: vec![1],
                    body: loc(alpha_off, alpha_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        // Standalone LoRA matching `anwoj/flux3-klein-identity-v1@0.1.1` keys (config `lora_alpha` only).
        let mut f3_cfg = Config::new();
        f3_cfg.insert("lora_alpha".into(), json!(16));
        let flux3_lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("flux3klein.lora", "1", "Flux3KleinIdentity"),
            config: f3_cfg,
            tensors: vec![
                TfTensor {
                    key: "mode_blocks.image.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "mode_blocks.image.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        // Optional companion slot ("edit_lora") must be skipped even if passed in `slots`.
        let slots = extract_transformer_lora_slots(
            &base_ck,
            [
                ("model", &base_ck),
                ("h3_fidelity", &h3_lora_ck),
                ("flux3_identity", &flux3_lora_ck),
                ("edit_lora", &h3_lora_ck),
            ],
        );
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].0, "flux3_identity");
        assert_eq!(slots[1].0, "h3_fidelity");

        let set = load_transformer_lora_set("test", &slots).unwrap();
        assert_eq!(set.len(), 2);
        let h3_deltas = set.deltas_for("transformer_blocks.0.attn.to_q");
        assert_eq!(h3_deltas.len(), 1);
        assert!((h3_deltas[0].effective_scale - 8.0).abs() < 1e-6); // strength 1.0 * alpha 16 / rank 2
        let f3_deltas = set.deltas_for("mode_blocks.image.0.attn.to_q");
        assert_eq!(f3_deltas.len(), 1);
        assert!((f3_deltas[0].effective_scale - 8.0).abs() < 1e-6);

        // Composed adapter view (`transformer/model_adapters.json` created by UI/CLI `--lora`).
        let graph = json!({
            "adapters": [{"ref": "anwoj/flux3-klein-identity-v1@0.1.1", "strength": 0.85, "component": "transformer"}],
            "layers": [{
                "component": "transformer",
                "target": "mode_blocks.image.0.ff.linear_in",
                "adapter": "adapter_0",
                "rank": r,
                "alpha": 16.0,
                "strength": 0.85,
                "dora": false
            }]
        });
        let graph_obj = store.put_bytes(&serde_json::to_vec(&graph).unwrap()).unwrap();
        let mut comp_assets = BTreeMap::new();
        comp_assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), graph_obj);
        let composed_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("flux3", "1", "Flux3Transformer2DModel"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "mode_blocks.image.0.ff.linear_in.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, d as u64],
                    body: loc(base_off, base_len),
                },
                TfTensor {
                    key: "mode_blocks.image.0.ff.linear_in.lora_A.adapter_0.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "mode_blocks.image.0.ff.linear_in.lora_B.adapter_0.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: comp_assets,
            ..Default::default()
        });
        let comp_slots = extract_transformer_lora_slots(&composed_ck, [("model", &composed_ck)]);
        assert_eq!(comp_slots.len(), 1);
        assert_eq!(comp_slots[0].0, "__composed_view__");
        let comp_set = load_transformer_lora_set("FLUX.3 Klein", &comp_slots).unwrap();
        assert_eq!(comp_set.len(), 1);
        let comp_deltas = comp_set.deltas_for("mode_blocks.image.0.ff.linear_in");
        assert_eq!(comp_deltas.len(), 1);
        assert!((comp_deltas[0].strength - 0.85).abs() < 1e-6);
        assert!((comp_deltas[0].effective_scale - 6.8).abs() < 1e-5); // strength 0.85 * alpha 16 / rank 2

        // A strength no f32 holds is refused with the LoRA's name.
        let mut strong = graph.clone();
        strong["adapters"][0]["strength"] = json!(1e39);
        strong["layers"][0]["strength"] = json!(1e39);
        let mut comp = composed_ck.component("transformer").unwrap().clone();
        comp.assets.insert(
            COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
            store.put_bytes(&serde_json::to_vec(&strong).unwrap()).unwrap(),
        );
        let refused = load_transformer_lora_set("test", &[("model".into(), make_ck(comp), 1.0)])
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        let named = format!(
            "LoRA {} at strength 1e39",
            strong["adapters"][0]["ref"].as_str().unwrap()
        );
        assert!(refused.contains(&named), "{refused}");

        // A package-owned adapter and an engine-composed caller adapter may
        // legitimately target the same projection of the selected reference trunk.
        let mut view = composed_ck.component("transformer").unwrap().clone();
        view.name = "transformer_ref".into();
        view.config = serde_json::from_value(
            serde_json::to_value(minimax_h3::MinimaxH3Config::ref2va()).unwrap(),
        )
        .unwrap();
        view.tensors[0].key = "mode_blocks.image.0.ff.linear_in.base_layer.weight".into();
        let mut graph = graph;
        graph["format"] = json!("cozy.model.lora/1");
        graph["adapters"][0]["component"] = json!("transformer_ref");
        graph["adapters"][0]["kind"] = json!("lora");
        graph["adapters"][0]["strength"] = json!(-0.25);
        graph["layers"][0]["component"] = json!("transformer_ref");
        graph["layers"][0]["strength"] = json!(-0.25);
        let mut weights = strassen_model::WeightSlots::new();
        weights.insert_checkpoint("plate", Arc::clone(&h3_lora_ck), None);
        graph["adapters"][0]["ref"] = json!(h3_lora_ck.id().id());
        let duplicate = serde_json::from_value(graph.clone()).unwrap();
        assert!(validate_caller_graph(&duplicate, &view, &weights).is_err());
        graph["adapters"][0]["ref"] = json!(flux3_lora_ck.id().id());
        view.assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.into(), store.put_bytes(&serde_json::to_vec(&graph).unwrap()).unwrap());
        let caller = make_ck(view.clone());
        let mount = || strassen::author::CheckpointWeightStore::from_checkpoint("model", Arc::clone(&caller), "transformer_ref").unwrap();
        let mounted = mount();
        let plan = strassen_model::EntrypointMountPlan {
            primary_quant_slot: Some(("model".into(), Some("transformer_ref".into()))),
            ..Default::default()
        };
        assert!(custom_caller_view(&plan, &weights).unwrap().is_none());
        weights.insert_checkpoint("model", Arc::clone(&caller), None);
        weights.insert_checkpoint("primary", Arc::clone(&caller), None);
        let (active, component) = custom_caller_view(&plan, &weights).unwrap().unwrap();
        let empty = LoraSet::empty_arc();
        let append = |stack: &mut Arc<LoraSet>| append_caller_loras("test", active, component, stack, &mounted, "model", &weights).unwrap();
        let mut caller_only = Arc::clone(&empty);
        append(&mut caller_only);
        assert_eq!(caller_only.len(), 1);
        assert!(empty.is_empty());
        let mut stack = Arc::new((*comp_set).clone());
        append(&mut stack);
        let deltas = stack.deltas_for("mode_blocks.image.0.ff.linear_in");
        assert_eq!(deltas.len(), 2);
        assert!((deltas[0].effective_scale - 6.8).abs() < 1e-5);
        assert_eq!(deltas[1].effective_scale, -2.0);
        // One mounted base, adding and removing the caller. Each update is
        // rank 2 with both factors constant, so every B*A coefficient is 0.25.
        for (set, scale) in
            [(&comp_set, 6.8f32), (&stack, 4.8), (&stack, 4.8), (&comp_set, 6.8), (&caller_only, -2.0), (&empty, 0.0)]
        {
            mounted.set_adapters(Arc::clone(set)).unwrap();
            let values = mounted.read_f32("model", "mode_blocks.image.0.ff.linear_in.weight").unwrap();
            assert!(values.iter().all(|v| (*v - (0.1 + 0.25 * scale)).abs() < 1e-5));
        }
        // H3's own resolver through what the GPU host calls: the caller's LoRA joins the package's
        // stack, a repeat keeps it, and dropping the LoRA builds the package's alone.
        let h3 = minimax_h3::video_package();
        let request = json!({"prompt": {"text": "waves", "references": [{"name": "hero", "file": "ref"}]}, "turbo": false});
        let meta = strassen_model::PrepareMeta { application: "h3:app".into(), ..Default::default() };
        let (_, hints) = h3.begin_prepare("generate", request, &meta).unwrap();
        let plan = strassen_model::EntrypointMountPlan { default_slot: "model".into(), ..plan };
        let adapters = |weights: &strassen_model::WeightSlots, held: &[WarmAdapterKey], fingerprint: Option<&[String]>| {
            let resolve = h3.resolve_request_adapters.unwrap();
            let mut gone = 0;
            let mut let_go = || gone += 1;
            let mut old = strassen_model::HeldAdapters::new(fingerprint.map(<[String]>::to_vec), &mut let_go);
            let resolved = request_adapters("H3", resolve, &hints, &plan, weights, &mounted, held, &mut old).unwrap();
            assert_eq!(gone, i32::from(fingerprint.is_some() && resolved.is_some()), "what's held goes only when others come");
            resolved
        };
        let (with, held) = adapters(&weights, &[], None).unwrap();
        assert_eq!(with.loras.deltas_for("mode_blocks.image.0.ff.linear_in").len(), 1);
        assert!(adapters(&weights, &held, Some(&with.fingerprint)).is_none());
        // A demoted model comes back with that stack, though a repeat doesn't send it again.
        let engine = strassen::engine::Engine::cpu(strassen::SmArch::Sm120);
        let host = strassen_model::HostAuthorSession::open_cpu(Arc::clone(&engine), Arc::new(mount())).unwrap();
        let mut session = crate::plugin_host::WarmEntrypointSession::new(host);
        let mut harness = strassen_model::LocalRunHarness::new().with_engine(engine);
        let mut run = |session: &mut crate::plugin_host::WarmEntrypointSession, loras: &Arc<LoraSet>| {
            let mut env = harness.env().with_loras(Arc::clone(loras));
            let out = session.host_mut().run_request(&mut env, 1, |req| Box::pin(async move {
                let x = req.import(strassen::author::HostTensor::from_f32(&[1.0; 8], [1, 8])?).await?;
                let y = req.compute(&x, |ops, v| ops.linear("mode_blocks.image.0.ff.linear_in", v, 8)).await?;
                req.readback(&y).await
            }));
            out.unwrap().to_f32().unwrap()
        };
        assert!(run(&mut session, &empty).iter().all(|v| (v - 0.8).abs() < 1e-5));
        session.host_mut().sync_loras(&with.loras).unwrap();
        for _ in 0..2 {
            assert!(run(&mut session, &with.loras).iter().all(|v| (v + 3.2).abs() < 1e-5));
            session.demote();
            assert_eq!(session.host_mut().resident_pinned_bytes(), 0);
        }
        let mut plain = strassen_model::WeightSlots::new();
        let bare = Component { name: view.name.clone(), config: view.config.clone(), ..base_ck.component("transformer").unwrap().clone() };
        plain.insert_checkpoint("primary", make_ck(bare), None);
        let (without, none) = adapters(&plain, &held, Some(&with.fingerprint)).unwrap();
        assert!(without.loras.is_empty() && none.is_empty());
        // Before another stack is read, the old one's RAM is free and the weights are the model's own (cr-704).
        let old = Arc::downgrade(&with.loras);
        session.hold_adapters(with, held).unwrap();
        assert!(old.upgrade().is_some());
        session.let_go_of_adapters().unwrap();
        assert!(old.upgrade().is_none());
        assert!(run(&mut session, &empty).iter().all(|v| (v - 0.8).abs() < 1e-5));
        // The same where a package has no resolver of its own: a repeat reads nothing, and the old LoRA is gone once another is read, even
        // if that one can't be. The next request has no trace of it.
        assert_eq!(session.hold_loras("Test", &comp_slots, "model").unwrap(), Some(false));
        assert_eq!(session.hold_loras("Test", &comp_slots, "model").unwrap(), None);
        let held = Arc::clone(&session.active_loras);
        assert!(run(&mut session, &held).iter().all(|v| (v - 14.4).abs() < 1e-4));
        // The heads that a speed-up LoRA brings go with it.
        let (pdd, heads) = (strassen_model::PDD_SLOT, strassen::author::HostTensor::from_f32(&[0.5; 16], [2, 4, 2]).unwrap());
        session.host_mut().sync_loras_with_dim0_slices(&held, Some((pdd, "pdd_head", Some(&heads))), Some((pdd, None))).unwrap();
        let head = |session: &mut crate::plugin_host::WarmEntrypointSession| strassen::author::WeightResolver::resolve(session.host_mut().store().as_ref(), pdd, "pdd_head.0.weight").is_ok();
        assert!(head(&mut session));
        let old = Arc::downgrade(&held);
        drop(held);
        assert!(session.hold_loras("Test", &[("lora".into(), Arc::clone(&base_ck), 1.0)], "model").is_err());
        assert!(old.upgrade().is_none() && !head(&mut session));
        assert_eq!(session.hold_loras("Test", &[], "model").unwrap(), None);
        assert!(run(&mut session, &empty).iter().all(|v| (v - 0.8).abs() < 1e-5));

        weights.insert_checkpoint("unexpected", Arc::clone(&composed_ck), None);
        assert!(custom_caller_view(&plan, &weights).is_err());
        let check = |g: &Value, c: &Component| validate_caller_graph(&serde_json::from_value(g.clone()).unwrap(), c, &weights);
        let mut conflicting = graph.clone();
        conflicting["layers"][0]["strength"] = json!(0.5);
        assert!(check(&conflicting, &view).is_err());
        let mut extra = view.clone();
        let mut hidden = view.tensors[1].clone();
        hidden.key = "other.lora_A.adapter_0.weight".into();
        extra.tensors.push(hidden);
        assert!(check(&graph, &extra).is_err());
        graph["layers"].as_array_mut().unwrap().clear();
        assert!(check(&graph, &view).is_err());
        graph["adapters"][0]["strength"] = json!(0.0);
        view.tensors.truncate(1);
        assert!(check(&graph, &view).is_ok());

        // Adapter keys are deterministic and distinguish strength changes.
        let keys_a = transformer_adapter_keys(&comp_slots);
        let mut comp_slots_b = comp_slots.clone();
        comp_slots_b[0].2 = 0.5;
        let keys_b = transformer_adapter_keys(&comp_slots_b);
        assert_ne!(keys_a, keys_b);

        // Regression test: inactive `full`/`model` DiT slot carrying a composed view must NEVER
        // leak onto `active_dit` or double-apply LoRAs when both `model` and `full` are bound.
        let dual_slots = extract_transformer_lora_slots(
            &composed_ck,
            [
                ("image.models.model", &composed_ck),
                ("image.models.full", &h3_lora_ck),
                ("image.models.identity_lora", &flux3_lora_ck),
            ],
        );
        assert_eq!(dual_slots.len(), 2);
        assert_eq!(dual_slots[0].0, "__composed_view__");
        assert_eq!(dual_slots[1].0, "image.models.identity_lora");

        // Regression test: zero-strength composed view (`--lora foo:0.0` -> `layers: []`,
        // `strength: 0.0`) must load cleanly as an empty `LoraSet` instead of failing.
        let zero_graph = json!({
            "adapters": [{"ref": "anwoj/flux3-klein-identity-v1@0.1.1", "strength": 0.0, "component": "transformer"}],
            "layers": []
        });
        let zero_graph_obj = store
            .put_bytes(&serde_json::to_vec(&zero_graph).unwrap())
            .unwrap();
        let mut zero_assets = BTreeMap::new();
        zero_assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(), zero_graph_obj);
        let zero_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("flux3", "1", "Flux3Transformer2DModel"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "mode_blocks.image.0.ff.linear_in.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: zero_assets,
            ..Default::default()
        });
        let zero_slots = extract_transformer_lora_slots(&zero_ck, [("model", &zero_ck)]);
        assert_eq!(zero_slots.len(), 1);
        let zero_set = load_transformer_lora_set("FLUX.3 Klein", &zero_slots).unwrap();
        assert!(zero_set.is_empty());
    }

    /// Each built-in model that takes a LoRA: it's taken, and the session it runs in is named after the model.
    #[test]
    fn every_builtin_model_takes_a_lora_in_its_own_session() {
        use strassen_model::{PrepareMeta, SlotMountKind, WeightSlots};
        use tensorfs::format::{ComponentV2, GROUP_PINNED_SHARED, GroupKind, GroupMeta, SLAB_ALIGN};

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let graph = json!({
            "format": "cozy.model.lora/1",
            "adapters": [{"ref": "test/lora@0.1.0", "strength": 1.0, "component": "transformer"}],
            "layers": [{"component": "transformer", "target": "blocks.0.q", "adapter": "adapter_0", "rank": 2, "alpha": 2.0, "strength": 1.0, "dora": false}]
        });
        let graph = store.put_bytes(&serde_json::to_vec(&graph).unwrap()).unwrap();
        // A model of these components and architectures, with a LoRA on one of them or none.
        let model = |parts: &BTreeMap<&str, &str>, lora: Option<&str>| {
            let chunks: Vec<_> = (0..parts.len()).map(|i| store.put_bytes(&vec![i as u8; 3 * SLAB_ALIGN as usize]).unwrap()).collect();
            let components = parts.iter().zip(&chunks).enumerate().map(|(chunk, ((name, arch), object))| {
                let tensor = |place: u64, key: &str, shape: [u64; 2]| TfTensor {
                    key: key.into(),
                    dtype: TfDtype::F32,
                    shape: shape.into(),
                    body: Body::Data(Location { chunk: chunk as u64, offset: place * SLAB_ALIGN, length: shape[0] * shape[1] * 4 }),
                };
                let mut component = Component {
                    name: (*name).into(),
                    class: ClassRef::new("test", "1", *name),
                    tensors: vec![tensor(0, "blocks.0.q.weight", [8, 8])],
                    ..Default::default()
                };
                if lora == Some(*name) {
                    component.assets.insert(COMPOSED_ADAPTER_GRAPH_ASSET.into(), graph.clone());
                    component.tensors.push(tensor(1, "blocks.0.q.lora_A.adapter_0.weight", [2, 8]));
                    component.tensors.push(tensor(2, "blocks.0.q.lora_B.adapter_0.weight", [8, 2]));
                }
                ComponentV2 {
                    tensor_groups: vec![GROUP_PINNED_SHARED; component.tensors.len()],
                    component,
                    arch: (*arch).into(),
                    groups: BTreeMap::from([(GROUP_PINNED_SHARED, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: object.length })]),
                }
            });
            let header = Header::new_v2(chunks.clone(), None, components.collect(), Metadata::new()).unwrap();
            store.checkpoint_by_digest(&store.put_bytes(&header.to_cbor().unwrap()).unwrap().sha256).unwrap()
        };
        let bound = |checkpoint: Checkpoint| {
            let (mut weights, checkpoint) = (WeightSlots::new(), Arc::new(checkpoint));
            for slot in ["primary", "transformer", "model", "vae"] {
                weights.insert_checkpoint(slot, Arc::clone(&checkpoint), None);
            }
            (weights, checkpoint)
        };

        let registry = crate::plugin_host::PluginRegistry::default_builtin();
        let (mut declared, mut taken, mut named_by_host) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for spec in registry.packages() {
            let package = registry.resolve(spec.id).unwrap();
            let slots = || spec.slots.iter().chain(spec.entrypoints.iter().filter_map(|e| e.slots).flatten()).filter(|s| s.loras.is_some_and(|l| !l.is_empty()));
            declared.extend(slots().flat_map(|s| s.loras.unwrap()).map(|component| (package.spec().id, *component)));
            let meta = PrepareMeta { application: spec.application.into(), ..Default::default() };
            let requests = [json!({"prompt": "waves"}), json!({"prompt": {"text": "waves", "references": [{"name": "hero", "file": "ref"}]}})];
            for (entrypoint, request) in spec.entrypoints.iter().flat_map(|e| requests.iter().map(move |r| (e.name, r))) {
                let Ok((_, hints)) = package.begin_prepare(entrypoint, request.clone(), &meta) else { continue };
                for slot in slots() {
                    let mut parts: BTreeMap<_, _> = slot.components.iter().chain(slot.loras.unwrap()).map(|name| (*name, "cozy.test/1")).collect();
                    let plan = |weights: &WeightSlots| package.build_mount_plan(weights, &hints).unwrap().unwrap();
                    for mount in plan(&bound(model(&parts, None)).0).slots {
                        if let SlotMountKind::CheckpointComponent { preferred_components, expected_arch: Some(arch), .. } = mount.kind {
                            parts.iter_mut().filter(|(name, _)| preferred_components.iter().any(|p| p == *name)).for_each(|(_, a)| *a = arch);
                        }
                    }
                    let (weights, own) = bound(model(&parts, None));
                    let session = plan(&weights).warm_key;
                    for component in slot.loras.unwrap() {
                        let (mut weights, view) = bound(model(&parts, Some(component)).over(&own.id().sha256));
                        // As with H3's upscaler: only some requests bring it, and it isn't in the name either.
                        for part in package.companion_slots() {
                            weights.insert_checkpoint(part.slot_name, Arc::new(model(&BTreeMap::from([(part.component_name, "cozy.test/1")]), None)), None);
                        }
                        let plan = plan(&weights);
                        let which = format!("{} {entrypoint}, a LoRA on {component}", spec.id);
                        assert_eq!(plan.warm_key, session, "{which}");
                        match &session {
                            Some(key) => assert_eq!(key.primary_sha.as_ref(), Some(&own.id().sha256), "{which}"),
                            None => _ = named_by_host.insert(package.spec().id),
                        }
                        if package.resolve_request_adapters().is_none() {
                            let slots = extract_plugin_lora_slots(&view, [], &hints.lora_activations);
                            assert_eq!(load_model_lora_set("test", &slots).unwrap().len(), 1, "{which}");
                        } else if plan.primary_quant_slot.as_ref().is_some_and(|(_, trunk)| trunk.as_deref() == Some(*component)) {
                            assert!(custom_caller_view(&plan, &weights).unwrap_or_else(|e| panic!("{which}: {e}")).is_some(), "{which}");
                            let (weights, _) = bound(model(&parts, Some(component)).over(&"0".repeat(64)));
                            assert!(custom_caller_view(&plan, &weights).is_err(), "{which}: one made for another model");
                        } else {
                            continue;
                        }
                        taken.insert((package.spec().id, *component));
                    }
                }
            }
        }
        assert_eq!(taken, declared);
        // Klein leaves its session's name to the host.
        assert_eq!(Vec::from_iter(named_by_host), ["_/flux.3-klein"]);
    }

    #[test]
    fn extract_plugin_lora_slots_handles_model_component_per_module_alpha_and_companions() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let d = 8usize;
        let r = 2usize;
        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&vec![0.1f32; d * d]);
        let (a_off, a_len) = push_f32(&vec![0.25f32; r * d]);
        let (b_off, b_len) = push_f32(&vec![0.5f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();
        let loc = |offset, length| Body::Data(Location { chunk: 0, offset, length });

        let make_ck_comps = |comps: Vec<Component>| -> Arc<Checkpoint> {
            let hdr = Header::new(vec![obj.clone()], None, comps, Metadata::new()).unwrap();
            let r = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r.sha256).unwrap())
        };

        let base_ck = make_ck_comps(vec![Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "layers.0.proj.q.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        }]);

        // `chinoll/moss-image-edit@0.1.0` layout: LoRA weights in component `"model"` with
        // per-module `modules.<target>.alpha`.
        let mut edit_cfg = Config::new();
        edit_cfg.insert(
            "modules".into(),
            json!({
                "layers.0.proj.q": { "rank": r, "alpha": 12.0 }
            }),
        );
        let edit_lora_ck = make_ck_comps(vec![Component {
            name: "model".into(),
            class: ClassRef::new("moss.lora", "1", "MossEditLora"),
            config: edit_cfg,
            tensors: vec![
                TfTensor {
                    key: "layers.0.proj.q.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "layers.0.proj.q.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        }]);

        // `thedeoxen/moss-image-*-controlnet@0.1.0` layout: empty `"model"` + populated `"transformer"`.
        let mut ctrl_cfg = Config::new();
        ctrl_cfg.insert("lora_alpha".into(), json!(8.0));
        let ctrl_depth_ck = make_ck_comps(vec![
            Component {
                name: "model".into(),
                class: ClassRef::new("moss.lora", "1", "EmptyMeta"),
                config: Config::default(),
                tensors: Vec::new(),
                assets: BTreeMap::new(),
                ..Default::default()
            },
            Component {
                name: "transformer".into(),
                class: ClassRef::new("moss.lora", "1", "MossDepthControlLora"),
                config: ctrl_cfg,
                tensors: vec![
                    TfTensor {
                        key: "layers.0.proj.k.lora_A.weight".into(),
                        dtype: TfDtype::F32,
                        shape: vec![r as u64, d as u64],
                        body: loc(a_off, a_len),
                    },
                    TfTensor {
                        key: "layers.0.proj.k.lora_B.weight".into(),
                        dtype: TfDtype::F32,
                        shape: vec![d as u64, r as u64],
                        body: loc(b_off, b_len),
                    },
                ],
                assets: BTreeMap::new(),
                ..Default::default()
            },
        ]);

        // `fal/flux-2-dev-turbo@0.2.0` style LoRA in `"model"` component.
        let mut turbo_cfg = Config::new();
        turbo_cfg.insert("lora_alpha".into(), json!(1.0));
        let turbo_lora_ck = make_ck_comps(vec![Component {
            name: "model".into(),
            class: ClassRef::new("flux2.lora", "1", "Flux2DevTurbo"),
            config: turbo_cfg,
            tensors: vec![
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        }]);

        let style_lora_ck = make_ck_comps(vec![Component {
            name: "transformer".into(),
            class: ClassRef::new("moss.lora", "1", "CallerStyle"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "layers.0.proj.v.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "layers.0.proj.v.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        }]);

        let bound = [
            ("model", &base_ck),
            ("generate.models.edit_lora", &edit_lora_ck),
            ("edit_lora", &edit_lora_ck),
            ("control_depth", &ctrl_depth_ck),
            ("depth", &ctrl_depth_ck),
            ("generate.models.turbo_lora", &turbo_lora_ck),
            ("style_lora", &style_lora_ck),
        ];

        // 1. Plain T2I (no activations): skips edit_lora, depth, turbo_lora; keeps ambient style_lora.
        let t2i = extract_plugin_lora_slots(&base_ck, bound, &BTreeMap::new());
        assert_eq!(t2i.len(), 1);
        assert_eq!(t2i[0].0, "style_lora");

        // 2. Edit activation: activates edit_lora ONCE (deduplicated) + ambient style_lora; uses per-module alpha=12.0.
        let mut edit_act = BTreeMap::new();
        edit_act.insert("edit_lora".to_owned(), 1.0);
        let edit_slots = extract_plugin_lora_slots(&base_ck, bound, &edit_act);
        assert_eq!(edit_slots.len(), 2);
        let edit_set = load_transformer_lora_set("MOSS-Image", &edit_slots).unwrap();
        let q_deltas = edit_set.deltas_for("layers.0.proj.q");
        assert_eq!(q_deltas.len(), 1);
        assert!((q_deltas[0].effective_scale - 6.0).abs() < 1e-6); // strength 1.0 * alpha 12.0 / rank 2

        // Production `PluginHost` path (`load_model_lora_set`) MUST also preserve per-module `alpha=12.0`.
        let model_edit_set = load_model_lora_set("MOSS-Image", &edit_slots).unwrap();
        let model_q_deltas = model_edit_set.deltas_for("layers.0.proj.q");
        assert_eq!(model_q_deltas.len(), 1);
        assert!(
            (model_q_deltas[0].effective_scale - 6.0).abs() < 1e-6,
            "load_model_lora_set must honor modules.<target>.alpha=12.0, got scale {}",
            model_q_deltas[0].effective_scale
        );

        // 3. Control activation (`depth` at 0.75): skips edit_lora, loads populated `"transformer"`
        //    from `thedeoxen` dual-component checkpoint ONCE at strength 0.75.
        let mut ctrl_act = BTreeMap::new();
        ctrl_act.insert("depth".to_owned(), 0.75);
        let ctrl_slots = extract_plugin_lora_slots(&base_ck, bound, &ctrl_act);
        assert_eq!(ctrl_slots.len(), 2);
        let depth_slot = ctrl_slots
            .iter()
            .find(|(n, _, _)| n.contains("depth"))
            .expect("depth slot present");
        assert!((depth_slot.2 - 0.75).abs() < 1e-6);
        let ctrl_set = load_transformer_lora_set("MOSS-Image", &ctrl_slots).unwrap();
        let k_deltas = ctrl_set.deltas_for("layers.0.proj.k");
        assert_eq!(k_deltas.len(), 1);
        assert!((k_deltas[0].effective_scale - 3.0).abs() < 1e-6); // strength 0.75 * alpha 8.0 / rank 2

        // 4. Turbo activation (`turbo_lora` at 1.0): loads `"model"` component turbo LoRA cleanly.
        let mut turbo_act = BTreeMap::new();
        turbo_act.insert("turbo_lora".to_owned(), 1.0);
        let turbo_slots = extract_plugin_lora_slots(&base_ck, bound, &turbo_act);
        assert_eq!(turbo_slots.len(), 2);
        let turbo_set = load_transformer_lora_set("FLUX.2", &turbo_slots).unwrap();
        assert_eq!(turbo_set.deltas_for("transformer_blocks.0.attn.to_q").len(), 1);

        // 5. Negative finite LoRA strength (e.g. `-0.5` for anti-concepts / slider LoRAs) is
        //    preserved with negative `effective_scale`, while `0.0`, `-0.0`, `NaN`, and `±inf`
        //    are skipped cleanly.
        let mut neg_act = BTreeMap::new();
        neg_act.insert("style_lora".to_owned(), -0.5);
        neg_act.insert("depth".to_owned(), -0.25);
        neg_act.insert("edit_lora".to_owned(), 0.0);
        neg_act.insert("turbo_lora".to_owned(), f32::NAN);
        let neg_slots = extract_plugin_lora_slots(&base_ck, bound, &neg_act);
        assert_eq!(neg_slots.len(), 2);
        let neg_style = neg_slots
            .iter()
            .find(|(n, _, _)| n == "style_lora")
            .expect("negative style_lora preserved");
        assert!((neg_style.2 - (-0.5)).abs() < 1e-6);
        let neg_depth = neg_slots
            .iter()
            .find(|(n, _, _)| n.contains("depth"))
            .expect("negative depth preserved");
        assert!((neg_depth.2 - (-0.25)).abs() < 1e-6);
        let neg_set = load_transformer_lora_set("Anima", &neg_slots).unwrap();
        let neg_k = neg_set.deltas_for("layers.0.proj.k");
        assert_eq!(neg_k.len(), 1);
        assert!((neg_k[0].effective_scale - (-1.0)).abs() < 1e-6); // -0.25 * alpha 8.0 / rank 2
        let neg_model_set = load_model_lora_set("Anima", &neg_slots).unwrap();
        let neg_v = neg_model_set.deltas_for("layers.0.proj.v");
        assert_eq!(neg_v.len(), 1);
        assert!((neg_v[0].effective_scale - (-0.5)).abs() < 1e-6); // -0.5 * alpha 2.0 / rank 2

        for skipped in [0.0_f32, -0.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut act = BTreeMap::new();
            act.insert("style_lora".to_owned(), skipped);
            let slots = extract_plugin_lora_slots(&base_ck, bound, &act);
            assert!(
                slots.is_empty(),
                "style_lora with strength {skipped:?} must be skipped, got {} slots",
                slots.len()
            );
        }

        // 6. Runtime single-component and multi-component loaders inherit unified PEFT safety.
        let mut bad_alpha_cfg = Config::new();
        bad_alpha_cfg.insert("lora_alpha".into(), json!("16"));
        for (cfg, keys) in [
            (Config::default(), ["layers.0.proj.q.lora_A.red.weight", "layers.0.proj.q.lora_B.blue.weight"]),
            (bad_alpha_cfg, ["layers.0.proj.q.lora_A.weight", "layers.0.proj.q.lora_B.weight"]),
        ] {
            let bad_ck = make_ck_comps(vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("moss.lora", "1", "Invalid"),
                config: cfg,
                tensors: vec![
                    TfTensor { key: keys[0].into(), dtype: TfDtype::F32, shape: vec![r as u64, d as u64], body: loc(a_off, a_len) },
                    TfTensor { key: keys[1].into(), dtype: TfDtype::F32, shape: vec![d as u64, r as u64], body: loc(b_off, b_len) },
                ],
                assets: BTreeMap::new(),
                ..Default::default()
            }]);
            let slot = [("bad".to_owned(), bad_ck, 1.0)];
            assert!(matches!(load_transformer_lora_set("Test", &slot), Err(Error::Weights(_))));
            assert!(matches!(load_model_lora_set("Test", &slot), Err(Error::Weights(_))));
        }
    }
}
