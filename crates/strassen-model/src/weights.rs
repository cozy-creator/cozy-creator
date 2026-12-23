//! Named weight-slot & shared-resource container exposed on [`crate::RunCtx::weights`].

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use strassen::WeightLoader;
use tensorfs::store::Checkpoint;

use crate::error::{ModelError, Result};

/// Host-attached resource key storing `Vec<String>` of active LoRA slot names bound for the
/// current invocation (e.g. `"turbo_lora"`, `"__composed_view__"`, `"edit_lora"`, `"depth"`).
pub const ACTIVE_LORA_SLOTS_RESOURCE_KEY: &str = "active_lora_slots";

/// Shared [`WeightSlots`] resource key carrying ordered active non-base adapter checkpoints
/// (`Vec<AdapterCheckpointSlot>`) bound by the host for models with specialized adapter stacks
/// (e.g. Fun Acc PDD, control-mode `img_in.modules_to_save`, conditional LoRA slots).
pub const ADAPTER_SLOTS_RESOURCE_KEY: &str = "adapter_slots";

/// Host-attached resource key storing the active model variant name (`String`).
pub const VARIANT_NAME_RESOURCE_KEY: &str = "variant_name";

/// Host-attached resource key storing explicitly unbound per-invoke slots
/// (`BTreeMap<String, (String, String)>`: `slot_name -> (code, reason)`).
pub const INVOKE_UNBOUND_RESOURCE_KEY: &str = "invoke_unbound";

/// Host-attached resource key storing the active quantization policy (`strassen::adapter::QuantPolicy`).
pub const QUANT_POLICY_RESOURCE_KEY: &str = "quant_policy";

/// Host-attached resource key storing the active VRAM budget in bytes (`u64`).
pub const VRAM_BUDGET_BYTES_RESOURCE_KEY: &str = "vram_budget_bytes";

/// Host-attached resource key storing the optional explicit software VRAM cap in bytes (`u64`).
pub const VRAM_CAP_BYTES_RESOURCE_KEY: &str = "vram_cap_bytes";

/// One active bound adapter/overlay checkpoint passed from the host into a [`crate::ModelPlugin`].
#[derive(Clone)]
pub struct AdapterCheckpointSlot {
    pub slot_name: String,
    pub checkpoint: Arc<Checkpoint>,
}

impl std::fmt::Debug for AdapterCheckpointSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdapterCheckpointSlot")
            .field("slot_name", &self.slot_name)
            .field("sha256", &self.checkpoint.id().sha256)
            .finish()
    }
}

/// One resolved runtime LoRA slot loaded by the host with its source checkpoint and [`LoraSet`],
/// delivered to [`crate::ModelSession::set_adapter_slots`] for slot-aware adapter hot-swaps.
#[derive(Clone)]
pub struct LoadedAdapterSlot {
    pub slot_name: String,
    pub checkpoint: Arc<Checkpoint>,
    pub strength: f32,
    pub loras: Arc<strassen::adapter::LoraSet>,
}

impl std::fmt::Debug for LoadedAdapterSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedAdapterSlot")
            .field("slot_name", &self.slot_name)
            .field("sha256", &self.checkpoint.id().sha256)
            .field("strength", &self.strength)
            .field("adapter_count", &self.loras.len())
            .finish()
    }
}

/// One bound model weight slot (e.g., `"transformer"`, `"vae"`, `"text_encoder"`).
#[derive(Clone)]
pub struct BoundWeightSlot {
    pub name: String,
    pub loader: Option<Arc<WeightLoader>>,
    pub checkpoint: Option<Arc<Checkpoint>>,
    pub component: Option<String>,
    pub path: Option<PathBuf>,
}

impl std::fmt::Debug for BoundWeightSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundWeightSlot")
            .field("name", &self.name)
            .field("has_loader", &self.loader.is_some())
            .field("has_checkpoint", &self.checkpoint.is_some())
            .field("component", &self.component)
            .field("path", &self.path)
            .finish()
    }
}

/// Named collection of bound weight slots, TensorFS checkpoints, and host-shared sub-model
/// resources (such as a pooled shared VAE) available to a [`crate::ModelPlugin`].
#[derive(Clone, Default)]
pub struct WeightSlots {
    slots: BTreeMap<String, BoundWeightSlot>,
    resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for WeightSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightSlots")
            .field("slots", &self.slots)
            .field("resources", &self.resources.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl WeightSlots {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a live [`WeightLoader`] under `slot_name`.
    pub fn insert_loader(
        &mut self,
        slot_name: impl Into<String>,
        loader: Arc<WeightLoader>,
    ) -> &mut Self {
        let name = slot_name.into();
        let entry = self.slots.entry(name.clone()).or_insert_with(|| BoundWeightSlot {
            name,
            loader: None,
            checkpoint: None,
            component: None,
            path: None,
        });
        entry.loader = Some(loader);
        self
    }

    /// Attach a live TensorFS [`Checkpoint`] (with optional default component name) under `slot_name`.
    pub fn insert_checkpoint(
        &mut self,
        slot_name: impl Into<String>,
        checkpoint: Arc<Checkpoint>,
        component: Option<String>,
    ) -> &mut Self {
        let name = slot_name.into();
        let entry = self.slots.entry(name.clone()).or_insert_with(|| BoundWeightSlot {
            name,
            loader: None,
            checkpoint: None,
            component: None,
            path: None,
        });
        entry.checkpoint = Some(checkpoint);
        if component.is_some() {
            entry.component = component;
        }
        self
    }

    /// Search named companions in caller priority order, then the embedded components.
    pub fn find_component(
        &self,
        primary: &Arc<Checkpoint>,
        slots: &[&str],
        components: &[&str],
    ) -> Option<(Arc<Checkpoint>, String)> {
        slots
            .iter()
            .filter_map(|slot| self.checkpoint(slot))
            .chain(std::iter::once(primary))
            .find_map(|ck| {
                components
                    .iter()
                    .copied()
                    .find(|name| ck.header().component(name).is_some())
                    .map(|name| (Arc::clone(ck), name.to_owned()))
            })
    }

    pub fn quant_policy(&self) -> strassen::adapter::QuantPolicy {
        self.resource::<strassen::adapter::QuantPolicy>(QUANT_POLICY_RESOURCE_KEY)
            .map(|p| (*p).clone())
            .unwrap_or_else(strassen::adapter::QuantPolicy::auto)
    }

    /// A follower only needs the transformer and the request's quantization policy.
    pub fn transformer_follower(
        checkpoint: Arc<Checkpoint>,
        policy: strassen::adapter::QuantPolicy,
    ) -> Self {
        let mut weights = Self::new();
        weights.insert_checkpoint("transformer", checkpoint, Some("transformer".into()));
        weights.insert_resource(QUANT_POLICY_RESOURCE_KEY, Arc::new(policy));
        weights
    }

    /// Attach a checkpoint path placeholder (useful for offline tests or lazy slots).
    pub fn insert_path(&mut self, slot_name: impl Into<String>, path: PathBuf) -> &mut Self {
        let name = slot_name.into();
        let entry = self.slots.entry(name.clone()).or_insert_with(|| BoundWeightSlot {
            name,
            loader: None,
            checkpoint: None,
            component: None,
            path: None,
        });
        entry.path = Some(path);
        self
    }

    /// Attach a host-managed shared sub-model resource (e.g., shared `Flux2Vae` + `Engine`).
    pub fn insert_resource<T: Any + Send + Sync + 'static>(
        &mut self,
        key: impl Into<String>,
        resource: Arc<T>,
    ) -> &mut Self {
        self.resources.insert(key.into(), resource);
        self
    }

    /// Look up a typed shared resource previously registered under `key`.
    pub fn resource<T: Any + Send + Sync + 'static>(&self, key: &str) -> Option<Arc<T>> {
        self.resources
            .get(key)
            .and_then(|arc| Arc::clone(arc).downcast::<T>().ok())
    }

    /// Whether `slot_name` is bound.
    pub fn has_slot(&self, slot_name: &str) -> bool {
        self.slots.contains_key(slot_name)
    }

    /// Look up a slot's live [`WeightLoader`].
    pub fn loader(&self, slot_name: &str) -> Option<&Arc<WeightLoader>> {
        self.slots.get(slot_name).and_then(|s| s.loader.as_ref())
    }

    /// Require a slot's live [`WeightLoader`], failing loudly if absent.
    pub fn require_loader(&self, slot_name: &str) -> Result<&Arc<WeightLoader>> {
        self.loader(slot_name).ok_or_else(|| {
            ModelError::Weights(format!("required weight slot `{slot_name}` is not loaded"))
        })
    }

    /// Look up a slot's TensorFS [`Checkpoint`].
    pub fn checkpoint(&self, slot_name: &str) -> Option<&Arc<Checkpoint>> {
        self.slots.get(slot_name).and_then(|s| s.checkpoint.as_ref())
    }

    /// Require a slot's TensorFS [`Checkpoint`], failing loudly if absent.
    pub fn require_checkpoint(&self, slot_name: &str) -> Result<&Arc<Checkpoint>> {
        self.checkpoint(slot_name).ok_or_else(|| {
            ModelError::Weights(format!(
                "required checkpoint slot `{slot_name}` is not bound"
            ))
        })
    }

    /// Look up the default component name recorded for `slot_name`.
    pub fn component_name(&self, slot_name: &str) -> Option<&str> {
        self.slots
            .get(slot_name)
            .and_then(|s| s.component.as_deref())
    }

    /// Look up an attached filesystem path for `slot_name`, if recorded.
    pub fn path(&self, slot_name: &str) -> Option<&Path> {
        self.slots.get(slot_name).and_then(|s| s.path.as_deref())
    }

    /// Sorted list of all bound slot names.
    pub fn slot_names(&self) -> Vec<&str> {
        self.slots.keys().map(String::as_str).collect()
    }

    /// Iterate over all bound `(slot_name, &Arc<Checkpoint>)` pairs in deterministic key order.
    pub fn checkpoints(&self) -> impl Iterator<Item = (&str, &Arc<Checkpoint>)> {
        self.slots
            .iter()
            .filter_map(|(k, v)| v.checkpoint.as_ref().map(|ck| (k.as_str(), ck)))
    }

    /// Collect all bound checkpoints deduplicated by content digest, preserving primary slot order.
    pub fn all_checkpoints(&self) -> Vec<Arc<Checkpoint>> {
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for priority in ["model", "transformer", "unet", "vae"] {
            if let Some(ck) = self.checkpoint(priority)
                && seen.insert(ck.id().sha256.clone())
            {
                out.push(Arc::clone(ck));
            }
        }
        for (_, ck) in self.checkpoints() {
            if seen.insert(ck.id().sha256.clone()) {
                out.push(Arc::clone(ck));
            }
        }
        out
    }

    /// Iterate over all bound slots in deterministic key order.
    pub fn iter_slots(&self) -> impl Iterator<Item = (&str, &BoundWeightSlot)> {
        self.slots.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Look up the first bound checkpoint whose slot name or final dot-separated leaf segment
    /// matches `leaf` (case-sensitive).
    pub fn checkpoint_by_leaf(&self, leaf: &str) -> Option<&Arc<Checkpoint>> {
        self.checkpoint_and_component_by_leaf(leaf).map(|(ck, _)| ck)
    }

    /// Look up the first bound `(checkpoint, component_name)` pair whose slot name or final
    /// dot-separated leaf segment matches `leaf` (case-sensitive).
    pub fn checkpoint_and_component_by_leaf(
        &self,
        leaf: &str,
    ) -> Option<(&Arc<Checkpoint>, Option<&str>)> {
        if let Some(slot) = self.slots.get(leaf)
            && let Some(ref ck) = slot.checkpoint
        {
            return Some((ck, slot.component.as_deref()));
        }
        self.slots
            .iter()
            .find(|(k, v)| {
                v.checkpoint.is_some()
                    && k.rsplit('.').next().unwrap_or(k.as_str()) == leaf
            })
            .and_then(|(_, v)| v.checkpoint.as_ref().map(|ck| (ck, v.component.as_deref())))
    }
}

/// Open the live loader under the host-provided quantization policy.
pub fn open_component_loader(
    engine: &Arc<strassen::Engine>,
    checkpoint: &Arc<Checkpoint>,
    component: &str,
    policy: strassen::adapter::QuantPolicy,
) -> Result<WeightLoader> {
    if checkpoint.header().component(component).is_none() {
        return Err(ModelError::Weights(format!(
            "missing checkpoint component `{component}`"
        )));
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        Ok(WeightLoader::from_checkpoint_live(
            Arc::clone(engine),
            Arc::clone(checkpoint),
            component,
            policy,
        )?)
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        let _ = (engine, policy);
        Err(ModelError::Weights(
            "live checkpoint loading requires CUDA or Metal".into(),
        ))
    }
}

use strassen::internal::tokenizer::Tokenizer;

/// Prefer a compatible shared resource, then a tokenizer embedded beside the
/// component weights, then the other components in checkpoint order.
pub fn load_checkpoint_tokenizer(
    checkpoint: &Checkpoint,
    weights: &WeightSlots,
    preferred_component: &str,
    required_token: Option<&str>,
) -> Result<Arc<Tokenizer>> {
    let compatible = |tok: &Tokenizer| required_token.is_none_or(|s| tok.token_to_id(s).is_some());
    if let Some(tokenizer) = weights.resource::<Tokenizer>("tokenizer")
        && compatible(&tokenizer)
    {
        return Ok(tokenizer);
    }
    let preferred = checkpoint.header().component(preferred_component);
    for comp in preferred.into_iter().chain(
        checkpoint
            .components()
            .iter()
            .filter(|c| c.name != preferred_component),
    ) {
        for asset in comp.assets.keys() {
            if (asset == "tokenizer.json" || asset.ends_with("/tokenizer.json"))
                && let Ok(bytes) = checkpoint.asset(&comp.name, asset)
                && let Ok(tokenizer) = Tokenizer::from_json_bytes(&bytes)
                && compatible(&tokenizer)
            {
                return Ok(Arc::new(tokenizer));
            }
        }
    }
    Err(ModelError::Weights(format!(
        "no compatible tokenizer.json for {preferred_component} (required token {required_token:?})"
    )))
}
