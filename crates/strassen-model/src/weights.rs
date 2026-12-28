//! Named weight-slot & shared-resource container exposed on [`crate::InvocationEnv::weights`].

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::sync::{Arc, Mutex, PoisonError};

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

/// Host-attached resource key storing the optional request-scoped scratch working directory (`PathBuf`).
pub const WORK_DIR_RESOURCE_KEY: &str = "work_dir";

/// One active bound adapter/overlay checkpoint passed from the host into a package run.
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
/// for slot-aware adapter hot-swaps.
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
    pub checkpoint: Option<Arc<Checkpoint>>,
    pub component: Option<String>,
}

impl std::fmt::Debug for BoundWeightSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundWeightSlot")
            .field("name", &self.name)
            .field("has_checkpoint", &self.checkpoint.is_some())
            .field("component", &self.component)
            .finish()
    }
}

/// A shared resource that is made when it's first asked for. If that fails, the next to ask tries again.
pub struct LazyResource<T> {
    made: Mutex<Option<Arc<T>>>,
    make: Box<dyn Fn() -> Option<Arc<T>> + Send + Sync>,
}

impl<T> LazyResource<T> {
    pub fn new(make: impl Fn() -> Option<Arc<T>> + Send + Sync + 'static) -> Self {
        Self {
            made: Mutex::new(None),
            make: Box::new(make),
        }
    }

    pub fn get(&self) -> Option<Arc<T>> {
        let mut made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        if made.is_none() {
            *made = (self.make)();
        }
        made.clone()
    }
}

/// Named collection of bound weight slots, TensorFS checkpoints, and host-shared sub-model
/// resources (such as a pooled shared VAE) available to a package run.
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
            checkpoint: None,
            component: None,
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

    /// Attach a host-managed shared sub-model resource (e.g. a tokenizer).
    pub fn insert_resource<T: Any + Send + Sync + 'static>(
        &mut self,
        key: impl Into<String>,
        resource: Arc<T>,
    ) -> &mut Self {
        self.resources.insert(key.into(), resource);
        self
    }

    /// Look up a typed shared resource previously registered under `key`: a `T`, or the first of a
    /// `Vec<Arc<LazyResource<T>>>` that can be made.
    pub fn resource<T: Any + Send + Sync + 'static>(&self, key: &str) -> Option<Arc<T>> {
        match Arc::clone(self.resources.get(key)?).downcast::<T>() {
            Ok(resource) => Some(resource),
            Err(other) => {
                let lazy = other.downcast_ref::<Vec<Arc<LazyResource<T>>>>()?;
                lazy.iter().find_map(|resource| resource.get())
            }
        }
    }

    /// Whether `slot_name` is bound.
    pub fn has_slot(&self, slot_name: &str) -> bool {
        self.slots.contains_key(slot_name)
    }

    /// Look up a slot's TensorFS [`Checkpoint`].
    pub fn checkpoint(&self, slot_name: &str) -> Option<&Arc<Checkpoint>> {
        self.slots.get(slot_name).and_then(|s| s.checkpoint.as_ref())
    }

    /// Return the primary bound model checkpoint (`"model"`, `"primary"`, or `"transformer"`).
    pub fn primary_model_checkpoint(&self) -> Option<&Arc<Checkpoint>> {
        self.checkpoint("model")
            .or_else(|| self.checkpoint("primary"))
            .or_else(|| self.checkpoint("transformer"))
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
            {
                match Tokenizer::from_json_bytes(&bytes) {
                    Ok(tokenizer) if compatible(&tokenizer) => return Ok(Arc::new(tokenizer)),
                    Ok(_) => {}
                    Err(e) => {
                        tracing::warn!(component = %comp.name, %asset, "tokenizer refused: {e}")
                    }
                }
            }
        }
    }
    Err(ModelError::Weights(format!(
        "no compatible tokenizer.json for {preferred_component} (required token {required_token:?})"
    )))
}

/// Prefetch only the TensorFS selections listed in `needs` (skipping excluded chunks)
/// via [`Checkpoint::ensure_selection`].
pub fn prefetch_checkpoint_needs(
    checkpoint: &Checkpoint,
    needs: &strassen::manifest::TensorNeedSet,
) -> Result<()> {
    let selections = needs.to_selections();
    if !selections.is_empty() {
        checkpoint
            .ensure_selection(&selections)
            .map_err(|e| ModelError::Weights(e.to_string()))?;
    }
    Ok(())
}

/// Serialize a filtered/renamed subset of tensors from a TensorFS [`Checkpoint`] component into
/// an in-memory `.safetensors` buffer, using a single batched `read_targets_host` fast path when
/// all selected tensors are plain `Body::Data` slices and falling back to per-tensor reads for
/// encoded tensors.
pub fn serialize_component_tensors_to_safetensors(
    checkpoint: &Checkpoint,
    comp_name: &str,
    map_key: impl Fn(&str) -> Option<String>,
) -> strassen::Result<Vec<u8>> {
    let comp = checkpoint.component(comp_name).map_err(|_| {
        let avail: Vec<&str> = checkpoint
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        strassen::Error::Weights(format!(
            "checkpoint is missing required `{comp_name}` component (available: {avail:?})"
        ))
    })?;

    let mut header = BTreeMap::<String, serde_json::Value>::new();
    let mut direct_locs: Vec<(&tensorfs::format::Location, usize)> = Vec::new();
    let mut all_direct = true;
    let mut cursor = 0usize;

    for tensor in &comp.tensors {
        let Some(out_key) = map_key(&tensor.key) else {
            continue;
        };
        match &tensor.body {
            tensorfs::format::Body::Data(at) => {
                let len = usize::try_from(at.length).map_err(|_| {
                    strassen::Error::Weights(format!(
                        "component `{comp_name}` safetensors tensor length overflow"
                    ))
                })?;
                let start = cursor;
                cursor = cursor.checked_add(len).ok_or_else(|| {
                    strassen::Error::Weights(format!(
                        "component `{comp_name}` safetensors payload overflow"
                    ))
                })?;
                if header
                    .insert(
                        out_key.clone(),
                        serde_json::json!({
                            "dtype": tensor.dtype.name(),
                            "shape": tensor.shape,
                            "data_offsets": [start, cursor],
                        }),
                    )
                    .is_some()
                {
                    return Err(strassen::Error::Weights(format!(
                        "duplicate mapped safetensors key `{out_key}` in component `{comp_name}`"
                    )));
                }
                direct_locs.push((at, len));
            }
            tensorfs::format::Body::Encoded { .. } => {
                all_direct = false;
                break;
            }
        }
    }

    if all_direct && !header.is_empty() {
        let header_bytes = serde_json::to_vec(&header)?;
        let payload_start = 8 + header_bytes.len();
        let mut out = vec![0u8; payload_start + cursor];
        out[..8].copy_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out[8..payload_start].copy_from_slice(&header_bytes);
        let mut targets: Vec<(&tensorfs::format::Location, &mut [u8])> =
            Vec::with_capacity(direct_locs.len());
        let mut rem = &mut out[payload_start..];
        for (at, len) in direct_locs {
            let (head, tail) = rem.split_at_mut(len);
            targets.push((at, head));
            rem = tail;
        }
        checkpoint
            .read_targets_host(&mut targets)
            .map_err(|e| strassen::Error::Weights(format!("batched read {comp_name}: {e}")))?;
        return Ok(out);
    }

    header.clear();
    let mut payload = Vec::new();
    cursor = 0usize;
    for tensor in &comp.tensors {
        let Some(out_key) = map_key(&tensor.key) else {
            continue;
        };
        let raw = checkpoint.read(comp_name, &tensor.key).map_err(|e| {
            strassen::Error::Weights(format!("read {comp_name}.{}: {e}", tensor.key))
        })?;
        let start = cursor;
        cursor = cursor.checked_add(raw.len()).ok_or_else(|| {
            strassen::Error::Weights(format!(
                "component `{comp_name}` safetensors payload overflow"
            ))
        })?;
        if header
            .insert(
                out_key.clone(),
                serde_json::json!({
                    "dtype": tensor.dtype.name(),
                    "shape": tensor.shape,
                    "data_offsets": [start, cursor],
                }),
            )
            .is_some()
        {
            return Err(strassen::Error::Weights(format!(
                "duplicate mapped safetensors key `{out_key}` in component `{comp_name}`"
            )));
        }
        payload.extend_from_slice(&raw);
    }

    if header.is_empty() {
        return Err(strassen::Error::Weights(format!(
            "component `{comp_name}` contains no matching tensors for safetensors export"
        )));
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Deserialize and validate a typed `cozytensors/2` component config from `component.config`,
/// refusing empty (legacy v1) configs loudly with [`tensorfs::format::V2_REQUIRED_ERROR`].
pub fn parse_v2_component_config<C>(
    component: &tensorfs::format::Component,
    validate: impl FnOnce(&mut C) -> strassen::Result<()>,
) -> strassen::Result<C>
where
    C: serde::de::DeserializeOwned,
{
    if component.config.is_empty() {
        return Err(strassen::Error::Config(format!(
            "component '{}' has empty config; {}",
            component.name,
            tensorfs::format::V2_REQUIRED_ERROR
        )));
    }
    let mut cfg: C = component.config_as().map_err(|e| {
        strassen::Error::Config(format!(
            "parse {} from cozytensors/2 component '{}': {e}",
            std::any::type_name::<C>(),
            component.name
        ))
    })?;
    validate(&mut cfg)?;
    Ok(cfg)
}

/// Batch-read selected plain (`Body::Data`) tensors from `comp_name` in bounded parallel
/// `read_targets_host` batches and insert them into `store` under `slot` converted to each
/// tensor's requested target dtype (`F32`, `F16`, or `BF16`).
///
/// Bounding each batch by both tensor count (`<= 64`, avoiding `EMFILE` on multi-chunk checkpoints
/// under default `ulimit -n = 1024`) and raw byte budget (`<= 256 MiB`, avoiding multi-GiB
/// duplicate host RAM spikes when aligning large BF16/F16 components) keeps mount fast and safe.
pub fn align_checkpoint_tensors_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    ck: &Checkpoint,
    comp_name: &str,
    target_dtype: impl Fn(&tensorfs::format::Tensor) -> Option<tensorfs::format::Dtype>,
) -> strassen::Result<usize> {
    const MAX_BATCH_TENSORS: usize = 64;
    const MAX_BATCH_BYTES: usize = 256 * 1024 * 1024;

    let comp = ck
        .component(comp_name)
        .map_err(|e| strassen::Error::Weights(e.to_string()))?;
    let mut selected: Vec<(&tensorfs::format::Tensor, tensorfs::format::Dtype, tensorfs::format::Location, usize)> =
        Vec::new();
    for meta in &comp.tensors {
        let tensorfs::format::Body::Data(loc) = meta.body else {
            continue;
        };
        let Some(desired_tfs) = target_dtype(meta) else {
            continue;
        };
        let byte_len = usize::try_from(loc.length).map_err(|_| {
            strassen::Error::Weights(format!("tensor {} byte len overflow", meta.key))
        })?;
        selected.push((meta, desired_tfs, loc, byte_len));
    }
    if selected.is_empty() {
        return Ok(0);
    }

    let total = selected.len();
    let mut idx = 0usize;
    while idx < total {
        let mut batch: Vec<(
            &tensorfs::format::Tensor,
            tensorfs::format::Dtype,
            tensorfs::format::Location,
            Vec<u8>,
        )> = Vec::new();
        let mut batch_bytes = 0usize;
        while idx < total {
            let (meta, ref desired_tfs, loc, byte_len) = selected[idx];
            if !batch.is_empty()
                && (batch.len() >= MAX_BATCH_TENSORS
                    || batch_bytes.saturating_add(byte_len) > MAX_BATCH_BYTES)
            {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(byte_len);
            batch.push((meta, desired_tfs.clone(), loc, vec![0u8; byte_len]));
            idx += 1;
        }
        let mut targets: Vec<(&tensorfs::format::Location, &mut [u8])> = batch
            .iter_mut()
            .map(|(_, _, loc, buf)| (&*loc, buf.as_mut_slice()))
            .collect();
        ck.read_targets_host(&mut targets).map_err(|e| {
            strassen::Error::Weights(format!("batch read {comp_name} aligned tensors: {e}"))
        })?;
        for (meta, desired_tfs, _, raw) in &batch {
            let (shape, vals) = crate::adapters::decode_checkpoint_tensor_f32(
                &meta.key,
                &meta.dtype,
                &meta.shape,
                raw,
            )?;
            match desired_tfs {
                tensorfs::format::Dtype::F32 => store.insert_f32(slot, &meta.key, shape, &vals),
                tensorfs::format::Dtype::F16 => store.insert_f16(slot, &meta.key, shape, &vals),
                _ => store.insert_bf16(slot, &meta.key, shape, &vals),
            }
            .map_err(|e| strassen::Error::Weights(e.to_string()))?;
        }
    }
    Ok(total)
}

/// Permute a 5D channels-last Conv3d weight `[C_out, kT, kH, kW, C_in]` (as stored by TensorFS
/// `int8.convrot` conv checkpoints) into channels-first `[C_out, C_in, kT, kH, kW]` for `ops.conv3d`.
pub fn permute_5d_conv3d_cl_to_cf(
    bytes: Vec<u8>,
    src_shape: [usize; 5],
    elem_bytes: usize,
) -> (Vec<usize>, Vec<u8>) {
    let [c_out, kt, kh, kw, c_in] = src_shape;
    let dst_shape = vec![c_out, c_in, kt, kh, kw];
    let k_prod = kt * kh * kw;
    if c_out == 0 || c_in <= 1 || k_prod <= 1 || elem_bytes == 0 {
        return (dst_shape, bytes);
    }
    let expected = c_out * c_in * k_prod * elem_bytes;
    if bytes.len() != expected {
        return (dst_shape, bytes);
    }
    let mut out = vec![0u8; expected];
    let slice_elems = c_in * k_prod;
    for o in 0..c_out {
        let o_base = o * slice_elems;
        for k in 0..k_prod {
            let src_k = o_base + k * c_in;
            for i in 0..c_in {
                let src_off = (src_k + i) * elem_bytes;
                let dst_off = (o_base + i * k_prod + k) * elem_bytes;
                out[dst_off..dst_off + elem_bytes]
                    .copy_from_slice(&bytes[src_off..src_off + elem_bytes]);
            }
        }
    }
    (dst_shape, out)
}

/// Returns `true` when an encoded 5D Conv3d tensor shape `[C_out, kT, kH, kW, C_in]` is stored
/// channels-last and needs permutation to channels-first `[C_out, C_in, kT, kH, kW]`.
#[inline]
pub fn should_permute_5d_conv3d_cl_to_cf(shape: &[u64], expected_in_ch: usize) -> bool {
    shape.len() == 5
        && (shape[4] as usize) == expected_in_ch
        && matches!((shape[1], shape[2], shape[3]), (1, 1, 1) | (3, 3, 3))
}

/// Mount `comp_name` from `checkpoint` onto `store` under `slot`, handling non-2D `Body::Encoded`
/// tensors (such as 5D `int8.convrot` Conv3d weights) by decoding them in parallel via
/// `checkpoint.read` and permuting channels-last `[C_out, kT, kH, kW, C_in]` weights into
/// channels-first `[C_out, C_in, kT, kH, kW]` whenever `expected_conv3d_in_ch(key)` matches.
pub fn mount_encoded_conv3d_on_store(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    checkpoint: Arc<Checkpoint>,
    comp_name: &str,
    expected_conv3d_in_ch: impl Fn(&str) -> Option<usize> + Sync,
) -> strassen::Result<usize> {
    use std::collections::HashSet;
    use strassen::author::CheckpointMount;
    use strassen::exec::WeightEncoding;

    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| strassen::Error::Weights(format!("missing `{comp_name}` component: {e}")))?;

    let encoded_non_2d: HashSet<String> = comp
        .tensors
        .iter()
        .filter(|t| {
            matches!(t.body, tensorfs::format::Body::Encoded { .. }) && t.shape.len() != 2
        })
        .map(|t| t.key.clone())
        .collect();

    if encoded_non_2d.is_empty() {
        store
            .mount_checkpoint(slot, checkpoint, comp_name)
            .map_err(|e| strassen::Error::Weights(e.to_string()))?;
        return Ok(0);
    }

    let skip = encoded_non_2d.clone();
    let mount = CheckpointMount::new(slot, Arc::clone(&checkpoint), comp_name)
        .with_key_filter(move |k| !skip.contains(k));
    store
        .mount(mount)
        .map_err(|e| strassen::Error::Weights(e.to_string()))?;

    let to_decode: Vec<&tensorfs::format::Tensor> = comp
        .tensors
        .iter()
        .filter(|t| encoded_non_2d.contains(&t.key))
        .collect();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(to_decode.len().max(1));
    let chunk_size = to_decode.len().div_ceil(workers);
    let ck_ref = checkpoint.as_ref();
    let exp_fn = &expected_conv3d_in_ch;
    let decoded: Vec<(String, Vec<usize>, WeightEncoding, Vec<u8>)> =
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in to_decode.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> strassen::Result<Vec<_>> {
                    let mut out = Vec::with_capacity(chunk.len());
                    for t in chunk {
                        let bytes = ck_ref.read(comp_name, &t.key).map_err(|e| {
                            strassen::Error::Weights(format!(
                                "decode encoded {comp_name}.{}: {e}",
                                t.key
                            ))
                        })?;
                        let (enc, elem_bytes) = match t.dtype.name() {
                            "BF16" => (WeightEncoding::Bf16, 2usize),
                            "F16" => (WeightEncoding::F16, 2usize),
                            "F32" => (WeightEncoding::F32, 4usize),
                            other => {
                                return Err(strassen::Error::Weights(format!(
                                    "unsupported decoded dtype {other} for {comp_name}.{}",
                                    t.key
                                )));
                            }
                        };
                        let (shape, bytes) = if let Some(in_ch) = exp_fn(&t.key)
                            && should_permute_5d_conv3d_cl_to_cf(&t.shape, in_ch)
                        {
                            permute_5d_conv3d_cl_to_cf(
                                bytes,
                                [
                                    t.shape[0] as usize,
                                    t.shape[1] as usize,
                                    t.shape[2] as usize,
                                    t.shape[3] as usize,
                                    t.shape[4] as usize,
                                ],
                                elem_bytes,
                            )
                        } else {
                            (t.shape.iter().map(|&d| d as usize).collect(), bytes)
                        };
                        out.push((t.key.clone(), shape, enc, bytes));
                    }
                    Ok(out)
                }));
            }
            let mut all = Vec::with_capacity(to_decode.len());
            for h in handles {
                let part = h.join().map_err(|_| {
                    strassen::Error::Weights("encoded Conv3d decode worker panicked".into())
                })??;
                all.extend(part);
            }
            Ok::<_, strassen::Error>(all)
        })?;
    let count = decoded.len();
    for (key, shape, enc, bytes) in decoded {
        store
            .insert_bytes(slot, &key, shape, enc, bytes)
            .map_err(|e| strassen::Error::Weights(e.to_string()))?;
    }
    Ok(count)
}

/// Default maximum number of host-backed encoded latents retained by [`HostLatentMemo`].
pub const HOST_LATENT_MEMO_MAX_ENTRIES: usize = 128;
/// Default maximum host-RAM footprint (512 MiB; 0 bytes GPU VRAM) for [`HostLatentMemo`].
pub const HOST_LATENT_MEMO_MAX_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug)]
struct HostLatentMemoEntry<S> {
    shape: S,
    data: Vec<f32>,
    last_used: u64,
    _charge: varena::PinnedHostReservation,
}

/// Bounded host-RAM LRU cache of normalized visual/condition latents holding **0 bytes GPU VRAM**
/// and accounting retained host buffers against [`varena::PinnedHostBudget`].
#[derive(Debug)]
pub struct HostLatentMemo<K, S> {
    entries: HashMap<K, HostLatentMemoEntry<S>>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    host_budget: Arc<varena::PinnedHostBudget>,
    use_live_host_admission: bool,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl<K: Eq + Hash + Clone, S: Clone> HostLatentMemo<K, S> {
    /// Create a bounded cache backed by an isolated [`varena::PinnedHostBudget`] capped at
    /// `max_bytes` (never racing on the process-wide budget in unit tests).
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self::with_host_budget(
            max_entries,
            max_bytes,
            varena::PinnedHostBudget::with_limit(max_bytes),
            false,
        )
    }

    /// Create a bounded cache bound to the process-wide [`varena::global_pinned_host_budget`]
    /// with live host-RAM admission (`try_reserve_live`).
    pub fn default_bounded() -> Self {
        Self::with_host_budget(
            HOST_LATENT_MEMO_MAX_ENTRIES,
            HOST_LATENT_MEMO_MAX_BYTES,
            Arc::clone(varena::global_pinned_host_budget()),
            true,
        )
    }

    /// Create a bounded cache charging retained entries against an explicit [`varena::PinnedHostBudget`].
    pub fn with_host_budget(
        max_entries: usize,
        max_bytes: usize,
        host_budget: Arc<varena::PinnedHostBudget>,
        use_live_host_admission: bool,
    ) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_entries,
            max_bytes,
            host_budget,
            use_live_host_admission,
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn get(&mut self, key: &K) -> Option<(S, Vec<f32>)> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.saturating_add(1);
            entry.last_used = self.clock;
            self.hits = self.hits.saturating_add(1);
            Some((entry.shape.clone(), entry.data.clone()))
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    pub fn get_if_present(&mut self, key: &K) -> Option<(S, Vec<f32>)> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.saturating_add(1);
            entry.last_used = self.clock;
            self.hits = self.hits.saturating_add(1);
            Some((entry.shape.clone(), entry.data.clone()))
        } else {
            None
        }
    }

    fn evict_lru(&mut self) -> bool {
        let Some(lru_key) = self
            .entries
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| k.clone())
        else {
            return false;
        };
        if let Some(evicted) = self.entries.remove(&lru_key) {
            self.total_bytes = self.total_bytes.saturating_sub(evicted._charge.bytes());
            return true;
        }
        false
    }

    fn try_reserve_host(&self, bytes: usize) -> Option<varena::PinnedHostReservation> {
        if self.use_live_host_admission {
            self.host_budget.try_reserve_live(bytes)
        } else {
            self.host_budget.try_reserve(bytes)
        }
    }

    pub fn insert(&mut self, key: K, shape: S, data: Vec<f32>) {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return;
        }
        if data.iter().any(|v| !v.is_finite()) {
            return;
        }
        let Some(entry_bytes) = data.len().checked_mul(std::mem::size_of::<f32>()) else {
            return;
        };
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old._charge.bytes());
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            if !self.evict_lru() {
                break;
            }
        }
        let charge = loop {
            if let Some(res) = self.try_reserve_host(entry_bytes) {
                break res;
            }
            if !self.evict_lru() {
                return;
            }
        };
        self.clock = self.clock.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.insert(
            key,
            HostLatentMemoEntry {
                shape,
                data,
                last_used: self.clock,
                _charge: charge,
            },
        );
    }

    /// Lock-disciplined cache lookup + unlocked async encode + duplicate-recheck publish.
    ///
    /// Never holds `memo` across `encode().await` and never caches errors or cancellations.
    pub async fn get_or_encode<E, F>(
        memo: &Mutex<Self>,
        key: K,
        encode: F,
    ) -> std::result::Result<(S, Vec<f32>), E>
    where
        F: AsyncFnOnce() -> std::result::Result<(S, Vec<f32>), E>,
    {
        let cached = {
            memo.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&key)
        };
        if let Some(hit) = cached {
            return Ok(hit);
        }
        let (shape, latents) = encode().await?;
        let mut guard = memo.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.get_if_present(&key) {
            return Ok(hit);
        }
        guard.insert(key, shape.clone(), latents.clone());
        Ok((shape, latents))
    }
}

/// Inspect `{prefix}.{i}.attn.{norm}.weight` via [`strassen::author::CheckpointWeightStore::read_f32`]
/// and [`strassen::adapter::has_outlier_key_gain`] across `0..num_layers`, returning sorted layer
/// indices whose Q/K RMSNorm gain carries an outlier channel.
///
/// When `always_include_zero` is `true` and `num_layers > 0`, layer `0` is always included
/// without reading its norm weights.
pub fn detect_outlier_qk_norm_layers(
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
    prefix: &str,
    num_layers: usize,
    norm_names: &[&str],
    always_include_zero: bool,
) -> Vec<usize> {
    let mut layers = Vec::new();
    let start = if always_include_zero && num_layers > 0 {
        layers.push(0);
        1
    } else {
        0
    };
    for i in start..num_layers {
        let is_outlier = norm_names.iter().any(|norm| {
            let key = format!("{prefix}.{i}.attn.{norm}.weight");
            store
                .read_f32(slot, &key)
                .ok()
                .is_some_and(|vals| strassen::adapter::has_outlier_key_gain(&vals))
        });
        if is_outlier {
            layers.push(i);
        }
    }
    layers
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::adapter::SafetensorsArchive;
    use strassen::author::{CheckpointWeightStore, WeightResolver as _};
    use strassen::exec::graph::WeightEncoding;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
    };

    #[test]
    fn host_latent_memo_enforces_bounds_lru_and_finite_filter() {
        let mut memo: HostLatentMemo<&'static str, [usize; 2]> = HostLatentMemo::new(2, 16);
        assert!(memo.is_empty());
        // Non-finite payloads are ignored without mutating accounting.
        memo.insert("nan", [1, 2], vec![1.0, f32::NAN]);
        assert!(memo.is_empty());
        // Oversized payloads (> 16 B) are ignored.
        memo.insert("huge", [1, 5], vec![0.0; 5]);
        assert!(memo.is_empty());

        memo.insert("a", [1, 2], vec![1.0, 2.0]);
        memo.insert("b", [1, 2], vec![3.0, 4.0]);
        assert_eq!((memo.len(), memo.total_bytes()), (2, 16));
        // Touch `a` so `b` becomes LRU; `get_if_present` on absent key does not bump misses.
        assert_eq!(memo.get(&"a"), Some(([1, 2], vec![1.0, 2.0])));
        assert_eq!(memo.get_if_present(&"missing"), None);
        assert_eq!(memo.stats(), (1, 0));

        memo.insert("c", [1, 2], vec![5.0, 6.0]);
        assert_eq!(memo.get(&"b"), None);
        assert_eq!(memo.get(&"a"), Some(([1, 2], vec![1.0, 2.0])));
        assert_eq!(memo.get(&"c"), Some(([1, 2], vec![5.0, 6.0])));
        assert_eq!(memo.stats(), (3, 1));
    }

    fn poll_ready<F: std::future::Future>(fut: F) -> F::Output {
        use std::task::{Context, Poll, Wake, Waker};
        struct NoopWake;
        impl Wake for NoopWake {
            fn wake(self: Arc<Self>) {}
        }
        let waker = Waker::from(Arc::new(NoopWake));
        let mut fut = std::pin::pin!(fut);
        match fut.as_mut().poll(&mut Context::from_waker(&waker)) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("weights test future yielded Pending"),
        }
    }

    #[test]
    fn host_latent_memo_charges_host_budget_evicts_and_skips_cleanly_on_denial() {
        let budget = varena::PinnedHostBudget::with_limit(24);
        let mut memo: HostLatentMemo<&'static str, [usize; 2]> =
            HostLatentMemo::with_host_budget(8, 24, Arc::clone(&budget), false);

        memo.insert("a", [1, 2], vec![1.0, 2.0]);
        memo.insert("b", [1, 2], vec![3.0, 4.0]);
        assert_eq!((memo.len(), memo.total_bytes(), budget.used_bytes()), (2, 16, 16));
        // Touch `a` so `b` is LRU.
        assert_eq!(memo.get(&"a"), Some(([1, 2], vec![1.0, 2.0])));

        // External pressure takes 8 B (used = 24/24); inserting 12 B evicts LRU `b` (8 B),
        // still short (16+12 > 24), then evicts `a` (8 B), and succeeds at 8 + 12 = 20 B.
        let ext = budget.try_reserve(8).expect("8 B external reserve");
        assert_eq!(budget.used_bytes(), 24);
        memo.insert("c", [1, 3], vec![5.0, 6.0, 7.0]);
        assert_eq!((memo.len(), memo.total_bytes(), budget.used_bytes()), (1, 12, 20));
        assert_eq!(memo.get(&"c"), Some(([1, 3], vec![5.0, 6.0, 7.0])));
        assert_eq!(memo.get(&"a"), None);

        // External pressure leaves only 4 B free; inserting 16 B evicts `c` (used drops to 8 B),
        // retry 8+16 = 24 succeeds; now take another 12 B external so only 12 B remains and
        // 16 B insert must skip caching gracefully with 0 leaked reservations.
        let ext2 = budget.try_reserve(4).expect("4 B external reserve");
        drop(ext);
        let ext_big = budget.try_reserve(8).expect("8 B external reserve");
        // External holds ext2 (4) + ext_big (8) = 12 B; memo holds `c` (12 B).
        assert_eq!(budget.used_bytes(), 24);
        memo.insert("denied", [1, 4], vec![9.0; 4]);
        assert!(memo.is_empty());
        assert_eq!((memo.total_bytes(), budget.used_bytes()), (0, 12));

        // Releasing external reservations restores exact 0 B accounting on drop.
        drop(ext2);
        drop(ext_big);
        memo.insert("ok", [1, 2], vec![1.0, 2.0]);
        assert_eq!(budget.used_bytes(), 8);
        drop(memo);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn host_latent_memo_get_or_encode_hits_misses_errors_and_unlocked_recheck() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::{Context, Poll, Wake, Waker};

        let budget = varena::PinnedHostBudget::with_limit(64);
        let memo: Mutex<HostLatentMemo<&'static str, [usize; 2]>> = Mutex::new(
            HostLatentMemo::with_host_budget(8, 64, Arc::clone(&budget), false),
        );
        let calls = AtomicUsize::new(0);

        // 1. Cold miss encodes once; warm hit skips encode; distinct key encodes again.
        let first = poll_ready(HostLatentMemo::get_or_encode(&memo, "k1", async || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok::<_, &'static str>(([1, 2], vec![1.5, 2.5]))
        }))
        .unwrap();
        let warm = poll_ready(HostLatentMemo::get_or_encode(&memo, "k1", async || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok::<_, &'static str>(([1, 2], vec![99.0, 99.0]))
        }))
        .unwrap();
        let k2 = poll_ready(HostLatentMemo::get_or_encode(&memo, "k2", async || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok::<_, &'static str>(([1, 2], vec![3.5, 4.5]))
        }))
        .unwrap();
        assert_eq!((calls.load(Ordering::SeqCst), &first, &warm, &k2), (2, &([1, 2], vec![1.5, 2.5]), &([1, 2], vec![1.5, 2.5]), &([1, 2], vec![3.5, 4.5])));
        assert_eq!(memo.lock().unwrap().stats(), (1, 2));
        assert_eq!(budget.used_bytes(), 16);

        // 2. Failed encode never publishes or charges host budget.
        let err = poll_ready(HostLatentMemo::get_or_encode(&memo, "bad", async || {
            Err::<([usize; 2], Vec<f32>), _>("encode failed")
        }));
        assert_eq!(err, Err("encode failed"));
        assert_eq!(memo.lock().unwrap().get_if_present(&"bad"), None);
        assert_eq!(budget.used_bytes(), 16);

        // 3. Unlocked await + concurrent duplicate publish returns published value cleanly.
        struct YieldOnce(bool);
        impl std::future::Future for YieldOnce {
            type Output = ();
            fn poll(mut self: std::pin::Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
                if self.0 {
                    Poll::Ready(())
                } else {
                    self.0 = true;
                    Poll::Pending
                }
            }
        }
        struct NoopWake;
        impl Wake for NoopWake {
            fn wake(self: Arc<Self>) {}
        }
        let waker = Waker::from(Arc::new(NoopWake));
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(HostLatentMemo::get_or_encode(&memo, "race", async || {
            YieldOnce(false).await;
            Ok::<_, &'static str>(([1, 2], vec![7.0, 8.0]))
        }));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        // Lock MUST be free while `encode().await` is suspended.
        {
            let mut g = memo.try_lock().expect("memo lock must not be held across await");
            g.insert("race", [1, 2], vec![42.0, 43.0]);
        }
        let raced = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => res.unwrap(),
            Poll::Pending => panic!("second poll must complete"),
        };
        assert_eq!(raced, ([1, 2], vec![42.0, 43.0]));
        assert_eq!(memo.lock().unwrap().get(&"race"), Some(([1, 2], vec![42.0, 43.0])));
        assert_eq!(budget.used_bytes(), 24);
    }

    #[test]
    fn serialize_align_and_prefetch_checkpoint_helpers_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let mut chunk = vec![0u8; 4096 * 2];
        for (i, v) in [1.5f32, -2.25].into_iter().enumerate() {
            chunk[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [0.5f32, 3.0].into_iter().enumerate() {
            chunk[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let obj = store.put_bytes(&chunk).unwrap();
        let comp = Component {
            name: "turbo".into(),
            class: ClassRef::new("test", "1", "Overlay"),
            config: Config::new(),
            tensors: vec![
                Tensor {
                    key: "turbo.norm.weight".into(),
                    shape: vec![2],
                    dtype: Dtype::F32,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 8,
                    }),
                },
                Tensor {
                    key: "turbo.skip.weight".into(),
                    shape: vec![2],
                    dtype: Dtype::F32,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 4096,
                        length: 8,
                    }),
                },
            ],
            ..Default::default()
        };
        let groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: obj.length,
            },
        )]);
        let header = Header::new_v2(
            vec![obj],
            None,
            vec![tensorfs::format::ComponentV2 {
                component: comp,
                arch: "cozy.test.overlay/1".into(),
                groups,
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; 2],
            }],
            Metadata::new(),
        )
        .unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap());

        let st_bytes = serialize_component_tensors_to_safetensors(&ck, "turbo", |k| {
            k.strip_prefix("turbo.")
                .filter(|s| *s == "norm.weight")
                .map(str::to_owned)
        })
        .unwrap();
        let archive = SafetensorsArchive::from_bytes(&st_bytes).unwrap();
        assert_eq!(archive.len(), 1);
        assert_eq!(archive.read_f32("norm.weight").unwrap().1, vec![1.5, -2.25]);
        assert!(serialize_component_tensors_to_safetensors(&ck, "turbo", |_| None).is_err());

        let ws = CheckpointWeightStore::new();
        ws.mount_checkpoint("model", Arc::clone(&ck), "turbo")
            .unwrap();
        let aligned = align_checkpoint_tensors_on_store(&ws, "model", &ck, "turbo", |meta| {
            (meta.key == "turbo.norm.weight").then_some(Dtype::BF16)
        })
        .unwrap();
        assert_eq!(aligned, 1);
        assert_eq!(
            ws.resolve("model", "turbo.norm.weight").unwrap().encoding,
            WeightEncoding::Bf16
        );
        assert_eq!(
            ws.resolve("model", "turbo.skip.weight").unwrap().encoding,
            WeightEncoding::F32
        );
        assert_eq!(
            ws.read_f32("model", "turbo.norm.weight").unwrap(),
            vec![1.5, -2.25]
        );

        let needs = strassen::manifest::TensorNeedSet {
            component: "turbo".into(),
            include_keys: Default::default(),
            exclude_patterns: vec!["turbo.skip.*".into()],
            include_assets: false,
            repo_files: Default::default(),
        };
        prefetch_checkpoint_needs(&ck, &needs).unwrap();
    }

    #[test]
    fn detect_outlier_qk_norm_layers_flags_q_and_k_crests_and_optional_layer_zero() {
        let store = CheckpointWeightStore::new();
        for layer in 0..4 {
            let mut nq = vec![1.0_f32; 32];
            let mut nk = vec![1.0_f32; 32];
            if layer == 1 {
                nq[3] = 5.0;
            }
            if layer == 3 {
                nk[7] = 5.0;
            }
            store.insert_bf16("model", format!("blocks.{layer}.attn.norm_q.weight"), [32], &nq).unwrap();
            store.insert_bf16("model", format!("blocks.{layer}.attn.norm_k.weight"), [32], &nk).unwrap();
        }
        assert_eq!(
            detect_outlier_qk_norm_layers(&store, "model", "blocks", 4, &["norm_q", "norm_k"], true),
            vec![0, 1, 3]
        );
        assert_eq!(
            detect_outlier_qk_norm_layers(&store, "model", "blocks", 4, &["norm_k"], false),
            vec![3]
        );
        assert!(detect_outlier_qk_norm_layers(&store, "model", "blocks", 0, &["norm_k"], true).is_empty());
    }

    #[test]
    fn permute_5d_conv3d_cl_to_cf_and_mount_encoded_conv3d_preserve_layout() {
        let src_shape = [2, 3, 3, 3, 4]; // [O=2, Kt=3, Kh=3, Kw=3, I=4]
        let mut raw = Vec::with_capacity(2 * 27 * 4 * 2);
        for o in 0..2u16 {
            for k in 0..27u16 {
                for i in 0..4u16 {
                    let tag: u16 = o * 1000 + i * 100 + k;
                    raw.extend_from_slice(&tag.to_le_bytes());
                }
            }
        }
        let (dst_shape, out) = permute_5d_conv3d_cl_to_cf(raw, src_shape, 2);
        assert_eq!(dst_shape, vec![2, 4, 3, 3, 3]);
        for o in 0..2usize {
            for i in 0..4usize {
                for k in 0..27usize {
                    let idx = ((o * 4 + i) * 27 + k) * 2;
                    let got = u16::from_le_bytes([out[idx], out[idx + 1]]);
                    let exp = (o as u16) * 1000 + (i as u16) * 100 + (k as u16);
                    assert_eq!(got, exp, "mismatch at o={o} i={i} k={k}");
                }
            }
        }

        // 1x1x1 pointwise: bytes unchanged, shape transposed to [O, I, 1, 1, 1].
        let pw_raw: Vec<u8> = (0u8..16).collect();
        let (pw_shape, pw_out) = permute_5d_conv3d_cl_to_cf(pw_raw.clone(), [2, 1, 1, 1, 4], 2);
        assert_eq!(pw_shape, vec![2, 4, 1, 1, 1]);
        assert_eq!(pw_out, pw_raw);

        // `conv_in` vs internal channels-last detection (`cr-669`).
        assert!(should_permute_5d_conv3d_cl_to_cf(&[512, 3, 3, 3, 24], 24));
        assert!(!should_permute_5d_conv3d_cl_to_cf(&[512, 24, 3, 3, 3], 24));
        assert!(should_permute_5d_conv3d_cl_to_cf(&[512, 3, 3, 3, 512], 512));
        assert!(should_permute_5d_conv3d_cl_to_cf(&[24, 3, 3, 3, 512], 512));
        assert!(!should_permute_5d_conv3d_cl_to_cf(&[512, 512, 3, 3, 3], 512));

        // End-to-end 5D `Body::Encoded` `int8.convrot` Conv3d mount + CL->CF permutation.
        let dir = tempfile::tempdir().unwrap();
        let tfs = tensorfs::store::Store::shared(dir.path()).unwrap();
        let w_bytes = vec![8i8 as u8; 2 * 3 * 3 * 3 * 4];
        let s_bytes: Vec<u8> = (0..(2 * 3 * 3 * 3))
            .flat_map(|i| (if i < 27 { 0.25_f32 } else { 0.5_f32 }).to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [1.0_f32, -1.0_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut chunk = vec![0u8; 4096 * 3];
        chunk[..w_bytes.len()].copy_from_slice(&w_bytes);
        chunk[4096..4096 + s_bytes.len()].copy_from_slice(&s_bytes);
        chunk[8192..8192 + b_bytes.len()].copy_from_slice(&b_bytes);
        let obj = tfs.put_bytes(&chunk).unwrap();
        let comp = Component {
            name: "upscaler".into(),
            class: ClassRef::new("test", "1", "LatentResizer3D"),
            config: Config::new(),
            tensors: vec![
                Tensor {
                    key: "conv_in.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![2, 3, 3, 3, 4],
                    body: Body::Encoded {
                        encoding: tensorfs::format::Encoding::int8_convrot(4),
                        parts: vec![
                            tensorfs::format::Part {
                                role: "weight".into(),
                                dtype: Dtype::I8,
                                shape: vec![2, 3, 3, 3, 4],
                                chunk: 0,
                                offset: 0,
                                length: w_bytes.len() as u64,
                            },
                            tensorfs::format::Part {
                                role: "scale".into(),
                                dtype: Dtype::F32,
                                shape: vec![2, 3, 3, 3],
                                chunk: 0,
                                offset: 4096,
                                length: s_bytes.len() as u64,
                            },
                        ],
                    },
                },
                Tensor {
                    key: "conv_in.bias".into(),
                    dtype: Dtype::F32,
                    shape: vec![2],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 8192,
                        length: b_bytes.len() as u64,
                    }),
                },
            ],
            ..Default::default()
        };
        let groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: obj.length,
            },
        )]);
        let header = Header::new_v2(
            vec![obj],
            None,
            vec![tensorfs::format::ComponentV2 {
                component: comp,
                arch: "cozy.minimax_h3.latent_upscaler/1".into(),
                groups,
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; 2],
            }],
            Metadata::new(),
        )
        .unwrap();
        let id = tfs.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(tfs.checkpoint_by_digest(&id.sha256).unwrap());

        let ws = CheckpointWeightStore::new();
        let decoded = mount_encoded_conv3d_on_store(&ws, "up", ck, "upscaler", |k| {
            (k == "conv_in.weight").then_some(4)
        })
        .unwrap();
        assert_eq!(decoded, 1);
        let w_meta = ws.resolve("up", "conv_in.weight").unwrap();
        assert_eq!(w_meta.encoding, WeightEncoding::Bf16);
        assert_eq!(w_meta.shape.as_deref(), Some(&[2, 4, 3, 3, 3][..]));
        assert_eq!(ws.read_f32("up", "conv_in.bias").unwrap(), vec![1.0, -1.0]);
    }
}
