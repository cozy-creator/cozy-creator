//! Host-owned TensorFS checkpoint weight store, pre-Ready stacked LoRA/DoRA overlays,
//! per-step dim-0 weight slices, companion quantization scale preservation, and graph manifest
//! derivation (`strassen::author::weights`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cuda")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use tensorfs::ExecLayout;
use tensorfs::format::{
    Body, Dtype as CozyDtype, Location, Metadata, Part, Tensor as CozyTensor, Value as CozyValue,
};
use tensorfs::store::Checkpoint;

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver, WeightSlot};
use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};
use crate::exec::adapter_cache::{
    BakedWeightCache, BakedWeightKey, DenseWeightSpec, EngineDenseLoraGpuBaker,
    bake_int8_convrot_weight_bytes, bake_weight_bytes, compute_adapter_stack_digest,
    next_source_instance_id,
};
#[cfg(feature = "cuda")]
use crate::exec::adapter_cache::{
    CudaBakeScratchReq, PreallocatedCudaBakeScratch, bake_weight_bytes_with_cuda_scratch,
};
use crate::exec::cuda_backend::WeightByteSource;
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, OpGraph, OpKind, OpNode, TensorDesc, WeightEncoding, WeightRef};
use crate::kernels::QuantLane;
use crate::models::BlockGroupKind;
use crate::raw_weights::{canonical_component_tensor_key, strip_base_layer_alias_key};
use crate::tensor::DimVec;
use crate::toolkit::diffusion::bf16_bits_to_f32;
use crate::v1::adapter::{LoraSet, f16_bits_to_f32};
use crate::v1::engine::Engine;
use crate::v1::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};

const INT8_ROTATION: u64 = 256;
const CONVERSION_POLICY_NONE: u8 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedWeightPart {
    pub role: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub length: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedWeightMeta {
    pub scheme: String,
    pub params: Metadata,
    pub parts: Vec<EncodedWeightPart>,
}

/// Mount descriptor binding one component of a TensorFS [`Checkpoint`] into a logical weight slot.
///
/// Prefix remapping and host-side dense dtype conversions are intentionally disallowed here
/// (`review-5400-author` S15): foreign names and dtypes must be normalized at import time.
#[derive(Clone)]
pub struct CheckpointMount {
    pub slot: String,
    pub checkpoint: Arc<Checkpoint>,
    pub component: String,
}

impl CheckpointMount {
    pub fn new(
        slot: impl Into<String>,
        checkpoint: Arc<Checkpoint>,
        component: impl Into<String>,
    ) -> Self {
        Self {
            slot: slot.into(),
            checkpoint,
            component: component.into(),
        }
    }
}

/// Non-destructive runtime LoRA / DoRA overlay applied strictly BEFORE `Ready` without mutating
/// checkpoints.
#[derive(Debug, Clone, Default)]
pub struct AdapterOverlay {
    pub loras: Arc<LoraSet>,
    pub slot: Option<String>,
}

impl AdapterOverlay {
    pub fn empty() -> Self {
        Self {
            loras: LoraSet::empty_arc(),
            slot: None,
        }
    }
    pub fn from_lora_set(loras: Arc<LoraSet>) -> Self {
        Self { loras, slot: None }
    }
    pub fn with_slot(mut self, slot: impl Into<String>) -> Self {
        self.slot = Some(slot.into());
        self
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.loras.is_empty()
    }
    fn applies_to_slot(&self, slot: &str) -> bool {
        self.slot.as_deref().is_none_or(|s| s == slot)
    }

    /// Deterministic 64-bit digest covering slot filter, active adapters, weights, and DoRA magnitudes.
    pub fn digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |h: &mut u64, bs: &[u8]| {
            for &b in bs {
                *h = (*h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mix_u64 = |h: &mut u64, v: u64| mix(h, &v.to_le_bytes());
        let mix_f32 = |h: &mut u64, v: f32| {
            mix(
                h,
                &(if v == 0.0 { 0u32 } else { v.to_bits() }).to_le_bytes(),
            )
        };
        let mix_str = |h: &mut u64, s: &str| {
            mix_u64(h, s.len() as u64);
            mix(h, s.as_bytes());
        };

        mix_str(&mut h, self.slot.as_deref().unwrap_or("*"));
        let active: Vec<_> = self
            .loras
            .adapters()
            .iter()
            .filter(|a| a.strength != 0.0)
            .collect();
        mix_u64(&mut h, active.len() as u64);
        for ad in active {
            mix_str(&mut h, &ad.name);
            mix_f32(&mut h, ad.strength);
            for target in ad.target_modules() {
                let Some(l) = ad.get(target) else { continue };
                mix_str(&mut h, &l.target_module);
                for v in [l.in_features, l.out_features, l.rank] {
                    mix_u64(&mut h, v as u64);
                }
                mix_f32(&mut h, l.alpha);
                for &v in l.down.iter().chain(&l.up) {
                    mix_f32(&mut h, v);
                }
                match &l.dora_magnitude {
                    Some(mag) => {
                        mix_u64(&mut h, 1);
                        mix_u64(&mut h, mag.len() as u64);
                        for &m in mag {
                            mix_f32(&mut h, m);
                        }
                    }
                    None => mix_u64(&mut h, 0),
                }
            }
        }
        avalanche64(h)
    }
}

impl From<Arc<LoraSet>> for AdapterOverlay {
    fn from(loras: Arc<LoraSet>) -> Self {
        Self::from_lora_set(loras)
    }
}

#[inline]
const fn avalanche64(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Apply active `loras` deltas to dense (`Bf16`/`F16`/`F32`) or canonical `int8.convrot` base
/// weight bytes (`W + (alpha/rank)*s * B@A` plus exact DoRA row magnitudes `m_j * row_j / ||row_j||_2`).
/// Refuses unsupported quantized encodings loudly.
pub fn apply_adapter_overlay_bytes(
    module_key: &str,
    base_bytes: &[u8],
    encoding: WeightEncoding,
    loras: &LoraSet,
) -> AuthorResult<Vec<u8>> {
    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() {
        return Ok(base_bytes.to_vec());
    }
    let (out_f, in_f) = (deltas[0].out_features, deltas[0].in_features);
    if encoding == WeightEncoding::Int8 {
        if !is_lora_bakeable_encoding(encoding, Some(&[out_f, in_f]), base_bytes.len() as u64) {
            return Err(AuthorError::InvalidOp {
                op: format!("adapter_overlay({module_key})"),
                detail: format!(
                    "int8.convrot LoRA overlay requires in_features % {INT8_ROTATION} == 0 and canonical packed byte length (got [{out_f}, {in_f}], {} B)",
                    base_bytes.len()
                ),
            });
        }
        return bake_int8_convrot_weight_bytes(
            loras, module_key, base_bytes, out_f, in_f, None, None,
        )
        .map(|(b, _)| b)
        .map_err(AuthorError::Exec);
    }
    if !is_dense_encoding(encoding) {
        return Err(AuthorError::InvalidOp {
            op: format!("adapter_overlay({module_key})"),
            detail: format!(
                "LoRA/DoRA host overlay on quantized weight ({encoding}) is unsupported"
            ),
        });
    }
    match encoding {
        WeightEncoding::Bf16 => Ok(loras.bake_bf16_weight(module_key, base_bytes, out_f, in_f)?),
        WeightEncoding::F16 => Ok(loras.bake_fp16_weight(module_key, base_bytes, out_f, in_f)?),
        WeightEncoding::F32 => encode_f32_slice(
            &loras.bake_f32_weight(
                module_key,
                &decode_f32_slice(base_bytes, DType::F32)?,
                out_f,
                in_f,
            )?,
            DType::F32,
        ),
        other => Err(AuthorError::InvalidOp {
            op: format!("adapter_overlay({module_key})"),
            detail: format!("unsupported {other}"),
        }),
    }
}

#[inline]
const fn is_dense_encoding(e: WeightEncoding) -> bool {
    matches!(
        e,
        WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32
    )
}

fn is_lora_bakeable_encoding(
    encoding: WeightEncoding,
    shape: Option<&[usize]>,
    bytes: u64,
) -> bool {
    if is_dense_encoding(encoding) {
        return true;
    }
    if encoding == WeightEncoding::Int8
        && let Some(&[n, k]) = shape
        && n > 0
        && k > 0
        && k.is_multiple_of(INT8_ROTATION as usize)
        && let Some(layout) = WeightEncoding::Int8.quant_layout(&[n, k])
    {
        return layout.bytes == bytes;
    }
    false
}

/// Filter `adapters` down to an optional `ops.slot_with(role, &set)` subset (`A11`).
///
/// Matches BOTH overlay registration names (e.g. `push_adapter("a", ...)`) AND individual
/// [`crate::v1::adapter::LoraAdapter::name`] entries inside a combined [`LoraSet`].
fn filter_adapters_for_subset(
    adapters: &[(String, AdapterOverlay)],
    subset: Option<&[String]>,
) -> Vec<(String, AdapterOverlay)> {
    let Some(subset) = subset else {
        return adapters.to_vec();
    };
    if subset.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (overlay_name, ov) in adapters {
        if subset.iter().any(|s| s == overlay_name) {
            out.push((overlay_name.clone(), ov.clone()));
            continue;
        }
        let matching: Vec<_> = ov
            .loras
            .adapters()
            .iter()
            .filter(|a| subset.iter().any(|s| s == &a.name))
            .cloned()
            .collect();
        if !matching.is_empty() {
            let mut filtered_set = LoraSet::empty();
            for ad in matching {
                filtered_set = filtered_set.with_adapter(ad);
            }
            out.push((
                overlay_name.clone(),
                AdapterOverlay {
                    loras: Arc::new(filtered_set),
                    slot: ov.slot.clone(),
                },
            ));
        }
    }
    out
}

fn dtype_to_encoding(dt: DType) -> AuthorResult<WeightEncoding> {
    match dt {
        DType::F32 => Ok(WeightEncoding::F32),
        DType::Fp16 => Ok(WeightEncoding::F16),
        DType::Bf16 => Ok(WeightEncoding::Bf16),
        other => Err(AuthorError::InvalidOp {
            op: "dtype_to_encoding".into(),
            detail: format!("unsupported dense dtype {other}"),
        }),
    }
}

#[derive(Clone)]
struct PackedPartPlan {
    role: &'static str,
    location: Location,
    src_dtype: CozyDtype,
    offset: usize,
    dst_bytes: usize,
    widen_to_f32: bool,
}

#[derive(Clone)]
enum EntrySource {
    Inline(Vec<u8>),
    RawLocation {
        checkpoint: Arc<Checkpoint>,
        location: Location,
    },
    PackedEncoded {
        checkpoint: Arc<Checkpoint>,
        parts: Vec<PackedPartPlan>,
        total_bytes: usize,
    },
}

#[derive(Clone)]
struct WeightEntry {
    meta: WeightMeta,
    source: EntrySource,
    encoded_meta: Option<EncodedWeightMeta>,
}

#[derive(Clone)]
struct PreparedStreamingWindow {
    rev: u64,
    epoch: u64,
    digest_256: [u8; 32],
    allowed: BTreeSet<(String, String, Option<Vec<String>>)>,
}

struct StoreState {
    slots: BTreeSet<String>,
    entries: BTreeMap<(String, String), WeightEntry>,
    overrides: BTreeMap<(String, String), WeightEntry>,
    adapters: Vec<(String, AdapterOverlay)>,
    adapter_digest_256: [u8; 32],
    baked_cache: Arc<BakedWeightCache>,
    prepared_streaming_window: Option<PreparedStreamingWindow>,
    // Drop-order invariant (`#5369`): CUDA scratch DeviceBufs MUST drop BEFORE `bake_engine`.
    #[cfg(feature = "cuda")]
    cuda_bake_scratch: Arc<Mutex<PreallocatedCudaBakeScratch>>,
    bake_engine: Option<Arc<Engine>>,
}

impl Default for StoreState {
    fn default() -> Self {
        Self {
            slots: BTreeSet::new(),
            entries: BTreeMap::new(),
            overrides: BTreeMap::new(),
            adapters: Vec::new(),
            adapter_digest_256: [0u8; 32],
            baked_cache: Arc::new(BakedWeightCache::default()),
            prepared_streaming_window: None,
            #[cfg(feature = "cuda")]
            cuda_bake_scratch: Arc::new(Mutex::new(PreallocatedCudaBakeScratch::default())),
            bake_engine: None,
        }
    }
}

impl StoreState {
    fn get(&self, slot: &str, key: &str) -> Option<&WeightEntry> {
        let k = (slot.to_owned(), key.to_owned());
        self.overrides.get(&k).or_else(|| self.entries.get(&k))
    }

    fn all_keys(&self) -> Vec<(String, String)> {
        let mut keys: BTreeSet<(String, String)> = self.entries.keys().cloned().collect();
        keys.extend(self.overrides.keys().cloned());
        keys.into_iter().collect()
    }
}

fn stack_digest(stack: &[(String, AdapterOverlay)]) -> u64 {
    if stack.is_empty() {
        return AdapterOverlay::empty().digest();
    }
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mix = |h: &mut u64, bs: &[u8]| {
        for &b in bs {
            *h = (*h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&mut h, &(stack.len() as u64).to_le_bytes());
    for (name, ov) in stack {
        mix(&mut h, &(name.len() as u64).to_le_bytes());
        mix(&mut h, name.as_bytes());
        mix(&mut h, &ov.digest().to_le_bytes());
    }
    avalanche64(h)
}

fn stack_digest_256(stack: &[(String, AdapterOverlay)]) -> [u8; 32] {
    compute_adapter_stack_digest(
        stack
            .iter()
            .map(|(name, ov)| (name.as_str(), ov.slot.as_deref(), ov.loras.as_ref())),
    )
}

fn validate_overlay(st: &StoreState, overlay: &AdapterOverlay) -> AuthorResult<()> {
    if overlay.is_empty() {
        return Ok(());
    }
    let is_cuda_bake = st.bake_engine.as_deref().is_some_and(Engine::is_cuda);
    for ((slot, key), entry) in st.overrides.iter().chain(
        st.entries
            .iter()
            .filter(|(k, _)| !st.overrides.contains_key(*k)),
    ) {
        if !overlay.applies_to_slot(slot) {
            continue;
        }
        let Some(module_key) = key.strip_suffix(".weight") else {
            continue;
        };
        let deltas = overlay.loras.deltas_for(module_key);
        if deltas.is_empty() {
            continue;
        }
        if !is_lora_bakeable_encoding(
            entry.meta.encoding,
            entry.meta.shape.as_deref(),
            entry.meta.bytes,
        ) {
            return Err(AuthorError::Exec(ExecError::Unsupported {
                context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                detail: format!(
                    "LoRA/DoRA overlay on quantized '{slot}:{key}' ({}) is unsupported",
                    entry.meta.encoding
                ),
            }));
        }
        if is_cuda_bake && deltas.iter().any(|d| d.dora_magnitude.is_some()) {
            return Err(AuthorError::Exec(ExecError::Unsupported {
                context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                detail: format!(
                    "CUDA GPU DoRA baking for '{slot}:{key}' is unsupported before Ready"
                ),
            }));
        }
        #[cfg(feature = "cuda")]
        if is_cuda_bake
            && entry.meta.encoding == WeightEncoding::Int8
            && let Some(eng) = st.bake_engine.as_deref()
            && eng
                .cuda_inner()
                .is_ok_and(|c| !c.ops().has_lora_bake_int8_convrot())
        {
            return Err(AuthorError::Exec(ExecError::Unsupported {
                context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                detail: format!(
                    "loaded CUDA kernel sidecar does not export lora_bake_int8_hadamard for '{slot}:{key}'"
                ),
            }));
        }
        if let Some(ref shape) = entry.meta.shape {
            for d in &deltas {
                let expected = [d.out_features, d.in_features];
                if shape.as_slice() != expected {
                    return Err(AuthorError::WeightShapeMismatch {
                        slot: slot.clone(),
                        key: key.clone(),
                        expected: expected.to_vec(),
                        actual: shape.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

fn load_raw_entry(entry: &WeightEntry, ctx: &str) -> Result<Vec<u8>, ExecError> {
    match &entry.source {
        EntrySource::Inline(b) => Ok(b.clone()),
        EntrySource::RawLocation {
            checkpoint,
            location,
        } => read_location(checkpoint, *location, ctx),
        EntrySource::PackedEncoded {
            checkpoint,
            parts,
            total_bytes,
        } => {
            let mut packed = vec![0u8; *total_bytes];
            for p in parts {
                let raw = read_location(checkpoint, p.location, &format!("{ctx}({})", p.role))?;
                let dst = &mut packed[p.offset..p.offset + p.dst_bytes];
                if p.widen_to_f32 {
                    widen_scale_to_f32(&raw, &p.src_dtype, dst, ctx)?;
                } else if raw.len() != p.dst_bytes {
                    return Err(ExecError::ByteLengthMismatch {
                        context: format!("{ctx}({})", p.role),
                        expected: p.dst_bytes,
                        actual: raw.len(),
                    });
                } else {
                    dst.copy_from_slice(&raw);
                }
            }
            Ok(packed)
        }
    }
}

/// Host-owned multi-slot TensorFS checkpoint + inline override store implementing BOTH
/// [`WeightResolver`] and [`WeightByteSource`], with source-scoped pre-Ready LoRA/DoRA overlays,
/// per-step dim-0 weight slices, and preserved quantization scales (`<key>.scale` and
/// `Body::Encoded` parts).
pub struct CheckpointWeightStore {
    source_id: u64,
    state: RwLock<StoreState>,
    strict_slots: bool,
    adapter_digest: AtomicU64,
    lora_epoch: AtomicU64,
    revision: AtomicU64,
}

impl Default for CheckpointWeightStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointWeightStore {
    pub fn new() -> Self {
        Self {
            source_id: next_source_instance_id(),
            state: RwLock::new(StoreState::default()),
            strict_slots: false,
            adapter_digest: AtomicU64::new(stack_digest(&[])),
            lora_epoch: AtomicU64::new(0),
            revision: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn source_id(&self) -> u64 {
        self.source_id
    }

    #[inline]
    pub fn lora_epoch(&self) -> u64 {
        self.lora_epoch.load(Ordering::Acquire)
    }

    pub fn adapter_digest_bytes(&self) -> [u8; 32] {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .adapter_digest_256
    }

    pub fn with_strict_slots(mut self, strict: bool) -> Self {
        self.strict_slots = strict;
        self
    }

    pub fn from_checkpoint(
        slot: impl Into<String>,
        ck: Arc<Checkpoint>,
        component: impl Into<String>,
    ) -> AuthorResult<Self> {
        let store = Self::new();
        store.mount_checkpoint(slot, ck, component)?;
        Ok(store)
    }

    pub fn mount_checkpoint(
        &self,
        slot: impl Into<String>,
        ck: Arc<Checkpoint>,
        component: impl Into<String>,
    ) -> AuthorResult<&Self> {
        self.mount(CheckpointMount::new(slot, ck, component))
    }

    pub fn mount(&self, mount: CheckpointMount) -> AuthorResult<&Self> {
        let comp =
            mount
                .checkpoint
                .component(&mount.component)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "CheckpointWeightStore::mount".into(),
                    detail: e.to_string(),
                })?;
        let mut prepared = Vec::new();
        for t in &comp.tensors {
            let Some((entry, companions)) = build_checkpoint_entry(&mount.checkpoint, t)? else {
                continue;
            };
            for (idx, logical) in map_logical_keys(comp, &t.key).into_iter().enumerate() {
                for (suffix, c) in &companions {
                    prepared.push((format!("{logical}{suffix}"), c.clone(), false));
                }
                prepared.push((logical, entry.clone(), idx == 0));
            }
        }
        let (has_adapters, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.slots.insert(mount.slot.clone());
            for (key, entry, overwrite) in prepared {
                let k = (mount.slot.clone(), key);
                if overwrite || !st.entries.contains_key(&k) {
                    st.entries.insert(k, entry);
                }
            }
            self.revision.fetch_add(1, Ordering::AcqRel);
            (!st.adapters.is_empty(), Arc::clone(&st.baked_cache))
        };
        cache.invalidate_source(self.source_id);
        if has_adapters {
            self.prebake_all_if_fit()?;
        }
        Ok(self)
    }

    pub fn insert_bytes(
        &self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        encoding: WeightEncoding,
        bytes: Vec<u8>,
    ) -> AuthorResult<&Self> {
        let meta = WeightMeta::new(bytes.len() as u64, encoding).with_shape(shape);
        let slot = slot.into();
        let key = key.into();
        let (has_adapters, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.slots.insert(slot.clone());
            st.overrides.insert(
                (slot.clone(), key.clone()),
                WeightEntry {
                    meta,
                    source: EntrySource::Inline(bytes),
                    encoded_meta: None,
                },
            );
            self.revision.fetch_add(1, Ordering::AcqRel);
            (!st.adapters.is_empty(), Arc::clone(&st.baked_cache))
        };
        cache.invalidate_source(self.source_id);
        if has_adapters {
            self.bake_keys_into_cache(&[(slot, key)], false)?;
        }
        Ok(self)
    }

    pub fn insert_tensor(
        &self,
        slot: impl Into<String>,
        key: impl Into<String>,
        t: &HostTensor,
    ) -> AuthorResult<&Self> {
        self.insert_bytes(
            slot,
            key,
            t.shape().to_vec(),
            dtype_to_encoding(t.dtype())?,
            t.bytes().to_vec(),
        )
    }

    pub fn insert_f32(
        &self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        vals: &[f32],
    ) -> AuthorResult<&Self> {
        self.insert_tensor(slot, key, &HostTensor::from_f32(vals, shape)?)
    }

    pub fn insert_bf16(
        &self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        vals: &[f32],
    ) -> AuthorResult<&Self> {
        self.insert_tensor(
            slot,
            key,
            &HostTensor::from_f32_as(vals, shape, DType::Bf16)?,
        )
    }

    pub fn insert_f16(
        &self,
        slot: impl Into<String>,
        key: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        vals: &[f32],
    ) -> AuthorResult<&Self> {
        self.insert_tensor(
            slot,
            key,
            &HostTensor::from_f32_as(vals, shape, DType::Fp16)?,
        )
    }

    pub fn remove_override(&self, slot: &str, key: &str) -> bool {
        let (removed, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            let removed = st
                .overrides
                .remove(&(slot.to_owned(), key.to_owned()))
                .is_some();
            if removed {
                self.revision.fetch_add(1, Ordering::AcqRel);
            }
            (removed, Arc::clone(&st.baked_cache))
        };
        if removed {
            cache.invalidate_source(self.source_id);
        }
        removed
    }

    /// Slice a stacked `[steps, ...]` [`HostTensor`] along dim 0 into `(slot, "{key_prefix}.{step}.weight")`.
    pub fn bind_dim0_slices(
        &self,
        slot: &str,
        key_prefix: &str,
        stacked: &HostTensor,
    ) -> AuthorResult<usize> {
        let steps = stacked
            .dim0_len()
            .filter(|&n| n > 0 && stacked.shape().len() >= 2)
            .ok_or_else(|| AuthorError::InvalidShape {
                op: "CheckpointWeightStore::bind_dim0_slices".into(),
                detail: format!("expected rank >= 2 and dim0 > 0, got {:?}", stacked.shape()),
            })?;
        let enc = dtype_to_encoding(stacked.dtype())?;
        let mut prepared = Vec::with_capacity(steps);
        for idx in 0..steps {
            let s = stacked.slice_dim0(idx)?;
            prepared.push((
                format!("{key_prefix}.{idx}.weight"),
                WeightEntry {
                    meta: WeightMeta::new(s.byte_len() as u64, enc).with_shape(s.shape().to_vec()),
                    source: EntrySource::Inline(s.into_bytes()),
                    encoded_meta: None,
                },
            ));
        }
        let cache = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.slots.insert(slot.to_owned());
            for (k, e) in prepared {
                st.overrides.insert((slot.to_owned(), k), e);
            }
            self.revision.fetch_add(1, Ordering::AcqRel);
            Arc::clone(&st.baked_cache)
        };
        cache.invalidate_source(self.source_id);
        Ok(steps)
    }

    pub fn bind_step_weight(
        &self,
        slot: &str,
        logical_key: &str,
        stacked: &HostTensor,
        step: usize,
    ) -> AuthorResult<&Self> {
        self.insert_tensor(slot, logical_key, &stacked.slice_dim0(step)?)
    }

    pub fn slice_weight_dim0(
        &self,
        slot: &str,
        key: &str,
        index: usize,
    ) -> AuthorResult<HostTensor> {
        let meta = self.resolve(slot, key)?;
        let dtype = match meta.encoding {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::Bf16 => DType::Bf16,
            WeightEncoding::F16 => DType::Fp16,
            other => {
                return Err(AuthorError::InvalidOp {
                    op: "slice_weight_dim0".into(),
                    detail: format!("non-dense '{slot}:{key}' ({other})"),
                });
            }
        };
        let shape = meta.shape.ok_or_else(|| AuthorError::InvalidShape {
            op: "slice_weight_dim0".into(),
            detail: format!("unknown shape for '{slot}:{key}'"),
        })?;
        HostTensor::from_raw(
            TensorDesc::contiguous(shape, dtype),
            self.load_weight_bytes(slot, key)?,
        )?
        .slice_dim0(index)
    }

    pub fn set_adapters(&self, overlay: impl Into<AdapterOverlay>) -> AuthorResult<u64> {
        let ov = overlay.into();
        self.set_adapter_stack(if ov.is_empty() {
            Vec::new()
        } else {
            vec![("default".to_owned(), ov)]
        })
    }

    pub fn set_adapter_stack(&self, stack: Vec<(String, AdapterOverlay)>) -> AuthorResult<u64> {
        let (prev_adapters, prev_digest, prev_digest_256, prev_window, digest, cache, has_active) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            let active: Vec<(String, AdapterOverlay)> =
                stack.into_iter().filter(|(_, ov)| !ov.is_empty()).collect();
            for (_, ov) in &active {
                validate_overlay(&st, ov)?;
            }
            let prev_adapters = st.adapters.clone();
            let prev_digest = self.adapter_digest.load(Ordering::Acquire);
            let prev_digest_256 = st.adapter_digest_256;
            let prev_window = st.prepared_streaming_window.clone();
            let digest = stack_digest(&active);
            let digest_256 = stack_digest_256(&active);
            self.lora_epoch.fetch_add(1, Ordering::AcqRel);
            st.adapters = active;
            st.adapter_digest_256 = digest_256;
            st.prepared_streaming_window = None;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            (
                prev_adapters,
                prev_digest,
                prev_digest_256,
                prev_window,
                digest,
                cache,
                !st.adapters.is_empty(),
            )
        };
        if has_active {
            if let Err(err) = self.prebake_all_if_fit() {
                // A8: atomic rollback so a failed switch never leaves broken adapters active.
                let restore_active = {
                    let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                    let rollback_epoch = self
                        .lora_epoch
                        .fetch_add(1, Ordering::AcqRel)
                        .wrapping_add(1);
                    let rev = self.revision.load(Ordering::Acquire);
                    st.adapters = prev_adapters;
                    st.adapter_digest_256 = prev_digest_256;
                    st.prepared_streaming_window = prev_window;
                    #[cfg(feature = "cuda")]
                    st.cuda_bake_scratch
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    self.adapter_digest.store(prev_digest, Ordering::Release);
                    cache.retain_source_epoch(self.source_id, rev, rollback_epoch, prev_digest_256);
                    !st.adapters.is_empty()
                };
                if restore_active {
                    let _ = self.prebake_all_if_fit();
                } else {
                    cache.invalidate_source(self.source_id);
                }
                return Err(err);
            }
            let (rev, epoch, digest_256) = {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                (
                    self.revision.load(Ordering::Acquire),
                    self.lora_epoch.load(Ordering::Acquire),
                    st.adapter_digest_256,
                )
            };
            cache.retain_source_epoch(self.source_id, rev, epoch, digest_256);
        } else {
            #[cfg(feature = "cuda")]
            {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                st.cuda_bake_scratch
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            cache.invalidate_source(self.source_id);
        }
        Ok(digest)
    }

    pub fn push_adapter(
        &self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> AuthorResult<u64> {
        let (name, ov) = (name.into(), overlay.into());
        let (prev_adapters, prev_digest, prev_digest_256, prev_window, digest, cache, has_active) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            validate_overlay(&st, &ov)?;
            let prev_adapters = st.adapters.clone();
            let prev_digest = self.adapter_digest.load(Ordering::Acquire);
            let prev_digest_256 = st.adapter_digest_256;
            let prev_window = st.prepared_streaming_window.clone();
            if ov.is_empty() {
                st.adapters.retain(|(n, _)| n != &name);
            } else if let Some(slot) = st.adapters.iter_mut().find(|(n, _)| n == &name) {
                slot.1 = ov;
            } else {
                st.adapters.push((name, ov));
            }
            let digest = stack_digest(&st.adapters);
            let digest_256 = stack_digest_256(&st.adapters);
            self.lora_epoch.fetch_add(1, Ordering::AcqRel);
            st.adapter_digest_256 = digest_256;
            st.prepared_streaming_window = None;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            (
                prev_adapters,
                prev_digest,
                prev_digest_256,
                prev_window,
                digest,
                cache,
                !st.adapters.is_empty(),
            )
        };
        if has_active {
            if let Err(err) = self.prebake_all_if_fit() {
                // A8: atomic rollback — restore previous adapters cleanly on bake failure.
                let restore_active = {
                    let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                    let rollback_epoch = self
                        .lora_epoch
                        .fetch_add(1, Ordering::AcqRel)
                        .wrapping_add(1);
                    let rev = self.revision.load(Ordering::Acquire);
                    st.adapters = prev_adapters;
                    st.adapter_digest_256 = prev_digest_256;
                    st.prepared_streaming_window = prev_window;
                    #[cfg(feature = "cuda")]
                    st.cuda_bake_scratch
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    self.adapter_digest.store(prev_digest, Ordering::Release);
                    cache.retain_source_epoch(self.source_id, rev, rollback_epoch, prev_digest_256);
                    !st.adapters.is_empty()
                };
                if restore_active {
                    let _ = self.prebake_all_if_fit();
                } else {
                    cache.invalidate_source(self.source_id);
                }
                return Err(err);
            }
            let (rev, epoch, digest_256) = {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                (
                    self.revision.load(Ordering::Acquire),
                    self.lora_epoch.load(Ordering::Acquire),
                    st.adapter_digest_256,
                )
            };
            cache.retain_source_epoch(self.source_id, rev, epoch, digest_256);
        } else {
            #[cfg(feature = "cuda")]
            {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                st.cuda_bake_scratch
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            cache.invalidate_source(self.source_id);
        }
        Ok(digest)
    }

    pub fn remove_adapter(&self, name: &str) -> (bool, u64) {
        let (removed, digest, cache, has_active) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            let before = st.adapters.len();
            st.adapters.retain(|(n, _)| n != name);
            let digest = stack_digest(&st.adapters);
            let digest_256 = stack_digest_256(&st.adapters);
            let epoch = self
                .lora_epoch
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            let rev = self.revision.load(Ordering::Acquire);
            st.adapter_digest_256 = digest_256;
            st.prepared_streaming_window = None;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            cache.retain_source_epoch(self.source_id, rev, epoch, digest_256);
            (
                st.adapters.len() != before,
                digest,
                cache,
                !st.adapters.is_empty(),
            )
        };
        if has_active {
            let _ = self.prebake_all_if_fit();
        } else {
            #[cfg(feature = "cuda")]
            {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                st.cuda_bake_scratch
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            cache.invalidate_source(self.source_id);
        }
        (removed, digest)
    }

    pub fn adapter_names(&self) -> Vec<String> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .adapters
            .iter()
            .map(|(n, _)| n.clone())
            .collect()
    }

    pub fn clear_adapters(&self) -> u64 {
        let digest = stack_digest(&[]);
        let cache = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.adapters.clear();
            st.adapter_digest_256 = [0u8; 32];
            st.prepared_streaming_window = None;
            #[cfg(feature = "cuda")]
            st.cuda_bake_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            self.lora_epoch.fetch_add(1, Ordering::AcqRel);
            self.adapter_digest.store(digest, Ordering::Release);
            Arc::clone(&st.baked_cache)
        };
        cache.invalidate_source(self.source_id);
        digest
    }

    /// Attach a bounded [`BakedWeightCache`] (and optional CUDA [`Engine`] for pre-Ready GPU
    /// dense / `int8.convrot` LoRA baking via [`EngineDenseLoraGpuBaker`]).
    ///
    /// Entries are strictly scoped by `(self.source_id, base_revision, slot, key, lora_epoch,
    /// adapter_digest, encoding, conversion_policy)` so distinct stores sharing one cache can
    /// never collide (`cr-444` P0-1).
    pub fn attach_baked_cache(&self, cache: Arc<BakedWeightCache>, engine: Option<Arc<Engine>>) {
        let has_adapters = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.baked_cache = cache;
            st.prepared_streaming_window = None;
            #[cfg(feature = "cuda")]
            st.cuda_bake_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            st.bake_engine = engine;
            !st.adapters.is_empty()
        };
        if has_adapters {
            let _ = self.prebake_all_if_fit();
        }
    }

    #[inline]
    pub fn adapter_digest(&self) -> u64 {
        self.adapter_digest.load(Ordering::Acquire)
    }
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }
    pub fn encoded_meta(&self, slot: &str, key: &str) -> Option<EncodedWeightMeta> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(slot, key)
            .and_then(|e| e.encoded_meta.clone())
    }

    fn prebake_all_if_fit(&self) -> AuthorResult<()> {
        let keys = self
            .state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .all_keys();
        self.bake_keys_into_cache(&keys, false)?;
        Ok(())
    }

    fn bake_keys_into_cache(
        &self,
        keys: &[(String, String)],
        require_fit: bool,
    ) -> Result<(), ExecError> {
        let refs: Vec<WeightRef> = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            keys.iter()
                .filter_map(|(slot, key)| {
                    st.get(slot, key).map(|e| {
                        WeightRef::new(slot.clone(), key.clone(), e.meta.bytes, e.meta.encoding)
                    })
                })
                .collect()
        };
        self.bake_refs_into_cache(&refs, require_fit)
    }

    /// Pre-Ready adapter baking for `weights` (honoring per-ref `ops.slot_with` subsets, `A11`,
    /// native `int8.convrot`, and >2 GiB dynamic host cache / bounded pre-allocated streaming
    /// window, `A9`).
    fn bake_refs_into_cache(
        &self,
        weights: &[WeightRef],
        require_fit: bool,
    ) -> Result<(), ExecError> {
        struct WorkItem {
            slot: String,
            key: String,
            scoped_key: String,
            subset: Option<Vec<String>>,
            entry: WeightEntry,
            effective_adapters: Vec<(String, AdapterOverlay)>,
            subset_digest_256: [u8; 32],
        }
        struct BakePrepSnapshot {
            rev: u64,
            epoch: u64,
            global_digest_256: [u8; 32],
            baked_cache: Arc<BakedWeightCache>,
            bake_engine: Option<Arc<Engine>>,
            #[cfg(feature = "cuda")]
            cuda_scratch: Arc<Mutex<PreallocatedCudaBakeScratch>>,
            work: Vec<WorkItem>,
            total_adapted_bytes: u64,
            #[cfg(feature = "cuda")]
            max_scratch_req: CudaBakeScratchReq,
        }

        let snap = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if st.adapters.is_empty() {
                return Ok(());
            }
            let rev = self.revision.load(Ordering::Acquire);
            let epoch = self.lora_epoch.load(Ordering::Acquire);
            let is_cuda_bake = st.bake_engine.as_deref().is_some_and(Engine::is_cuda);
            let mut seen = BTreeSet::new();
            let mut work = Vec::new();
            let mut total_adapted_bytes: u64 = 0;
            #[cfg(feature = "cuda")]
            let mut max_scratch_req = CudaBakeScratchReq::default();

            for w in weights {
                let scoped = w.scoped_cache_key();
                if !seen.insert(scoped.clone()) {
                    continue;
                }
                let Some(entry) = st.get(&w.slot, &w.key) else {
                    continue;
                };
                let Some(mk) = w.key.strip_suffix(".weight") else {
                    continue;
                };
                let effective =
                    filter_adapters_for_subset(&st.adapters, w.adapter_subset.as_deref());
                let matching_overlays: Vec<&AdapterOverlay> = effective
                    .iter()
                    .map(|(_, ov)| ov)
                    .filter(|ov| {
                        !ov.is_empty()
                            && ov.applies_to_slot(&w.slot)
                            && !ov.loras.deltas_for(mk).is_empty()
                    })
                    .collect();
                if matching_overlays.is_empty() {
                    continue;
                }
                if !is_lora_bakeable_encoding(
                    entry.meta.encoding,
                    entry.meta.shape.as_deref(),
                    entry.meta.bytes,
                ) {
                    return Err(ExecError::Unsupported {
                        context: format!("prepare_adapters({}:{})", w.slot, w.key),
                        detail: format!(
                            "LoRA/DoRA overlay on quantized '{}:{}' ({}) is unsupported",
                            w.slot, w.key, entry.meta.encoding
                        ),
                    });
                }
                for ov in &matching_overlays {
                    let deltas = ov.loras.deltas_for(mk);
                    if is_cuda_bake && deltas.iter().any(|d| d.dora_magnitude.is_some()) {
                        return Err(ExecError::Unsupported {
                            context: format!("prepare_adapters({}:{})", w.slot, w.key),
                            detail: format!(
                                "CUDA GPU DoRA baking for '{}:{}' is unsupported before Ready",
                                w.slot, w.key
                            ),
                        });
                    }
                    #[cfg(feature = "cuda")]
                    if is_cuda_bake {
                        let out_f = deltas[0].out_features;
                        let in_f = deltas[0].in_features;
                        let total_rank: usize = deltas.iter().map(|d| d.rank).sum();
                        let up_b = out_f.saturating_mul(total_rank).saturating_mul(4);
                        let down_b = total_rank.saturating_mul(in_f).saturating_mul(4);
                        max_scratch_req.up_bytes = max_scratch_req.up_bytes.max(up_b);
                        max_scratch_req.down_bytes = max_scratch_req.down_bytes.max(down_b);
                        match entry.meta.encoding {
                            WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32 => {
                                let f32_b = out_f.saturating_mul(in_f).saturating_mul(4);
                                max_scratch_req.f32_bytes = max_scratch_req.f32_bytes.max(f32_b);
                                if entry.meta.encoding != WeightEncoding::F32 {
                                    let raw_b = out_f.saturating_mul(in_f).saturating_mul(2);
                                    max_scratch_req.raw_bytes =
                                        max_scratch_req.raw_bytes.max(raw_b);
                                }
                            }
                            WeightEncoding::Int8 => {
                                let packed_b = usize::try_from(entry.meta.bytes).unwrap_or(0);
                                max_scratch_req.raw_bytes = max_scratch_req.raw_bytes.max(packed_b);
                                max_scratch_req.dst_packed_bytes =
                                    max_scratch_req.dst_packed_bytes.max(packed_b);
                            }
                            _ => {}
                        }
                    }
                }
                let subset_digest_256 = if w.adapter_subset.is_none() {
                    st.adapter_digest_256
                } else {
                    stack_digest_256(&effective)
                };
                total_adapted_bytes = total_adapted_bytes.saturating_add(entry.meta.bytes);
                work.push(WorkItem {
                    slot: w.slot.clone(),
                    key: w.key.clone(),
                    scoped_key: scoped.1,
                    subset: w.adapter_subset.clone(),
                    entry: entry.clone(),
                    effective_adapters: effective,
                    subset_digest_256,
                });
            }
            BakePrepSnapshot {
                rev,
                epoch,
                global_digest_256: st.adapter_digest_256,
                baked_cache: Arc::clone(&st.baked_cache),
                bake_engine: st.bake_engine.clone(),
                #[cfg(feature = "cuda")]
                cuda_scratch: Arc::clone(&st.cuda_bake_scratch),
                work,
                total_adapted_bytes,
                #[cfg(feature = "cuda")]
                max_scratch_req,
            }
        };

        if snap.work.is_empty() {
            return Ok(());
        }

        // A9: First allow dynamic host-RAM-bounded cache growth for >2 GiB dense/int8 LoRA plans.
        let mut streaming_window_mode = false;
        let max_bytes = snap.baked_cache.max_bytes() as u64;
        if snap.total_adapted_bytes > max_bytes {
            let need_usize = usize::try_from(snap.total_adapted_bytes).unwrap_or(usize::MAX);
            if !snap.baked_cache.try_grow_for_plan(need_usize) {
                if !require_fit {
                    // Opportunistic whole-store pre-bake defers to plan-scoped prepare_adapters_for_refs.
                    return Ok(());
                }
                streaming_window_mode = true;
            }
        }

        // When using bounded streaming-window mode on CUDA, pre-allocate single-layer GPU bake
        // scratch strictly BEFORE Ready so post-Ready loads perform ZERO GPU allocations (`A9`).
        #[cfg(feature = "cuda")]
        if streaming_window_mode
            && let Some(eng) = snap.bake_engine.as_deref()
            && eng.is_cuda()
        {
            let mut sc = snap.cuda_scratch.lock().unwrap_or_else(|e| e.into_inner());
            sc.ensure_capacity(eng, snap.max_scratch_req)?;
        }

        let effective_max_bytes = snap.baked_cache.max_bytes() as u64;
        let mut prebaked_bytes: u64 = 0;
        let mut prepared_allowed = BTreeSet::new();
        let scratch_ref = BakeScratchRef {
            #[cfg(feature = "cuda")]
            cuda_scratch: streaming_window_mode.then_some(&snap.cuda_scratch),
            #[cfg(not(feature = "cuda"))]
            _phantom: std::marker::PhantomData,
        };
        for item in snap.work {
            prepared_allowed.insert((item.slot.clone(), item.key.clone(), item.subset.clone()));
            if streaming_window_mode
                && prebaked_bytes.saturating_add(item.entry.meta.bytes) > effective_max_bytes
            {
                // Bounded streaming window: leave tail entries uncached until requested in stream
                // order, where they bake via pre-allocated scratch with 0 post-Ready GPU allocs.
                continue;
            }
            let mk = item.key.strip_suffix(".weight").expect("filtered above");
            let ctx = format!("{}:{}", item.slot, item.key);
            let bkey = BakedWeightKey::new(
                self.source_id,
                snap.rev,
                item.slot.clone(),
                item.scoped_key.clone(),
                snap.epoch,
                item.subset_digest_256,
                item.entry.meta.encoding,
                CONVERSION_POLICY_NONE,
            );
            let _ = snap.baked_cache.get_or_bake_checked(
                bkey,
                || self.revision() == snap.rev && self.lora_epoch() == snap.epoch,
                || {
                    bake_entry_with_adapters(
                        &item.entry,
                        &item.slot,
                        mk,
                        &ctx,
                        &item.effective_adapters,
                        snap.bake_engine.as_deref(),
                        scratch_ref,
                    )
                },
            )?;
            prebaked_bytes = prebaked_bytes.saturating_add(item.entry.meta.bytes);
        }

        if require_fit {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            if streaming_window_mode {
                st.prepared_streaming_window = Some(PreparedStreamingWindow {
                    rev: snap.rev,
                    epoch: snap.epoch,
                    digest_256: snap.global_digest_256,
                    allowed: prepared_allowed,
                });
            } else {
                st.prepared_streaming_window = None;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct BakeScratchRef<'a> {
    #[cfg(feature = "cuda")]
    cuda_scratch: Option<&'a Arc<Mutex<PreallocatedCudaBakeScratch>>>,
    #[cfg(not(feature = "cuda"))]
    _phantom: std::marker::PhantomData<&'a ()>,
}

fn bake_entry_with_adapters(
    entry: &WeightEntry,
    slot: &str,
    mk: &str,
    ctx: &str,
    adapters: &[(String, AdapterOverlay)],
    bake_engine: Option<&Engine>,
    scratch_ref: BakeScratchRef<'_>,
) -> Result<(Vec<u8>, bool), ExecError> {
    let mut bytes = load_raw_entry(entry, ctx)?;
    let mut any_gpu = false;
    for (_, ov) in adapters {
        if ov.is_empty() || !ov.applies_to_slot(slot) {
            continue;
        }
        let deltas = ov.loras.deltas_for(mk);
        if deltas.is_empty() {
            continue;
        }
        let spec = DenseWeightSpec::new(
            entry.meta.encoding,
            deltas[0].out_features,
            deltas[0].in_features,
        );
        #[cfg(feature = "cuda")]
        let (next, used_gpu) = if let Some(sc_arc) = scratch_ref.cuda_scratch {
            let sc = sc_arc.lock().unwrap_or_else(|e| e.into_inner());
            bake_weight_bytes_with_cuda_scratch(
                &ov.loras,
                mk,
                &bytes,
                spec,
                bake_engine,
                Some(&sc),
            )?
        } else {
            bake_weight_bytes(
                &ov.loras,
                mk,
                &bytes,
                spec,
                bake_engine,
                Some(&EngineDenseLoraGpuBaker),
            )?
        };
        #[cfg(not(feature = "cuda"))]
        let (next, used_gpu) = {
            let _ = scratch_ref;
            bake_weight_bytes(
                &ov.loras,
                mk,
                &bytes,
                spec,
                bake_engine,
                Some(&EngineDenseLoraGpuBaker),
            )?
        };
        bytes = next;
        any_gpu |= used_gpu;
    }
    Ok((bytes, any_gpu))
}

impl WeightResolver for CheckpointWeightStore {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(slot, key)
            .map(|e| e.meta.clone())
            .ok_or_else(|| AuthorError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })
    }
    fn contains(&self, slot: &str, key: &str) -> bool {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(slot, key)
            .is_some()
    }
    fn has_slot(&self, slot: &str) -> bool {
        !self.strict_slots
            || self
                .state
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .slots
                .contains(slot)
    }
}

impl WeightResolver for Arc<CheckpointWeightStore> {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        (**self).resolve(slot, key)
    }
    fn contains(&self, slot: &str, key: &str) -> bool {
        (**self).contains(slot, key)
    }
    fn has_slot(&self, slot: &str) -> bool {
        (**self).has_slot(slot)
    }
}

impl WeightByteSource for CheckpointWeightStore {
    fn prepare_adapters_for_keys(&self, keys: &[(String, String)]) -> Result<(), ExecError> {
        self.bake_keys_into_cache(keys, true)
    }

    fn prepare_adapters_for_refs(&self, weights: &[WeightRef]) -> Result<(), ExecError> {
        self.bake_refs_into_cache(weights, true)
    }

    fn serves_packed_encoding(&self, encoding: WeightEncoding) -> bool {
        matches!(
            encoding,
            WeightEncoding::Int8 | WeightEncoding::Fp8 | WeightEncoding::NvFp4
        )
    }

    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        let w = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let entry = st.get(slot, key).ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })?;
            WeightRef::new(
                slot.to_owned(),
                key.to_owned(),
                entry.meta.bytes,
                entry.meta.encoding,
            )
        };
        self.load_weight_bytes_for_ref(&w)
    }

    fn load_weight_bytes_for_ref(&self, weight: &WeightRef) -> Result<Vec<u8>, ExecError> {
        struct LoadWeightSnapshot {
            rev: u64,
            epoch: u64,
            entry: WeightEntry,
            effective_adapters: Vec<(String, AdapterOverlay)>,
            has_matching_delta: bool,
            baked_cache: Arc<BakedWeightCache>,
            bake_engine: Option<Arc<Engine>>,
            #[cfg(feature = "cuda")]
            cuda_scratch: Arc<Mutex<PreallocatedCudaBakeScratch>>,
            bkey: Option<BakedWeightKey>,
            is_prepared_streaming: bool,
        }

        let slot = weight.slot.as_str();
        let key = weight.key.as_str();
        let scoped_key = weight.scoped_cache_key().1;
        let snap = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let entry = st
                .get(slot, key)
                .cloned()
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
            let rev = self.revision.load(Ordering::Acquire);
            let epoch = self.lora_epoch.load(Ordering::Acquire);
            let effective_adapters =
                filter_adapters_for_subset(&st.adapters, weight.adapter_subset.as_deref());
            let module_key = key.strip_suffix(".weight");
            let has_matching_delta = module_key.is_some_and(|mk| {
                effective_adapters.iter().any(|(_, ov)| {
                    !ov.is_empty()
                        && ov.applies_to_slot(slot)
                        && !ov.loras.deltas_for(mk).is_empty()
                })
            });
            let subset_digest_256 = if weight.adapter_subset.is_none() {
                st.adapter_digest_256
            } else {
                stack_digest_256(&effective_adapters)
            };
            let bkey = if has_matching_delta {
                Some(BakedWeightKey::new(
                    self.source_id,
                    rev,
                    slot,
                    scoped_key,
                    epoch,
                    subset_digest_256,
                    entry.meta.encoding,
                    CONVERSION_POLICY_NONE,
                ))
            } else {
                None
            };
            let is_prepared_streaming = st.prepared_streaming_window.as_ref().is_some_and(|win| {
                win.rev == rev
                    && win.epoch == epoch
                    && win.digest_256 == st.adapter_digest_256
                    && win.allowed.contains(&(
                        slot.to_owned(),
                        key.to_owned(),
                        weight.adapter_subset.clone(),
                    ))
            });
            LoadWeightSnapshot {
                rev,
                epoch,
                entry,
                effective_adapters,
                has_matching_delta,
                baked_cache: Arc::clone(&st.baked_cache),
                bake_engine: st.bake_engine.clone(),
                #[cfg(feature = "cuda")]
                cuda_scratch: Arc::clone(&st.cuda_bake_scratch),
                bkey,
                is_prepared_streaming,
            }
        };

        let ctx = format!("{slot}:{key}");
        if !snap.has_matching_delta {
            return load_raw_entry(&snap.entry, &ctx);
        }

        let bkey = snap.bkey.expect("present when has_matching_delta");
        if let Some(arc) = snap.baked_cache.get(&bkey) {
            return Ok((*arc).clone());
        }

        // A9: If this adapted weight was validated and pre-budgeted in a bounded streaming window
        // before Ready (with pre-allocated CUDA bake scratch on GPU), bake into the bounded cache
        // on demand with ZERO post-Ready GPU allocations. Unprepared cold keys are STILL refused.
        if snap.is_prepared_streaming {
            let mk = key.strip_suffix(".weight").expect("has_matching_delta");
            let scratch_ref = BakeScratchRef {
                #[cfg(feature = "cuda")]
                cuda_scratch: Some(&snap.cuda_scratch),
                #[cfg(not(feature = "cuda"))]
                _phantom: std::marker::PhantomData,
            };
            let arc = snap.baked_cache.get_or_bake_checked(
                bkey,
                || self.revision() == snap.rev && self.lora_epoch() == snap.epoch,
                || {
                    bake_entry_with_adapters(
                        &snap.entry,
                        slot,
                        mk,
                        &ctx,
                        &snap.effective_adapters,
                        snap.bake_engine.as_deref(),
                        scratch_ref,
                    )
                },
            )?;
            return Ok((*arc).clone());
        }

        Err(ExecError::Unsupported {
            context: format!("CheckpointWeightStore::load_weight_bytes({ctx})"),
            detail: "adapted weight was not pre-baked before Ready (call prepare_adapters_for_refs before Ready)".to_owned(),
        })
    }
}

fn read_location(ck: &Checkpoint, loc: Location, ctx: &str) -> Result<Vec<u8>, ExecError> {
    let len = usize::try_from(loc.length).map_err(|_| ExecError::Backend {
        context: ctx.into(),
        detail: format!("{} B exceeds usize", loc.length),
    })?;
    let mut buf = vec![0u8; len];
    ck.read_targets_host(&mut [(&loc, &mut buf)])
        .map_err(|e| ExecError::Backend {
            context: ctx.into(),
            detail: e.to_string(),
        })?;
    Ok(buf)
}

fn widen_scale_to_f32(
    src: &[u8],
    dt: &CozyDtype,
    dst: &mut [u8],
    ctx: &str,
) -> Result<(), ExecError> {
    match dt {
        CozyDtype::F32 if src.len() == dst.len() => dst.copy_from_slice(src),
        CozyDtype::F32 => {
            return Err(ExecError::ByteLengthMismatch {
                context: format!("{ctx}(scale:f32)"),
                expected: dst.len(),
                actual: src.len(),
            });
        }
        CozyDtype::BF16 | CozyDtype::F16 if src.len().saturating_mul(2) == dst.len() => {
            for (s, d) in src.chunks_exact(2).zip(dst.chunks_exact_mut(4)) {
                let bits = u16::from_le_bytes([s[0], s[1]]);
                let val = if *dt == CozyDtype::BF16 {
                    bf16_bits_to_f32(bits)
                } else {
                    f16_bits_to_f32(bits)
                };
                d.copy_from_slice(&val.to_le_bytes());
            }
        }
        CozyDtype::BF16 | CozyDtype::F16 => {
            return Err(ExecError::ByteLengthMismatch {
                context: format!("{ctx}(scale:{dt})"),
                expected: dst.len() / 2,
                actual: src.len(),
            });
        }
        other => {
            return Err(ExecError::Backend {
                context: format!("{ctx}(scale)"),
                detail: format!("unsupported scale dtype {other}"),
            });
        }
    }
    Ok(())
}

fn map_logical_keys(comp: &tensorfs::format::Component, raw: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(3);
    let mut push = |k: String| {
        if !out.contains(&k) {
            out.push(k);
        }
    };
    push(canonical_component_tensor_key(comp, raw).into_owned());
    push(raw.to_owned());
    if let Some(u) = strip_base_layer_alias_key(raw) {
        push(u);
    }
    out
}

fn build_checkpoint_entry(
    ck: &Arc<Checkpoint>,
    t: &CozyTensor,
) -> AuthorResult<Option<(WeightEntry, Vec<(&'static str, WeightEntry)>)>> {
    let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    match &t.body {
        Body::Data(loc) => {
            let enc = match &t.dtype {
                CozyDtype::F32 => WeightEncoding::F32,
                CozyDtype::F16 => WeightEncoding::F16,
                CozyDtype::BF16 => WeightEncoding::Bf16,
                CozyDtype::F8_E4M3 | CozyDtype::F8_E5M2 | CozyDtype::I8 => {
                    return Err(AuthorError::InvalidOp {
                        op: format!("CheckpointWeightStore::mount('{}')", t.key),
                        detail: format!(
                            "unencoded plain {} tensor '{}' lacks canonical packed quantization scales (use int8.convrot, fp8.rowwise, or nvfp4)",
                            t.dtype, t.key
                        ),
                    });
                }
                _ => return Ok(None),
            };
            let source = EntrySource::RawLocation {
                checkpoint: Arc::clone(ck),
                location: *loc,
            };
            let meta = WeightMeta::new(loc.length, enc).with_shape(shape);
            Ok(Some((
                WeightEntry {
                    meta,
                    source,
                    encoded_meta: None,
                },
                Vec::new(),
            )))
        }
        Body::Encoded { encoding, parts } => {
            let refuse = |detail: String| AuthorError::InvalidOp {
                op: format!("CheckpointWeightStore::mount('{}')", t.key),
                detail,
            };
            let (w_enc, allowed): (_, &[&str]) =
                match ExecLayout::validate_canonical(t).map_err(|e| refuse(e.to_string()))? {
                    ExecLayout::Int8ConvRot => {
                        if encoding
                            .params
                            .get("rotation_size")
                            .and_then(CozyValue::as_u64)
                            != Some(INT8_ROTATION)
                        {
                            return Err(refuse(format!(
                                "int8.convrot requires rotation_size={INT8_ROTATION}"
                            )));
                        }
                        (WeightEncoding::Int8, &["weight", "scale"])
                    }
                    ExecLayout::Fp8Rowwise => {
                        if t.part("weight")
                            .is_none_or(|p| p.dtype != CozyDtype::F8_E4M3)
                        {
                            return Err(refuse("fp8.rowwise requires F8_E4M3 weights".into()));
                        }
                        (WeightEncoding::Fp8, &["weight", "scale"])
                    }
                    ExecLayout::Nvfp4 => (
                        WeightEncoding::NvFp4,
                        &["weight", "scale", "scale_2", "input_scale"],
                    ),
                    other => {
                        return Err(refuse(format!(
                            "encoded layout {other:?} ({}) has no native exec kernel",
                            encoding.scheme
                        )));
                    }
                };
            if let Some(extra) = parts.iter().find(|p| !allowed.contains(&p.role.as_str())) {
                return Err(refuse(format!("{w_enc} part '{}' unsupported", extra.role)));
            }
            let &[n, k] = shape.as_slice() else {
                return Err(refuse(format!(
                    "quantized weight requires [n, k], got {shape:?}"
                )));
            };
            let (packed_parts, total_bytes) = plan_packed_parts(t, w_enc, n, k, &refuse)?;
            let encoded_meta = EncodedWeightMeta {
                scheme: encoding.scheme.clone(),
                params: encoding.params.clone(),
                parts: parts
                    .iter()
                    .map(|p| EncodedWeightPart {
                        role: p.role.clone(),
                        dtype: p.dtype.to_string(),
                        shape: p.shape.clone(),
                        length: p.length,
                    })
                    .collect(),
            };
            let main = WeightEntry {
                meta: WeightMeta::new(total_bytes as u64, w_enc).with_shape(shape),
                source: EntrySource::PackedEncoded {
                    checkpoint: Arc::clone(ck),
                    parts: packed_parts,
                    total_bytes,
                },
                encoded_meta: Some(encoded_meta),
            };
            let companions = [("scale", ".scale"), ("scale_2", ".scale_2")]
                .into_iter()
                .filter_map(|(r, s)| {
                    t.part(r)
                        .and_then(|p| companion_part_entry(ck, p))
                        .map(|c| (s, c))
                })
                .collect();
            Ok(Some((main, companions)))
        }
    }
}

fn plan_packed_parts(
    t: &CozyTensor,
    w_enc: WeightEncoding,
    n: usize,
    k: usize,
    refuse: &impl Fn(String) -> AuthorError,
) -> AuthorResult<(Vec<PackedPartPlan>, usize)> {
    let layout = w_enc
        .quant_layout(&[n, k])
        .ok_or_else(|| refuse(format!("no canonical {w_enc} device layout for [{n}, {k}]")))?;
    let mut out = Vec::with_capacity(layout.parts().len());
    for part in layout.parts() {
        let p = t
            .part(part.role)
            .ok_or_else(|| refuse(format!("missing encoded part '{}'", part.role)))?;
        let widen_to_f32 = matches!(
            (w_enc, part.role),
            (WeightEncoding::Int8 | WeightEncoding::Fp8, "scale")
                | (WeightEncoding::NvFp4, "scale_2")
        );
        out.push(PackedPartPlan {
            role: part.role,
            location: p.at(),
            src_dtype: p.dtype.clone(),
            widen_to_f32,
            offset: usize::try_from(part.offset)
                .map_err(|_| refuse("offset exceeds usize".into()))?,
            dst_bytes: usize::try_from(part.bytes)
                .map_err(|_| refuse("part exceeds usize".into()))?,
        });
    }
    Ok((
        out,
        usize::try_from(layout.bytes).map_err(|_| refuse("total exceeds usize".into()))?,
    ))
}

fn companion_part_entry(ck: &Arc<Checkpoint>, p: &Part) -> Option<WeightEntry> {
    let enc = match &p.dtype {
        CozyDtype::F32 => WeightEncoding::F32,
        CozyDtype::BF16 => WeightEncoding::Bf16,
        CozyDtype::F16 => WeightEncoding::F16,
        CozyDtype::F8_E4M3 => WeightEncoding::Fp8,
        CozyDtype::I8 => WeightEncoding::Int8,
        _ => return None,
    };
    let shape: Vec<usize> = p.shape.iter().map(|&d| d as usize).collect();
    Some(WeightEntry {
        meta: WeightMeta::new(p.length, enc).with_shape(shape),
        source: EntrySource::RawLocation {
            checkpoint: Arc::clone(ck),
            location: p.at(),
        },
        encoded_meta: None,
    })
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ProbeWeightResolver;

impl WeightResolver for ProbeWeightResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

pub fn derive_manifest_from_graph(
    graph: &OpGraph,
    is_quantizable: impl Fn(&str) -> bool,
) -> AuthorResult<WeightManifest> {
    derive_manifest_from_graphs(&[graph], Some(WeightSlot::DEFAULT), is_quantizable)
}

fn collect_op_weights<'a>(
    graph: &'a OpGraph,
    node: &'a OpNode,
    out: &mut Vec<(&'a WeightRef, Vec<usize>)>,
) {
    let in0 = || {
        node.inputs
            .first()
            .and_then(|&id| graph.value_desc(id))
            .map(|d| d.shape.as_slice())
            .unwrap_or(&[])
    };
    match &node.op {
        OpKind::Linear {
            in_features,
            out_features,
            weight,
            bias,
        } => {
            out.push((weight, vec![*out_features, *in_features]));
            if let Some(b) = bias {
                out.push((b, vec![*out_features]));
            }
        }
        OpKind::ModulateLinear {
            in_features,
            out_features,
            norm_weight,
            weight,
            bias,
            ..
        } => {
            if let Some(nw) = norm_weight {
                out.push((nw, vec![*in_features]));
            }
            out.push((weight, vec![*out_features, *in_features]));
            if let Some(b) = bias {
                out.push((b, vec![*out_features]));
            }
        }
        OpKind::Modulate { weight, bias, .. } => {
            let d = in0().last().copied().unwrap_or(0);
            if let Some(w) = weight {
                out.push((w, vec![d]));
            }
            if let Some(b) = bias {
                out.push((b, vec![d]));
            }
        }
        OpKind::RmsNorm {
            weight: Some(w), ..
        } => out.push((w, vec![in0().last().copied().unwrap_or(0)])),
        OpKind::LayerNorm { weight, bias, .. } => {
            let d = in0().last().copied().unwrap_or(0);
            if let Some(w) = weight {
                out.push((w, vec![d]));
            }
            if let Some(b) = bias {
                out.push((b, vec![d]));
            }
        }
        OpKind::GroupNorm { weight, bias, .. } => {
            let c = in0().get(1).or_else(|| in0().first()).copied().unwrap_or(0);
            if let Some(w) = weight {
                out.push((w, vec![c]));
            }
            if let Some(b) = bias {
                out.push((b, vec![c]));
            }
        }
        OpKind::QkNormRope {
            head_dim,
            q_weight,
            k_weight,
            ..
        } => {
            out.push((q_weight, vec![*head_dim]));
            out.push((k_weight, vec![*head_dim]));
        }
        OpKind::Conv2d {
            in_channels,
            out_channels,
            kernel: [kh, kw],
            groups,
            weight,
            bias,
            ..
        }
        | OpKind::DeformConv2d {
            in_channels,
            out_channels,
            kernel: [kh, kw],
            groups,
            weight,
            bias,
            ..
        } => {
            out.push((
                weight,
                vec![*out_channels, in_channels / (*groups).max(1), *kh, *kw],
            ));
            if let Some(b) = bias {
                out.push((b, vec![*out_channels]));
            }
        }
        OpKind::Conv3d {
            in_channels,
            out_channels,
            kernel: [kt, kh, kw],
            groups,
            weight,
            bias,
            ..
        } => {
            out.push((
                weight,
                vec![*out_channels, in_channels / (*groups).max(1), *kt, *kh, *kw],
            ));
            if let Some(b) = bias {
                out.push((b, vec![*out_channels]));
            }
        }
        OpKind::BatchNorm2d {
            weight,
            bias,
            running_mean,
            running_var,
            ..
        } => {
            let c = in0().get(1).copied().unwrap_or(0);
            for w in [weight, bias, running_mean, running_var] {
                out.push((w, vec![c]));
            }
        }
        OpKind::WeightConst { weight } => out.push((
            weight,
            node.outputs
                .first()
                .and_then(|&id| graph.value_desc(id))
                .map(|d| d.shape.clone())
                .unwrap_or_default(),
        )),
        OpKind::ScaleSoftmaxRows { scales: Some(s) } => {
            out.push((s, vec![in0().get(1).copied().unwrap_or(0), 1, 1]))
        }
        OpKind::Moe {
            experts,
            in_features,
            hidden,
            router_weight,
            router_bias,
            expert_weights,
            shared_weights,
            ..
        } => {
            out.push((router_weight, vec![*experts, *in_features]));
            if let Some(b) = router_bias {
                out.push((b, vec![*experts]));
            }
            for ew in expert_weights.iter().chain(shared_weights.iter()) {
                if let Some(g) = &ew.gate_proj {
                    out.push((g, vec![*hidden, *in_features]));
                }
                out.push((&ew.up_proj, vec![*hidden, *in_features]));
                out.push((&ew.down_proj, vec![*in_features, *hidden]));
            }
        }
        _ => {}
    }
}

pub fn derive_manifest_from_graphs(
    graphs: &[&OpGraph],
    slot_filter: Option<&str>,
    is_quantizable: impl Fn(&str) -> bool,
) -> AuthorResult<WeightManifest> {
    let (mut seen, mut key_order) = (
        BTreeMap::<String, (Vec<usize>, WeightEncoding, String)>::new(),
        Vec::new(),
    );
    let mut group_order = vec![("pinned_shared".to_owned(), BlockGroupKind::PinnedShared)];
    let mut known = BTreeSet::from(["pinned_shared".to_owned()]);
    let mut node_weights = Vec::new();
    for &graph in graphs {
        let mut block_names = BTreeMap::new();
        for blk in &graph.blocks {
            let clean = blk
                .name
                .split_once(':')
                .map_or(blk.name.as_str(), |(_, r)| r)
                .to_owned();
            if known.insert(clean.clone()) {
                group_order.push((clean.clone(), BlockGroupKind::StreamedBlock));
            }
            block_names.insert(blk.id, clean);
        }
        for node in &graph.nodes {
            let group = node
                .block
                .and_then(|b| block_names.get(&b).cloned())
                .unwrap_or_else(|| "pinned_shared".into());
            node_weights.clear();
            collect_op_weights(graph, node, &mut node_weights);
            for (w, shape) in node_weights.drain(..) {
                if slot_filter.is_some_and(|s| w.slot != s) {
                    continue;
                }
                match seen.get_mut(&w.key) {
                    Some(e) if group == "pinned_shared" => e.2 = group.clone(),
                    Some(_) => {}
                    None => {
                        key_order.push(w.key.clone());
                        seen.insert(w.key.clone(), (shape, w.encoding, group.clone()));
                    }
                }
            }
        }
    }
    let mut weights = Vec::with_capacity(key_order.len());
    let mut buckets: BTreeMap<String, (Vec<String>, u64, u64)> = BTreeMap::new();
    for key in key_order {
        let (shape_v, enc, group) = &seen[&key];
        let shape = DimVec::from_slice(shape_v).map_err(AuthorError::Strassen)?;
        let (dtype, lane) = match enc {
            WeightEncoding::F32 => (DType::F32, QuantLane::Bf16),
            WeightEncoding::F16 => (DType::Fp16, QuantLane::Fp16),
            WeightEncoding::Int8 => (DType::Bf16, QuantLane::Int8ConvRot),
            WeightEncoding::Fp8 => (DType::Bf16, QuantLane::Fp8Rowwise),
            WeightEncoding::NvFp4 => (DType::Bf16, QuantLane::Nvfp4),
            _ => (DType::Bf16, QuantLane::Bf16),
        };
        let logical_bytes = shape_v
            .iter()
            .fold(1u64, |a, &d| a.saturating_mul(d as u64))
            .saturating_mul(dtype.byte_size() as u64);
        let aligned_bytes = (logical_bytes + 255) & !255;
        let b = buckets.entry(group.clone()).or_default();
        b.0.push(key.clone());
        b.1 = b.1.saturating_add(logical_bytes);
        b.2 = b.2.saturating_add(aligned_bytes);
        weights.push(ExpectedWeight {
            lora_target: key.strip_suffix(".weight").map(str::to_owned),
            quantizable: is_quantizable(&key),
            optional: false,
            group: group.clone(),
            sub_phase: None,
            logical_bytes,
            key,
            shape,
            dtype,
            lane,
        });
    }
    let groups = group_order
        .into_iter()
        .map(|(name, kind)| {
            let (weights, logical_bytes, aligned_bytes) = buckets.remove(&name).unwrap_or_default();
            BlockGroupManifest {
                name,
                kind,
                weights,
                sub_phases: Vec::new(),
                logical_bytes,
                aligned_bytes,
                stage_only: false,
            }
        })
        .collect();
    Ok(WeightManifest { weights, groups })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

    #[test]
    fn shared_baked_cache_isolates_distinct_checkpoint_stores_and_reuses_same_store() {
        let shared = Arc::new(BakedWeightCache::new(1024));
        let make_store = |base: f32, cache: &Arc<BakedWeightCache>| {
            let src = CheckpointWeightStore::new();
            src.insert_f32("model", "proj.weight", [1, 1], &[base])
                .unwrap();
            src.attach_baked_cache(Arc::clone(cache), None);
            let fmt = LoraFormat::StandardLora;
            let delta =
                LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
            let adapter = LoraAdapter::from_layers("plus_one", fmt, 1.0, vec![delta]);
            src.set_adapters(Arc::new(LoraSet::empty().with_adapter(adapter)))
                .unwrap();
            src
        };

        let read_f32 = |src: &CheckpointWeightStore| {
            let data = src.load_weight_bytes("model", "proj.weight").unwrap();
            f32::from_le_bytes(data.as_slice().try_into().unwrap())
        };

        let store_a = make_store(10.0, &shared);
        let store_b = make_store(20.0, &shared);
        assert_ne!(store_a.source_id(), store_b.source_id());

        assert_eq!(read_f32(&store_a), 11.0);
        assert_eq!(
            read_f32(&store_b),
            21.0,
            "the same LoRA on a different checkpoint must never hit store A's cached bytes"
        );
        let bakes_before_repeat = shared.stats().bakes;
        let hits_before_repeat = shared.stats().hits;
        assert_eq!(read_f32(&store_a), 11.0);
        assert_eq!(shared.stats().bakes, bakes_before_repeat);
        assert_eq!(shared.stats().hits, hits_before_repeat + 1);

        // Clearing store A's adapters must not evict store B's cached bytes.
        store_a.clear_adapters();
        assert_eq!(read_f32(&store_a), 10.0);
        assert_eq!(read_f32(&store_b), 21.0);
    }

    #[test]
    fn unprepared_cold_cache_miss_fails_loudly_and_prepared_overflow_streams_bounded() {
        // A9: Prepared plans exceeding the fixed host cache cap stream cleanly through the
        // bounded pre-validated window without exhausting the ladder, while any UNPREPARED cold
        // key STILL fails loudly with `ExecError::Unsupported`!
        let tiny = Arc::new(BakedWeightCache::new(4)); // fits only 1x1 F32
        let src = CheckpointWeightStore::new();
        src.insert_f32("model", "a.weight", [1, 1], &[10.0])
            .unwrap();
        src.insert_f32("model", "b.weight", [1, 1], &[20.0])
            .unwrap();
        src.insert_f32("model", "c.weight", [1, 1], &[30.0])
            .unwrap();
        src.attach_baked_cache(Arc::clone(&tiny), None);
        let fmt = LoraFormat::StandardLora;
        let da = LoraLayerDelta::new("a", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
        let db = LoraLayerDelta::new("b", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
        let dc = LoraLayerDelta::new("c", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
        let loras = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "plus_one",
            fmt,
            1.0,
            vec![da, db, dc],
        )));
        src.set_adapters(loras).unwrap();

        // Preparing both `a` and `b` (8 B > 4 B fixed cap) succeeds via bounded streaming window,
        // keeping cache resident bytes <= 4 B while still refusing unprepared key `c`.
        src.prepare_adapters_for_keys(&[
            ("model".into(), "a.weight".into()),
            ("model".into(), "b.weight".into()),
        ])
        .expect("A9: prepared plan exceeding cache cap must stream bounded instead of OOM");
        assert!(tiny.stats().current_bytes <= 4);
        let a_bytes = src.load_weight_bytes("model", "a.weight").unwrap();
        assert_eq!(f32::from_le_bytes(a_bytes.try_into().unwrap()), 11.0);
        let b_bytes = src.load_weight_bytes("model", "b.weight").unwrap();
        assert_eq!(f32::from_le_bytes(b_bytes.try_into().unwrap()), 21.0);
        assert!(tiny.stats().current_bytes <= 4);
        let c_err = src.load_weight_bytes("model", "c.weight").unwrap_err();
        assert!(matches!(c_err, ExecError::Unsupported { .. }));
    }

    #[test]
    fn failed_adapter_switch_rolls_back_atomically_to_previous_adapter() {
        // A8: Request 1 (valid LoRA A) -> Request 2 (failing LoRA B) -> Request 3 (LoRA A)
        // must preserve LoRA A cleanly without leaving partial/broken adapter state active.
        let src = CheckpointWeightStore::new();
        src.insert_f32("model", "proj.weight", [2, 2], &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let fmt = LoraFormat::StandardLora;
        let da = LoraLayerDelta::new(
            "proj",
            2,
            2,
            1,
            1.0,
            vec![1.0, 0.0],
            vec![10.0, 0.0],
            None,
            fmt,
        )
        .unwrap();
        let lora_a = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "a",
            fmt,
            1.0,
            vec![da],
        )));
        let d_a = src.set_adapters(Arc::clone(&lora_a)).unwrap();
        let out_a1 = decode_f32_slice(
            &src.load_weight_bytes("model", "proj.weight").unwrap(),
            DType::F32,
        )
        .unwrap();
        assert_eq!(out_a1, vec![11.0, 2.0, 3.0, 4.0]);

        // Failing LoRA B with mismatched shape [3, 2] vs [2, 2] must fail and leave LoRA A intact.
        let db = LoraLayerDelta::new(
            "proj",
            2,
            3,
            1,
            1.0,
            vec![1.0, 0.0],
            vec![1.0, 2.0, 3.0],
            None,
            fmt,
        )
        .unwrap();
        let lora_b = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "b",
            fmt,
            1.0,
            vec![db],
        )));
        assert!(src.set_adapters(lora_b).is_err());
        assert_eq!(src.adapter_digest(), d_a);
        let out_a2 = decode_f32_slice(
            &src.load_weight_bytes("model", "proj.weight").unwrap(),
            DType::F32,
        )
        .unwrap();
        assert_eq!(out_a2, out_a1);
    }

    #[test]
    fn adapter_subset_weight_ref_bakes_only_requested_subset_and_int8_convrot_bakes_natively() {
        // A11: WeightRef::with_adapter_subset applies ONLY the named subset while None applies all.
        let src = CheckpointWeightStore::new();
        src.insert_f32("dit", "proj.weight", [1, 1], &[10.0])
            .unwrap();
        let fmt = LoraFormat::StandardLora;
        let da =
            LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![2.0], None, fmt).unwrap();
        let db =
            LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![5.0], None, fmt).unwrap();
        src.push_adapter(
            "a",
            AdapterOverlay::from_lora_set(Arc::new(
                LoraSet::empty().with_adapter(LoraAdapter::from_layers("a", fmt, 1.0, vec![da])),
            ))
            .with_slot("dit"),
        )
        .unwrap();
        src.push_adapter(
            "b",
            AdapterOverlay::from_lora_set(Arc::new(
                LoraSet::empty().with_adapter(LoraAdapter::from_layers("b", fmt, 1.0, vec![db])),
            ))
            .with_slot("dit"),
        )
        .unwrap();

        let ref_all = WeightRef::new("dit", "proj.weight", 4, WeightEncoding::F32);
        let ref_only_a = ref_all
            .clone()
            .with_adapter_subset(Some(vec!["a".to_owned()]));
        let ref_empty = ref_all.clone().with_adapter_subset(Some(Vec::new()));
        src.prepare_adapters_for_refs(&[ref_all.clone(), ref_only_a.clone(), ref_empty.clone()])
            .unwrap();

        let val = |w: &WeightRef| {
            let bs = src.load_weight_bytes_for_ref(w).unwrap();
            f32::from_le_bytes(bs.try_into().unwrap())
        };
        assert_eq!(val(&ref_all), 17.0, "full slot applies a(+2) + b(+5)");
        assert_eq!(val(&ref_only_a), 12.0, "subset [a] applies only a(+2)");
        assert_eq!(val(&ref_empty), 10.0, "empty subset returns base weight");

        // A9: Canonical int8.convrot ([n=4, k=256]) bakes natively through CheckpointWeightStore.
        let (rows, cols) = (4usize, 256usize);
        let mut base_f32 = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                base_f32[r * cols + c] = (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.05;
            }
        }
        let packed_base =
            crate::exec::adapter_cache::encode_int8_convrot_packed(&base_f32, rows, cols).unwrap();
        let qstore = CheckpointWeightStore::new();
        qstore
            .insert_bytes(
                "dit",
                "qproj.weight",
                [rows, cols],
                WeightEncoding::Int8,
                packed_base.clone(),
            )
            .unwrap();
        let down: Vec<f32> = (0..cols).map(|c| ((c % 5) as f32 - 2.0) * 0.04).collect();
        let up: Vec<f32> = vec![0.4, -0.3, 0.2, 0.5];
        let dq = LoraLayerDelta::new(
            "qproj",
            cols,
            rows,
            1,
            2.0,
            down.clone(),
            up.clone(),
            None,
            fmt,
        )
        .unwrap();
        qstore
            .set_adapters(Arc::new(
                LoraSet::empty().with_adapter(LoraAdapter::from_layers(
                    "q_lora",
                    fmt,
                    1.0,
                    vec![dq],
                )),
            ))
            .unwrap();
        let wref_q = WeightRef::new(
            "dit",
            "qproj.weight",
            packed_base.len() as u64,
            WeightEncoding::Int8,
        );
        qstore.prepare_adapters_for_refs(&[wref_q.clone()]).unwrap();
        let baked_packed = qstore.load_weight_bytes_for_ref(&wref_q).unwrap();
        let got = crate::exec::adapter_cache::decode_int8_convrot_packed(&baked_packed, rows, cols)
            .unwrap();
        let base_deq =
            crate::exec::adapter_cache::decode_int8_convrot_packed(&packed_base, rows, cols)
                .unwrap();
        let mut max_err = 0.0_f32;
        for r in 0..rows {
            for c in 0..cols {
                let want = base_deq[r * cols + c] + 2.0 * up[r] * down[c];
                max_err = max_err.max((got[r * cols + c] - want).abs());
            }
        }
        assert!(
            max_err < 0.03,
            "int8.convrot LoRA via CheckpointWeightStore diverged: max_err={max_err}"
        );
    }

    #[test]
    fn checkpoint_mount_accepts_canonical_packed_encodings_and_refuses_w4a8_svdq_plain_quant() {
        // #5367 parity: accept int8.convrot, fp8.rowwise, nvfp4; refuse w4a8.convrot, svdq.nvfp4,
        // and unencoded plain F8_E4M3 / I8 tensors.
        use tensorfs::format::{
            ALIGN, Body as TBody, Component, Encoding, GlobalScale, Header, Location, NibbleOrder,
            Part, ScaleLayout, Tensor as TTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let raw_chunk = vec![0u8; 64 * 1024];
        let chunk_ref = store.put_bytes(&raw_chunk).unwrap();
        let mk_ck = |tensors: Vec<TTensor>| -> Arc<Checkpoint> {
            let comp = Component {
                name: "model".into(),
                tensors,
                ..Default::default()
            };
            let hdr =
                Header::new(vec![chunk_ref.clone()], None, vec![comp], Metadata::new()).unwrap();
            let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint(&href).unwrap())
        };
        let mk_part = |role: &str, dtype: CozyDtype, shape: &[u64], offset: u64| Part {
            role: role.into(),
            dtype: dtype.clone(),
            shape: shape.into(),
            chunk: 0,
            offset,
            length: dtype.byte_len(shape).unwrap(),
        };

        // 1. Accepted: int8.convrot (rotation_size=256), fp8.rowwise, nvfp4.
        let p_i8_w = mk_part("weight", CozyDtype::I8, &[4, 256], 0);
        let p_i8_s = mk_part("scale", CozyDtype::F32, &[4], ALIGN);
        let p_fp8_w = mk_part("weight", CozyDtype::F8_E4M3, &[4, 256], 2 * ALIGN);
        let p_fp8_s = mk_part("scale", CozyDtype::F32, &[4], 3 * ALIGN);
        let p_fp4_w = mk_part("weight", CozyDtype::F4, &[16, 256], 4 * ALIGN);
        let p_fp4_s = mk_part("scale", CozyDtype::F8_E4M3, &[16, 16], 5 * ALIGN);
        let p_fp4_s2 = mk_part("scale_2", CozyDtype::F32, &[1], 6 * ALIGN);
        let nvfp4_enc = Encoding::nvfp4(
            GlobalScale::Multiply,
            NibbleOrder::LowFirst,
            ScaleLayout::RowMajor,
        );
        let ok_ck = mk_ck(vec![
            TTensor {
                key: "a.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![4, 256],
                body: TBody::Encoded {
                    encoding: Encoding::int8_convrot(256),
                    parts: vec![p_i8_w, p_i8_s],
                },
            },
            TTensor {
                key: "b.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![4, 256],
                body: TBody::Encoded {
                    encoding: Encoding::fp8_rowwise(),
                    parts: vec![p_fp8_w, p_fp8_s],
                },
            },
            TTensor {
                key: "c.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![16, 256],
                body: TBody::Encoded {
                    encoding: nvfp4_enc.clone(),
                    parts: vec![p_fp4_w, p_fp4_s, p_fp4_s2],
                },
            },
        ]);
        let mounted = CheckpointWeightStore::from_checkpoint("model", ok_ck, "model").unwrap();
        assert_eq!(
            mounted.resolve("model", "a.weight").unwrap().encoding,
            WeightEncoding::Int8
        );
        assert_eq!(
            mounted.resolve("model", "b.weight").unwrap().encoding,
            WeightEncoding::Fp8
        );
        assert_eq!(
            mounted.resolve("model", "c.weight").unwrap().encoding,
            WeightEncoding::NvFp4
        );

        // 2. Refused: w4a8.convrot, svdq.nvfp4, plain Body::Data F8_E4M3, plain Body::Data I8.
        let w4a8_ck = mk_ck(vec![TTensor {
            key: "bad.weight".into(),
            dtype: CozyDtype::BF16,
            shape: vec![4, 256],
            body: TBody::Encoded {
                encoding: Encoding::w4a8_convrot(256),
                parts: vec![
                    mk_part("weight", CozyDtype::U8, &[4, 128], 0),
                    mk_part("group_scale", CozyDtype::F8_E4M3, &[4, 16], ALIGN),
                    mk_part("scale", CozyDtype::F32, &[4], 2 * ALIGN),
                ],
            },
        }]);
        assert!(CheckpointWeightStore::from_checkpoint("model", w4a8_ck, "model").is_err());

        let svdq_ck = mk_ck(vec![TTensor {
            key: "bad.weight".into(),
            dtype: CozyDtype::BF16,
            shape: vec![16, 256],
            body: TBody::Encoded {
                encoding: Encoding {
                    scheme: "svdq.nvfp4".into(),
                    params: nvfp4_enc.params,
                },
                parts: vec![
                    mk_part("weight", CozyDtype::F4, &[16, 256], 0),
                    mk_part("scale", CozyDtype::F8_E4M3, &[16, 16], ALIGN),
                    mk_part("scale_2", CozyDtype::F32, &[1], 2 * ALIGN),
                    mk_part("pre_quant_scale", CozyDtype::BF16, &[256], 3 * ALIGN),
                    mk_part("lowrank_down", CozyDtype::BF16, &[16, 256], 4 * ALIGN),
                    mk_part("lowrank_up", CozyDtype::BF16, &[16, 16], 8 * ALIGN),
                ],
            },
        }]);
        assert!(CheckpointWeightStore::from_checkpoint("model", svdq_ck, "model").is_err());

        let plain_fp8_ck = mk_ck(vec![TTensor {
            key: "bad_fp8.weight".into(),
            dtype: CozyDtype::F8_E4M3,
            shape: vec![4, 256],
            body: TBody::Data(Location {
                chunk: 0,
                offset: 0,
                length: 1024,
            }),
        }]);
        assert!(CheckpointWeightStore::from_checkpoint("model", plain_fp8_ck, "model").is_err());

        let plain_i8_ck = mk_ck(vec![TTensor {
            key: "bad_i8.weight".into(),
            dtype: CozyDtype::I8,
            shape: vec![4, 256],
            body: TBody::Data(Location {
                chunk: 0,
                offset: 0,
                length: 1024,
            }),
        }]);
        assert!(CheckpointWeightStore::from_checkpoint("model", plain_i8_ck, "model").is_err());
    }

    #[test]
    fn dora_row_magnitude_formula_parity_and_quantized_refusal() {
        let (base, down, up, mag) = (
            [1.0_f32, -2.0, 0.5, 0.25, 0.75, -1.5],
            [0.5_f32, -0.25, 1.0],
            [2.0_f32, -1.0],
            vec![3.5_f32, 0.25],
        );
        let (alpha, strength) = (2.0_f32, 0.75_f32);
        let store = CheckpointWeightStore::new();
        assert!(store.serves_packed_encoding(WeightEncoding::Int8));
        assert!(store.serves_packed_encoding(WeightEncoding::Fp8));
        assert!(store.serves_packed_encoding(WeightEncoding::NvFp4));
        store
            .insert_f32("model", "proj.weight", [2, 3], &base)
            .unwrap();
        let make = |m: Option<Vec<f32>>| {
            let fmt = if m.is_some() {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            let layer =
                LoraLayerDelta::new("proj", 3, 2, 1, alpha, down.to_vec(), up.to_vec(), m, fmt)
                    .unwrap();
            Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
                "test",
                fmt,
                strength,
                vec![layer],
            )))
        };
        let dora = make(Some(mag.clone()));
        let d_digest = store.set_adapters(Arc::clone(&dora)).unwrap();
        let got = decode_f32_slice(
            &store.load_weight_bytes("model", "proj.weight").unwrap(),
            DType::F32,
        )
        .unwrap();
        assert_eq!(got, dora.bake_f32_weight("proj", &base, 2, 3).unwrap());
        let plain_digest = store.set_adapters(make(None)).unwrap();
        let plain = decode_f32_slice(
            &store.load_weight_bytes("model", "proj.weight").unwrap(),
            DType::F32,
        )
        .unwrap();
        assert_ne!(d_digest, plain_digest);
        assert!(
            got.iter()
                .zip(plain.iter())
                .any(|(a, b)| (a - b).abs() > 0.1)
        );
        assert_ne!(
            d_digest,
            store.set_adapters(make(Some(vec![1.0, 2.0]))).unwrap()
        );
        let q = CheckpointWeightStore::new();
        q.insert_bytes(
            "model",
            "proj.weight",
            [2, 3],
            WeightEncoding::Int8,
            vec![0u8; 256],
        )
        .unwrap();
        assert!(matches!(
            q.set_adapters(dora),
            Err(AuthorError::Exec(ExecError::Unsupported { .. }))
        ));
    }
}
