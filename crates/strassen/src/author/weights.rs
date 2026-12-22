//! Host-owned TensorFS checkpoint weight store, pre-Ready stacked LoRA/DoRA overlays,
//! per-step dim-0 weight slices, companion quantization scale preservation, and graph manifest
//! derivation (`strassen::author::weights`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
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
    bake_dense_weight_bytes, compute_adapter_stack_digest, next_source_instance_id,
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

/// Apply active `loras` deltas to dense base weight bytes in `f64` (`W + (alpha/rank)*s * B@A`
/// plus exact DoRA row magnitudes `m_j * row_j / ||row_j||_2`). Refuses quantized encodings loudly.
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
    if !is_dense_encoding(encoding) {
        return Err(AuthorError::InvalidOp {
            op: format!("adapter_overlay({module_key})"),
            detail: format!(
                "LoRA/DoRA host overlay on quantized weight ({encoding}) is unsupported"
            ),
        });
    }
    let (out_f, in_f) = (deltas[0].out_features, deltas[0].in_features);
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

struct StoreState {
    slots: BTreeSet<String>,
    entries: BTreeMap<(String, String), WeightEntry>,
    overrides: BTreeMap<(String, String), WeightEntry>,
    adapters: Vec<(String, AdapterOverlay)>,
    adapter_digest_256: [u8; 32],
    baked_cache: Arc<BakedWeightCache>,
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
        if !is_dense_encoding(entry.meta.encoding) {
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
        let (digest, cache, has_active) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            let active: Vec<(String, AdapterOverlay)> =
                stack.into_iter().filter(|(_, ov)| !ov.is_empty()).collect();
            for (_, ov) in &active {
                validate_overlay(&st, ov)?;
            }
            let digest = stack_digest(&active);
            let digest_256 = stack_digest_256(&active);
            let epoch = self
                .lora_epoch
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            let rev = self.revision.load(Ordering::Acquire);
            st.adapters = active;
            st.adapter_digest_256 = digest_256;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            cache.retain_source_epoch(self.source_id, rev, epoch, digest_256);
            (digest, cache, !st.adapters.is_empty())
        };
        if has_active {
            self.prebake_all_if_fit()?;
        } else {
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
        let (digest, cache, has_active) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            validate_overlay(&st, &ov)?;
            if ov.is_empty() {
                st.adapters.retain(|(n, _)| n != &name);
            } else if let Some(slot) = st.adapters.iter_mut().find(|(n, _)| n == &name) {
                slot.1 = ov;
            } else {
                st.adapters.push((name, ov));
            }
            let digest = stack_digest(&st.adapters);
            let digest_256 = stack_digest_256(&st.adapters);
            let epoch = self
                .lora_epoch
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            let rev = self.revision.load(Ordering::Acquire);
            st.adapter_digest_256 = digest_256;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            cache.retain_source_epoch(self.source_id, rev, epoch, digest_256);
            (digest, cache, !st.adapters.is_empty())
        };
        if has_active {
            self.prebake_all_if_fit()?;
        } else {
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
            self.lora_epoch.fetch_add(1, Ordering::AcqRel);
            self.adapter_digest.store(digest, Ordering::Release);
            Arc::clone(&st.baked_cache)
        };
        cache.invalidate_source(self.source_id);
        digest
    }

    /// Attach a bounded [`BakedWeightCache`] (and optional CUDA [`Engine`] for pre-Ready GPU
    /// dense LoRA baking via [`EngineDenseLoraGpuBaker`]).
    ///
    /// Entries are strictly scoped by `(self.source_id, base_revision, slot, key, lora_epoch,
    /// adapter_digest, encoding, conversion_policy)` so distinct stores sharing one cache can
    /// never collide (`cr-444` P0-1).
    pub fn attach_baked_cache(&self, cache: Arc<BakedWeightCache>, engine: Option<Arc<Engine>>) {
        let has_adapters = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.baked_cache = cache;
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

    /// Pre-Ready adapter baking for `keys` into `baked_cache`.
    ///
    /// When `require_fit` is `true` (called by `LiveExecBackend::prepare` before `Ready`),
    /// verifies that all adapted keys in the plan fit concurrently inside `baked_cache` so
    /// post-Ready `weight_h2d` never suffers a cache miss or GPU allocation (`cr-444` Standards #4,
    /// `review-5400-exec` S2).
    fn bake_keys_into_cache(
        &self,
        keys: &[(String, String)],
        require_fit: bool,
    ) -> Result<(), ExecError> {
        let (rev, epoch, digest_256, adapters, baked_cache, bake_engine, work) = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if st.adapters.is_empty() {
                return Ok(());
            }
            let rev = self.revision.load(Ordering::Acquire);
            let epoch = self.lora_epoch.load(Ordering::Acquire);
            let mut seen = BTreeSet::new();
            let mut work = Vec::new();
            let mut total_adapted_bytes: u64 = 0;
            for (slot, key) in keys {
                if !seen.insert((slot.clone(), key.clone())) {
                    continue;
                }
                let Some(entry) = st.get(slot, key) else {
                    continue;
                };
                let Some(mk) = key.strip_suffix(".weight") else {
                    continue;
                };
                let has_delta = st.adapters.iter().any(|(_, ov)| {
                    !ov.is_empty()
                        && ov.applies_to_slot(slot)
                        && !ov.loras.deltas_for(mk).is_empty()
                });
                if !has_delta {
                    continue;
                }
                if !is_dense_encoding(entry.meta.encoding) {
                    return Err(ExecError::Unsupported {
                        context: format!("prepare_adapters({slot}:{key})"),
                        detail: format!(
                            "LoRA/DoRA overlay on quantized '{slot}:{key}' ({}) is unsupported",
                            entry.meta.encoding
                        ),
                    });
                }
                total_adapted_bytes = total_adapted_bytes.saturating_add(entry.meta.bytes);
                work.push((slot.clone(), key.clone(), entry.clone()));
            }
            let max_bytes = st.baked_cache.max_bytes() as u64;
            if total_adapted_bytes > max_bytes {
                if require_fit {
                    return Err(ExecError::OutOfMemory {
                        location: "CheckpointWeightStore::prepare_adapters_for_keys".to_owned(),
                        requested_bytes: total_adapted_bytes,
                        available_bytes: max_bytes,
                    });
                }
                // Opportunistic whole-store pre-bake skips when full store exceeds cache cap;
                // `prepare_adapters_for_keys` will bake the exact plan subset before Ready.
                return Ok(());
            }
            (
                rev,
                epoch,
                st.adapter_digest_256,
                st.adapters.clone(),
                Arc::clone(&st.baked_cache),
                st.bake_engine.clone(),
                work,
            )
        };

        for (slot, key, entry) in work {
            let mk = key.strip_suffix(".weight").expect("filtered above");
            let ctx = format!("{slot}:{key}");
            let bkey = BakedWeightKey::new(
                self.source_id,
                rev,
                slot.clone(),
                key.clone(),
                epoch,
                digest_256,
                entry.meta.encoding,
                CONVERSION_POLICY_NONE,
            );
            let _ = baked_cache.get_or_bake_checked(
                bkey,
                || self.revision() == rev && self.lora_epoch() == epoch,
                || {
                    let mut bytes = load_raw_entry(&entry, &ctx)?;
                    let mut any_gpu = false;
                    for (_, ov) in &adapters {
                        if ov.is_empty() || !ov.applies_to_slot(&slot) {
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
                        let (next, used_gpu) = bake_dense_weight_bytes(
                            &ov.loras,
                            mk,
                            &bytes,
                            spec,
                            bake_engine.as_deref(),
                            Some(&EngineDenseLoraGpuBaker),
                        )?;
                        bytes = next;
                        any_gpu |= used_gpu;
                    }
                    Ok((bytes, any_gpu))
                },
            )?;
        }
        Ok(())
    }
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

    fn serves_packed_encoding(&self, encoding: WeightEncoding) -> bool {
        matches!(
            encoding,
            WeightEncoding::Int8 | WeightEncoding::Fp8 | WeightEncoding::NvFp4
        )
    }

    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        let (entry, has_matching_delta, baked_cache, bkey) = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let entry = st
                .get(slot, key)
                .cloned()
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
            let module_key = key.strip_suffix(".weight");
            let has_matching_delta = module_key.is_some_and(|mk| {
                st.adapters.iter().any(|(_, ov)| {
                    !ov.is_empty()
                        && ov.applies_to_slot(slot)
                        && !ov.loras.deltas_for(mk).is_empty()
                })
            });
            let bkey = if has_matching_delta {
                Some(BakedWeightKey::new(
                    self.source_id,
                    self.revision.load(Ordering::Acquire),
                    slot,
                    key,
                    self.lora_epoch.load(Ordering::Acquire),
                    st.adapter_digest_256,
                    entry.meta.encoding,
                    CONVERSION_POLICY_NONE,
                ))
            } else {
                None
            };
            (entry, has_matching_delta, Arc::clone(&st.baked_cache), bkey)
        };

        let ctx = format!("{slot}:{key}");
        if !has_matching_delta {
            return load_raw_entry(&entry, &ctx);
        }

        // Production loads NEVER run GPU bake or host-side dense LoRA merging mid-stream:
        // adapted weights must have been baked before Ready into `baked_cache` (`review-5400-exec` S2).
        let bkey = bkey.expect("present when has_matching_delta");
        let arc = baked_cache.get(&bkey).ok_or_else(|| ExecError::Unsupported {
            context: format!("CheckpointWeightStore::load_weight_bytes({ctx})"),
            detail: "adapted weight was not pre-baked before Ready (call prepare_adapters_for_keys before Ready or increase BakedWeightCache budget)".to_owned(),
        })?;
        Ok((*arc).clone())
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
                CozyDtype::F8_E4M3 => WeightEncoding::Fp8,
                CozyDtype::I8 => WeightEncoding::Int8,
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
        OpKind::Embedding {
            vocab_size,
            embed_dim,
            weight,
        } => out.push((weight, vec![*vocab_size, *embed_dim])),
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
    fn unprepared_cold_cache_miss_fails_loudly_instead_of_baking_on_load() {
        let tiny = Arc::new(BakedWeightCache::new(4)); // fits only 1x1 F32
        let src = CheckpointWeightStore::new();
        src.insert_f32("model", "a.weight", [1, 1], &[10.0])
            .unwrap();
        src.insert_f32("model", "b.weight", [1, 1], &[20.0])
            .unwrap();
        src.attach_baked_cache(Arc::clone(&tiny), None);
        let fmt = LoraFormat::StandardLora;
        let da = LoraLayerDelta::new("a", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
        let db = LoraLayerDelta::new("b", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
        let loras = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "plus_one",
            fmt,
            1.0,
            vec![da, db],
        )));
        src.set_adapters(loras).unwrap();

        // Requiring both keys simultaneously exceeds the 4 B cache cap -> refused BEFORE Ready!
        let prep_both = src.prepare_adapters_for_keys(&[
            ("model".into(), "a.weight".into()),
            ("model".into(), "b.weight".into()),
        ]);
        assert!(matches!(prep_both, Err(ExecError::OutOfMemory { .. })));

        // Preparing a single key succeeds, and loading an unprepared key refuses instead of baking.
        src.prepare_adapters_for_keys(&[("model".into(), "a.weight".into())])
            .unwrap();
        let a_bytes = src.load_weight_bytes("model", "a.weight").unwrap();
        assert_eq!(f32::from_le_bytes(a_bytes.try_into().unwrap()), 11.0);
        let b_err = src.load_weight_bytes("model", "b.weight").unwrap_err();
        assert!(matches!(b_err, ExecError::Unsupported { .. }));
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
