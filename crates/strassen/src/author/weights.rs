//! Host-owned TensorFS checkpoint weight store, stacked non-destructive LoRA/DoRA overlays,
//! per-step dim-0 weight slices, companion quantization scale preservation, and graph manifest
//! derivation (`strassen::author::weights`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use serde::Deserialize;
use serde_json::Value as JsonValue;
use tensorfs::ExecLayout;
use tensorfs::format::{
    Body, Dtype as CozyDtype, Location, Metadata, Part, Tensor as CozyTensor, Value as CozyValue,
};
use tensorfs::store::Checkpoint;

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver, WeightSlot};
use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};
use crate::exec::adapter_cache::{
    BakedWeightCache, BakedWeightKey, DenseWeightSpec, EngineDenseLoraGpuBaker, bake_weight_bytes,
};
use crate::exec::cuda_backend::WeightByteSource;
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, OpGraph, OpKind, OpNode, TensorDesc, WeightEncoding, WeightRef};
use crate::kernels::QuantLane;
use crate::models::BlockGroupKind;
use crate::raw_weights::{canonical_component_tensor_key, strip_base_layer_alias_key};
use crate::tensor::DimVec;
use crate::toolkit::diffusion::bf16_bits_to_f32;
use crate::v1::adapter::{
    LoraAdapter, LoraEpochDigest, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole,
    f16_bits_to_f32, parse_lora_key,
};
use crate::v1::engine::Engine;
use crate::v1::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};
use crate::weights::COMPOSED_ADAPTER_GRAPH_ASSET;

const INT8_ROTATION: u64 = 256;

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

#[derive(Clone)]
pub struct CheckpointMount {
    pub slot: String,
    pub checkpoint: Arc<Checkpoint>,
    pub component: String,
    pub strip_prefix: Option<String>,
    pub add_prefix: Option<String>,
    pub target_dtype: Option<DType>,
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
            strip_prefix: None,
            add_prefix: None,
            target_dtype: None,
        }
    }
    pub fn with_strip_prefix(mut self, p: impl Into<String>) -> Self {
        self.strip_prefix = Some(p.into());
        self
    }
    pub fn with_add_prefix(mut self, p: impl Into<String>) -> Self {
        self.add_prefix = Some(p.into());
        self
    }
    pub fn with_target_dtype(mut self, dt: DType) -> Self {
        self.target_dtype = Some(dt);
        self
    }
}

/// Non-destructive runtime LoRA / DoRA overlay applied on load without mutating checkpoints.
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
    DensePlain {
        checkpoint: Arc<Checkpoint>,
        location: Location,
        src_dtype: DType,
        target_dtype: Option<DType>,
    },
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

#[derive(Default)]
struct StoreState {
    slots: BTreeSet<String>,
    entries: BTreeMap<(String, String), WeightEntry>,
    overrides: BTreeMap<(String, String), WeightEntry>,
    adapters: Vec<(String, AdapterOverlay)>,
    baked_cache: Option<Arc<BakedWeightCache>>,
    bake_engine: Option<Arc<Engine>>,
}

impl StoreState {
    fn get(&self, slot: &str, key: &str) -> Option<&WeightEntry> {
        let k = (slot.to_owned(), key.to_owned());
        self.overrides.get(&k).or_else(|| self.entries.get(&k))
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

fn is_bakeable_encoding(e: WeightEncoding, shape: Option<&[usize]>) -> bool {
    match e {
        WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32 | WeightEncoding::Fp8 => {
            true
        }
        WeightEncoding::Int8 => shape.is_some_and(|s| s.len() == 2 && s[1].is_multiple_of(256)),
        WeightEncoding::NvFp4 => shape.is_some_and(|s| s.len() == 2 && s[1].is_multiple_of(16)),
        WeightEncoding::GgmlQ8_0 | WeightEncoding::GgmlQ4K => false,
    }
}

fn validate_overlay(st: &StoreState, overlay: &AdapterOverlay) -> AuthorResult<()> {
    if overlay.is_empty() {
        return Ok(());
    }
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
        if !is_bakeable_encoding(entry.meta.encoding, entry.meta.shape.as_deref()) {
            return Err(AuthorError::InvalidOp {
                op: "CheckpointWeightStore::set_adapters".into(),
                detail: format!(
                    "LoRA/DoRA host overlay on quantized '{slot}:{key}' ({}) is unsupported",
                    entry.meta.encoding
                ),
            });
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

/// Host-owned multi-slot TensorFS checkpoint + inline override store implementing BOTH
/// [`WeightResolver`] and [`WeightByteSource`], with stacked LoRA/DoRA overlays, per-step dim-0
/// weight slices, and preserved quantization scales (`<key>.scale` and `Body::Encoded` parts).
pub struct CheckpointWeightStore {
    state: RwLock<StoreState>,
    strict_slots: bool,
    adapter_digest: AtomicU64,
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
            state: RwLock::new(StoreState::default()),
            strict_slots: false,
            adapter_digest: AtomicU64::new(stack_digest(&[])),
            revision: AtomicU64::new(0),
        }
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
            let Some((entry, companions)) =
                build_checkpoint_entry(&mount.checkpoint, t, mount.target_dtype)?
            else {
                continue;
            };
            for (idx, logical) in map_logical_keys(
                comp,
                &t.key,
                mount.strip_prefix.as_deref(),
                mount.add_prefix.as_deref(),
            )
            .into_iter()
            .enumerate()
            {
                for (suffix, c) in &companions {
                    prepared.push((format!("{logical}{suffix}"), c.clone(), false));
                }
                prepared.push((logical, entry.clone(), idx == 0));
            }
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.slots.insert(mount.slot.clone());
        for (key, entry, overwrite) in prepared {
            let k = (mount.slot.clone(), key);
            if overwrite || !st.entries.contains_key(&k) {
                st.entries.insert(k, entry);
            }
        }
        self.revision.fetch_add(1, Ordering::Release);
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
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.slots.insert(slot.clone());
        st.overrides.insert(
            (slot, key.into()),
            WeightEntry {
                meta,
                source: EntrySource::Inline(bytes),
                encoded_meta: None,
            },
        );
        self.revision.fetch_add(1, Ordering::Release);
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
        let removed = self
            .state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .overrides
            .remove(&(slot.to_owned(), key.to_owned()))
            .is_some();
        if removed {
            self.revision.fetch_add(1, Ordering::Release);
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
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.slots.insert(slot.to_owned());
        for (k, e) in prepared {
            st.overrides.insert((slot.to_owned(), k), e);
        }
        self.revision.fetch_add(1, Ordering::Release);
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
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let active: Vec<(String, AdapterOverlay)> =
            stack.into_iter().filter(|(_, ov)| !ov.is_empty()).collect();
        for (_, ov) in &active {
            validate_overlay(&st, ov)?;
        }
        let digest = stack_digest(&active);
        st.adapters = active;
        self.adapter_digest.store(digest, Ordering::Release);
        if let Some(cache) = &st.baked_cache {
            cache.retain_epoch(LoraEpochDigest([
                digest,
                self.revision.load(Ordering::Acquire),
                0,
                0,
            ]));
        }
        Ok(digest)
    }

    pub fn push_adapter(
        &self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> AuthorResult<u64> {
        let (name, ov) = (name.into(), overlay.into());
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
        self.adapter_digest.store(digest, Ordering::Release);
        if let Some(cache) = &st.baked_cache {
            cache.retain_epoch(LoraEpochDigest([
                digest,
                self.revision.load(Ordering::Acquire),
                0,
                0,
            ]));
        }
        Ok(digest)
    }

    pub fn remove_adapter(&self, name: &str) -> (bool, u64) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let before = st.adapters.len();
        st.adapters.retain(|(n, _)| n != name);
        let digest = stack_digest(&st.adapters);
        self.adapter_digest.store(digest, Ordering::Release);
        if let Some(cache) = &st.baked_cache {
            cache.retain_epoch(LoraEpochDigest([
                digest,
                self.revision.load(Ordering::Acquire),
                0,
                0,
            ]));
        }
        (st.adapters.len() != before, digest)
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
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.adapters.clear();
        self.adapter_digest.store(digest, Ordering::Release);
        if let Some(cache) = &st.baked_cache {
            cache.clear();
        }
        digest
    }

    /// Attach a bounded [`BakedWeightCache`] (and optional CUDA [`Engine`] for GPU-accelerated
    /// dense LoRA baking via [`EngineDenseLoraGpuBaker`]) so adapted weights never re-bake on
    /// every streamed load (`cr-430`).
    pub fn attach_baked_cache(&self, cache: Arc<BakedWeightCache>, engine: Option<Arc<Engine>>) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.baked_cache = Some(cache);
        st.bake_engine = engine;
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
    pub fn weight_encoding(&self, slot: &str, key: &str) -> Option<WeightEncoding> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(slot, key)
            .map(|e| e.meta.encoding)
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
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        let (entry, adapters, baked_cache, bake_engine, epoch) = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let entry = st
                .get(slot, key)
                .cloned()
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
            let epoch = LoraEpochDigest([
                self.adapter_digest.load(Ordering::Acquire),
                self.revision.load(Ordering::Acquire),
                0,
                0,
            ]);
            (
                entry,
                st.adapters.clone(),
                st.baked_cache.clone(),
                st.bake_engine.clone(),
                epoch,
            )
        };
        let ctx = format!("{slot}:{key}");
        let module_key = key.strip_suffix(".weight");
        let has_matching_delta = module_key.is_some_and(|mk| {
            adapters.iter().any(|(_, ov)| {
                !ov.is_empty() && ov.applies_to_slot(slot) && !ov.loras.deltas_for(mk).is_empty()
            })
        });
        let load_raw = || -> Result<Vec<u8>, ExecError> {
            match &entry.source {
                EntrySource::Inline(b) => Ok(b.clone()),
                EntrySource::RawLocation {
                    checkpoint,
                    location,
                } => read_location(checkpoint, *location, &ctx),
                EntrySource::DensePlain {
                    checkpoint,
                    location,
                    src_dtype,
                    target_dtype,
                } => {
                    let raw = read_location(checkpoint, *location, &ctx)?;
                    match target_dtype {
                        Some(dst) if dst != src_dtype => {
                            let vals = decode_f32_slice(&raw, *src_dtype).map_err(|e| {
                                ExecError::Backend {
                                    context: ctx.clone(),
                                    detail: e.to_string(),
                                }
                            })?;
                            encode_f32_slice(&vals, *dst).map_err(|e| ExecError::Backend {
                                context: ctx.clone(),
                                detail: e.to_string(),
                            })
                        }
                        _ => Ok(raw),
                    }
                }
                EntrySource::PackedEncoded {
                    checkpoint,
                    parts,
                    total_bytes,
                } => {
                    let mut packed = vec![0u8; *total_bytes];
                    for p in parts {
                        let raw =
                            read_location(checkpoint, p.location, &format!("{ctx}({})", p.role))?;
                        let dst = &mut packed[p.offset..p.offset + p.dst_bytes];
                        if p.widen_to_f32 {
                            widen_scale_to_f32(&raw, &p.src_dtype, dst, &ctx)?;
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
        };
        if !has_matching_delta {
            return load_raw();
        }
        let mk = module_key.expect("checked above");
        let bake_all = || -> Result<(Vec<u8>, bool), ExecError> {
            let bytes = load_raw()?;
            let mut combined = LoraSet::empty();
            let mut dims: Option<(usize, usize)> = None;
            for (_, ov) in &adapters {
                if ov.is_empty() || !ov.applies_to_slot(slot) {
                    continue;
                }
                let deltas = ov.loras.deltas_for(mk);
                if deltas.is_empty() {
                    continue;
                }
                dims.get_or_insert((deltas[0].out_features, deltas[0].in_features));
                for ad in ov.loras.adapters() {
                    if ad.strength != 0.0 {
                        combined.push(ad.clone());
                    }
                }
            }
            let Some((out_features, in_features)) = dims else {
                return Ok((bytes, false));
            };
            let spec = DenseWeightSpec::new(entry.meta.encoding, out_features, in_features);
            bake_weight_bytes(
                &combined,
                mk,
                &bytes,
                spec,
                bake_engine.as_deref(),
                Some(&EngineDenseLoraGpuBaker),
            )
        };
        if let Some(cache) = baked_cache {
            let arc = cache.get_or_bake(BakedWeightKey::new(slot, key, epoch), bake_all)?;
            Ok((*arc).clone())
        } else {
            Ok(bake_all()?.0)
        }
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

fn map_logical_keys(
    comp: &tensorfs::format::Component,
    raw: &str,
    strip: Option<&str>,
    add: Option<&str>,
) -> Vec<String> {
    let remap = |k: &str| {
        let s = strip.and_then(|p| k.strip_prefix(p)).unwrap_or(k);
        add.map_or_else(|| s.to_owned(), |p| format!("{p}{s}"))
    };
    let mut out = Vec::with_capacity(3);
    let mut push = |k: String| {
        if !out.contains(&k) {
            out.push(k);
        }
    };
    push(remap(canonical_component_tensor_key(comp, raw).as_ref()));
    push(remap(raw));
    if let Some(u) = strip_base_layer_alias_key(raw) {
        push(remap(&u));
    }
    out
}

fn build_checkpoint_entry(
    ck: &Arc<Checkpoint>,
    t: &CozyTensor,
    target_dtype: Option<DType>,
) -> AuthorResult<Option<(WeightEntry, Vec<(&'static str, WeightEntry)>)>> {
    let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    match &t.body {
        Body::Data(loc) => {
            let (enc, source) = match &t.dtype {
                CozyDtype::F32 | CozyDtype::F16 | CozyDtype::BF16 => {
                    let src_dt = match &t.dtype {
                        CozyDtype::F32 => DType::F32,
                        CozyDtype::F16 => DType::Fp16,
                        _ => DType::Bf16,
                    };
                    (
                        dtype_to_encoding(target_dtype.unwrap_or(src_dt))?,
                        EntrySource::DensePlain {
                            checkpoint: Arc::clone(ck),
                            location: *loc,
                            src_dtype: src_dt,
                            target_dtype,
                        },
                    )
                }
                CozyDtype::F8_E4M3 => (
                    WeightEncoding::Fp8,
                    EntrySource::RawLocation {
                        checkpoint: Arc::clone(ck),
                        location: *loc,
                    },
                ),
                CozyDtype::I8 => (
                    WeightEncoding::Int8,
                    EntrySource::RawLocation {
                        checkpoint: Arc::clone(ck),
                        location: *loc,
                    },
                ),
                _ => return Ok(None),
            };
            let meta = if matches!(
                source,
                EntrySource::DensePlain {
                    target_dtype: Some(_),
                    ..
                }
            ) {
                WeightMeta::from_shape(shape, enc)?
            } else {
                WeightMeta::new(loc.length, enc).with_shape(shape)
            };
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

// ============================================================================
// Shared TensorFS Checkpoint LoRA / DoRA & Composed View Loaders
// ============================================================================

/// Decode a raw TensorFS checkpoint tensor (`F32`, `BF16`, or `F16`) into `(shape, f32_values)`.
pub fn decode_checkpoint_tensor_f32(
    key: &str,
    dtype: &CozyDtype,
    shape: &[u64],
    raw: &[u8],
) -> AuthorResult<(Vec<usize>, Vec<f32>)> {
    let err = |detail: String| AuthorError::InvalidOp {
        op: format!("decode_checkpoint_tensor_f32({key})"),
        detail,
    };
    let usize_shape: Vec<usize> = shape
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| err("shape dim overflow".into())))
        .collect::<AuthorResult<Vec<_>>>()?;
    let vals: Vec<f32> = match dtype {
        CozyDtype::F32 if raw.len().is_multiple_of(4) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        CozyDtype::BF16 if raw.len().is_multiple_of(2) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect(),
        CozyDtype::F16 if raw.len().is_multiple_of(2) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
            .collect(),
        other => {
            return Err(err(format!(
                "unsupported dtype {other:?} or misaligned len {}",
                raw.len()
            )));
        }
    };
    let expected: usize = usize_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| err("shape element overflow".into()))?;
    if vals.len() != expected {
        return Err(err(format!(
            "decoded {} elements != shape {usize_shape:?} ({expected})",
            vals.len()
        )));
    }
    Ok((usize_shape, vals))
}

/// Load a standalone LoRA or DoRA adapter from `component` in a TensorFS [`Checkpoint`],
/// optionally skipping targets listed in `exclude_targets` (e.g. `["proj_out"]` for PDD).
pub fn load_checkpoint_lora_component(
    ck: &Checkpoint,
    component: &str,
    name: impl Into<String>,
    strength: f32,
    exclude_targets: &[&str],
) -> AuthorResult<LoraAdapter> {
    let name = name.into();
    let err = |detail: String| AuthorError::InvalidOp {
        op: format!("load_checkpoint_lora({name})"),
        detail,
    };
    if !strength.is_finite() {
        return Err(err(format!("non-finite strength {strength}")));
    }
    let comp = ck
        .component(component)
        .map_err(|e| err(format!("missing `{component}` component: {e}")))?;
    let raw_cfg: JsonValue = serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
        .unwrap_or_else(|_| JsonValue::Object(Default::default()));
    let cfg_section = raw_cfg
        .get(component)
        .filter(|v| v.is_object())
        .unwrap_or(&raw_cfg);
    let config_r = match cfg_section.get("r").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| err(format!("invalid config `r`: {v}")))?,
        ),
    };
    let config_alpha = match cfg_section.get("lora_alpha").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite())
                .ok_or_else(|| err(format!("invalid config `lora_alpha`: {v}")))?,
        ),
    };

    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        dora_magnitude: Option<Vec<f32>>,
        format: LoraFormat,
    }
    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    let mut adapter_format = LoraFormat::StandardLora;

    for t in &comp.tensors {
        let Some(parsed) = parse_lora_key(&t.key) else {
            continue;
        };
        if exclude_targets.contains(&parsed.target_module.as_str()) {
            continue;
        }
        let raw = ck
            .read(component, &t.key)
            .map_err(|e| err(format!("read {:?}: {e}", t.key)))?;
        let (shape, vals) = decode_checkpoint_tensor_f32(&t.key, &t.dtype, &t.shape, &raw)?;
        adapter_format = parsed.format;
        let entry = partials.entry(parsed.target_module).or_insert(Partial {
            down: None,
            up: None,
            alpha: None,
            dora_magnitude: None,
            format: parsed.format,
        });
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            LoraTensorRole::DoraMagnitude => {
                entry.dora_magnitude = Some(vals);
                entry.format = LoraFormat::Dora;
                adapter_format = LoraFormat::Dora;
            }
            _ => {}
        }
    }
    if partials.is_empty() {
        return Err(err(format!("`{component}` has no LoRA factor pairs")));
    }
    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p
            .down
            .ok_or_else(|| err(format!("site {target:?} missing lora_A")))?;
        let (up_shape, up) =
            p.up.ok_or_else(|| err(format!("site {target:?} missing lora_B")))?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(err(format!(
                "site {target:?} invalid shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_f, out_f) = (down_shape[0], down_shape[1], up_shape[0]);
        if let Some(exp_r) = config_r
            && rank != exp_r
        {
            return Err(err(format!(
                "site {target:?} rank {rank} != config r={exp_r}"
            )));
        }
        let alpha = p.alpha.or(config_alpha).unwrap_or(rank as f32);
        layers.push(LoraLayerDelta::new(
            target,
            in_f,
            out_f,
            rank,
            alpha,
            down,
            up,
            p.dora_magnitude,
            p.format,
        )?);
    }
    Ok(LoraAdapter::from_layers(
        name,
        adapter_format,
        strength,
        layers,
    ))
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
    kron: Option<JsonValue>,
}

#[derive(Debug, Deserialize)]
struct ComposedAdapterRef {
    #[serde(rename = "ref", default)]
    reference: String,
    #[serde(default)]
    scale: f64,
    #[serde(default)]
    component: String,
    #[serde(default)]
    pdd: bool,
}

/// One grafted adapter decoded from a composed TensorFS view (`model_adapters.json`).
#[derive(Debug, Clone)]
pub struct LoadedComposedAdapter {
    pub name: String,
    pub is_pdd: bool,
    pub adapter: LoraAdapter,
}

/// Load all grafted LoRA/DoRA adapters from `component/model_adapters.json` in a composed TensorFS
/// checkpoint. When `has_pdd_markers` is true, identifies the PDD adapter (excluding `proj_out`).
pub fn load_composed_checkpoint_loras(
    ck: &Checkpoint,
    component: &str,
    has_pdd_markers: bool,
) -> AuthorResult<Vec<LoadedComposedAdapter>> {
    let err = |detail: String| AuthorError::InvalidOp {
        op: format!("load_composed_checkpoint_loras({component})"),
        detail,
    };
    let comp = ck
        .component(component)
        .map_err(|e| err(format!("missing `{component}`: {e}")))?;
    let graph_bytes = ck
        .asset(component, COMPOSED_ADAPTER_GRAPH_ASSET)
        .map_err(|e| {
            err(format!(
                "missing `{component}/{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}"
            ))
        })?;
    let graph: ComposedAdapterGraph = serde_json::from_slice(&graph_bytes)
        .map_err(|e| err(format!("invalid `{COMPOSED_ADAPTER_GRAPH_ASSET}`: {e}")))?;

    let mut layers_by_alias: BTreeMap<String, Vec<&ComposedAdapterLayer>> = BTreeMap::new();
    for layer in &graph.layers {
        if layer.component != component {
            continue;
        }
        if layer.kron.is_some() {
            return Err(err(format!(
                "composed layer {:?} ({}) uses unsupported LoKr",
                layer.target, layer.adapter
            )));
        }
        layers_by_alias
            .entry(layer.adapter.clone())
            .or_default()
            .push(layer);
    }

    let tensor_meta: BTreeMap<&str, &CozyTensor> =
        comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();
    let read_f32 = |key: &str| -> AuthorResult<(Vec<usize>, Vec<f32>)> {
        let t = tensor_meta
            .get(key)
            .ok_or_else(|| err(format!("missing grafted tensor {key:?}")))?;
        let raw = ck
            .read(component, key)
            .map_err(|e| err(format!("read {key:?}: {e}")))?;
        decode_checkpoint_tensor_f32(key, &t.dtype, &t.shape, &raw)
    };

    let mut ordered: Vec<(String, String, bool, f32)> = Vec::new();
    for (idx, ad) in graph.adapters.iter().enumerate() {
        if !ad.component.is_empty() && ad.component != component {
            continue;
        }
        let alias = format!("adapter_{idx}");
        if layers_by_alias.contains_key(&alias) {
            ordered.push((alias, ad.reference.clone(), ad.pdd, ad.scale as f32));
        }
    }
    for alias in layers_by_alias.keys() {
        if !ordered.iter().any(|(a, _, _, _)| a == alias) {
            let s = layers_by_alias[alias]
                .first()
                .map_or(1.0, |l| l.strength as f32);
            ordered.push((alias.clone(), alias.clone(), false, s));
        }
    }

    let mut pdd_alias = ordered
        .iter()
        .find(|(_, _, p, _)| *p)
        .map(|(a, _, _, _)| a.clone());
    if has_pdd_markers && pdd_alias.is_none() {
        let cands: Vec<&str> = ordered
            .iter()
            .filter(|(a, _, _, _)| {
                layers_by_alias
                    .get(a)
                    .is_some_and(|ls| !ls.iter().any(|l| l.target == "proj_out"))
            })
            .map(|(a, _, _, _)| a.as_str())
            .collect();
        if cands.len() == 1 {
            pdd_alias = Some(cands[0].to_owned());
        }
    }

    let mut out = Vec::with_capacity(ordered.len());
    for (alias, reference, _, fallback_s) in ordered {
        let is_pdd = pdd_alias.as_deref() == Some(alias.as_str());
        let Some(entries) = layers_by_alias.get(&alias) else {
            continue;
        };
        let strength = entries.first().map_or(fallback_s, |l| l.strength as f32);
        if !strength.is_finite() {
            return Err(err(format!(
                "composed adapter {alias:?} non-finite strength {strength}"
            )));
        }
        let mut deltas = Vec::with_capacity(entries.len());
        let mut fmt = LoraFormat::StandardLora;
        for entry in entries {
            if is_pdd && entry.target == "proj_out" {
                continue;
            }
            let (a_s, a_v) = read_f32(&format!("{}.lora_A.{alias}.weight", entry.target))?;
            let (b_s, b_v) = read_f32(&format!("{}.lora_B.{alias}.weight", entry.target))?;
            if a_s.len() != 2
                || b_s.len() != 2
                || b_s[1] != a_s[0]
                || (entry.rank > 0 && entry.rank != a_s[0])
            {
                return Err(err(format!(
                    "composed {:?} ({alias}): invalid A={a_s:?} B={b_s:?} r={}",
                    entry.target, entry.rank
                )));
            }
            let dora = if entry.dora {
                fmt = LoraFormat::Dora;
                Some(
                    read_f32(&format!(
                        "{}.lora_magnitude_vector.{alias}.weight",
                        entry.target
                    ))?
                    .1,
                )
            } else {
                None
            };
            let l_fmt = if dora.is_some() {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            deltas.push(LoraLayerDelta::new(
                entry.target.clone(),
                a_s[1],
                b_s[0],
                a_s[0],
                entry.alpha as f32,
                a_v,
                b_v,
                dora,
                l_fmt,
            )?);
        }
        let name = if reference.is_empty() {
            format!("composed:{alias}")
        } else {
            format!("composed:{alias}:{reference}")
        };
        out.push(LoadedComposedAdapter {
            name: name.clone(),
            is_pdd,
            adapter: LoraAdapter::from_layers(name, fmt, strength, deltas),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(q.set_adapters(dora).is_err());

        // Native INT8 ConvRot (`cols % 256 == 0`) accepts stacked LoRA + DoRA row magnitudes.
        let layout = WeightEncoding::Int8.quant_layout(&[2, 256]).unwrap();
        let mut q_bytes = vec![0u8; layout.bytes as usize];
        let s_off = layout.parts()[1].offset as usize;
        q_bytes[0] = 64;
        q_bytes[256] = 32;
        q_bytes[s_off..s_off + 4].copy_from_slice(&0.5_f32.to_le_bytes());
        q_bytes[s_off + 4..s_off + 8].copy_from_slice(&0.25_f32.to_le_bytes());
        let q256 = CheckpointWeightStore::new();
        q256.insert_bytes(
            "model",
            "proj.weight",
            [2, 256],
            WeightEncoding::Int8,
            q_bytes.clone(),
        )
        .unwrap();
        let q_layer = LoraLayerDelta::new(
            "proj",
            256,
            2,
            1,
            1.0,
            vec![0.1_f32; 256],
            vec![1.0, -0.5],
            Some(vec![2.0, 1.5]),
            LoraFormat::Dora,
        )
        .unwrap();
        let q_dora = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "q_dora",
            LoraFormat::Dora,
            1.0,
            vec![q_layer],
        )));
        q256.set_adapters(q_dora).unwrap();
        let baked_q = q256.load_weight_bytes("model", "proj.weight").unwrap();
        assert_eq!(baked_q.len(), q_bytes.len());
        assert_ne!(baked_q, q_bytes);
    }
}
