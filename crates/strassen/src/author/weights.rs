//! Host-owned TensorFS checkpoint weight store, pre-Ready stacked LoRA/DoRA overlays,
//! per-step dim-0 weight slices, companion quantization scale preservation, and graph manifest
//! derivation (`strassen::author::weights`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Component as PathComponent, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use cozytensors::sha256::Sha256;
use serde::Deserialize;
use tensorfs::format::{
    Body, Dtype as CozyDtype, Location, Metadata, Part, Tensor as CozyTensor, Value as CozyValue,
};
use tensorfs::store::Checkpoint;
use tensorfs::ExecLayout;

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver, WeightSlot};
use crate::author::pipeline::{decode_f32_slice, encode_f32_into, encode_f32_slice};
use crate::exec::adapter_cache::{
    BakedWeightCache, BakedWeightKey, NVFP4_BLOCK, WeightAdapters, bake_fp8_rowwise_weight_bytes,
    bake_int8_convrot_weight_bytes, bake_nvfp4_weight_bytes, compute_adapter_stack_digest,
    next_source_instance_id,
};
use crate::exec::cuda_backend::{WeightByteSource, WeightSpan};
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, OpGraph, OpKind, OpNode, TensorDesc, WeightEncoding, WeightRef};
use crate::kernels::QuantLane;
use crate::models::BlockGroupKind;
use crate::raw_weights::{canonical_component_tensor_key, strip_base_layer_alias_key};
use crate::shape::DimVec;
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::adapter::{LoraSet, f16_bits_to_f32, f32_to_f16_bits};
use crate::manifest::{BlockGroupManifest, ExpectedWeight, WeightManifest};

const INT8_ROTATION: u64 = 256;
const CONVERSION_POLICY_NONE: u8 = 0;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Logical weight key mapper mapping a raw checkpoint tensor key to an optional logical alias
/// (e.g. HuggingFace LLM keys -> canonical GGUF logical names).
pub type WeightKeyMapFn = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Weight key filter predicate controlling which checkpoint tensors are mounted into a slot
/// (e.g. excluding LM head weights for headless text-encoder mounts).
pub type WeightKeyFilterFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;

const WEIGHT_LEAF_SUFFIXES: &[&str] = &[
    ".weight.scale_2",
    ".weight.scale",
    ".weight",
    ".bias",
    ".scale_2",
    ".scale",
];

fn split_weight_suffix(key: &str) -> (&str, &str) {
    for &suffix in WEIGHT_LEAF_SUFFIXES {
        if let Some(stem) = key.strip_suffix(suffix) {
            return (stem, suffix);
        }
    }
    (key, "")
}

fn strip_hf_llm_prefixes(mut stem: &str) -> (&str, bool) {
    let mut stripped = false;
    loop {
        if let Some(rest) = stem
            .strip_prefix("text_encoder.")
            .or_else(|| stem.strip_prefix("language_model."))
            .or_else(|| stem.strip_prefix("model."))
        {
            stem = rest;
            stripped = true;
        } else {
            break;
        }
    }
    (stem, stripped)
}

/// Split a model tensor name into its unprefixed stem and original precision/weight suffix.
pub fn hf_llm_key_parts(raw: &str) -> (&str, &str) {
    let (stem, suffix) = split_weight_suffix(raw);
    (strip_hf_llm_prefixes(stem).0, suffix)
}

/// Map conventional Hugging Face text backbone and expert names to GGUF names.
/// Architecture-specific extensions can split keys with hf_llm_key_parts and delegate shared keys here.
pub fn hf_llm_to_gguf_key(raw: &str) -> Option<String> {
    let (stem, suffix) = split_weight_suffix(raw);
    let (core, stripped) = strip_hf_llm_prefixes(stem);
    let mapped_stem = match core {
        "embed_tokens" => "token_embd".to_owned(),
        "norm" => "output_norm".to_owned(),
        "lm_head" => "output".to_owned(),
        _ => {
            if let Some(after_layers) = core.strip_prefix("layers.") {
                let (layer_idx, sub) = after_layers.split_once('.')?;
                if layer_idx.is_empty() || !layer_idx.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let mapped_sub = match sub {
                    "input_layernorm" => "attn_norm",
                    "self_attn.q_proj" => "attn_q",
                    "self_attn.k_proj" => "attn_k",
                    "self_attn.v_proj" => "attn_v",
                    "self_attn.qkv_proj" => "attn_qkv",
                    "self_attn.q_norm" => "attn_q_norm",
                    "self_attn.k_norm" => "attn_k_norm",
                    "self_attn.o_proj" => "attn_output",
                    "post_attention_layernorm" => "ffn_norm",
                    "mlp.gate_proj" => "ffn_gate",
                    "mlp.up_proj" => "ffn_up",
                    "mlp.down_proj" => "ffn_down",
                    "mlp.gate_up_proj" => "ffn_gate_up",
                    // MoE & shared expert projections
                    "mlp.gate" => "ffn_gate_inp",
                    "mlp.experts.gate_proj" => "ffn_gate_exps",
                    "mlp.experts.up_proj" => "ffn_up_exps",
                    "mlp.experts.down_proj" => "ffn_down_exps",
                    "mlp.shared_expert.gate_proj" => "ffn_gate_shexp",
                    "mlp.shared_expert.up_proj" => "ffn_up_shexp",
                    "mlp.shared_expert.down_proj" => "ffn_down_shexp",
                    "mlp.shared_expert_gate" => "ffn_gate_inp_shexp",
                    _ => return None,
                };
                format!("blk.{layer_idx}.{mapped_sub}")
            } else if stripped
                && (core.starts_with("blk.")
                    || matches!(
                        core,
                        "token_embd"
                            | "output_norm"
                            | "output"
                    ))
            {
                core.to_owned()
            } else {
                return None;
            }
        }
    };

    let mapped = format!("{mapped_stem}{suffix}");
    (mapped != raw).then_some(mapped)
}

/// Return `true` when `key` identifies an LM head tensor (`lm_head.*` or `output.*`, with optional
/// `text_encoder.` / `language_model.` / `model.` prefixes). Does NOT match `output_norm.*` or
/// `blk.{i}.attn_output.*`.
pub fn is_lm_head_key(key: &str) -> bool {
    let (stem, _) = split_weight_suffix(key);
    let (core, _) = strip_hf_llm_prefixes(stem);
    matches!(core, "lm_head" | "output")
}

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
/// Host-side dense dtype conversions are intentionally disallowed here (`review-5400-author` S15):
/// stored encodings and `Body::Encoded` quantized parts are preserved verbatim without CPU
/// re-encoding. Optional read-only logical key aliasing (`with_key_map` / `with_hf_llm_aliases`)
/// and key filtering (`with_key_filter` / `without_lm_head`) map foreign key schemas (such as
/// HuggingFace LLM checkpoints) onto canonical model logical names with zero byte duplication.
#[derive(Clone)]
pub struct CheckpointMount {
    pub slot: String,
    pub checkpoint: Arc<Checkpoint>,
    pub component: String,
    key_map: Option<WeightKeyMapFn>,
    key_filter: Option<WeightKeyFilterFn>,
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
            key_map: None,
            key_filter: None,
        }
    }

    /// Attach a read-only logical key alias mapper preserving all `Body::Encoded` quantized parts
    /// and companion `.scale` / `.scale_2` tensors.
    pub fn with_key_map<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> Option<String> + Send + Sync + 'static,
    {
        self.key_map = Some(match self.key_map.take() {
            Some(prev) => Arc::new(move |k| prev(k).or_else(|| f(k))),
            None => Arc::new(f),
        });
        self
    }

    /// Alias HuggingFace / TensorHub LLM tensor keys (`model.embed_tokens.weight`,
    /// `model.layers.{i}.*`, `model.norm.weight`, `lm_head.weight`, with optional
    /// `text_encoder.` / `language_model.` / `model.language_model.` prefixes) to canonical GGUF
    /// logical names while preserving `Body::Encoded` parts and `.scale` companions.
    pub fn with_hf_llm_aliases(self) -> Self {
        self.with_key_map(hf_llm_to_gguf_key)
    }

    /// Attach a key filter predicate; tensors failing the predicate on either raw or mapped key
    /// are omitted from the mounted slot.
    pub fn with_key_filter<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.key_filter = Some(match self.key_filter.take() {
            Some(prev) => Arc::new(move |k| prev(k) && f(k)),
            None => Arc::new(f),
        });
        self
    }

    /// Exclude all LM head weights (`lm_head.*`, `output.*`) from this mount to guarantee headless
    /// text-encoder execution cannot touch LM head weights.
    pub fn without_lm_head(self) -> Self {
        self.with_key_filter(|k| !is_lm_head_key(k))
    }
}

/// Mount options for local HuggingFace `.safetensors` directories and shard sets.
#[derive(Clone, Default)]
pub struct SafetensorsMountOptions {
    key_map: Option<WeightKeyMapFn>,
    key_filter: Option<WeightKeyFilterFn>,
}

impl SafetensorsMountOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_key_map<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> Option<String> + Send + Sync + 'static,
    {
        self.key_map = Some(match self.key_map.take() {
            Some(prev) => Arc::new(move |k| prev(k).or_else(|| f(k))),
            None => Arc::new(f),
        });
        self
    }

    pub fn with_hf_llm_aliases(self) -> Self {
        self.with_key_map(hf_llm_to_gguf_key)
    }

    pub fn with_key_filter<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.key_filter = Some(match self.key_filter.take() {
            Some(prev) => Arc::new(move |k| prev(k) && f(k)),
            None => Arc::new(f),
        });
        self
    }

    pub fn without_lm_head(self) -> Self {
        self.with_key_filter(|k| !is_lm_head_key(k))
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
        digest_64_from_256(compute_adapter_stack_digest([(
            "",
            self.slot.as_deref(),
            self.loras.as_ref(),
        )]))
    }
}

#[inline]
fn digest_64_from_256(d: [u8; 32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for chunk in d.as_chunks::<8>().0 {
        h ^= u64::from_le_bytes(*chunk);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    avalanche64(h)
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
        return bake_int8_convrot_weight_bytes(loras, module_key, base_bytes, out_f, in_f)
            .map_err(AuthorError::Exec);
    }
    if encoding == WeightEncoding::Fp8 {
        if !is_lora_bakeable_encoding(encoding, Some(&[out_f, in_f]), base_bytes.len() as u64) {
            return Err(AuthorError::InvalidOp {
                op: format!("adapter_overlay({module_key})"),
                detail: format!(
                    "fp8.rowwise LoRA overlay requires non-zero shape and canonical packed byte length (got [{out_f}, {in_f}], {} B)",
                    base_bytes.len()
                ),
            });
        }
        return bake_fp8_rowwise_weight_bytes(loras, module_key, base_bytes, out_f, in_f)
            .map_err(AuthorError::Exec);
    }
    if encoding == WeightEncoding::NvFp4 {
        if !is_lora_bakeable_encoding(encoding, Some(&[out_f, in_f]), base_bytes.len() as u64) {
            return Err(AuthorError::InvalidOp {
                op: format!("adapter_overlay({module_key})"),
                detail: format!(
                    "nvfp4 LoRA overlay requires in_features % {NVFP4_BLOCK} == 0 and canonical packed byte length (got [{out_f}, {in_f}], {} B)",
                    base_bytes.len()
                ),
            });
        }
        return bake_nvfp4_weight_bytes(loras, module_key, base_bytes, out_f, in_f)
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
    let Some(&[n, k]) = shape else {
        return false;
    };
    if n == 0 || k == 0 {
        return false;
    }
    match encoding {
        WeightEncoding::Int8 => {
            k.is_multiple_of(INT8_ROTATION as usize)
                && WeightEncoding::Int8
                    .quant_layout(&[n, k])
                    .is_some_and(|layout| layout.bytes == bytes)
        }
        WeightEncoding::Fp8 => WeightEncoding::Fp8
            .quant_layout(&[n, k])
            .is_some_and(|layout| layout.bytes == bytes),
        WeightEncoding::NvFp4 => {
            k.is_multiple_of(NVFP4_BLOCK)
                && WeightEncoding::NvFp4
                    .quant_layout(&[n, k])
                    .is_some_and(|layout| layout.bytes == bytes)
        }
        _ => false,
    }
}

/// Filter `adapters` down to an optional `ops.slot_with(role, &set)` subset (`A11`).
///
/// Matches BOTH overlay registration names (e.g. `push_adapter("a", ...)`) AND individual
/// [`crate::adapter::LoraAdapter::name`] entries inside a combined [`LoraSet`].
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
    Inline(Arc<Vec<u8>>),
    RawLocation {
        checkpoint: Arc<Checkpoint>,
        location: Location,
    },
    PackedEncoded {
        checkpoint: Arc<Checkpoint>,
        parts: Vec<PackedPartPlan>,
        total_bytes: usize,
    },
    FileSlice {
        path: Arc<PathBuf>,
        file: Arc<File>,
        offset: u64,
        length: usize,
    },
    /// Lazy dense-float (`F32`/`F16`/`Bf16`) cast view over an underlying source, converting
    /// bytes only when the weight is actually loaded (`0 B` host RAM / disk I/O at mount).
    CastDense {
        inner: Box<EntrySource>,
        src_encoding: WeightEncoding,
        dst_encoding: WeightEncoding,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PhysicalWeightKey {
    Inline(usize),
    RawLocation(usize, u64, u64, u64),
    PackedEncoded(usize, u64, u64, u64, usize),
    FileSlice(usize, u64, usize),
}

impl EntrySource {
    fn physical_key(&self) -> PhysicalWeightKey {
        match self {
            Self::Inline(b) => PhysicalWeightKey::Inline(Arc::as_ptr(b) as usize),
            Self::RawLocation {
                checkpoint,
                location,
            } => PhysicalWeightKey::RawLocation(
                Arc::as_ptr(checkpoint) as usize,
                location.chunk,
                location.offset,
                location.length,
            ),
            Self::PackedEncoded {
                checkpoint,
                parts,
                total_bytes,
            } => {
                let first = parts.first().map(|p| p.location).unwrap_or_default();
                PhysicalWeightKey::PackedEncoded(
                    Arc::as_ptr(checkpoint) as usize,
                    first.chunk,
                    first.offset,
                    first.length,
                    *total_bytes,
                )
            }
            Self::FileSlice {
                file,
                offset,
                length,
                ..
            } => PhysicalWeightKey::FileSlice(Arc::as_ptr(file) as usize, *offset, *length),
            Self::CastDense { inner, .. } => inner.physical_key(),
        }
    }
}

#[derive(Clone)]
struct WeightEntry {
    meta: WeightMeta,
    source: EntrySource,
    encoded_meta: Option<EncodedWeightMeta>,
}

struct StoreState {
    slots: BTreeSet<String>,
    slot_revisions: BTreeMap<String, u64>,
    slot_adapter_digests: BTreeMap<String, [u8; 32]>,
    entries: BTreeMap<(String, String), WeightEntry>,
    overrides: BTreeMap<(String, String), WeightEntry>,
    adapters: Vec<(String, AdapterOverlay)>,
    adapter_digest_256: [u8; 32],
    baked_cache: Arc<BakedWeightCache>,
}

const SLOT_ADAPTER_DIGEST_SEEDS: [u64; 4] = [
    0xcbf2_9ce4_8422_2325,
    0x8422_2325_cbf2_9ce4,
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
];

fn mix_u64_4(state: &mut [u64; 4], v: u64) {
    const PRIMES: [u64; 4] = [
        0x0000_0100_0000_01b3,
        0x0000_0100_0000_01c9,
        0x0000_0100_0000_01df,
        0x0000_0100_0000_01f3,
    ];
    for (lane, slot) in state.iter_mut().enumerate() {
        *slot ^= v.wrapping_add((lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        *slot = slot
            .wrapping_mul(PRIMES[lane])
            .rotate_left(11 + (lane as u32) * 5);
    }
}

fn mix_str_4(state: &mut [u64; 4], s: &str) {
    mix_u64_4(state, s.len() as u64);
    let (chunks, rem) = s.as_bytes().as_chunks::<8>();
    for c in chunks {
        mix_u64_4(state, u64::from_le_bytes(*c));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        mix_u64_4(state, u64::from_le_bytes(tail));
    }
}

fn mix_f32_4(state: &mut [u64; 4], v: f32) {
    mix_u64_4(state, u64::from(if v == 0.0 { 0u32 } else { v.to_bits() }));
}

fn mix_f32s_4(state: &mut [u64; 4], vals: &[f32]) {
    mix_u64_4(state, vals.len() as u64);
    let (pairs, rem) = vals.as_chunks::<2>();
    for p in pairs {
        let lo = if p[0] == 0.0 { 0u32 } else { p[0].to_bits() };
        let hi = if p[1] == 0.0 { 0u32 } else { p[1].to_bits() };
        mix_u64_4(state, u64::from(lo) | (u64::from(hi) << 32));
    }
    if let Some(&last) = rem.first() {
        mix_f32_4(state, last);
    }
}

fn finalize_digest_256(state: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, lane) in state.into_iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&avalanche64(lane).to_le_bytes());
    }
    out
}

fn lora_format_tag(fmt: crate::adapter::LoraFormat) -> u64 {
    match fmt {
        crate::adapter::LoraFormat::StandardLora => 1,
        crate::adapter::LoraFormat::DiffusersLora => 2,
        crate::adapter::LoraFormat::LycorisLoha => 3,
        crate::adapter::LoraFormat::LycorisLokr => 4,
        crate::adapter::LoraFormat::Dora => 5,
    }
}

impl StoreState {
    fn bump_slot_revision(&mut self, slot: &str) {
        let rev = self.slot_revisions.entry(slot.to_owned()).or_insert(0);
        *rev = rev.saturating_add(1);
    }

    fn recompute_slot_adapter_digests(&mut self) {
        self.slot_adapter_digests.clear();
        if self.adapters.is_empty() {
            return;
        }
        let mut keys: BTreeSet<(&str, &str)> = BTreeSet::new();
        for (slot, key) in self.entries.keys().chain(self.overrides.keys()) {
            keys.insert((slot.as_str(), key.as_str()));
        }

        // Collect unique delta hash jobs and evaluate their independent 256-bit payloads in
        // parallel across up to 8 threads, then fold into `slot_states` in exact sorted order.
        let mut unique_jobs: Vec<((usize, String, String), crate::adapter::LoraDelta<'_>)> =
            Vec::new();
        let mut seen_jobs: HashMap<(usize, String, String), usize> = HashMap::new();
        for (slot, key) in &keys {
            let Some(mk) = key.strip_suffix(".weight") else {
                continue;
            };
            for (ov_idx, (_, ov)) in self.adapters.iter().enumerate() {
                if ov.is_empty() || !ov.applies_to_slot(slot) {
                    continue;
                }
                for d in ov.loras.deltas_for(mk) {
                    let ck = (ov_idx, d.adapter_name.to_owned(), d.target_module.to_owned());
                    if !seen_jobs.contains_key(&ck) {
                        seen_jobs.insert(ck.clone(), unique_jobs.len());
                        unique_jobs.push((ck, d));
                    }
                }
            }
        }
        let hash_delta = |d: &crate::adapter::LoraDelta<'_>| -> [u8; 32] {
            let mut ds = SLOT_ADAPTER_DIGEST_SEEDS;
            mix_str_4(&mut ds, d.adapter_name);
            mix_str_4(&mut ds, d.target_module);
            mix_u64_4(&mut ds, d.in_features as u64);
            mix_u64_4(&mut ds, d.out_features as u64);
            mix_u64_4(&mut ds, d.rank as u64);
            mix_f32_4(&mut ds, d.lora_scale);
            mix_f32_4(&mut ds, d.strength);
            mix_f32_4(&mut ds, d.effective_scale);
            mix_u64_4(&mut ds, lora_format_tag(d.format));
            mix_f32s_4(&mut ds, d.down);
            mix_f32s_4(&mut ds, d.up);
            match d.dora_magnitude {
                Some(mag) => {
                    mix_u64_4(&mut ds, 1);
                    mix_f32s_4(&mut ds, mag);
                }
                None => mix_u64_4(&mut ds, 0),
            }
            finalize_digest_256(ds)
        };
        let mut delta_hashes: HashMap<(usize, String, String), [u8; 32]> =
            HashMap::with_capacity(unique_jobs.len());
        if unique_jobs.len() >= 16 {
            let workers = unique_jobs.len().min(8);
            let chunk_len = unique_jobs.len().div_ceil(workers);
            let computed: Vec<((usize, String, String), [u8; 32])> = std::thread::scope(|scope| {
                let handles: Vec<_> = unique_jobs
                    .chunks(chunk_len)
                    .map(|sub| {
                        scope.spawn(move || {
                            sub.iter()
                                .map(|(ck, d)| (ck.clone(), hash_delta(d)))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(unique_jobs.len());
                for h in handles {
                    out.extend(h.join().expect("slot adapter digest worker panicked"));
                }
                out
            });
            delta_hashes.extend(computed);
        } else {
            for (ck, d) in &unique_jobs {
                delta_hashes.insert(ck.clone(), hash_delta(d));
            }
        }

        let mut slot_states: BTreeMap<String, [u64; 4]> = BTreeMap::new();
        for (slot, key) in keys {
            let Some(mk) = key.strip_suffix(".weight") else {
                continue;
            };
            for (ov_idx, (ov_name, ov)) in self.adapters.iter().enumerate() {
                if ov.is_empty() || !ov.applies_to_slot(slot) {
                    continue;
                }
                let deltas = ov.loras.deltas_for(mk);
                if deltas.is_empty() {
                    continue;
                }
                let state = slot_states
                    .entry(slot.to_owned())
                    .or_insert(SLOT_ADAPTER_DIGEST_SEEDS);
                mix_u64_4(state, ov_idx as u64);
                mix_str_4(state, ov_name);
                mix_str_4(state, ov.slot.as_deref().unwrap_or("*"));
                mix_str_4(state, key);
                mix_u64_4(state, deltas.len() as u64);
                for d in &deltas {
                    let cache_key = (
                        ov_idx,
                        d.adapter_name.to_owned(),
                        d.target_module.to_owned(),
                    );
                    let payload = delta_hashes[&cache_key];
                    for chunk in payload.as_chunks::<8>().0 {
                        mix_u64_4(state, u64::from_le_bytes(*chunk));
                    }
                }
            }
        }

        for (slot, state) in slot_states {
            self.slot_adapter_digests
                .insert(slot, finalize_digest_256(state));
        }
    }
}

impl Default for StoreState {
    fn default() -> Self {
        Self {
            slots: BTreeSet::new(),
            slot_revisions: BTreeMap::new(),
            slot_adapter_digests: BTreeMap::new(),
            entries: BTreeMap::new(),
            overrides: BTreeMap::new(),
            adapters: Vec::new(),
            adapter_digest_256: [0u8; 32],
            baked_cache: Arc::new(BakedWeightCache::default()),
        }
    }
}

impl StoreState {
    fn get(&self, slot: &str, key: &str) -> Option<&WeightEntry> {
        let k = (slot.to_owned(), key.to_owned());
        self.overrides.get(&k).or_else(|| self.entries.get(&k))
    }
}

fn stack_digest(stack: &[(String, AdapterOverlay)]) -> u64 {
    digest_64_from_256(stack_digest_256(stack))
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
        if matches!(entry.meta.encoding, WeightEncoding::Fp8 | WeightEncoding::NvFp4)
            && deltas.iter().any(|d| d.dora_magnitude.is_some())
        {
            return Err(AuthorError::Exec(ExecError::Unsupported {
                context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                detail: format!(
                    "DoRA baking for '{slot}:{key}' ({}) is unsupported",
                    entry.meta.encoding,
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

fn dense_float_elem_bytes(enc: WeightEncoding) -> Option<u64> {
    match enc {
        WeightEncoding::F32 => Some(4),
        WeightEncoding::F16 | WeightEncoding::Bf16 => Some(2),
        _ => None,
    }
}

fn cast_dense_float_bytes(
    raw: Vec<u8>,
    src_encoding: WeightEncoding,
    dst_encoding: WeightEncoding,
    ctx: &str,
) -> Result<Vec<u8>, ExecError> {
    if src_encoding == dst_encoding {
        return Ok(raw);
    }
    let src_eb = dense_float_elem_bytes(src_encoding).ok_or_else(|| ExecError::Unsupported {
        context: ctx.to_owned(),
        detail: format!("cannot lazy-cast non-dense source encoding {src_encoding}"),
    })? as usize;
    let dst_eb = dense_float_elem_bytes(dst_encoding).ok_or_else(|| ExecError::Unsupported {
        context: ctx.to_owned(),
        detail: format!("cannot lazy-cast to non-dense target encoding {dst_encoding}"),
    })? as usize;
    if !raw.len().is_multiple_of(src_eb) {
        return Err(ExecError::ByteLengthMismatch {
            context: ctx.to_owned(),
            expected: raw.len() - (raw.len() % src_eb),
            actual: raw.len(),
        });
    }
    let count = raw.len() / src_eb;
    let mut out = Vec::with_capacity(count * dst_eb);
    match (src_encoding, dst_encoding) {
        (WeightEncoding::F32, WeightEncoding::F16) => {
            for &b in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&f32_to_f16_bits(f32::from_le_bytes(b)).to_le_bytes());
            }
        }
        (WeightEncoding::F32, WeightEncoding::Bf16) => {
            for &b in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&f32_to_bf16_bits(f32::from_le_bytes(b)).to_le_bytes());
            }
        }
        (WeightEncoding::F16, WeightEncoding::Bf16) => {
            for &b in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes(b));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
        }
        (WeightEncoding::Bf16, WeightEncoding::F16) => {
            for &b in raw.as_chunks::<2>().0 {
                let f = bf16_bits_to_f32(u16::from_le_bytes(b));
                out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
            }
        }
        (WeightEncoding::F16, WeightEncoding::F32) => {
            for &b in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&f16_bits_to_f32(u16::from_le_bytes(b)).to_le_bytes());
            }
        }
        (WeightEncoding::Bf16, WeightEncoding::F32) => {
            for &b in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&bf16_bits_to_f32(u16::from_le_bytes(b)).to_le_bytes());
            }
        }
        _ => unreachable!("checked src_encoding != dst_encoding and dense float encodings above"),
    }
    Ok(out)
}

fn load_raw_source(source: &EntrySource, ctx: &str) -> Result<Vec<u8>, ExecError> {
    match source {
        EntrySource::Inline(b) => Ok((**b).clone()),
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
        EntrySource::FileSlice {
            path,
            file,
            offset,
            length,
        } => {
            let mut buf = vec![0u8; *length];
            // Not by the file's position: other readers use the same handle.
            cozytensors::direct::read_file_exact_at(file, &mut buf, *offset).map_err(|e| ExecError::Backend {
                context: ctx.into(),
                detail: format!("read {length} B at offset {offset} from '{}': {e}", path.display()),
            })?;
            Ok(buf)
        }
        EntrySource::CastDense {
            inner,
            src_encoding,
            dst_encoding,
        } => {
            let raw = load_raw_source(inner, ctx)?;
            cast_dense_float_bytes(raw, *src_encoding, *dst_encoding, ctx)
        }
    }
}

fn load_raw_entry(entry: &WeightEntry, ctx: &str) -> Result<Vec<u8>, ExecError> {
    load_raw_source(&entry.source, ctx)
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
    /// Cached read-only chunk file handles `(checkpoint_sha256, chunk_idx) -> Arc<File>`
    /// verified once against `chunk.length` so single-span TensorFS tensors stream straight into
    /// the `PinnedDmaRing` without per-tensor `File::open` or intermediate `Vec<u8>`.
    chunk_file_cache: Mutex<BTreeMap<(String, usize), Arc<File>>>,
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
            chunk_file_cache: Mutex::new(BTreeMap::new()),
        }
    }

    fn open_checkpoint_spans(
        &self,
        checkpoint: &Checkpoint,
        loc: &Location,
    ) -> Option<Vec<WeightSpan>> {
        if loc.length == 0 {
            return None;
        }
        let spans = checkpoint.header().spans(loc);
        if spans.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(spans.len());
        for span in spans {
            let len_usize = usize::try_from(span.length).ok()?;
            let file = self.chunk_file(checkpoint, span.chunk, false).ok()?;
            out.push(WeightSpan::FileSlice {
                file,
                offset: span.start,
                length: len_usize,
            });
        }
        Some(out)
    }

    /// `fetch` downloads a file that isn't here yet.
    fn chunk_file(&self, checkpoint: &Checkpoint, chunk: usize, fetch: bool) -> std::io::Result<Arc<File>> {
        let cache = || self.chunk_file_cache.lock().unwrap_or_else(|e| e.into_inner());
        let cache_key = (checkpoint.id().sha256.clone(), chunk);
        if let Some(file) = cache().get(&cache_key) {
            return Ok(Arc::clone(file));
        }
        let path = checkpoint.chunk_path(chunk);
        let named = |e: std::io::Error| std::io::Error::new(e.kind(), format!("'{}': {e}", path.display()));
        let file = match File::open(&path) {
            Err(e) if fetch && e.kind() == std::io::ErrorKind::NotFound => checkpoint.chunk(chunk).map_err(std::io::Error::other)?,
            file => file.map_err(named)?,
        };
        let length = file.metadata().map_err(named)?.len();
        if checkpoint.header().chunks.get(chunk).is_some_and(|c| c.length != length) {
            return Err(named(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("has {length} bytes"))));
        }
        Ok(Arc::clone(cache().entry(cache_key).or_insert_with(|| Arc::new(file))))
    }

    /// What tells these weights apart from any others, also after they were loaded again: the checkpoints they're in, where, and the
    /// adapters on them. `None` if some come from elsewhere.
    pub(crate) fn content(&self) -> Option<[u8; 32]> {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.overrides.is_empty() {
            return None;
        }
        let mut hash = Sha256::new();
        let mut say = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        say(&state.adapter_digest_256);
        for ((slot, key), entry) in &state.entries {
            let (cast, source) = match &entry.source {
                EntrySource::CastDense { inner, src_encoding, dst_encoding } => (format!("{src_encoding:?} {dst_encoding:?}"), &**inner),
                source => (String::new(), source),
            };
            let (checkpoint, places) = match source {
                EntrySource::RawLocation { checkpoint, location } => (checkpoint, vec![location]),
                EntrySource::PackedEncoded { checkpoint, parts, .. } => (checkpoint, parts.iter().map(|part| &part.location).collect()),
                EntrySource::Inline(_) | EntrySource::FileSlice { .. } | EntrySource::CastDense { .. } => return None,
            };
            say(slot.as_bytes());
            say(key.as_bytes());
            say(cast.as_bytes());
            say(checkpoint.id().sha256.as_bytes());
            for place in places {
                say([place.chunk, place.offset, place.length].map(u64::to_le_bytes).as_flattened());
            }
        }
        Some(hash.finish())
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

    /// Snapshot per-slot mutation revisions for slot-local plan invalidation (`AUDIT.md` #3).
    pub fn slot_revisions(&self) -> BTreeMap<String, u64> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .slot_revisions
            .clone()
    }

    /// Snapshot per-slot effective adapter digests for slot-scoped LoRA/turbo invalidation.
    /// Slots with no matching active adapter deltas are omitted.
    pub fn slot_adapter_digests(&self) -> BTreeMap<String, [u8; 32]> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .slot_adapter_digests
            .clone()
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
        if !mount.checkpoint.header().is_v2() {
            return Err(AuthorError::InvalidOp {
                op: "CheckpointWeightStore::mount".into(),
                detail: tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
            });
        }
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
            if let Some(ref filter) = mount.key_filter
                && !filter(&t.key)
            {
                continue;
            }
            let Some((entry, companions)) = build_checkpoint_entry(&mount.checkpoint, t)? else {
                continue;
            };
            let mut logical_keys = map_logical_keys(comp, &t.key);
            if let Some(ref mapper) = mount.key_map {
                let base_keys = logical_keys.clone();
                for k in &base_keys {
                    if let Some(mapped) = mapper(k)
                        && !logical_keys.contains(&mapped)
                    {
                        logical_keys.push(mapped);
                    }
                }
            }
            if let Some(ref filter) = mount.key_filter {
                logical_keys.retain(|k| filter(k));
                if logical_keys.is_empty() {
                    continue;
                }
            }
            for (idx, logical) in logical_keys.into_iter().enumerate() {
                for (suffix, c) in &companions {
                    prepared.push((format!("{logical}{suffix}"), c.clone(), false));
                }
                prepared.push((logical, entry.clone(), idx == 0));
            }
        }
        let (affects_adapters, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.slots.insert(mount.slot.clone());
            for (key, entry, overwrite) in prepared {
                let k = (mount.slot.clone(), key);
                if overwrite || !st.entries.contains_key(&k) {
                    st.entries.insert(k, entry);
                }
            }
            st.bump_slot_revision(&mount.slot);
            self.revision.fetch_add(1, Ordering::AcqRel);
            if !st.adapters.is_empty() {
                st.recompute_slot_adapter_digests();
            }
            let affects = st
                .adapters
                .iter()
                .any(|(_, ov)| !ov.is_empty() && ov.applies_to_slot(&mount.slot));
            (affects, Arc::clone(&st.baked_cache))
        };
        if affects_adapters {
            cache.invalidate_source(self.source_id);
        }
        Ok(self)
    }

    /// Convert each dense-float weight of `slot` that `should_convert` to `encoding`, by up to eight threads, and keep it: for
    /// weights that go to the card again and again. A slot that's rarely read takes [`Self::mount_cast_slot`], which converts at
    /// each load and keeps nothing.
    pub fn convert_slot(
        &self,
        slot: &str,
        encoding: WeightEncoding,
        should_convert: impl Fn(&str) -> bool,
    ) -> AuthorResult<&Self> {
        let held: Vec<(String, WeightEntry)> = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if !st.slots.contains(slot) {
                return Err(AuthorError::UnknownSlot { slot: slot.to_owned() });
            }
            let keys: BTreeSet<&String> = (st.entries.keys().chain(st.overrides.keys()))
                .filter(|(s, _)| s == slot)
                .map(|(_, key)| key)
                .collect();
            keys.into_iter()
                .filter_map(|key| Some((key.clone(), st.get(slot, key)?.clone())))
                .filter(|(key, entry)| {
                    let from = entry.meta.encoding;
                    from != encoding && dense_float_elem_bytes(from).is_some() && should_convert(key)
                })
                .collect()
        };
        let convert = |(key, entry): &(String, WeightEntry)| -> AuthorResult<Vec<u8>> {
            let (source, from) = match &entry.source {
                EntrySource::CastDense { inner, src_encoding, .. } => (inner.as_ref(), *src_encoding),
                source => (source, entry.meta.encoding),
            };
            Ok(cast_dense_float_bytes(load_raw_source(source, key)?, from, encoding, key)?)
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(held.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let converted = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        std::iter::from_fn(|| held.get(next.fetch_add(1, Ordering::Relaxed)))
                            .map(|weight| Ok((weight, convert(weight)?)))
                            .collect::<AuthorResult<Vec<_>>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
                .collect::<AuthorResult<Vec<_>>>()
        })?;
        for ((key, entry), bytes) in converted.into_iter().flatten() {
            let meta = WeightMeta { bytes: bytes.len() as u64, encoding, shape: entry.meta.shape.clone() };
            self.insert_entry(slot.to_owned(), key.clone(), meta, bytes)?;
        }
        Ok(self)
    }

    /// Mount a lazy dense-float (`F32`/`F16`/`Bf16`) cast view of `src_slot` under `dst_slot`.
    ///
    /// For every tensor in `src_slot` where `should_cast(&key)` returns `true` and the weight is
    /// dense float with `encoding != dst_encoding`, the entry in `dst_slot` wraps the underlying
    /// source in a lazy `EntrySource::CastDense` (unwrapping any prior `CastDense` to avoid
    /// double rounding) so zero checkpoint bytes are read and zero host RAM is allocated until the
    /// weight is actually loaded. Non-matching or already-aligned entries are shared zero-copy.
    /// Supports both `dst_slot == src_slot` (in-place cast) and `dst_slot != src_slot` (zero-RAM
    /// fallback slots such as `"vae_bf16"`).
    pub fn mount_cast_slot(
        &self,
        dst_slot: impl Into<String>,
        src_slot: &str,
        dst_encoding: WeightEncoding,
        should_cast: impl Fn(&str) -> bool,
    ) -> AuthorResult<&Self> {
        let dst_eb = dense_float_elem_bytes(dst_encoding).ok_or_else(|| AuthorError::InvalidOp {
            op: "CheckpointWeightStore::mount_cast_slot".into(),
            detail: format!("unsupported dense target encoding {dst_encoding}"),
        })?;
        let dst_slot = dst_slot.into();
        let (affects_adapters, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            let mut keys: BTreeSet<String> = BTreeSet::new();
            for (s, k) in st.entries.keys().chain(st.overrides.keys()) {
                if s == src_slot {
                    keys.insert(k.clone());
                }
            }
            if keys.is_empty() && !st.slots.contains(src_slot) {
                return Err(AuthorError::UnknownSlot {
                    slot: src_slot.to_owned(),
                });
            }
            let mut prepared = Vec::with_capacity(keys.len());
            for key in keys {
                let Some(entry) = st.get(src_slot, &key).cloned() else {
                    continue;
                };
                let new_entry = if should_cast(&key)
                    && let Some(cur_eb) = dense_float_elem_bytes(entry.meta.encoding)
                {
                    let (raw_source, raw_encoding) = match entry.source {
                        EntrySource::CastDense {
                            inner,
                            src_encoding,
                            ..
                        } => (*inner, src_encoding),
                        other => (other, entry.meta.encoding),
                    };
                    let new_bytes = (entry.meta.bytes / cur_eb) * dst_eb;
                    let mut meta = entry.meta.clone();
                    meta.encoding = dst_encoding;
                    meta.bytes = new_bytes;
                    let source = if raw_encoding == dst_encoding {
                        raw_source
                    } else {
                        EntrySource::CastDense {
                            inner: Box::new(raw_source),
                            src_encoding: raw_encoding,
                            dst_encoding,
                        }
                    };
                    WeightEntry {
                        meta,
                        source,
                        encoded_meta: None,
                    }
                } else {
                    entry
                };
                prepared.push((key, new_entry));
            }
            st.slots.insert(dst_slot.clone());
            for (key, entry) in prepared {
                let k = (dst_slot.clone(), key);
                st.overrides.remove(&k);
                st.entries.insert(k, entry);
            }
            st.bump_slot_revision(&dst_slot);
            self.revision.fetch_add(1, Ordering::AcqRel);
            if !st.adapters.is_empty() {
                st.recompute_slot_adapter_digests();
            }
            let affects = st
                .adapters
                .iter()
                .any(|(_, ov)| !ov.is_empty() && ov.applies_to_slot(&dst_slot));
            (affects, Arc::clone(&st.baked_cache))
        };
        if affects_adapters {
            cache.invalidate_source(self.source_id);
        }
        Ok(self)
    }

    /// Mount a local HuggingFace `.safetensors` directory (`model.safetensors.index.json`,
    /// `model.safetensors`, or sorted `*.safetensors` shards) lazily into `slot`, reading ONLY
    /// shard headers at mount time and loading exact tensor byte slices on demand.
    pub fn mount_safetensors_dir(
        &self,
        slot: impl Into<String>,
        dir: impl AsRef<Path>,
        opts: SafetensorsMountOptions,
    ) -> AuthorResult<usize> {
        let dir = dir.as_ref();
        let shards = discover_safetensors_shards(dir)?;
        self.mount_safetensors_files(slot, shards, opts)
    }

    /// Mount an explicit list of local HuggingFace `.safetensors` shard files lazily into `slot`.
    pub fn mount_safetensors_files<I, P>(
        &self,
        slot: impl Into<String>,
        paths: I,
        opts: SafetensorsMountOptions,
    ) -> AuthorResult<usize>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let slot = slot.into();
        let mut seen_raw_keys = BTreeSet::new();
        let mut prepared = Vec::new();
        let mut mounted_tensors = 0usize;
        let mut shard_count = 0usize;

        for path_ref in paths {
            shard_count += 1;
            let path = Arc::new(path_ref.as_ref().to_path_buf());
            let shard_file = Arc::new(File::open(path.as_ref()).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "CheckpointWeightStore::mount_safetensors_files".into(),
                    detail: format!("open shard '{}': {e}", path.display()),
                }
            })?);
            let entries = parse_safetensors_file_headers(&path)?;
            for parsed in entries {
                if !seen_raw_keys.insert(parsed.key.clone()) {
                    return Err(AuthorError::InvalidOp {
                        op: "CheckpointWeightStore::mount_safetensors_files".into(),
                        detail: format!(
                            "duplicate safetensors key '{}' in shard '{}'",
                            parsed.key,
                            path.display()
                        ),
                    });
                }
                if let Some(ref filter) = opts.key_filter
                    && !filter(&parsed.key)
                {
                    continue;
                }
                let mut logical_keys = vec![parsed.key.clone()];
                if let Some(ref mapper) = opts.key_map
                    && let Some(mapped) = mapper(&parsed.key)
                    && !logical_keys.contains(&mapped)
                {
                    logical_keys.push(mapped);
                }
                if let Some(ref filter) = opts.key_filter {
                    logical_keys.retain(|k| filter(k));
                    if logical_keys.is_empty() {
                        continue;
                    }
                }
                let entry = WeightEntry {
                    meta: WeightMeta::new(parsed.length as u64, parsed.encoding)
                        .with_shape(parsed.shape),
                    source: EntrySource::FileSlice {
                        path: Arc::clone(&path),
                        file: Arc::clone(&shard_file),
                        offset: parsed.offset,
                        length: parsed.length,
                    },
                    encoded_meta: None,
                };
                mounted_tensors += 1;
                for (idx, logical) in logical_keys.into_iter().enumerate() {
                    prepared.push((logical, entry.clone(), idx == 0));
                }
            }
        }

        if shard_count == 0 {
            return Err(AuthorError::InvalidOp {
                op: "CheckpointWeightStore::mount_safetensors_files".into(),
                detail: "no safetensors shard files provided".into(),
            });
        }

        let (affects_adapters, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.slots.insert(slot.clone());
            for (key, entry, overwrite) in prepared {
                let k = (slot.clone(), key);
                if overwrite || !st.entries.contains_key(&k) {
                    st.entries.insert(k, entry);
                }
            }
            st.bump_slot_revision(&slot);
            self.revision.fetch_add(1, Ordering::AcqRel);
            if !st.adapters.is_empty() {
                st.recompute_slot_adapter_digests();
            }
            let affects = st
                .adapters
                .iter()
                .any(|(_, ov)| !ov.is_empty() && ov.applies_to_slot(&slot));
            (affects, Arc::clone(&st.baked_cache))
        };
        if affects_adapters {
            cache.invalidate_source(self.source_id);
        }
        Ok(mounted_tensors)
    }

    /// Return the total number of keys registered under `slot`.
    pub fn slot_key_count(&self, slot: &str) -> usize {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut keys = BTreeSet::new();
        for (s, k) in st.entries.keys().chain(st.overrides.keys()) {
            if s == slot {
                keys.insert(k.as_str());
            }
        }
        keys.len()
    }

    /// Return every unique key registered under `slot` (mounted entries and inline overrides).
    pub fn slot_keys(&self, slot: &str) -> Vec<String> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut keys = BTreeSet::new();
        for (s, k) in st.entries.keys().chain(st.overrides.keys()) {
            if s == slot {
                keys.insert(k.clone());
            }
        }
        keys.into_iter().collect()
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
        self.insert_entry(slot.into(), key.into(), meta, bytes)
    }

    fn insert_entry(&self, slot: String, key: String, meta: WeightMeta, bytes: Vec<u8>) -> AuthorResult<&Self> {
        let (affects_adapters, cache) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            st.slots.insert(slot.clone());
            st.overrides.insert(
                (slot.clone(), key.clone()),
                WeightEntry {
                    meta,
                    source: EntrySource::Inline(Arc::new(bytes)),
                    encoded_meta: None,
                },
            );
            st.bump_slot_revision(&slot);
            self.revision.fetch_add(1, Ordering::AcqRel);
            if !st.adapters.is_empty() {
                st.recompute_slot_adapter_digests();
            }
            let affects = st
                .adapters
                .iter()
                .any(|(_, ov)| !ov.is_empty() && ov.applies_to_slot(&slot));
            (affects, Arc::clone(&st.baked_cache))
        };
        if affects_adapters {
            cache.invalidate_source(self.source_id);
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
                st.bump_slot_revision(slot);
                self.revision.fetch_add(1, Ordering::AcqRel);
                if !st.adapters.is_empty() {
                    st.recompute_slot_adapter_digests();
                }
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
                    source: EntrySource::Inline(Arc::new(s.into_bytes())),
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
            st.bump_slot_revision(slot);
            self.revision.fetch_add(1, Ordering::AcqRel);
            if !st.adapters.is_empty() {
                st.recompute_slot_adapter_digests();
            }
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

    /// Read a dense float weight tensor from `slot:key` decoded into host `Vec<f32>`.
    pub fn read_f32(&self, slot: &str, key: &str) -> AuthorResult<Vec<f32>> {
        let meta = self.resolve(slot, key)?;
        let dt = match meta.encoding {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::Bf16 => DType::Bf16,
            WeightEncoding::F16 => DType::Fp16,
            other => {
                return Err(AuthorError::InvalidOp {
                    op: "CheckpointWeightStore::read_f32".into(),
                    detail: format!("non-dense '{slot}:{key}' ({other})"),
                });
            }
        };
        let bytes = self.load_weight_bytes(slot, key)?;
        decode_f32_slice(&bytes, dt)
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
        self.set_adapter_stack_with_dim0_slices(stack, None)
    }

    /// Atomically replace the entire named adapter stack together with optional dim-0 slice
    /// overrides on a companion weight slot (for example Fun-Acc PDD per-step heads).
    ///
    /// - `slot_slices = None` leaves all slot overrides untouched.
    /// - `slot_slices = Some((slot, key_prefix, Some(stacked)))` validates and replaces all
    ///   overrides on `slot` with `"{key_prefix}.{idx}.weight"` slices.
    /// - `slot_slices = Some((slot, _, None))` clears all overrides on `slot`.
    ///
    /// Validation of both the stacked tensor and every adapter overlay runs **before** any store
    /// mutation, revision bump, or cache invalidation. Weights are merged when they are next loaded.
    pub fn set_adapter_stack_with_dim0_slices(
        &self,
        stack: Vec<(String, AdapterOverlay)>,
        slot_slices: Option<(&str, &str, Option<&HostTensor>)>,
    ) -> AuthorResult<u64> {
        // 1. Validate and slice companion tensor BEFORE locking or mutating anything.
        let prepared_slices: Option<(&str, Option<Vec<(String, WeightEntry)>>)> = match slot_slices
        {
            None => None,
            Some((slot, _, None)) => Some((slot, None)),
            Some((slot, key_prefix, Some(stacked))) => {
                let steps = stacked
                    .dim0_len()
                    .filter(|&n| n > 0 && stacked.shape().len() >= 2)
                    .ok_or_else(|| AuthorError::InvalidShape {
                        op: "CheckpointWeightStore::set_adapter_stack_with_dim0_slices".into(),
                        detail: format!(
                            "expected rank >= 2 and dim0 > 0, got {:?}",
                            stacked.shape()
                        ),
                    })?;
                let enc = dtype_to_encoding(stacked.dtype())?;
                let mut prepared = Vec::with_capacity(steps);
                for idx in 0..steps {
                    let s = stacked.slice_dim0(idx)?;
                    prepared.push((
                        format!("{key_prefix}.{idx}.weight"),
                        WeightEntry {
                            meta: WeightMeta::new(s.byte_len() as u64, enc)
                                .with_shape(s.shape().to_vec()),
                            source: EntrySource::Inline(Arc::new(s.into_bytes())),
                            encoded_meta: None,
                        },
                    ));
                }
                Some((slot, Some(prepared)))
            }
        };

        // 2. Nothing below changes the store until every overlay is validated.
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let active: Vec<(String, AdapterOverlay)> =
            stack.into_iter().filter(|(_, ov)| !ov.is_empty()).collect();
        for (_, ov) in &active {
            validate_overlay(&st, ov)?;
        }
        if let Some((slot, prepared)) = prepared_slices {
            let had_overrides = st.overrides.keys().any(|(s, _)| s == slot);
            st.overrides.retain(|(s, _), _| s != slot);
            let changed = had_overrides || prepared.is_some();
            if let Some(prepared) = prepared {
                st.slots.insert(slot.to_owned());
                for (k, e) in prepared {
                    st.overrides.insert((slot.to_owned(), k), e);
                }
            } else if !st.entries.keys().any(|(s, _)| s == slot) {
                st.slots.remove(slot);
            }
            if changed {
                st.bump_slot_revision(slot);
                self.revision.fetch_add(1, Ordering::AcqRel);
            }
        }
        st.adapters = active;
        Ok(self.adapters_changed(&mut st))
    }

    /// Publishes `st.adapters` under a new epoch. Merged copies of the old set are dropped.
    fn adapters_changed(&self, st: &mut StoreState) -> u64 {
        let digest_256 = stack_digest_256(&st.adapters);
        let digest = digest_64_from_256(digest_256);
        self.lora_epoch.fetch_add(1, Ordering::AcqRel);
        st.adapter_digest_256 = digest_256;
        st.recompute_slot_adapter_digests();
        self.adapter_digest.store(digest, Ordering::Release);
        st.baked_cache.invalidate_source(self.source_id);
        digest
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
        Ok(self.adapters_changed(&mut st))
    }

    pub fn remove_adapter(&self, name: &str) -> (bool, u64) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let before = st.adapters.len();
        st.adapters.retain(|(n, _)| n != name);
        let removed = st.adapters.len() != before;
        (removed, self.adapters_changed(&mut st))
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
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.adapters.clear();
        self.adapters_changed(&mut st)
    }

    /// Keep merged weights in `cache`. Stores can share one: every entry names its store.
    pub fn attach_baked_cache(&self, cache: Arc<BakedWeightCache>) {
        self.state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .baked_cache = cache;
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

    /// The adapters that change `weight`, under the revision and epoch they were read at.
    fn adapters_of(
        &self,
        st: &StoreState,
        weight: &WeightRef,
    ) -> Result<Option<WeightAdapters>, ExecError> {
        let (slot, key) = (weight.slot.as_str(), weight.key.as_str());
        let Some(module) = key
            .strip_suffix(".weight")
            .filter(|_| !st.adapters.is_empty())
        else {
            return Ok(None);
        };
        let effective = filter_adapters_for_subset(&st.adapters, weight.adapter_subset.as_deref());
        let sets: Vec<_> = effective
            .iter()
            .filter(|(_, ov)| ov.applies_to_slot(slot))
            .map(|(_, ov)| Arc::clone(&ov.loras))
            .collect();
        if sets.iter().all(|set| set.deltas_for(module).is_empty()) {
            return Ok(None);
        }
        let meta = &st
            .get(slot, key)
            .ok_or_else(|| ExecError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })?
            .meta;
        if weight.encoding != meta.encoding || weight.bytes != meta.bytes {
            return Err(ExecError::Backend {
                context: format!("adapted weight {slot}:{key}"),
                detail: "bound byte length or encoding differs from the weight's".into(),
            });
        }
        if !is_lora_bakeable_encoding(meta.encoding, meta.shape.as_deref(), meta.bytes) {
            return Err(ExecError::Unsupported {
                context: format!("adapted weight {slot}:{key}"),
                detail: format!("LoRA/DoRA on a {} weight is unsupported", meta.encoding),
            });
        }
        // A weight can be mounted or replaced after the LoRA was set, or come with it.
        for d in sets.iter().flat_map(|set| set.deltas_for(module)) {
            let layer = [d.out_features, d.in_features];
            if meta.shape.as_deref().is_some_and(|shape| shape != layer)
                || meta.encoding.device_bytes(&layer) != Some(meta.bytes)
            {
                return Err(ExecError::Unsupported {
                    context: format!("adapted weight {slot}:{key}"),
                    detail: format!(
                        "LoRA {} changes a {layer:?} layer, and the weight is {:?} ({} bytes). \
                         Render without the LoRA, or with another version of it.",
                        d.adapter_name, meta.shape, meta.bytes
                    ),
                });
            }
        }
        let digest = if weight.adapter_subset.is_none() {
            st.adapter_digest_256
        } else {
            stack_digest_256(&effective)
        };
        let cache_key = BakedWeightKey::new(
            self.source_id,
            self.revision(),
            slot,
            weight.scoped_cache_key().1,
            self.lora_epoch(),
            digest,
            meta.encoding,
            CONVERSION_POLICY_NONE,
        );
        let bytes = usize::try_from(meta.bytes).unwrap_or(usize::MAX);
        let cache = Arc::clone(&st.baked_cache);
        Ok(WeightAdapters::new(cache_key, module, bytes, sets, cache))
    }

    /// Where the checkpoint keeps a packed weight's parts. `None` if they can't be read in place.
    fn packed_spans(
        &self,
        checkpoint: &Arc<Checkpoint>,
        parts: &[PackedPartPlan],
        total_bytes: usize,
        ctx: &str,
    ) -> Result<Option<Vec<WeightSpan>>, ExecError> {
        let mut sorted: Vec<&PackedPartPlan> = parts.iter().collect();
        sorted.sort_by_key(|p| p.offset);
        let mut out = Vec::with_capacity(sorted.len() + 2);
        let mut cursor = 0usize;
        for p in sorted {
            if p.offset < cursor {
                return Ok(None);
            }
            if p.offset > cursor {
                out.push(WeightSpan::ZeroPad(p.offset - cursor));
                cursor = p.offset;
            }
            if p.widen_to_f32 {
                let raw_scale =
                    read_location(checkpoint, p.location, &format!("{ctx}({})", p.role))?;
                let mut widened = vec![0u8; p.dst_bytes];
                widen_scale_to_f32(&raw_scale, &p.src_dtype, &mut widened, ctx)?;
                out.push(WeightSpan::Inline(widened));
            } else {
                let Some(spans) = self.open_checkpoint_spans(checkpoint, &p.location) else {
                    return Ok(None);
                };
                if spans.iter().map(WeightSpan::len).sum::<usize>() != p.dst_bytes {
                    return Ok(None);
                }
                out.extend(spans);
            }
            cursor += p.dst_bytes;
        }
        if cursor < total_bytes {
            out.push(WeightSpan::ZeroPad(total_bytes - cursor));
        }
        Ok(Some(out))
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
    fn encoding(&self, slot: &str) -> Option<WeightEncoding> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut bytes = BTreeMap::new();
        let mounted = st.entries.iter().filter(|(key, _)| !st.overrides.contains_key(*key));
        for (_, entry) in st.overrides.iter().chain(mounted).filter(|((s, _), _)| s == slot) {
            *bytes.entry(entry.meta.encoding).or_insert(0) += entry.meta.bytes;
        }
        bytes.into_iter().max_by_key(|&(_, bytes)| bytes).map(|(encoding, _)| encoding)
    }
    fn slot_weight_bytes(&self, slot: &str) -> Option<u64> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut shadowed_physical = BTreeSet::new();
        for key @ (s, _) in st.overrides.keys() {
            if s != slot {
                continue;
            }
            if let Some(entry) = st.entries.get(key) {
                shadowed_physical.insert(entry.source.physical_key());
                if let EntrySource::PackedEncoded {
                    checkpoint, parts, ..
                } = &entry.source
                {
                    let ck_ptr = Arc::as_ptr(checkpoint) as usize;
                    for p in parts {
                        shadowed_physical.insert(PhysicalWeightKey::RawLocation(
                            ck_ptr,
                            p.location.chunk,
                            p.location.offset,
                            p.location.length,
                        ));
                    }
                }
            }
        }
        let mounted = st.entries.iter().filter(|(key, entry)| {
            key.0 == slot
                && !st.overrides.contains_key(*key)
                && !shadowed_physical.contains(&entry.source.physical_key())
        });
        let overrides = st.overrides.iter().filter(|((s, _), _)| s == slot);
        let mut seen = BTreeSet::new();
        for (_, entry) in overrides.clone().chain(mounted.clone()) {
            if let EntrySource::PackedEncoded {
                checkpoint, parts, ..
            } = &entry.source
            {
                let ck_ptr = Arc::as_ptr(checkpoint) as usize;
                for p in parts {
                    seen.insert(PhysicalWeightKey::RawLocation(
                        ck_ptr,
                        p.location.chunk,
                        p.location.offset,
                        p.location.length,
                    ));
                }
            }
        }
        let mut found = false;
        let mut total = 0u64;
        for (_, entry) in overrides.chain(mounted) {
            found = true;
            if seen.insert(entry.source.physical_key()) {
                total = total.saturating_add(entry.meta.bytes);
            }
        }
        (found || st.slots.contains(slot)).then_some(total)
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

    fn serves_rows(&self, slot: &str, key: &str) -> bool {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let module = key.strip_suffix(".weight").unwrap_or(key);
        let changed = st.adapters.iter().any(|(_, ov)| ov.applies_to_slot(slot) && !ov.loras.deltas_for(module).is_empty());
        let Some(entry) = st.get(slot, key).filter(|_| !changed) else { return false };
        let encoding = entry.meta.encoding;
        let cols = entry.meta.shape.as_deref().and_then(|shape| shape.last().copied()).unwrap_or(0);
        (encoding.is_ggml() || matches!(encoding, WeightEncoding::F32 | WeightEncoding::F16 | WeightEncoding::Bf16))
            && RowTable::new(self, entry, String::new(), cols).is_ok()
    }

    fn load_weight_rows(
        &self,
        slot: &str,
        key: &str,
        rows: &[usize],
        cols: usize,
        scale: f32,
        dtype: DType,
    ) -> AuthorResult<Vec<u8>> {
        /// Fewer rows than this aren't worth a thread.
        const ROWS_A_THREAD: usize = 512;
        const MAX_THREADS: usize = 8;
        let entry = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            st.get(slot, key).cloned().ok_or_else(|| AuthorError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })?
        };
        let table = &RowTable::new(self, &entry, format!("{slot}:{key}"), cols)?;
        if let Some(row) = rows.iter().find(|row| **row >= table.rows) {
            return Err(table.refused(format!("has {} rows, not row {row}", table.rows)));
        }
        let mut out = vec![0u8; rows.len() * cols * dtype.byte_size()];
        let threads = match rows.len() / ROWS_A_THREAD {
            0 | 1 => 1,
            shares => shares.min(MAX_THREADS).min(std::thread::available_parallelism().map_or(1, |n| n.get())),
        };
        if threads == 1 {
            table.read(rows, scale, dtype, &mut out)?;
            return Ok(out);
        }
        let share = rows.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let running: Vec<_> = rows
                .chunks(share)
                .zip(out.chunks_mut(share * cols * dtype.byte_size()))
                .map(|(rows, out)| scope.spawn(move || table.read(rows, scale, dtype, out)))
                .collect();
            running.into_iter().try_for_each(|t| t.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
        })?;
        Ok(out)
    }

    fn load_weight_scalar_f32(&self, slot: &str, key: &str) -> AuthorResult<Option<f32>> {
        if !self.contains(slot, key) {
            return Ok(None);
        }
        let bytes = self.load_weight_rows(slot, key, &[0], 1, 1.0, DType::F32)?;
        Ok(bytes.first_chunk().map(|b| f32::from_le_bytes(*b)))
    }
}

/// A stored table that is read by rows.
struct RowTable<'a> {
    store: &'a CheckpointWeightStore,
    name: String,
    encoding: WeightEncoding,
    rows: usize,
    row_bytes: usize,
    cols: usize,
    parts: Vec<TablePart<'a>>,
}

/// The table's bytes from `at` on, `length` of them, which lie in one place from `start` on.
struct TablePart<'a> {
    at: u64,
    length: u64,
    start: u64,
    place: Place<'a>,
}

enum Place<'a> {
    Ram(&'a [u8]),
    File(&'a Arc<File>),
    Chunk(&'a Checkpoint, usize),
}

impl<'a> RowTable<'a> {
    fn new(store: &'a CheckpointWeightStore, entry: &'a WeightEntry, name: String, cols: usize) -> AuthorResult<Self> {
        let encoding = entry.meta.encoding;
        let row_bytes = encoding.device_bytes(&[1, cols]).and_then(|n| usize::try_from(n).ok()).unwrap_or(0);
        let mut table = Self { store, name, encoding, rows: 0, row_bytes, cols, parts: Vec::new() };
        if row_bytes == 0 {
            return Err(table.refused(format!("has no rows of {cols} in {encoding}")));
        }
        table.rows = usize::try_from(entry.meta.bytes / row_bytes as u64).unwrap_or(usize::MAX);
        let (checkpoint, location) = match &entry.source {
            EntrySource::Inline(bytes) => {
                table.parts.push(TablePart { at: 0, length: bytes.len() as u64, start: 0, place: Place::Ram(bytes) });
                return Ok(table);
            }
            EntrySource::FileSlice { file, offset, length, .. } => {
                table.parts.push(TablePart { at: 0, length: *length as u64, start: *offset, place: Place::File(file) });
                return Ok(table);
            }
            EntrySource::RawLocation { checkpoint, location } => (checkpoint, location),
            EntrySource::PackedEncoded { checkpoint, parts, .. }
                if parts.len() == 1 && parts[0].offset == 0 && !parts[0].widen_to_f32 =>
            {
                (checkpoint, &parts[0].location)
            }
            EntrySource::PackedEncoded { .. } => return Err(table.refused("is packed from several tensors".into())),
            EntrySource::CastDense { .. } => return Err(table.refused("is a lazy dense-cast view".into())),
        };
        let mut at = 0;
        for span in checkpoint.header().spans(location) {
            table.parts.push(TablePart { at, length: span.length, start: span.start, place: Place::Chunk(checkpoint, span.chunk) });
            at += span.length;
        }
        Ok(table)
    }

    fn refused(&self, detail: String) -> AuthorError {
        AuthorError::InvalidOp { op: "load_weight_rows".into(), detail: format!("'{}' {detail}", self.name) }
    }

    /// Reads `rows` and writes them to `out`, times `scale`, as `dtype`.
    fn read(&self, rows: &[usize], scale: f32, dtype: DType, out: &mut [u8]) -> AuthorResult<()> {
        let mut files: Vec<Option<Arc<File>>> = vec![None; self.parts.len()];
        let mut pieces = Vec::with_capacity(rows.len());
        // Each row that isn't in RAM is a read of the disk. Announced first, they come together instead of one by one.
        for &row in rows {
            let mut at = row as u64 * self.row_bytes as u64;
            let end = at + self.row_bytes as u64;
            let mut i = self.parts.partition_point(|part| part.at + part.length <= at);
            while at < end {
                let part = self.parts.get(i).ok_or_else(|| self.refused(format!("ends before row {row} does")))?;
                let (start, length) = (part.start + at - part.at, (part.at + part.length).min(end) - at);
                if files[i].is_none() {
                    files[i] = match part.place {
                        Place::Ram(_) => None,
                        Place::File(file) => Some(Arc::clone(file)),
                        Place::Chunk(checkpoint, chunk) => Some(self.store.chunk_file(checkpoint, chunk, true).map_err(|e| self.refused(e.to_string()))?),
                    };
                }
                if let Some(file) = &files[i] {
                    platform::durable::will_need(file, start, length);
                }
                pieces.push((i, start, length as usize));
                (at, i) = (at + length, i + 1);
            }
        }
        let (mut raw, mut values) = (vec![0u8; self.row_bytes], vec![0f32; self.cols]);
        let mut pieces = pieces.into_iter();
        for out in out.chunks_exact_mut(self.cols * dtype.byte_size()) {
            let mut left = raw.as_mut_slice();
            while !left.is_empty() {
                let Some((i, start, length)) = pieces.next() else { return Err(self.refused("ends early".into())) };
                let (now, rest) = left.split_at_mut(length);
                if let Place::Ram(bytes) = self.parts[i].place {
                    now.copy_from_slice(&bytes[start as usize..][..length]);
                } else if let Some(file) = &files[i] {
                    cozytensors::direct::read_file_exact_at(file, now, start).map_err(|e| self.refused(e.to_string()))?;
                }
                left = rest;
            }
            self.decode(&raw, &mut values)?;
            if scale != 1.0 {
                values.iter_mut().for_each(|v| *v *= scale);
            }
            encode_f32_into(&values, dtype, out)?;
        }
        Ok(())
    }

    fn decode(&self, raw: &[u8], values: &mut [f32]) -> AuthorResult<()> {
        let halves = || raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]));
        match self.encoding {
            WeightEncoding::F32 => {
                values.iter_mut().zip(raw.chunks_exact(4)).for_each(|(v, c)| *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            WeightEncoding::Bf16 => values.iter_mut().zip(halves()).for_each(|(v, b)| *v = bf16_bits_to_f32(b)),
            WeightEncoding::F16 => values.iter_mut().zip(halves()).for_each(|(v, b)| *v = f16_bits_to_f32(b)),
            e if e.is_ggml() => crate::exec::cuda_backend::dequantize_ggml_row_f32_pub(e, raw, self.cols, values)
                .map_err(|e| self.refused(e.to_string()))?,
            other => return Err(self.refused(format!("is {other}, which isn't read by rows"))),
        }
        Ok(())
    }
}

impl WeightResolver for Arc<CheckpointWeightStore> {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        (**self).resolve(slot, key)
    }
    fn contains(&self, slot: &str, key: &str) -> bool {
        (**self).contains(slot, key)
    }
    fn encoding(&self, slot: &str) -> Option<WeightEncoding> {
        (**self).encoding(slot)
    }
    fn slot_weight_bytes(&self, slot: &str) -> Option<u64> {
        (**self).slot_weight_bytes(slot)
    }
    fn has_slot(&self, slot: &str) -> bool {
        (**self).has_slot(slot)
    }
    fn serves_rows(&self, slot: &str, key: &str) -> bool {
        (**self).serves_rows(slot, key)
    }
    fn load_weight_rows(
        &self,
        slot: &str,
        key: &str,
        rows: &[usize],
        cols: usize,
        scale: f32,
        dtype: DType,
    ) -> AuthorResult<Vec<u8>> {
        (**self).load_weight_rows(slot, key, rows, cols, scale, dtype)
    }
    fn load_weight_scalar_f32(&self, slot: &str, key: &str) -> AuthorResult<Option<f32>> {
        (**self).load_weight_scalar_f32(slot, key)
    }
}

impl WeightByteSource for CheckpointWeightStore {
    fn give_ram(&self, bytes: u64) -> u64 {
        let cache = Arc::clone(&self.state.read().unwrap_or_else(|e| e.into_inner()).baked_cache);
        cache.give_ram(bytes)
    }

    fn serves_packed_encoding(&self, encoding: WeightEncoding) -> bool {
        !encoding.is_dense()
    }

    fn adapters_for_ref(&self, weight: &WeightRef) -> Result<Option<WeightAdapters>, ExecError> {
        self.adapters_of(
            &self.state.read().unwrap_or_else(|e| e.into_inner()),
            weight,
        )
    }

    fn checkpoint_spans_for_ref(
        &self,
        weight: &WeightRef,
    ) -> Result<Option<Vec<WeightSpan>>, ExecError> {
        let entry = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = st.get(&weight.slot, &weight.key) else {
                return Ok(None);
            };
            entry.clone()
        };
        let ctx = format!("{}:{}", weight.slot, weight.key);
        let spans = match &entry.source {
            EntrySource::PackedEncoded {
                checkpoint,
                parts,
                total_bytes,
            } => self.packed_spans(checkpoint, parts, *total_bytes, &ctx)?,
            EntrySource::FileSlice {
                file,
                offset,
                length,
                ..
            } => Some(vec![WeightSpan::FileSlice {
                file: Arc::clone(file),
                offset: *offset,
                length: *length,
            }]),
            EntrySource::RawLocation {
                checkpoint,
                location,
            } => self.open_checkpoint_spans(checkpoint, location),
            _ => None,
        };
        Ok(Some(match spans {
            Some(spans) => spans,
            None => vec![WeightSpan::Inline(load_raw_entry(&entry, &ctx)?)],
        }))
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
        let ctx = format!("{}:{}", weight.slot, weight.key);
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let adapters = self.adapters_of(&st, weight)?;
        let entry =
            st.get(&weight.slot, &weight.key)
                .cloned()
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: weight.slot.clone(),
                    key: weight.key.clone(),
                })?;
        let read_at = (self.revision(), self.lora_epoch());
        drop(st);
        match adapters {
            Some(adapters) => adapters
                .merged_on_cpu(
                    || (self.revision(), self.lora_epoch()) == read_at,
                    || load_raw_entry(&entry, &ctx),
                )
                .map(Arc::unwrap_or_clone),
            None => load_raw_entry(&entry, &ctx),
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

#[derive(Deserialize)]
struct SafetensorsIndexFile {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct SafetensorsHeaderEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct ParsedSafetensorsSlice {
    key: String,
    shape: Vec<usize>,
    encoding: WeightEncoding,
    offset: u64,
    length: usize,
}

fn parse_safetensors_encoding(raw: &str) -> Option<(WeightEncoding, usize)> {
    match raw {
        "F32" => Some((WeightEncoding::F32, 4)),
        "BF16" => Some((WeightEncoding::Bf16, 2)),
        "F16" => Some((WeightEncoding::F16, 2)),
        "F8_E4M3" => Some((WeightEncoding::Fp8, 1)),
        "I8" => Some((WeightEncoding::Int8, 1)),
        _ => None,
    }
}

fn discover_safetensors_shards(dir: &Path) -> AuthorResult<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Err(AuthorError::InvalidOp {
            op: "CheckpointWeightStore::mount_safetensors_dir".into(),
            detail: format!("safetensors directory does not exist: '{}'", dir.display()),
        });
    }
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path).map_err(|e| AuthorError::InvalidOp {
            op: "CheckpointWeightStore::mount_safetensors_dir".into(),
            detail: format!("read '{}': {e}", index_path.display()),
        })?;
        let index: SafetensorsIndexFile =
            serde_json::from_str(&raw).map_err(|e| AuthorError::InvalidOp {
                op: "CheckpointWeightStore::mount_safetensors_dir".into(),
                detail: format!("parse '{}': {e}", index_path.display()),
            })?;
        let mut unique_rel = BTreeSet::new();
        for shard_name in index.weight_map.values() {
            let rel = Path::new(shard_name);
            if shard_name.is_empty()
                || !rel
                    .components()
                    .all(|c| matches!(c, PathComponent::Normal(_)))
            {
                return Err(AuthorError::InvalidOp {
                    op: "CheckpointWeightStore::mount_safetensors_dir".into(),
                    detail: format!(
                        "unsafe shard path '{shard_name}' in '{}'",
                        index_path.display()
                    ),
                });
            }
            unique_rel.insert(shard_name.clone());
        }
        if unique_rel.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "CheckpointWeightStore::mount_safetensors_dir".into(),
                detail: format!("empty weight_map in '{}'", index_path.display()),
            });
        }
        let mut shards = Vec::with_capacity(unique_rel.len());
        for rel in unique_rel {
            let p = dir.join(&rel);
            if !p.is_file() {
                return Err(AuthorError::InvalidOp {
                    op: "CheckpointWeightStore::mount_safetensors_dir".into(),
                    detail: format!("missing shard '{}' listed in index", p.display()),
                });
            }
            shards.push(p);
        }
        return Ok(shards);
    }

    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    let mut shards = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| AuthorError::InvalidOp {
        op: "CheckpointWeightStore::mount_safetensors_dir".into(),
        detail: format!("read directory '{}': {e}", dir.display()),
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| AuthorError::InvalidOp {
            op: "CheckpointWeightStore::mount_safetensors_dir".into(),
            detail: format!("scan directory '{}': {e}", dir.display()),
        })?;
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "CheckpointWeightStore::mount_safetensors_dir".into(),
            detail: format!("no .safetensors files found in '{}'", dir.display()),
        });
    }
    Ok(shards)
}

fn parse_safetensors_file_headers(path: &Path) -> AuthorResult<Vec<ParsedSafetensorsSlice>> {
    let op = || format!("CheckpointWeightStore::mount_safetensors('{}')", path.display());
    let mut file = File::open(path).map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("open shard: {e}"),
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("stat shard: {e}"),
        })?
        .len();
    if file_len < 8 {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!("truncated safetensors file ({file_len} bytes)"),
        });
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("read header length: {e}"),
        })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!(
                "safetensors header length {header_len} out of bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
            ),
        });
    }
    let data_start = 8u64.checked_add(header_len).ok_or_else(|| AuthorError::InvalidOp {
        op: op(),
        detail: "safetensors header length overflow".into(),
    })?;
    if data_start > file_len {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!("safetensors header ({data_start} B) exceeds file size ({file_len} B)"),
        });
    }
    let header_len_usize = usize::try_from(header_len).map_err(|_| AuthorError::InvalidOp {
        op: op(),
        detail: "safetensors header length exceeds usize".into(),
    })?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("read safetensors header: {e}"),
        })?;
    let header_str = std::str::from_utf8(&header_bytes).map_err(|e| AuthorError::InvalidOp {
        op: op(),
        detail: format!("safetensors header invalid UTF-8: {e}"),
    })?;
    let mut doc: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(header_str).map_err(|e| AuthorError::InvalidOp {
            op: op(),
            detail: format!("safetensors header invalid JSON object: {e}"),
        })?;
    doc.remove("__metadata__");

    let data_len = file_len - data_start;
    let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(doc.len());
    let mut parsed = Vec::with_capacity(doc.len());

    for (key, value) in doc {
        let entry: SafetensorsHeaderEntry =
            serde_json::from_value(value).map_err(|e| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{key}': invalid header entry: {e}"),
            })?;
        let [start, end] = entry.data_offsets;
        if start > end || end > data_len {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{key}': invalid data_offsets [{start}, {end}] for payload {data_len} B"
                ),
            });
        }
        spans.push((start, end, key.clone()));
        let Some((encoding, elem_bytes)) = parse_safetensors_encoding(&entry.dtype) else {
            continue;
        };
        let mut shape = Vec::with_capacity(entry.shape.len());
        for &d in &entry.shape {
            let dim = usize::try_from(d).map_err(|_| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{key}': dimension {d} overflows usize"),
            })?;
            shape.push(dim);
        }
        let expected_bytes = shape
            .iter()
            .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{key}': shape {shape:?} byte size overflows usize"),
            })?;
        let span_len = end - start;
        if span_len != expected_bytes as u64 {
            return Err(AuthorError::InvalidOp {
                op: op(),
                detail: format!(
                    "tensor '{key}': data_offsets span {span_len} B != expected {expected_bytes} B for shape {shape:?} ({})",
                    entry.dtype
                ),
            });
        }
        let abs_offset = data_start
            .checked_add(start)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op(),
                detail: format!("tensor '{key}': file offset overflow"),
            })?;
        parsed.push(ParsedSafetensorsSlice {
            key,
            shape,
            encoding,
            offset: abs_offset,
            length: expected_bytes,
        });
    }

    spans.sort_unstable_by_key(|s| (s.0, s.1));
    if let Some(pair) = spans.windows(2).find(|w| w[0].1 > w[1].0) {
        return Err(AuthorError::InvalidOp {
            op: op(),
            detail: format!(
                "overlapping data_offsets: '{}' [{}..{}] overlaps '{}' [{}..{}]",
                pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
            ),
        });
    }
    Ok(parsed)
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
            let layout = ExecLayout::validate_canonical(t).map_err(|e| refuse(e.to_string()))?;
            if let ExecLayout::Ggml(quant) = layout {
                let w_enc = WeightEncoding::from(quant);
                let blocks = t
                    .part("blocks")
                    .ok_or_else(|| refuse(format!("{w_enc} missing required 'blocks' part")))?;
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
                    meta: WeightMeta::new(blocks.length, w_enc).with_shape(shape),
                    source: EntrySource::RawLocation {
                        checkpoint: Arc::clone(ck),
                        location: blocks.at(),
                    },
                    encoded_meta: Some(encoded_meta),
                };
                return Ok(Some((main, Vec::new())));
            }
            let (w_enc, allowed): (_, &[&str]) = match layout {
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
        }
        | OpKind::SwiGluLinear {
            in_features,
            out_features,
            weight,
            bias,
            ..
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
            weight: Some(w), streams, ..
        } => out.push((w, vec![in0().last().copied().unwrap_or(0) * streams])),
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
        OpKind::CausalConv3d { in_channels, out_channels, kernel: [kt, kh, kw], norm, weight, bias, .. } => {
            if let Some(norm) = norm {
                out.extend([&norm.weight, &norm.bias].map(|w| (w, vec![*in_channels])));
            }
            out.push((weight, vec![*out_channels, *in_channels, *kt, *kh, *kw]));
            out.extend(bias.iter().map(|b| (b, vec![*out_channels])));
        }
        OpKind::Conv1d {
            in_channels,
            out_channels,
            kernel,
            groups,
            weight,
            bias,
            ..
        } => {
            out.push((
                weight,
                vec![*out_channels, in_channels / (*groups).max(1), *kernel],
            ));
            if let Some(b) = bias {
                out.push((b, vec![*out_channels]));
            }
        }
        OpKind::ConvTranspose1d {
            in_channels,
            out_channels,
            kernel,
            groups,
            weight,
            bias,
            ..
        } => {
            out.push((
                weight,
                vec![*in_channels, out_channels / (*groups).max(1), *kernel],
            ));
            if let Some(b) = bias {
                out.push((b, vec![*out_channels]));
            }
        }
        OpKind::Snake1d { alpha, beta, .. } => {
            let c = in0().get(1).copied().unwrap_or(0);
            out.push((alpha, vec![c]));
            if let Some(b) = beta {
                out.push((b, vec![c]));
            }
        }
        OpKind::KaiserSincResample1d { filter, .. } => {
            let k = usize::try_from(filter.bytes / 4).unwrap_or(0);
            out.push((filter, vec![k]));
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
            packed_experts,
            shared_weights,
            ..
        } => {
            out.push((router_weight, vec![*experts, *in_features]));
            if let Some(b) = router_bias {
                out.push((b, vec![*experts]));
            }
            if let Some(pe) = packed_experts {
                if let Some(g) = &pe.gate_proj {
                    out.push((g, vec![*experts, *hidden, *in_features]));
                }
                out.push((&pe.up_proj, vec![*experts, *hidden, *in_features]));
                out.push((&pe.down_proj, vec![*experts, *in_features, *hidden]));
            }
            for ew in expert_weights.iter().chain(shared_weights.iter()) {
                if let Some(g) = &ew.gate_proj {
                    out.push((g, vec![*hidden, *in_features]));
                }
                out.push((&ew.up_proj, vec![*hidden, *in_features]));
                out.push((&ew.down_proj, vec![*in_features, *hidden]));
            }
        }
        OpKind::QsaIndexBlocks {
            idx_dim,
            k_norm_weight,
            ..
        } => {
            out.push((k_norm_weight, vec![*idx_dim]));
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
    use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

    #[test]
    fn a_slots_precision_is_that_of_most_of_its_bytes() {
        let store = CheckpointWeightStore::new();
        store.insert_f32("lm", "proj.weight", [16, 16], &[1.0; 256]).unwrap();
        for norm in ["a", "b", "c"] {
            store.insert_bf16("lm", format!("{norm}.weight"), [16], &[1.0; 16]).unwrap();
        }
        store.insert_bf16("vision", "proj.weight", [32, 32], &[1.0; 1024]).unwrap();
        assert_eq!(store.encoding("lm"), Some(WeightEncoding::F32));
        assert_eq!(store.encoding("vision"), Some(WeightEncoding::Bf16));
        assert_eq!(store.encoding("dit"), None);
    }

    #[test]
    fn shared_baked_cache_isolates_distinct_checkpoint_stores_and_reuses_same_store() {
        let shared = Arc::new(BakedWeightCache::new(1024));
        let make_store = |base: f32, cache: &Arc<BakedWeightCache>| {
            let src = CheckpointWeightStore::new();
            src.insert_f32("model", "proj.weight", [1, 1], &[base])
                .unwrap();
            src.attach_baked_cache(Arc::clone(cache));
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

        // Observe allocation identity and the host charge, which generated output cannot report.
        let w = WeightRef::new("model", "proj.weight", 4, WeightEncoding::F32);
        let ram_copy = || store_a.adapters_for_ref(&w).unwrap()?.ram_copy();
        let first = ram_copy().unwrap();
        let next = ram_copy().unwrap();
        assert!(Arc::ptr_eq(&first, &next));
        drop(next);

        // Clearing store A's adapters must not evict store B's cached bytes.
        store_a.clear_adapters();
        assert!(ram_copy().is_none());
        assert_eq!(first.as_slice(), 11.0f32.to_le_bytes());
        assert_eq!(shared.stats().current_bytes, 8);
        drop(first);
        assert_eq!(shared.stats().current_bytes, 4);
        assert_eq!(read_f32(&store_a), 10.0);
        assert_eq!(read_f32(&store_b), 21.0);
    }

    #[test]
    fn adapted_weights_that_do_not_fit_in_ram_together_are_merged_again() {
        let tiny = Arc::new(BakedWeightCache::new(4)); // fits only 1x1 F32
        let src = CheckpointWeightStore::new();
        src.insert_f32("model", "a.weight", [1, 1], &[10.0])
            .unwrap();
        src.insert_f32("model", "b.weight", [1, 1], &[20.0])
            .unwrap();
        src.insert_f32("model", "c.weight", [1, 1], &[30.0])
            .unwrap();
        src.attach_baked_cache(Arc::clone(&tiny));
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

        for (name, expected) in [("a.weight", 11.0), ("b.weight", 21.0), ("c.weight", 31.0)] {
            let bytes = src.load_weight_bytes("model", name).unwrap();
            assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), expected);
            assert!(tiny.stats().current_bytes <= 4);
        }

        // Two weights fit in 8 B, but not while another reader, live or invalidated, holds 4 B.
        let keys = [("model", "a.weight"), ("model", "b.weight")];
        for retire in [false, true] {
            let cache = Arc::new(BakedWeightCache::new(8));
            let reader = Arc::new(vec![0; 4]);
            let key = BakedWeightKey::new(
                0,
                1,
                "other",
                "x.weight",
                1,
                [0; 32],
                WeightEncoding::F32,
                0,
            );
            cache.insert(key, Arc::clone(&reader));
            if retire {
                cache.invalidate_source(0);
            }
            src.attach_baked_cache(Arc::clone(&cache));
            for (name, expected) in [("a.weight", 11.0), ("b.weight", 21.0), ("a.weight", 11.0)] {
                let bytes = src.load_weight_bytes("model", name).unwrap();
                assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), expected);
                assert_eq!(cache.stats().current_bytes, 8);
            }
            drop(reader);
            for (slot, key) in &keys {
                src.load_weight_bytes(slot, key).unwrap();
            }
            let before = cache.stats().bakes;
            for (slot, key) in &keys {
                src.load_weight_bytes(slot, key).unwrap();
            }
            assert_eq!(cache.stats().bakes, before, "plan should fit after release");
        }
    }

    /// Rank 1: adds `strength * up[row] * down[col]`.
    fn rank_one(
        name: &str,
        module: &str,
        down: &[f32],
        up: &[f32],
        mag: Option<&[f32]>,
    ) -> Arc<LoraSet> {
        let fmt = match mag {
            Some(_) => LoraFormat::Dora,
            None => LoraFormat::StandardLora,
        };
        let (cols, rows, mag) = (down.len(), up.len(), mag.map(<[f32]>::to_vec));
        let layer = LoraLayerDelta::new(
            module,
            cols,
            rows,
            1,
            1.0,
            down.to_vec(),
            up.to_vec(),
            mag,
            fmt,
        );
        Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            name,
            fmt,
            1.0,
            vec![layer.unwrap()],
        )))
    }

    fn refused(src: &CheckpointWeightStore, weight: &WeightRef) -> String {
        let for_gpu = src.adapters_for_ref(weight).err().unwrap().to_string();
        let on_cpu = src
            .load_weight_bytes_for_ref(weight)
            .unwrap_err()
            .to_string();
        assert_eq!(for_gpu, on_cpu);
        for_gpu
    }

    #[test]
    fn a_lora_layer_must_have_the_size_of_the_weight_it_is_merged_into() {
        let src = CheckpointWeightStore::new();
        let insert = |shape: [usize; 2]| {
            let values = vec![1.0; shape[0] * shape[1]];
            src.insert_f32("model", "proj.weight", shape, &values)
                .unwrap();
            WeightRef::new(
                "model",
                "proj.weight",
                4 * values.len() as u64,
                WeightEncoding::F32,
            )
        };
        let four = insert([4, 4]);
        assert!(src.serves_rows("model", "proj.weight"));
        src.set_adapters(rank_one("style", "proj", &[1.0; 4], &[1.0; 4], None))
            .unwrap();
        assert!(src.adapters_for_ref(&four).unwrap().is_some());
        // Rows are read without the LoRA, so such a table isn't looked up by rows.
        assert!(!src.serves_rows("model", "proj.weight"));
        // Replaced after the LoRA was checked, by a smaller weight and by one of the same length.
        for shape in [[2, 2], [2, 8]] {
            let err = refused(&src, &insert(shape));
            assert!(err.contains("LoRA style changes a [4, 4] layer"), "{err}");
        }
        // The caller's length is checked too: it is what the buffer on the card has.
        insert([4, 4]);
        let short = WeightRef::new("model", "proj.weight", 16, WeightEncoding::F32);
        let err = refused(&src, &short);
        assert!(err.contains("bound byte length"), "{err}");
    }

    #[test]
    fn a_lora_layer_larger_than_the_weight_it_brings_is_refused() {
        let src = CheckpointWeightStore::new();
        let heads = HostTensor::from_f32(&[1.0; 8], [2, 2, 2]).unwrap();
        let set = |size: usize| {
            let lora = rank_one("turbo", "head.1", &vec![1.0; size], &vec![1.0; size], None);
            src.set_adapter_stack_with_dim0_slices(
                vec![("turbo".into(), lora.into())],
                Some(("model", "head", Some(&heads))),
            )
            .unwrap();
        };
        let weight = WeightRef::new("model", "head.1.weight", 16, WeightEncoding::F32);
        set(4);
        let err = refused(&src, &weight);
        assert!(err.contains("LoRA turbo changes a [4, 4] layer"), "{err}");
        set(2);
        let merged = src.load_weight_bytes_for_ref(&weight).unwrap();
        assert_eq!(decode_f32_slice(&merged, DType::F32).unwrap(), [2.0; 4]);
    }

    #[test]
    fn loras_are_merged_in_the_order_they_were_given() {
        let dora = rank_one("dora", "proj", &[1.0, 0.0], &[2.0, 1.0], Some(&[3.0, 5.0]));
        let lora = rank_one("lora", "proj", &[0.0, 1.0], &[4.0, 2.0], None);
        let merged = |base: &[f32], stack: Vec<(String, AdapterOverlay)>| {
            let src = CheckpointWeightStore::new();
            src.insert_f32("model", "proj.weight", [2, 2], base)
                .unwrap();
            src.set_adapter_stack(stack).unwrap();
            let bytes = src.load_weight_bytes("model", "proj.weight").unwrap();
            decode_f32_slice(&bytes, DType::F32).unwrap()
        };
        let named = |set: &Arc<LoraSet>| (set.adapters()[0].name.clone(), Arc::clone(set).into());
        let one_set = |first: &Arc<LoraSet>, second: &Arc<LoraSet>| {
            let set = LoraSet::clone(first).with_adapter(second.adapters()[0].clone());
            vec![("both".to_owned(), Arc::new(set).into())]
        };
        let base = [1.0, 2.0, 3.0, 4.0];
        for (first, second) in [(&dora, &lora), (&lora, &dora)] {
            let expected = merged(&merged(&base, vec![named(first)]), vec![named(second)]);
            assert_eq!(merged(&base, vec![named(first), named(second)]), expected);
            assert_eq!(merged(&base, one_set(first, second)), expected);
            assert_ne!(merged(&base, vec![named(second), named(first)]), expected);
        }
    }

    /// A weight stays merged when a LoRA for others joins, so the next process has to merge it the same.
    #[test]
    fn a_lora_for_other_weights_changes_nothing_in_this_one() {
        let (rows, cols) = (4usize, 256usize);
        let wave = |step: usize, size: f32| (0..rows * cols).map(|i| ((i * step % 97) as f32 / 97.0 - 0.5) * size).collect::<Vec<f32>>();
        let first = rank_one("first", "proj", &wave(7, 0.1)[..cols], &wave(5, 0.1)[..rows], None);
        let other = rank_one("other", "text.proj", &[1.0], &[1.0], None);
        let both = Arc::new(LoraSet::clone(&first).with_adapter(other.adapters()[0].clone()));
        let base = crate::exec::adapter_cache::encode_int8_convrot_packed(&wave(31, 1.0), rows, cols).unwrap();
        let merged = |set: Option<&Arc<LoraSet>>| {
            let src = CheckpointWeightStore::new();
            src.insert_bytes("model", "proj.weight", [rows, cols], WeightEncoding::Int8, base.clone()).unwrap();
            if let Some(set) = set {
                src.set_adapters(Arc::clone(set)).unwrap();
            }
            src.load_weight_bytes("model", "proj.weight").unwrap()
        };
        assert_eq!(merged(Some(&first)), merged(Some(&both)));
        assert_ne!(merged(Some(&first)), base);
        assert_eq!(merged(None), base);
    }

    #[test]
    fn a_merge_that_ends_after_the_lora_changed_does_not_reach_later_runs() {
        let src = CheckpointWeightStore::new();
        src.insert_f32("model", "proj.weight", [1, 1], &[10.0])
            .unwrap();
        let weight = WeightRef::new("model", "proj.weight", 4, WeightEncoding::F32);
        src.set_adapters(rank_one("one", "proj", &[1.0], &[1.0], None))
            .unwrap();
        let before = src.adapters_for_ref(&weight).unwrap().unwrap();
        src.set_adapters(rank_one("two", "proj", &[1.0], &[2.0], None))
            .unwrap();
        let base = || Ok(10.0_f32.to_le_bytes().to_vec());
        assert_eq!(
            *before.merged_on_cpu(|| true, base).unwrap(),
            11.0_f32.to_le_bytes()
        );
        assert!(before.ram_copy().is_some());
        let now = src.adapters_for_ref(&weight).unwrap().unwrap();
        assert!(now.ram_copy().is_none());
        assert_eq!(
            src.load_weight_bytes_for_ref(&weight).unwrap(),
            12.0_f32.to_le_bytes()
        );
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

        let val = |w: &WeightRef| {
            let bs = src.load_weight_bytes_for_ref(w).unwrap();
            f32::from_le_bytes(bs.try_into().unwrap())
        };
        assert_eq!(val(&ref_all), 17.0, "full slot applies a(+2) + b(+5)");
        assert_eq!(val(&ref_only_a), 12.0, "subset [a] applies only a(+2)");
        assert_eq!(val(&ref_empty), 10.0, "empty subset returns base weight");
        let only_a = src.adapters_for_ref(&ref_only_a).unwrap().unwrap();
        assert_eq!(only_a.ram_copy().unwrap().as_slice(), 12.0f32.to_le_bytes());
        assert!(src.adapters_for_ref(&ref_empty).unwrap().is_none());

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
            ALIGN, Body as TBody, Component, ComponentV2, Encoding, GROUP_PINNED_SHARED,
            GlobalScale, GroupKind, GroupMeta, Header, Location, NibbleOrder, Part, ScaleLayout,
            Tensor as TTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let raw_chunk = vec![0u8; 64 * 1024];
        let chunk_ref = store.put_bytes(&raw_chunk).unwrap();
        let mk_ck = |tensors: Vec<TTensor>| -> Arc<Checkpoint> {
            let tensor_groups = vec![GROUP_PINNED_SHARED; tensors.len()];
            let comp = Component {
                name: "model".into(),
                tensors,
                ..Default::default()
            };
            let groups = BTreeMap::from([(
                GROUP_PINNED_SHARED,
                GroupMeta {
                    kind: GroupKind::PinnedShared,
                    aligned_bytes: chunk_ref.length,
                },
            )]);
            let hdr = Header::new_v2(
                vec![chunk_ref.clone()],
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: "cozy.test.linear/1".into(),
                    groups,
                    tensor_groups,
                }],
                Metadata::new(),
            )
            .unwrap();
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
                    mk_part("weight", CozyDtype::I8, &[4, 128], 0),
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

        // 3. Refused loudly: legacy `cozytensors/1` checkpoint MUST fail with V2_REQUIRED_ERROR.
        let v1_comp = Component {
            name: "model".into(),
            tensors: vec![TTensor {
                key: "w.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![4, 256],
                body: TBody::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 2048,
                }),
            }],
            ..Default::default()
        };
        let v1_hdr =
            Header::new(vec![chunk_ref.clone()], None, vec![v1_comp], Metadata::new()).unwrap();
        let v1_href = store.put_bytes(&v1_hdr.to_cbor().unwrap()).unwrap();
        let v1_ck = Arc::new(store.checkpoint(&v1_href).unwrap());
        let v1_err = CheckpointWeightStore::from_checkpoint("model", v1_ck, "model")
            .err()
            .expect("legacy v1 checkpoint must be refused");
        assert!(
            v1_err.to_string().contains(tensorfs::format::V2_REQUIRED_ERROR),
            "legacy v1 checkpoint must be refused with V2_REQUIRED_ERROR, got: {v1_err}"
        );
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

    fn build_test_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), serde_json::json!({ "format": "pt" }));
        let mut payload = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn hf_llm_key_aliasing_and_lm_head_filter_handle_all_prefixes_and_suffixes() {
        assert_eq!(
            hf_llm_to_gguf_key("model.embed_tokens.weight").as_deref(),
            Some("token_embd.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("text_encoder.model.embed_tokens.weight").as_deref(),
            Some("token_embd.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.language_model.layers.12.self_attn.q_proj.weight")
                .as_deref(),
            Some("blk.12.attn_q.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("language_model.model.layers.3.self_attn.q_norm.weight").as_deref(),
            Some("blk.3.attn_q_norm.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.self_attn.k_proj.bias").as_deref(),
            Some("blk.0.attn_k.bias")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.self_attn.v_proj.weight.scale").as_deref(),
            Some("blk.0.attn_v.weight.scale")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.self_attn.o_proj.weight").as_deref(),
            Some("blk.0.attn_output.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.input_layernorm.weight").as_deref(),
            Some("blk.0.attn_norm.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.post_attention_layernorm.weight").as_deref(),
            Some("blk.0.ffn_norm.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.mlp.gate_proj.weight").as_deref(),
            Some("blk.0.ffn_gate.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.mlp.up_proj.weight").as_deref(),
            Some("blk.0.ffn_up.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.layers.0.mlp.down_proj.weight").as_deref(),
            Some("blk.0.ffn_down.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.norm.weight").as_deref(),
            Some("output_norm.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("lm_head.weight").as_deref(),
            Some("output.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("text_encoder.lm_head.weight").as_deref(),
            Some("output.weight")
        );
        assert_eq!(hf_llm_to_gguf_key("blk.0.attn_q.weight"), None);
        assert_eq!(hf_llm_to_gguf_key("unrelated.foo.bar.weight"), None);
        assert!(is_lm_head_key("lm_head.weight"));
        assert!(is_lm_head_key("model.lm_head.weight"));
        assert!(is_lm_head_key("text_encoder.lm_head.weight"));
        assert!(is_lm_head_key("output.weight"));
        assert!(is_lm_head_key("output.bias"));
        assert!(is_lm_head_key("output.weight.scale"));
        assert!(!is_lm_head_key("output_norm.weight"));
        assert!(!is_lm_head_key("blk.0.attn_output.weight"));
        assert!(!is_lm_head_key("model.norm.weight"));
    }

    #[test]
    fn tensorfs_mount_with_hf_aliases_preserves_int8_convrot_and_strips_lm_head() {
        use tensorfs::format::{ClassRef, Component, Encoding, Header};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let tfs = Store::shared(dir.path()).unwrap();

        let (n, k) = (4usize, 256usize);
        let q_bytes = vec![7u8; n * k];
        let mut scale_bytes = Vec::with_capacity(n * 4);
        for i in 0..n {
            scale_bytes.extend_from_slice(&((i + 1) as f32 * 0.25).to_le_bytes());
        }
        let lm_bytes = vec![0u8; n * 4];
        let mut chunk = Vec::new();
        let q_off = chunk.len() as u64;
        chunk.extend_from_slice(&q_bytes);
        while !chunk.len().is_multiple_of(4096) {
            chunk.push(0);
        }
        let s_off = chunk.len() as u64;
        chunk.extend_from_slice(&scale_bytes);
        while !chunk.len().is_multiple_of(4096) {
            chunk.push(0);
        }
        let lm_off = chunk.len() as u64;
        chunk.extend_from_slice(&lm_bytes);
        while !chunk.len().is_multiple_of(tensorfs::format::SLAB_ALIGN as usize) {
            chunk.push(0);
        }
        let chunk_ref = tfs.put_bytes(&chunk).unwrap();

        let q_tensor = CozyTensor {
            key: "text_encoder.model.layers.0.self_attn.q_proj.weight".into(),
            dtype: CozyDtype::BF16,
            shape: vec![n as u64, k as u64],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(256),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: CozyDtype::I8,
                        shape: vec![n as u64, k as u64],
                        chunk: 0,
                        offset: q_off,
                        length: q_bytes.len() as u64,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: CozyDtype::F32,
                        shape: vec![n as u64],
                        chunk: 0,
                        offset: s_off,
                        length: scale_bytes.len() as u64,
                    },
                ],
            },
        };
        let lm_tensor = CozyTensor {
            key: "text_encoder.lm_head.weight".into(),
            dtype: CozyDtype::F32,
            shape: vec![n as u64, 1],
            body: Body::Data(Location {
                chunk: 0,
                offset: lm_off,
                length: lm_bytes.len() as u64,
            }),
        };
        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("test", "1", "Qwen3"),
            config: Default::default(),
            tensors: vec![q_tensor, lm_tensor],
            ..Default::default()
        };
        let groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: chunk_ref.length,
            },
        )]);
        let hdr = Header::new_v2(
            vec![chunk_ref],
            None,
            vec![tensorfs::format::ComponentV2 {
                component: comp,
                arch: tensorfs::format::COZY_ARCH_QWEN3_LM.into(),
                groups,
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; 2],
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let hdr_ref = tfs.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(tfs.checkpoint(&hdr_ref).unwrap());

        let store = CheckpointWeightStore::new();
        store
            .mount(
                CheckpointMount::new("te", ck, "text_encoder")
                    .with_hf_llm_aliases()
                    .without_lm_head(),
            )
            .unwrap();

        let meta = store.resolve("te", "blk.0.attn_q.weight").unwrap();
        assert_eq!(meta.encoding, WeightEncoding::Int8);
        assert_eq!(meta.shape, Some(vec![n, k]));
        assert_eq!(
            store
                .encoded_meta("te", "blk.0.attn_q.weight")
                .map(|m| m.scheme),
            Some("int8.convrot".to_owned())
        );
        assert!(store.contains("te", "blk.0.attn_q.weight.scale"));
        let scale_raw = store
            .load_weight_bytes("te", "blk.0.attn_q.weight.scale")
            .unwrap();
        assert_eq!(scale_raw, scale_bytes);
        let packed = store.load_weight_bytes("te", "blk.0.attn_q.weight").unwrap();
        assert_eq!(packed.len() as u64, meta.bytes);
        assert!(!store.contains("te", "output.weight"));
        assert!(!store.contains("te", "text_encoder.lm_head.weight"));
    }

    /// A token table stays off the card in each of ggml's encodings.
    #[test]
    fn a_table_in_any_of_ggmls_encodings_is_read_by_rows() {
        for &encoding in WeightEncoding::ALL.iter().filter(|e| e.is_ggml()) {
            let store = CheckpointWeightStore::new();
            let bytes = vec![0; encoding.device_bytes(&[2, 256]).unwrap() as usize];
            store.insert_bytes("lm", "table.weight", [2, 256], encoding, bytes).unwrap();
            assert!(store.serves_rows("lm", "table.weight"), "{encoding}");
            assert_eq!(store.load_weight_rows("lm", "table.weight", &[1], 256, 1.0, DType::Bf16).unwrap().len(), 512, "{encoding}");
        }
    }

    #[test]
    fn rows_of_a_table_spread_over_chunk_files_come_in_the_order_they_were_asked_for() {
        use tensorfs::format::{ClassRef, Component, Header, ObjectRef};
        use tensorfs::store::{ObjectFetcher, Result, Store};

        struct Download(Store, Vec<u8>, AtomicU64);
        impl ObjectFetcher for Download {
            fn ensure_component(&self, _: &str, _: Option<&str>, _: &str) -> Result<()> {
                self.2.fetch_add(1, Ordering::Relaxed);
                self.1.chunks(8192).try_for_each(|chunk| self.0.put_bytes(chunk).map(drop))
            }
            fn ensure_objects(&self, _: &str, _: &[String]) -> Result<()> {
                unreachable!()
            }
        }

        // 40 rows of 400 bytes from the middle of the first chunk on: row 10 lies in both.
        let table: Vec<f32> = (0..4000).map(|v| v as f32).collect();
        let mut bytes = vec![0; 4096];
        bytes.extend(encode_f32_slice(&table, DType::F32).unwrap());
        while !bytes.len().is_multiple_of(tensorfs::format::SLAB_ALIGN as usize) {
            bytes.push(0);
        }
        let dir = tempfile::tempdir().unwrap();
        let files = Store::shared(dir.path()).unwrap();
        let chunks: Vec<_> = bytes.chunks(8192).map(ObjectRef::of).collect();
        let total_chunk_bytes: u64 = chunks.iter().map(|c| c.length).sum();
        let model = Component {
            name: "model".into(),
            class: ClassRef::new("test", "1", "Table"),
            tensors: vec![CozyTensor {
                key: "table".into(),
                dtype: CozyDtype::F32,
                shape: vec![40, 100],
                body: Body::Data(Location { chunk: 0, offset: 4096, length: 16_000 }),
            }],
            ..Default::default()
        };
        let groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: total_chunk_bytes,
            },
        )]);
        let header = Header::new_v2(
            chunks,
            None,
            vec![tensorfs::format::ComponentV2 {
                component: model,
                arch: "cozy.test.table/1".into(),
                groups,
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED],
            }],
            Metadata::new(),
        )
        .unwrap();
        let header = files.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let store = CheckpointWeightStore::new();
        // Nothing but the header is here before the first row is asked for.
        let download = Arc::new(Download(files.clone(), bytes, AtomicU64::new(0)));
        let checkpoint = files.checkpoint(&header).unwrap().with_fetcher(download.clone());
        store.mount(CheckpointMount::new("llm", Arc::new(checkpoint), "model")).unwrap();

        // The second is enough for several threads.
        for asked in [vec![39, 10, 0, 10], (0..5000).map(|i| i * 7 % 40).collect::<Vec<usize>>()] {
            for (scale, dtype) in [(1.0, DType::F32), (0.3, DType::Bf16)] {
                let expected: Vec<f32> = asked.iter().flat_map(|r| &table[r * 100..][..100]).map(|v| v * scale).collect();
                let rows = store.load_weight_rows("llm", "table", &asked, 100, scale, dtype).unwrap();
                assert!(rows == encode_f32_slice(&expected, dtype).unwrap(), "{} rows as {dtype}", asked.len());
            }
        }
        assert!(store.load_weight_rows("llm", "table", &[0, 40], 100, 1.0, DType::F32).is_err());
        assert_eq!(download.2.load(Ordering::Relaxed), 1);
    }

    /// The threads share one handle, and on Windows its position with it.
    #[test]
    fn threads_that_read_one_file_at_once_each_get_the_weight_they_asked_for() {
        let weights: Vec<(String, Vec<u8>)> = (0..8).map(|n| (format!("w{n}"), vec![n; 4096])).collect();
        let tensors: Vec<_> = weights.iter().map(|(key, bytes)| (key.as_str(), "F32", &[1024][..], &bytes[..])).collect();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.safetensors"), build_test_safetensors(&tensors)).unwrap();
        let store = CheckpointWeightStore::new();
        store.mount_safetensors_dir("model", dir.path(), SafetensorsMountOptions::new()).unwrap();

        std::thread::scope(|threads| {
            for first in 0..4 {
                let (store, weights) = (&store, &weights);
                threads.spawn(move || {
                    for (key, bytes) in weights.iter().cycle().skip(first).take(2000) {
                        let got = store.load_weight_bytes("model", key).unwrap();
                        assert!(got == *bytes, "{key} came with the bytes {}..{}", got[0], got[4095]);
                    }
                });
            }
        });
    }

    #[test]
    fn safetensors_dir_mounts_single_and_sharded_with_hf_aliases_and_lm_head_strip() {
        let emb_bytes = encode_f32_slice(&[1.0, 2.0, 3.0, 4.0], DType::Bf16).unwrap();
        let norm_bytes = encode_f32_slice(&[1.0, 1.0], DType::Bf16).unwrap();
        let lm_bytes = encode_f32_slice(&[0.5, -0.5, 0.25, -0.25], DType::Bf16).unwrap();

        // 1. Single `model.safetensors`.
        let single_dir = tempfile::tempdir().unwrap();
        let single_buf = build_test_safetensors(&[
            ("model.embed_tokens.weight", "BF16", &[2, 2], &emb_bytes),
            ("model.norm.weight", "BF16", &[2], &norm_bytes),
            ("lm_head.weight", "BF16", &[2, 2], &lm_bytes),
        ]);
        std::fs::write(single_dir.path().join("model.safetensors"), &single_buf).unwrap();

        let store_full = CheckpointWeightStore::new();
        let count_full = store_full
            .mount_safetensors_dir(
                "llm",
                single_dir.path(),
                SafetensorsMountOptions::new().with_hf_llm_aliases(),
            )
            .unwrap();
        assert_eq!(count_full, 3);
        assert_eq!(
            store_full
                .load_weight_bytes("llm", "token_embd.weight")
                .unwrap(),
            emb_bytes
        );
        assert_eq!(
            store_full
                .load_weight_bytes("llm", "output_norm.weight")
                .unwrap(),
            norm_bytes
        );
        assert_eq!(
            store_full.load_weight_bytes("llm", "output.weight").unwrap(),
            lm_bytes
        );

        // 2. Sharded `model.safetensors.index.json` with `.without_lm_head()`.
        let sharded_dir = tempfile::tempdir().unwrap();
        let s1 = build_test_safetensors(&[(
            "model.embed_tokens.weight",
            "BF16",
            &[2, 2],
            &emb_bytes,
        )]);
        let s2 = build_test_safetensors(&[
            ("model.norm.weight", "BF16", &[2], &norm_bytes),
            ("lm_head.weight", "BF16", &[2, 2], &lm_bytes),
        ]);
        std::fs::write(
            sharded_dir.path().join("model-00001-of-00002.safetensors"),
            &s1,
        )
        .unwrap();
        std::fs::write(
            sharded_dir.path().join("model-00002-of-00002.safetensors"),
            &s2,
        )
        .unwrap();
        let idx = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.norm.weight": "model-00002-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            sharded_dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&idx).unwrap(),
        )
        .unwrap();

        let store_headless = CheckpointWeightStore::new();
        let count_headless = store_headless
            .mount_safetensors_dir(
                "text_encoder",
                sharded_dir.path(),
                SafetensorsMountOptions::new()
                    .with_hf_llm_aliases()
                    .without_lm_head(),
            )
            .unwrap();
        assert_eq!(count_headless, 2);
        assert!(store_headless.contains("text_encoder", "token_embd.weight"));
        assert!(store_headless.contains("text_encoder", "output_norm.weight"));
        assert!(!store_headless.contains("text_encoder", "output.weight"));
        assert!(!store_headless.contains("text_encoder", "lm_head.weight"));
    }

    #[test]
    fn checkpoint_mount_accepts_tensorfs_ggml_q8_0_and_q4_k_with_hf_aliases() {
        use tensorfs::GgmlQuant;
        use tensorfs::format::{
            ALIGN, Body as TBody, Component, Encoding, Header, Part, Tensor as TTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let mut raw_chunk = vec![0u8; 64 * 1024];
        // Q8_0 [4, 32] => 4 * 34 = 136 bytes at offset 0.
        for (i, b) in raw_chunk[..136].iter_mut().enumerate() {
            *b = ((i * 5 + 1) % 251) as u8;
        }
        // Q4_K [2, 256] => 2 * 144 = 288 bytes at offset ALIGN.
        for (i, b) in raw_chunk[ALIGN as usize..ALIGN as usize + 288]
            .iter_mut()
            .enumerate()
        {
            *b = ((i * 11 + 7) % 251) as u8;
        }
        let chunk_ref = store.put_bytes(&raw_chunk).unwrap();

        let comp = Component {
            name: "text_encoder".into(),
            tensors: vec![
                TTensor {
                    key: "model.embed_tokens.weight".into(),
                    dtype: CozyDtype::F32,
                    shape: vec![4, 32],
                    body: TBody::Encoded {
                        encoding: Encoding::ggml(GgmlQuant::Q8_0),
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: CozyDtype::U8,
                            shape: vec![4, 1, 34],
                            chunk: 0,
                            offset: 0,
                            length: 136,
                        }],
                    },
                },
                TTensor {
                    key: "model.layers.0.mlp.gate_proj.weight".into(),
                    dtype: CozyDtype::F32,
                    shape: vec![2, 256],
                    body: TBody::Encoded {
                        encoding: Encoding::ggml(GgmlQuant::Q4K),
                        parts: vec![Part {
                            role: "blocks".into(),
                            dtype: CozyDtype::U8,
                            shape: vec![2, 1, 144],
                            chunk: 0,
                            offset: ALIGN,
                            length: 288,
                        }],
                    },
                },
            ],
            ..Default::default()
        };
        let groups = BTreeMap::from([(
            tensorfs::format::GROUP_PINNED_SHARED,
            tensorfs::format::GroupMeta {
                kind: tensorfs::format::GroupKind::PinnedShared,
                aligned_bytes: chunk_ref.length,
            },
        )]);
        let hdr = Header::new_v2(
            vec![chunk_ref],
            None,
            vec![tensorfs::format::ComponentV2 {
                component: comp,
                arch: tensorfs::format::COZY_ARCH_QWEN3_LM.into(),
                groups,
                tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; 2],
            }],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint(&href).unwrap());

        let ws = CheckpointWeightStore::new();
        ws.mount(
            CheckpointMount::new("te", ck, "text_encoder")
                .with_hf_llm_aliases()
                .without_lm_head(),
        )
        .unwrap();

        assert!(ws.serves_packed_encoding(WeightEncoding::GgmlQ8_0));
        assert!(ws.serves_packed_encoding(WeightEncoding::GgmlQ4K));

        let emb = ws.resolve("te", "token_embd.weight").unwrap();
        assert_eq!(emb.encoding, WeightEncoding::GgmlQ8_0);
        assert_eq!(emb.shape.as_deref(), Some(&[4, 32][..]));
        assert_eq!(emb.bytes, 136);
        assert_eq!(
            ws.load_weight_bytes("te", "token_embd.weight").unwrap(),
            raw_chunk[..136]
        );

        let gate = ws.resolve("te", "blk.0.ffn_gate.weight").unwrap();
        assert_eq!(gate.encoding, WeightEncoding::GgmlQ4K);
        assert_eq!(gate.shape.as_deref(), Some(&[2, 256][..]));
        assert_eq!(gate.bytes, 288);
        assert_eq!(
            ws.load_weight_bytes("te", "blk.0.ffn_gate.weight").unwrap(),
            raw_chunk[ALIGN as usize..ALIGN as usize + 288]
        );
    }

    #[test]
    fn checkpoint_weight_store_bakes_fp8_and_nvfp4_lora_with_cache_and_still_refuses_ggml() {
        use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
        use crate::exec::adapter_cache::{
            BakedWeightCache, decode_fp8_rowwise_packed, decode_nvfp4_packed,
            encode_fp8_rowwise_packed, encode_nvfp4_packed,
        };

        let (n, k, rank) = (16usize, 64usize, 4usize);
        let base_w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let down: Vec<f32> = (0..rank * k)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.015)
            .collect();
        let up: Vec<f32> = (0..n * rank)
            .map(|i| (((i * 23 + 7) % 43) as f32 - 21.0) * 0.015)
            .collect();

        let fp8_base = encode_fp8_rowwise_packed(&base_w, n, k).unwrap();
        let nvfp4_base = encode_nvfp4_packed(&base_w, n, k).unwrap();

        let delta = LoraLayerDelta::new(
            "proj",
            k,
            n,
            rank,
            8.0,
            down,
            up,
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let lora = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "quant_lora",
            LoraFormat::StandardLora,
            0.5,
            vec![delta],
        )));

        for (enc, base_bytes) in [
            (WeightEncoding::Fp8, fp8_base),
            (WeightEncoding::NvFp4, nvfp4_base),
        ] {
            let store = CheckpointWeightStore::new();
            let cache = Arc::new(BakedWeightCache::new(16 << 20));
            store.attach_baked_cache(Arc::clone(&cache));
            store
                .insert_bytes("model", "proj.weight", [n, k], enc, base_bytes.clone())
                .unwrap();

            let digest = store
                .set_adapters(AdapterOverlay::from_lora_set(Arc::clone(&lora)))
                .unwrap_or_else(|e| panic!("{enc} set_adapters should succeed: {e}"));
            assert_ne!(digest, 0);

            let baked = store.load_weight_bytes("model", "proj.weight").unwrap();
            assert_eq!(baked.len(), base_bytes.len());
            assert_ne!(baked, base_bytes, "{enc} baked weight must differ from base");

            // Decode and ensure all values remain finite.
            let decoded = match enc {
                WeightEncoding::Fp8 => decode_fp8_rowwise_packed(&baked, n, k).unwrap(),
                WeightEncoding::NvFp4 => decode_nvfp4_packed(&baked, n, k).unwrap(),
                _ => unreachable!(),
            };
            assert!(decoded.iter().all(|v| v.is_finite()));

            // Clearing adapters restores exact base bytes.
            store.clear_adapters();
            assert_eq!(
                store.load_weight_bytes("model", "proj.weight").unwrap(),
                base_bytes
            );
        }

        // GGML remains honestly refused before Ready when targeted by a LoRA.
        let ggml_store = CheckpointWeightStore::new();
        ggml_store
            .insert_bytes("model", "proj.weight", [n, k], WeightEncoding::GgmlQ8_0, vec![0u8; n * (k / 32) * 34])
            .unwrap();
        let err = ggml_store
            .set_adapters(AdapterOverlay::from_lora_set(lora))
            .expect_err("GGML LoRA must still be refused");
        assert!(
            err.to_string().contains("ggml_q8_0"),
            "expected ggml refusal, got {err}"
        );
    }

    #[test]
    fn opposing_named_fp8_nvfp4_loras_preserve_small_coeff_and_subset_isolation() {
        use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
        use crate::exec::adapter_cache::{
            BakedWeightCache, decode_fp8_rowwise_packed, decode_nvfp4_packed,
            encode_fp8_rowwise_packed, encode_nvfp4_packed,
        };

        let (n, k) = (16usize, 64usize);
        // Codex #5420 item #1 adversarial control: base row 0 = [1/64, 0, ...], with opposing
        // rank-1 unit deltas on column 1 from separately named overlays "pos" (+1) and "neg" (-1).
        // Repeated per-overlay quantization would scale row 0 to amax=1.0 and erase col 0 (1/64 -> 0);
        // grouped single-refit baking sums +1 + -1 = 0 before quantizing and preserves 1/64!
        let mut base_w = vec![0.0_f32; n * k];
        base_w[0] = 1.0 / 64.0;
        for row in 1..n {
            base_w[row * k] = 0.0625;
        }
        // NVFP4 keeps the scale of the whole weight: no merged value gets larger than the weight's largest was.
        base_w[(n - 1) * k + 2] = 1.0;
        let mut down_pos = vec![0.0_f32; k];
        down_pos[1] = 1.0;
        let mut down_neg = vec![0.0_f32; k];
        down_neg[1] = -1.0;
        let mut up_row0 = vec![0.0_f32; n];
        up_row0[0] = 1.0;

        let make_overlay = |name: &str, down: Vec<f32>| {
            let d = LoraLayerDelta::new(
                "proj",
                k,
                n,
                1,
                1.0,
                down,
                up_row0.clone(),
                None,
                LoraFormat::StandardLora,
            )
            .unwrap();
            AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                LoraAdapter::from_layers(name, LoraFormat::StandardLora, 1.0, vec![d]),
            )))
            .with_slot("model")
        };

        let dora_delta = LoraLayerDelta::new(
            "proj",
            k,
            n,
            1,
            1.0,
            down_pos.clone(),
            up_row0.clone(),
            Some(vec![1.0_f32; n]),
            LoraFormat::Dora,
        )
        .unwrap();
        let dora_overlay = AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
            LoraAdapter::from_layers("dora_bad", LoraFormat::Dora, 1.0, vec![dora_delta]),
        )))
        .with_slot("model");

        for enc in [WeightEncoding::Fp8, WeightEncoding::NvFp4] {
            let base_bytes = match enc {
                WeightEncoding::Fp8 => encode_fp8_rowwise_packed(&base_w, n, k).unwrap(),
                WeightEncoding::NvFp4 => encode_nvfp4_packed(&base_w, n, k).unwrap(),
                _ => unreachable!(),
            };
            let aux_base = base_bytes.clone();
            let store = CheckpointWeightStore::new();
            let cache = Arc::new(BakedWeightCache::new(16 << 20));
            store.attach_baked_cache(Arc::clone(&cache));
            store
                .insert_bytes("model", "proj.weight", [n, k], enc, base_bytes.clone())
                .unwrap();
            store
                .insert_bytes("aux", "proj.weight", [n, k], enc, aux_base.clone())
                .unwrap();

            store
                .push_adapter("pos", make_overlay("pos", down_pos.clone()))
                .unwrap();
            let digest_both = store
                .push_adapter("neg", make_overlay("neg", down_neg.clone()))
                .unwrap();

            // 1. Full opposing stack ("pos" + "neg"): single refit preserves col 0 = 1/64, col 1 = 0!
            let full_bytes = store.load_weight_bytes("model", "proj.weight").unwrap();
            let full_dec = match enc {
                WeightEncoding::Fp8 => decode_fp8_rowwise_packed(&full_bytes, n, k).unwrap(),
                WeightEncoding::NvFp4 => decode_nvfp4_packed(&full_bytes, n, k).unwrap(),
                _ => unreachable!(),
            };
            assert!(
                (full_dec[0] - 1.0 / 64.0).abs() < 1e-4,
                "{enc}: opposing named LoRAs erased col 0 (got {}, expected {})",
                full_dec[0],
                1.0 / 64.0
            );
            assert!(
                full_dec[1].abs() < 1e-4,
                "{enc}: opposing named LoRAs left residual on col 1 (got {})",
                full_dec[1]
            );

            // 2. Disjoint slot "aux" stays untouched by overlays targeting "model".
            assert_eq!(
                store.load_weight_bytes("aux", "proj.weight").unwrap(),
                aux_base
            );

            // 3. Subset selection ("pos" only) applies +1.0 on col 1 cleanly.
            let pos_ref = WeightRef::new("model", "proj.weight", base_bytes.len() as u64, enc)
                .with_adapter_subset(Some(vec!["pos".to_owned()]));
            let pos_bytes = store.load_weight_bytes_for_ref(&pos_ref).unwrap();
            let pos_dec = match enc {
                WeightEncoding::Fp8 => decode_fp8_rowwise_packed(&pos_bytes, n, k).unwrap(),
                WeightEncoding::NvFp4 => decode_nvfp4_packed(&pos_bytes, n, k).unwrap(),
                _ => unreachable!(),
            };
            assert!(
                (pos_dec[1] - 1.0).abs() < 0.05,
                "{enc}: pos-only subset expected ~1.0 on col 1, got {}",
                pos_dec[1]
            );

            // 4. DoRA refusal preserves active stack digest without mutation.
            let err = store
                .push_adapter("dora_bad", dora_overlay.clone())
                .expect_err("DoRA on FP8/NVFP4 must refuse");
            assert!(
                matches!(err, AuthorError::Exec(ExecError::Unsupported { .. })),
                "{enc}: expected ExecError::Unsupported for DoRA, got {err:?}"
            );
            assert_eq!(store.adapter_digest(), digest_both);
        }
    }

    #[test]
    fn mount_cast_slot_lazily_casts_without_double_rounding_and_preserves_filtered_keys() {
        let store = CheckpointWeightStore::new();
        // `1.0009765625` is representable exactly in F16 (`1 + 2^-10`), whereas BF16 rounds it to `1.0`.
        // `100_000.0` overflows F16 to `+Inf` (> 65504), whereas BF16 represents it cleanly!
        let vals = [1.0009765625_f32, -2.5, 100_000.0, 0.125];
        store.insert_f32("vae", "decoder.conv_in.weight", [4], &vals).unwrap();
        store.insert_f32("vae", "bn.running_mean", [4], &vals).unwrap();

        // A slot converted once keeps its weights, and gives a view made before it the checkpoint's own.
        let kept = CheckpointWeightStore::new();
        kept.insert_f32("vae", "decoder.conv_in.weight", [2, 2], &vals).unwrap();
        kept.insert_f32("vae", "bn.running_mean", [4], &vals).unwrap();
        kept.mount_cast_slot("vae_bf16", "vae", WeightEncoding::Bf16, |k| !k.starts_with("bn.")).unwrap();
        kept.convert_slot("vae", WeightEncoding::F16, |k| !k.starts_with("bn.")).unwrap();
        let converted = kept.resolve("vae", "decoder.conv_in.weight").unwrap();
        assert_eq!((converted.encoding, converted.bytes, converted.shape), (WeightEncoding::F16, 8, Some(vec![2, 2])));
        assert_eq!(kept.read_f32("vae", "decoder.conv_in.weight").unwrap()[0], vals[0]);
        assert_eq!(kept.resolve("vae", "bn.running_mean").unwrap().encoding, WeightEncoding::F32);
        assert_eq!(kept.read_f32("vae_bf16", "decoder.conv_in.weight").unwrap()[2], 99_840.0);
        assert!(kept.convert_slot("other", WeightEncoding::F16, |_| true).is_err());

        // Cast primary slot in-place F32 -> F16 (excluding `bn.*`), then build BF16 fallback from it.
        // Because `mount_cast_slot` unwraps `CastDense`, the BF16 fallback casts directly from raw F32
        // and recovers `100_000.0` cleanly instead of seeing F16's `+Inf`!
        store
            .mount_cast_slot("vae", "vae", WeightEncoding::F16, |k| !k.starts_with("bn."))
            .unwrap();
        store
            .mount_cast_slot("vae_bf16", "vae", WeightEncoding::Bf16, |k| !k.starts_with("bn."))
            .unwrap();

        let f16_meta = store.resolve("vae", "decoder.conv_in.weight").unwrap();
        assert_eq!(f16_meta.encoding, WeightEncoding::F16);
        assert_eq!(f16_meta.bytes, 8);
        let f16_vals = store.read_f32("vae", "decoder.conv_in.weight").unwrap();
        assert_eq!(f16_vals[0], 1.0009765625_f32);
        assert!(f16_vals[2].is_infinite(), "100_000 overflows F16");

        let bf16_meta = store.resolve("vae_bf16", "decoder.conv_in.weight").unwrap();
        assert_eq!(bf16_meta.encoding, WeightEncoding::Bf16);
        assert_eq!(bf16_meta.bytes, 8);
        let bf16_vals = store.read_f32("vae_bf16", "decoder.conv_in.weight").unwrap();
        assert!(
            bf16_vals[2].is_finite() && (bf16_vals[2] - 100_000.0).abs() <= 512.0,
            "BF16 fallback must unwrap CastDense to original F32 (got {})",
            bf16_vals[2]
        );

        // Excluded `bn.*` stays F32 in both slots.
        assert_eq!(store.resolve("vae", "bn.running_mean").unwrap().encoding, WeightEncoding::F32);
        assert_eq!(store.resolve("vae_bf16", "bn.running_mean").unwrap().encoding, WeightEncoding::F32);
        assert_eq!(store.read_f32("vae_bf16", "bn.running_mean").unwrap(), vals);
    }

    #[test]
    fn slot_weight_bytes_deduplicates_aliases_packed_companions_and_shadowed_overrides() {
        use tensorfs::format::{
            ALIGN, Body as TBody, Component, ComponentV2, Encoding, GROUP_PINNED_SHARED,
            GlobalScale, GroupKind, GroupMeta, Header, Location, NibbleOrder, Part, ScaleLayout,
            Tensor as TTensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let raw_chunk = vec![0u8; 64 * 1024];
        let chunk_ref = store.put_bytes(&raw_chunk).unwrap();
        let mk_part = |role: &str, dtype: CozyDtype, shape: &[u64], offset: u64| Part {
            role: role.into(),
            dtype: dtype.clone(),
            shape: shape.into(),
            chunk: 0,
            offset,
            length: dtype.byte_len(shape).unwrap(),
        };

        // 1. Multi-alias raw F32 tensor (`blocks.0.base_layer.weight` -> alias `blocks.0.weight`
        //    + custom key-map alias `alias.blocks.0.weight`), 4x4 F32 = 64 B.
        let raw_f32_bytes = 4 * 4 * 4u64;
        // 2. `int8.convrot` PackedEncoded tensor + `.scale` companion (`a.weight` + `a.weight.scale`).
        let p_i8_w = mk_part("weight", CozyDtype::I8, &[4, 256], ALIGN);
        let p_i8_s = mk_part("scale", CozyDtype::F32, &[4], 2 * ALIGN);
        // 3. `nvfp4` PackedEncoded tensor + `.scale` and `.scale_2` companions (`c.weight` + companions).
        let p_fp4_w = mk_part("weight", CozyDtype::F4, &[16, 256], 3 * ALIGN);
        let p_fp4_s = mk_part("scale", CozyDtype::F8_E4M3, &[16, 16], 4 * ALIGN);
        let p_fp4_s2 = mk_part("scale_2", CozyDtype::F32, &[1], 5 * ALIGN);

        let tensors = vec![
            TTensor {
                key: "blocks.0.base_layer.weight".into(),
                dtype: CozyDtype::F32,
                shape: vec![4, 4],
                body: TBody::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: raw_f32_bytes,
                }),
            },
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
                key: "c.weight".into(),
                dtype: CozyDtype::BF16,
                shape: vec![16, 256],
                body: TBody::Encoded {
                    encoding: Encoding::nvfp4(
                        GlobalScale::Multiply,
                        NibbleOrder::LowFirst,
                        ScaleLayout::RowMajor,
                    ),
                    parts: vec![p_fp4_w, p_fp4_s, p_fp4_s2],
                },
            },
        ];
        let comp = Component {
            name: "model".into(),
            tensors,
            ..Default::default()
        };
        let groups = BTreeMap::from([(
            GROUP_PINNED_SHARED,
            GroupMeta {
                kind: GroupKind::PinnedShared,
                aligned_bytes: chunk_ref.length,
            },
        )]);
        let hdr = Header::new_v2(
            vec![chunk_ref],
            None,
            vec![ComponentV2 {
                component: comp,
                arch: "cozy.test.dedup/1".into(),
                groups,
                tensor_groups: vec![GROUP_PINNED_SHARED; 3],
            }],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint(&href).unwrap());

        let ws = CheckpointWeightStore::new();
        ws.mount(
            CheckpointMount::new("model", ck, "model").with_key_map(|k| {
                if k == "blocks.0.weight" {
                    Some("alias.blocks.0.weight".into())
                } else if k == "a.weight" {
                    Some("alias.a.weight".into())
                } else {
                    None
                }
            }),
        )
        .unwrap();

        // Sanity-check that aliases AND companion `.scale`/`.scale_2` entries are genuinely mounted.
        assert!(ws.contains("model", "blocks.0.base_layer.weight"));
        assert!(ws.contains("model", "blocks.0.weight"));
        assert!(ws.contains("model", "alias.blocks.0.weight"));
        assert!(ws.contains("model", "a.weight"));
        assert!(ws.contains("model", "alias.a.weight"));
        assert!(ws.contains("model", "a.weight.scale"));
        assert!(ws.contains("model", "alias.a.weight.scale"));
        assert!(ws.contains("model", "c.weight"));
        assert!(ws.contains("model", "c.weight.scale"));
        assert!(ws.contains("model", "c.weight.scale_2"));

        let a_bytes = ws.resolve("model", "a.weight").unwrap().bytes;
        let c_bytes = ws.resolve("model", "c.weight").unwrap().bytes;

        // (a) Multi-alias keys + (b) PackedEncoded `.scale`/`.scale_2` companions counted ONCE.
        assert_eq!(
            ws.slot_weight_bytes("model"),
            Some(raw_f32_bytes + a_bytes + c_bytes),
            "aliases and PackedEncoded scale/scale_2 companions must not be double-counted"
        );

        // (b2) Lazy `CastDense` slot (`mount_cast_slot`) also deduplicates aliased keys and reports cast bytes.
        ws.mount_cast_slot("model_f16", "model", WeightEncoding::F16, |_| true)
            .unwrap();
        assert_eq!(
            ws.slot_weight_bytes("model_f16"),
            Some(raw_f32_bytes / 2 + a_bytes + c_bytes),
            "CastDense slot must deduplicate aliases and count cast bytes"
        );

        // (c) Overriding ONE alias (`blocks.0.weight` F32 64 B -> BF16 32 B) must shadow sibling
        //     aliases (`blocks.0.base_layer.weight`, `alias.blocks.0.weight`) cleanly!
        let override_bf16_bytes = 4 * 4 * 2u64;
        ws.insert_bf16("model", "blocks.0.weight", [4, 4], &[1.0; 16])
            .unwrap();
        assert_eq!(
            ws.slot_weight_bytes("model"),
            Some(override_bf16_bytes + a_bytes + c_bytes),
            "override on one alias must shadow sibling mounted aliases"
        );

        // (d) Overriding a PackedEncoded tensor (`c.weight`) must shadow its `.scale` & `.scale_2`
        //     companions as well as the packed main entry!
        let c_override_bytes = 16 * 256 * 2u64;
        ws.insert_bf16("model", "c.weight", [16, 256], &vec![0.5; 16 * 256])
            .unwrap();
        assert_eq!(
            ws.slot_weight_bytes("model"),
            Some(override_bf16_bytes + a_bytes + c_override_bytes),
            "override on PackedEncoded weight must shadow its mounted scale/scale_2 companions"
        );
    }
}
