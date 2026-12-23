//! Host-owned TensorFS checkpoint weight store, pre-Ready stacked LoRA/DoRA overlays,
//! per-step dim-0 weight slices, companion quantization scale preservation, and graph manifest
//! derivation (`strassen::author::weights`). Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Component as PathComponent, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard};

use serde::Deserialize;
use tensorfs::format::{
    Body, Dtype as CozyDtype, Location, Metadata, Part, Tensor as CozyTensor, Value as CozyValue,
};
use tensorfs::store::Checkpoint;
use tensorfs::{ExecLayout, GgmlQuant};

use crate::author::gguf::{GgufMetadata, GgufMountOptions, parse_gguf_file};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver, WeightSlot};
use crate::author::pipeline::{decode_f32_slice, encode_f32_slice};
use crate::exec::adapter_cache::{
    BakedWeightCache, BakedWeightKey, DenseWeightSpec, EngineDenseLoraGpuBaker, NVFP4_BLOCK,
    bake_fp8_rowwise_weight_bytes, bake_int8_convrot_weight_bytes, bake_nvfp4_weight_bytes,
    bake_quantized_stack, bake_weight_bytes, compute_adapter_stack_digest, next_source_instance_id,
};
#[cfg(feature = "cuda")]
use crate::exec::adapter_cache::{
    CudaBakeScratchReq, PreallocatedCudaBakeScratch, bake_weight_bytes_with_cuda_scratch,
};
use crate::exec::cuda_backend::{WeightByteSource, WeightSpan};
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

/// Map a HuggingFace / TensorHub LLM / VLM tensor key (optionally prefixed with `text_encoder.`,
/// `language_model.`, `model.language_model.`, `model.visual.`, `visual.`, `mtp.`, or `model.`)
/// to its canonical GGUF logical key:
/// - Text backbone: `token_embd`, `blk.{i}.attn_norm`, `blk.{i}.attn_q/k/v/qkv`,
///   `blk.{i}.attn_q_norm/k_norm`, `blk.{i}.attn_output`, `blk.{i}.ffn_norm/gate/up/down/gate_up`,
///   `output_norm`, `output`.
/// - Qwen3-VL vision tower: `v.patch_embd`, `v.position_embd`, `v.blk.{i}.ln1/ln2/attn_qkv/attn_out/ffn_up/ffn_down`,
///   `v.post_ln`, `mm.fc1/fc2`, `v.deepstack.{k}.norm/fc1/fc2`.
/// - Qwen3.5 hybrid GDN + MTP: `blk.{i}.attn_qkv/attn_gate/attn_qkvz/ssm_beta/ssm_alpha/ssm_ba/ssm_conv1d/ssm_dt.bias/ssm_a_log/ssm_norm/ssm_out`,
///   `mtp.enorm/hnorm/eh_proj/attn_norm/attn_q/k/v/q_norm/k_norm/output/ffn_norm/ffn_gate/up/down/shared_head_norm`.
/// Preserves `.weight`, `.bias`, `.scale`, and `.scale_2` suffixes.
pub fn hf_llm_to_gguf_key(raw: &str) -> Option<String> {
    // Normalize stock `llama.cpp b13235` split 4D vision patch kernel spelling (`v.patch_embd.weight.1`
    // -> `v.patch_embd.1.weight`, `v.patch_embd.weight.0` -> `v.patch_embd.0.weight`).
    if raw == "v.patch_embd.weight.1" {
        return Some("v.patch_embd.1.weight".to_owned());
    }
    if raw == "v.patch_embd.weight.0" {
        return Some("v.patch_embd.0.weight".to_owned());
    }
    let (stem, suffix) = split_weight_suffix(raw);
    let (core, stripped) = strip_hf_llm_prefixes(stem);

    // 1. Qwen3-VL vision tower (`visual.*` / `model.visual.*` / `text_encoder.model.visual.*`).
    if let Some(vis) = core.strip_prefix("visual.") {
        let mapped_stem = match vis {
            "patch_embed.proj" => "v.patch_embd".to_owned(),
            "pos_embed" => "v.position_embd".to_owned(),
            "merger.norm" | "merger.ln_q" => "v.post_ln".to_owned(),
            "merger.linear_fc1" | "merger.mlp.0" => "mm.fc1".to_owned(),
            "merger.linear_fc2" | "merger.mlp.2" => "mm.fc2".to_owned(),
            _ => {
                if let Some(after_blk) = vis.strip_prefix("blocks.") {
                    let (idx, sub) = after_blk.split_once('.')?;
                    if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
                        return None;
                    }
                    let mapped_sub = match sub {
                        "norm1" => "ln1",
                        "norm2" => "ln2",
                        "attn.qkv" => "attn_qkv",
                        "attn.proj" => "attn_out",
                        "mlp.linear_fc1" | "mlp.fc1" => "ffn_up",
                        "mlp.linear_fc2" | "mlp.fc2" => "ffn_down",
                        _ => return None,
                    };
                    format!("v.blk.{idx}.{mapped_sub}")
                } else if let Some(after_ds) = vis.strip_prefix("deepstack_merger_list.") {
                    let (idx, sub) = after_ds.split_once('.')?;
                    if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
                        return None;
                    }
                    let mapped_sub = match sub {
                        "norm" => "norm",
                        "linear_fc1" | "mlp.0" => "fc1",
                        "linear_fc2" | "mlp.2" => "fc2",
                        _ => return None,
                    };
                    format!("v.deepstack.{idx}.{mapped_sub}")
                } else {
                    return None;
                }
            }
        };
        let mapped = format!("{mapped_stem}{suffix}");
        return (mapped != raw).then_some(mapped);
    }

    // 2. Qwen3.5 NextN MTP draft head (`mtp.*`).
    if let Some(mtp) = core.strip_prefix("mtp.") {
        let mapped_stem = match mtp {
            "pre_fc_norm_embedding" => "mtp.enorm",
            "pre_fc_norm_hidden" => "mtp.hnorm",
            "fc" => "mtp.eh_proj",
            "norm" => "mtp.shared_head_norm",
            "layers.0.input_layernorm" => "mtp.attn_norm",
            "layers.0.self_attn.q_proj" => "mtp.attn_q",
            "layers.0.self_attn.k_proj" => "mtp.attn_k",
            "layers.0.self_attn.v_proj" => "mtp.attn_v",
            "layers.0.self_attn.qkv_proj" => "mtp.attn_qkv",
            "layers.0.self_attn.q_norm" => "mtp.attn_q_norm",
            "layers.0.self_attn.k_norm" => "mtp.attn_k_norm",
            "layers.0.self_attn.o_proj" => "mtp.attn_output",
            "layers.0.post_attention_layernorm" => "mtp.ffn_norm",
            "layers.0.mlp.gate_proj" => "mtp.ffn_gate",
            "layers.0.mlp.up_proj" => "mtp.ffn_up",
            "layers.0.mlp.down_proj" => "mtp.ffn_down",
            _ => return None,
        };
        let mapped = format!("{mapped_stem}{suffix}");
        return (mapped != raw).then_some(mapped);
    }

    // 3. Text backbone (`embed_tokens`, `layers.{i}.*` including Qwen3.5 `linear_attn.*` and
    //    Qwen4Exp `hc_*`/`indexer.*`/`ple.*`/MoE, `norm`, `output_hc_*`, `lm_head`).
    let mapped_stem = match core {
        "embed_tokens" => "token_embd".to_owned(),
        "embed_tokens_per_layer" | "engram_embd" | "ple_embed" => {
            "per_layer_token_embd".to_owned()
        }
        "per_layer_token_embd_scale" => return Some("per_layer_token_embd.scale".to_owned()),
        "norm" => "output_norm".to_owned(),
        "output_hc.norm" => "output_hc_norm".to_owned(),
        "output_hc.down" => "output_hc_down".to_owned(),
        "output_hc.up" => "output_hc_up".to_owned(),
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
                    // MoE & shared expert projections (Qwen3.5-MoE / Qwen4Exp)
                    "mlp.gate" => "ffn_gate_inp",
                    "mlp.experts.gate_proj" => "ffn_gate_exps",
                    "mlp.experts.up_proj" => "ffn_up_exps",
                    "mlp.experts.down_proj" => "ffn_down_exps",
                    "mlp.shared_expert.gate_proj" => "ffn_gate_shexp",
                    "mlp.shared_expert.up_proj" => "ffn_up_shexp",
                    "mlp.shared_expert.down_proj" => "ffn_down_shexp",
                    "mlp.shared_expert_gate" => "ffn_gate_inp_shexp",
                    // Qwen4Exp Hyper-Connections (`hc_attn`, `hc_ffn`)
                    "hc_attn.norm" => "hc_attn_norm",
                    "hc_attn.down_inject" => "hc_attn_down_inject",
                    "hc_attn.down" => "hc_attn_down",
                    "hc_attn.inject" => "hc_attn_inject",
                    "hc_attn.up" => "hc_attn_up",
                    "hc_ffn.norm" => "hc_ffn_norm",
                    "hc_ffn.down_inject" => "hc_ffn_down_inject",
                    "hc_ffn.down" => "hc_ffn_down",
                    "hc_ffn.inject" => "hc_ffn_inject",
                    "hc_ffn.up" => "hc_ffn_up",
                    // Qwen4Exp QSA indexer
                    "self_attn.indexer_q_proj" | "self_attn.indexer.q_proj" => "indexer.q_proj",
                    "self_attn.indexer_k_proj" | "self_attn.indexer.k_proj" => "indexer.k_proj",
                    "self_attn.indexer_q_norm" | "self_attn.indexer.q_norm" => "indexer.q_norm",
                    "self_attn.indexer_k_norm" | "self_attn.indexer.k_norm" => "indexer.k_norm",
                    // Qwen4Exp Per-Layer Embedding (PLE)
                    "ple.key" => "ple_key",
                    "ple.value" => "ple_value",
                    "ple.norm_key" => "ple_norm_key",
                    "ple.norm_query" => "ple_norm_query",
                    "ple.norm_conv" => "ple_norm_conv",
                    "ple.conv1d" => "ple_conv1d",
                    // Qwen3.5 / Qwen4 Gated DeltaNet (`linear_attn.*`)
                    "linear_attn.in_proj_qkv" => "attn_qkv",
                    "linear_attn.in_proj_z" => "attn_gate",
                    "linear_attn.in_proj_qkvz" => "attn_qkvz",
                    "linear_attn.in_proj_b" => "ssm_beta",
                    "linear_attn.in_proj_a" => "ssm_alpha",
                    "linear_attn.in_proj_ba" => "ssm_ba",
                    "linear_attn.conv1d" => "ssm_conv1d",
                    "linear_attn.dt_bias" => "ssm_dt.bias",
                    "linear_attn.A_log" => "ssm_a_log",
                    "linear_attn.norm" => "ssm_norm",
                    "linear_attn.out_proj" => "ssm_out",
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
                            | "output_hc_norm"
                            | "output_hc_down"
                            | "output_hc_up"
                            | "per_layer_token_embd"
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
        return bake_int8_convrot_weight_bytes(
            loras, module_key, base_bytes, out_f, in_f, None, None,
        )
        .map(|(b, _)| b)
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
        return bake_fp8_rowwise_weight_bytes(
            loras, module_key, base_bytes, out_f, in_f, None, None,
        )
        .map(|(b, _)| b)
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
        return bake_nvfp4_weight_bytes(loras, module_key, base_bytes, out_f, in_f, None, None)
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
    /// Pre-widened canonical FP32 quantization scale cached once across repeated uploads (`var-051`).
    widened_cache: Arc<OnceLock<Arc<Vec<u8>>>>,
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
    slot_components: BTreeMap<String, String>,
    slot_revisions: BTreeMap<String, u64>,
    slot_adapter_digests: BTreeMap<String, [u8; 32]>,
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

fn lora_format_tag(fmt: crate::v1::adapter::LoraFormat) -> u64 {
    match fmt {
        crate::v1::adapter::LoraFormat::StandardLora => 1,
        crate::v1::adapter::LoraFormat::DiffusersLora => 2,
        crate::v1::adapter::LoraFormat::LycorisLoha => 3,
        crate::v1::adapter::LoraFormat::LycorisLokr => 4,
        crate::v1::adapter::LoraFormat::Dora => 5,
        crate::v1::adapter::LoraFormat::MiniMaxPlate => 6,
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
        let mut unique_jobs: Vec<((usize, String, String), crate::v1::adapter::LoraDelta<'_>)> =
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
        let hash_delta = |d: &crate::v1::adapter::LoraDelta<'_>| -> [u8; 32] {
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
            slot_components: BTreeMap::new(),
            slot_revisions: BTreeMap::new(),
            slot_adapter_digests: BTreeMap::new(),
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
        if matches!(entry.meta.encoding, WeightEncoding::Fp8 | WeightEncoding::NvFp4)
            && deltas.iter().any(|d| d.dora_magnitude.is_some())
        {
            return Err(AuthorError::Exec(ExecError::Unsupported {
                context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                detail: format!(
                    "{}DoRA baking for '{slot}:{key}' ({}) is unsupported before Ready",
                    if is_cuda_bake { "CUDA GPU " } else { "" },
                    entry.meta.encoding,
                ),
            }));
        }
        #[cfg(feature = "cuda")]
        if is_cuda_bake && let Some(eng) = st.bake_engine.as_deref() {
            match entry.meta.encoding {
                WeightEncoding::Int8
                    if eng
                        .cuda_inner()
                        .is_ok_and(|c| !c.ops().has_lora_bake_int8_convrot()) =>
                {
                    return Err(AuthorError::Exec(ExecError::Unsupported {
                        context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                        detail: format!(
                            "loaded CUDA kernel sidecar does not export lora_bake_int8_hadamard for '{slot}:{key}'"
                        ),
                    }));
                }
                WeightEncoding::Fp8
                    if eng
                        .cuda_inner()
                        .is_ok_and(|c| !c.ops().has_lora_bake_fp8_rowwise()) =>
                {
                    return Err(AuthorError::Exec(ExecError::Unsupported {
                        context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                        detail: format!(
                            "loaded CUDA kernel sidecar does not export lora_bake_fp8_rowwise for '{slot}:{key}'"
                        ),
                    }));
                }
                WeightEncoding::NvFp4
                    if eng
                        .cuda_inner()
                        .is_ok_and(|c| !c.ops().has_lora_bake_nvfp4()) =>
                {
                    return Err(AuthorError::Exec(ExecError::Unsupported {
                        context: format!("CheckpointWeightStore::set_adapters({slot}:{key})"),
                        detail: format!(
                            "loaded CUDA kernel sidecar does not export lora_bake_nvfp4 for '{slot}:{key}'"
                        ),
                    }));
                }
                _ => {}
            }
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
                let dst = &mut packed[p.offset..p.offset + p.dst_bytes];
                if p.widen_to_f32 {
                    let widened = get_or_widen_scale(checkpoint, p, ctx)?;
                    dst.copy_from_slice(&widened);
                } else {
                    let raw = read_location(checkpoint, p.location, &format!("{ctx}({})", p.role))?;
                    if raw.len() != p.dst_bytes {
                        return Err(ExecError::ByteLengthMismatch {
                            context: format!("{ctx}({})", p.role),
                            expected: p.dst_bytes,
                            actual: raw.len(),
                        });
                    }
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
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_exact_at(&mut buf, *offset).map_err(|e| ExecError::Backend {
                    context: ctx.into(),
                    detail: format!(
                        "read {length} B at offset {offset} from '{}': {e}",
                        path.display()
                    ),
                })?;
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = file.try_clone().map_err(|e| ExecError::Backend {
                    context: ctx.into(),
                    detail: format!("clone weight shard '{}': {e}", path.display()),
                })?;
                f.seek(SeekFrom::Start(*offset))
                    .map_err(|e| ExecError::Backend {
                        context: ctx.into(),
                        detail: format!(
                            "seek weight shard '{}' to offset {offset}: {e}",
                            path.display()
                        ),
                    })?;
                f.read_exact(&mut buf).map_err(|e| ExecError::Backend {
                    context: ctx.into(),
                    detail: format!(
                        "read {length} B at offset {offset} from '{}': {e}",
                        path.display()
                    ),
                })?;
            }
            Ok(buf)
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
    /// Cached read-only chunk file handles `(checkpoint_sha256, chunk_idx) -> Arc<File>`
    /// verified once against `chunk.length` so single-span TensorFS tensors stream straight into
    /// `PinnedDmaRing::upload_file_slice` without per-tensor `File::open` or intermediate `Vec<u8>`.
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
    ) -> Option<Vec<(Arc<File>, u64, usize)>> {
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
            let cache_key = (checkpoint.id().sha256.clone(), span.chunk);
            let cached = self
                .chunk_file_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&cache_key)
                .cloned();
            let file = if let Some(f) = cached {
                f
            } else {
                let path = checkpoint.chunk_path(span.chunk);
                let expected_chunk_len =
                    checkpoint.header().chunks.get(span.chunk).map(|c| c.length);
                let f = File::open(&path).ok()?;
                let meta = f.metadata().ok()?;
                if expected_chunk_len.is_some_and(|exp| meta.len() != exp) {
                    return None;
                }
                let arc_f = Arc::new(f);
                let mut cache = self
                    .chunk_file_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                cache.entry(cache_key).or_insert_with(|| Arc::clone(&arc_f));
                arc_f
            };
            out.push((file, span.start, len_usize));
        }
        Some(out)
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
            st.slot_components
                .insert(mount.slot.clone(), mount.component.clone());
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
            self.prebake_all_if_fit()?;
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
            self.prebake_all_if_fit()?;
        }
        Ok(mounted_tensors)
    }

    /// Mount a standalone GGUF v2/v3 file lazily into `slot`, reading ONLY metadata KVs and the
    /// tensor directory at mount time and loading exact `FileSlice` tensor payloads on demand.
    ///
    /// Supports `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_K` tensors (failing loudly with a typed
    /// error on any unfiltered unsupported GGML tensor type) and returns the extracted
    /// [`GgufMetadata`] (architecture parameters, tokenizer vocab/merges/chat_template).
    pub fn mount_gguf_file(
        &self,
        slot: impl Into<String>,
        path: impl AsRef<Path>,
        opts: GgufMountOptions,
    ) -> AuthorResult<GgufMetadata> {
        let path = Arc::new(path.as_ref().to_path_buf());
        let (meta, tensors) = parse_gguf_file(&path)?;
        self.mount_gguf_parsed(slot.into(), path, meta, tensors, opts)
    }

    /// Mount a separate `mmproj*.gguf` multimodal vision projector file lazily into `slot`
    /// (used alongside Qwen3-VL / Qwen3.5 GGUF text models), validating that the file carries
    /// vision projector metadata (`general.architecture == "clip"` or `clip.*` keys) before
    /// mutating the store.
    pub fn mount_gguf_mmproj_file(
        &self,
        slot: impl Into<String>,
        path: impl AsRef<Path>,
        opts: GgufMountOptions,
    ) -> AuthorResult<GgufMetadata> {
        let path = Arc::new(path.as_ref().to_path_buf());
        let (meta, tensors) = parse_gguf_file(&path)?;
        let is_mmproj = meta.architecture.eq_ignore_ascii_case("clip")
            || meta.kv.keys().any(|k| k.starts_with("clip."));
        if !is_mmproj {
            return Err(AuthorError::InvalidOp {
                op: format!(
                    "CheckpointWeightStore::mount_gguf_mmproj_file('{}')",
                    path.display()
                ),
                detail: format!(
                    "expected mmproj vision GGUF (general.architecture='clip' or clip.* metadata), got architecture='{}'",
                    meta.architecture
                ),
            });
        }
        self.mount_gguf_parsed(slot.into(), path, meta, tensors, opts)
    }

    fn mount_gguf_parsed(
        &self,
        slot: String,
        path: Arc<PathBuf>,
        meta: GgufMetadata,
        tensors: Vec<crate::author::gguf::ParsedGgufTensor>,
        opts: GgufMountOptions,
    ) -> AuthorResult<GgufMetadata> {
        let gguf_file = Arc::new(File::open(path.as_ref()).map_err(|e| {
            AuthorError::InvalidOp {
                op: format!("CheckpointWeightStore::mount_gguf_file('{}')", path.display()),
                detail: format!("open GGUF file: {e}"),
            }
        })?);
        let mut prepared = Vec::with_capacity(tensors.len());

        for t in tensors {
            if let Some(ref filter) = opts.key_filter
                && !filter(&t.name)
            {
                continue;
            }
            let mut logical_keys = vec![t.name.clone()];
            // Always normalize stock `llama.cpp b13235` split temporal patch embedding kernel
            // names (`v.patch_embd.weight.1` -> `v.patch_embd.1.weight`) at GGUF import.
            if t.name == "v.patch_embd.weight.1"
                && !logical_keys.iter().any(|k| k == "v.patch_embd.1.weight")
            {
                logical_keys.push("v.patch_embd.1.weight".to_owned());
            } else if t.name == "v.patch_embd.weight.0"
                && !logical_keys.iter().any(|k| k == "v.patch_embd.0.weight")
            {
                logical_keys.push("v.patch_embd.0.weight".to_owned());
            }
            if let Some(ref mapper) = opts.key_map
                && let Some(mapped) = mapper(&t.name)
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
            if let Some(ref prefix) = opts.key_prefix {
                for key in &mut logical_keys {
                    *key = format!("{prefix}{key}");
                }
            }
            let encoding = t.encoding.ok_or_else(|| AuthorError::InvalidOp {
                op: format!("CheckpointWeightStore::mount_gguf_file('{}')", path.display()),
                detail: format!(
                    "tensor '{}': unsupported GGML type {} ({}); supported GGUF encodings are F32, F16, BF16, Q8_0, and Q4_K",
                    t.name, t.ggml_type_name, t.ggml_type
                ),
            })?;
            let entry = WeightEntry {
                meta: WeightMeta::new(t.byte_len as u64, encoding).with_shape(t.shape),
                source: EntrySource::FileSlice {
                    path: Arc::clone(&path),
                    file: Arc::clone(&gguf_file),
                    offset: t.file_offset,
                    length: t.byte_len,
                },
                encoded_meta: None,
            };
            for (idx, logical) in logical_keys.into_iter().enumerate() {
                prepared.push((logical, entry.clone(), idx == 0));
            }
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
            self.prebake_all_if_fit()?;
        }
        Ok(meta)
    }

    /// Return a histogram of registered [`WeightEncoding`]s for `slot` (host diagnostics only).
    pub fn slot_weight_encodings(&self, slot: &str) -> BTreeMap<WeightEncoding, usize> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut counts = BTreeMap::new();
        for ((s, k), entry) in st.overrides.iter().chain(
            st.entries
                .iter()
                .filter(|(k, _)| !st.overrides.contains_key(*k)),
        ) {
            if s == slot && !k.ends_with(".scale") && !k.ends_with(".scale_2") {
                *counts.entry(entry.meta.encoding).or_insert(0) += 1;
            }
        }
        counts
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
    /// mutation, revision bump, or cache invalidation. If GPU prebake fails, adapters, companion
    /// slot overrides, slot registration, per-slot revision, and store revision all roll back
    /// atomically (including on a failed first activation when no prior companion overrides exist).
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

        let (
            prev_adapters,
            prev_digest,
            prev_digest_256,
            prev_slot_adapter_digests,
            prev_window,
            prev_revision,
            prev_slot_state,
            slot_changed,
            digest,
            cache,
            has_active,
        ) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            let active: Vec<(String, AdapterOverlay)> =
                stack.into_iter().filter(|(_, ov)| !ov.is_empty()).collect();
            for (_, ov) in &active {
                validate_overlay(&st, ov)?;
            }
            let prev_adapters = st.adapters.clone();
            let prev_digest = self.adapter_digest.load(Ordering::Acquire);
            let prev_digest_256 = st.adapter_digest_256;
            let prev_slot_adapter_digests = st.slot_adapter_digests.clone();
            let prev_window = st.prepared_streaming_window.clone();
            let prev_revision = self.revision.load(Ordering::Acquire);

            let (prev_slot_state, slot_changed) = if let Some((slot, maybe_prepared)) =
                prepared_slices
            {
                let prev_had_slot = st.slots.contains(slot);
                let prev_slot_rev = st.slot_revisions.get(slot).copied();
                let prev_overrides: Vec<((String, String), WeightEntry)> = st
                    .overrides
                    .iter()
                    .filter(|((s, _), _)| s == slot)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let had_prev_overrides = !prev_overrides.is_empty();
                st.overrides.retain(|(s, _), _| s != slot);
                let changed = match maybe_prepared {
                    Some(prepared) => {
                        st.slots.insert(slot.to_owned());
                        for (k, e) in prepared {
                            st.overrides.insert((slot.to_owned(), k), e);
                        }
                        true
                    }
                    None => {
                        let has_base_entries = st.entries.keys().any(|(s, _)| s == slot);
                        if !has_base_entries {
                            st.slots.remove(slot);
                        }
                        had_prev_overrides
                    }
                };
                if changed {
                    st.bump_slot_revision(slot);
                    self.revision.fetch_add(1, Ordering::AcqRel);
                }
                (
                    Some((slot.to_owned(), prev_had_slot, prev_slot_rev, prev_overrides)),
                    changed,
                )
            } else {
                (None, false)
            };

            let digest_256 = stack_digest_256(&active);
            let digest = digest_64_from_256(digest_256);
            self.lora_epoch.fetch_add(1, Ordering::AcqRel);
            st.adapters = active;
            st.adapter_digest_256 = digest_256;
            st.recompute_slot_adapter_digests();
            st.prepared_streaming_window = None;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            (
                prev_adapters,
                prev_digest,
                prev_digest_256,
                prev_slot_adapter_digests,
                prev_window,
                prev_revision,
                prev_slot_state,
                slot_changed,
                digest,
                cache,
                !st.adapters.is_empty(),
            )
        };
        if has_active {
            if let Err(err) = self.prebake_all_if_fit() {
                // A8: atomic rollback — restore previous adapters, companion slot overrides, slot
                // membership, per-slot revision, and store revision cleanly on bake failure.
                let restore_active = {
                    let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                    let rollback_epoch = self
                        .lora_epoch
                        .fetch_add(1, Ordering::AcqRel)
                        .wrapping_add(1);
                    if let Some((slot, prev_had_slot, prev_slot_rev, prev_overrides)) =
                        prev_slot_state
                    {
                        st.overrides.retain(|(s, _), _| s != &slot);
                        for (k, v) in prev_overrides {
                            st.overrides.insert(k, v);
                        }
                        if prev_had_slot {
                            st.slots.insert(slot.clone());
                        } else {
                            st.slots.remove(&slot);
                        }
                        match prev_slot_rev {
                            Some(r) => {
                                st.slot_revisions.insert(slot, r);
                            }
                            None => {
                                st.slot_revisions.remove(&slot);
                            }
                        }
                        self.revision.store(prev_revision, Ordering::Release);
                    }
                    let rev = self.revision.load(Ordering::Acquire);
                    st.adapters = prev_adapters;
                    st.adapter_digest_256 = prev_digest_256;
                    st.slot_adapter_digests = prev_slot_adapter_digests;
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
                    if let Err(restore_err) = self.prebake_all_if_fit() {
                        tracing::warn!(
                            error = %restore_err,
                            "CheckpointWeightStore rollback re-prebake failed; restored adapters will bake lazily on next run"
                        );
                    }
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
            if slot_changed || prev_digest != 0 {
                cache.invalidate_source(self.source_id);
            }
        }
        Ok(digest)
    }

    pub fn push_adapter(
        &self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> AuthorResult<u64> {
        let (name, ov) = (name.into(), overlay.into());
        let (
            prev_adapters,
            prev_digest,
            prev_digest_256,
            prev_slot_adapter_digests,
            prev_window,
            digest,
            cache,
            has_active,
        ) = {
            let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
            validate_overlay(&st, &ov)?;
            let prev_adapters = st.adapters.clone();
            let prev_digest = self.adapter_digest.load(Ordering::Acquire);
            let prev_digest_256 = st.adapter_digest_256;
            let prev_slot_adapter_digests = st.slot_adapter_digests.clone();
            let prev_window = st.prepared_streaming_window.clone();
            if ov.is_empty() {
                st.adapters.retain(|(n, _)| n != &name);
            } else if let Some(slot) = st.adapters.iter_mut().find(|(n, _)| n == &name) {
                slot.1 = ov;
            } else {
                st.adapters.push((name, ov));
            }
            let digest_256 = stack_digest_256(&st.adapters);
            let digest = digest_64_from_256(digest_256);
            self.lora_epoch.fetch_add(1, Ordering::AcqRel);
            st.adapter_digest_256 = digest_256;
            st.recompute_slot_adapter_digests();
            st.prepared_streaming_window = None;
            self.adapter_digest.store(digest, Ordering::Release);
            let cache = Arc::clone(&st.baked_cache);
            (
                prev_adapters,
                prev_digest,
                prev_digest_256,
                prev_slot_adapter_digests,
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
                    st.slot_adapter_digests = prev_slot_adapter_digests;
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
            let digest_256 = stack_digest_256(&st.adapters);
            let digest = digest_64_from_256(digest_256);
            let epoch = self
                .lora_epoch
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            let rev = self.revision.load(Ordering::Acquire);
            st.adapter_digest_256 = digest_256;
            st.recompute_slot_adapter_digests();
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
            st.slot_adapter_digests.clear();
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
                #[cfg(feature = "cuda")]
                let mut refit_rank = 0usize;
                for ov in &matching_overlays {
                    #[cfg(feature = "cuda")]
                    if is_cuda_bake {
                        let deltas = ov.loras.deltas_for(mk);
                        let out_f = deltas[0].out_features;
                        let in_f = deltas[0].in_features;
                        // A single scale refit needs the combined rank across
                        // overlays. Other lanes reuse the buffers per overlay.
                        let refit = matches!(
                            entry.meta.encoding,
                            WeightEncoding::Fp8 | WeightEncoding::NvFp4
                        );
                        let initial = if refit { refit_rank } else { 0 };
                        let total_rank = deltas.iter().try_fold(initial, |rank, d| {
                            rank.checked_add(d.rank).ok_or_else(|| ExecError::Unsupported {
                                context: format!("prepare_adapters({}:{})", w.slot, w.key),
                                detail: "stacked adapter rank overflow".into(),
                            })
                        })?;
                        if refit {
                            refit_rank = total_rank;
                        }
                        let up_b = out_f.saturating_mul(total_rank).saturating_mul(4);
                        let down_b = total_rank.saturating_mul(in_f).saturating_mul(4);
                        max_scratch_req.up_bytes = max_scratch_req.up_bytes.max(up_b);
                        max_scratch_req.down_bytes = max_scratch_req.down_bytes.max(down_b);
                        if deltas.iter().any(|d| d.dora_magnitude.is_some()) {
                            max_scratch_req.row_gain_bytes =
                                max_scratch_req.row_gain_bytes.max(out_f.saturating_mul(4));
                        }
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
                            WeightEncoding::Int8 | WeightEncoding::Fp8 => {
                                let packed_b = usize::try_from(entry.meta.bytes).unwrap_or(0);
                                max_scratch_req.raw_bytes = max_scratch_req.raw_bytes.max(packed_b);
                                max_scratch_req.dst_packed_bytes =
                                    max_scratch_req.dst_packed_bytes.max(packed_b);
                            }
                            WeightEncoding::NvFp4 => {
                                let packed_b = usize::try_from(entry.meta.bytes).unwrap_or(0);
                                max_scratch_req.raw_bytes = max_scratch_req.raw_bytes.max(packed_b);
                                max_scratch_req.dst_packed_bytes =
                                    max_scratch_req.dst_packed_bytes.max(packed_b);
                                max_scratch_req.amax_scratch_bytes =
                                    max_scratch_req.amax_scratch_bytes.max(256);
                            }
                            _ => {}
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    let _ = (ov, is_cuda_bake);
                }
                let subset_digest_256 = if w.adapter_subset.is_none() {
                    st.adapter_digest_256
                } else {
                    stack_digest_256(&effective)
                };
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
                #[cfg(feature = "cuda")]
                max_scratch_req,
            }
        };

        if snap.work.is_empty() {
            return Ok(());
        }

        // Hold plan hits through publication. This prevents a miss from evicting
        // an earlier hit and also excludes those hits from the available budget.
        let mut prepared_allowed = BTreeSet::new();
        let mut held = Vec::new();
        let mut to_bake = Vec::new();
        let mut missing = 0usize;
        for item in snap.work {
            prepared_allowed.insert((item.slot.clone(), item.key.clone(), item.subset.clone()));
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
            if let Some(bytes) = snap.baked_cache.get(&bkey) {
                held.push((bkey, bytes));
            } else {
                missing = missing
                    .saturating_add(usize::try_from(item.entry.meta.bytes).unwrap_or(usize::MAX));
                to_bake.push((item, bkey));
            }
        }

        let room = snap.baked_cache.available_for_misses();
        let maximum = snap.baked_cache.max_bytes();
        let mut streaming_window_mode = missing > room
            && !snap
                .baked_cache
                .try_grow_for_plan(maximum.saturating_add(missing - room));
        if streaming_window_mode {
            if !require_fit {
                // Opportunistic whole-store bake defers to plan-scoped admission.
                return Ok(());
            }
            held.clear();
            let capacity = snap.baked_cache.available_for_misses();
            for (item, _) in &to_bake {
                let bytes = item.entry.meta.bytes;
                if bytes <= maximum as u64 && bytes > capacity as u64 {
                    return Err(ExecError::OutOfMemory {
                        location: "prepare_adapters: host cache borrowers".into(),
                        requested_bytes: bytes,
                        available_bytes: capacity as u64,
                    });
                }
            }
            // Preserve hits in the initial window. Remaining approved entries
            // refill on demand using the same preallocated scratch.
            let mut remaining = room as u64;
            to_bake.retain(|(item, _)| {
                if item.entry.meta.bytes > remaining {
                    return false;
                }
                remaining -= item.entry.meta.bytes;
                true
            });
        }

        // Only allocate reusable CUDA bake scratch + pinned host staging when at least one weight
        // actually misses `BakedWeightCache` (or streaming window refills on demand), avoiding
        // ~327 ms/step `cuMemHostAlloc`/`cudaMallocAsync` churn on warm `PartialResidentPin` steps.
        #[cfg(feature = "cuda")]
        let use_cuda_scratch = if let Some(eng) = snap.bake_engine.as_deref()
            && eng.is_cuda()
            && (streaming_window_mode || !to_bake.is_empty())
        {
            let mut sc = snap.cuda_scratch.lock().unwrap_or_else(|e| e.into_inner());
            sc.ensure_capacity(eng, snap.max_scratch_req)?;
            true
        } else {
            false
        };

        let scratch_ref = BakeScratchRef {
            #[cfg(feature = "cuda")]
            cuda_scratch: use_cuda_scratch.then_some(&snap.cuda_scratch),
            #[cfg(not(feature = "cuda"))]
            _phantom: std::marker::PhantomData,
        };

        const BAKE_READ_BATCH_MAX_ITEMS: usize = 16;
        const BAKE_READ_BATCH_MAX_BYTES: u64 = 256 * 1024 * 1024;
        let mut batches: Vec<(usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        while cursor < to_bake.len() {
            let mut batch_end = cursor;
            let mut batch_bytes = 0u64;
            while batch_end < to_bake.len()
                && (batch_end - cursor) < BAKE_READ_BATCH_MAX_ITEMS
                && (batch_end == cursor
                    || batch_bytes.saturating_add(to_bake[batch_end].0.entry.meta.bytes)
                        <= BAKE_READ_BATCH_MAX_BYTES)
            {
                batch_bytes = batch_bytes.saturating_add(to_bake[batch_end].0.entry.meta.bytes);
                batch_end += 1;
            }
            batches.push((cursor, batch_end));
            cursor = batch_end;
        }

        // Overlap batch `i+1` parallel checkpoint reads on a scoped helper thread while the GPU
        // bakes batch `i`. Under live container/multi-process host RAM pressure, stop pre-baking
        // early and switch cleanly into `streaming_window_mode` (on-demand GPU bake right before
        // each weight's H2D upload, avoiding duplicate host copies across concurrent ranks).
        let check_live_host_pressure = snap.baked_cache.has_dynamic_host_ceiling();
        std::thread::scope(|scope| -> Result<(), ExecError> {
            let mut cur_loaded: Option<Vec<Vec<u8>>> = None;
            for b_idx in 0..batches.len() {
                if check_live_host_pressure
                    && !varena::live_host_admission_allows(BAKE_READ_BATCH_MAX_BYTES as usize)
                {
                    streaming_window_mode = true;
                    held.clear();
                    break;
                }
                let (s0, e0) = batches[b_idx];
                let slice = &to_bake[s0..e0];
                let raw_batch = match cur_loaded.take() {
                    Some(b) => b,
                    None => {
                        let refs: Vec<&WeightEntry> = slice.iter().map(|(it, _)| &it.entry).collect();
                        batch_load_raw_entries(&refs)?
                    }
                };
                let next_handle = batches.get(b_idx + 1).and_then(|&(ns, ne)| {
                    if check_live_host_pressure
                        && !varena::live_host_admission_allows(
                            (BAKE_READ_BATCH_MAX_BYTES as usize).saturating_mul(2),
                        )
                    {
                        return None;
                    }
                    let next_slice = &to_bake[ns..ne];
                    Some(scope.spawn(move || {
                        let refs: Vec<&WeightEntry> =
                            next_slice.iter().map(|(it, _)| &it.entry).collect();
                        batch_load_raw_entries(&refs)
                    }))
                });
                let bake_res: Result<(), ExecError> = (|| {
                    for ((item, bkey), raw_bytes) in slice.iter().zip(raw_batch.into_iter()) {
                        let mk = item.key.strip_suffix(".weight").expect("filtered above");
                        let ctx = format!("{}:{}", item.slot, item.key);
                        let payload = snap.baked_cache.get_or_bake_checked(
                            bkey.clone(),
                            || self.revision() == snap.rev && self.lora_epoch() == snap.epoch,
                            || {
                                bake_raw_bytes_with_adapters(
                                    raw_bytes,
                                    item.entry.meta.encoding,
                                    &item.slot,
                                    mk,
                                    &ctx,
                                    &item.effective_adapters,
                                    snap.bake_engine.as_deref(),
                                    scratch_ref,
                                )
                            },
                        )?;
                        if !streaming_window_mode {
                            held.push((bkey.clone(), payload));
                        }
                    }
                    Ok(())
                })();
                let next_loaded = match next_handle {
                    Some(h) => Some(h.join().map_err(|_| ExecError::Backend {
                        context: "bake_refs_into_cache".into(),
                        detail: "prefetch thread panicked".into(),
                    })?),
                    None => None,
                };
                bake_res?;
                if let Some(res) = next_loaded {
                    cur_loaded = Some(res?);
                }
            }
            Ok(())
        })?;

        if !streaming_window_mode && !snap.baked_cache.contains_all(&held) {
            return Err(ExecError::Backend {
                context: "prepare_adapters".into(),
                detail: "prepared adapter binding invalidated during bake".into(),
            });
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        if self.revision() != snap.rev
            || self.lora_epoch() != snap.epoch
            || !Arc::ptr_eq(&st.baked_cache, &snap.baked_cache)
        {
            return Err(ExecError::Backend {
                context: "prepare_adapters".into(),
                detail: "adapter plan changed during bake".into(),
            });
        }
        #[cfg(feature = "cuda")]
        if !streaming_window_mode {
            snap.cuda_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }

        if require_fit {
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

fn batch_load_raw_entries(entries: &[&WeightEntry]) -> Result<Vec<Vec<u8>>, ExecError> {
    if entries.len() >= 2 {
        // Parallel per-entry single-allocation reads across up to 8 threads so multi-GiB cold
        // LoRA bakes parallelize Linux page faults + `pread` across cores (critical on multi-socket
        // hosts where single-threaded `vec![0u8]` zeroing bottlenecks at ~2 GB/s).
        return std::thread::scope(|scope| {
            let workers = entries.len().min(8);
            let chunk_len = entries.len().div_ceil(workers);
            let handles: Vec<_> = entries
                .chunks(chunk_len)
                .map(|sub| {
                    scope.spawn(move || -> Result<Vec<Vec<u8>>, ExecError> {
                        let mut out = Vec::with_capacity(sub.len());
                        for &entry in sub {
                            out.push(load_raw_entry_single_alloc(entry, "batch_load_raw_entries")?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            let mut results = Vec::with_capacity(entries.len());
            for h in handles {
                results.extend(
                    h.join().map_err(|_| ExecError::Backend {
                        context: "batch_load_raw_entries".into(),
                        detail: "parallel batch reader panicked".into(),
                    })??,
                );
            }
            Ok(results)
        });
    }
    entries
        .iter()
        .map(|&entry| load_raw_entry_single_alloc(entry, "batch_load_raw_entries"))
        .collect()
}

fn load_raw_entry_single_alloc(entry: &WeightEntry, ctx: &str) -> Result<Vec<u8>, ExecError> {
    if let EntrySource::PackedEncoded {
        checkpoint,
        parts,
        total_bytes,
    } = &entry.source
    {
        // Allocate `packed` ONCE and read non-widened parts directly into disjoint sub-slices.
        let mut packed = vec![0u8; *total_bytes];
        let mut sorted: Vec<&PackedPartPlan> = parts.iter().collect();
        sorted.sort_by_key(|p| p.offset);
        let mut widen_parts: Vec<(&PackedPartPlan, Vec<u8>)> = Vec::new();
        {
            let mut direct_slices: Vec<(Location, &mut [u8])> = Vec::new();
            let mut rem = packed.as_mut_slice();
            let mut cursor = 0usize;
            for p in &sorted {
                let len = usize::try_from(p.location.length).map_err(|_| ExecError::Backend {
                    context: ctx.into(),
                    detail: format!("{} B exceeds usize", p.location.length),
                })?;
                if p.widen_to_f32 {
                    widen_parts.push((p, vec![0u8; len]));
                } else if len != p.dst_bytes {
                    return Err(ExecError::ByteLengthMismatch {
                        context: format!("{ctx}({})", p.role),
                        expected: p.dst_bytes,
                        actual: len,
                    });
                } else {
                    let skip = p.offset.checked_sub(cursor).ok_or_else(|| ExecError::Backend {
                        context: ctx.into(),
                        detail: "overlapping packed part offsets".into(),
                    })?;
                    let (_, after_skip) = rem.split_at_mut(skip);
                    let (part_slice, tail) = after_skip.split_at_mut(p.dst_bytes);
                    direct_slices.push((p.location, part_slice));
                    rem = tail;
                    cursor = p.offset + p.dst_bytes;
                }
            }
            for (p, raw) in &mut widen_parts {
                direct_slices.push((p.location, raw.as_mut_slice()));
            }
            if !direct_slices.is_empty() {
                let mut targets: Vec<(&Location, &mut [u8])> = direct_slices
                    .iter_mut()
                    .map(|(loc, s)| (&*loc, &mut **s))
                    .collect();
                checkpoint
                    .read_targets_host(&mut targets)
                    .map_err(|e| ExecError::Backend {
                        context: ctx.into(),
                        detail: e.to_string(),
                    })?;
            }
        }
        for (p, raw) in widen_parts {
            widen_scale_to_f32(
                &raw,
                &p.src_dtype,
                &mut packed[p.offset..p.offset + p.dst_bytes],
                ctx,
            )?;
        }
        return Ok(packed);
    }
    load_raw_entry(entry, ctx)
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
    let bytes = load_raw_entry(entry, ctx)?;
    bake_raw_bytes_with_adapters(
        bytes,
        entry.meta.encoding,
        slot,
        mk,
        ctx,
        adapters,
        bake_engine,
        scratch_ref,
    )
}

#[allow(clippy::too_many_arguments)]
fn bake_raw_bytes_with_adapters(
    mut bytes: Vec<u8>,
    encoding: WeightEncoding,
    slot: &str,
    mk: &str,
    _ctx: &str,
    adapters: &[(String, AdapterOverlay)],
    bake_engine: Option<&Engine>,
    scratch_ref: BakeScratchRef<'_>,
) -> Result<(Vec<u8>, bool), ExecError> {
    if matches!(encoding, WeightEncoding::Fp8 | WeightEncoding::NvFp4) {
        // The caller already resolved this weight's named subset. Gather only
        // the active factors for this slot and key, without copying matrices.
        let deltas: Vec<_> = adapters
            .iter()
            .filter(|(_, ov)| ov.applies_to_slot(slot))
            .flat_map(|(_, ov)| ov.loras.deltas_for(mk))
            .collect();
        #[cfg(feature = "cuda")]
        let scratch = scratch_ref
            .cuda_scratch
            .map(|sc| sc.lock().unwrap_or_else(|e| e.into_inner()));
        return bake_quantized_stack(
            encoding,
            &deltas,
            mk,
            &bytes,
            bake_engine,
            #[cfg(feature = "cuda")]
            scratch.as_deref(),
        );
    }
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
            encoding,
            deltas[0].out_features,
            deltas[0].in_features,
        );
        #[cfg(feature = "cuda")]
        let (next, used_gpu) = if let Some(sc_arc) = scratch_ref.cuda_scratch {
            let mut sc = sc_arc.lock().unwrap_or_else(|e| e.into_inner());
            bake_weight_bytes_with_cuda_scratch(
                &ov.loras,
                mk,
                bytes,
                spec,
                bake_engine,
                Some(&mut sc),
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

    fn load_weight_rows_f32(
        &self,
        slot: &str,
        key: &str,
        row_indices: &[usize],
        cols: usize,
    ) -> AuthorResult<Vec<f32>> {
        let entry = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            st.get(slot, key).cloned().ok_or_else(|| AuthorError::MissingWeight {
                slot: slot.to_owned(),
                key: key.to_owned(),
            })?
        };
        if cols == 0 {
            return Err(AuthorError::InvalidShape {
                op: "load_weight_rows_f32".into(),
                detail: format!("'{slot}:{key}' requested cols=0"),
            });
        }
        let enc = entry.meta.encoding;
        let row_bytes = usize::try_from(enc.device_bytes(&[1, cols]).ok_or_else(|| {
            AuthorError::Unsupported {
                op: "load_weight_rows_f32".into(),
                detail: format!("'{slot}:{key}' unsupported encoding {enc} for row width {cols}"),
            }
        })?)
        .map_err(|_| AuthorError::InvalidShape {
            op: "load_weight_rows_f32".into(),
            detail: format!("'{slot}:{key}' row_bytes overflow"),
        })?;
        let total_rows = (entry.meta.bytes / (row_bytes as u64).max(1)) as usize;
        let mut out = vec![0.0_f32; row_indices.len() * cols];
        if row_indices.is_empty() {
            return Ok(out);
        }
        let mut raw_row = vec![0u8; row_bytes];
        let read_subrange = |off: u64, dst: &mut [u8]| -> AuthorResult<()> {
            match &entry.source {
                EntrySource::Inline(buf) => {
                    let s = usize::try_from(off).map_err(|_| AuthorError::InvalidShape {
                        op: "load_weight_rows_f32".into(),
                        detail: "inline row offset overflow".into(),
                    })?;
                    let e = s + dst.len();
                    let slice = buf.get(s..e).ok_or_else(|| AuthorError::InvalidShape {
                        op: "load_weight_rows_f32".into(),
                        detail: format!("'{slot}:{key}' row range {s}..{e} out of {} B", buf.len()),
                    })?;
                    dst.copy_from_slice(slice);
                    Ok(())
                }
                EntrySource::FileSlice {
                    path,
                    file,
                    offset,
                    length,
                } => {
                    if off + (dst.len() as u64) > *length as u64 {
                        return Err(AuthorError::InvalidShape {
                            op: "load_weight_rows_f32".into(),
                            detail: format!("'{slot}:{key}' row offset {off} out of {length} B"),
                        });
                    }
                    read_file_exact_at(file, path, *offset + off, dst)
                }
                EntrySource::RawLocation {
                    checkpoint,
                    location,
                } => read_checkpoint_location_subrange(
                    &self.chunk_file_cache,
                    checkpoint,
                    location,
                    slot,
                    key,
                    off,
                    dst,
                ),
                EntrySource::PackedEncoded {
                    checkpoint, parts, ..
                } if parts.len() == 1
                    && parts[0].offset == 0
                    && !parts[0].widen_to_f32 =>
                {
                    read_checkpoint_location_subrange(
                        &self.chunk_file_cache,
                        checkpoint,
                        &parts[0].location,
                        slot,
                        key,
                        off,
                        dst,
                    )
                }
                EntrySource::PackedEncoded { .. } => Err(AuthorError::Unsupported {
                    op: "load_weight_rows_f32".into(),
                    detail: format!(
                        "'{slot}:{key}' multi-part PackedEncoded not supported for host row gather"
                    ),
                }),
            }
        };

        for (i, &row_idx) in row_indices.iter().enumerate() {
            if row_idx >= total_rows {
                return Err(AuthorError::InvalidShape {
                    op: "load_weight_rows_f32".into(),
                    detail: format!(
                        "'{slot}:{key}' row index {row_idx} >= table rows {total_rows}"
                    ),
                });
            }
            let off = (row_idx as u64) * (row_bytes as u64);
            read_subrange(off, &mut raw_row)?;
            let dst_row = &mut out[i * cols..(i + 1) * cols];
            match enc {
                WeightEncoding::F32 => {
                    for (d, c) in dst_row.iter_mut().zip(raw_row.chunks_exact(4)) {
                        *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                WeightEncoding::Bf16 => {
                    for (d, c) in dst_row.iter_mut().zip(raw_row.chunks_exact(2)) {
                        *d = bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                WeightEncoding::F16 => {
                    for (d, c) in dst_row.iter_mut().zip(raw_row.chunks_exact(2)) {
                        *d = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                e if e.is_ggml() => {
                    crate::exec::cuda_backend::dequantize_ggml_row_f32_pub(
                        e, &raw_row, cols, dst_row,
                    )
                    .map_err(|err| AuthorError::InvalidOp {
                        op: "load_weight_rows_f32".into(),
                        detail: err.to_string(),
                    })?;
                }
                other => {
                    return Err(AuthorError::Unsupported {
                        op: "load_weight_rows_f32".into(),
                        detail: format!("'{slot}:{key}' unsupported row gather encoding {other}"),
                    });
                }
            }
        }
        Ok(out)
    }

    fn load_weight_scalar_f32(&self, slot: &str, key: &str) -> AuthorResult<Option<f32>> {
        if !self.contains(slot, key) {
            return Ok(None);
        }
        let rows = self.load_weight_rows_f32(slot, key, &[0], 1)?;
        Ok(rows.first().copied())
    }
}

#[allow(clippy::too_many_arguments)]
fn read_checkpoint_location_subrange(
    chunk_file_cache: &Mutex<BTreeMap<(String, usize), Arc<File>>>,
    checkpoint: &Checkpoint,
    location: &Location,
    slot: &str,
    key: &str,
    off: u64,
    dst: &mut [u8],
) -> AuthorResult<()> {
    if off + (dst.len() as u64) > location.length {
        return Err(AuthorError::InvalidShape {
            op: "load_weight_rows_f32".into(),
            detail: format!(
                "'{slot}:{key}' row offset {off} out of {} B",
                location.length
            ),
        });
    }
    let spans = checkpoint.header().spans(location);
    let mut span_base = 0u64;
    let mut filled = 0usize;
    let target_end = off + (dst.len() as u64);
    for span in spans {
        let span_end = span_base + span.length;
        if span_end > off && span_base < target_end {
            let local_start = off.saturating_sub(span_base);
            let take = (span_end.min(target_end) - (span_base + local_start)) as usize;
            let cache_key = (checkpoint.id().sha256.clone(), span.chunk);
            let file = {
                let cached = chunk_file_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&cache_key)
                    .cloned();
                if let Some(f) = cached {
                    f
                } else {
                    let path = checkpoint.chunk_path(span.chunk);
                    let f = File::open(&path).map_err(|e| AuthorError::InvalidOp {
                        op: "load_weight_rows_f32".into(),
                        detail: format!("open chunk '{}': {e}", path.display()),
                    })?;
                    let arc_f = Arc::new(f);
                    chunk_file_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .entry(cache_key)
                        .or_insert_with(|| Arc::clone(&arc_f));
                    arc_f
                }
            };
            let path = checkpoint.chunk_path(span.chunk);
            read_file_exact_at(
                &file,
                &path,
                span.start + local_start,
                &mut dst[filled..filled + take],
            )?;
            filled += take;
            if filled == dst.len() {
                break;
            }
        }
        span_base = span_end;
    }
    if filled != dst.len() {
        return Err(AuthorError::InvalidOp {
            op: "load_weight_rows_f32".into(),
            detail: format!(
                "'{slot}:{key}' short multi-chunk read ({filled}/{} B)",
                dst.len()
            ),
        });
    }
    Ok(())
}

fn read_file_exact_at(
    file: &File,
    path: &Path,
    offset: u64,
    dst: &mut [u8],
) -> AuthorResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset).map_err(|e| AuthorError::InvalidOp {
            op: "load_weight_rows_f32".into(),
            detail: format!("read {} B at offset {offset} from '{}': {e}", dst.len(), path.display()),
        })
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone().map_err(|e| AuthorError::InvalidOp {
            op: "load_weight_rows_f32".into(),
            detail: format!("clone '{}': {e}", path.display()),
        })?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| AuthorError::InvalidOp {
                op: "load_weight_rows_f32".into(),
                detail: format!("seek '{}' to {offset}: {e}", path.display()),
            })?;
        f.read_exact(dst).map_err(|e| AuthorError::InvalidOp {
            op: "load_weight_rows_f32".into(),
            detail: format!("read {} B from '{}': {e}", dst.len(), path.display()),
        })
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
    fn load_weight_rows_f32(
        &self,
        slot: &str,
        key: &str,
        row_indices: &[usize],
        cols: usize,
    ) -> AuthorResult<Vec<f32>> {
        (**self).load_weight_rows_f32(slot, key, row_indices, cols)
    }
    fn load_weight_scalar_f32(&self, slot: &str, key: &str) -> AuthorResult<Option<f32>> {
        (**self).load_weight_scalar_f32(slot, key)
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
            WeightEncoding::Int8
                | WeightEncoding::Fp8
                | WeightEncoding::NvFp4
                | WeightEncoding::GgmlQ8_0
                | WeightEncoding::GgmlQ5_0
                | WeightEncoding::GgmlQ5_1
                | WeightEncoding::GgmlQ4K
                | WeightEncoding::GgmlQ5K
                | WeightEncoding::GgmlQ6K
        )
    }

    fn weight_slab_identity(&self, weight: &WeightRef) -> Option<(String, String, [u8; 32])> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let lookup = (weight.slot.clone(), weight.key.clone());
        let (is_override, entry) = if let Some(ov) = st.overrides.get(&lookup) {
            (true, ov)
        } else {
            (false, st.entries.get(&lookup)?)
        };
        let slot_rev = st.slot_revisions.get(&weight.slot).copied().unwrap_or(0);
        let component = st
            .slot_components
            .get(&weight.slot)
            .cloned()
            .unwrap_or_else(|| weight.slot.clone());
        let checkpoint_digest = if is_override {
            format!("override:{}:rev:{slot_rev}", self.source_id)
        } else {
            match &entry.source {
                EntrySource::RawLocation { checkpoint, .. }
                | EntrySource::PackedEncoded { checkpoint, .. } => checkpoint.id().sha256.clone(),
                EntrySource::FileSlice { path, .. } => {
                    format!("file:{}:rev:{slot_rev}:{}", self.source_id, path.display())
                }
                EntrySource::Inline(_) => format!("inline:{}:rev:{slot_rev}", self.source_id),
            }
        };
        let adapter_digest = match st.matching_adapters(weight) {
            Some(adapters) => stack_digest_256(&adapters),
            None => [0u8; 32],
        };
        Some((checkpoint_digest, component, adapter_digest))
    }

    /// Direct zero-allocation `WeightSpan` streaming for unadapted `EntrySource::PackedEncoded`
    /// tensors (e.g. Qwen3-VL `int8.convrot` `[weight, scale]` in `.cozytensors`), streaming the
    /// weight body straight from page cache via VFIO-safe bounce-staged `PinnedDmaRing` and
    /// reusing pre-widened F32 scales cached once per part (`var-051`).
    fn load_weight_packed_spans_for_ref(
        &self,
        weight: &WeightRef,
    ) -> Result<Option<Vec<WeightSpan>>, ExecError> {
        let (entry, ctx) = {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = st.get(&weight.slot, &weight.key) else {
                return Ok(None);
            };
            if !st.adapters.is_empty()
                && let Some(mk) = weight.key.strip_suffix(".weight")
            {
                let effective =
                    filter_adapters_for_subset(&st.adapters, weight.adapter_subset.as_deref());
                if effective.iter().any(|(_, ov)| {
                    !ov.is_empty()
                        && ov.applies_to_slot(&weight.slot)
                        && !ov.loras.deltas_for(mk).is_empty()
                }) {
                    return Ok(None);
                }
            }
            if !matches!(entry.source, EntrySource::PackedEncoded { .. }) {
                return Ok(None);
            }
            (entry.clone(), format!("{}:{}", weight.slot, weight.key))
        };
        let EntrySource::PackedEncoded {
            checkpoint,
            parts,
            total_bytes,
        } = &entry.source
        else {
            return Ok(None);
        };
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
                let widened = get_or_widen_scale(checkpoint, p, &ctx)?;
                out.push(WeightSpan::SharedInline(widened));
            } else {
                let Some(spans) = self.open_checkpoint_spans(checkpoint, &p.location) else {
                    return Ok(None);
                };
                let span_sum: usize = spans.iter().map(|(_, _, l)| *l).sum();
                if span_sum != p.dst_bytes {
                    return Ok(None);
                }
                for (file, offset, length) in spans {
                    out.push(WeightSpan::FileSlice {
                        file,
                        offset,
                        length,
                    });
                }
            }
            cursor += p.dst_bytes;
        }
        if cursor < *total_bytes {
            out.push(WeightSpan::ZeroPad(*total_bytes - cursor));
        }
        Ok(Some(out))
    }

    fn load_weight_file_slices_for_ref(
        &self,
        weight: &WeightRef,
    ) -> Result<Option<Vec<(Arc<File>, u64, usize)>>, ExecError> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = st.get(&weight.slot, &weight.key) else {
            return Ok(None);
        };
        if st.matching_adapters(weight).is_some() {
            return Ok(None);
        }
        match &entry.source {
            EntrySource::FileSlice {
                file,
                offset,
                length,
                ..
            } => Ok(Some(vec![(Arc::clone(file), *offset, *length)])),
            EntrySource::RawLocation {
                checkpoint,
                location,
            } => Ok(self.open_checkpoint_spans(checkpoint, location)),
            _ => Ok(None),
        }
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

    fn load_weight_readonly_arc_for_ref(
        &self,
        weight: &WeightRef,
    ) -> Result<Option<Arc<dyn AsRef<[u8]> + Send + Sync>>, ExecError> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let Some(adapters) = st.matching_adapters(weight) else {
            // Leave ordinary checkpoint reads on the direct file-slice path.
            return Ok(None);
        };
        Ok(Some(self.adapted_weight(st, weight, adapters)?))
    }

    fn load_weight_bytes_for_ref(&self, weight: &WeightRef) -> Result<Vec<u8>, ExecError> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        if let Some(adapters) = st.matching_adapters(weight) {
            return self
                .adapted_weight(st, weight, adapters)
                .map(Arc::unwrap_or_clone);
        }
        let entry =
            st.get(&weight.slot, &weight.key)
                .cloned()
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: weight.slot.clone(),
                    key: weight.key.clone(),
                })?;
        drop(st);
        load_raw_entry(&entry, &format!("{}:{}", weight.slot, weight.key))
    }
}

impl StoreState {
    fn matching_adapters(&self, w: &WeightRef) -> Option<Vec<(String, AdapterOverlay)>> {
        if self.adapters.is_empty() {
            return None;
        }
        let mk = w.key.strip_suffix(".weight")?;
        let effective = filter_adapters_for_subset(&self.adapters, w.adapter_subset.as_deref());
        let matched = effective.iter().any(|(_, ov)| {
            !ov.is_empty() && ov.applies_to_slot(&w.slot) && !ov.loras.deltas_for(mk).is_empty()
        });
        matched.then_some(effective)
    }
}

impl CheckpointWeightStore {
    // Snapshot binding and adapter identity together. A matching delta must never
    // fall back to raw checkpoint bytes, including on a stale or unprepared miss.
    fn adapted_weight(
        &self,
        st: RwLockReadGuard<'_, StoreState>,
        weight: &WeightRef,
        adapters: Vec<(String, AdapterOverlay)>,
    ) -> Result<Arc<Vec<u8>>, ExecError> {
        let slot = weight.slot.as_str();
        let key = weight.key.as_str();
        let entry = st.get(slot, key).ok_or_else(|| ExecError::MissingWeight {
            slot: slot.to_owned(),
            key: key.to_owned(),
        })?;
        if weight.encoding != entry.meta.encoding || weight.bytes != entry.meta.bytes {
            return Err(ExecError::Backend {
                context: format!("adapted weight {slot}:{key}"),
                detail: "bound byte length or encoding differs from prepared weight".into(),
            });
        }
        let rev = self.revision();
        let epoch = self.lora_epoch();
        let digest = if weight.adapter_subset.is_none() {
            st.adapter_digest_256
        } else {
            stack_digest_256(&adapters)
        };
        let bkey = BakedWeightKey::new(
            self.source_id,
            rev,
            slot,
            weight.scoped_cache_key().1,
            epoch,
            digest,
            entry.meta.encoding,
            CONVERSION_POLICY_NONE,
        );
        let is_prepared = st.prepared_streaming_window.as_ref().is_some_and(|win| {
            win.rev == rev
                && win.epoch == epoch
                && win.digest_256 == st.adapter_digest_256
                && win.allowed.contains(&(
                    weight.slot.clone(),
                    weight.key.clone(),
                    weight.adapter_subset.clone(),
                ))
        });
        let cache = Arc::clone(&st.baked_cache);
        if !is_prepared {
            drop(st);
            return cache.get(&bkey).ok_or_else(|| ExecError::Unsupported {
                context: format!("CheckpointWeightStore::load_weight_bytes({slot}:{key})"),
                detail: "adapted weight was not pre-baked before Ready (call prepare_adapters_for_refs before Ready)".to_owned(),
            });
        }

        // A bounded streaming window may refill a checked miss with its preallocated scratch.
        let entry = entry.clone();
        let engine = st.bake_engine.clone();
        #[cfg(feature = "cuda")]
        let cuda_scratch = Arc::clone(&st.cuda_bake_scratch);
        drop(st);
        cache.get_or_bake_checked(
            bkey,
            || self.revision() == rev && self.lora_epoch() == epoch,
            || {
                let scratch = BakeScratchRef {
                    #[cfg(feature = "cuda")]
                    cuda_scratch: Some(&cuda_scratch),
                    #[cfg(not(feature = "cuda"))]
                    _phantom: std::marker::PhantomData,
                };
                bake_entry_with_adapters(
                    &entry,
                    slot,
                    key.strip_suffix(".weight").expect("matched adapter"),
                    &format!("{slot}:{key}"),
                    &adapters,
                    engine.as_deref(),
                    scratch,
                )
            },
        )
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

fn get_or_widen_scale(
    ck: &Checkpoint,
    part: &PackedPartPlan,
    ctx: &str,
) -> Result<Arc<Vec<u8>>, ExecError> {
    if let Some(cached) = part.widened_cache.get() {
        return Ok(Arc::clone(cached));
    }
    let raw_scale = read_location(ck, part.location, &format!("{ctx}({})", part.role))?;
    let mut widened = vec![0u8; part.dst_bytes];
    widen_scale_to_f32(&raw_scale, &part.src_dtype, &mut widened, ctx)?;
    let arc = Arc::new(widened);
    let _ = part.widened_cache.set(Arc::clone(&arc));
    Ok(part
        .widened_cache
        .get()
        .map_or(arc, Arc::clone))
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
                let w_enc = match quant {
                    GgmlQuant::Q8_0 => WeightEncoding::GgmlQ8_0,
                    GgmlQuant::Q5_0 => WeightEncoding::GgmlQ5_0,
                    GgmlQuant::Q5_1 => WeightEncoding::GgmlQ5_1,
                    GgmlQuant::Q4K => WeightEncoding::GgmlQ4K,
                    GgmlQuant::Q5K => WeightEncoding::GgmlQ5K,
                    GgmlQuant::Q6K => WeightEncoding::GgmlQ6K,
                };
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
            widened_cache: Arc::new(OnceLock::new()),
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
        OpKind::QsaIndexMask {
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

        // Observe allocation identity and the host charge, which generated output cannot report.
        let w = WeightRef::new("model", "proj.weight", 4, WeightEncoding::F32);
        let first = store_a
            .load_weight_readonly_arc_for_ref(&w)
            .unwrap()
            .unwrap();
        let next = store_a
            .load_weight_readonly_arc_for_ref(&w)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&first, &next));
        drop(next);

        // Clearing store A's adapters must not evict store B's cached bytes.
        store_a.clear_adapters();
        assert!(
            store_a
                .load_weight_readonly_arc_for_ref(&w)
                .unwrap()
                .is_none()
        );
        assert_eq!(first.as_ref().as_ref(), 11.0f32.to_le_bytes());
        assert_eq!(shared.stats().current_bytes, 8);
        drop(first);
        assert_eq!(shared.stats().current_bytes, 4);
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

        // A nominally full-fit plan (8 B) needs the same streaming path while
        // an unrelated live or invalidated reader still owns 4 B of the cache.
        let keys = [
            ("model".into(), "a.weight".into()),
            ("model".into(), "b.weight".into()),
        ];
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
            src.attach_baked_cache(Arc::clone(&cache), None);
            src.prepare_adapters_for_keys(&keys).unwrap();
            for (name, expected) in [("a.weight", 11.0), ("b.weight", 21.0), ("a.weight", 11.0)] {
                let bytes = src.load_weight_bytes("model", name).unwrap();
                assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), expected);
                assert_eq!(cache.stats().current_bytes, 8);
            }
            drop(reader);
            src.prepare_adapters_for_keys(&keys).unwrap();
            let before = cache.stats().bakes;
            for (slot, key) in &keys {
                src.load_weight_bytes(slot, key).unwrap();
            }
            assert_eq!(cache.stats().bakes, before, "plan should fit after release");
        }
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
        let only_a = src
            .load_weight_readonly_arc_for_ref(&ref_only_a)
            .unwrap()
            .unwrap();
        assert_eq!(only_a.as_ref().as_ref(), 12.0f32.to_le_bytes());
        assert!(
            src.load_weight_readonly_arc_for_ref(&ref_empty)
                .unwrap()
                .is_none()
        );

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
        // Qwen3-VL vision tower aliases (`visual.*` / `model.visual.*`).
        assert_eq!(
            hf_llm_to_gguf_key("visual.blocks.0.attn.qkv.weight").as_deref(),
            Some("v.blk.0.attn_qkv.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.visual.patch_embed.proj.weight").as_deref(),
            Some("v.patch_embd.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.visual.pos_embed.weight").as_deref(),
            Some("v.position_embd.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.visual.merger.norm.bias").as_deref(),
            Some("v.post_ln.bias")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.visual.deepstack_merger_list.1.linear_fc2.weight").as_deref(),
            Some("v.deepstack.1.fc2.weight")
        );
        // Qwen3.5 hybrid GDN & MTP aliases.
        assert_eq!(
            hf_llm_to_gguf_key("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
                .as_deref(),
            Some("blk.0.attn_qkv.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.language_model.layers.0.linear_attn.A_log").as_deref(),
            Some("blk.0.ssm_a_log")
        );
        assert_eq!(
            hf_llm_to_gguf_key("model.language_model.layers.0.linear_attn.dt_bias").as_deref(),
            Some("blk.0.ssm_dt.bias")
        );
        assert_eq!(
            hf_llm_to_gguf_key("mtp.pre_fc_norm_embedding.weight").as_deref(),
            Some("mtp.enorm.weight")
        );
        assert_eq!(
            hf_llm_to_gguf_key("mtp.layers.0.self_attn.q_proj.weight").as_deref(),
            Some("mtp.attn_q.weight")
        );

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
        let hdr = Header::new(vec![chunk_ref], None, vec![comp], BTreeMap::new()).unwrap();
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
        let hdr = Header::new(vec![chunk_ref], None, vec![comp], Metadata::new()).unwrap();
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
            store.attach_baked_cache(Arc::clone(&cache), None);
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
            store.attach_baked_cache(Arc::clone(&cache), None);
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
            store.prepare_adapters_for_refs(&[pos_ref.clone()]).unwrap();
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
    fn load_weight_readonly_arc_for_ref_returns_zero_clone_baked_cache_hit() {
        let store = CheckpointWeightStore::new();
        let (n, k) = (4usize, 4usize);
        let base_bytes = vec![0u8; n * k * 2];
        store
            .insert_bytes(
                "model",
                "proj.weight",
                [n, k],
                WeightEncoding::Bf16,
                base_bytes.clone(),
            )
            .unwrap();

        let delta = LoraLayerDelta::new(
            "proj",
            k,
            n,
            1,
            1.0,
            vec![1.0f32; k],
            vec![1.0f32; n],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let ov = AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
            LoraAdapter::from_layers("turbo", LoraFormat::StandardLora, 1.0, vec![delta]),
        )))
        .with_slot("model");
        store.push_adapter("turbo", ov).unwrap();

        let wref = WeightRef::new(
            "model",
            "proj.weight",
            base_bytes.len() as u64,
            WeightEncoding::Bf16,
        );
        store.prepare_adapters_for_refs(&[wref.clone()]).unwrap();

        let arc1 = store
            .load_weight_readonly_arc_for_ref(&wref)
            .unwrap()
            .expect("baked cache hit should return readonly Arc without cloning");
        let arc2 = store
            .load_weight_readonly_arc_for_ref(&wref)
            .unwrap()
            .expect("second hit returns same Arc");
        assert!(
            std::ptr::eq((*arc1).as_ref().as_ptr(), (*arc2).as_ref().as_ptr()),
            "repeated readonly Arc loads must point to the exact same BakedWeightCache allocation"
        );
        assert_eq!(
            (*arc1).as_ref(),
            store.load_weight_bytes_for_ref(&wref).unwrap().as_slice()
        );
    }
}
