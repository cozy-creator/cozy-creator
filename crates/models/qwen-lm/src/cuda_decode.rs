//! Pure-Rust Strassen CUDA Prefill & Whole-Token CUDA-Graph LLM Decode Runtime (`cr-401` M2B).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`GgmlWeightBank`]: Canonical `cozytensors::ExecLayout` weight bank loading native
//!   `ExecLayout::Ggml(Q4K|Q5K|Q6K|Q8_0|Q5_0|Q5_1)` and `Plain(F16|BF16|F32|FP8)` / `Fp8Rowwise` /
//!   `Nvfp4` tensors directly from [`cozytensors::DirectReader`] or Strassen [`WeightLoader`]
//!   (zero GGUF transcoding!), validating 512-element row-tail zeroing and stacked MoE expert
//!   strides (`tfs-315` Q4).
//! - [`DecodeGraphKey`] & [`DecodeGraphCache`]: Whole-token CUDA Graph capture/replay cache keyed
//!   by [`strassen::toolkit::graph_cache::GraphKey`] (`model_id`, `batch_m`, `kv_capacity`,
//!   `has_mtp`, `kv_dtype`, fixed-VA fingerprint) — deliberately omitting `seq_len` so sequence
//!   growth from `1..kv_capacity` hits the captured graph with **zero re-capture**.
//! - [`QwenDecodeSession`]: Complete prompt prefill (`M > 8` via `ggml_mmq` / FlashAttention / GDN
//!   Tensor Core MMA) + whole-token decode (`M = 1..=8` via `ggml_mmvq` / `ggml_set_kv_max` /
//!   `ggml_fattn_vec_graph` / `ggml_gdn_step` / `ggml_ssm_conv_state` / `ggml_topk_moe` +
//!   `ggml_moe_mmvq`) driven directly by the verified `cr-417` [`DecodeStateMachine`]!

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cozytensors::direct::read_file_exact_at;
use cozytensors::format::{Body, Dtype as WireDtype, Header, Location, Tensor as WireTensor};
use cozytensors::{
    DirectReaderConfig, ExecLayout, GgmlExpertStack, GgmlPlacement, GgmlQuant,
    validate_ggml_row_tail_zeroed,
};
use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::graph::{GraphKey as StepGraphKey, GraphRunOutcome, GraphStats, StepGraph};
use strassen::nn::{
    AttnSpec, GGML_MATRIX_ROW_PADDING, GGML_MMVQ_MAX_BATCH_SIZE, GgmlFattnVecConfig, GgmlGdnConfig,
    GgmlGluOp, GgmlMmvqFusion, GgmlRopeMode, GgmlRopeParams, GgmlSsmConvConfig,
    GgmlSsmConvStateConfig, GgmlTopkMoeConfig, GgmlType, Linear, RMSNorm, RopeLayout, UlyssesMode,
    UnaryOp, add_in_place, argmax_f32_into, cat, contiguous, copy_into,
    dilated_causal_conv1d_silu_f32, embedding_lookup, gdn_decay_gate, gelu_tanh,
    ggml_add_rms_norm_q8_1_into, ggml_fattn_vec_graph,
    ggml_fattn_vec_workspace_bytes, ggml_gdn_step, ggml_get_rows, ggml_grouped_rms_norm_q8_1_into,
    ggml_hc_post_add_into, ggml_hc_pre_gated, ggml_hc_pre_gated_into, ggml_kv_scatter,
    ggml_lightning_indexer, ggml_mmq, ggml_mmvq_glu_rows_into, ggml_mmvq_into, ggml_moe_mmq,
    ggml_moe_mmvq_into, ggml_qsa_build_mask_from_topk, ggml_qsa_scatter_and_pool_norm,
    ggml_qsa_scatter_pooled, ggml_quantize_q8_1_into, ggml_rms_norm_q8_1_into,
    ggml_rope_mrope_in_place, ggml_ssm_conv, ggml_ssm_conv_state, ggml_topk_moe, has_ggml_ops,
    l2_normalize_rows_f32, moe_combine_scatter_add, moe_gather_rows, moe_route_topk,
    moe_weighted_sum_f32, mul, ple_gate_value_f32, scale_in_place, sigmoid_mul, silu,
    swiglu_split, to_dtype, unary,
};
use strassen::tensor::{DType, StorageRef, Tensor};
use strassen::toolkit::graph_cache::{
    ExecutionRegime, GraphCache, GraphCacheStats, GraphKey, GraphLookupOutcome, GraphOwner,
    TensorSig,
};
use strassen::{Error, Result};

use crate::config::{LayerAttentionKind, LayerFfnKind, MropeLayout, QwenLmConfig};
use crate::gdn::{GatedDeltaNetLayer, PendingGdnToken, causal_conv1d_silu_step, gdn_step_single_token};
use crate::kv_cache::{DeviceKvCache, KvCachePlan, KvDType};
use crate::lora::LlmLoraSet;
use crate::model::gemma4_ple::is_gemma4_audio_tensor_key;
use crate::model::{
    DecoderAttention, DecoderFfn, DenseMlpLayer, FullAttentionLayer, HcBlock, HcHead, MoeMlpLayer,
    PleLayerProjection, QsaAttentionLayer, QwenLmModel, add_bias_2d_in_place, apply_layer_lora,
    apply_logit_softcapping, apply_logit_softcapping_host, apply_qsa_rope_in_place,
    build_sliding_window_bias, hc_combine_in_place, hc_head_mix_plain, hc_init_streams,
    hc_mix_plain, hc_stream_mean, i32_slice_to_tensor, inject_deepstack_hc_in_place,
    inject_deepstack_in_place, inject_vision_embeds_in_place, linear_forward_match_weight_dtype,
    mistral_attention_temp_scale, next_rope_pos_after_prefill, qsa_argsort_descending_i32,
    rms_norm_match_weight_dtype,
};
use crate::moe_stream::{
    ExpertSlabFormat, HostExpertSlab, HostExpertStore, HostPleDType, HostPleTable, MemoryRegime,
    PLE_AUTO_HOST_MIN_BYTES, StreamedExpertPlan, StreamedExpertRuntime, WeightResidencyClass,
    classify_weight_key, moe_routing_from_fp32_logits,
};
use crate::prefill::{LayerCapture, PrefillExtractSpec};
use crate::rope::{build_layer_rope_table_with_layout, build_proportional_rope_freqs_f32};
use crate::state_machine::{
    ChatPrefixKey, ChatSessionState, DecodeStateConfig, DecodeStateMachine, DecodeStepMode,
    GrammarState, PleTokenWindow, PrefixSnapshot, QsaIndexerState, SamplingParams,
    StateMachineError, TokenMask, VerifyTokenOutputs, sample_canonical,
};
use crate::tokenizer::map_gguf_tensor_name_with_options;
use crate::vision::gemma4v::build_gemma4v_prefill_injection;
use crate::vision::{
    VisionPrefillInjection, VisionRgbImage, VisionTower, build_vision_prefill_injection,
    preprocess_still_images,
};

pub(crate) mod nextn;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix_u64(mut h: u64, val: u64) -> u64 {
    for b in val.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Convert canonical [`cozytensors::GgmlQuant`] to vendored [`strassen::nn::GgmlType`].
#[inline]
pub const fn ggml_quant_to_type(quant: GgmlQuant) -> GgmlType {
    match quant {
        GgmlQuant::Q8_0 => GgmlType::Q8_0,
        GgmlQuant::Q5_0 => GgmlType::Q5_0,
        GgmlQuant::Q5_1 => GgmlType::Q5_1,
        GgmlQuant::Q4K => GgmlType::Q4K,
        GgmlQuant::Q5K => GgmlType::Q5K,
        GgmlQuant::Q6K => GgmlType::Q6K,
    }
}

fn wire_dtype_to_strassen(dt: &WireDtype) -> Result<DType> {
    match dt {
        WireDtype::F32 => Ok(DType::F32),
        WireDtype::F16 => Ok(DType::Fp16),
        WireDtype::BF16 => Ok(DType::Bf16),
        WireDtype::F8_E4M3 => Ok(DType::Fp8E4m3),
        WireDtype::I32 => Ok(DType::I32),
        WireDtype::U8 => Ok(DType::U8),
        other => Err(Error::Unsupported(format!(
            "GgmlWeightBank: unsupported plain wire dtype {other}"
        ))),
    }
}

// ============================================================================
// 1. Canonical GGML & Mixed-Precision Weight Bank (zero GGUF transcoding)
// ============================================================================

/// Validated execution storage format of one tensor inside [`GgmlWeightBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadedWeightFormat {
    /// Canonical GGML block-quantized tensor (`Q4K | Q5K | Q6K | Q8_0 | Q5_0 | Q5_1`) with
    /// validated 512-element zeroed row tail and optional stacked MoE expert stride (`tfs-315` Q4).
    Ggml {
        quant: GgmlQuant,
        ggml_type: GgmlType,
        placement: GgmlPlacement,
    },
    /// Contiguous plain tensor (`F16 | BF16 | F32 | FP8 E4M3`).
    Plain { dtype: DType },
    /// Canonical rowwise FP8 (`weight` + `scale`).
    Fp8Rowwise,
    /// Canonical Cozy NVFP4 (`weight` + `scale` + `scale_2`).
    Nvfp4,
}

/// One validated device-resident tensor held by [`GgmlWeightBank`].
#[derive(Debug, Clone)]
pub struct LoadedWeight {
    pub key: String,
    pub logical_shape: Vec<usize>,
    pub format: LoadedWeightFormat,
    /// Primary persistent device tensor (`U8` packed blocks + zeroed tail for GGML).
    pub tensor: Tensor,
    /// Optional auxiliary scale tensor (`scale` for `Fp8Rowwise` / `Nvfp4`).
    pub scale: Option<Tensor>,
    /// Optional global scale tensor (`scale_2` for `Nvfp4`).
    pub scale_2: Option<Tensor>,
}

impl LoadedWeight {
    #[inline]
    pub fn device_bytes(&self) -> usize {
        let mut total = self.tensor.byte_len();
        if let Some(ref s) = self.scale {
            total += s.byte_len();
        }
        if let Some(ref s2) = self.scale_2 {
            total += s2.byte_len();
        }
        total
    }
}

/// Canonicalize a GGUF, HuggingFace multimodal (`model.language_model.*`), Qwen4Exp PLE
/// (`per_layer_token_embd.*`), or MTP (`mtp.*` / `model.mtp.*` / `nextn.*`) tensor key into
/// `qwen-lm`'s canonical internal key.
pub fn canonicalize_qwen_tensor_key(name: &str, post_block_norms: bool) -> String {
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        return format!("model.{rest}");
    }
    if let Some(rest) = name.strip_prefix("language_model.model.") {
        return format!("model.{rest}");
    }
    if name == "language_model.lm_head.weight" {
        return "lm_head.weight".to_owned();
    }
    if let Some(prefix) = name.strip_suffix(".layer_scalar.weight") {
        return format!("{prefix}.layer_scalar");
    }
    match name {
        "per_layer_token_embd.scale" | "engram_embd.scale" => {
            return "model.ple_embed.scale".to_owned();
        }
        "mtp.enorm.weight"
        | "model.mtp.pre_fc_norm_embedding.weight"
        | "nextn.enorm.weight"
        | "mtp.pre_fc_norm_embedding.weight" => {
            return "mtp.pre_fc_norm_embedding.weight".to_owned();
        }
        "mtp.hnorm.weight"
        | "model.mtp.pre_fc_norm_hidden.weight"
        | "nextn.hnorm.weight"
        | "mtp.pre_fc_norm_hidden.weight" => {
            return "mtp.pre_fc_norm_hidden.weight".to_owned();
        }
        "mtp.eh_proj.weight"
        | "mtp.proj.weight"
        | "model.mtp.fc.weight"
        | "nextn.eh_proj.weight"
        | "mtp.fc.weight" => {
            return "mtp.fc.weight".to_owned();
        }
        "mtp.output_norm.weight"
        | "mtp.shared_head.norm.weight"
        | "model.mtp.norm.weight"
        | "nextn.shared_head.norm.weight"
        | "mtp.norm.weight" => {
            return "mtp.norm.weight".to_owned();
        }
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("model.mtp.") {
        return format!("mtp.{rest}");
    }
    if let Some(rest) = name.strip_prefix("mtp.blk.")
        && let Some((idx, tail)) = rest.split_once('.')
    {
        let mapped = map_gguf_tensor_name_with_options(&format!("blk.{idx}.{tail}"), post_block_norms);
        if let Some(layer_tail) = mapped.strip_prefix(&format!("model.layers.{idx}.")) {
            return format!("mtp.layers.{idx}.{layer_tail}");
        }
        return format!("mtp.layers.{idx}.{tail}");
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((idx, tail)) = rest.split_once('.')
        && tail == "ssm_beta_alpha.weight"
    {
        return format!("model.layers.{idx}.linear_attn.in_proj_ba.weight");
    }
    map_gguf_tensor_name_with_options(name, post_block_norms)
}

/// Device-resident quantized weight bank reading canonical `cozytensors/1` GGML (`Q4K`/`Q5K`/
/// `Q6K`/`Q8_0`/`Q5_0`/`Q5_1`) and plain (`F16`/`BF16`/`FP8`/`NVFP4`) tensors directly via
/// [`cozytensors::DirectReader`] with zero GGUF transcoding, plus optional host-resident PLE table
/// (`MemoryRegime::HostPle`, `cr-421`).
#[derive(Debug, Default, Clone)]
pub struct GgmlWeightBank {
    weights: BTreeMap<String, LoadedWeight>,
    projected_nextn: bool,
    host_ple: Option<HostPleTable>,
    ple_scale: Option<f32>,
    layer_scalars: BTreeMap<usize, f32>,
}

/// True for vision-tower / mmproj tensor keys that must never load eagerly into the LM bank.
#[inline]
pub(crate) fn is_vision_or_mmproj_tensor_key(key: &str) -> bool {
    let k = key.strip_prefix("model.").unwrap_or(key);
    ["visual.", "vision_tower.", "vision_model.", "embed_vision.", "multi_modal_projector.", "v.", "mm."]
        .iter().any(|p| k.starts_with(p))
}

/// Upload owned GGML payload directly to `[0..data_bytes)` and zero-fill only the small tail.
fn upload_ggml_bytes_with_tail(ctx: &StepCtx, mut data_vec: Vec<u8>, data_bytes: usize, device_len: usize) -> Result<Tensor> {
    data_vec.truncate(data_bytes);
    let dev = ctx.alloc_persistent([device_len], DType::U8)?;
    if data_bytes > 0 {
        let host = Tensor::from_host_bytes(data_vec, [data_bytes], DType::U8)?;
        copy_into(ctx, &host, &mut dev.narrow(0, 0, data_bytes)?)?;
    }
    let tail_len = device_len - data_bytes;
    if tail_len > 0 {
        let tail = Tensor::from_host_bytes(vec![0u8; tail_len], [tail_len], DType::U8)?;
        copy_into(ctx, &tail, &mut dev.narrow(0, data_bytes, tail_len)?)?;
    }
    Ok(dev)
}

/// Extract the 0-based layer index from canonical `model.layers.{i}.layer_scalar`.
pub(crate) fn parse_layer_scalar_index(canonical_key: &str) -> Option<usize> {
    canonical_key
        .strip_prefix("model.layers.")?
        .strip_suffix(".layer_scalar")?
        .parse::<usize>()
        .ok()
}

impl GgmlWeightBank {
    /// Create an empty [`GgmlWeightBank`].
    pub fn new() -> Self {
        Self {
            weights: BTreeMap::new(),
            projected_nextn: false,
            host_ple: None,
            ple_scale: None,
            layer_scalars: BTreeMap::new(),
        }
    }

    /// Optional PLE table scalar multiplier (`per_layer_token_embd.scale`), defaulting to `1.0`.
    #[inline]
    pub fn ple_scale(&self) -> f32 {
        self.ple_scale.unwrap_or(1.0)
    }

    /// Record a parsed `per_layer_token_embd.scale` value (propagating into `host_ple` if present).
    pub fn set_ple_scale(&mut self, scale: f32) {
        self.ple_scale = Some(scale);
        if let Some(ref mut hp) = self.host_ple {
            hp.scale = scale;
        }
    }

    /// Optional Gemma-4 per-block output scalar (`blk.{i}.layer_output_scale.weight` / `layer_scalar`).
    #[inline]
    pub fn layer_scalar(&self, layer_idx: usize) -> Option<f32> {
        self.layer_scalars.get(&layer_idx).copied()
    }

    /// Record a parsed Gemma-4 per-block output scalar for `layer_idx`.
    #[inline]
    pub(crate) fn record_layer_scalar(&mut self, layer_idx: usize, scalar: f32) {
        self.layer_scalars.insert(layer_idx, scalar);
    }

    /// Attach a host-resident PLE table (`MemoryRegime::HostPle`, `cr-421`) so giant Qwen4Exp
    /// `per_layer_token_embd.*` tables (~13.4 GiB) never consume GPU VRAM.
    pub fn set_host_ple(&mut self, table: HostPleTable) {
        self.host_ple = Some(table);
    }

    /// True iff a host-resident PLE table is attached (`MemoryRegime::HostPle`).
    #[inline]
    pub fn has_host_ple(&self) -> bool {
        self.host_ple.is_some()
    }

    /// Borrow the attached host-resident PLE table, if present.
    #[inline]
    pub fn host_ple(&self) -> Option<&HostPleTable> {
        self.host_ple.as_ref()
    }

    /// Mutably borrow the attached host-resident PLE table, if present.
    #[inline]
    pub fn host_ple_mut(&mut self) -> Option<&mut HostPleTable> {
        self.host_ple.as_mut()
    }

    /// Remove and return the attached host-resident PLE table, if present.
    pub fn take_host_ple(&mut self) -> Option<HostPleTable> {
        self.host_ple.take()
    }

    /// Iterate over all loaded weight keys in deterministic sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.weights.keys().map(String::as_str)
    }

    /// Number of loaded weight tensors.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True if no tensors have been loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Total unique device bytes across all loaded weights (including mandatory GGML zeroed tails;
    /// aliased weights such as tied `lm_head.weight` -> `model.embed_tokens.weight` are counted once).
    pub fn total_device_bytes(&self) -> usize {
        let mut seen_persistent = BTreeSet::new();
        let mut total = 0usize;
        let mut add_tensor = |t: &Tensor| {
            if let StorageRef::Persistent(handle) = t.storage()
                && !seen_persistent.insert(handle.id())
            {
                return;
            }
            total += t.byte_len();
        };
        for w in self.weights.values() {
            add_tensor(&w.tensor);
            if let Some(ref s) = w.scale {
                add_tensor(s);
            }
            if let Some(ref s2) = w.scale_2 {
                add_tensor(s2);
            }
        }
        total
    }

    /// Look up a loaded weight tensor by canonical key.
    pub fn get(&self, key: &str) -> Option<&LoadedWeight> {
        self.weights.get(key)
    }

    /// Reported baseline [`MemoryRegime`] of this weight bank (`HostPle` when PLE is host-staged,
    /// otherwise `Resident`; upgraded to `StreamedExperts` when paired with a [`StreamedExpertRuntime`]).
    #[inline]
    pub fn memory_regime(&self) -> MemoryRegime {
        if self.host_ple.is_some() {
            MemoryRegime::HostPle
        } else {
            MemoryRegime::Resident
        }
    }

    /// Alias an already-loaded persistent weight (`src_key`) under `dst_key` with zero extra VRAM
    /// allocation (`Tensor::clone()` shares the underlying persistent handle).
    ///
    /// Returns `true` if `src_key` existed and `dst_key` was registered.
    pub fn alias_weight(&mut self, src_key: &str, dst_key: impl Into<String>) -> bool {
        let Some(src) = self.weights.get(src_key).cloned() else {
            return false;
        };
        let dst_key = dst_key.into();
        self.weights.insert(
            dst_key.clone(),
            LoadedWeight {
                key: dst_key,
                ..src
            },
        );
        true
    }

    /// For tied-embedding checkpoints where `output.weight` / `lm_head.weight` is omitted, alias
    /// `lm_head.weight` -> `model.embed_tokens.weight` (zero extra VRAM) so both quantized GGML
    /// (`mmq`/`mmvq`) and plain (`F32`/`BF16`/`FP16`) projection paths resolve `lm_head.weight`
    /// even when a sibling `config.json` sets `has_lm_head = true`.
    pub fn tie_lm_head_to_embed_tokens_if_missing(&mut self) -> bool {
        if self.weights.contains_key("lm_head.weight") {
            return false;
        }
        self.alias_weight("model.embed_tokens.weight", "lm_head.weight")
    }

    /// Export all plain (`F32`/`BF16`/`F16`/`FP8`) persistent tensors in this bank as a map suitable
    /// for [`strassen::weights::WeightLoader::from_persistent_tensors`] (zero extra VRAM copies!).
    pub fn plain_tensors_map(&self) -> BTreeMap<String, Tensor> {
        self.weights
            .iter()
            .filter_map(|(k, w)| match w.format {
                LoadedWeightFormat::Plain { .. } => Some((k.clone(), w.tensor.clone())),
                _ => None,
            })
            .collect()
    }

    /// Register a raw GGML-quantized tensor (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q5_K`/
    /// `Q6_K`) directly from host bytes (e.g. parsed directly from a `.gguf` file), appending the
    /// mandatory `>= 512`-byte zero tail (`GGML_MATRIX_ROW_PADDING`) on device.
    pub fn register_ggml_raw(
        &mut self,
        ctx: &StepCtx,
        key: impl Into<String>,
        logical_shape: Vec<usize>,
        ggml_type: GgmlType,
        raw_bytes: &[u8],
    ) -> Result<()> {
        self.register_ggml_raw_owned(ctx, key, logical_shape, ggml_type, raw_bytes.to_vec())
    }

    /// Zero-copy owned variant of [`Self::register_ggml_raw`] avoiding a second full-tensor copy
    /// and zero-padding stall during cold GGUF / `.cozytensors` loading.
    pub(crate) fn register_ggml_raw_owned(
        &mut self,
        ctx: &StepCtx,
        key: impl Into<String>,
        logical_shape: Vec<usize>,
        ggml_type: GgmlType,
        raw_bytes: Vec<u8>,
    ) -> Result<()> {
        if !ggml_type.is_mmvq_mmq_weight() {
            return Err(Error::Unsupported(format!(
                "GgmlWeightBank::register_ggml_raw unsupported ggml_type {ggml_type:?}"
            )));
        }
        let key = key.into();
        let ncols = *logical_shape
            .last()
            .ok_or_else(|| Error::Weights(format!("tensor {key:?} has empty shape")))?;
        let row_bytes = ggml_type.row_bytes(ncols)?;
        let nrows: usize = logical_shape[..logical_shape.len() - 1]
            .iter()
            .copied()
            .product();
        let expected_data = nrows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::Weights(format!("tensor {key:?} byte size overflow")))?;
        if raw_bytes.len() < expected_data {
            return Err(Error::Weights(format!(
                "tensor {key:?} raw bytes {} < expected {expected_data} for {:?} ({ggml_type:?})",
                raw_bytes.len(),
                logical_shape
            )));
        }
        let device_len = expected_data + GGML_MATRIX_ROW_PADDING;
        let dev = upload_ggml_bytes_with_tail(ctx, raw_bytes, expected_data, device_len)?;

        let quant = match ggml_type {
            GgmlType::Q8_0 => GgmlQuant::Q8_0,
            GgmlType::Q5_0 => GgmlQuant::Q5_0,
            GgmlType::Q5_1 => GgmlQuant::Q5_1,
            GgmlType::Q4K => GgmlQuant::Q4K,
            GgmlType::Q5K => GgmlQuant::Q5K,
            GgmlType::Q6K => GgmlQuant::Q6K,
            // Q4_0 / Q4_1 still execute via `ggml_type` directly in `mmq`/`mmvq`/`get_rows`.
            _ => GgmlQuant::Q4K,
        };
        let moe_experts = if logical_shape.len() == 3 {
            let rows_per_expert = logical_shape[1] as u64;
            let stride_bytes = rows_per_expert * (row_bytes as u64);
            let stride_blocks = ((logical_shape[1] * ncols) / ggml_type.block_size()) as u32;
            Some(GgmlExpertStack {
                expert_count: logical_shape[0] as u64,
                rows_per_expert,
                expert_stride_bytes: stride_bytes,
                expert_stride_blocks: stride_blocks,
            })
        } else {
            None
        };
        let placement = GgmlPlacement {
            quant,
            row_elements: ncols as u64,
            row_bytes: row_bytes as u64,
            total_rows: nrows as u64,
            data_bytes: expected_data as u64,
            zeroed_tail_bytes: GGML_MATRIX_ROW_PADDING as u64,
            alloc_bytes: device_len as u64,
            moe_experts,
        };
        self.weights.insert(
            key.clone(),
            LoadedWeight {
                key,
                logical_shape,
                format: LoadedWeightFormat::Ggml {
                    quant,
                    ggml_type,
                    placement,
                },
                tensor: dev,
                scale: None,
                scale_2: None,
            },
        );
        Ok(())
    }

    /// Dominant quantization description across loaded weights (for benchmark JSON telemetry).
    pub fn quant_summary(&self) -> String {
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for w in self.weights.values() {
            let tag = match w.format {
                LoadedWeightFormat::Ggml { ggml_type, .. } => match ggml_type {
                    GgmlType::Q4K => "q4_k",
                    GgmlType::Q5K => "q5_k",
                    GgmlType::Q6K => "q6_k",
                    GgmlType::Q8_0 => "q8_0",
                    GgmlType::Q5_0 => "q5_0",
                    GgmlType::Q5_1 => "q5_1",
                    GgmlType::Q4_0 => "q4_0",
                    GgmlType::Q4_1 => "q4_1",
                    _ => "ggml",
                },
                LoadedWeightFormat::Fp8Rowwise => "fp8_rowwise",
                LoadedWeightFormat::Nvfp4 => "nvfp4",
                LoadedWeightFormat::Plain { dtype } => match dtype {
                    DType::Bf16 => "bf16",
                    DType::Fp16 => "f16",
                    DType::F32 => "f32",
                    DType::Fp8E4m3 => "fp8",
                    _ => "plain",
                },
            };
            *counts.entry(tag).or_insert(0) += 1;
        }
        // Prefer quantized tags over small F32/BF16 norm tensors when summarizing.
        for pref in ["q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_0", "q5_1", "nvfp4", "fp8_rowwise"] {
            if counts.contains_key(pref) {
                return pref.to_owned();
            }
        }
        counts
            .into_iter()
            .max_by_key(|&(_, n)| n)
            .map_or_else(|| "bf16".to_owned(), |(k, _)| k.to_owned())
    }

    /// Register a canonical [`ExecLayout::Ggml`] tensor from validated wire metadata and raw bytes.
    ///
    /// Strictly enforces:
    /// - [`ExecLayout::ggml_placement`] (whole-block rows, exact part geometry, stacked MoE `u32`
    ///   block-stride check)
    /// - [`validate_ggml_row_tail_zeroed`] (every byte in `[data_bytes .. alloc_bytes)` MUST be 0)
    /// - Trailing `>= 512`-byte zero tail (`GGML_MATRIX_ROW_PADDING`) on the device buffer so
    ///   vectorized `ggml-cuda` MMQ/MMVQ loads never touch unmapped pages.
    pub fn register_ggml_tensor(
        &mut self,
        ctx: &StepCtx,
        wire: &WireTensor,
        raw_bytes_with_tail: &[u8],
    ) -> Result<()> {
        self.register_ggml_tensor_with_key(ctx, wire.key.clone(), wire, raw_bytes_with_tail)
    }

    /// Register a canonical [`ExecLayout::Ggml`] tensor under an explicit canonical key (for
    /// example after normalizing GGUF keys via [`map_gguf_tensor_name_with_options`]).
    pub fn register_ggml_tensor_with_key(
        &mut self,
        ctx: &StepCtx,
        canonical_key: impl Into<String>,
        wire: &WireTensor,
        raw_bytes_with_tail: &[u8],
    ) -> Result<()> {
        let placement = ExecLayout::ggml_placement(wire)
            .map_err(|e| Error::Weights(format!("GGML placement validation failed: {e}")))?;
        validate_ggml_row_tail_zeroed(&placement, raw_bytes_with_tail)
            .map_err(|e| Error::Weights(format!("GGML row-tail validation failed: {e}")))?;

        let logical_shape: Vec<usize> = wire
            .shape
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    Error::Weights(format!("tensor {:?} dim {d} overflows usize", wire.key))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let data_bytes = usize::try_from(placement.data_bytes)
            .map_err(|_| Error::Weights("GGML data_bytes overflows usize".into()))?;
        self.register_ggml_tensor_owned(
            ctx,
            canonical_key,
            placement,
            logical_shape,
            raw_bytes_with_tail[..data_bytes].to_vec(),
        )
    }

    fn register_ggml_tensor_owned(
        &mut self,
        ctx: &StepCtx,
        canonical_key: impl Into<String>,
        placement: GgmlPlacement,
        logical_shape: Vec<usize>,
        data_vec: Vec<u8>,
    ) -> Result<()> {
        let data_bytes = usize::try_from(placement.data_bytes)
            .map_err(|_| Error::Weights("GGML data_bytes overflows usize".into()))?;
        let min_alloc = usize::try_from(placement.alloc_bytes)
            .map_err(|_| Error::Weights("GGML alloc_bytes overflows usize".into()))?;
        let device_len = min_alloc.max(data_bytes + GGML_MATRIX_ROW_PADDING);
        let dev = upload_ggml_bytes_with_tail(ctx, data_vec, data_bytes, device_len)?;

        let ggml_type = ggml_quant_to_type(placement.quant);
        let key = canonical_key.into();
        self.weights.insert(
            key.clone(),
            LoadedWeight {
                key,
                logical_shape,
                format: LoadedWeightFormat::Ggml {
                    quant: placement.quant,
                    ggml_type,
                    placement,
                },
                tensor: dev,
                scale: None,
                scale_2: None,
            },
        );
        Ok(())
    }

    /// Register a plain (`F16`/`BF16`/`F32`/`FP8`) persistent tensor directly.
    pub fn register_plain_tensor(
        &mut self,
        key: impl Into<String>,
        logical_shape: Vec<usize>,
        tensor: Tensor,
    ) -> Result<()> {
        tensor.validate_live()?;
        let key = key.into();
        let dtype = tensor.dtype();
        self.weights.insert(
            key.clone(),
            LoadedWeight {
                key,
                logical_shape,
                format: LoadedWeightFormat::Plain { dtype },
                tensor,
                scale: None,
                scale_2: None,
            },
        );
        Ok(())
    }

    /// Load an entire component from a `cozytensors/1` [`Header`] using [`DirectReader`] with
    /// zero GGUF transcoding and strict [`ExecLayout::validate_canonical`] enforcement.
    ///
    /// Wire tensor keys are normalized through [`map_gguf_tensor_name_with_options`] (a no-op for
    /// already-HF keys such as `model.layers.0.*`, while seamlessly mapping native GGUF-keyed
    /// `.cozytensors` checkpoints such as `token_embd.weight` / `blk.0.*` / `output_norm.weight`),
    /// auto-detecting Gemma4 4-norm layouts when any tensor ends with `.post_ffw_norm.weight`.
    pub fn load_from_cozytensors_header<F>(
        ctx: &StepCtx,
        header: &Header,
        component: &str,
        chunk_path: F,
        reader_cfg: DirectReaderConfig,
    ) -> Result<Self>
    where
        F: FnMut(usize) -> io::Result<PathBuf>,
    {
        let comp = header.component(component).ok_or_else(|| {
            Error::Weights(format!(
                "GgmlWeightBank: cozytensors header missing component {component:?}"
            ))
        })?;
        let post_block_norms = comp
            .tensors
            .iter()
            .any(|t| t.key.ends_with(".post_ffw_norm.weight"));
        Self::load_from_cozytensors_header_with_options(
            ctx,
            header,
            component,
            post_block_norms,
            chunk_path,
            reader_cfg,
        )
    }

    /// Variant of [`Self::load_from_cozytensors_header`] accepting explicit `post_block_norms`
    /// control for GGUF-keyed checkpoints.
    pub fn load_from_cozytensors_header_with_options<F>(
        ctx: &StepCtx,
        header: &Header,
        component: &str,
        post_block_norms: bool,
        mut chunk_path: F,
        _reader_cfg: DirectReaderConfig,
    ) -> Result<Self>
    where
        F: FnMut(usize) -> io::Result<PathBuf>,
    {
        let mut open_chunks: BTreeMap<usize, File> = BTreeMap::new();
        Self::load_from_cozytensors_with_reader(
            ctx,
            header,
            component,
            post_block_norms,
            |loc, dst| read_location_cached_files(header, loc, &mut chunk_path, &mut open_chunks, dst),
        )
    }

    /// Load an entire `cozytensors/1` component using a custom byte reader (`DirectReader` for
    /// folder checkpoints or `Checkpoint::bytes_into` for portable single-file `.cozytensors`),
    /// normalizing GGUF/HF/MTP/PLE keys via [`canonicalize_qwen_tensor_key`], splitting fused MoE
    /// `ffn_gate_up_exps.weight` and fused GDN `ssm_ba.weight` stacks, offloading huge/FP8 PLE
    /// tables to [`HostPleTable`], normalizing squeezed GGUF shapes, and inverting GGUF `ssm_a`.
    pub fn load_from_cozytensors_with_reader<R>(
        ctx: &StepCtx,
        header: &Header,
        component: &str,
        post_block_norms: bool,
        read_location: R,
    ) -> Result<Self>
    where
        R: FnMut(&Location, &mut [u8]) -> Result<()>,
    {
        Self::load_from_cozytensors_with_regime(
            ctx,
            header,
            component,
            post_block_norms,
            false,
            read_location,
        )
    }

    pub fn load_from_cozytensors_with_regime<R: FnMut(&Location, &mut [u8]) -> Result<()>>(
        ctx: &StepCtx, header: &Header, component: &str, post_block_norms: bool, force_host_ple: bool, read_location: R,
    ) -> Result<Self> {
        Self::load_from_cozytensors_inner(ctx, header, component, post_block_norms, force_host_ple, false, read_location).map(|(b, _)| b)
    }

    /// Load a `cozytensors/1` component while planning [`MemoryRegime`] (`Resident`/`HostPle`/`StreamedExperts`) from wire sizes and `vram_budget_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_cozytensors_with_streamed_plan<R: FnMut(&Location, &mut [u8]) -> Result<()>>(
        ctx: &StepCtx, header: &Header, component: &str, cfg: &QwenLmConfig,
        kv_and_scratch_reserve_bytes: usize, vram_budget_bytes: Option<usize>, force_host_ple: bool, read_location: R,
    ) -> Result<(Self, StreamedExpertPlan, Option<HostExpertStore>)> {
        let comp = header.component(component).ok_or_else(|| Error::Weights(format!("missing component {component:?}")))?;
        let (mut backbone, mut ple, mut routed, mut slots) = (0usize, 0usize, 0usize, BTreeMap::<usize, usize>::new());
        for wire in &comp.tensors {
            if is_gemma4_audio_tensor_key(&wire.key) || is_vision_or_mmproj_tensor_key(&wire.key) { continue; }
            let layout = ExecLayout::validate_canonical(wire).map_err(|e| Error::Weights(e.to_string()))?;
            let wb = match layout {
                ExecLayout::Ggml(_) => ExecLayout::ggml_placement(wire).map_err(|e| Error::Weights(e.to_string()))?.data_bytes as usize,
                ExecLayout::Plain(_) => match &wire.body { Body::Data(l) => l.length as usize, _ => 0 },
                ExecLayout::Fp8Rowwise | ExecLayout::Nvfp4 => match &wire.body { Body::Encoded { parts, .. } => parts.iter().map(|p| p.length as usize).sum(), _ => 0 },
                _ => 0,
            };
            let ck = canonicalize_qwen_tensor_key(&wire.key, cfg.post_block_norms);
            match classify_weight_key(&ck) {
                WeightResidencyClass::HostPleTable => ple += wb,
                WeightResidencyClass::ResidentBackbone => backbone += wb,
                WeightResidencyClass::StreamedRoutedExpert => {
                    routed += wb;
                    if wire.shape.len() == 3 && wire.shape[0] > 0 && let Some(li) = parse_moe_layer_idx(&ck) {
                        let pad = if matches!(layout, ExecLayout::Ggml(_)) { GGML_MATRIX_ROW_PADDING * if ck.ends_with("gate_up_proj.weight") { 2 } else { 1 } } else { 0 };
                        *slots.entry(li).or_insert(0) += wb / (wire.shape[0] as usize) + pad;
                    }
                }
            }
        }
        let plan = StreamedExpertPlan::compute(cfg, backbone, ple, routed, slots.values().copied().max().unwrap_or(0), kv_and_scratch_reserve_bytes, vram_budget_bytes)?;
        let (bank, store) = Self::load_from_cozytensors_inner(ctx, header, component, cfg.post_block_norms, force_host_ple || plan.regime != MemoryRegime::Resident, plan.regime == MemoryRegime::StreamedExperts, read_location)?;
        Ok((bank, plan, store))
    }

    fn load_from_cozytensors_inner<R: FnMut(&Location, &mut [u8]) -> Result<()>>(
        ctx: &StepCtx, header: &Header, component: &str, post_block_norms: bool,
        force_host_ple: bool, stream_routed_experts: bool, mut read_location: R,
    ) -> Result<(Self, Option<HostExpertStore>)> {
        let comp = header.component(component).ok_or_else(|| Error::Weights(format!("GgmlWeightBank: cozytensors header missing component {component:?}")))?;
        let (mut bank, mut ple_scale, mut pending_experts) = (Self::new(), None, BTreeMap::<usize, PendingCozyExperts>::new());

        for wire in &comp.tensors {
            // Skip Gemma-4 audio tensors and vision/mmproj tensors on LM cold load
            // (vision towers load lazily on demand ONLY for multimodal requests).
            if is_gemma4_audio_tensor_key(&wire.key) || is_vision_or_mmproj_tensor_key(&wire.key) {
                continue;
            }
            let layout = ExecLayout::validate_canonical(wire)
                .map_err(|e| Error::Weights(format!("canonical ExecLayout check failed: {e}")))?;

            let canonical_key = canonicalize_qwen_tensor_key(&wire.key, post_block_norms);
            let mut logical_shape: Vec<usize> = wire
                .shape
                .iter()
                .map(|&d| {
                    usize::try_from(d).map_err(|_| {
                        Error::Weights(format!("tensor {:?} dim {d} overflows usize", wire.key))
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            // Normalize GGUF squeezed / 3D / 0D shapes to match `QwenLmModel`:
            // - `ffn_gate_inp_shexp.weight` is stored 1D `[d]` in GGUF -> `[1, d]`
            // - `ssm_conv1d.weight` may be `[qkv_dim, 1, k]` -> `[qkv_dim, k]`
            // - `layer_scalar` may be stored as a 0D scalar `[]` -> `[1]`
            if canonical_key.ends_with(".mlp.shared_expert_gate.weight") && logical_shape.len() == 1
            {
                logical_shape = vec![1, logical_shape[0]];
            } else if (canonical_key.ends_with(".linear_attn.conv1d.weight")
                || canonical_key.ends_with(".ple.conv1d.weight"))
                && logical_shape.len() == 3
                && logical_shape[1] == 1
            {
                logical_shape = vec![logical_shape[0], logical_shape[2]];
            } else if logical_shape.len() == 2
                && (canonical_key.ends_with(".hc_attn.norm.weight")
                    || canonical_key.ends_with(".hc_ffn.norm.weight")
                    || canonical_key == "model.output_hc.norm.weight"
                    || canonical_key.ends_with(".nextn.hc_head_norm.weight")
                    || canonical_key.ends_with(".ple.norm_key.weight")
                    || canonical_key.ends_with(".ple.norm_query.weight")
                    || canonical_key.ends_with(".ple.norm_conv.weight"))
            {
                logical_shape = vec![logical_shape[0] * logical_shape[1]];
            } else if canonical_key.ends_with(".layer_scalar") && logical_shape.is_empty() {
                logical_shape = vec![1];
            }

            match layout {
                ExecLayout::Ggml(_) => {
                    let placement = ExecLayout::ggml_placement(wire)
                        .map_err(|e| Error::Weights(e.to_string()))?;
                    let data_bytes = usize::try_from(placement.data_bytes)
                        .map_err(|_| Error::Weights("GGML data_bytes overflow".into()))?;
                    let mut buf = vec![0u8; data_bytes];
                    let Body::Encoded { parts, .. } = &wire.body else {
                        unreachable!("ExecLayout::Ggml requires Body::Encoded");
                    };
                    let loc = parts[0].at();
                    read_location(&loc, &mut buf)?;

                    // Host-resident PLE table (`cr-421`): quantized PLE tables ALWAYS stay host-resident
                    // because `ple_gather_conv_f32` expects dense FP32/FP16/BF16 staged rows.
                    if canonical_key == "model.ple_embed.weight" && logical_shape.len() == 2 {
                        let gtype = ggml_quant_to_type(placement.quant);
                        buf.truncate(data_bytes);
                        let host_ple = HostPleTable::new(
                            logical_shape[0],
                            logical_shape[1],
                            HostPleDType::Ggml(gtype),
                            ple_scale.unwrap_or(1.0),
                            buf,
                        )?;
                        bank.set_host_ple(host_ple);
                        continue;
                    }

                    // Split fused GDN `ssm_ba.weight` (`[2 * hv, d]`) into `in_proj_b` + `in_proj_a`.
                    if let Some(prefix) =
                        canonical_key.strip_suffix(".linear_attn.in_proj_ba.weight")
                        && logical_shape.len() == 2
                        && logical_shape[0].is_multiple_of(2)
                    {
                        let half_rows = logical_shape[0] / 2;
                        let cols = logical_shape[1];
                        let row_bytes = usize::try_from(placement.row_bytes)
                            .map_err(|_| Error::Weights("GGML row_bytes overflow".into()))?;
                        let half_bytes = half_rows * row_bytes;
                        let gtype = ggml_quant_to_type(placement.quant);
                        bank.register_ggml_raw(
                            ctx,
                            format!("{prefix}.linear_attn.in_proj_b.weight"),
                            vec![half_rows, cols],
                            gtype,
                            &buf[..half_bytes],
                        )?;
                        bank.register_ggml_raw(
                            ctx,
                            format!("{prefix}.linear_attn.in_proj_a.weight"),
                            vec![half_rows, cols],
                            gtype,
                            &buf[half_bytes..2 * half_bytes],
                        )?;
                        continue;
                    }

                    // Zero-transcoding split of fused MoE `[E, 2 * inter, d]`
                    // `ffn_gate_up_exps.weight` into separate `[E, inter, d]` `gate_proj` and
                    // `up_proj` GGML stacks for fused SwiGLU `mmvq`.
                    if let Some(prefix) =
                        canonical_key.strip_suffix(".mlp.experts.gate_up_proj.weight")
                        && logical_shape.len() == 3
                        && logical_shape[1].is_multiple_of(2)
                    {
                        let n_exp = logical_shape[0];
                        let inter = logical_shape[1] / 2;
                        let cols = logical_shape[2];
                        let row_bytes = usize::try_from(placement.row_bytes)
                            .map_err(|_| Error::Weights("GGML row_bytes overflow".into()))?;
                        let half_exp_bytes = inter * row_bytes;
                        let full_exp_bytes = logical_shape[1] * row_bytes;
                        let mut gate_raw = vec![0u8; n_exp * half_exp_bytes];
                        let mut up_raw = vec![0u8; n_exp * half_exp_bytes];
                        for e in 0..n_exp {
                            let src_base = e * full_exp_bytes;
                            let dst_base = e * half_exp_bytes;
                            gate_raw[dst_base..dst_base + half_exp_bytes]
                                .copy_from_slice(&buf[src_base..src_base + half_exp_bytes]);
                            up_raw[dst_base..dst_base + half_exp_bytes].copy_from_slice(
                                &buf[src_base + half_exp_bytes..src_base + full_exp_bytes],
                            );
                        }
                        let half_shape = vec![n_exp, inter, cols];
                        let gtype = ggml_quant_to_type(placement.quant);
                        if stream_routed_experts && let Some(li) = parse_moe_layer_idx(&canonical_key) {
                            let entry = pending_experts.entry(li).or_default();
                            entry.gate = Some((gate_raw, Some(gtype), None, n_exp, inter, cols));
                            entry.up = Some((up_raw, Some(gtype), None, n_exp, inter, cols));
                            continue;
                        }
                        bank.register_ggml_raw_owned(
                            ctx,
                            format!("{prefix}.mlp.experts.gate_proj.weight"),
                            half_shape.clone(),
                            gtype,
                            gate_raw,
                        )?;
                        bank.register_ggml_raw_owned(
                            ctx,
                            format!("{prefix}.mlp.experts.up_proj.weight"),
                            half_shape,
                            gtype,
                            up_raw,
                        )?;
                        continue;
                    }

                    if stream_routed_experts && logical_shape.len() == 3 && let Some(li) = parse_moe_layer_idx(&canonical_key) && is_stacked_expert_proj_key(&canonical_key) {
                        stash_pending_expert(&mut pending_experts, li, &canonical_key, buf, Some(ggml_quant_to_type(placement.quant)), None, &logical_shape);
                        continue;
                    }

                    bank.register_ggml_tensor_owned(ctx, canonical_key, placement, logical_shape, buf)?;
                }
                ExecLayout::Plain(ref wire_dt) => {
                    let dt = wire_dtype_to_strassen(wire_dt)?;
                    let Body::Data(loc) = &wire.body else {
                        unreachable!("ExecLayout::Plain requires Body::Data");
                    };
                    let byte_len = usize::try_from(loc.length)
                        .map_err(|_| Error::Weights("plain tensor length overflow".into()))?;
                    let mut buf = vec![0u8; byte_len];
                    read_location(loc, &mut buf)?;

                    if canonical_key == "model.ple_embed.scale"
                        && dt == DType::F32
                        && buf.len() >= 4
                    {
                        let s = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                        ple_scale = Some(s);
                        bank.set_ple_scale(s);
                        continue;
                    }

                    // Keep PLE table in pageable host RAM (`MemoryRegime::HostPle`) whenever
                    // explicitly requested, stored as FP8 E4M3 (unsupported by resident GPU
                    // `ple_gather_conv_f32`), or larger than `PLE_AUTO_HOST_MIN_BYTES` (4 GiB).
                    if canonical_key == "model.ple_embed.weight"
                        && logical_shape.len() == 2
                        && (force_host_ple
                            || dt == DType::Fp8E4m3
                            || byte_len > PLE_AUTO_HOST_MIN_BYTES)
                    {
                        let ple_dt = HostPleDType::from_plain_dtype(dt)?;
                        let host_ple = HostPleTable::new(
                            logical_shape[0],
                            logical_shape[1],
                            ple_dt,
                            ple_scale.unwrap_or(1.0),
                            buf,
                        )?;
                        bank.set_host_ple(host_ple);
                        continue;
                    }

                    if let Some(prefix) =
                        canonical_key.strip_suffix(".linear_attn.in_proj_ba.weight")
                        && logical_shape.len() == 2
                        && logical_shape[0].is_multiple_of(2)
                    {
                        let half_rows = logical_shape[0] / 2;
                        let cols = logical_shape[1];
                        let half_bytes = half_rows * cols * dt.byte_size();
                        for (k, bytes) in [
                            (
                                format!("{prefix}.linear_attn.in_proj_b.weight"),
                                buf[..half_bytes].to_vec(),
                            ),
                            (
                                format!("{prefix}.linear_attn.in_proj_a.weight"),
                                buf[half_bytes..2 * half_bytes].to_vec(),
                            ),
                        ] {
                            let mut dev = ctx.alloc_persistent([half_rows, cols], dt)?;
                            let host = Tensor::from_host_bytes(bytes, [half_rows, cols], dt)?;
                            copy_into(ctx, &host, &mut dev)?;
                            bank.register_plain_tensor(k, vec![half_rows, cols], dev)?;
                        }
                        continue;
                    }

                    if let Some(prefix) =
                        canonical_key.strip_suffix(".mlp.experts.gate_up_proj.weight")
                        && logical_shape.len() == 3
                        && logical_shape[1].is_multiple_of(2)
                    {
                        let n_exp = logical_shape[0];
                        let inter = logical_shape[1] / 2;
                        let cols = logical_shape[2];
                        let row_bytes = cols * dt.byte_size();
                        let half_exp_bytes = inter * row_bytes;
                        let full_exp_bytes = logical_shape[1] * row_bytes;
                        let mut gate_raw = vec![0u8; n_exp * half_exp_bytes];
                        let mut up_raw = vec![0u8; n_exp * half_exp_bytes];
                        for e in 0..n_exp {
                            let src_base = e * full_exp_bytes;
                            let dst_base = e * half_exp_bytes;
                            gate_raw[dst_base..dst_base + half_exp_bytes]
                                .copy_from_slice(&buf[src_base..src_base + half_exp_bytes]);
                            up_raw[dst_base..dst_base + half_exp_bytes].copy_from_slice(
                                &buf[src_base + half_exp_bytes..src_base + full_exp_bytes],
                            );
                        }
                        let half_shape = vec![n_exp, inter, cols];
                        if stream_routed_experts && let Some(li) = parse_moe_layer_idx(&canonical_key) {
                            let entry = pending_experts.entry(li).or_default();
                            entry.gate = Some((gate_raw, None, Some(dt), n_exp, inter, cols));
                            entry.up = Some((up_raw, None, Some(dt), n_exp, inter, cols));
                            continue;
                        }
                        for (k, bytes) in [
                            (format!("{prefix}.mlp.experts.gate_proj.weight"), gate_raw),
                            (format!("{prefix}.mlp.experts.up_proj.weight"), up_raw),
                        ] {
                            let mut dev = ctx.alloc_persistent(half_shape.as_slice(), dt)?;
                            let host = Tensor::from_host_bytes(bytes, half_shape.as_slice(), dt)?;
                            copy_into(ctx, &host, &mut dev)?;
                            bank.register_plain_tensor(k, half_shape.clone(), dev)?;
                        }
                        continue;
                    }

                    if stream_routed_experts && logical_shape.len() == 3 && let Some(li) = parse_moe_layer_idx(&canonical_key) && is_stacked_expert_proj_key(&canonical_key) {
                        stash_pending_expert(&mut pending_experts, li, &canonical_key, buf, None, Some(dt), &logical_shape);
                        continue;
                    }

                    // `llama.cpp` GGUFs store `blk.{i}.ssm_a = -exp(A_log)` (strictly negative
                    // F32), whereas `qwen-lm`'s `gdn_decay_gate` computes `-exp(A_log)`. Invert
                    // back to `A_log` when loading GGUF-keyed `ssm_a` tensors.
                    if (wire.key.ends_with(".ssm_a") || wire.key.ends_with(".ssm_a.weight"))
                        && canonical_key.ends_with(".linear_attn.A_log")
                        && dt == DType::F32
                        && buf.len().is_multiple_of(4)
                    {
                        let vals: Vec<f32> = buf
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect();
                        if !vals.is_empty() && vals.iter().all(|&v| v < 0.0) {
                            let mut converted = Vec::with_capacity(buf.len());
                            for v in vals {
                                let a_log = (-v).max(1e-30_f32).ln();
                                converted.extend_from_slice(&a_log.to_le_bytes());
                            }
                            buf = converted;
                        }
                    }

                    let mut dev = ctx.alloc_persistent(logical_shape.as_slice(), dt)?;
                    let host = Tensor::from_host_bytes(buf, logical_shape.as_slice(), dt)?;
                    copy_into(ctx, &host, &mut dev)?;
                    if let Some(layer_idx) = parse_layer_scalar_index(&canonical_key)
                        && let Some(&scalar) = ctx.to_host_f32(&dev)?.first()
                    {
                        bank.record_layer_scalar(layer_idx, scalar);
                    }
                    bank.register_plain_tensor(canonical_key, logical_shape, dev)?;
                }
                ExecLayout::Fp8Rowwise => {
                    let Body::Encoded { parts, .. } = &wire.body else {
                        unreachable!("Fp8Rowwise requires Body::Encoded");
                    };
                    let w_part = parts
                        .iter()
                        .find(|p| p.role == "weight")
                        .ok_or_else(|| Error::Weights("Fp8Rowwise missing weight part".into()))?;
                    let s_part = parts
                        .iter()
                        .find(|p| p.role == "scale")
                        .ok_or_else(|| Error::Weights("Fp8Rowwise missing scale part".into()))?;
                    let w_len = usize::try_from(w_part.length)
                        .map_err(|_| Error::Weights("Fp8Rowwise weight len overflow".into()))?;
                    let s_len = usize::try_from(s_part.length)
                        .map_err(|_| Error::Weights("Fp8Rowwise scale len overflow".into()))?;
                    let mut w_buf = vec![0u8; w_len];
                    let mut s_buf = vec![0u8; s_len];
                    read_location(&w_part.at(), &mut w_buf)?;
                    read_location(&s_part.at(), &mut s_buf)?;
                    if canonical_key == "model.ple_embed.weight" {
                        let [rows, dim] = logical_shape[..] else {
                            return Err(Error::Weights("expected a 2D FP8 PLE table".into()));
                        };
                        let hp = HostPleTable::new(rows, dim, HostPleDType::Fp8E4m3,
                            ple_scale.unwrap_or(1.0), w_buf)?
                            .with_row_scales(&s_buf, wire_dtype_to_strassen(&s_part.dtype)?)?;
                        bank.set_host_ple(hp);
                        continue;
                    }
                    let mut w_dev = ctx.alloc_persistent(logical_shape.as_slice(), DType::Fp8E4m3)?;
                    let w_host =
                        Tensor::from_host_bytes(w_buf, logical_shape.as_slice(), DType::Fp8E4m3)?;
                    copy_into(ctx, &w_host, &mut w_dev)?;

                    let s_dt = wire_dtype_to_strassen(&s_part.dtype)?;
                    let s_shape: Vec<usize> = s_part.shape.iter().map(|&d| d as usize).collect();
                    let mut s_dev = ctx.alloc_persistent(s_shape.as_slice(), s_dt)?;
                    let s_host = Tensor::from_host_bytes(s_buf, s_shape.as_slice(), s_dt)?;
                    copy_into(ctx, &s_host, &mut s_dev)?;

                    bank.weights.insert(
                        canonical_key.clone(),
                        LoadedWeight {
                            key: canonical_key,
                            logical_shape,
                            format: LoadedWeightFormat::Fp8Rowwise,
                            tensor: w_dev,
                            scale: Some(s_dev),
                            scale_2: None,
                        },
                    );
                }
                ExecLayout::Nvfp4 => {
                    let Body::Encoded { parts, .. } = &wire.body else {
                        unreachable!("Nvfp4 requires Body::Encoded");
                    };
                    let find = |role: &str| {
                        parts
                            .iter()
                            .find(|p| p.role == role)
                            .ok_or_else(|| Error::Weights(format!("Nvfp4 missing {role} part")))
                    };
                    let w_part = find("weight")?;
                    let s_part = find("scale")?;
                    let s2_part = find("scale_2")?;
                    let mut w_buf = vec![0u8; w_part.length as usize];
                    let mut s_buf = vec![0u8; s_part.length as usize];
                    let mut s2_buf = vec![0u8; s2_part.length as usize];
                    read_location(&w_part.at(), &mut w_buf)?;
                    read_location(&s_part.at(), &mut s_buf)?;
                    read_location(&s2_part.at(), &mut s2_buf)?;
                    let mut w_dev = ctx.alloc_persistent([w_buf.len()], DType::U8)?;
                    copy_into(
                        ctx,
                        &Tensor::from_host_bytes(w_buf, [w_part.length as usize], DType::U8)?,
                        &mut w_dev,
                    )?;
                    let s_shape: Vec<usize> = s_part.shape.iter().map(|&d| d as usize).collect();
                    let mut s_dev = ctx.alloc_persistent(s_shape.as_slice(), DType::Fp8E4m3)?;
                    copy_into(
                        ctx,
                        &Tensor::from_host_bytes(s_buf, s_shape.as_slice(), DType::Fp8E4m3)?,
                        &mut s_dev,
                    )?;
                    let mut s2_dev = ctx.alloc_persistent([1], DType::F32)?;
                    copy_into(
                        ctx,
                        &Tensor::from_host_bytes(s2_buf, [1], DType::F32)?,
                        &mut s2_dev,
                    )?;
                    bank.weights.insert(
                        canonical_key.clone(),
                        LoadedWeight {
                            key: canonical_key,
                            logical_shape,
                            format: LoadedWeightFormat::Nvfp4,
                            tensor: w_dev,
                            scale: Some(s_dev),
                            scale_2: Some(s2_dev),
                        },
                    );
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "GgmlWeightBank: tensor {:?} has unsupported layout {other:?}",
                        wire.key
                    )));
                }
            }
        }

        let store = if stream_routed_experts { Some(assemble_pending_expert_store(pending_experts)?) } else { None };
        Ok((bank, store))
    }

    /// Look up a validated 2D GGML matrix `[expected_rows, expected_cols]`.
    pub fn get_ggml_matrix(
        &self,
        key: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Option<(&Tensor, GgmlType, GgmlPlacement)>> {
        let Some(entry) = self.weights.get(key) else {
            return Ok(None);
        };
        let LoadedWeightFormat::Ggml {
            ggml_type,
            placement,
            ..
        } = entry.format
        else {
            return Ok(None);
        };
        if entry.logical_shape != [expected_rows, expected_cols] {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} shape {:?} != expected [{expected_rows}, {expected_cols}]",
                entry.logical_shape
            )));
        }
        Ok(Some((&entry.tensor, ggml_type, placement)))
    }

    /// Look up a validated 3D stacked MoE GGML weight `[E, rows_per_expert, cols]`.
    pub fn get_ggml_moe_stack(
        &self,
        key: &str,
        expected_experts: usize,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Option<(&Tensor, GgmlType, GgmlPlacement)>> {
        let Some(entry) = self.weights.get(key) else {
            return Ok(None);
        };
        let LoadedWeightFormat::Ggml {
            ggml_type,
            placement,
            ..
        } = entry.format
        else {
            return Ok(None);
        };
        let Some(moe) = placement.moe_experts else {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} missing stacked MoE placement metadata"
            )));
        };
        if moe.expert_count as usize != expected_experts
            || moe.rows_per_expert as usize != expected_rows
            || placement.row_elements as usize != expected_cols
        {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} MoE stack [E={}, N={}, K={}] != expected [{expected_experts}, {expected_rows}, {expected_cols}]",
                moe.expert_count, moe.rows_per_expert, placement.row_elements
            )));
        }
        Ok(Some((&entry.tensor, ggml_type, placement)))
    }

    /// Look up a validated 3D stacked plain (`F32`/`Fp16`/`Bf16`) MoE weight `[E, rows, cols]`.
    pub fn get_plain_moe_stack(
        &self,
        key: &str,
        expected_experts: usize,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Option<&Tensor>> {
        let Some(entry) = self.weights.get(key) else {
            return Ok(None);
        };
        let LoadedWeightFormat::Plain { .. } = entry.format else {
            return Ok(None);
        };
        if entry.logical_shape != [expected_experts, expected_rows, expected_cols] {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} plain MoE stack {:?} != expected [{expected_experts}, {expected_rows}, {expected_cols}]",
                entry.logical_shape
            )));
        }
        Ok(Some(&entry.tensor))
    }

    /// Look up a validated 2D plain (`F32`/`Fp16`/`Bf16`) matrix `[expected_rows, expected_cols]`.
    pub fn get_plain_matrix(
        &self,
        key: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Option<&Tensor>> {
        let Some(entry) = self.weights.get(key) else {
            return Ok(None);
        };
        let LoadedWeightFormat::Plain { .. } = entry.format else {
            return Ok(None);
        };
        if entry.logical_shape != [expected_rows, expected_cols] {
            return Err(Error::Weights(format!(
                "GgmlWeightBank {key:?} plain matrix {:?} != expected [{expected_rows}, {expected_cols}]",
                entry.logical_shape
            )));
        }
        Ok(Some(&entry.tensor))
    }

    /// Stack multiple contiguous 2D GGML matrices sharing identical `GgmlType` and `in_features == cols`
    /// into ONE row-concatenated persistent matrix `dst_key`, immediately dropping the source keys
    /// so steady-state VRAM overhead is `<= 0` bytes.
    fn fuse_ggml_row_stack(
        &mut self,
        ctx: &StepCtx,
        src_keys: &[String],
        dst_key: String,
        cols: usize,
    ) -> Result<bool> {
        if src_keys.len() < 2 {
            return Ok(false);
        }
        if self.weights.contains_key(&dst_key) {
            return Ok(true);
        }
        let mut first_quant: Option<(GgmlQuant, GgmlType)> = None;
        let mut row_counts = Vec::with_capacity(src_keys.len());
        for k in src_keys {
            let Some(w) = self.weights.get(k) else {
                return Ok(false);
            };
            let LoadedWeightFormat::Ggml {
                quant, ggml_type, ..
            } = w.format
            else {
                return Ok(false);
            };
            if !ggml_type.is_mmvq_mmq_weight()
                || w.logical_shape.len() != 2
                || w.logical_shape[1] != cols
                || w.logical_shape[0] == 0
            {
                return Ok(false);
            }
            if let Some((_, expected_ty)) = first_quant {
                if ggml_type != expected_ty {
                    return Ok(false);
                }
            } else {
                first_quant = Some((quant, ggml_type));
            }
            row_counts.push(w.logical_shape[0]);
        }
        let Some((quant, ggml_type)) = first_quant else {
            return Ok(false);
        };
        let row_bytes = ggml_type.row_bytes(cols)?;
        let total_rows: usize = row_counts.iter().sum();
        let total_data = total_rows * row_bytes;
        let device_len = total_data + GGML_MATRIX_ROW_PADDING;

        let fused_dev = ctx.alloc_persistent([device_len], DType::U8)?;
        {
            let mut offset = 0usize;
            for (k, &rows) in src_keys.iter().zip(&row_counts) {
                let data_len = rows * row_bytes;
                let src_t = &self.weights[k].tensor;
                let mut dst_slice = fused_dev.narrow(0, offset, data_len)?;
                copy_into(ctx, &src_t.narrow(0, 0, data_len)?, &mut dst_slice)?;
                offset += data_len;
            }
            let zeros = Tensor::from_host_bytes(
                vec![0u8; GGML_MATRIX_ROW_PADDING],
                [GGML_MATRIX_ROW_PADDING],
                DType::U8,
            )?;
            let mut dst_tail = fused_dev.narrow(0, total_data, GGML_MATRIX_ROW_PADDING)?;
            copy_into(ctx, &zeros, &mut dst_tail)?;
        }

        for k in src_keys {
            self.weights.remove(k);
        }

        let placement = GgmlPlacement {
            quant,
            row_elements: cols as u64,
            row_bytes: row_bytes as u64,
            total_rows: total_rows as u64,
            data_bytes: total_data as u64,
            zeroed_tail_bytes: GGML_MATRIX_ROW_PADDING as u64,
            alloc_bytes: device_len as u64,
            moe_experts: None,
        };
        self.weights.insert(
            dst_key.clone(),
            LoadedWeight {
                key: dst_key,
                logical_shape: vec![total_rows, cols],
                format: LoadedWeightFormat::Ggml {
                    quant,
                    ggml_type,
                    placement,
                },
                tensor: fused_dev,
                scale: None,
                scale_2: None,
            },
        );
        Ok(true)
    }

    /// Stack two contiguous 2D plain (`F32`/`Fp16`/`Bf16`) matrices sharing identical `DType` and
    /// `in_features == cols` into ONE row-concatenated persistent matrix `dst_key`, keeping
    /// originals intact if needed or dropping them cleanly (`<= 0` steady-state VRAM overhead).
    fn fuse_plain_row_stack(
        &mut self,
        ctx: &StepCtx,
        src_keys: &[String],
        dst_key: String,
        cols: usize,
    ) -> Result<bool> {
        if src_keys.len() < 2 {
            return Ok(false);
        }
        if self.weights.contains_key(&dst_key) {
            return Ok(true);
        }
        let mut first_dt: Option<DType> = None;
        let mut row_counts = Vec::with_capacity(src_keys.len());
        for k in src_keys {
            let Some(w) = self.weights.get(k) else {
                return Ok(false);
            };
            let LoadedWeightFormat::Plain { dtype } = w.format else {
                return Ok(false);
            };
            if !matches!(dtype, DType::F32 | DType::Fp16 | DType::Bf16)
                || w.logical_shape.len() != 2
                || w.logical_shape[1] != cols
                || w.logical_shape[0] == 0
            {
                return Ok(false);
            }
            if let Some(expected_dt) = first_dt {
                if dtype != expected_dt {
                    return Ok(false);
                }
            } else {
                first_dt = Some(dtype);
            }
            row_counts.push(w.logical_shape[0]);
        }
        let Some(dtype) = first_dt else {
            return Ok(false);
        };
        let total_rows: usize = row_counts.iter().sum();
        let fused_dev = ctx.alloc_persistent([total_rows, cols], dtype)?;
        {
            let mut row_off = 0usize;
            for (k, &rows) in src_keys.iter().zip(&row_counts) {
                let src_t = &self.weights[k].tensor;
                let mut dst_slice = fused_dev.narrow(0, row_off, rows)?;
                copy_into(ctx, src_t, &mut dst_slice)?;
                row_off += rows;
            }
        }
        self.register_plain_tensor(dst_key, vec![total_rows, cols], fused_dev)?;
        Ok(true)
    }

    /// Fuse contiguous 2D input projections across BOTH Full/QSA attention layers AND hybrid Gated
    /// DeltaNet (`GDN`) layers (`cr-401` M2E / M2F):
    /// - Full / QSA Attention (`!cfg.use_qkv_bias`, owned KV):
    ///   - `q_proj + k_proj + v_proj` -> `self_attn.qkv_proj.weight` (identical GGML type), OR
    ///   - `q_proj + k_proj` -> `self_attn.qk_proj.weight` when `v_proj` uses a different quant
    ///     (common in real `Q4_K_M` checkpoints where `q/k` are `Q4_K` and `v` is `Q6_K`!).
    /// - Gated DeltaNet (`GDN`, 30/40 layers in `qwen4-35b-a3b`):
    ///   - `in_proj_qkv + in_proj_z + in_proj_a + in_proj_b` -> `linear_attn.in_proj_qkvzab.weight`
    ///     when all 4 share GGML type, OR
    ///   - `in_proj_qkv + in_proj_z` -> `linear_attn.in_proj_qkvz.weight` AND
    ///     `in_proj_a + in_proj_b` -> `linear_attn.in_proj_ab.weight` (GGML or plain float!).
    ///
    /// Returns the number of fused attention + GDN layers.
    pub fn fuse_qkv_projections(&mut self, ctx: &StepCtx, cfg: &QwenLmConfig) -> Result<usize> {
        let d = cfg.hidden_size;
        let mut fused = 0usize;
        for (layer_idx, attn) in cfg.layer_attention.iter().enumerate() {
            match attn {
                LayerAttentionKind::FullAttention {
                    shared_kv_source_layer: None,
                    ..
                }
                | LayerAttentionKind::QsaSparseAttention { .. } => {
                    if cfg.use_qkv_bias {
                        continue;
                    }
                    let sa = format!("model.layers.{layer_idx}.self_attn");
                    let q_key = format!("{sa}.q_proj.weight");
                    let k_key = format!("{sa}.k_proj.weight");
                    let v_key = format!("{sa}.v_proj.weight");
                    let fused_layer = self.fuse_ggml_row_stack(
                        ctx,
                        &[q_key.clone(), k_key.clone(), v_key],
                        format!("{sa}.qkv_proj.weight"),
                        d,
                    )? || self.fuse_ggml_row_stack(
                        ctx,
                        &[q_key, k_key],
                        format!("{sa}.qk_proj.weight"),
                        d,
                    )?;
                    if fused_layer {
                        fused += 1;
                    }
                }
                LayerAttentionKind::GatedDeltaNet { .. } => {
                    let la = format!("model.layers.{layer_idx}.linear_attn");
                    let qkv_key = format!("{la}.in_proj_qkv.weight");
                    let z_key = format!("{la}.in_proj_z.weight");
                    let a_key = format!("{la}.in_proj_a.weight");
                    let b_key = format!("{la}.in_proj_b.weight");
                    if self.fuse_ggml_row_stack(
                        ctx,
                        &[
                            qkv_key.clone(),
                            z_key.clone(),
                            a_key.clone(),
                            b_key.clone(),
                        ],
                        format!("{la}.in_proj_qkvzab.weight"),
                        d,
                    )? {
                        fused += 1;
                    } else {
                        let fused_qkvz = self.fuse_ggml_row_stack(
                            ctx,
                            &[qkv_key, z_key],
                            format!("{la}.in_proj_qkvz.weight"),
                            d,
                        )?;
                        let fused_ab = self.fuse_ggml_row_stack(
                            ctx,
                            &[a_key.clone(), b_key.clone()],
                            format!("{la}.in_proj_ab.weight"),
                            d,
                        )? || self.fuse_plain_row_stack(
                            ctx,
                            &[a_key, b_key],
                            format!("{la}.in_proj_ab.weight"),
                            d,
                        )?;
                        if fused_qkvz || fused_ab {
                            fused += 1;
                        }
                    }
                }
                LayerAttentionKind::FullAttention {
                    shared_kv_source_layer: Some(_),
                    ..
                } => {}
            }
        }
        Ok(fused)
    }

    /// Count how many layers currently have fused attention (`qkv_proj` / `qk_proj`) or fused GDN
    /// (`in_proj_qkvzab` / `in_proj_qkvz` / `in_proj_ab`) weights loaded.
    pub fn fused_qkv_layer_count(&self, cfg: &QwenLmConfig) -> usize {
        (0..cfg.num_hidden_layers)
            .filter(|&i| {
                self.weights
                    .contains_key(&format!("model.layers.{i}.self_attn.qkv_proj.weight"))
                    || self
                        .weights
                        .contains_key(&format!("model.layers.{i}.self_attn.qk_proj.weight"))
                    || self
                        .weights
                        .contains_key(&format!("model.layers.{i}.linear_attn.in_proj_qkvzab.weight"))
                    || self
                        .weights
                        .contains_key(&format!("model.layers.{i}.linear_attn.in_proj_qkvz.weight"))
                    || self
                        .weights
                        .contains_key(&format!("model.layers.{i}.linear_attn.in_proj_ab.weight"))
            })
            .count()
    }
}

/// Read a single tensor location via cached chunk `File` handles + positioned `pread` (zero
/// per-tensor file reopen or SHA-256 plan overhead on cold loads).
fn read_location_cached_files<F>(
    header: &Header,
    loc: &Location,
    chunk_path: &mut F,
    open_chunks: &mut BTreeMap<usize, File>,
    dst: &mut [u8],
) -> Result<()>
where
    F: FnMut(usize) -> io::Result<PathBuf>,
{
    let mut rest = dst;
    for cs in header.spans(loc) {
        let len = usize::try_from(cs.length)
            .map_err(|_| Error::Weights("chunk span length overflow".into()))?;
        if len > rest.len() {
            return Err(Error::Weights("chunk span exceeds destination buffer".into()));
        }
        let (head, tail) = rest.split_at_mut(len);
        let file = match open_chunks.entry(cs.chunk) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let path = chunk_path(cs.chunk).map_err(Error::Io)?;
                e.insert(File::open(path).map_err(Error::Io)?)
            }
        };
        read_file_exact_at(file, head, cs.start).map_err(Error::Io)?;
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(Error::Weights("chunk spans shorter than destination buffer".into()));
    }
    Ok(())
}

// ============================================================================
// 2. Whole-Token CUDA Graph Key & Bounded-LRU RAII Cache
// ============================================================================

/// Structural capture key for a whole-token LLM decode CUDA graph (`M = 1..=8`).
///
/// Intentionally omits `seq_len`: because `DeviceKvCache` uses fixed-VA VMM allocations and
/// `ggml_set_kv_max` updates `KV_max[]` on device from `d_seq_len`, every token generated from
/// `seq_len = 1` through `kv_capacity` hits the EXACT same [`DecodeGraphKey`] with zero graph
/// re-capture!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecodeGraphKey {
    pub model_id: u64,
    pub batch_m: usize,
    pub kv_capacity: usize,
    pub has_mtp: bool,
    pub kv_dtype: KvDType,
    pub workspace_va_fingerprint: u64,
    pub scratch_gen: u64,
}

impl DecodeGraphKey {
    /// Convert into a complete structural [`strassen::toolkit::graph_cache::GraphKey`].
    pub fn to_graph_key(&self) -> Result<GraphKey> {
        let regime = ExecutionRegime::new(format!(
            "qwen_decode_m{}_cap{}_mtp{}_{}",
            self.batch_m,
            self.kv_capacity,
            u8::from(self.has_mtp),
            self.kv_dtype.as_str()
        ));
        let tok_sig = TensorSig::from_contiguous(&[self.batch_m], DType::I32, 0)?;
        let mask_sig =
            TensorSig::from_contiguous(&[1, self.batch_m, self.kv_capacity], DType::Fp16, 0)?;
        Ok(GraphKey::builder(0, u16::from(self.has_mtp))
            .model_instance_id(self.model_id)
            .workspace_va_fingerprint(self.workspace_va_fingerprint)
            .scratch_gen(self.scratch_gen)
            .attention_policy_hash(self.kv_dtype.ggml_type().as_raw() as u64)
            .regime(&regime)
            .push_io_sig(tok_sig)
            .push_io_sig(mask_sig)
            .build())
    }
}

/// Outcome of dispatching a whole-token decode step through [`DecodeGraphCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeGraphRunOutcome {
    pub cache_outcome: GraphLookupOutcome,
    pub step_outcome: GraphRunOutcome,
    pub key_fingerprint: u64,
}

/// Combined telemetry from [`DecodeGraphCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeGraphStats {
    pub cache: GraphCacheStats,
    pub step: GraphStats,
    /// Maximum segment count across all captured entries (`1` for pure monolithic single-graph).
    pub max_captured_segments: usize,
    /// True if any captured graph contains a `ctx.no_graph` eager break segment (`false` = monolithic!).
    pub any_eager_segments: bool,
}

#[derive(Debug, Clone, Copy)]
struct DecodeGraphSlotMeta {
    step_block_id: usize,
    step_phase_id: u16,
    geometry_hash: u64,
}

/// Bounded-LRU RAII whole-token CUDA Graph cache pairing Strassen's structural
/// [`GraphCache`] + [`GraphOwner`] with live CUDA stream capture/replay via [`StepGraph`].
pub struct DecodeGraphCache {
    cache: GraphCache<DecodeGraphSlotMeta>,
    owner: GraphOwner<DecodeGraphSlotMeta>,
    step_graph: StepGraph,
    // Released after the captured graph objects, so a slot cannot be reclaimed early.
    namespace: Option<std::sync::Arc<()>>,
}

#[derive(Default)]
struct DecodeNamespaces(Vec<std::sync::Weak<()>>);

impl DecodeNamespaces {
    fn acquire(&mut self) -> Result<(u16, std::sync::Arc<()>)> {
        // Recycle the lowest vacant namespace. Engine graph slots are bounded
        // and persist across owners, so an ever-increasing counter leaks slots.
        let index = self.0.iter().position(|owner| owner.strong_count() == 0)
            .unwrap_or(self.0.len());
        let ns = u16::try_from(0x8000 + index)
            .map_err(|_| Error::Schedule("too many live Qwen graph sessions".into()))?;
        let owner = std::sync::Arc::new(());
        if index == self.0.len() {
            self.0.push(std::sync::Arc::downgrade(&owner));
        } else {
            self.0[index] = std::sync::Arc::downgrade(&owner);
        }
        Ok((ns, owner))
    }
}

#[test]
fn live_qwen_graph_owners_do_not_collide_or_leak_slots() {
    let mut pool = DecodeNamespaces::default();
    let (first, lease) = pool.acquire().unwrap();
    let (second, _other) = pool.acquire().unwrap();
    assert_ne!(first, second);
    drop(lease);
    for _ in 0..4096 {
        assert_eq!(pool.acquire().unwrap().0, first);
    }
    assert_eq!(pool.0.len(), 2);
}

impl std::fmt::Debug for DecodeGraphCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.stats();
        f.debug_struct("DecodeGraphCache")
            .field("cache", &st.cache)
            .field("step", &st.step)
            .finish()
    }
}

impl DecodeGraphCache {
    /// Construct a whole-token decode graph cache with `capacity` physical slots.
    pub fn new(capacity: usize, cuda_graphs_enabled: bool) -> Self {
        let cache = GraphCache::new(capacity);
        let owner = cache.create_owner();
        let step_graph = StepGraph::new(cuda_graphs_enabled);
        Self {
            cache,
            owner,
            step_graph,
            namespace: None,
        }
    }

    /// Look up `key` in the structural [`GraphCache`] and execute/capture/replay via [`StepGraph`].
    ///
    /// - Warmup -> Captured -> Replayed on the underlying `StepGraph` slot bound to `key`.
    /// - Subsequent decode steps with identical [`DecodeGraphKey`] (regardless of growing
    ///   `seq_len`!) hit the cached slot with zero graph re-capture!
    pub fn run_whole_token_graph(
        &mut self,
        ctx: &mut StepCtx,
        key: &DecodeGraphKey,
        mut record: impl FnMut(&mut StepCtx) -> Result<()>,
    ) -> Result<DecodeGraphRunOutcome> {
        if self.step_graph.is_enabled() && self.namespace.is_none() {
            static POOL: std::sync::Mutex<DecodeNamespaces> =
                std::sync::Mutex::new(DecodeNamespaces(Vec::new()));
            let (ns, lease) = POOL.lock().unwrap_or_else(|e| e.into_inner()).acquire()?;
            self.step_graph = StepGraph::with_slot_namespace(true, ns);
            self.namespace = Some(lease);
        }
        let structural_key = key.to_graph_key()?;
        let fp = structural_key.fingerprint();
        let phase_id = u16::from(key.has_mtp);

        let mut state = (&mut self.step_graph, ctx, &mut record);
        let (cache_outcome, step_outcome) = self.owner.get_or_capture_with(
            structural_key,
            &mut state,
            |slot_idx, (sg, ctx, rec)| {
                let meta = DecodeGraphSlotMeta {
                    step_block_id: slot_idx,
                    step_phase_id: phase_id,
                    geometry_hash: fp,
                };
                let step_key = StepGraphKey::new(slot_idx, phase_id, fp);
                let out = sg.run(ctx, step_key, |c| rec(c))?;
                Ok((meta, out))
            },
            |_slot_idx, meta, (sg, ctx, rec)| {
                let step_key =
                    StepGraphKey::new(meta.step_block_id, meta.step_phase_id, meta.geometry_hash);
                sg.run(ctx, step_key, |c| rec(c))
            },
        )?;

        Ok(DecodeGraphRunOutcome {
            cache_outcome,
            step_outcome,
            key_fingerprint: fp,
        })
    }

    /// Snapshot combined [`GraphCache`] and [`StepGraph`] statistics.
    pub fn stats(&self) -> DecodeGraphStats {
        DecodeGraphStats {
            cache: self.cache.stats(),
            step: self.step_graph.stats(),
            max_captured_segments: self.step_graph.max_captured_segments(),
            any_eager_segments: self.step_graph.any_eager_segments(),
        }
    }

    /// Explicitly retire all cached graphs.
    pub fn clear(&mut self) {
        self.owner.release_owned_slots();
        self.step_graph.invalidate_all();
    }
}

// ============================================================================
// 3. Persistent Fixed-VA Decode I/O & Workspace Buffers
// ============================================================================

/// Shared device-resident recurrent/indexer/PLE persistent state buffers shared across batch
/// widths (`M = 1..=max_batch_m`) inside a [`QwenDecodeSession`].
#[derive(Debug, Clone)]
pub struct SharedDecodeStateBuffers {
    pub d_gdn_states: Vec<Tensor>,
    pub d_gdn_conv_states: Vec<Tensor>,
    pub d_gdn_states_backup: Vec<Tensor>,
    pub d_gdn_conv_states_backup: Vec<Tensor>,
    pub d_qsa_key_caches: Vec<Tensor>,
    pub d_qsa_pooled_keys: Vec<Tensor>,
    pub d_ple_conv_history: Option<Tensor>,
    pub d_ple_conv_history_backup: Option<Tensor>,
}

/// Pre-allocated fixed-VA device buffers for a whole-token decode batch width `batch_m` (`1..=8`).
///
/// Every buffer is backed by Strassen persistent VMM allocations whose virtual addresses never
/// change across decode steps, allowing the ENTIRE token step (`embed -> all L layers -> norm ->
/// lm_head`) to execute inside ONE unbroken `CUgraphExec` with ZERO `ctx.no_graph` host thunks!
#[derive(Debug, Clone)]
pub struct DecodeGraphBuffers {
    pub batch_m: usize,
    n_seqs: usize,
    /// Coalesced persistent step-input metadata buffer (`I32 [batch_m * 6 + n_seqs]`):
    /// `[d_token_ids (batch_m) | d_pos (batch_m * 4) | d_kv_pos (batch_m) | d_seq_len (n_seqs)]`,
    /// uploaded in ONE single tiny H2D `copy_into` ahead of each whole-token graph replay!
    pub d_step_meta: Tensor,
    pub d_token_ids: Tensor,
    pub d_pos: Tensor,
    /// Physical KV cache & QSA slot positions (`I32 [batch_m]`), decoupled from M-RoPE `d_pos`.
    pub d_kv_pos: Tensor,
    pub d_seq_len: Tensor,
    pub d_hidden: Tensor,
    pub d_norm: Tensor,
    pub d_act_q8_1: Tensor,
    /// Qwen4Exp Hyper-Connection wide residual `[batch_m, hc, d]` F32 (persists across layers;
    /// MTP carry tap reads this BEFORE `output_hc`!).
    pub d_res_hc: Option<Tensor>,
    /// Qwen4Exp grouped RMSNorm output `[batch_m, hc, d]` F32.
    pub d_hc_norm: Option<Tensor>,
    /// Qwen4Exp Q8_1 buffer sized for `[batch_m, hc * d]` rows.
    pub d_hc_act_q8_1: Option<Tensor>,
    pub d_logits: Tensor,
    /// Persistent greedy token IDs, one per verification row, written in the graph tail.
    pub d_argmax_id: Tensor,
    pub d_fattn_workspace: Option<Tensor>,
    pub fattn_parallel_blocks: i32,
    pub fattn_parallel_blocks_by_hd: BTreeMap<usize, i32>,
    pub d_moe_logits: Option<Tensor>,
    pub d_moe_weights: Option<Tensor>,
    pub d_moe_ids: Option<Tensor>,
    pub d_gdn_states: Vec<Tensor>,
    pub d_gdn_conv_states: Vec<Tensor>,
    pub d_gdn_states_backup: Vec<Tensor>,
    pub d_gdn_conv_states_backup: Vec<Tensor>,
    /// Per-QSA-layer persistent indexer key cache (`F32 [kv_capacity, indexer_dim]`).
    pub d_qsa_key_caches: Vec<Tensor>,
    /// Per-QSA-layer persistent mean-pooled indexer keys (`F32 [num_pools, indexer_dim]`).
    pub d_qsa_pooled_keys: Vec<Tensor>,
    /// Reusable per-batch FP16 sparse causal attention mask (`Fp16 [1, batch_m, kv_capacity]`).
    pub d_qsa_mask_f16: Option<Tensor>,
    /// Fixed-VA QSA decode scratch buffers (`qwen4exp.cpp` lightning indexer, zero `no_graph` escapes).
    pub d_qsa_new_pool_scratch: Option<Tensor>,
    pub d_qsa_new_pool_ids: Option<Tensor>,
    pub d_qsa_new_pool_pos4: Option<Tensor>,
    pub d_qsa_scores: Option<Tensor>,
    pub d_qsa_topk_ids: Option<Tensor>,
    qsa_pool_sizes: Vec<usize>,
    // One fixed-VA pair per distinct window, independent of global KV geometry.
    ring_masks: BTreeMap<usize, (Tensor, Tensor)>,
    /// Pre-step uploaded PLE multi-head hash rows (`I32 [batch_m, num_heads]`).
    pub d_ple_hash_rows: Option<Tensor>,
    /// Pre-step staged PLE rows (`F32 [batch_m * num_heads, d_ple]`) for `MemoryRegime::HostPle`
    /// (`cr-421`): allows giant 13.4 GiB PLE tables to remain in pageable host RAM while keeping
    /// the entire decode token inside ONE unbroken 1-segment CUDA graph!
    pub d_ple_staged_rows: Option<Tensor>,
    /// Persistent PLE dilated Conv1d history (`F32 [d_ple, hist_w]`), shared across batch widths.
    pub d_ple_conv_history: Option<Tensor>,
    /// Backup PLE dilated Conv1d history (`F32 [d_ple, hist_w]`) for atomic MTP GPU rollback.
    pub d_ple_conv_history_backup: Option<Tensor>,
    // The allocating width owns the packed views. Sibling widths can still
    // checkpoint via individual views of the very same live and saved storage.
    recurrent_pair: Option<(Tensor, Tensor)>,
    /// Persistent per-position Mistral-3 query temperature scale (`F32 [1, batch_m, H, D]`).
    d_attn_temp_scale: Option<Tensor>,
    attn_temp_beta: Option<f32>,
    attn_temp_floor: f32,
    /// Persistent Gemma-4 proportional RoPE `freq_factors` (`F32 [head_dim / 2]`) keyed by `(head_dim, rotary_dim)`.
    d_proportional_rope_freqs: BTreeMap<(usize, usize), Tensor>,
    /// Persistent `-1.0` F32 `[1, 1]` scalar for CUDA-graph-safe `final_logit_softcapping`.
    d_neg_one: Option<Tensor>,
    va_fingerprint: u64,
}

fn persistent_id(t: &Tensor) -> Result<u64> {
    match t.storage() {
        StorageRef::Persistent(h) => Ok(h.id()),
        _ => Err(Error::Config(
            "DecodeGraphBuffers requires Persistent tensors".into(),
        )),
    }
}

impl DecodeGraphBuffers {
    /// Pre-allocate fixed-VA decode buffers for `batch_m` tokens outside CUDA Graph capture.
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &QwenLmConfig,
        kv_plan: &KvCachePlan,
        batch_m: usize,
    ) -> Result<Self> {
        Self::allocate_with_shared_state(ctx, cfg, kv_plan, batch_m, None)
    }

    /// Borrow shared persistent GDN / QSA / PLE state buffers for reuse by sibling batch widths.
    pub fn shared_state(&self) -> SharedDecodeStateBuffers {
        SharedDecodeStateBuffers {
            d_gdn_states: self.d_gdn_states.clone(),
            d_gdn_conv_states: self.d_gdn_conv_states.clone(),
            d_gdn_states_backup: self.d_gdn_states_backup.clone(),
            d_gdn_conv_states_backup: self.d_gdn_conv_states_backup.clone(),
            d_qsa_key_caches: self.d_qsa_key_caches.clone(),
            d_qsa_pooled_keys: self.d_qsa_pooled_keys.clone(),
            d_ple_conv_history: self.d_ple_conv_history.clone(),
            d_ple_conv_history_backup: self.d_ple_conv_history_backup.clone(),
        }
    }

    /// Pre-allocate fixed-VA decode buffers for `batch_m`, optionally reusing shared persistent
    /// GDN, QSA, and PLE state handles across batch widths (`M = 1..=max_batch_m`).
    pub fn allocate_with_shared_state(
        ctx: &StepCtx,
        cfg: &QwenLmConfig,
        kv_plan: &KvCachePlan,
        batch_m: usize,
        shared: Option<&SharedDecodeStateBuffers>,
    ) -> Result<Self> {
        if batch_m == 0 || batch_m > GGML_MMVQ_MAX_BATCH_SIZE {
            return Err(Error::Config(format!(
                "DecodeGraphBuffers batch_m={batch_m} must be in 1..={GGML_MMVQ_MAX_BATCH_SIZE}"
            )));
        }
        let d = cfg.hidden_size;
        let max_head_dim = cfg
            .layer_attention
            .iter()
            .filter_map(|a| match a {
                LayerAttentionKind::FullAttention { head_dim, .. }
                | LayerAttentionKind::QsaSparseAttention { head_dim, .. } => Some(*head_dim),
                LayerAttentionKind::GatedDeltaNet { .. } => None,
            })
            .max()
            .unwrap_or(cfg.head_dim);
        let max_inter = cfg
            .layer_ffn
            .iter()
            .map(|f| match f {
                LayerFfnKind::DenseSwiGlu { intermediate_size }
                | LayerFfnKind::DenseGeGlu { intermediate_size } => *intermediate_size,
                LayerFfnKind::MoeSwiGlu {
                    expert_intermediate_size,
                    shared_expert_intermediate_size,
                    ..
                } => (*expert_intermediate_size).max(shared_expert_intermediate_size.unwrap_or(0)),
            })
            .max()
            .unwrap_or(cfg.intermediate_size);
        let max_gdn_val = cfg
            .layer_attention
            .iter()
            .filter_map(|a| match a {
                LayerAttentionKind::GatedDeltaNet {
                    num_v_heads,
                    value_head_dim,
                    ..
                } => Some(num_v_heads * value_head_dim),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let hc_dim = cfg.mtp_carry_dim();
        let max_k = d
            .max(hc_dim)
            .max(cfg.hyper_connection_low_rank)
            .max(cfg.num_attention_heads * max_head_dim)
            .max(max_inter)
            .max(max_gdn_val)
            .max(cfg.ple.as_ref().map_or(0, |p| p.concat_dim().max(p.embd_dim)))
            .max(cfg.gemma4_ple_dim.unwrap_or(0));

        let n_seqs = kv_plan.n_seqs.max(1);
        // Coalesced persistent `[batch_m * 6 + n_seqs]` I32 step input buffer:
        // `[0..batch_m]` = `d_token_ids`, `[batch_m..batch_m*5]` = 4-axis RoPE `d_pos`,
        // `[batch_m*5..batch_m*6]` = physical KV/QSA `d_kv_pos`,
        // `[batch_m*6..batch_m*6+n_seqs]` = `d_seq_len` (uploaded in ONE H2D memcpy!).
        let d_step_meta = ctx.alloc_persistent([batch_m * 6 + n_seqs], DType::I32)?;
        let d_token_ids = d_step_meta.narrow(0, 0, batch_m)?;
        let d_pos = d_step_meta.narrow(0, batch_m, batch_m * 4)?;
        let d_kv_pos = d_step_meta.narrow(0, batch_m * 5, batch_m)?;
        let d_seq_len = d_step_meta.narrow(0, batch_m * 6, n_seqs)?;
        let d_hidden = ctx.alloc_persistent([batch_m, d], DType::F32)?;
        let d_norm = ctx.alloc_persistent([batch_m, d], DType::F32)?;
        let (d_res_hc, d_hc_norm, d_hc_act_q8_1) = if cfg.has_hyper_connections() {
            let hc = cfg.hyper_connection_count;
            (
                Some(ctx.alloc_persistent_zeroed([batch_m, hc, d], DType::F32)?),
                Some(ctx.alloc_persistent([batch_m, hc, d], DType::F32)?),
                Some(ctx.alloc_persistent([batch_m * GgmlType::q8_1_row_bytes(hc_dim)], DType::U8)?),
            )
        } else {
            (None, None, None)
        };
        let moe_q8_bytes = cfg
            .layer_ffn
            .iter()
            .filter_map(|f| match *f {
                LayerFfnKind::MoeSwiGlu {
                    top_k,
                    expert_intermediate_size,
                    ..
                } => Some(batch_m * top_k * GgmlType::q8_1_row_bytes(expert_intermediate_size)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let q8_bytes = (batch_m * GgmlType::q8_1_row_bytes(max_k)).max(moe_q8_bytes);
        let d_act_q8_1 = ctx.alloc_persistent([q8_bytes], DType::U8)?;
        let d_logits = ctx.alloc_persistent([batch_m, cfg.vocab_size], DType::F32)?;
        let d_argmax_id = ctx.alloc_persistent([batch_m], DType::I32)?;

        let mut fattn_parallel_blocks_by_hd = BTreeMap::new();
        let mut max_ws_bytes = 0usize;
        let mut fattn_parallel_blocks = 1i32;
        if has_ggml_ops(ctx) {
            for (layer_idx, attn) in cfg.layer_attention.iter().enumerate() {
                let (hd, n_kv) = match *attn {
                    LayerAttentionKind::FullAttention {
                        head_dim,
                        num_kv_heads,
                        ..
                    }
                    | LayerAttentionKind::QsaSparseAttention {
                        head_dim,
                        num_kv_heads,
                        ..
                    } => (head_dim, num_kv_heads),
                    LayerAttentionKind::GatedDeltaNet { .. } => continue,
                };
                if !matches!(hd, 64 | 128 | 256) {
                    continue;
                }
                let slot_cap = kv_plan
                    .slot_for_layer(layer_idx)
                    .map_or(kv_plan.kv_capacity, |sl| sl.physical_capacity);
                let fcfg = GgmlFattnVecConfig {
                    head_dim: hd,
                    kv_type: kv_plan.kv_dtype.ggml_type(),
                    n_q: batch_m,
                    n_head_q: cfg.num_attention_heads,
                    n_head_kv: n_kv,
                    n_seqs: kv_plan.n_seqs,
                    kv_capacity: slot_cap,
                    scale: 1.0_f32 / (hd as f32).sqrt(),
                    max_bias: 0.0,
                    logit_softcap: 0.0,
                    parallel_blocks: 0,
                };
                let (ws_bytes, pb) = ggml_fattn_vec_workspace_bytes(ctx, &fcfg)?;
                max_ws_bytes = max_ws_bytes.max(ws_bytes);
                fattn_parallel_blocks_by_hd.entry(hd).or_insert(pb);
                if hd == max_head_dim {
                    fattn_parallel_blocks = pb;
                }
            }
        }
        let d_fattn_workspace = if max_ws_bytes > 0 {
            Some(ctx.alloc_persistent([max_ws_bytes], DType::U8)?)
        } else {
            None
        };

        let moe_max = cfg.layer_ffn.iter().find_map(|f| match f {
            LayerFfnKind::MoeSwiGlu {
                num_experts,
                top_k,
                ..
            } => Some((*num_experts, *top_k)),
            _ => None,
        });
        let (d_moe_logits, d_moe_weights, d_moe_ids) = if let Some((n_exp, top_k)) = moe_max {
            (
                Some(ctx.alloc_persistent([batch_m, n_exp], DType::F32)?),
                Some(ctx.alloc_persistent([batch_m, top_k], DType::F32)?),
                Some(ctx.alloc_persistent([batch_m, n_exp], DType::I32)?),
            )
        } else {
            (None, None, None)
        };

        // A single D2D copy per save/restore, independent of layer count.
        // Both banks have the same layout. Maintain 256 B alignment between
        // layers and avoid reserving any space for non-recurrent models.
        let mut elements = 0usize;
        let mut ranges = Vec::new();
        if shared.is_none() {
            let invalid = || Error::Config("recurrent checkpoint geometry overflow".into());
            let mut reserve = |n: usize| -> Result<usize> {
                let offset = elements;
                elements = offset.checked_add(n).and_then(|end| end.checked_next_multiple_of(64))
                    .ok_or_else(invalid)?;
                Ok(offset)
            };
            for layer in &cfg.layer_attention {
                if let LayerAttentionKind::GatedDeltaNet {
                    num_k_heads, num_v_heads, key_head_dim, value_head_dim, conv_kernel_size,
                } = *layer {
                    let width = num_v_heads.checked_mul(value_head_dim).ok_or_else(invalid)?;
                    let state = width.checked_mul(key_head_dim).ok_or_else(invalid)?;
                    let qkv = num_k_heads.checked_mul(key_head_dim)
                        .and_then(|k| k.checked_mul(2)).and_then(|n| n.checked_add(width))
                        .ok_or_else(invalid)?;
                    let hist = conv_kernel_size.saturating_sub(1).max(1);
                    let conv = qkv.checked_mul(hist).ok_or_else(invalid)?;
                    ranges.push((reserve(state)?, state, reserve(conv)?, conv));
                }
            }
        }
        let recurrent_pair = if elements > 0 {
            Some((ctx.alloc_persistent_zeroed([elements], DType::F32)?,
                  ctx.alloc_persistent_zeroed([elements], DType::F32)?))
        } else {
            None
        };

        let (
            d_gdn_states,
            d_gdn_conv_states,
            d_gdn_states_backup,
            d_gdn_conv_states_backup,
            d_qsa_key_caches,
            d_qsa_pooled_keys,
            d_ple_conv_history,
            d_ple_conv_history_backup,
        ) = if let Some(sh) = shared {
            (
                sh.d_gdn_states.clone(),
                sh.d_gdn_conv_states.clone(),
                sh.d_gdn_states_backup.clone(),
                sh.d_gdn_conv_states_backup.clone(),
                sh.d_qsa_key_caches.clone(),
                sh.d_qsa_pooled_keys.clone(),
                sh.d_ple_conv_history.clone(),
                sh.d_ple_conv_history_backup.clone(),
            )
        } else {
            let mut states = Vec::new();
            let mut convs = Vec::new();
            let mut states_bk = Vec::new();
            let mut convs_bk = Vec::new();
            let mut qsa_keys = Vec::new();
            let mut qsa_pools = Vec::new();
            for attn in &cfg.layer_attention {
                match *attn {
                    LayerAttentionKind::GatedDeltaNet {
                        num_k_heads,
                        num_v_heads,
                        key_head_dim,
                        value_head_dim,
                        conv_kernel_size,
                    } => {
                        let qkv_dim = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim;
                        let hist = conv_kernel_size.saturating_sub(1).max(1);
                        let (live, saved) = recurrent_pair.as_ref().ok_or_else(||
                            Error::Config("empty GDN checkpoint layout".into()))?;
                        let (r, nr, c, nc) = ranges[states.len()];
                        let state = [num_v_heads, key_head_dim, value_head_dim];
                        states.push(live.narrow(0, r, nr)?.view(state)?);
                        convs.push(live.narrow(0, c, nc)?.view([qkv_dim, hist])?);
                        states_bk.push(saved.narrow(0, r, nr)?.view(state)?);
                        convs_bk.push(saved.narrow(0, c, nc)?.view([qkv_dim, hist])?);
                    }
                    LayerAttentionKind::QsaSparseAttention {
                        indexer_dim,
                        pool_size,
                        ..
                    } => {
                        let num_pools = (kv_plan.kv_capacity / pool_size.max(1)).max(1);
                        qsa_keys.push(
                            ctx.alloc_persistent_zeroed(
                                [kv_plan.kv_capacity, indexer_dim],
                                DType::F32,
                            )?,
                        );
                        qsa_pools.push(
                            ctx.alloc_persistent_zeroed([num_pools, indexer_dim], DType::F32)?,
                        );
                    }
                    LayerAttentionKind::FullAttention { .. } => {}
                }
            }
            let (ple_hist, ple_hist_bk) = if let Some(ref ple) = cfg.ple {
                let hist_w = ple.conv_kernel_size.saturating_sub(1) * ple.ngram_size.max(1);
                let ple_ch = cfg.mtp_carry_dim();
                if hist_w > 0 {
                    let h0 = ctx.alloc_persistent_zeroed([ple_ch, hist_w], DType::F32)?;
                    let h1 = ctx.alloc_persistent_zeroed([ple_ch, hist_w], DType::F32)?;
                    (Some(h0), Some(h1))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            (
                states, convs, states_bk, convs_bk, qsa_keys, qsa_pools, ple_hist, ple_hist_bk,
            )
        };

        let max_qsa_idx_dim = d_qsa_key_caches
            .iter()
            .filter_map(|t| t.dim(1).ok())
            .max()
            .unwrap_or(0);
        let max_qsa_pools = d_qsa_pooled_keys
            .iter()
            .filter_map(|t| t.dim(0).ok())
            .max()
            .unwrap_or(0);
        let (
            d_qsa_mask_f16,
            d_qsa_new_pool_scratch,
            d_qsa_new_pool_ids,
            d_qsa_new_pool_pos4,
            d_qsa_scores,
            d_qsa_topk_ids,
        ) = if !d_qsa_key_caches.is_empty() {
            (
                Some(ctx.alloc_persistent([1, batch_m, kv_plan.kv_capacity], DType::Fp16)?),
                Some(ctx.alloc_persistent([batch_m, max_qsa_idx_dim.max(1)], DType::F32)?),
                Some(ctx.alloc_persistent([batch_m], DType::I32)?),
                Some(ctx.alloc_persistent([4 * batch_m], DType::I32)?),
                Some(ctx.alloc_persistent([batch_m, max_qsa_pools.max(1)], DType::F32)?),
                Some(ctx.alloc_persistent([batch_m, max_qsa_pools.max(1)], DType::I32)?),
            )
        } else {
            (None, None, None, None, None, None)
        };
        let (d_ple_hash_rows, d_ple_staged_rows) = if let Some(ref ple) = cfg.ple {
            let nh = ple.num_heads.max(1);
            (
                Some(ctx.alloc_persistent([batch_m, nh], DType::I32)?),
                Some(ctx.alloc_persistent([batch_m * nh, ple.embd_dim], DType::F32)?),
            )
        } else {
            (None, None)
        };

        let mut fp = FNV_OFFSET;
        for t in [
            &d_step_meta,
            &d_hidden,
            &d_norm,
            &d_act_q8_1,
            &d_logits,
            &d_argmax_id,
        ] {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }
        for opt in [
            &d_res_hc,
            &d_hc_norm,
            &d_hc_act_q8_1,
            &d_qsa_new_pool_scratch,
            &d_qsa_new_pool_ids,
            &d_qsa_new_pool_pos4,
            &d_qsa_scores,
            &d_qsa_topk_ids,
        ] {
            if let Some(t) = opt {
                fp = fnv_mix_u64(fp, persistent_id(t)?);
            }
        }
        if let Some(ref ws) = d_fattn_workspace {
            fp = fnv_mix_u64(fp, persistent_id(ws)?);
        }
        for t in &d_gdn_states {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }
        for t in &d_gdn_conv_states {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }
        for t in &d_qsa_key_caches {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }
        for t in &d_qsa_pooled_keys {
            fp = fnv_mix_u64(fp, persistent_id(t)?);
        }
        if let Some(ref qm) = d_qsa_mask_f16 {
            fp = fnv_mix_u64(fp, persistent_id(qm)?);
        }
        if let Some(ref hr) = d_ple_hash_rows {
            fp = fnv_mix_u64(fp, persistent_id(hr)?);
        }
        if let Some(ref sr) = d_ple_staged_rows {
            fp = fnv_mix_u64(fp, persistent_id(sr)?);
        }
        if let Some(ref ph) = d_ple_conv_history {
            fp = fnv_mix_u64(fp, persistent_id(ph)?);
        }

        let mut ring_masks = BTreeMap::new();
        for sl in &kv_plan.slots {
            if let Some(window) = sl.sliding_window
                && let std::collections::btree_map::Entry::Vacant(e) = ring_masks.entry(window)
            {
                let mask = ctx.alloc_persistent([n_seqs, batch_m, sl.physical_capacity], DType::Fp16)?;
                let limit = ctx.alloc_persistent([n_seqs, batch_m.div_ceil(2)], DType::I32)?;
                fp = fnv_mix_u64(fp, persistent_id(&mask)?);
                fp = fnv_mix_u64(fp, persistent_id(&limit)?);
                e.insert((mask, limit));
            }
        }
        let d_attn_temp_scale = if cfg.attention_temperature_beta.is_some() {
            let mut t = ctx.alloc_persistent([1, batch_m, cfg.num_attention_heads, max_head_dim], DType::F32)?;
            let ones = vec![1.0_f32; t.numel()];
            ctx.upload_f32_into(&mut t, &ones)?;
            fp = fnv_mix_u64(fp, persistent_id(&t)?);
            Some(t)
        } else { None };
        let mut d_proportional_rope_freqs = BTreeMap::new();
        for attn in &cfg.layer_attention {
            if let LayerAttentionKind::FullAttention { head_dim, rotary_dim, proportional_rope: true, .. } = *attn
                && let std::collections::btree_map::Entry::Vacant(e) = d_proportional_rope_freqs.entry((head_dim, rotary_dim))
            {
                let freqs = build_proportional_rope_freqs_f32(head_dim, rotary_dim);
                let mut t = ctx.alloc_persistent([freqs.len()], DType::F32)?;
                ctx.upload_f32_into(&mut t, &freqs)?;
                fp = fnv_mix_u64(fp, persistent_id(&t)?);
                e.insert(t);
            }
        }
        let d_neg_one = if cfg.final_logit_softcapping.is_some() {
            let mut t = ctx.alloc_persistent([1, 1], DType::F32)?;
            ctx.upload_f32_into(&mut t, &[-1.0_f32])?;
            fp = fnv_mix_u64(fp, persistent_id(&t)?);
            Some(t)
        } else { None };
        let buffers = Self {
            recurrent_pair,
            ring_masks,
            d_attn_temp_scale,
            attn_temp_beta: cfg.attention_temperature_beta,
            attn_temp_floor: cfg.attention_temperature_floor,
            d_proportional_rope_freqs,
            d_neg_one,
            batch_m,
            n_seqs,
            d_step_meta,
            d_token_ids,
            d_pos,
            d_kv_pos,
            d_seq_len,
            d_hidden,
            d_norm,
            d_act_q8_1,
            d_res_hc,
            d_hc_norm,
            d_hc_act_q8_1,
            d_logits,
            d_argmax_id,
            d_fattn_workspace,
            fattn_parallel_blocks,
            fattn_parallel_blocks_by_hd,
            d_moe_logits,
            d_moe_weights,
            d_moe_ids,
            d_gdn_states,
            d_gdn_conv_states,
            d_gdn_states_backup,
            d_gdn_conv_states_backup,
            d_qsa_key_caches,
            d_qsa_pooled_keys,
            d_qsa_mask_f16,
            d_qsa_new_pool_scratch,
            d_qsa_new_pool_ids,
            d_qsa_new_pool_pos4,
            d_qsa_scores,
            d_qsa_topk_ids,
            qsa_pool_sizes: cfg.layer_attention.iter().filter_map(|attn| match attn {
                LayerAttentionKind::QsaSparseAttention { pool_size, .. } => Some((*pool_size).max(1)),
                _ => None,
            }).collect(),
            d_ple_hash_rows,
            d_ple_staged_rows,
            d_ple_conv_history,
            d_ple_conv_history_backup,
            va_fingerprint: fp,
        };
        if shared.is_none() && let Some(mut history) = buffers.d_ple_conv_history.clone() {
            let zeros = vec![0.0; history.numel()];
            ctx.upload_f32_into(&mut history, &zeros)?;
        }
        Ok(buffers)
    }

    fn clear_history(&mut self, ctx: &StepCtx) -> Result<()> {
        let mut zeros = Vec::new();
        for t in self
            .d_gdn_states
            .iter_mut()
            .chain(&mut self.d_gdn_conv_states)
            .chain(&mut self.d_qsa_key_caches)
            .chain(&mut self.d_qsa_pooled_keys)
            .chain(&mut self.d_ple_conv_history)
        {
            zeros.resize(t.numel(), 0.0);
            ctx.upload_f32_into(t, &zeros)?;
        }
        Ok(())
    }

    #[inline]
    pub fn va_fingerprint(&self) -> u64 {
        self.va_fingerprint
    }

    /// Snapshot device GDN recurrent + conv states AND PLE conv history into their preallocated
    /// backup buffers (O(1) async D2D copy, used before speculative MTP batches for atomic GPU rollback).
    pub fn backup_gdn_states(&mut self, ctx: &StepCtx) -> Result<()> {
        if let Some((live, saved)) = self.recurrent_pair.as_mut() {
            copy_into(ctx, live, saved)?;
        } else {
            for (src, dst) in self.d_gdn_states.iter().zip(self.d_gdn_states_backup.iter_mut()) {
                copy_into(ctx, src, dst)?;
            }
            for (src, dst) in self
                .d_gdn_conv_states
                .iter()
                .zip(self.d_gdn_conv_states_backup.iter_mut())
            {
                copy_into(ctx, src, dst)?;
            }
        }
        if let (Some(src), Some(dst)) = (
            self.d_ple_conv_history.as_ref(),
            self.d_ple_conv_history_backup.as_mut(),
        ) {
            copy_into(ctx, src, dst)?;
        }
        Ok(())
    }

    /// Restore device GDN recurrent + conv states AND PLE conv history from their preallocated backups.
    pub fn restore_gdn_states(&mut self, ctx: &StepCtx) -> Result<()> {
        if let Some((live, saved)) = self.recurrent_pair.as_mut() {
            copy_into(ctx, saved, live)?;
        } else {
            for (src, dst) in self.d_gdn_states_backup.iter().zip(self.d_gdn_states.iter_mut()) {
                copy_into(ctx, src, dst)?;
            }
            for (src, dst) in self
                .d_gdn_conv_states_backup
                .iter()
                .zip(self.d_gdn_conv_states.iter_mut())
            {
                copy_into(ctx, src, dst)?;
            }
        }
        if let (Some(src), Some(dst)) = (
            self.d_ple_conv_history_backup.as_ref(),
            self.d_ple_conv_history.as_mut(),
        ) {
            copy_into(ctx, src, dst)?;
        }
        Ok(())
    }

    /// Single coalesced in-place H2D update of `d_token_ids`, `d_pos`, and `d_seq_len` ahead of
    /// whole-token graph replay (infers `seq_len = positions_1d.last() + 1`; preserves every
    /// persistent buffer VA with ONE H2D transfer!).
    pub fn upload_step_inputs(
        &mut self,
        ctx: &StepCtx,
        token_ids: &[u32],
        positions_1d: &[i32],
    ) -> Result<()> {
        let inferred_seq_len = positions_1d
            .last()
            .copied()
            .unwrap_or(0)
            .saturating_add(1)
            .max(0);
        self.upload_step_inputs_with_seq_len(ctx, token_ids, positions_1d, inferred_seq_len)
    }

    /// Single coalesced in-place H2D update of `d_token_ids`, 4-axis `d_pos`, `d_kv_pos`, and
    /// `d_seq_len` into `d_step_meta` (`(batch_m * 6 + n_seqs) * 4` bytes = 28 B for `M = 1`)!
    pub fn upload_step_inputs_with_seq_len(
        &mut self,
        ctx: &StepCtx,
        token_ids: &[u32],
        positions_1d: &[i32],
        seq_len: i32,
    ) -> Result<()> {
        self.upload_step_inputs_with_rope_and_kv_pos(
            ctx,
            token_ids,
            positions_1d,
            positions_1d,
            seq_len,
        )
    }

    /// Coalesced in-place H2D update with decoupled `rope_positions_1d` (`max_mrope_pos + 1 + step`
    /// after Qwen-VL 2D vision grids) and physical `kv_positions` (`pos_c + step`).
    pub fn upload_step_inputs_with_rope_and_kv_pos(
        &mut self,
        ctx: &StepCtx,
        token_ids: &[u32],
        rope_positions_1d: &[i32],
        kv_positions: &[i32],
        seq_len: i32,
    ) -> Result<()> {
        if token_ids.len() != self.batch_m
            || rope_positions_1d.len() != self.batch_m
            || kv_positions.len() != self.batch_m
        {
            return Err(Error::Config(format!(
                "DecodeGraphBuffers::upload_step_inputs len mismatch: got ({}, {}, {}), expected {}",
                token_ids.len(),
                rope_positions_1d.len(),
                kv_positions.len(),
                self.batch_m
            )));
        }
        for (&window, (mask, limit)) in &mut self.ring_masks {
            let cap = mask.dim(2)?;
            let mut row = vec![0xfc00u16; mask.numel()];
            for sequence in row.chunks_exact_mut(self.batch_m * cap) {
                for (dest, &pos) in sequence.chunks_exact_mut(cap).zip(kv_positions) {
                    let end = usize::try_from(pos)
                        .map_err(|_| Error::Config("negative SWA position".into()))? + 1;
                    for k in end.saturating_sub(window.max(1))..end {
                        dest[k % cap] = 0;
                    }
                }
            }
            let bytes = row.into_iter().flat_map(u16::to_le_bytes).collect();
            let src = Tensor::from_host_bytes(bytes, mask.shape(), DType::Fp16)?;
            copy_into(ctx, &src, mask)?;
            let bound = (seq_len.max(0) as usize).min(cap).next_multiple_of(128).min(cap);
            let bytes = (bound as i32).to_le_bytes().repeat(limit.numel());
            let src = Tensor::from_host_bytes(bytes, limit.shape(), DType::I32)?;
            copy_into(ctx, &src, limit)?;
        }
        if let (Some(dst), Some(beta)) = (&mut self.d_attn_temp_scale, self.attn_temp_beta) {
            let row_elems = dst.numel() / self.batch_m.max(1);
            let mut vals = Vec::with_capacity(dst.numel());
            for &p in rope_positions_1d {
                let s = mistral_attention_temp_scale(p.max(0) as usize, beta, self.attn_temp_floor);
                vals.extend(std::iter::repeat_n(s, row_elems));
            }
            ctx.upload_f32_into(dst, &vals)?;
        }
        let total_i32 = self.batch_m * 6 + self.n_seqs;
        let mut bytes = Vec::with_capacity(total_i32 * 4);
        for &t in token_ids {
            bytes.extend_from_slice(&(t as i32).to_le_bytes());
        }
        for _axis in 0..4 {
            for &p in rope_positions_1d {
                bytes.extend_from_slice(&p.to_le_bytes());
            }
        }
        for &p in kv_positions {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        for _s in 0..self.n_seqs {
            bytes.extend_from_slice(&seq_len.to_le_bytes());
        }
        let meta_host = Tensor::from_host_bytes(bytes, [total_i32], DType::I32)?;
        copy_into(ctx, &meta_host, &mut self.d_step_meta)
    }

    /// Tiny in-place H2D update of precomputed Qwen4Exp PLE multi-head hash rows (`[batch_m, num_heads]`)
    /// ahead of whole-token graph replay.
    pub fn upload_ple_hash_rows(&mut self, ctx: &StepCtx, hash_rows: &[Vec<usize>]) -> Result<()> {
        let Some(ref mut dst) = self.d_ple_hash_rows else {
            return Ok(());
        };
        let num_heads = dst.dim(1)?;
        if hash_rows.len() != self.batch_m {
            return Err(Error::Config(format!(
                "DecodeGraphBuffers::upload_ple_hash_rows len {} != batch_m {}",
                hash_rows.len(),
                self.batch_m
            )));
        }
        let mut bytes = Vec::with_capacity(self.batch_m * num_heads * 4);
        for row in hash_rows {
            if row.len() != num_heads {
                return Err(Error::Config(format!(
                    "DecodeGraphBuffers::upload_ple_hash_rows heads {} != {num_heads}",
                    row.len()
                )));
            }
            for &r in row {
                bytes.extend_from_slice(&(r as i32).to_le_bytes());
            }
        }
        let host = Tensor::from_host_bytes(bytes, [self.batch_m, num_heads], DType::I32)?;
        copy_into(ctx, &host, dst)
    }

    /// Stage active host-resident PLE rows (`MemoryRegime::HostPle`, `cr-421`) into fixed-VA
    /// `d_ple_staged_rows` (`F32 [batch_m * num_heads, d_ple]`) and write identity row indices into
    /// `d_ple_hash_rows` ahead of whole-token 1-segment CUDA graph replay.
    pub fn upload_ple_staged_rows(
        &mut self,
        ctx: &StepCtx,
        host_ple: &HostPleTable,
        hash_rows: &[Vec<usize>],
    ) -> Result<()> {
        let (Some(ref mut staged_dst), Some(ref mut hash_dst)) = (
            self.d_ple_staged_rows.as_mut(),
            self.d_ple_hash_rows.as_mut(),
        ) else {
            return Ok(());
        };
        host_ple.stage_for_decode_step(ctx, hash_rows, staged_dst, hash_dst)
    }
}

// ============================================================================
// 4. CUDA Quantized Prefill (M > 8) & Whole-Token Graph Decode Kernels
// ============================================================================

/// Helper resolving GGML RoPE mode from [`MropeLayout`] and section widths.
///
/// Falls back to [`GgmlRopeMode::Neox`] when all M-RoPE sections are zero so vendored
/// `strassen_ggml_rope` never receives an invalid zero-section M-RoPE descriptor.
#[inline]
fn rope_mode_for_config(layout: MropeLayout, sections: [usize; 3]) -> GgmlRopeMode {
    if sections == [0, 0, 0] {
        return GgmlRopeMode::Neox;
    }
    match layout {
        MropeLayout::None => GgmlRopeMode::Neox,
        MropeLayout::Contiguous => GgmlRopeMode::MRope,
        MropeLayout::Interleaved => GgmlRopeMode::IMRope,
    }
}

#[inline]
pub(crate) fn rope_mode_for_model(cfg: &QwenLmConfig) -> GgmlRopeMode {
    if cfg.mrope_section == [0, 0, 0] || cfg.mrope_layout == MropeLayout::None {
        if cfg.rope_is_neox { GgmlRopeMode::Neox } else { GgmlRopeMode::Normal }
    } else {
        rope_mode_for_config(cfg.mrope_layout, cfg.mrope_section)
    }
}

fn apply_mistral_temp_scale_prefill(ctx: &StepCtx, q: &mut Tensor, seq_len: usize, start_pos: usize, beta: f32, floor_scale: f32) -> Result<()> {
    let scales: Vec<f32> = (0..seq_len).map(|p| mistral_attention_temp_scale(start_pos + p, beta, floor_scale)).collect();
    if scales.iter().all(|&s| (s - 1.0).abs() < 1e-7) { return Ok(()); }
    if scales.iter().all(|&s| (s - scales[0]).abs() < 1e-7) { return scale_in_place(ctx, q, scales[0]); }
    let row = q.numel() / seq_len.max(1);
    let flat: Vec<f32> = scales.into_iter().flat_map(|s| std::iter::repeat_n(s, row)).collect();
    let sf = ctx.from_host_f32(&flat, q.dim_vec())?;
    let st = if q.dtype() == DType::F32 { sf } else { to_dtype(ctx, &sf, q.dtype())? };
    let scaled = mul(ctx, q, &st)?;
    copy_into(ctx, &scaled, q)
}

/// Gather prompt token embeddings `[1, seq_len, hidden_size]` from either a GGML-quantized
/// `model.embed_tokens.weight` in `bank` or a plain `model.embed_tokens` tensor.
///
/// On CUDA, normalizes the output activation stream to [`DType::Bf16`] so downstream quantized
/// `ggml_mmq` (which rejects `Fp16`) and cuDNN `Attention` (which rejects `F32`) execute cleanly
/// regardless of whether a GGUF stores `token_embd.weight` in `Q4_K`/`Q6_K`/`Q8_0`/`F16`/`F32`.
pub(crate) fn embed_tokens_cuda_or_plain(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
) -> Result<Tensor> {
    let seq_len = token_ids.len();
    let d = model.config.hidden_size;
    if has_ggml_ops(ctx)
        && let Some((emb_u8, emb_type, _)) =
            bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
    {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let ids_dev = ctx.from_host_i32(&ids_i32, [seq_len])?;
        // Gather into F32 (universal `get_rows_cuda` support + exact FP32 embedding scaling), then cast to BF16.
        let mut out_f32 = ctx.alloc([seq_len, d], DType::F32)?;
        ggml_get_rows(ctx, emb_u8, emb_type, &ids_dev, &mut out_f32, d)?;
        if model.config.scale_embeddings {
            scale_in_place(ctx, &mut out_f32, (d as f32).sqrt())?;
        }
        let out_bf16 = to_dtype(ctx, &out_f32, DType::Bf16)?;
        return out_bf16.view([1, seq_len, d]);
    }
    let emb = model.embed_tokens_forward(ctx, token_ids)?;
    if ctx.engine().is_cuda() && emb.dtype() != DType::Bf16 {
        to_dtype(ctx, &emb, DType::Bf16)
    } else {
        Ok(emb)
    }
}

/// Dispatch one linear projection during prefill (`M > 8`): uses `ggml_mmq` (quantizing `x` to
/// MMQ Q8_1 with caller-owned scratch inside `StepCtx`) when the weight exists in
/// `bank` on CUDA, otherwise executes Strassen's dense [`Linear::forward`] matching weight dtype.
fn prefill_linear_proj(ctx: &StepCtx, bank: Option<&GgmlWeightBank>, key: &str, fallback: &Linear, x_2d: &Tensor) -> Result<Tensor> {
    prefill_linear_proj_with_lora(ctx, bank, key, fallback, x_2d, None)
}

fn prefill_linear_proj_with_lora(
    ctx: &StepCtx, bank: Option<&GgmlWeightBank>, key: &str, fallback: &Linear, x_2d: &Tensor, lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let mut out = if has_ggml_ops(ctx)
        && let Some(b) = bank
        && let Some((w_u8, w_type, _)) = b.get_ggml_matrix(key, fallback.out_features, fallback.in_features)?
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 { to_dtype(ctx, x_2d, DType::Bf16)? } else { x_2d.clone() };
        let mut out_f32 = ggml_mmq(ctx, w_u8, w_type, &x_mmq, fallback.out_features, fallback.in_features, None)?;
        if let Some(ref bias) = fallback.bias { add_bias_2d_in_place(ctx, &mut out_f32, bias.as_tensor())?; }
        if x_2d.dtype() == DType::F32 { out_f32 } else { to_dtype(ctx, &out_f32, x_2d.dtype())? }
    } else {
        linear_forward_match_weight_dtype(ctx, fallback, x_2d)?
    };
    if let Some(l) = lora { l.apply_delta(ctx, key, x_2d, &mut out)?; }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn decode_linear_proj_into(
    ctx: &StepCtx, bank: Option<&GgmlWeightBank>, key: &str, fallback: &Linear,
    x_f32: &Tensor, x_q8_1: &Tensor, dst_f32: &mut Tensor, fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<()> {
    decode_linear_proj_into_with_lora(ctx, bank, key, fallback, x_f32, x_q8_1, dst_f32, fusion, None)
}

#[allow(clippy::too_many_arguments)]
fn decode_linear_proj_into_with_lora(
    ctx: &StepCtx, bank: Option<&GgmlWeightBank>, key: &str, fallback: &Linear,
    x_f32: &Tensor, x_q8_1: &Tensor, dst_f32: &mut Tensor, fusion: Option<GgmlMmvqFusion<'_>>, lora: Option<&LlmLoraSet>,
) -> Result<()> {
    let m = x_f32.dim(0)?;
    if has_ggml_ops(ctx)
        && let Some(b) = bank
        && let Some((w_u8, w_type, _)) = b.get_ggml_matrix(key, fallback.out_features, fallback.in_features)?
    {
        let has_fusion = fusion.is_some();
        ggml_mmvq_into(ctx, w_u8, w_type, x_q8_1, dst_f32, fallback.out_features, fallback.in_features, m, fusion)?;
        if !has_fusion && let Some(ref bias) = fallback.bias { add_bias_2d_in_place(ctx, dst_f32, bias.as_tensor())?; }
    } else {
        let out = linear_forward_match_weight_dtype(ctx, fallback, x_f32)?;
        let out_f32 = if out.dtype() == DType::F32 { out } else { to_dtype(ctx, &out, DType::F32)? };
        copy_into(ctx, &out_f32, dst_f32)?;
    }
    if let Some(l) = lora { l.apply_delta(ctx, key, x_f32, dst_f32)?; }
    Ok(())
}

fn decode_linear_proj(
    ctx: &StepCtx, bank: Option<&GgmlWeightBank>, key: &str, fallback: &Linear,
    x_f32: &Tensor, x_q8_1: &Tensor, fusion: Option<GgmlMmvqFusion<'_>>,
) -> Result<Tensor> {
    decode_linear_proj_with_lora(ctx, bank, key, fallback, x_f32, x_q8_1, fusion, None)
}

#[allow(clippy::too_many_arguments)]
fn decode_linear_proj_with_lora(
    ctx: &StepCtx, bank: Option<&GgmlWeightBank>, key: &str, fallback: &Linear,
    x_f32: &Tensor, x_q8_1: &Tensor, fusion: Option<GgmlMmvqFusion<'_>>, lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let m = x_f32.dim(0)?;
    let mut dst_f32 = if has_ggml_ops(ctx)
        && let Some(b) = bank
        && let Some((w_u8, w_type, _)) = b.get_ggml_matrix(key, fallback.out_features, fallback.in_features)?
    {
        let mut dst = ctx.alloc([m, fallback.out_features], DType::F32)?;
        let has_fusion = fusion.is_some();
        ggml_mmvq_into(ctx, w_u8, w_type, x_q8_1, &mut dst, fallback.out_features, fallback.in_features, m, fusion)?;
        if !has_fusion && let Some(ref bias) = fallback.bias { add_bias_2d_in_place(ctx, &mut dst, bias.as_tensor())?; }
        dst
    } else {
        let out = linear_forward_match_weight_dtype(ctx, fallback, x_f32)?;
        if out.dtype() == DType::F32 { out } else { to_dtype(ctx, &out, DType::F32)? }
    };
    if let Some(l) = lora { l.apply_delta(ctx, key, x_f32, &mut dst_f32)?; }
    Ok(dst_f32)
}

/// Build the 4-axis `[4 * seq_len]` I32 position vector for `ggml_rope_mrope_in_place`:
/// axes 0..=2 hold 3D M-RoPE `(t, h, w)` shifted by `start_pos` (or 1D ramp); axis 3 holds
/// MiniMax-H3 modality tags (`0` = text, `1` = visual at `image_pad_indices`) when `vision` is set.
pub(crate) fn build_mrope_pos_4d_i32(seq_len: usize, start_pos: usize, vision: Option<&VisionPrefillInjection>) -> Result<Vec<i32>> {
    let mut pos_data = Vec::with_capacity(seq_len * 4);
    if let Some(pos3) = vision.and_then(|v| v.mrope_positions.as_ref()) {
        if pos3.iter().any(|a| a.len() != seq_len) {
            return Err(Error::Config(format!("M-RoPE position axis lengths != seq_len {seq_len}")));
        }
        for axis in pos3 { pos_data.extend(axis.iter().map(|&p| (start_pos as i64 + p) as i32)); }
    } else {
        for _ in 0..3 { pos_data.extend((0..seq_len).map(|p| (start_pos + p) as i32)); }
    }
    if let Some(vis) = vision {
        let mut tags = vec![0i32; seq_len];
        for &idx in &vis.image_pad_indices {
            if idx >= seq_len { return Err(Error::Config(format!("image_pad index {idx} >= {seq_len}"))); }
            tags[idx] = 1;
        }
        pos_data.extend_from_slice(&tags);
    } else {
        pos_data.extend((0..seq_len).map(|p| (start_pos + p) as i32));
    }
    Ok(pos_data)
}

/// Execute CUDA GGML quantized prefill hidden states (`M >= 1`).
pub fn prefill_hidden_states_cuda(
    ctx: &StepCtx, model: &QwenLmModel, bank: &GgmlWeightBank, token_ids: &[u32], max_layers: usize,
) -> Result<Vec<Tensor>> {
    prefill_hidden_states_cuda_with_vision_and_lora(ctx, model, bank, token_ids, max_layers, None, None)
}

/// Variant of [`prefill_hidden_states_cuda`] accepting multimodal [`VisionPrefillInjection`]
/// (embed scatter, 3D M-RoPE + 4th-axis modality tags, DeepStack) and optional [`LlmLoraSet`].
pub fn prefill_hidden_states_cuda_with_vision_and_lora(
    ctx: &StepCtx, model: &QwenLmModel, bank: &GgmlWeightBank, token_ids: &[u32],
    max_layers: usize, vision: Option<&VisionPrefillInjection>, lora: Option<&LlmLoraSet>,
) -> Result<Vec<Tensor>> {
    let depth = max_layers.min(model.layers.len());
    if depth == 0 { return Ok(Vec::new()); }
    let mut capture = LayerCapture::new(&PrefillExtractSpec::layers_concat((0..depth).collect()), model.layers.len())?;
    prefill_selected_cuda_with_vision_and_lora(ctx, model, bank, token_ids, vision, lora, &mut capture)?;
    Ok(capture.into_layers())
}

#[cfg(test)]
pub(crate) fn prefill_selected_cuda(
    ctx: &StepCtx, model: &QwenLmModel, bank: &GgmlWeightBank, token_ids: &[u32], capture: &mut LayerCapture,
) -> Result<Tensor> {
    prefill_selected_cuda_with_vision_and_lora(ctx, model, bank, token_ids, None, None, capture)
}

pub(crate) fn prefill_selected_cuda_with_vision_and_lora(
    ctx: &StepCtx, model: &QwenLmModel, bank: &GgmlWeightBank, token_ids: &[u32],
    vision: Option<&VisionPrefillInjection>, lora: Option<&LlmLoraSet>, capture: &mut LayerCapture,
) -> Result<Tensor> {
    let eff_lora = lora.or(model.lora.as_deref()).filter(|l| !l.is_empty());
    let raw = prefill_cuda_impl_with_vision_lora(
        ctx, model, bank, token_ids, capture.depth, 0, Some(capture), None, None, None,
        None, None, None, None, None, None, vision, eff_lora,
    )?;
    if model.config.has_hyper_connections()
        && let Some(ref ohc) = model.output_hc
    {
        return prefill_hc_head_mix_cuda(
            ctx,
            bank,
            "model.output_hc",
            ohc,
            &raw,
            model.config.rms_norm_eps,
            model.config.zero_centered_rmsnorm,
        );
    }
    Ok(raw)
}

/// CUDA GGML prompt prefill populating fixed-VA [`DeviceKvCache`], GDN recurrent/conv states,
/// QSA indexer caches, and PLE dilated conv history directly on GPU, returning
/// `(last_token_logits, last_token_hidden)` for sampling + MTP.
#[allow(clippy::too_many_arguments)]
fn prefill_into_device_kv_cuda(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
    start_pos: usize,
    kv_cache: &mut DeviceKvCache,
    gdn_states: &mut [Tensor],
    gdn_conv_states: &mut [Tensor],
    qsa_key_caches: &mut [Tensor],
    qsa_pooled_keys: &mut [Tensor],
    ple_conv_history: Option<&mut Tensor>,
    ple_window: Option<&PleTokenWindow>,
    host_ple: Option<&HostPleTable>,
    streamed: Option<&mut StreamedExpertRuntime>,
    nextn_head: Option<&nextn::NextnBlock>,
    vision: Option<&VisionPrefillInjection>,
    lora: Option<&LlmLoraSet>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    ctx.scope(|s| {
        if model.layers.is_empty() {
            return Err(Error::Config("prefill_into_device_kv_cuda: model has 0 layers".into()));
        }
        let eff_lora = lora.or(model.lora.as_deref()).filter(|l| !l.is_empty());
        let last_h = prefill_cuda_impl_with_vision_lora(
            s,
            model,
            bank,
            token_ids,
            model.layers.len(),
            start_pos,
            None,
            Some(kv_cache),
            Some(gdn_states),
            Some(gdn_conv_states),
            Some(qsa_key_caches),
            Some(qsa_pooled_keys),
            ple_conv_history,
            ple_window,
            host_ple,
            streamed,
            vision,
            eff_lora,
        )?;
        let seq_len = token_ids.len();
        let d = model.config.hidden_size;
        let (normed, last_h_f32) = if model.config.has_hyper_connections() {
            let hc_dim = model.config.mtp_carry_dim();
            let last_hc = contiguous(s, &last_h.narrow(0, seq_len - 1, 1)?)?;
            // MTP carry tap reads `res_hc [hc * d]` BEFORE `output_hc_{norm,down,up}` (`qwen4exp.cpp:544`).
            let carry_f32 = s.to_host_f32(&to_dtype(s, &last_hc.view([1, hc_dim])?, DType::F32)?)?;
            let ohc = model.output_hc.as_ref().ok_or_else(|| {
                Error::Config("HC model missing output_hc head".into())
            })?;
            let mixed = prefill_hc_head_mix_cuda(
                s,
                bank,
                "model.output_hc",
                ohc,
                &last_hc,
                model.config.rms_norm_eps,
                model.config.zero_centered_rmsnorm,
            )?
            .view([1, d])?;
            if kv_cache.plan().layers.len() > model.config.num_hidden_layers
                && (nextn_head.is_some() || model.config.mtp.is_some())
            {
                if start_pos != 0 {
                    return Err(Error::Config("NextN append requires target carry".into()));
                }
                let loaded_head;
                let head = match nextn_head {
                    Some(head) => head,
                    None => {
                        loaded_head = nextn::NextnBlock::load(model, bank)?;
                        &loaded_head
                    }
                };
                head.ingest_with_qsa(
                    s,
                    kv_cache,
                    Some(qsa_key_caches),
                    Some(qsa_pooled_keys),
                    0,
                    token_ids,
                    &vec![0.0; hc_dim],
                    &last_h.view([seq_len, hc_dim])?,
                    None,
                )?;
            }
            (mixed, carry_f32)
        } else {
            let last_row = contiguous(s, &last_h.narrow(1, seq_len - 1, 1)?)?.view([1, d])?;
            let normed = rms_norm_match_weight_dtype(s, &model.final_norm, &last_row)?;
            let last_h_f32 = s.to_host_f32(&to_dtype(s, &normed, DType::F32)?)?;
            if kv_cache.plan().layers.len() > model.config.num_hidden_layers
                && (nextn_head.is_some() || model.config.mtp.is_some())
            {
                if start_pos != 0 {
                    return Err(Error::Config("NextN append requires target carry".into()));
                }
                let loaded_head;
                let head = match nextn_head {
                    Some(head) => head,
                    None => {
                        loaded_head = nextn::NextnBlock::load(model, bank)?;
                        &loaded_head
                    }
                };
                head.ingest(
                    s,
                    kv_cache,
                    0,
                    token_ids,
                    &vec![0.0; d],
                    &last_h,
                    Some(&model.final_norm),
                )?;
            }
            (normed, last_h_f32)
        };
        let mut logits_t = if let Some(ref lm_head) = model.lm_head {
            prefill_linear_proj_with_lora(s, Some(bank), "lm_head.weight", lm_head, &normed, eff_lora)?
        } else if has_ggml_ops(s)
            && let Some((emb_u8, emb_type, _)) =
                bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
        {
            let norm_mmq = if normed.dtype() == DType::Fp16 {
                to_dtype(s, &normed, DType::Bf16)?
            } else {
                normed.clone()
            };
            let mut l = ggml_mmq(s, emb_u8, emb_type, &norm_mmq, model.config.vocab_size, d, None)?;
            if let Some(lo) = eff_lora {
                lo.apply_delta(s, "lm_head.weight", &normed, &mut l)?;
            }
            l
        } else {
            let n_f32 = to_dtype(s, &normed, DType::F32)?;
            let emb_f32 = to_dtype(s, model.embed_tokens.as_tensor(), DType::F32)?;
            let mut l = strassen::nn::bmm_nt_f32(s, &n_f32, &emb_f32)?;
            if let Some(lo) = eff_lora {
                lo.apply_delta(s, "lm_head.weight", &n_f32, &mut l)?;
            }
            l
        };
        let mut logits_f32 = s.to_host_f32(&to_dtype(s, &logits_t, DType::F32)?)?;
        let _ = &mut logits_t;
        if let Some(softcap) = model.config.final_logit_softcapping {
            apply_logit_softcapping_host(&mut logits_f32, softcap);
        }
        Ok((logits_f32, last_h_f32))
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn prefill_cuda_impl(
    ctx: &StepCtx, model: &QwenLmModel, bank: &GgmlWeightBank, token_ids: &[u32], max_layers: usize,
    start_pos: usize, capture: Option<&mut LayerCapture>, kv_cache: Option<&mut DeviceKvCache>,
    gdn_states: Option<&mut [Tensor]>, gdn_conv_states: Option<&mut [Tensor]>,
    qsa_key_caches: Option<&mut [Tensor]>, qsa_pooled_keys: Option<&mut [Tensor]>,
    ple_conv_history: Option<&mut Tensor>, ple_window: Option<&PleTokenWindow>,
    host_ple: Option<&HostPleTable>, streamed: Option<&mut StreamedExpertRuntime>,
) -> Result<Tensor> {
    prefill_cuda_impl_with_vision_lora(
        ctx, model, bank, token_ids, max_layers, start_pos, capture, kv_cache, gdn_states,
        gdn_conv_states, qsa_key_caches, qsa_pooled_keys, ple_conv_history, ple_window,
        host_ple, streamed, None, model.lora.as_deref().filter(|l| !l.is_empty()),
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_cuda_impl_with_vision_lora(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    token_ids: &[u32],
    max_layers: usize,
    start_pos: usize,
    mut capture: Option<&mut LayerCapture>,
    mut kv_cache: Option<&mut DeviceKvCache>,
    mut gdn_states: Option<&mut [Tensor]>,
    mut gdn_conv_states: Option<&mut [Tensor]>,
    mut qsa_key_caches: Option<&mut [Tensor]>,
    mut qsa_pooled_keys: Option<&mut [Tensor]>,
    mut ple_conv_history: Option<&mut Tensor>,
    ple_window: Option<&PleTokenWindow>,
    host_ple: Option<&HostPleTable>,
    mut streamed: Option<&mut StreamedExpertRuntime>,
    vision: Option<&VisionPrefillInjection>,
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let seq_len = token_ids.len();
    let d = model.config.hidden_size;
    let n_layers = max_layers.min(model.layers.len());
    let lora = lora.filter(|l| !l.is_empty());
    let has_hc = model.config.has_hyper_connections();
    let eps = model.config.rms_norm_eps;
    let add_one = model.config.zero_centered_rmsnorm;
    if start_pos != 0 {
        return Err(Error::Unsupported("past KV requires incremental prefill".into()));
    }

    // 1. Embedding gather (`ggml_get_rows` for quantized embed table, else `embed_tokens_forward`)
    //    + optional multimodal vision embedding scatter at `image_pad_indices`.
    let mut h = embed_tokens_cuda_or_plain(ctx, model, bank, token_ids)?;
    if let Some(vis) = vision {
        inject_vision_embeds_in_place(ctx, &mut h, vis)?;
    }
    if let Some(c) = capture.as_deref_mut() {
        c.record(ctx, 0, &h)?;
    }
    let mut res_hc_opt: Option<Tensor> = if has_hc {
        Some(hc_init_streams(ctx, &h, model.config.hyper_connection_count)?)
    } else {
        None
    };

    // Optional Gemma-4 E2B Per-Layer Input precomputation (`[seq_len, L, d_ple]`).
    let gemma4_ple_inputs: Option<Tensor> = if let Some(ref gple) = model.gemma4_ple {
        let total_ple = gple.num_layers * gple.d_ple;
        let tok_2d = if has_ggml_ops(ctx)
            && let Some((u8_t, ty, _)) = bank.get_ggml_matrix("model.embed_tokens_per_layer.weight", gple.vocab_size, total_ple)?
        {
            let ids_dev = ctx.from_host_i32(&token_ids.iter().map(|&t| t as i32).collect::<Vec<_>>(), [seq_len])?;
            let mut out = ctx.alloc([seq_len, total_ple], DType::F32)?;
            ggml_get_rows(ctx, u8_t, ty, &ids_dev, &mut out, total_ple)?;
            to_dtype(ctx, &out, h.dtype())?
        } else {
            embedding_lookup(ctx, &gple.embed_tokens_per_layer, token_ids)?
        };
        let proj_2d = prefill_linear_proj(ctx, Some(bank), "model.per_layer_model_projection.weight", &gple.per_layer_model_projection, &h.view([seq_len, d])?)?;
        Some(gple.combine_per_layer_inputs(ctx, tok_2d, proj_2d, seq_len)?)
    } else { None };

    let pos_data = build_mrope_pos_4d_i32(seq_len, start_pos, vision)?;
    let pos_dev = ctx.from_host_i32(&pos_data, [seq_len * 4])?;
    let kv_pos_data: Vec<i32> = (0..seq_len).map(|p| (start_pos + p) as i32).collect();
    let kv_pos_dev = ctx.from_host_i32(&kv_pos_data, [seq_len])?;
    let positions_3d = vision.and_then(|v| v.mrope_positions.as_ref());

    // Precompute exact 64-bit prime-multiplier PLE hash rows ONCE for the entire prompt; under
    // `MemoryRegime::HostPle`, deduplicate & upload ONLY the unique prompt rows to GPU!
    let (ple_staged_table_dev, ple_hash_rows_host, ple_hash_dev): (
        Option<Tensor>,
        Option<Vec<Vec<usize>>>,
        Option<Tensor>,
    ) = if let Some(ref ple_cfg) = model.config.ple {
        let win = ple_window
            .cloned()
            .unwrap_or_else(|| PleTokenWindow::from_ple_config(ple_cfg));
        let rows = win.hash_candidates(token_ids);
        if let Some(hp) = host_ple.or_else(|| bank.host_ple()) {
            let (tbl, idx) = hp.stage_unique_for_prefill(ctx, &rows)?;
            (Some(tbl), Some(rows), Some(idx))
        } else {
            let num_heads = ple_cfg.num_heads.max(1);
            let mut flat = Vec::with_capacity(seq_len * num_heads);
            for r in &rows {
                for &idx in r {
                    flat.push(idx as i32);
                }
            }
            (None, Some(rows), Some(ctx.from_host_i32(&flat, [seq_len, num_heads])?))
        }
    } else {
        (None, None, None)
    };

    // Identify Gemma4-style shared-KV source layers whose `(k_rot, v)` must survive across layers.
    let mut is_shared_kv_source = vec![false; n_layers];
    for layer in model.layers.iter().take(n_layers) {
        if let DecoderAttention::Full(full) = &layer.attention
            && let Some(src) = full.shared_kv_source_layer
            && src < n_layers
        {
            is_shared_kv_source[src] = true;
        }
    }

    let mut shared_kv: Vec<Option<(Tensor, Tensor)>> = vec![None; model.layers.len()];
    let mut gdn_idx = 0usize;
    let mut qsa_idx = 0usize;

    for layer_idx in 0..n_layers {
        let layer = &model.layers[layer_idx];
        let prefix = format!("model.layers.{layer_idx}");
        let record_shared = is_shared_kv_source[layer_idx];

        if let Some(ref mut res_hc) = res_hc_opt {
            ctx.scope(|s| -> Result<()> {
                // 1. PLE runs BEFORE `hc_attn` ONLY on `ple.layer_idx` (`qwen4exp.cpp:513`).
                if let (Some(ple_cfg), Some(ple_proj), Some(hash_dev)) =
                    (&model.config.ple, &layer.ple_proj, &ple_hash_dev)
                {
                    prefill_ple_hc_cuda(
                        s,
                        bank,
                        &prefix,
                        res_hc,
                        ple_cfg,
                        ple_staged_table_dev.as_ref(),
                        model.ple_table.as_ref(),
                        bank.ple_scale() * model.ple_scale,
                        ple_proj,
                        hash_dev,
                        ple_hash_rows_host.as_deref(),
                        ple_conv_history.as_deref_mut(),
                        eps,
                        add_one,
                    )?;
                }

                // 2. Pre-attention HC mix -> Sequence mixing (GDN / QSA / Full) -> Post-block HC combine.
                let hc_attn = layer.hc_attn.as_ref().ok_or_else(|| {
                    Error::Config(format!("HC layer {layer_idx} missing hc_attn"))
                })?;
                let (x_norm, attn_inject) = prefill_hc_mix_cuda(
                    s,
                    bank,
                    &format!("{prefix}.hc_attn"),
                    hc_attn,
                    res_hc,
                    eps,
                    add_one,
                )?;
                let x_2d = x_norm.view([seq_len, d])?;
                let attn_out = match &layer.attention {
                    DecoderAttention::Full(full) => prefill_full_attn_cuda(
                        s,
                        model,
                        bank,
                        layer_idx,
                        full,
                        &x_2d,
                        &pos_dev,
                        &kv_pos_dev,
                        positions_3d,
                        start_pos,
                        kv_cache.as_deref_mut(),
                        &mut shared_kv,
                        record_shared,
                        None,
                        lora,
                    )?,
                    DecoderAttention::Qsa(qsa) => {
                        let kc_opt = qsa_key_caches.as_deref_mut().and_then(|v| v.get_mut(qsa_idx));
                        let pk_opt = qsa_pooled_keys.as_deref_mut().and_then(|v| v.get_mut(qsa_idx));
                        qsa_idx += 1;
                        prefill_qsa_attn_cuda(
                            s,
                            model,
                            bank,
                            layer_idx,
                            qsa,
                            &x_2d,
                            &pos_dev,
                            &kv_pos_dev,
                            positions_3d,
                            start_pos,
                            kv_cache.as_deref_mut(),
                            kc_opt,
                            pk_opt,
                            lora,
                        )?
                    }
                    DecoderAttention::GatedDeltaNet(gdn) => {
                        let s_opt = gdn_states.as_deref_mut().and_then(|v| v.get_mut(gdn_idx));
                        let c_opt = gdn_conv_states.as_deref_mut().and_then(|v| v.get_mut(gdn_idx));
                        gdn_idx += 1;
                        prefill_gdn_cuda(s, bank, &prefix, gdn, &x_norm, s_opt, c_opt, lora)?
                    }
                };
                hc_combine_in_place(s, res_hc, &attn_out, &attn_inject)?;

                // 3. Pre-FFN HC mix -> Dense / MoE FFN -> Post-block HC combine.
                let hc_ffn = layer.hc_ffn.as_ref().ok_or_else(|| {
                    Error::Config(format!("HC layer {layer_idx} missing hc_ffn"))
                })?;
                let (x_ffn, ffn_inject) = prefill_hc_mix_cuda(
                    s,
                    bank,
                    &format!("{prefix}.hc_ffn"),
                    hc_ffn,
                    res_hc,
                    eps,
                    add_one,
                )?;
                let ffn_out = match &layer.ffn {
                    DecoderFfn::Dense(dense) => {
                        let x_f2d = x_ffn.view([seq_len, d])?;
                        let gate = prefill_linear_proj_with_lora(
                            s, Some(bank), &format!("{prefix}.mlp.gate_proj.weight"),
                            &dense.gate_proj, &x_f2d, lora,
                        )?;
                        let up = prefill_linear_proj_with_lora(
                            s, Some(bank), &format!("{prefix}.mlp.up_proj.weight"),
                            &dense.up_proj, &x_f2d, lora,
                        )?;
                        let act = if dense.use_geglu {
                            mul(s, &gelu_tanh(s, &gate)?, &up)?
                        } else {
                            swiglu_split(s, &gate, &up)?
                        };
                        prefill_linear_proj_with_lora(
                            s, Some(bank), &format!("{prefix}.mlp.down_proj.weight"),
                            &dense.down_proj, &act, lora,
                        )?
                        .view([1, seq_len, d])?
                    }
                    DecoderFfn::Moe(moe) => {
                        if let Some(rt) = streamed.as_deref_mut() {
                            forward_moe_streamed_cuda_or_host(
                                s, Some(bank), &prefix, layer_idx, moe, &x_ffn, seq_len, d, rt,
                            )?
                        } else {
                            forward_moe_dense_or_ggml(s, Some(bank), &prefix, moe, &x_ffn, seq_len, d)?
                        }
                    }
                };
                hc_combine_in_place(s, res_hc, &ffn_out, &ffn_inject)
            })?;
            if let Some(vis) = vision
                && let Some(ds_feat) = vis.deepstack_features.get(layer_idx)
            {
                inject_deepstack_hc_in_place(ctx, res_hc, &vis.image_pad_indices, ds_feat)?;
            }
            if let Some(c) = capture.as_deref_mut()
                && c.wants(layer_idx + 1)
            {
                let mean = hc_stream_mean(ctx, res_hc)?;
                c.record(ctx, layer_idx + 1, &mean)?;
            }
            continue;
        }

        let run_layer = |s: &StepCtx,
                         h_buf: &mut Tensor,
                         kv_c: &mut Option<&mut DeviceKvCache>,
                         gdn_s: &mut Option<&mut [Tensor]>,
                         gdn_c: &mut Option<&mut [Tensor]>,
                         qsa_k: &mut Option<&mut [Tensor]>,
                         qsa_p: &mut Option<&mut [Tensor]>,
                         ple_h: &mut Option<&mut Tensor>,
                         sh_kv: &mut [Option<(Tensor, Tensor)>],
                         g_idx: &mut usize,
                         q_idx: &mut usize,
                         rt_opt: &mut Option<&mut StreamedExpertRuntime>|
         -> Result<()> {
            // Non-HC PLE fallback (runs before attention on `ple.layer_idx` when hc == 1).
            if let (Some(ple_cfg), Some(ple_proj), Some(hash_dev)) =
                (&model.config.ple, &layer.ple_proj, &ple_hash_dev)
            {
                let mut h_hc1 = h_buf.view([seq_len, 1, d])?;
                prefill_ple_hc_cuda(
                    s,
                    bank,
                    &prefix,
                    &mut h_hc1,
                    ple_cfg,
                    ple_staged_table_dev.as_ref(),
                    model.ple_table.as_ref(),
                    bank.ple_scale() * model.ple_scale,
                    ple_proj,
                    hash_dev,
                    ple_hash_rows_host.as_deref(),
                    ple_h.as_deref_mut(),
                    eps,
                    add_one,
                )?;
            }

            // The residual is the only attention output consumed by this
            // layer's FFN. Shared KV sources also publish tensors to later
            // layers and therefore must keep their outer lifetime.
            // One fixed tile keeps MMQ and GDN chunk alignment independent of
            // allocator history. Text-encoder and cross-layer KV lifetimes stay unchanged.
            const TILE: usize = 1024;
            let tiled = kv_c.is_some() && seq_len > TILE && s.engine().is_cuda()
                && h_buf.dtype() == DType::Bf16 && !record_shared;
            let can_tile = tiled && match &layer.attention {
                DecoderAttention::Full(full) => full.shared_kv_source_layer.is_none()
                    && full.sliding_window.is_none(),
                DecoderAttention::GatedDeltaNet(_) => gdn_s.is_some() && gdn_c.is_some(),
                DecoderAttention::Qsa(_) => false,
            };
            let mut attention = |s: &StepCtx, h_buf: &mut Tensor, pos_dev: &Tensor, kv_pos: &Tensor,
                                 stage: Option<(usize, &mut Tensor, &mut Tensor)>| -> Result<()> {
                let seq_len = h_buf.dim(1)?;
                let x_norm = rms_norm_match_weight_dtype(s, &layer.input_layernorm, h_buf)?;
                let x_2d = x_norm.view([seq_len, d])?;

                let attn_out = match &layer.attention {
                    DecoderAttention::Full(full) => prefill_full_attn_cuda(
                        s,
                        model,
                        bank,
                        layer_idx,
                        full,
                        &x_2d,
                        pos_dev,
                        kv_pos,
                        positions_3d,
                        start_pos,
                        kv_c.as_deref_mut(),
                        sh_kv,
                        record_shared,
                        stage,
                        lora,
                    )?,
                    DecoderAttention::Qsa(qsa) => {
                        let kc_opt = qsa_k.as_deref_mut().and_then(|v| v.get_mut(*q_idx));
                        let pk_opt = qsa_p.as_deref_mut().and_then(|v| v.get_mut(*q_idx));
                        *q_idx += 1;
                        prefill_qsa_attn_cuda(
                            s,
                            model,
                            bank,
                            layer_idx,
                            qsa,
                            &x_2d,
                            pos_dev,
                            kv_pos,
                            positions_3d,
                            start_pos,
                            kv_c.as_deref_mut(),
                            kc_opt,
                            pk_opt,
                            lora,
                        )?
                    }
                    DecoderAttention::GatedDeltaNet(gdn) => {
                        let s_opt = gdn_s.as_deref_mut().and_then(|v| v.get_mut(*g_idx));
                        let c_opt = gdn_c.as_deref_mut().and_then(|v| v.get_mut(*g_idx));
                        prefill_gdn_cuda(s, bank, &prefix, gdn, &x_norm, s_opt, c_opt, lora)?
                    }
                };

                let attn_resid = if let Some(ref pn) = layer.post_attn_out_norm {
                    rms_norm_match_weight_dtype(s, pn, &attn_out)?
                } else {
                    attn_out
                };
                add_in_place(s, h_buf, &attn_resid)?;
                Ok(())
            };
            if record_shared {
                attention(s, h_buf, &pos_dev, &kv_pos_dev, None)?;
            } else if can_tile {
                s.scope(|s| {
                    let mut prefix_kv = if let DecoderAttention::Full(full) = &layer.attention {
                        let shape = [1, seq_len, full.num_kv_heads, full.head_dim];
                        Some((s.alloc(shape, DType::Bf16)?, s.alloc(shape, DType::Bf16)?))
                    } else {
                        None
                    };
                    s.chunked(seq_len, TILE, |s, rows| {
                        let mut residual = h_buf.narrow(1, rows.start, rows.len())?;
                        let pos = pos_dev.view([4, seq_len])?.narrow(1, rows.start, rows.len())?;
                        let pos = contiguous(s, &pos)?.view([4 * rows.len()])?;
                        let kvp = kv_pos_dev.narrow(0, rows.start, rows.len())?;
                        let stage = prefix_kv.as_mut().map(|(k, v)| (rows.start, k, v));
                        attention(s, &mut residual, &pos, &kvp, stage)
                    })
                })?;
            } else {
                s.scope(|s| attention(s, h_buf, &pos_dev, &kv_pos_dev, None))?;
            }
            if matches!(&layer.attention, DecoderAttention::GatedDeltaNet(_)) {
                *g_idx += 1;
            }

            // Dense and GPU-resident MoE FFNs have no cross-row dependencies; keep
            // streamed MoE unchunked so each active expert is paged in at most once.
            let width = if tiled && (matches!(&layer.ffn, DecoderFfn::Dense(_)) || rt_opt.is_none()) {
                TILE
            } else {
                seq_len.max(1)
            };
            s.chunked(seq_len, width, |s, rows| {
                let seq_len = rows.len();
                let mut residual = h_buf.narrow(1, rows.start, seq_len)?;
                let x_ffn = rms_norm_match_weight_dtype(s, &layer.post_attention_layernorm, &residual)?;
                let ffn_out = match &layer.ffn {
                    DecoderFfn::Dense(dense) => {
                        let x_f2d = x_ffn.view([seq_len, d])?;
                        let gate = prefill_linear_proj_with_lora(
                            s,
                            Some(bank),
                            &format!("{prefix}.mlp.gate_proj.weight"),
                            &dense.gate_proj,
                            &x_f2d,
                            lora,
                        )?;
                        let up = prefill_linear_proj_with_lora(
                            s,
                            Some(bank),
                            &format!("{prefix}.mlp.up_proj.weight"),
                            &dense.up_proj,
                            &x_f2d,
                            lora,
                        )?;
                        let act = if dense.use_geglu {
                            let g = gelu_tanh(s, &gate)?;
                            mul(s, &g, &up)?
                        } else {
                            swiglu_split(s, &gate, &up)?
                        };
                        prefill_linear_proj_with_lora(
                            s,
                            Some(bank),
                            &format!("{prefix}.mlp.down_proj.weight"),
                            &dense.down_proj,
                            &act,
                            lora,
                        )?
                        .view([1, seq_len, d])?
                    }
                    DecoderFfn::Moe(moe) => {
                        if let Some(rt) = rt_opt.as_deref_mut() {
                            forward_moe_streamed_cuda_or_host(
                                s,
                                Some(bank),
                                &prefix,
                                layer_idx,
                                moe,
                                &x_ffn,
                                seq_len,
                                d,
                                rt,
                            )?
                        } else {
                            forward_moe_dense_or_ggml(s, Some(bank), &prefix, moe, &x_ffn, seq_len, d)?
                        }
                    }
                };
                let ffn_resid = if let Some(ref pn) = layer.post_ffn_out_norm {
                    rms_norm_match_weight_dtype(s, pn, &ffn_out)?
                } else {
                    ffn_out
                };
                add_in_place(s, &mut residual, &ffn_resid)
            })?;

            if let (Some(gple), Some(all_ple), Some(lple)) = (&model.gemma4_ple, &gemma4_ple_inputs, &layer.gemma4_ple) {
                let ple_l = gple.slice_layer(s, all_ple, layer_idx)?;
                let gate = prefill_linear_proj(s, Some(bank), &format!("{prefix}.per_layer_input_gate.weight"), &lple.inp_gate, &h_buf.view([seq_len, d])?)?;
                let gate_act = gelu_tanh(s, &gate)?;
                let ple_c = if ple_l.dtype() == gate_act.dtype() { ple_l } else { to_dtype(s, &ple_l, gate_act.dtype())? };
                let proj = prefill_linear_proj(s, Some(bank), &format!("{prefix}.per_layer_projection.weight"), &lple.proj, &mul(s, &gate_act, &ple_c)?)?;
                let normed = rms_norm_match_weight_dtype(s, &lple.post_norm, &proj)?.view([1, seq_len, d])?;
                let delta = if normed.dtype() == h_buf.dtype() { normed } else { to_dtype(s, &normed, h_buf.dtype())? };
                add_in_place(s, h_buf, &delta)?;
            }
            if let Some(scalar) = layer.layer_scalar.or_else(|| bank.layer_scalar(layer_idx)) && scalar != 1.0 {
                scale_in_place(s, h_buf, scalar)?;
            }
            Ok(())
        };

        if record_shared {
            run_layer(
                ctx,
                &mut h,
                &mut kv_cache,
                &mut gdn_states,
                &mut gdn_conv_states,
                &mut qsa_key_caches,
                &mut qsa_pooled_keys,
                &mut ple_conv_history,
                &mut shared_kv,
                &mut gdn_idx,
                &mut qsa_idx,
                &mut streamed,
            )?;
        } else {
            // Reclaim all transient per-layer scratch (`q_raw`, `attn`, `gate`/`up`/`act`, MMQ Q8_1)
            // immediately after each layer while keeping `h` live in the outer `StepCtx`!
            ctx.scope(|s| {
                run_layer(
                    s,
                    &mut h,
                    &mut kv_cache,
                    &mut gdn_states,
                    &mut gdn_conv_states,
                    &mut qsa_key_caches,
                    &mut qsa_pooled_keys,
                    &mut ple_conv_history,
                    &mut shared_kv,
                    &mut gdn_idx,
                    &mut qsa_idx,
                    &mut streamed,
                )
            })?;
        }

        if let Some(vis) = vision
            && let Some(ds_feat) = vis.deepstack_features.get(layer_idx)
        {
            inject_deepstack_in_place(ctx, &mut h, &vis.image_pad_indices, ds_feat)?;
        }

        if let Some(c) = capture.as_deref_mut() {
            c.record(ctx, layer_idx + 1, &h)?;
        }
    }

    Ok(res_hc_opt.unwrap_or(h))
}

/// Prefill Hyper-Connection pre-block mixer supporting both GGML-quantized and plain weights
/// (either merged `down_inject` or separate `down` + `inject`).
#[allow(clippy::too_many_arguments)]
fn prefill_hc_mix_cuda(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    hc_prefix: &str,
    hc_block: &HcBlock,
    res_hc: &Tensor,
    eps: f32,
    add_one: bool,
) -> Result<(Tensor, Tensor)> {
    let orig_dtype = res_hc.dtype();
    let seq_len = res_hc.dim(0)?;
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let hc_dim = hc * hidden;
    let hc_lr = hc_block.up.in_features;
    let inv_hc = 1.0_f32 / (hc as f32);
    let use_cuda_ggml = has_ggml_ops(ctx);

    let x_f32 = if orig_dtype == DType::F32 {
        res_hc.clone()
    } else {
        to_dtype(ctx, res_hc, DType::F32)?
    };
    let norm_w = bank
        .get(&format!("{hc_prefix}.norm.weight"))
        .map(|e| &e.tensor)
        .unwrap_or_else(|| hc_block.norm.as_tensor());
    let mut xn = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(ctx, &x_f32, Some(norm_w), eps, add_one, None, Some(&mut xn))?;
    let xn_2d = xn.view([seq_len, hc_dim])?;

    let di_key = format!("{hc_prefix}.down_inject.weight");
    let (lo, inject) = if use_cuda_ggml
        && let Some((di_u8, di_ty, _)) = bank.get_ggml_matrix(&di_key, hc_lr + hc, hc_dim)?
    {
        let mut lo_inj = ggml_mmq(ctx, di_u8, di_ty, &xn_2d, hc_lr + hc, hc_dim, None)?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else if let Some(di_plain) = bank.get_plain_matrix(&di_key, hc_lr + hc, hc_dim)? {
        let mut lo_inj = strassen::nn::bmm_nt_f32(ctx, &xn_2d, &to_dtype(ctx, di_plain, DType::F32)?)?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else if let Some(ref di_lin) = hc_block.down_inject {
        let mut lo_inj = to_dtype(
            ctx,
            &prefill_linear_proj(ctx, Some(bank), &di_key, di_lin, &xn_2d)?,
            DType::F32,
        )?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else {
        let down_lin = hc_block
            .down
            .as_ref()
            .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing down projection")))?;
        let inj_lin = hc_block
            .inject
            .as_ref()
            .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing inject projection")))?;
        let mut lo = to_dtype(
            ctx,
            &prefill_linear_proj(
                ctx,
                Some(bank),
                &format!("{hc_prefix}.down.weight"),
                down_lin,
                &xn_2d,
            )?,
            DType::F32,
        )?;
        scale_in_place(ctx, &mut lo, inv_hc)?;
        let mut inj = to_dtype(
            ctx,
            &prefill_linear_proj(
                ctx,
                Some(bank),
                &format!("{hc_prefix}.inject.weight"),
                inj_lin,
                &xn_2d,
            )?,
            DType::F32,
        )?;
        scale_in_place(ctx, &mut inj, inv_hc)?;
        (lo, inj)
    };

    let lo_silu = silu(ctx, &lo)?;
    let gate = to_dtype(
        ctx,
        &prefill_linear_proj(
            ctx,
            Some(bank),
            &format!("{hc_prefix}.up.weight"),
            &hc_block.up,
            &lo_silu,
        )?,
        DType::F32,
    )?
    .view([seq_len, hc, hidden])?;
    let mixed_f32 = ggml_hc_pre_gated(ctx, &xn, &gate, inv_hc)?;
    let mixed = if orig_dtype == DType::F32 {
        mixed_f32
    } else {
        to_dtype(ctx, &mixed_f32, orig_dtype)?
    };
    Ok((mixed.view([1, seq_len, hidden])?, inject))
}

/// Prefill output Hyper-Connection head (`output_hc_{norm,down,up}`, no `inject`).
fn prefill_hc_head_mix_cuda(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    head_prefix: &str,
    head: &HcHead,
    res_hc: &Tensor,
    eps: f32,
    add_one: bool,
) -> Result<Tensor> {
    let orig_dtype = res_hc.dtype();
    let seq_len = res_hc.dim(0)?;
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let hc_dim = hc * hidden;
    let inv_hc = 1.0_f32 / (hc as f32);

    let x_f32 = if orig_dtype == DType::F32 {
        res_hc.clone()
    } else {
        to_dtype(ctx, res_hc, DType::F32)?
    };
    let norm_w = bank
        .get(&format!("{head_prefix}.norm.weight"))
        .map(|e| &e.tensor)
        .unwrap_or_else(|| head.norm.as_tensor());
    let mut xn = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(ctx, &x_f32, Some(norm_w), eps, add_one, None, Some(&mut xn))?;
    let xn_2d = xn.view([seq_len, hc_dim])?;
    let mut lo = to_dtype(
        ctx,
        &prefill_linear_proj(
            ctx,
            Some(bank),
            &format!("{head_prefix}.down.weight"),
            &head.down,
            &xn_2d,
        )?,
        DType::F32,
    )?;
    scale_in_place(ctx, &mut lo, inv_hc)?;
    let lo_silu = silu(ctx, &lo)?;
    let gate = to_dtype(
        ctx,
        &prefill_linear_proj(
            ctx,
            Some(bank),
            &format!("{head_prefix}.up.weight"),
            &head.up,
            &lo_silu,
        )?,
        DType::F32,
    )?
    .view([seq_len, hc, hidden])?;
    let mixed_f32 = ggml_hc_pre_gated(ctx, &xn, &gate, inv_hc)?;
    let mixed = if orig_dtype == DType::F32 {
        mixed_f32
    } else {
        to_dtype(ctx, &mixed_f32, orig_dtype)?
    };
    mixed.view([1, seq_len, hidden])
}

/// Faithful Qwen4Exp PLE prefill block (`qwen4exp.cpp:1540-1647`), executing BEFORE `hc_attn` on
/// `ple.layer_idx` with concatenated heads, signed-sqrt dot gate, dilated causal Conv1d+SiLU,
/// and `res_hc += gated + conv_out` (supporting both GPU-resident PLE and `HostPle`).
#[allow(clippy::too_many_arguments)]
fn prefill_ple_hc_cuda(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    res_hc: &mut Tensor,
    ple_cfg: &crate::config::PleConfig,
    staged_table_dev: Option<&Tensor>,
    resident_table: Option<&strassen::weights::WeightTensor>,
    resident_scale: f32,
    ple_proj: &PleLayerProjection,
    hash_dev: &Tensor,
    hash_rows_host: Option<&[Vec<usize>]>,
    ple_conv_history: Option<&mut Tensor>,
    eps: f32,
    add_one: bool,
) -> Result<()> {
    let orig_dtype = res_hc.dtype();
    let seq_len = res_hc.dim(0)?;
    let hc = res_hc.dim(1)?;
    let hidden = res_hc.dim(2)?;
    let hc_dim = hc * hidden;
    let n_heads = ple_cfg.num_heads.max(1);
    let d_head = ple_cfg.embd_dim;
    let concat_dim = n_heads * d_head;
    let use_cuda_ggml = has_ggml_ops(ctx);

    // 1. Gather `[seq_len * n_heads, d_head]` rows and CONCATENATE into `[seq_len, n_heads * d_head]`.
    let emb_f32 = if let Some(staged_tbl) = staged_table_dev {
        if use_cuda_ggml {
            let flat_idx = hash_dev.view([seq_len * n_heads])?;
            let mut gathered = ctx.alloc([seq_len * n_heads, d_head], DType::F32)?;
            ggml_get_rows(ctx, staged_tbl, GgmlType::F32, &flat_idx, &mut gathered, d_head)?;
            gathered.view([seq_len, concat_dim])?
        } else {
            let tbl_host = ctx.to_host_f32(staged_tbl)?;
            let idx_bytes = ctx.to_host_bytes(hash_dev)?;
            let mut out = vec![0.0_f32; seq_len * concat_dim];
            for (slot, chunk) in idx_bytes.chunks_exact(4).enumerate().take(seq_len * n_heads) {
                let row = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                out[slot * d_head..(slot + 1) * d_head]
                    .copy_from_slice(&tbl_host[row * d_head..(row + 1) * d_head]);
            }
            ctx.from_host_f32(&out, [seq_len, concat_dim])?
        }
    } else if let Some(res_wt) = resident_table {
        let mut emb = if use_cuda_ggml && let Some(gt) = GgmlType::from_dtype(res_wt.dtype) {
            let flat_idx = hash_dev.view([seq_len * n_heads])?;
            let mut gathered = ctx.alloc([seq_len * n_heads, d_head], DType::F32)?;
            ggml_get_rows(ctx, res_wt.as_tensor(), gt, &flat_idx, &mut gathered, d_head)?;
            gathered.view([seq_len, concat_dim])?
        } else {
            let flat_ids: Vec<u32> = if let Some(rows) = hash_rows_host {
                rows.iter().flat_map(|r| r.iter().map(|&v| v as u32)).collect()
            } else {
                let b = ctx.to_host_bytes(hash_dev)?;
                b.chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                    .collect()
            };
            to_dtype(ctx, &embedding_lookup(ctx, res_wt, &flat_ids)?, DType::F32)?
                .view([seq_len, concat_dim])?
        };
        if (resident_scale - 1.0_f32).abs() > 1e-7 {
            scale_in_place(ctx, &mut emb, resident_scale)?;
        }
        emb
    } else {
        return Err(Error::Config("prefill_ple_hc_cuda: missing both HostPle and resident PLE table".into()));
    };

    // 2. Project key `[T, hc*d]` & value `[T, d]`, grouped RMSNorm on key & query (`res_hc`).
    let key_raw = to_dtype(
        ctx,
        &prefill_linear_proj(
            ctx,
            Some(bank),
            &format!("{layer_prefix}.ple.key.weight"),
            &ple_proj.key_proj,
            &emb_f32,
        )?,
        DType::F32,
    )?;
    let value = to_dtype(
        ctx,
        &prefill_linear_proj(
            ctx,
            Some(bank),
            &format!("{layer_prefix}.ple.value.weight"),
            &ple_proj.value_proj,
            &emb_f32,
        )?,
        DType::F32,
    )?;
    let mut key = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &key_raw.view([seq_len, hc, hidden])?,
        Some(ple_proj.norm_key.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut key),
    )?;
    let x_f32 = if orig_dtype == DType::F32 {
        res_hc.clone()
    } else {
        to_dtype(ctx, res_hc, DType::F32)?
    };
    let mut query = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &x_f32,
        Some(ple_proj.norm_query.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut query),
    )?;

    // 3. Signed-sqrt per-stream dot gate -> grouped RMSNorm -> dilated causal Conv1d + SiLU.
    let mut gated = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ple_gate_value_f32(ctx, &key, &query, &value, &mut gated)?;
    let mut normed = ctx.alloc([seq_len, hc, hidden], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &gated,
        Some(ple_proj.norm_conv.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut normed),
    )?;
    let conv_w_f32 = to_dtype(ctx, ple_proj.conv_weight.as_tensor(), DType::F32)?;
    let mut conv_out = ctx.alloc([seq_len, hc_dim], DType::F32)?;
    if let Some(hist_ref) = ple_conv_history {
        let mut next_hist = ctx.alloc_like(hist_ref)?;
        dilated_causal_conv1d_silu_f32(
            ctx,
            &normed.view([seq_len, hc_dim])?,
            &conv_w_f32,
            Some(hist_ref),
            &mut conv_out,
            Some(&mut next_hist),
            ple_cfg.conv_kernel_size,
            ple_cfg.ngram_size.max(1),
        )?;
        copy_into(ctx, &next_hist, hist_ref)?;
    } else {
        dilated_causal_conv1d_silu_f32(
            ctx,
            &normed.view([seq_len, hc_dim])?,
            &conv_w_f32,
            None,
            &mut conv_out,
            None,
            ple_cfg.conv_kernel_size,
            ple_cfg.ngram_size.max(1),
        )?;
    }
    add_in_place(ctx, &mut gated, &conv_out.view([seq_len, hc, hidden])?)?;
    let delta = if orig_dtype == DType::F32 {
        gated
    } else {
        to_dtype(ctx, &gated, orig_dtype)?
    };
    add_in_place(ctx, res_hc, &delta)
}

/// Faithful Qwen4Exp bulk QSA sparse attention prefill (`qwen4exp.cpp:895-1214`):
/// - Populates `qsa_key_cache` & `qsa_pooled_keys` via `ggml_qsa_scatter_and_pool_norm`, RoPE at
///   `p * kpool`, and `ggml_qsa_scatter_pooled` on EVERY prefill (both fast-path & sparse!).
/// - Fast-path dense causal SDPA for `[0..min(seq_len, (n_top_pool + 1) * kpool - 1))`.
/// - Sparse tiled path (`TILE = 512`) using `ggml_lightning_indexer`, `ggml_argsort_f32`, and
///   `ggml_qsa_build_mask_from_topk` (`n_tail = (pos + 1) % kpool`).
#[allow(clippy::too_many_arguments)]
fn prefill_qsa_attn_cuda(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    layer_idx: usize,
    qsa: &QsaAttentionLayer,
    x_2d: &Tensor,
    pos_dev: &Tensor,
    kv_pos_dev: &Tensor,
    positions_3d: Option<&[Vec<i64>; 3]>,
    _start_pos: usize,
    mut kv_cache: Option<&mut DeviceKvCache>,
    qsa_key_cache_dst: Option<&mut Tensor>,
    qsa_pooled_keys_dst: Option<&mut Tensor>,
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let seq_len = x_2d.dim(0)?;
    let d = model.config.hidden_size;
    let full = &qsa.full;
    let sa = format!("model.layers.{layer_idx}.self_attn");
    let q_out_dim = full.q_proj.out_features;
    let kv_dim = full.num_kv_heads * full.head_dim;
    let use_cuda_ggml = has_ggml_ops(ctx);
    let eps = model.config.rms_norm_eps;
    let add_one = model.config.zero_centered_rmsnorm;
    let kpool = qsa.pool_size.max(1);
    let n_top_pool = qsa.top_k_blocks.max(1);
    let idx_dim = qsa.indexer_dim;
    let n_idx_h = qsa.indexer_num_heads;
    let idx_rotary_dim = full.rotary_dim.min(idx_dim) & !1;

    // 1. Project Q, K, V (+ optional QKV/QK fusion), QK-norm, RoPE, and KV scatter.
    let (q_raw, fused_kv_raw) = if use_cuda_ggml
        && let Some((qkv_u8, qkv_type, _)) =
            bank.get_ggml_matrix(&format!("{sa}.qkv_proj.weight"), q_out_dim + 2 * kv_dim, d)?
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 { to_dtype(ctx, x_2d, DType::Bf16)? } else { x_2d.clone() };
        let qkv_f32 = ggml_mmq(ctx, qkv_u8, qkv_type, &x_mmq, q_out_dim + 2 * kv_dim, d, None)?;
        let qkv = if x_2d.dtype() == DType::F32 { qkv_f32 } else { to_dtype(ctx, &qkv_f32, x_2d.dtype())? };
        let (mut q_s, mut k_s, mut v_s) = (
            contiguous(ctx, &qkv.narrow(1, 0, q_out_dim)?)?,
            contiguous(ctx, &qkv.narrow(1, q_out_dim, kv_dim)?)?,
            contiguous(ctx, &qkv.narrow(1, q_out_dim + kv_dim, kv_dim)?)?,
        );
        if let Some(l) = lora {
            l.apply_delta(ctx, &format!("{sa}.q_proj.weight"), x_2d, &mut q_s)?;
            l.apply_delta(ctx, &format!("{sa}.k_proj.weight"), x_2d, &mut k_s)?;
            l.apply_delta(ctx, &format!("{sa}.v_proj.weight"), x_2d, &mut v_s)?;
        }
        (q_s, Some((k_s, v_s)))
    } else if use_cuda_ggml
        && let Some((qk_u8, qk_type, _)) =
            bank.get_ggml_matrix(&format!("{sa}.qk_proj.weight"), q_out_dim + kv_dim, d)?
        && let Some(vp) = full.v_proj.as_ref()
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 { to_dtype(ctx, x_2d, DType::Bf16)? } else { x_2d.clone() };
        let qk_f32 = ggml_mmq(ctx, qk_u8, qk_type, &x_mmq, q_out_dim + kv_dim, d, None)?;
        let qk = if x_2d.dtype() == DType::F32 { qk_f32 } else { to_dtype(ctx, &qk_f32, x_2d.dtype())? };
        let (mut q_s, mut k_s) = (
            contiguous(ctx, &qk.narrow(1, 0, q_out_dim)?)?,
            contiguous(ctx, &qk.narrow(1, q_out_dim, kv_dim)?)?,
        );
        if let Some(l) = lora {
            l.apply_delta(ctx, &format!("{sa}.q_proj.weight"), x_2d, &mut q_s)?;
            l.apply_delta(ctx, &format!("{sa}.k_proj.weight"), x_2d, &mut k_s)?;
        }
        let v_s = prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.v_proj.weight"), vp, x_2d, lora)?;
        (q_s, Some((k_s, v_s)))
    } else {
        (
            prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.q_proj.weight"), &full.q_proj, x_2d, lora)?,
            None,
        )
    };
    let (mut q, attn_gate) = if full.output_gated {
        let qg = q_raw.view([seq_len, full.num_heads, full.head_dim * 2])?;
        (
            contiguous(ctx, &qg.narrow(2, 0, full.head_dim)?)?.view([1, seq_len, full.num_heads, full.head_dim])?,
            Some(contiguous(ctx, &qg.narrow(2, full.head_dim, full.head_dim)?)?.view([1, seq_len, full.num_heads * full.head_dim])?),
        )
    } else {
        (q_raw.view([1, seq_len, full.num_heads, full.head_dim])?, None)
    };
    if let Some(ref qn) = full.q_norm {
        q = rms_norm_match_weight_dtype(ctx, qn, &q)?;
    }
    let (k_raw, v_raw) = if let Some(kv_pair) = fused_kv_raw {
        kv_pair
    } else {
        let kp = full.k_proj.as_ref().ok_or_else(|| Error::Config(format!("QSA layer {layer_idx} missing k_proj")))?;
        let vp = full.v_proj.as_ref().ok_or_else(|| Error::Config(format!("QSA layer {layer_idx} missing v_proj")))?;
        (
            prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.k_proj.weight"), kp, x_2d, lora)?,
            prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.v_proj.weight"), vp, x_2d, lora)?,
        )
    };
    let mut k = k_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;
    let v = v_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;
    if let Some(ref kn) = full.k_norm {
        k = rms_norm_match_weight_dtype(ctx, kn, &k)?;
    }

    let rope_mode = rope_mode_for_model(&model.config);
    let mut q_rot = contiguous(ctx, &q)?;
    let mut k_rot = contiguous(ctx, &k)?;
    if use_cuda_ggml {
        let mut rq = GgmlRopeParams::contiguous(
            rope_mode, full.head_dim, full.num_heads, seq_len, 1, full.rotary_dim,
            model.config.max_position_embeddings, full.rope_theta as f32,
        );
        rq.sections = [model.config.mrope_section[0] as i32, model.config.mrope_section[1] as i32, model.config.mrope_section[2] as i32, 0];
        rq.inplace = true;
        ggml_rope_mrope_in_place(ctx, &mut q_rot, pos_dev, None, &rq)?;
        let mut rk = GgmlRopeParams::contiguous(
            rope_mode, full.head_dim, full.num_kv_heads, seq_len, 1, full.rotary_dim,
            model.config.max_position_embeddings, full.rope_theta as f32,
        );
        rk.sections = rq.sections;
        rk.inplace = true;
        ggml_rope_mrope_in_place(ctx, &mut k_rot, pos_dev, None, &rk)?;
    } else {
        let layout = if model.config.rope_is_neox { RopeLayout::SplitHalf } else { RopeLayout::Interleaved };
        let rt = build_layer_rope_table_with_layout(
            ctx, seq_len, full.head_dim, full.rotary_dim, full.rope_theta, false,
            model.config.mrope_layout, model.config.mrope_section, positions_3d, layout,
        )?;
        rt.apply_qk_in_place(ctx, &mut q_rot, &mut k_rot, None, None)?;
    }
    if let Some(ref mut kv) = kv_cache
        && let Some(slot_spec) = kv.plan().slot_for_layer(layer_idx).cloned()
    {
        let kv_dtype = kv.kv_dtype();
        let k_f32 = to_dtype(ctx, &k_rot, DType::F32)?;
        let v_f32 = to_dtype(ctx, &v, DType::F32)?;
        let (k_cache, v_cache) = kv.layer_kv_mut(layer_idx)?;
        ggml_kv_scatter(
            ctx, &k_f32, &v_f32, kv_pos_dev, k_cache, v_cache, kv_dtype.ggml_type(),
            1, seq_len, full.num_kv_heads, full.head_dim, slot_spec.physical_capacity, false,
        )?;
    }

    // 2. Always populate raw indexer K cache & pooled normalized+RoPE keys (`p * kpool`).
    let ik_raw = to_dtype(
        ctx,
        &prefill_linear_proj(ctx, Some(bank), &format!("{sa}.indexer_k_proj.weight"), &qsa.indexer_k_proj, x_2d)?,
        DType::F32,
    )?;
    let mut temp_kc;
    let key_cache_ref = match qsa_key_cache_dst {
        Some(kc) => kc,
        None => {
            temp_kc = ctx.alloc([seq_len, idx_dim], DType::F32)?;
            &mut temp_kc
        }
    };
    let n_complete_pools = seq_len / kpool;
    let mut temp_pk;
    let pooled_keys_ref = match qsa_pooled_keys_dst {
        Some(pk) => pk,
        None => {
            temp_pk = ctx.alloc([n_complete_pools.max(1), idx_dim], DType::F32)?;
            &mut temp_pk
        }
    };
    let mut new_pool_scratch = ctx.alloc([seq_len, idx_dim], DType::F32)?;
    let mut new_pool_ids = ctx.alloc([seq_len], DType::I32)?;
    let mut new_pool_pos4 = ctx.alloc([4 * seq_len], DType::I32)?;
    ggml_qsa_scatter_and_pool_norm(
        ctx,
        &ik_raw,
        kv_pos_dev,
        qsa.indexer_k_norm.weight.as_ref().map(|w| w.as_tensor()),
        eps,
        add_one,
        key_cache_ref,
        &mut new_pool_scratch,
        &mut new_pool_ids,
        &mut new_pool_pos4,
        kpool,
    )?;
    if n_complete_pools > 0 {
        apply_qsa_rope_in_place(
            ctx,
            &mut new_pool_scratch.view([seq_len, 1, idx_dim])?,
            &new_pool_pos4,
            None,
            &model.config,
            idx_dim,
            1,
            idx_rotary_dim,
            full.rope_theta,
        )?;
        ggml_qsa_scatter_pooled(ctx, &new_pool_scratch, &new_pool_ids, pooled_keys_ref)?;
    }

    // 3. Fast-path dense causal prefix `[0..dense_prefix)` + sparse tiles (`TILE = 512`) beyond.
    let run_sdpa = |q_t: &Tensor, k_t: &Tensor, v_t: &Tensor, causal: bool, bias: Option<&Tensor>| -> Result<Tensor> {
        let mut spec = AttnSpec::new()
            .with_layer(layer_idx)
            .with_causal(causal)
            .with_ulysses(UlyssesMode::Disabled);
        if let Some(b) = bias {
            spec = spec.with_row_bias(b);
        }
        if ctx.engine().is_cuda() && q_t.dtype() == DType::F32 {
            let out_bf16 = full.attn.forward(
                ctx,
                &to_dtype(ctx, q_t, DType::Bf16)?,
                &to_dtype(ctx, k_t, DType::Bf16)?,
                &to_dtype(ctx, v_t, DType::Bf16)?,
                spec,
            )?;
            to_dtype(ctx, &out_bf16, x_2d.dtype())
        } else {
            full.attn.forward(ctx, q_t, k_t, v_t, spec)
        }
    };

    let dense_prefix = seq_len.min((n_top_pool + 1).saturating_mul(kpool).saturating_sub(1));
    let attn = if dense_prefix >= seq_len {
        run_sdpa(&q_rot, &k_rot, &v, true, None)?
    } else {
        let iq_raw = to_dtype(
            ctx,
            &prefill_linear_proj(ctx, Some(bank), &format!("{sa}.indexer_q_proj.weight"), &qsa.indexer_q_proj, x_2d)?,
            DType::F32,
        )?;
        let mut iq_norm = rms_norm_match_weight_dtype(
            ctx,
            &qsa.indexer_q_norm,
            &iq_raw.view([1, seq_len, n_idx_h, idx_dim])?,
        )?
        .view([seq_len, n_idx_h, idx_dim])?;
        if use_cuda_ggml {
            apply_qsa_rope_in_place(
                ctx, &mut iq_norm, pos_dev, None, &model.config, idx_dim, n_idx_h, idx_rotary_dim, full.rope_theta,
            )?;
        } else {
            let layout = if model.config.rope_is_neox { RopeLayout::SplitHalf } else { RopeLayout::Interleaved };
            let rt_idx = build_layer_rope_table_with_layout(
                ctx, seq_len, idx_dim, idx_rotary_dim, full.rope_theta, false,
                model.config.mrope_layout, model.config.mrope_section, positions_3d, layout,
            )?;
            let mut iq_4d = iq_norm.view([1, seq_len, n_idx_h, idx_dim])?;
            rt_idx.apply_in_place(ctx, &mut iq_4d, None)?;
        }

        const QSA_TILE: usize = 512;
        let mut chunks: Vec<Tensor> = Vec::new();
        if dense_prefix > 0 {
            let q_d = contiguous(ctx, &q_rot.narrow(1, 0, dense_prefix)?)?;
            let k_d = contiguous(ctx, &k_rot.narrow(1, 0, dense_prefix)?)?;
            let v_d = contiguous(ctx, &v.narrow(1, 0, dense_prefix)?)?;
            chunks.push(run_sdpa(&q_d, &k_d, &v_d, true, None)?);
        }
        let mut start = dense_prefix;
        while start < seq_len {
            let tile_len = (seq_len - start).min(QSA_TILE);
            let kv_len = start + tile_len;
            let n_pools_tile = (kv_len / kpool).max(1);
            let q_tile = contiguous(ctx, &q_rot.narrow(1, start, tile_len)?)?;
            let k_pref = contiguous(ctx, &k_rot.narrow(1, 0, kv_len)?)?;
            let v_pref = contiguous(ctx, &v.narrow(1, 0, kv_len)?)?;
            let iq_tile = contiguous(ctx, &iq_norm.narrow(0, start, tile_len)?)?;
            let d_pos_tile = kv_pos_dev.narrow(0, start, tile_len)?;
            let pooled_view = pooled_keys_ref.narrow(0, 0, n_pools_tile)?;
            let mut scores = ctx.alloc([tile_len, n_pools_tile], DType::F32)?;
            ggml_lightning_indexer(ctx, &iq_tile, &pooled_view, &d_pos_tile, &mut scores, kpool)?;
            let mut topk_ids = ctx.alloc([tile_len, n_pools_tile], DType::I32)?;
            qsa_argsort_descending_i32(ctx, &scores, &mut topk_ids)?;
            let mut mask = ctx.alloc([tile_len, kv_len], DType::F32)?;
            ggml_qsa_build_mask_from_topk(
                ctx, &topk_ids, &scores, &d_pos_tile, &mut mask, n_top_pool, kpool,
            )?;
            chunks.push(run_sdpa(&q_tile, &k_pref, &v_pref, false, Some(&mask))?);
            start += tile_len;
        }
        if chunks.len() == 1 {
            chunks.pop().expect("non-empty")
        } else {
            let refs: Vec<&Tensor> = chunks.iter().collect();
            cat(ctx, &refs, 1)?
        }
    };

    let mut flat = attn.view([1, seq_len, full.num_heads * full.head_dim])?;
    if let Some(ref g) = attn_gate {
        flat = sigmoid_mul(ctx, &flat, g)?;
    }
    let flat_2d = flat.view([seq_len, full.num_heads * full.head_dim])?;
    let out_2d = prefill_linear_proj_with_lora(
        ctx, Some(bank), &format!("{sa}.o_proj.weight"), &full.o_proj, &flat_2d, lora,
    )?;
    out_2d.view([1, seq_len, d])
}

#[allow(clippy::too_many_arguments)]
fn prefill_full_attn_cuda(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    layer_idx: usize,
    full: &FullAttentionLayer,
    x_2d: &Tensor,
    pos_dev: &Tensor,
    kv_pos_dev: &Tensor,
    positions_3d: Option<&[Vec<i64>; 3]>,
    start_pos: usize,
    mut kv_cache: Option<&mut DeviceKvCache>,
    shared_kv: &mut [Option<(Tensor, Tensor)>],
    record_shared_kv: bool,
    stage: Option<(usize, &mut Tensor, &mut Tensor)>,
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let seq_len = x_2d.dim(0)?;
    let d = model.config.hidden_size;
    let sa = format!("model.layers.{layer_idx}.self_attn");
    let q_out_dim = full.q_proj.out_features;
    let kv_dim = full.num_kv_heads * full.head_dim;
    let use_cuda_ggml = has_ggml_ops(ctx);

    let (q_raw, fused_kv_raw): (Tensor, Option<(Tensor, Tensor)>) = if use_cuda_ggml
        && full.shared_kv_source_layer.is_none()
        && !full.k_eq_v
        && let Some((qkv_u8, qkv_type, _)) =
            bank.get_ggml_matrix(&format!("{sa}.qkv_proj.weight"), q_out_dim + 2 * kv_dim, d)?
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 {
            to_dtype(ctx, x_2d, DType::Bf16)?
        } else {
            x_2d.clone()
        };
        let qkv_f32 = ggml_mmq(ctx, qkv_u8, qkv_type, &x_mmq, q_out_dim + 2 * kv_dim, d, None)?;
        let qkv = if x_2d.dtype() == DType::F32 {
            qkv_f32
        } else {
            to_dtype(ctx, &qkv_f32, x_2d.dtype())?
        };
        let (mut q_s, mut k_s, mut v_s) = if seq_len == 1 {
            (
                qkv.narrow(1, 0, q_out_dim)?,
                qkv.narrow(1, q_out_dim, kv_dim)?,
                qkv.narrow(1, q_out_dim + kv_dim, kv_dim)?,
            )
        } else {
            (
                contiguous(ctx, &qkv.narrow(1, 0, q_out_dim)?)?,
                contiguous(ctx, &qkv.narrow(1, q_out_dim, kv_dim)?)?,
                contiguous(ctx, &qkv.narrow(1, q_out_dim + kv_dim, kv_dim)?)?,
            )
        };
        if let Some(l) = lora {
            l.apply_delta(ctx, &format!("{sa}.q_proj.weight"), x_2d, &mut q_s)?;
            l.apply_delta(ctx, &format!("{sa}.k_proj.weight"), x_2d, &mut k_s)?;
            l.apply_delta(ctx, &format!("{sa}.v_proj.weight"), x_2d, &mut v_s)?;
        }
        (q_s, Some((k_s, v_s)))
    } else if use_cuda_ggml
        && full.shared_kv_source_layer.is_none()
        && let Some((qk_u8, qk_type, _)) =
            bank.get_ggml_matrix(&format!("{sa}.qk_proj.weight"), q_out_dim + kv_dim, d)?
        && (full.v_proj.is_some() || full.k_eq_v)
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 {
            to_dtype(ctx, x_2d, DType::Bf16)?
        } else {
            x_2d.clone()
        };
        let qk_f32 = ggml_mmq(ctx, qk_u8, qk_type, &x_mmq, q_out_dim + kv_dim, d, None)?;
        let qk = if x_2d.dtype() == DType::F32 {
            qk_f32
        } else {
            to_dtype(ctx, &qk_f32, x_2d.dtype())?
        };
        let (mut q_s, mut k_s) = if seq_len == 1 {
            (qk.narrow(1, 0, q_out_dim)?, qk.narrow(1, q_out_dim, kv_dim)?)
        } else {
            (
                contiguous(ctx, &qk.narrow(1, 0, q_out_dim)?)?,
                contiguous(ctx, &qk.narrow(1, q_out_dim, kv_dim)?)?,
            )
        };
        if let Some(l) = lora {
            l.apply_delta(ctx, &format!("{sa}.q_proj.weight"), x_2d, &mut q_s)?;
            l.apply_delta(ctx, &format!("{sa}.k_proj.weight"), x_2d, &mut k_s)?;
        }
        let v_s = if let Some(vp) = full.v_proj.as_ref().filter(|_| !full.k_eq_v) {
            prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.v_proj.weight"), vp, x_2d, lora)?
        } else {
            k_s.clone()
        };
        (q_s, Some((k_s, v_s)))
    } else {
        (
            prefill_linear_proj_with_lora(
                ctx, Some(bank), &format!("{sa}.q_proj.weight"), &full.q_proj, x_2d, lora,
            )?,
            None,
        )
    };
    let (mut q, attn_gate) = if full.output_gated {
        let qg = q_raw.view([seq_len, full.num_heads, full.head_dim * 2])?;
        let q_only = contiguous(ctx, &qg.narrow(2, 0, full.head_dim)?)?
            .view([1, seq_len, full.num_heads, full.head_dim])?;
        let gate = contiguous(ctx, &qg.narrow(2, full.head_dim, full.head_dim)?)?
            .view([1, seq_len, full.num_heads * full.head_dim])?;
        (q_only, Some(gate))
    } else {
        (q_raw.view([1, seq_len, full.num_heads, full.head_dim])?, None)
    };
    if let Some(ref qn) = full.q_norm {
        q = rms_norm_match_weight_dtype(ctx, qn, &q)?;
    }

    let rope_mode = rope_mode_for_model(&model.config);
    let rope_n_dims = if full.proportional_rope { full.head_dim } else { full.rotary_dim };
    let prop_freq_factors: Option<Tensor> = if use_cuda_ggml && full.proportional_rope {
        let half = full.head_dim / 2;
        if let Some(e) = bank.get("rope_freqs.weight") && e.tensor.dtype() == DType::F32 && e.tensor.numel() == half {
            Some(e.tensor.clone())
        } else {
            Some(ctx.from_host_f32(&build_proportional_rope_freqs_f32(full.head_dim, full.rotary_dim), [half])?)
        }
    } else { None };
    let mut rope_q_params = GgmlRopeParams::contiguous(
        rope_mode, full.head_dim, full.num_heads, seq_len, 1, rope_n_dims,
        model.config.max_position_embeddings, full.rope_theta as f32,
    );
    rope_q_params.sections = [model.config.mrope_section[0] as i32, model.config.mrope_section[1] as i32, model.config.mrope_section[2] as i32, 0];
    rope_q_params.inplace = true;

    let cpu_rope = if !use_cuda_ggml {
        let layout = if model.config.rope_is_neox { RopeLayout::SplitHalf } else { RopeLayout::Interleaved };
        Some(build_layer_rope_table_with_layout(
            ctx, seq_len, full.head_dim, full.rotary_dim, full.rope_theta, full.proportional_rope,
            model.config.mrope_layout, model.config.mrope_section, positions_3d, layout,
        )?)
    } else { None };

    let mut q_rot = contiguous(ctx, &q)?;
    if use_cuda_ggml {
        ggml_rope_mrope_in_place(ctx, &mut q_rot, pos_dev, prop_freq_factors.as_ref(), &rope_q_params)?;
    } else if let Some(ref rt) = cpu_rope {
        rt.apply_in_place(ctx, &mut q_rot, None)?;
    }
    if let Some(beta) = model.config.attention_temperature_beta {
        let pos_start = start_pos + stage.as_ref().map_or(0, |(s, _, _)| *s);
        apply_mistral_temp_scale_prefill(ctx, &mut q_rot, seq_len, pos_start, beta, model.config.attention_temperature_floor)?;
    }

    let (k_rot, v) = if let Some(src) = full.shared_kv_source_layer {
        shared_kv.get(src).and_then(Option::as_ref).cloned().ok_or_else(|| Error::Config(format!("missing shared KV from layer {src}")))?
    } else {
        let (k_raw, v_raw, v_aliases_k) = if let Some((k_s, v_s)) = fused_kv_raw {
            if full.k_eq_v { (k_s.clone(), k_s, true) } else { (k_s, v_s, full.v_proj.is_none()) }
        } else {
            let kp = full.k_proj.as_ref().ok_or_else(|| Error::Config(format!("layer {layer_idx} missing k_proj")))?;
            let k_s = prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.k_proj.weight"), kp, x_2d, lora)?;
            if let Some(vp) = full.v_proj.as_ref().filter(|_| !full.k_eq_v) {
                (k_s, prefill_linear_proj_with_lora(ctx, Some(bank), &format!("{sa}.v_proj.weight"), vp, x_2d, lora)?, false)
            } else {
                (k_s.clone(), k_s, true)
            }
        };
        let mut k = k_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;
        let mut v = v_raw.view([1, seq_len, full.num_kv_heads, full.head_dim])?;
        if let Some(ref vn) = full.v_norm {
            v = rms_norm_match_weight_dtype(ctx, vn, &v)?;
        } else if v_aliases_k {
            let mut v_copy = ctx.alloc_like(&v)?;
            copy_into(ctx, &v, &mut v_copy)?;
            v = v_copy;
        }
        if let Some(ref kn) = full.k_norm { k = rms_norm_match_weight_dtype(ctx, kn, &k)?; }
        let mut k_out = contiguous(ctx, &k)?;
        if use_cuda_ggml {
            let mut rope_k_params = GgmlRopeParams::contiguous(
                rope_mode, full.head_dim, full.num_kv_heads, seq_len, 1, rope_n_dims,
                model.config.max_position_embeddings, full.rope_theta as f32,
            );
            rope_k_params.sections = rope_q_params.sections;
            rope_k_params.inplace = true;
            ggml_rope_mrope_in_place(ctx, &mut k_out, pos_dev, prop_freq_factors.as_ref(), &rope_k_params)?;
        } else if let Some(ref rt) = cpu_rope {
            rt.apply_in_place(ctx, &mut k_out, None)?;
        }
        if let Some(ref mut kv) = kv_cache
            && let Some(slot_spec) = kv.plan().slot_for_layer(layer_idx).cloned()
        {
            let kv_dtype = kv.kv_dtype();
            let k_f32 = to_dtype(ctx, &k_out, DType::F32)?;
            let v_f32 = to_dtype(ctx, &v, DType::F32)?;
            let (k_cache, v_cache) = kv.layer_kv_mut(layer_idx)?;
            ggml_kv_scatter(
                ctx,
                &k_f32,
                &v_f32,
                kv_pos_dev,
                k_cache,
                v_cache,
                kv_dtype.ggml_type(),
                1,
                seq_len,
                full.num_kv_heads,
                full.head_dim,
                slot_spec.physical_capacity,
                slot_spec.sliding_window.is_some(),
            )?;
        }
        if record_shared_kv && layer_idx < shared_kv.len() {
            shared_kv[layer_idx] = Some((k_out.clone(), v.clone()));
        }
        (k_out, v)
    };

    // SDPA uses a bottom-right causal mask. Each query tile therefore
    // sees every earlier key and only the causal part of its own tile.
    // Stage in the original prefill dtype, never from the quantized decode KV.
    let (k_rot, v) = if let Some((start, keys, values)) = stage {
        if k_rot.dtype() != keys.dtype() || v.dtype() != values.dtype() {
            return Err(Error::Config("tiled KV prefill dtype mismatch".into()));
        }
        copy_into(ctx, &k_rot, &mut keys.narrow(1, start, seq_len)?)?;
        copy_into(ctx, &v, &mut values.narrow(1, start, seq_len)?)?;
        (keys.narrow(1, 0, start + seq_len)?, values.narrow(1, 0, start + seq_len)?)
    } else {
        (k_rot, v)
    };
    let swa_bias = if let Some(window) = full.sliding_window
        && seq_len > window
    {
        Some(build_sliding_window_bias(ctx, seq_len, window)?)
    } else {
        None
    };
    let mut spec = AttnSpec::new()
        .with_layer(layer_idx)
        .with_causal(true)
        .with_ulysses(UlyssesMode::Disabled);
    if let Some(ref bias) = swa_bias {
        spec = spec.with_row_bias(bias);
    }
    let attn = if ctx.engine().is_cuda() && q_rot.dtype() == DType::F32 {
        let q_bf16 = to_dtype(ctx, &q_rot, DType::Bf16)?;
        let k_bf16 = to_dtype(ctx, &k_rot, DType::Bf16)?;
        let v_bf16 = to_dtype(ctx, &v, DType::Bf16)?;
        let out_bf16 = full.attn.forward(ctx, &q_bf16, &k_bf16, &v_bf16, spec)?;
        to_dtype(ctx, &out_bf16, x_2d.dtype())?
    } else {
        full.attn.forward(ctx, &q_rot, &k_rot, &v, spec)?
    };
    let mut flat = attn.view([1, seq_len, full.num_heads * full.head_dim])?;
    if let Some(ref g) = attn_gate {
        flat = sigmoid_mul(ctx, &flat, g)?;
    }
    let flat_2d = flat.view([seq_len, full.num_heads * full.head_dim])?;
    let out_2d = prefill_linear_proj_with_lora(
        ctx, Some(bank), &format!("{sa}.o_proj.weight"), &full.o_proj, &flat_2d, lora,
    )?;
    out_2d.view([1, seq_len, d])
}

#[allow(clippy::too_many_arguments)]
fn prefill_gdn_cuda(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    gdn: &GatedDeltaNetLayer,
    x_norm: &Tensor,
    state_dst: Option<&mut Tensor>,
    conv_dst: Option<&mut Tensor>,
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let seq_len = x_norm.dim(1)?;
    let d = gdn.spec.hidden_size;
    let qkv_dim = gdn.spec.qkv_dim();
    let hv = gdn.spec.num_v_heads;
    let hk = gdn.spec.num_k_heads;
    let dv = gdn.spec.value_head_dim;
    let dk = gdn.spec.key_head_dim;
    let nc = gdn.spec.conv_kernel_size;

    // On CUDA with vendored ggml ops + matching shapes (`s_v in {16,32,64,128}`, `qkv_dim % 128 == 0`,
    // `dk == dv`), execute chunked Tensor Core MMA GDN prefill (`ggml_ssm_conv` + `gdn_decay_gate` +
    // `ggml_gdn_step`) with ZERO host round-trips!
    if has_ggml_ops(ctx)
        && dk == dv
        && matches!(dv, 16 | 32 | 64 | 128)
        && qkv_dim.is_multiple_of(128)
        && matches!(nc, 2 | 3 | 4 | 5 | 7 | 9 | 15)
    {
        let la = format!("{layer_prefix}.linear_attn");
        let x_2d = x_norm.view([seq_len, d])?;
        let val_dim = gdn.spec.value_dim();
        let x_mmq = if x_2d.dtype() == DType::Fp16 {
            to_dtype(ctx, &x_2d, DType::Bf16)?
        } else {
            x_2d.clone()
        };
        let (mut qkv, mut z, a, b) = if let Some((w_u8, w_type, _)) = bank.get_ggml_matrix(
            &format!("{la}.in_proj_qkvzab.weight"),
            qkv_dim + val_dim + 2 * hv,
            d,
        )? {
            let fused_f32 = ggml_mmq(ctx, w_u8, w_type, &x_mmq, qkv_dim + val_dim + 2 * hv, d, None)?;
            let slice_col = |off: usize, len: usize| -> Result<Tensor> {
                if seq_len == 1 {
                    fused_f32.narrow(1, off, len)
                } else {
                    contiguous(ctx, &fused_f32.narrow(1, off, len)?)
                }
            };
            (
                slice_col(0, qkv_dim)?,
                slice_col(qkv_dim, val_dim)?,
                slice_col(qkv_dim + val_dim, hv)?,
                slice_col(qkv_dim + val_dim + hv, hv)?,
            )
        } else {
            let (qkv, z) = if let Some((w_u8, w_type, _)) =
                bank.get_ggml_matrix(&format!("{la}.in_proj_qkvz.weight"), qkv_dim + val_dim, d)?
            {
                let qkvz_f32 = ggml_mmq(ctx, w_u8, w_type, &x_mmq, qkv_dim + val_dim, d, None)?;
                if seq_len == 1 {
                    (qkvz_f32.narrow(1, 0, qkv_dim)?, qkvz_f32.narrow(1, qkv_dim, val_dim)?)
                } else {
                    (
                        contiguous(ctx, &qkvz_f32.narrow(1, 0, qkv_dim)?)?,
                        contiguous(ctx, &qkvz_f32.narrow(1, qkv_dim, val_dim)?)?,
                    )
                }
            } else if let Some(w_plain) =
                bank.get_plain_matrix(&format!("{la}.in_proj_qkvz.weight"), qkv_dim + val_dim, d)?
            {
                let x_f32 = to_dtype(ctx, &x_2d, DType::F32)?;
                let w_f32 = to_dtype(ctx, w_plain, DType::F32)?;
                let qkvz_f32 = strassen::nn::bmm_nt_f32(ctx, &x_f32, &w_f32)?;
                if seq_len == 1 {
                    (qkvz_f32.narrow(1, 0, qkv_dim)?, qkvz_f32.narrow(1, qkv_dim, val_dim)?)
                } else {
                    (
                        contiguous(ctx, &qkvz_f32.narrow(1, 0, qkv_dim)?)?,
                        contiguous(ctx, &qkvz_f32.narrow(1, qkv_dim, val_dim)?)?,
                    )
                }
            } else {
                (
                    prefill_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{la}.in_proj_qkv.weight"),
                        &gdn.qkv_proj,
                        &x_2d,
                    )?,
                    prefill_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{la}.in_proj_z.weight"),
                        &gdn.z_proj,
                        &x_2d,
                    )?,
                )
            };
            let (a, b) = if let Some((w_u8, w_type, _)) =
                bank.get_ggml_matrix(&format!("{la}.in_proj_ab.weight"), 2 * hv, d)?
            {
                let ab_f32 = ggml_mmq(ctx, w_u8, w_type, &x_mmq, 2 * hv, d, None)?;
                if seq_len == 1 {
                    (ab_f32.narrow(1, 0, hv)?, ab_f32.narrow(1, hv, hv)?)
                } else {
                    (
                        contiguous(ctx, &ab_f32.narrow(1, 0, hv)?)?,
                        contiguous(ctx, &ab_f32.narrow(1, hv, hv)?)?,
                    )
                }
            } else if let Some(w_plain) =
                bank.get_plain_matrix(&format!("{la}.in_proj_ab.weight"), 2 * hv, d)?
            {
                let x_f32 = to_dtype(ctx, &x_2d, DType::F32)?;
                let w_f32 = to_dtype(ctx, w_plain, DType::F32)?;
                let ab_f32 = strassen::nn::bmm_nt_f32(ctx, &x_f32, &w_f32)?;
                if seq_len == 1 {
                    (ab_f32.narrow(1, 0, hv)?, ab_f32.narrow(1, hv, hv)?)
                } else {
                    (
                        contiguous(ctx, &ab_f32.narrow(1, 0, hv)?)?,
                        contiguous(ctx, &ab_f32.narrow(1, hv, hv)?)?,
                    )
                }
            } else {
                (
                    prefill_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{la}.in_proj_a.weight"),
                        &gdn.a_proj,
                        &x_2d,
                    )?,
                    prefill_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{la}.in_proj_b.weight"),
                        &gdn.b_proj,
                        &x_2d,
                    )?,
                )
            };
            (qkv, z, a, b)
        };
        if let Some(l) = lora {
            l.apply_delta(ctx, &format!("{la}.in_proj_qkv.weight"), &x_2d, &mut qkv)?;
            l.apply_delta(ctx, &format!("{la}.in_proj_z.weight"), &x_2d, &mut z)?;
        }

        let qkv_f32 = to_dtype(ctx, &qkv, DType::F32)?;
        let conv_w_f32 = to_dtype(ctx, gdn.conv1d_weight.as_tensor(), DType::F32)?;
        // Left-pad `nc - 1` causal halo columns (carried conv_state if continuing, else zeros).
        let hist = nc.saturating_sub(1);
        let qkv_ct = contiguous(ctx, &qkv_f32.transpose(0, 1)?)?.view([1, qkv_dim, seq_len])?;
        let halo = if let Some(ref c_state) = conv_dst {
            c_state.view([1, qkv_dim, hist])?
        } else {
            ctx.from_host_f32(&vec![0.0_f32; qkv_dim * hist], [1, qkv_dim, hist])?
        };
        let conv_in = cat(ctx, &[&halo, &qkv_ct], 2)?;
        if let Some(c_out) = conv_dst {
            let tail = contiguous(ctx, &conv_in.narrow(2, seq_len, hist)?)?.view([qkv_dim, hist])?;
            copy_into(ctx, &tail, c_out)?;
        }
        let mut conv_out = ctx.alloc([1, seq_len, qkv_dim], DType::F32)?;
        let conv_cfg = GgmlSsmConvConfig {
            nc,
            nr: qkv_dim,
            n_t: seq_len,
            n_s: 1,
            apply_silu: true,
        };
        ggml_ssm_conv(ctx, &conv_in, &conv_w_f32, None, &mut conv_out, &conv_cfg)?;

        let key_dim = gdn.spec.key_dim();
        let val_dim = gdn.spec.value_dim();
        let q_raw = contiguous(ctx, &conv_out.narrow(2, 0, key_dim)?)?.view([seq_len * hk, dk])?;
        let k_raw =
            contiguous(ctx, &conv_out.narrow(2, key_dim, key_dim)?)?.view([seq_len * hk, dk])?;
        let q_t = l2_normalize_rows_f32(ctx, &q_raw, 1e-6)?.view([1, seq_len, hk, dk])?;
        let k_t = l2_normalize_rows_f32(ctx, &k_raw, 1e-6)?.view([1, seq_len, hk, dk])?;
        let v_t = contiguous(ctx, &conv_out.narrow(2, 2 * key_dim, val_dim)?)?
            .view([1, seq_len, hv, dv])?;

        // Exact GPU-native GDN log-decay `g = -exp(A_log) * softplus(a + dt_bias)` + `beta = sigmoid(b)`!
        let a_f32 = to_dtype(ctx, &a, DType::F32)?;
        let b_f32 = to_dtype(ctx, &b, DType::F32)?;
        let mut g_t = ctx.alloc([1, seq_len, hv], DType::F32)?;
        let mut beta_t = ctx.alloc([1, seq_len, hv], DType::F32)?;
        gdn_decay_gate(
            ctx,
            &a_f32,
            gdn.a_log.as_tensor(),
            gdn.dt_bias.as_tensor(),
            Some(&b_f32),
            &mut g_t,
            Some(&mut beta_t),
        )?;

        let state_in = if let Some(ref s_cur) = state_dst {
            s_cur.view([1, hv, dk, dv])?
        } else {
            ctx.from_host_f32(&vec![0.0_f32; hv * dk * dv], [1, hv, dk, dv])?
        };
        let mut gdn_dst = ctx.alloc([1, seq_len, hv, dv], DType::F32)?;
        let mut state_out = ctx.alloc([1, hv, dk, dv], DType::F32)?;
        let gdn_cfg = GgmlGdnConfig::contiguous(dv, hv, hk, seq_len, 1);
        ggml_gdn_step(
            ctx,
            &q_t,
            &k_t,
            &v_t,
            &g_t,
            &beta_t,
            &state_in,
            &mut gdn_dst,
            &mut state_out,
            &gdn_cfg,
        )?;
        if let Some(s_out) = state_dst {
            copy_into(ctx, &state_out.view([hv, dk, dv])?, s_out)?;
        }

        // Exact per-head gated RMSNorm: `RMSNorm(o_h, gdn.norm_weight) * (sigmoid(z_h) or silu(z_h))`.
        let head_norm = RMSNorm {
            weight: Some(gdn.norm_weight.clone()),
            dim: dv,
            eps: gdn.spec.rms_norm_eps,
            zero_center: false,
        };
        let o_normed =
            rms_norm_f32(ctx, &head_norm, &gdn_dst.view([seq_len * hv, dv])?)?.view([seq_len, val_dim])?;
        let z_f32 = to_dtype(ctx, &z, DType::F32)?;
        let gated = if gdn.spec.use_sigmoid_output_gate {
            sigmoid_mul(ctx, &o_normed, &z_f32)?
        } else {
            let z_silu = silu(ctx, &z_f32)?;
            mul(ctx, &o_normed, &z_silu)?
        };
        let gated_cast = to_dtype(ctx, &gated, x_norm.dtype())?;
        let proj = prefill_linear_proj_with_lora(
            ctx,
            Some(bank),
            &format!("{la}.out_proj.weight"),
            &gdn.out_proj,
            &gated_cast,
            lora,
        )?;
        return proj.view([1, seq_len, d]);
    }

    gdn.forward_prefill_chunked(ctx, x_norm, 64)
}

const MOE_PREFILL_TILE: usize = 1024;

#[inline]
fn is_supported_ggml_topk_moe_experts(n_experts: usize) -> bool {
    matches!(n_experts, 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 288 | 384 | 512 | 576)
}

#[allow(clippy::too_many_arguments)]
fn add_shared_expert_prefill(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    x_2d: &Tensor,
    seq_len: usize,
    hidden: usize,
    combined: &mut Tensor,
) -> Result<()> {
    let Some(ref shared) = moe.shared_expert else { return Ok(()); };
    let sp = format!("{layer_prefix}.mlp.shared_expert");
    let gate = prefill_linear_proj(ctx, bank, &format!("{sp}.gate_proj.weight"), &shared.gate_proj, x_2d)?;
    let up = prefill_linear_proj(ctx, bank, &format!("{sp}.up_proj.weight"), &shared.up_proj, x_2d)?;
    let act = if shared.use_geglu { mul(ctx, &gelu_tanh(ctx, &gate)?, &up)? } else { swiglu_split(ctx, &gate, &up)? };
    let shared_out = prefill_linear_proj(ctx, bank, &format!("{sp}.down_proj.weight"), &shared.down_proj, &act)?;
    if let Some(ref sgate) = moe.shared_expert_gate {
        let sg_raw = prefill_linear_proj(ctx, bank, &format!("{layer_prefix}.mlp.shared_expert_gate.weight"), sgate, x_2d)?;
        let sg_w = unary(ctx, &to_dtype(ctx, &sg_raw, DType::F32)?, UnaryOp::Sigmoid)?;
        let sh_f32 = to_dtype(ctx, &shared_out, DType::F32)?;
        let mut gated_f32 = ctx.alloc([seq_len, hidden], DType::F32)?;
        moe_weighted_sum_f32(ctx, &sh_f32.view([seq_len, 1, hidden])?, &sg_w, &mut gated_f32, false)?;
        let gated_cast = if combined.dtype() == DType::F32 { gated_f32 } else { to_dtype(ctx, &gated_f32, combined.dtype())? };
        add_in_place(ctx, combined, &gated_cast)?;
    } else {
        add_in_place(ctx, combined, &shared_out)?;
    }
    Ok(())
}

/// Execute one GPU-only batched MoE prefill tile (`<= MOE_PREFILL_TILE` tokens) via
/// `ggml_topk_moe` -> `ggml_moe_mmq` (fused `gate+up+SwiGLU` when supported) -> `ggml_moe_mmq(down)`
/// -> `moe_weighted_sum_f32` + shared expert, with zero host readback and zero per-expert CPU loop.
#[allow(clippy::too_many_arguments)]
fn forward_moe_ggml_tile(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    x_2d: &Tensor,
    seq_len: usize,
    hidden: usize,
    inter: usize,
    (g_u8, g_type): (&Tensor, GgmlType),
    (u_u8, u_type): (&Tensor, GgmlType),
    (dn_u8, dn_type): (&Tensor, GgmlType),
) -> Result<Tensor> {
    let (n_experts, top_k) = (moe.experts.len(), moe.top_k);
    let x_mmq = if x_2d.dtype() == DType::Fp16 { to_dtype(ctx, x_2d, DType::Bf16)? } else { x_2d.clone() };
    let logits_f32 = if let Some((rw_u8, rw_type, _)) =
        bank.get_ggml_matrix(&format!("{layer_prefix}.mlp.gate.weight"), n_experts, hidden)?
    {
        ggml_mmq(ctx, rw_u8, rw_type, &x_mmq, n_experts, hidden, None)?
    } else {
        let x_f32 = if x_2d.dtype() == DType::F32 { x_2d.clone() } else { to_dtype(ctx, x_2d, DType::F32)? };
        let w_router = if moe.router_weight.dtype == DType::F32 {
            moe.router_weight.as_tensor().clone()
        } else {
            to_dtype(ctx, moe.router_weight.as_tensor(), DType::F32)?
        };
        strassen::nn::bmm_nt_f32(ctx, &x_f32, &w_router)?
    };

    let mut moe_weights = ctx.alloc([seq_len, top_k], DType::F32)?;
    let mut moe_ids = ctx.alloc([seq_len, n_experts], DType::I32)?;
    let tcfg = GgmlTopkMoeConfig::softmax_topk(seq_len, n_experts, top_k);
    ggml_topk_moe(ctx, &logits_f32, None, &mut moe_weights, &mut moe_ids, &tcfg)?;

    let act = if g_type == u_type && u_type.is_mmq_fusion_supported() && inter.is_multiple_of(128) {
        ggml_moe_mmq(
            ctx, u_u8, u_type, &x_mmq, &moe_ids, n_experts, inter, hidden, seq_len, top_k, 1,
            Some((g_u8, GgmlGluOp::Swiglu, 0.0)),
        )?
    } else {
        let gate = ggml_moe_mmq(ctx, g_u8, g_type, &x_mmq, &moe_ids, n_experts, inter, hidden, seq_len, top_k, 1, None)?;
        let up = ggml_moe_mmq(ctx, u_u8, u_type, &x_mmq, &moe_ids, n_experts, inter, hidden, seq_len, top_k, 1, None)?;
        swiglu_split(ctx, &gate.view([seq_len * top_k, inter])?, &up.view([seq_len * top_k, inter])?)?
            .view([seq_len, top_k, inter])?
    };

    let down_out = ggml_moe_mmq(ctx, dn_u8, dn_type, &act, &moe_ids, n_experts, hidden, inter, seq_len, top_k, top_k, None)?;
    let mut combined_f32 = ctx.alloc([seq_len, hidden], DType::F32)?;
    moe_weighted_sum_f32(ctx, &down_out, &moe_weights, &mut combined_f32, false)?;
    let mut combined = if x_2d.dtype() == DType::F32 { combined_f32 } else { to_dtype(ctx, &combined_f32, x_2d.dtype())? };
    add_shared_expert_prefill(ctx, Some(bank), layer_prefix, moe, x_2d, seq_len, hidden, &mut combined)?;
    Ok(combined)
}

fn forward_moe_dense_or_ggml(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    x: &Tensor,
    seq_len: usize,
    hidden: usize,
) -> Result<Tensor> {
    let x_2d = x.view([seq_len, hidden])?;
    let n_experts = moe.experts.len();
    let inter = moe.experts[0].gate_proj.out_features;
    let use_cuda_ggml = has_ggml_ops(ctx);
    let gate_stack = format!("{layer_prefix}.mlp.experts.gate_proj.weight");
    let up_stack = format!("{layer_prefix}.mlp.experts.up_proj.weight");
    let down_stack = format!("{layer_prefix}.mlp.experts.down_proj.weight");
    let stacked_ggml = if use_cuda_ggml
        && let Some(b) = bank
        && let (
            Some((g_u8, g_type, g_pl)),
            Some((u_u8, u_type, u_pl)),
            Some((dn_u8, dn_type, dn_pl)),
        ) = (
            b.get_ggml_moe_stack(&gate_stack, n_experts, inter, hidden)?,
            b.get_ggml_moe_stack(&up_stack, n_experts, inter, hidden)?,
            b.get_ggml_moe_stack(&down_stack, n_experts, hidden, inter)?,
        )
        && let (Some(g_moe), Some(u_moe), Some(dn_moe)) =
            (g_pl.moe_experts, u_pl.moe_experts, dn_pl.moe_experts)
    {
        Some((
            (g_u8, g_type, g_moe.expert_stride_bytes as usize),
            (u_u8, u_type, u_moe.expert_stride_bytes as usize),
            (dn_u8, dn_type, dn_moe.expert_stride_bytes as usize),
        ))
    } else {
        None
    };

    if let (Some(b), Some(((g_u8, g_type, _), (u_u8, u_type, _), (dn_u8, dn_type, _)))) =
        (bank, stacked_ggml)
        && is_supported_ggml_topk_moe_experts(n_experts)
    {
        if seq_len <= MOE_PREFILL_TILE {
            return forward_moe_ggml_tile(
                ctx, b, layer_prefix, moe, &x_2d, seq_len, hidden, inter,
                (g_u8, g_type), (u_u8, u_type), (dn_u8, dn_type),
            )?.view([1, seq_len, hidden]);
        }
        let out = ctx.alloc([seq_len, hidden], x.dtype())?;
        ctx.chunked(seq_len, MOE_PREFILL_TILE, |s, rows| {
            let x_tile = x_2d.narrow(0, rows.start, rows.len())?;
            let y_tile = forward_moe_ggml_tile(
                s, b, layer_prefix, moe, &x_tile, rows.len(), hidden, inter,
                (g_u8, g_type), (u_u8, u_type), (dn_u8, dn_type),
            )?;
            let mut dst_tile = out.narrow(0, rows.start, rows.len())?;
            copy_into(s, &y_tile, &mut dst_tile)
        })?;
        return out.view([1, seq_len, hidden]);
    }
    forward_moe_per_expert_fallback(
        ctx, bank, layer_prefix, moe, &x_2d, seq_len, hidden, inter, stacked_ggml,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn forward_moe_per_expert_fallback(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    x_2d: &Tensor,
    seq_len: usize,
    hidden: usize,
    inter: usize,
    stacked_ggml: Option<((&Tensor, GgmlType, usize), (&Tensor, GgmlType, usize), (&Tensor, GgmlType, usize))>,
) -> Result<Tensor> {
    let n_experts = moe.experts.len();
    let use_cuda_ggml = has_ggml_ops(ctx);
    let routing = if use_cuda_ggml
        && let Some(b) = bank
        && let Some((rw_u8, rw_type, _)) =
            b.get_ggml_matrix(&format!("{layer_prefix}.mlp.gate.weight"), n_experts, hidden)?
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 {
            to_dtype(ctx, x_2d, DType::Bf16)?
        } else {
            x_2d.clone()
        };
        let logits_f32 = ggml_mmq(ctx, rw_u8, rw_type, &x_mmq, n_experts, hidden, None)?;
        let logits_host = ctx.to_host_f32(&logits_f32)?;
        moe_routing_from_fp32_logits(&logits_host, seq_len, n_experts, moe.top_k)?
    } else {
        moe_route_topk(ctx, x_2d, &moe.router_weight, moe.top_k)?
    };
    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, x_2d, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, hidden], x_2d.dtype())?;

    let gate_stack = format!("{layer_prefix}.mlp.experts.gate_proj.weight");
    let up_stack = format!("{layer_prefix}.mlp.experts.up_proj.weight");
    let down_stack = format!("{layer_prefix}.mlp.experts.down_proj.weight");
    let stacked_plain = if stacked_ggml.is_none()
        && let Some(b) = bank
        && let (Some(g_t), Some(u_t), Some(dn_t)) = (
            b.get_plain_moe_stack(&gate_stack, n_experts, inter, hidden)?,
            b.get_plain_moe_stack(&up_stack, n_experts, inter, hidden)?,
            b.get_plain_moe_stack(&down_stack, n_experts, hidden, inter)?,
        )
    {
        Some((g_t, u_t, dn_t))
    } else {
        None
    };

    for e in routing.active_experts() {
        // Only the assigned rows of expert_outputs cross this boundary.
        // Release all expert-local projections before the next route.
        ctx.scope(|ctx| {
            let count = routing.counts[e];
            let offset = routing.offsets[e];
            let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
            let exp_out = if let Some((
                (g_u8, g_type, g_stride),
                (u_u8, u_type, u_stride),
                (dn_u8, dn_type, dn_stride),
            )) = stacked_ggml
            {
                let x_mmq = if slice_in.dtype() == DType::Fp16 {
                    to_dtype(ctx, &slice_in, DType::Bf16)?
                } else {
                    slice_in
                };
                let g_w = g_u8.narrow(0, e * g_stride, g_stride + GGML_MATRIX_ROW_PADDING)?;
                let u_w = u_u8.narrow(0, e * u_stride, u_stride + GGML_MATRIX_ROW_PADDING)?;
                let dn_w = dn_u8.narrow(0, e * dn_stride, dn_stride + GGML_MATRIX_ROW_PADDING)?;
                let gate = ggml_mmq(ctx, &g_w, g_type, &x_mmq, inter, hidden, None)?;
                let up = ggml_mmq(ctx, &u_w, u_type, &x_mmq, inter, hidden, None)?;
                let act = swiglu_split(ctx, &gate, &up)?;
                let out_f32 = ggml_mmq(ctx, &dn_w, dn_type, &act, hidden, inter, None)?;
                if x_2d.dtype() == DType::F32 {
                    out_f32
                } else {
                    to_dtype(ctx, &out_f32, x_2d.dtype())?
                }
            } else if let Some((g_stack, u_stack, dn_stack)) = stacked_plain {
                let x_f32 = to_dtype(ctx, &slice_in, DType::F32)?;
                let g_w = to_dtype(ctx, &g_stack.narrow(0, e, 1)?.view([inter, hidden])?, DType::F32)?;
                let u_w = to_dtype(ctx, &u_stack.narrow(0, e, 1)?.view([inter, hidden])?, DType::F32)?;
                let dn_w =
                    to_dtype(ctx, &dn_stack.narrow(0, e, 1)?.view([hidden, inter])?, DType::F32)?;
                let gate = strassen::nn::bmm_nt_f32(ctx, &x_f32, &g_w)?;
                let up = strassen::nn::bmm_nt_f32(ctx, &x_f32, &u_w)?;
                let act = swiglu_split(ctx, &gate, &up)?;
                let out_f32 = strassen::nn::bmm_nt_f32(ctx, &act, &dn_w)?;
                if x_2d.dtype() == DType::F32 {
                    out_f32
                } else {
                    to_dtype(ctx, &out_f32, x_2d.dtype())?
                }
            } else {
                let exp = &moe.experts[e];
                let ep = format!("{layer_prefix}.mlp.experts.{e}");
                let gate = prefill_linear_proj(
                    ctx,
                    bank,
                    &format!("{ep}.gate_proj.weight"),
                    &exp.gate_proj,
                    &slice_in,
                )?;
                let up = prefill_linear_proj(
                    ctx,
                    bank,
                    &format!("{ep}.up_proj.weight"),
                    &exp.up_proj,
                    &slice_in,
                )?;
                let act = swiglu_split(ctx, &gate, &up)?;
                prefill_linear_proj(
                    ctx,
                    bank,
                    &format!("{ep}.down_proj.weight"),
                    &exp.down_proj,
                    &act,
                )?
            };
            let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
            copy_into(ctx, &exp_out, &mut dst_slice)
        })?;
    }

    let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    add_shared_expert_prefill(ctx, bank, layer_prefix, moe, x_2d, seq_len, hidden, &mut combined)?;
    combined.view([1, seq_len, hidden])
}

/// Prefill MoE execution under [`MemoryRegime::StreamedExperts`]: executes Segment A (router +
/// explicit host ID readback), materializes active experts in chunks strictly bounded by the
/// GPU LRU slot pool capacity (safe even when `seq_len` activates more experts than fit at once!),
/// and executes Segment B (routed expert projections + weighted combine + resident shared expert).
#[allow(clippy::too_many_arguments)]
fn forward_moe_streamed_cuda_or_host(
    ctx: &StepCtx,
    bank: Option<&GgmlWeightBank>,
    layer_prefix: &str,
    layer_idx: usize,
    moe: &MoeMlpLayer,
    x: &Tensor,
    seq_len: usize,
    hidden: usize,
    rt: &mut StreamedExpertRuntime,
) -> Result<Tensor> {
    let x_2d = x.view([seq_len, hidden])?;
    let n_experts = moe.experts.len();
    let use_cuda_ggml = has_ggml_ops(ctx);
    let routing = if use_cuda_ggml
        && let Some(b) = bank
        && let Some((rw_u8, rw_type, _)) =
            b.get_ggml_matrix(&format!("{layer_prefix}.mlp.gate.weight"), n_experts, hidden)?
    {
        let x_mmq = if x_2d.dtype() == DType::Fp16 {
            to_dtype(ctx, &x_2d, DType::Bf16)?
        } else {
            x_2d.clone()
        };
        let logits_f32 = ggml_mmq(ctx, rw_u8, rw_type, &x_mmq, n_experts, hidden, None)?;
        let logits_host = ctx.to_host_f32(&logits_f32)?;
        moe_routing_from_fp32_logits(&logits_host, seq_len, n_experts, moe.top_k)?
    } else {
        moe_route_topk(ctx, &x_2d, &moe.router_weight, moe.top_k)?
    };
    let active_experts = routing.active_experts();
    rt.record_segment_boundary();

    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, &x_2d, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, hidden], x.dtype())?;
    let chunk_cap = rt.stats().max_slots_capacity.max(1);

    for chunk in active_experts.chunks(chunk_cap) {
        let slot_map = rt.materialize_layer_experts(ctx, layer_idx, chunk)?;
        for &e in chunk {
            let count = routing.counts[e];
            let offset = routing.offsets[e];
            let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
            let exp_f32 = rt.execute_materialized_slot(ctx, slot_map[&e], &slice_in)?;
            let exp_out = if x.dtype() == DType::F32 {
                exp_f32
            } else {
                to_dtype(ctx, &exp_f32, x.dtype())?
            };
            let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
            copy_into(ctx, &exp_out, &mut dst_slice)?;
        }
    }

    let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    if let Some(ref shared) = moe.shared_expert {
        let sp = format!("{layer_prefix}.mlp.shared_expert");
        let gate = prefill_linear_proj(
            ctx,
            bank,
            &format!("{sp}.gate_proj.weight"),
            &shared.gate_proj,
            &x_2d,
        )?;
        let up = prefill_linear_proj(
            ctx,
            bank,
            &format!("{sp}.up_proj.weight"),
            &shared.up_proj,
            &x_2d,
        )?;
        let act = if shared.use_geglu {
            let g = gelu_tanh(ctx, &gate)?;
            mul(ctx, &g, &up)?
        } else {
            swiglu_split(ctx, &gate, &up)?
        };
        let shared_out = prefill_linear_proj(
            ctx,
            bank,
            &format!("{sp}.down_proj.weight"),
            &shared.down_proj,
            &act,
        )?;
        if let Some(ref sgate) = moe.shared_expert_gate {
            let sg_raw = prefill_linear_proj(
                ctx,
                bank,
                &format!("{layer_prefix}.mlp.shared_expert_gate.weight"),
                sgate,
                &x_2d,
            )?;
            let sg_f32 = to_dtype(ctx, &sg_raw, DType::F32)?;
            let sg_w = unary(ctx, &sg_f32, UnaryOp::Sigmoid)?;
            let sh_f32 = to_dtype(ctx, &shared_out, DType::F32)?;
            let mut gated_f32 = ctx.alloc([seq_len, hidden], DType::F32)?;
            moe_weighted_sum_f32(
                ctx,
                &sh_f32.view([seq_len, 1, hidden])?,
                &sg_w,
                &mut gated_f32,
                false,
            )?;
            let gated_cast = if combined.dtype() == DType::F32 {
                gated_f32
            } else {
                to_dtype(ctx, &gated_f32, combined.dtype())?
            };
            add_in_place(ctx, &mut combined, &gated_cast)?;
        } else {
            add_in_place(ctx, &mut combined, &shared_out)?;
        }
    }
    rt.record_segment_boundary();
    combined.view([1, seq_len, hidden])
}

/// Graph-safe RMSNorm helper matching `norm.weight`'s dtype on CUDA (avoiding BF16/F16-weight vs
/// F32-input or F32-weight vs BF16-input mismatches on CUDA RMSNorm).
fn rms_norm_f32_into(ctx: &StepCtx, norm: &RMSNorm, x_f32: &Tensor, out_f32: &mut Tensor) -> Result<()> {
    let w_dt = norm.weight.as_ref().map_or(DType::F32, |w| w.dtype);
    if w_dt == DType::F32 && x_f32.dtype() == DType::F32 {
        return norm.forward_into(ctx, x_f32, out_f32);
    }
    let y = rms_norm_match_weight_dtype(ctx, norm, x_f32)?;
    let y_f32 = if y.dtype() == DType::F32 {
        y
    } else {
        to_dtype(ctx, &y, DType::F32)?
    };
    copy_into(ctx, &y_f32, out_f32)
}

/// Graph-safe RMSNorm helper returning an F32 tensor.
fn rms_norm_f32(ctx: &StepCtx, norm: &RMSNorm, x_f32: &Tensor) -> Result<Tensor> {
    let mut out = ctx.alloc_like(x_f32)?;
    rms_norm_f32_into(ctx, norm, x_f32, &mut out)?;
    Ok(out)
}

/// Fused `RMSNorm(x, w)` -> `block_q8_1` quantization (and optional FP32 `dst_norm` store when
/// `need_fp32_norm` is true). Replaces separate `rms_norm` + `ggml_quantize_q8_1` kernel launches
/// and global-memory round-trips on every quantized `mmvq` pre-norm (`cr-401` M2D).
#[allow(clippy::too_many_arguments)]
fn rms_norm_to_q8_1_fused_or_plain(
    ctx: &StepCtx,
    norm: &RMSNorm,
    x_f32: &Tensor,
    dst_q8_1: &mut Tensor,
    dst_norm: &mut Tensor,
    need_fp32_norm: bool,
    use_cuda_ggml: bool,
) -> Result<()> {
    if use_cuda_ggml {
        ggml_rms_norm_q8_1_into(
            ctx,
            x_f32,
            norm.weight.as_ref().map(|w| w.as_tensor()),
            norm.eps,
            norm.zero_center,
            dst_q8_1,
            if need_fp32_norm { Some(dst_norm) } else { None },
        )
    } else {
        rms_norm_f32_into(ctx, norm, x_f32, dst_norm)
    }
}

/// Opt-in per-stage microsecond breakdown of one eager CUDA decode step (`qwen-bench --profile`).
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct DecodeStageProfile {
    pub embed_kv_max_us: f64,
    pub rms_norm_q8_us: f64,
    pub qkv_mmvq_us: f64,
    pub qk_norm_rope_scatter_us: f64,
    pub fattn_vec_us: f64,
    pub o_proj_resid_us: f64,
    pub ffn_gate_up_swiglu_us: f64,
    pub ffn_down_resid_us: f64,
    pub lm_head_us: f64,
    pub argmax_us: f64,
    pub total_us: f64,
    pub fattn_parallel_blocks: i32,
    pub qkv_fused_layers: usize,
    pub total_layers: usize,
}

#[derive(Clone, Copy)]
struct FusedNextNorm<'a> {
    norm: &'a RMSNorm,
    need_fp32_norm: bool,
}

#[inline]
fn time_decode_stage<T>(
    ctx: &StepCtx,
    prof_slot: Option<&mut f64>,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(slot) = prof_slot {
        ctx.engine().sync_compute()?;
        let t0 = Instant::now();
        let out = f()?;
        ctx.engine().sync_compute()?;
        *slot += t0.elapsed().as_secs_f64() * 1e6;
        Ok(out)
    } else {
        f()
    }
}

fn layer_attn_needs_fp32_norm(
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    layer_idx: usize,
    use_cuda_ggml: bool,
    lora: Option<&LlmLoraSet>,
) -> Result<bool> {
    if !use_cuda_ggml {
        return Ok(true);
    }
    if let Some(l) = lora {
        for s in ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate"] {
            if l.has_target(&format!("blk.{layer_idx}.{s}")) {
                return Ok(true);
            }
        }
    }
    let d = model.config.hidden_size;
    let lp = format!("model.layers.{layer_idx}");
    match &model.layers[layer_idx].attention {
        DecoderAttention::Full(full) => {
            let sa = format!("{lp}.self_attn");
            let has_owned_kv = full.shared_kv_source_layer.is_none()
                && full.k_proj.is_some()
                && (full.v_proj.is_some() || full.k_eq_v);
            let q_out = full.q_proj.out_features;
            let kv_out = full.num_kv_heads * full.head_dim;
            if has_owned_kv
                && !full.k_eq_v
                && bank
                    .get_ggml_matrix(&format!("{sa}.qkv_proj.weight"), q_out + 2 * kv_out, d)?
                    .is_some()
            {
                return Ok(false);
            }
            if has_owned_kv
                && bank
                    .get_ggml_matrix(&format!("{sa}.qk_proj.weight"), q_out + kv_out, d)?
                    .is_some()
                && (full.k_eq_v
                    || full.v_proj.as_ref().is_some_and(|vp| {
                        bank.get_ggml_matrix(&format!("{sa}.v_proj.weight"), vp.out_features, d)
                            .ok()
                            .flatten()
                            .is_some()
                    }))
            {
                return Ok(false);
            }
            let q_ok = bank
                .get_ggml_matrix(&format!("{sa}.q_proj.weight"), q_out, d)?
                .is_some();
            let kv_ok = if has_owned_kv
                && let Some(kp) = &full.k_proj
            {
                bank.get_ggml_matrix(&format!("{sa}.k_proj.weight"), kp.out_features, d)?
                    .is_some()
                    && (full.k_eq_v
                        || full.v_proj.as_ref().is_some_and(|vp| {
                            bank.get_ggml_matrix(
                                &format!("{sa}.v_proj.weight"),
                                vp.out_features,
                                d,
                            )
                            .ok()
                            .flatten()
                            .is_some()
                        }))
            } else {
                true
            };
            Ok(!(q_ok && kv_ok))
        }
        DecoderAttention::Qsa(qsa) => {
            let sa = format!("{lp}.self_attn");
            let full = &qsa.full;
            let has_owned_kv = full.shared_kv_source_layer.is_none()
                && full.k_proj.is_some()
                && full.v_proj.is_some();
            let q_out = full.q_proj.out_features;
            let kv_out = full.num_kv_heads * full.head_dim;
            let idx_ok = bank
                .get_ggml_matrix(
                    &format!("{sa}.indexer_q_proj.weight"),
                    qsa.indexer_num_heads * qsa.indexer_dim,
                    d,
                )?
                .is_some()
                && bank
                    .get_ggml_matrix(&format!("{sa}.indexer_k_proj.weight"), qsa.indexer_dim, d)?
                    .is_some();
            let qkv_fused_ok = has_owned_kv
                && (bank
                    .get_ggml_matrix(&format!("{sa}.qkv_proj.weight"), q_out + 2 * kv_out, d)?
                    .is_some()
                    || (full.v_proj.as_ref().is_some_and(|vp| {
                        bank.get_ggml_matrix(&format!("{sa}.qk_proj.weight"), q_out + kv_out, d)
                            .ok()
                            .flatten()
                            .is_some()
                            && bank
                                .get_ggml_matrix(
                                    &format!("{sa}.v_proj.weight"),
                                    vp.out_features,
                                    d,
                                )
                                .ok()
                                .flatten()
                                .is_some()
                    })));
            if qkv_fused_ok {
                return Ok(!idx_ok);
            }
            let q_ok = bank
                .get_ggml_matrix(&format!("{sa}.q_proj.weight"), q_out, d)?
                .is_some();
            let kv_ok = if has_owned_kv
                && let (Some(kp), Some(vp)) = (&full.k_proj, &full.v_proj)
            {
                bank.get_ggml_matrix(&format!("{sa}.k_proj.weight"), kp.out_features, d)?
                    .is_some()
                    && bank
                        .get_ggml_matrix(&format!("{sa}.v_proj.weight"), vp.out_features, d)?
                        .is_some()
            } else {
                true
            };
            Ok(!(q_ok && idx_ok && kv_ok))
        }
        DecoderAttention::GatedDeltaNet(gdn) => {
            let la = format!("{lp}.linear_attn");
            let qkv_out = gdn.qkv_proj.out_features;
            let z_out = gdn.z_proj.out_features;
            let hv = gdn.a_proj.out_features;
            if bank
                .get_ggml_matrix(
                    &format!("{la}.in_proj_qkvzab.weight"),
                    qkv_out + z_out + 2 * hv,
                    d,
                )?
                .is_some()
            {
                return Ok(false);
            }
            let qkvz_ggml = bank
                .get_ggml_matrix(&format!("{la}.in_proj_qkvz.weight"), qkv_out + z_out, d)?
                .is_some()
                || (bank
                    .get_ggml_matrix(&format!("{la}.in_proj_qkv.weight"), qkv_out, d)?
                    .is_some()
                    && bank
                        .get_ggml_matrix(&format!("{la}.in_proj_z.weight"), z_out, d)?
                        .is_some());
            let ab_ggml = bank
                .get_ggml_matrix(&format!("{la}.in_proj_ab.weight"), 2 * hv, d)?
                .is_some()
                || (bank
                    .get_ggml_matrix(&format!("{la}.in_proj_a.weight"), hv, d)?
                    .is_some()
                    && bank
                        .get_ggml_matrix(&format!("{la}.in_proj_b.weight"), hv, d)?
                        .is_some());
            Ok(!(qkvz_ggml && ab_ggml))
        }
    }
}

fn layer_ffn_needs_fp32_norm(
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    layer_idx: usize,
    use_cuda_ggml: bool,
    lora: Option<&LlmLoraSet>,
) -> Result<bool> {
    if !use_cuda_ggml {
        return Ok(true);
    }
    if let Some(l) = lora
        && (l.has_target(&format!("blk.{layer_idx}.ffn_gate"))
            || l.has_target(&format!("blk.{layer_idx}.ffn_up")))
    {
        return Ok(true);
    }
    let d = model.config.hidden_size;
    let lp = format!("model.layers.{layer_idx}");
    match &model.layers[layer_idx].ffn {
        DecoderFfn::Dense(dense) => {
            let inter = dense.gate_proj.out_features;
            let g_ok = bank
                .get_ggml_matrix(&format!("{lp}.mlp.gate_proj.weight"), inter, d)?
                .is_some();
            let u_ok = bank
                .get_ggml_matrix(&format!("{lp}.mlp.up_proj.weight"), inter, d)?
                .is_some();
            Ok(!(g_ok && u_ok))
        }
        DecoderFfn::Moe(moe) => {
            let n_exp = moe.experts.len();
            let router_ggml = bank
                .get_ggml_matrix(&format!("{lp}.mlp.gate.weight"), n_exp, d)?
                .is_some();
            let shared_ok = if let Some(ref shared) = moe.shared_expert {
                let sp = format!("{lp}.mlp.shared_expert");
                let s_inter = shared.gate_proj.out_features;
                bank.get_ggml_matrix(&format!("{sp}.gate_proj.weight"), s_inter, d)?
                    .is_some()
                    && bank
                        .get_ggml_matrix(&format!("{sp}.up_proj.weight"), s_inter, d)?
                        .is_some()
            } else {
                true
            };
            let sgate_ok = if moe.shared_expert_gate.is_some() {
                bank.get_ggml_matrix(&format!("{lp}.mlp.shared_expert_gate.weight"), 1, d)?
                    .is_some()
            } else {
                true
            };
            Ok(!(router_ggml && shared_ok && sgate_ok))
        }
    }
}

/// Monolithic single-graph whole-token decode body (`M = 1..=8`, `cr-401` M2C/M2E):
/// executes the ENTIRE decode token (`ggml_set_kv_max` -> `ggml_get_rows` -> all `L` layers
/// [fused `add_rms_norm_q8_1` -> fused QKV/GDN/QSA -> in-place dynamic `d_pos` RoPE ->
/// `ggml_kv_scatter` -> `ggml_fattn_vec_graph` / `ggml_ssm_conv_state` + `gdn_decay_gate` +
/// `ggml_gdn_step` -> optional GPU PLE -> Dense or MoE FFN with `moe_weighted_sum_f32`] ->
/// `final_norm` -> `lm_head` -> multi-SM `argmax_f32`) inside **ONE unbroken `CUgraphExec`**
/// with **ZERO `ctx.no_graph` host thunks** and `cursor_start == cursor_end == 0`!
pub fn record_cuda_whole_token_decode_graph(
    ctx: &mut StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
) -> Result<()> {
    record_cuda_whole_token_decode_graph_with_lora(
        ctx, model, bank, kv_cache, bufs, model.lora.as_deref(),
    )
}

/// Variant of [`record_cuda_whole_token_decode_graph`] applying optional runtime [`LlmLoraSet`]
/// deltas inside the captured whole-token CUDA graph (bypassing fused GLU only on layers that
/// target `ffn_gate`/`ffn_up`, zero overhead when `lora` is `None` or empty).
pub fn record_cuda_whole_token_decode_graph_with_lora(
    ctx: &mut StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
    lora: Option<&LlmLoraSet>,
) -> Result<()> {
    record_cuda_whole_token_decode_graph_with_lora_inner(
        ctx, model, bank, kv_cache, bufs, None, None, lora,
    )
}

fn needs_incremental_prefill(_cfg: &QwenLmConfig, base_pos: usize) -> bool {
    base_pos != 0
}

fn validate_decode_layers(cfg: &QwenLmConfig, bank: &GgmlWeightBank, streamed: bool) -> Result<()> {
    for (i, attn) in cfg.layer_attention.iter().enumerate() {
        if let LayerAttentionKind::GatedDeltaNet {
            num_k_heads,
            num_v_heads,
            key_head_dim: dk,
            value_head_dim: dv,
            conv_kernel_size,
        } = *attn
        {
            let channels = 2 * num_k_heads * dk + num_v_heads * dv;
            if dk != dv
                || !matches!(dv, 16 | 32 | 64 | 128)
                || conv_kernel_size != 4
                || !channels.is_multiple_of(128)
            {
                return Err(Error::Unsupported(format!(
                    "GDN layer {i}: unsupported CUDA dk={dk}, dv={dv}, conv={conv_kernel_size}, channels={channels}"
                )));
            }
        }
    }
    if !streamed {
        let d = cfg.hidden_size;
        for (i, ffn) in cfg.layer_ffn.iter().enumerate() {
            if let LayerFfnKind::MoeSwiGlu {
                num_experts,
                expert_intermediate_size: h,
                ..
            } = *ffn
            {
                for (name, rows, cols) in [("gate", h, d), ("up", h, d), ("down", d, h)] {
                    let key = format!("model.layers.{i}.mlp.experts.{name}_proj.weight");
                    if bank.get_ggml_moe_stack(&key, num_experts, rows, cols)?.is_none() {
                        return Err(Error::Weights(format!("missing packed MoE stack {key}")));
                    }
                }
            }
        }
    }
    Ok(())
}

fn record_cuda_whole_token_decode_graph_inner(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
    streamed: Option<&mut StreamedExpertRuntime>,
    prof: Option<&mut DecodeStageProfile>,
) -> Result<()> {
    record_cuda_whole_token_decode_graph_with_lora_inner(
        ctx, model, bank, kv_cache, bufs, streamed, prof, model.lora.as_deref(),
    )
}

#[allow(clippy::too_many_arguments)]
fn record_cuda_whole_token_decode_graph_with_lora_inner(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
    mut streamed: Option<&mut StreamedExpertRuntime>,
    mut prof: Option<&mut DecodeStageProfile>,
    lora: Option<&LlmLoraSet>,
) -> Result<()> {
    let lora = lora.filter(|l| !l.is_empty());
    let m = bufs.batch_m;
    let d = model.config.hidden_size;
    let has_hc = model.config.has_hyper_connections();
    let eps = model.config.rms_norm_eps;
    let add_one = model.config.zero_centered_rmsnorm;
    let use_cuda_ggml = has_ggml_ops(ctx);
    if use_cuda_ggml {
        validate_decode_layers(&model.config, bank, streamed.is_some())?;
    }
    let lm_has_lora = lora.is_some_and(|l| l.has_target("lm_head.weight"));
    let lm_is_ggml = if !use_cuda_ggml {
        false
    } else if let Some(ref lm_head) = model.lm_head {
        bank.get_ggml_matrix("lm_head.weight", lm_head.out_features, lm_head.in_features)?
            .is_some()
    } else {
        bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
            .is_some()
    };

    // 1 + 2. Refresh device `KV_max[]` / causal mask + embedding gather (`ggml_get_rows`) into `d_hidden`
    //        (and broadcast `hc` times into `d_res_hc` for Qwen4Exp Hyper-Connections).
    ctx.scope(|s| {
        time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.embed_kv_max_us), || {
            kv_cache.refresh_kv_max_from_seq_len(s, &bufs.d_seq_len, m)?;
            // The NextN embedding is the learned projection of two normalized inputs.
            if bank.projected_nextn {
                return Ok(());
            }
            if use_cuda_ggml {
                if let Some((emb_u8, emb_type, _)) =
                    bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
                {
                    ggml_get_rows(s, emb_u8, emb_type, &bufs.d_token_ids, &mut bufs.d_hidden, d)?;
                } else if let Some(emb_type) = GgmlType::from_dtype(model.embed_tokens.dtype) {
                    ggml_get_rows(
                        s,
                        model.embed_tokens.as_tensor(),
                        emb_type,
                        &bufs.d_token_ids,
                        &mut bufs.d_hidden,
                        d,
                    )?;
                }
            }
            if model.config.scale_embeddings {
                scale_in_place(s, &mut bufs.d_hidden, (d as f32).sqrt())?;
            }
            if has_hc {
                let res_hc = bufs
                    .d_res_hc
                    .as_mut()
                    .ok_or_else(|| Error::Config("HC decode missing d_res_hc".into()))?;
                let init = hc_init_streams(
                    s,
                    &bufs.d_hidden.view([1, m, d])?,
                    model.config.hyper_connection_count,
                )?;
                copy_into(s, &init, res_hc)?;
            }
            Ok(())
        })
    })?;

    let rope_mode = rope_mode_for_model(&model.config);
    let gemma4_ple_inputs: Option<Tensor> = if let Some(ref gple) = model.gemma4_ple {
        let total = gple.num_layers * gple.d_ple;
        let mut tok_2d = ctx.alloc([m, total], DType::F32)?;
        if use_cuda_ggml {
            if let Some((u8_t, ty, _)) = bank.get_ggml_matrix("model.embed_tokens_per_layer.weight", gple.vocab_size, total)? {
                ggml_get_rows(ctx, u8_t, ty, &bufs.d_token_ids, &mut tok_2d, total)?;
            } else if let Some(ty) = GgmlType::from_dtype(gple.embed_tokens_per_layer.dtype) {
                ggml_get_rows(ctx, gple.embed_tokens_per_layer.as_tensor(), ty, &bufs.d_token_ids, &mut tok_2d, total)?;
            }
            ggml_quantize_q8_1_into(ctx, &bufs.d_hidden, &mut bufs.d_act_q8_1)?;
        } else {
            let ids_u32: Vec<u32> = ctx.to_host_bytes(&bufs.d_token_ids)?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]).max(0) as u32).collect();
            copy_into(ctx, &to_dtype(ctx, &embedding_lookup(ctx, &gple.embed_tokens_per_layer, &ids_u32)?, DType::F32)?, &mut tok_2d)?;
        }
        let mut proj_2d = ctx.alloc([m, total], DType::F32)?;
        decode_linear_proj_into(ctx, Some(bank), "model.per_layer_model_projection.weight", &gple.per_layer_model_projection, &bufs.d_hidden, &bufs.d_act_q8_1, &mut proj_2d, None)?;
        Some(gple.combine_per_layer_inputs(ctx, tok_2d, proj_2d, m)?)
    } else { None };
    let mut gdn_idx = 0usize;
    let mut qsa_idx = 0usize;
    let mut input_norm_done = false;

    // 3. Full transformer layer stack — 100% monolithic, ZERO `ctx.no_graph` escapes!
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let lp = format!("model.layers.{layer_idx}");

        // 3a. Optional GPU-native Qwen4Exp PLE injection runs BEFORE `hc_attn` ONLY on `ple.layer_idx`
        //     (`qwen4exp.cpp:513`), supporting both resident GPU PLE and `HostPle` fixed-VA staged rows!
        if let (Some(ple_cfg), Some(ple_proj)) = (&model.config.ple, &layer.ple_proj)
            && (bank.has_host_ple() || model.ple_table.is_some())
            && bufs.d_ple_hash_rows.is_some()
        {
            ctx.scope(|s| {
                decode_ple_hc_graph_layer(
                    s,
                    model,
                    bank,
                    &lp,
                    ple_cfg,
                    ple_proj,
                    bufs,
                    use_cuda_ggml,
                )
            })?;
        }

        // 3b. Pre-attention HC mix (`hc_attn`) OR standard RMSNorm (`input_layernorm`) + attention.
        let ffn_need_fp32_norm = streamed.is_some()
            || layer_ffn_needs_fp32_norm(model, bank, layer_idx, use_cuda_ggml, lora)?;
        let fused_post_attn = if !has_hc && use_cuda_ggml && layer.post_attn_out_norm.is_none() {
            Some(FusedNextNorm {
                norm: &layer.post_attention_layernorm,
                need_fp32_norm: ffn_need_fp32_norm,
            })
        } else {
            None
        };

        ctx.scope(|s| {
            let attn_hc_inject: Option<Tensor> = if has_hc {
                let hc_attn = layer.hc_attn.as_ref().ok_or_else(|| {
                    Error::Config(format!("HC layer {layer_idx} missing hc_attn"))
                })?;
                time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                    decode_hc_mix_into(
                        s,
                        bank,
                        &format!("{lp}.hc_attn"),
                        hc_attn,
                        bufs,
                        eps,
                        add_one,
                        use_cuda_ggml,
                    )
                })
                .map(Some)?
            } else {
                if !input_norm_done {
                    let attn_need_fp32_norm =
                        layer_attn_needs_fp32_norm(model, bank, layer_idx, use_cuda_ggml, lora)?;
                    time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                        rms_norm_to_q8_1_fused_or_plain(
                            s,
                            &layer.input_layernorm,
                            &bufs.d_hidden,
                            &mut bufs.d_act_q8_1,
                            &mut bufs.d_norm,
                            attn_need_fp32_norm,
                            use_cuda_ggml,
                        )
                    })?;
                }
                None
            };

            match &layer.attention {
                DecoderAttention::Full(full) => {
                    decode_full_attn_graph_layer(
                        s,
                        model,
                        bank,
                        kv_cache,
                        bufs,
                        layer_idx,
                        full,
                        None,
                        layer.post_attn_out_norm.as_ref(),
                        fused_post_attn,
                        attn_hc_inject.as_ref(),
                        rope_mode,
                        prof.as_deref_mut(),
                        lora,
                    )?;
                }
                DecoderAttention::Qsa(qsa) => {
                    decode_full_attn_graph_layer(
                        s,
                        model,
                        bank,
                        kv_cache,
                        bufs,
                        layer_idx,
                        &qsa.full,
                        Some((qsa, qsa_idx)),
                        layer.post_attn_out_norm.as_ref(),
                        fused_post_attn,
                        attn_hc_inject.as_ref(),
                        rope_mode,
                        prof.as_deref_mut(),
                        lora,
                    )?;
                    qsa_idx += 1;
                }
                DecoderAttention::GatedDeltaNet(gdn) => {
                    decode_gdn_graph_layer(
                        s,
                        bank,
                        &lp,
                        gdn,
                        layer.post_attn_out_norm.as_ref(),
                        fused_post_attn,
                        attn_hc_inject.as_ref(),
                        bufs,
                        gdn_idx,
                        prof.as_deref_mut(),
                        lora,
                    )?;
                    gdn_idx += 1;
                }
            }
            Ok(())
        })?;

        // Next norm fused with FFN residual add (either next layer's `input_layernorm` or `final_norm`).
        let (next_norm, next_need_fp32) = if layer_idx + 1 < model.layers.len() {
            (
                &model.layers[layer_idx + 1].input_layernorm,
                layer_attn_needs_fp32_norm(model, bank, layer_idx + 1, use_cuda_ggml, lora)?,
            )
        } else {
            (&model.final_norm, !lm_is_ggml || model.config.mtp.is_some() || lm_has_lora)
        };
        let layer_scalar = layer.layer_scalar.or_else(|| bank.layer_scalar(layer_idx));
        let has_gemma4_ple_on_layer = model.gemma4_ple.is_some()
            && gemma4_ple_inputs.is_some()
            && layer.gemma4_ple.is_some();
        let next_layer_has_ple = layer_idx + 1 < model.layers.len()
            && model.layers[layer_idx + 1].ple_proj.is_some();
        let fused_post_ffn = if !has_hc
            && !next_layer_has_ple
            && use_cuda_ggml
            && layer.post_ffn_out_norm.is_none()
            && !has_gemma4_ple_on_layer
            && layer_scalar.is_none_or(|s| s == 1.0)
        {
            Some(FusedNextNorm {
                norm: next_norm,
                need_fp32_norm: next_need_fp32,
            })
        } else {
            None
        };

        // Post-attention / pre-FFN HC mix (`hc_ffn`) OR RMSNorm -> Dense or MoE FFN!
        let mut did_fuse_next = false;
        ctx.scope(|s| {
            let ffn_hc_inject: Option<Tensor> = if has_hc {
                let hc_ffn = layer.hc_ffn.as_ref().ok_or_else(|| {
                    Error::Config(format!("HC layer {layer_idx} missing hc_ffn"))
                })?;
                time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                    decode_hc_mix_into(
                        s,
                        bank,
                        &format!("{lp}.hc_ffn"),
                        hc_ffn,
                        bufs,
                        eps,
                        add_one,
                        use_cuda_ggml,
                    )
                })
                .map(Some)?
            } else {
                None
            };
            if !has_hc && fused_post_attn.is_none() {
                time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                    rms_norm_to_q8_1_fused_or_plain(
                        s,
                        &layer.post_attention_layernorm,
                        &bufs.d_hidden,
                        &mut bufs.d_act_q8_1,
                        &mut bufs.d_norm,
                        ffn_need_fp32_norm,
                        use_cuda_ggml,
                    )
                })?;
            }

            match &layer.ffn {
                DecoderFfn::Dense(dense) => {
                    let inter = dense.gate_proj.out_features;
                    let gate_key = format!("{lp}.mlp.gate_proj.weight");
                    let up_key = format!("{lp}.mlp.up_proj.weight");
                    let down_key = format!("{lp}.mlp.down_proj.weight");
                    let mut act = s.alloc([m, inter], DType::F32)?;
                    let has_glu_lora = lora.is_some_and(|l| {
                        l.has_target(&gate_key) || l.has_target(&up_key)
                    });
                    time_decode_stage(
                        s,
                        prof.as_deref_mut().map(|p| &mut p.ffn_gate_up_swiglu_us),
                        || {
                            if !has_glu_lora
                                && use_cuda_ggml
                                && dense.gate_proj.bias.is_none()
                                && dense.up_proj.bias.is_none()
                                && let Some((gate_u8, gate_type, _)) =
                                    bank.get_ggml_matrix(&gate_key, inter, d)?
                                && let Some((up_u8, up_type, _)) =
                                    bank.get_ggml_matrix(&up_key, inter, d)?
                                && gate_type == up_type
                            {
                                let glu_op = if dense.use_geglu {
                                    GgmlGluOp::Geglu
                                } else {
                                    GgmlGluOp::Swiglu
                                };
                                strassen::nn::ggml_mmvq_glu_rows_into(
                                    s, up_u8, gate_u8, up_type, &bufs.d_act_q8_1,
                                    &mut act, inter, d, m, glu_op,
                                )?;
                            } else {
                                let mut gate = s.alloc([m, inter], DType::F32)?;
                                let mut up = s.alloc([m, inter], DType::F32)?;
                                decode_linear_proj_into_with_lora(
                                    s,
                                    Some(bank),
                                    &gate_key,
                                    &dense.gate_proj,
                                    &bufs.d_norm,
                                    &bufs.d_act_q8_1,
                                    &mut gate,
                                    None,
                                    lora,
                                )?;
                                decode_linear_proj_into_with_lora(
                                    s,
                                    Some(bank),
                                    &up_key,
                                    &dense.up_proj,
                                    &bufs.d_norm,
                                    &bufs.d_act_q8_1,
                                    &mut up,
                                    None,
                                    lora,
                                )?;
                                let glu = if dense.use_geglu {
                                    let g = gelu_tanh(s, &gate)?;
                                    mul(s, &g, &up)?
                                } else {
                                    swiglu_split(s, &gate, &up)?
                                };
                                copy_into(s, &glu, &mut act)?;
                            }
                            Ok(())
                        },
                    )?;
                    let mut down_out = s.alloc([m, d], DType::F32)?;
                    time_decode_stage(
                        s,
                        prof.as_deref_mut().map(|p| &mut p.ffn_down_resid_us),
                        || {
                            if use_cuda_ggml {
                                ggml_quantize_q8_1_into(s, &act, &mut bufs.d_act_q8_1)?;
                            }
                            decode_linear_proj_into_with_lora(
                                s,
                                Some(bank),
                                &down_key,
                                &dense.down_proj,
                                &act,
                                &bufs.d_act_q8_1,
                                &mut down_out,
                                None,
                                lora,
                            )
                        },
                    )?;
                    if let Some(inject) = ffn_hc_inject.as_ref() {
                        let res_hc = bufs
                            .d_res_hc
                            .as_mut()
                            .ok_or_else(|| Error::Config("HC FFN missing d_res_hc".into()))?;
                        time_decode_stage(
                            s,
                            prof.as_deref_mut().map(|p| &mut p.ffn_down_resid_us),
                            || ggml_hc_post_add_into(s, &down_out, None, inject, 2.0_f32, res_hc),
                        )?;
                    } else if let Some(fnext) = fused_post_ffn {
                        time_decode_stage(
                            s,
                            prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us),
                            || {
                                ggml_add_rms_norm_q8_1_into(
                                    s,
                                    &mut bufs.d_hidden,
                                    &down_out,
                                    fnext.norm.weight.as_ref().map(|w| w.as_tensor()),
                                    fnext.norm.eps,
                                    fnext.norm.zero_center,
                                    &mut bufs.d_act_q8_1,
                                    if fnext.need_fp32_norm {
                                        Some(&mut bufs.d_norm)
                                    } else {
                                        None
                                    },
                                )
                            },
                        )?;
                        did_fuse_next = true;
                    } else {
                        time_decode_stage(
                            s,
                            prof.as_deref_mut().map(|p| &mut p.ffn_down_resid_us),
                            || {
                                if let Some(ref pn) = layer.post_ffn_out_norm {
                                    let normed = rms_norm_f32(s, pn, &down_out)?;
                                    add_in_place(s, &mut bufs.d_hidden, &normed)
                                } else {
                                    add_in_place(s, &mut bufs.d_hidden, &down_out)
                                }
                            },
                        )?;
                    }
                }
                DecoderFfn::Moe(moe) => {
                    if let Some(rt) = streamed.as_deref_mut() {
                        did_fuse_next = decode_moe_streamed_cuda_layer(
                            s,
                            bank,
                            &lp,
                            layer_idx,
                            moe,
                            layer.post_ffn_out_norm.as_ref(),
                            fused_post_ffn,
                            ffn_hc_inject.as_ref(),
                            bufs,
                            rt,
                            prof.as_deref_mut(),
                        )?;
                    } else {
                        did_fuse_next = decode_moe_graph_layer(
                            s,
                            bank,
                            &lp,
                            moe,
                            layer.post_ffn_out_norm.as_ref(),
                            fused_post_ffn,
                            ffn_hc_inject.as_ref(),
                            bufs,
                            prof.as_deref_mut(),
                        )?;
                    }
                }
            }
            Ok(())
        })?;
        if let (Some(gple), Some(all_ple), Some(lple)) = (&model.gemma4_ple, &gemma4_ple_inputs, &layer.gemma4_ple) {
            ctx.scope(|s| {
                let ple_l = gple.slice_layer(s, all_ple, layer_idx)?;
                let ple_l = if ple_l.dtype() == DType::F32 { ple_l } else { to_dtype(s, &ple_l, DType::F32)? };
                if use_cuda_ggml { ggml_quantize_q8_1_into(s, &bufs.d_hidden, &mut bufs.d_act_q8_1)?; }
                let mut gate = s.alloc([m, gple.d_ple], DType::F32)?;
                decode_linear_proj_into(s, Some(bank), &format!("{lp}.per_layer_input_gate.weight"), &lple.inp_gate, &bufs.d_hidden, &bufs.d_act_q8_1, &mut gate, None)?;
                let gated = mul(s, &gelu_tanh(s, &gate)?, &ple_l)?;
                if use_cuda_ggml { ggml_quantize_q8_1_into(s, &gated, &mut bufs.d_act_q8_1)?; }
                let mut proj = s.alloc([m, d], DType::F32)?;
                decode_linear_proj_into(s, Some(bank), &format!("{lp}.per_layer_projection.weight"), &lple.proj, &gated, &bufs.d_act_q8_1, &mut proj, None)?;
                add_in_place(s, &mut bufs.d_hidden, &rms_norm_f32(s, &lple.post_norm, &proj)?)
            })?;
        }
        if let Some(scalar) = layer_scalar && scalar != 1.0 {
            scale_in_place(ctx, &mut bufs.d_hidden, scalar)?;
        }
        input_norm_done = did_fuse_next;
    }

    // 4. Final output HC head (`output_hc_{norm,down,up}`, leaving `d_res_hc` untouched for MTP carry!)
    //    OR final RMSNorm (skipped if already fused with last layer's FFN residual add!) + `lm_head`
    //    `mmvq` -> `d_logits`, followed by multi-SM device-side greedy `argmax_f32_into` (`d_argmax_id`).
    ctx.scope(|s| {
        if has_hc {
            let ohc = model.output_hc.as_ref().ok_or_else(|| {
                Error::Config("HC decode missing output_hc head".into())
            })?;
            time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                decode_hc_head_mix_into(
                    s,
                    bank,
                    "model.output_hc",
                    ohc,
                    bufs,
                    eps,
                    add_one,
                    use_cuda_ggml,
                )
            })?;
        } else if !input_norm_done {
            time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                rms_norm_to_q8_1_fused_or_plain(
                    s,
                    &model.final_norm,
                    &bufs.d_hidden,
                    &mut bufs.d_act_q8_1,
                    &mut bufs.d_norm,
                    !lm_is_ggml || model.config.mtp.is_some() || lm_has_lora,
                    use_cuda_ggml,
                )
            })?;
        }
        time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.lm_head_us), || {
            if let Some(ref lm_head) = model.lm_head {
                decode_linear_proj_into_with_lora(
                    s,
                    Some(bank),
                    "lm_head.weight",
                    lm_head,
                    &bufs.d_norm,
                    &bufs.d_act_q8_1,
                    &mut bufs.d_logits,
                    None,
                    lora,
                )
            } else if use_cuda_ggml
                && let Some((emb_u8, emb_type, _)) =
                    bank.get_ggml_matrix("model.embed_tokens.weight", model.config.vocab_size, d)?
            {
                ggml_mmvq_into(
                    s,
                    emb_u8,
                    emb_type,
                    &bufs.d_act_q8_1,
                    &mut bufs.d_logits,
                    model.config.vocab_size,
                    d,
                    m,
                    None,
                )?;
                if let Some(l) = lora {
                    l.apply_delta(s, "lm_head.weight", &bufs.d_norm, &mut bufs.d_logits)?;
                }
                Ok(())
            } else {
                let emb_f32 = to_dtype(s, model.embed_tokens.as_tensor(), DType::F32)?;
                let logits = strassen::nn::bmm_nt_f32(s, &bufs.d_norm, &emb_f32)?;
                copy_into(s, &logits, &mut bufs.d_logits)?;
                if let Some(l) = lora {
                    l.apply_delta(s, "lm_head.weight", &bufs.d_norm, &mut bufs.d_logits)?;
                }
                Ok(())
            }
        })?;
        if let Some(softcap) = model.config.final_logit_softcapping {
            apply_logit_softcapping(s, &mut bufs.d_logits, softcap, bufs.d_neg_one.as_ref())?;
        }
        time_decode_stage(s, prof.map(|p| &mut p.argmax_us), || {
            for row in 0..m {
                let logits = bufs.d_logits.narrow(0, row, 1)?;
                let mut winner = bufs.d_argmax_id.narrow(0, row, 1)?;
                s.scope(|inner| argmax_f32_into(inner, &logits, &mut winner))?;
            }
            Ok(())
        })?;
        Ok(())
    })?;
    if let Some(rt) = streamed {
        rt.record_tail_segment();
    }
    Ok(())
}

/// Whole-token CUDA-graph Hyper-Connection pre-block mixer (`qwen4exp.cpp:360-427`):
/// writes mixed `[m, d]` into `bufs.d_norm` + `bufs.d_act_q8_1`, returns `raw_inject [m, hc]` F32.
#[allow(clippy::too_many_arguments)]
fn decode_hc_mix_into(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    hc_prefix: &str,
    hc_block: &HcBlock,
    bufs: &mut DecodeGraphBuffers,
    eps: f32,
    add_one: bool,
    use_cuda_ggml: bool,
) -> Result<Tensor> {
    let m = bufs.batch_m;
    let res_hc = bufs
        .d_res_hc
        .as_ref()
        .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing d_res_hc")))?
        .clone();
    let hc = res_hc.dim(1)?;
    let d = res_hc.dim(2)?;
    let hc_dim = hc * d;
    let hc_lr = hc_block.up.in_features;
    let inv_hc = 1.0_f32 / (hc as f32);

    let mut hc_norm = bufs
        .d_hc_norm
        .as_ref()
        .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing d_hc_norm")))?
        .clone();
    let mut hc_q8 = bufs
        .d_hc_act_q8_1
        .as_ref()
        .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing d_hc_act_q8_1")))?
        .clone();
    let norm_w = bank
        .get(&format!("{hc_prefix}.norm.weight"))
        .map(|e| &e.tensor)
        .unwrap_or_else(|| hc_block.norm.as_tensor());
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &res_hc,
        Some(norm_w),
        eps,
        add_one,
        if use_cuda_ggml { Some(&mut hc_q8) } else { None },
        Some(&mut hc_norm),
    )?;
    let xn_2d = hc_norm.view([m, hc_dim])?;

    let di_key = format!("{hc_prefix}.down_inject.weight");
    let (lo, inject) = if use_cuda_ggml
        && let Some((di_u8, di_ty, _)) = bank.get_ggml_matrix(&di_key, hc_lr + hc, hc_dim)?
    {
        let mut lo_inj = ctx.alloc([m, hc_lr + hc], DType::F32)?;
        ggml_mmvq_into(ctx, di_u8, di_ty, &hc_q8, &mut lo_inj, hc_lr + hc, hc_dim, m, None)?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else if let Some(di_plain) = bank.get_plain_matrix(&di_key, hc_lr + hc, hc_dim)? {
        let mut lo_inj = strassen::nn::bmm_nt_f32(ctx, &xn_2d, &to_dtype(ctx, di_plain, DType::F32)?)?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else if let Some(ref di_lin) = hc_block.down_inject {
        let mut lo_inj = ctx.alloc([m, hc_lr + hc], DType::F32)?;
        decode_linear_proj_into(ctx, Some(bank), &di_key, di_lin, &xn_2d, &hc_q8, &mut lo_inj, None)?;
        scale_in_place(ctx, &mut lo_inj, inv_hc)?;
        let lo = contiguous(ctx, &lo_inj.narrow(1, 0, hc_lr)?)?;
        let inj = contiguous(ctx, &lo_inj.narrow(1, hc_lr, hc)?)?;
        (lo, inj)
    } else {
        let down_lin = hc_block
            .down
            .as_ref()
            .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing down projection")))?;
        let inj_lin = hc_block
            .inject
            .as_ref()
            .ok_or_else(|| Error::Config(format!("{hc_prefix}: missing inject projection")))?;
        let mut lo = ctx.alloc([m, hc_lr], DType::F32)?;
        decode_linear_proj_into(
            ctx, Some(bank), &format!("{hc_prefix}.down.weight"), down_lin, &xn_2d, &hc_q8, &mut lo, None,
        )?;
        scale_in_place(ctx, &mut lo, inv_hc)?;
        let mut inj = ctx.alloc([m, hc], DType::F32)?;
        decode_linear_proj_into(
            ctx, Some(bank), &format!("{hc_prefix}.inject.weight"), inj_lin, &xn_2d, &hc_q8, &mut inj, None,
        )?;
        scale_in_place(ctx, &mut inj, inv_hc)?;
        (lo, inj)
    };

    let lo_silu = silu(ctx, &lo)?;
    if use_cuda_ggml {
        ggml_quantize_q8_1_into(ctx, &lo_silu, &mut bufs.d_act_q8_1)?;
    }
    let mut gate = ctx.alloc([m, hc_dim], DType::F32)?;
    decode_linear_proj_into(
        ctx,
        Some(bank),
        &format!("{hc_prefix}.up.weight"),
        &hc_block.up,
        &lo_silu,
        &bufs.d_act_q8_1,
        &mut gate,
        None,
    )?;
    ggml_hc_pre_gated_into(ctx, &hc_norm, &gate.view([m, hc, d])?, inv_hc, &mut bufs.d_norm)?;
    if use_cuda_ggml {
        ggml_quantize_q8_1_into(ctx, &bufs.d_norm, &mut bufs.d_act_q8_1)?;
    }
    Ok(inject)
}

/// Whole-token CUDA-graph output Hyper-Connection head (`output_hc_{norm,down,up}`, no `inject`):
/// leaves `bufs.d_res_hc` untouched for MTP carry and writes `[m, d]` into `bufs.d_norm` + `d_act_q8_1`.
#[allow(clippy::too_many_arguments)]
fn decode_hc_head_mix_into(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    head_prefix: &str,
    head: &HcHead,
    bufs: &mut DecodeGraphBuffers,
    eps: f32,
    add_one: bool,
    use_cuda_ggml: bool,
) -> Result<()> {
    let m = bufs.batch_m;
    let res_hc = bufs
        .d_res_hc
        .as_ref()
        .ok_or_else(|| Error::Config(format!("{head_prefix}: missing d_res_hc")))?
        .clone();
    let hc = res_hc.dim(1)?;
    let d = res_hc.dim(2)?;
    let hc_dim = hc * d;
    let hc_lr = head.down.out_features;
    let inv_hc = 1.0_f32 / (hc as f32);

    let mut hc_norm = bufs
        .d_hc_norm
        .as_ref()
        .ok_or_else(|| Error::Config(format!("{head_prefix}: missing d_hc_norm")))?
        .clone();
    let mut hc_q8 = bufs
        .d_hc_act_q8_1
        .as_ref()
        .ok_or_else(|| Error::Config(format!("{head_prefix}: missing d_hc_act_q8_1")))?
        .clone();
    let norm_w = bank
        .get(&format!("{head_prefix}.norm.weight"))
        .map(|e| &e.tensor)
        .unwrap_or_else(|| head.norm.as_tensor());
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &res_hc,
        Some(norm_w),
        eps,
        add_one,
        if use_cuda_ggml { Some(&mut hc_q8) } else { None },
        Some(&mut hc_norm),
    )?;
    let xn_2d = hc_norm.view([m, hc_dim])?;
    let mut lo = ctx.alloc([m, hc_lr], DType::F32)?;
    decode_linear_proj_into(
        ctx,
        Some(bank),
        &format!("{head_prefix}.down.weight"),
        &head.down,
        &xn_2d,
        &hc_q8,
        &mut lo,
        None,
    )?;
    scale_in_place(ctx, &mut lo, inv_hc)?;
    let lo_silu = silu(ctx, &lo)?;
    if use_cuda_ggml {
        ggml_quantize_q8_1_into(ctx, &lo_silu, &mut bufs.d_act_q8_1)?;
    }
    let mut gate = ctx.alloc([m, hc_dim], DType::F32)?;
    decode_linear_proj_into(
        ctx,
        Some(bank),
        &format!("{head_prefix}.up.weight"),
        &head.up,
        &lo_silu,
        &bufs.d_act_q8_1,
        &mut gate,
        None,
    )?;
    ggml_hc_pre_gated_into(ctx, &hc_norm, &gate.view([m, hc, d])?, inv_hc, &mut bufs.d_norm)?;
    if use_cuda_ggml {
        ggml_quantize_q8_1_into(ctx, &bufs.d_norm, &mut bufs.d_act_q8_1)?;
    }
    Ok(())
}

/// Whole-token CUDA-graph faithful Qwen4Exp PLE layer (`qwen4exp.cpp:1540-1647`), executing
/// BEFORE `hc_attn` on `ple.layer_idx` with zero `no_graph` escapes!
#[allow(clippy::too_many_arguments)]
fn decode_ple_hc_graph_layer(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    ple_cfg: &crate::config::PleConfig,
    ple_proj: &PleLayerProjection,
    bufs: &mut DecodeGraphBuffers,
    use_cuda_ggml: bool,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = model.config.hidden_size;
    let has_hc = model.config.has_hyper_connections();
    let hc = model.config.hyper_connection_count.max(1);
    let hc_dim = hc * d;
    let n_heads = ple_cfg.num_heads.max(1);
    let d_head = ple_cfg.embd_dim;
    let concat_dim = n_heads * d_head;
    let eps = model.config.rms_norm_eps;
    let add_one = model.config.zero_centered_rmsnorm;

    // 1. Gather concatenated head embeddings `[m, n_heads * d_head]` F32.
    let emb = if bank.has_host_ple() {
        let staged = bufs
            .d_ple_staged_rows
            .as_ref()
            .ok_or_else(|| Error::Config("HostPle decode missing d_ple_staged_rows".into()))?;
        staged.view([m, concat_dim])?
    } else {
        let res_wt = model
            .ple_table
            .as_ref()
            .ok_or_else(|| Error::Config("resident PLE decode missing model.ple_table".into()))?;
        let hash_rows = bufs
            .d_ple_hash_rows
            .as_ref()
            .ok_or_else(|| Error::Config("PLE decode missing d_ple_hash_rows".into()))?;
        let mut out = if use_cuda_ggml
            && let Some((tbl_u8, gt, _)) =
                bank.get_ggml_matrix("model.ple_embed.weight", ple_cfg.table_rows, d_head)?
        {
            let mut g = ctx.alloc([m * n_heads, d_head], DType::F32)?;
            ggml_get_rows(ctx, tbl_u8, gt, &hash_rows.view([m * n_heads])?, &mut g, d_head)?;
            g.view([m, concat_dim])?
        } else if use_cuda_ggml && let Some(gt) = GgmlType::from_dtype(res_wt.dtype) {
            let mut g = ctx.alloc([m * n_heads, d_head], DType::F32)?;
            ggml_get_rows(ctx, res_wt.as_tensor(), gt, &hash_rows.view([m * n_heads])?, &mut g, d_head)?;
            g.view([m, concat_dim])?
        } else if ctx.is_capturing() {
            // CPU mock graph-capture forbids `to_host_bytes`; keep deterministic zero buffer.
            ctx.alloc([m, concat_dim], DType::F32)?
        } else {
            let raw = ctx.to_host_bytes(hash_rows)?;
            let ids: Vec<u32> = raw
                .chunks_exact(4)
                .take(m * n_heads)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                .collect();
            to_dtype(ctx, &embedding_lookup(ctx, res_wt, &ids)?, DType::F32)?
                .view([m, concat_dim])?
        };
        let scale = bank.ple_scale() * model.ple_scale;
        if (scale - 1.0_f32).abs() > 1e-7 {
            scale_in_place(ctx, &mut out, scale)?;
        }
        out
    };

    // 2. Project key `[m, hc*d]` & value `[m, d]`.
    if use_cuda_ggml {
        ggml_quantize_q8_1_into(ctx, &emb, &mut bufs.d_act_q8_1)?;
    }
    let mut key_raw = ctx.alloc([m, hc_dim], DType::F32)?;
    decode_linear_proj_into(
        ctx,
        Some(bank),
        &format!("{layer_prefix}.ple.key.weight"),
        &ple_proj.key_proj,
        &emb,
        &bufs.d_act_q8_1,
        &mut key_raw,
        None,
    )?;
    let mut value = ctx.alloc([m, d], DType::F32)?;
    decode_linear_proj_into(
        ctx,
        Some(bank),
        &format!("{layer_prefix}.ple.value.weight"),
        &ple_proj.value_proj,
        &emb,
        &bufs.d_act_q8_1,
        &mut value,
        None,
    )?;

    // 3. Grouped RMSNorm on key & query (`d_res_hc` or `d_hidden`), signed-sqrt dot gate,
    //    grouped RMSNorm on gated, dilated causal Conv1d + SiLU, residual update.
    let mut key_norm = ctx.alloc([m, hc, d], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &key_raw.view([m, hc, d])?,
        Some(ple_proj.norm_key.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut key_norm),
    )?;
    let x_cur = if has_hc {
        bufs.d_res_hc
            .as_ref()
            .ok_or_else(|| Error::Config("HC PLE missing d_res_hc".into()))?
            .clone()
    } else {
        bufs.d_hidden.view([m, 1, d])?
    };
    let mut query_norm = ctx.alloc([m, hc, d], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &x_cur,
        Some(ple_proj.norm_query.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut query_norm),
    )?;
    let mut gated = ctx.alloc([m, hc, d], DType::F32)?;
    ple_gate_value_f32(ctx, &key_norm, &query_norm, &value, &mut gated)?;
    let mut normed = ctx.alloc([m, hc, d], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &gated,
        Some(ple_proj.norm_conv.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut normed),
    )?;
    let conv_w_f32 = to_dtype(ctx, ple_proj.conv_weight.as_tensor(), DType::F32)?;
    let mut conv_out = ctx.alloc([m, hc_dim], DType::F32)?;
    if let Some(ref mut hist_ref) = bufs.d_ple_conv_history {
        let mut next_hist = ctx.alloc_like(hist_ref)?;
        dilated_causal_conv1d_silu_f32(
            ctx,
            &normed.view([m, hc_dim])?,
            &conv_w_f32,
            Some(hist_ref),
            &mut conv_out,
            Some(&mut next_hist),
            ple_cfg.conv_kernel_size,
            ple_cfg.ngram_size.max(1),
        )?;
        copy_into(ctx, &next_hist, hist_ref)?;
    } else {
        dilated_causal_conv1d_silu_f32(
            ctx,
            &normed.view([m, hc_dim])?,
            &conv_w_f32,
            None,
            &mut conv_out,
            None,
            ple_cfg.conv_kernel_size,
            ple_cfg.ngram_size.max(1),
        )?;
    }
    add_in_place(ctx, &mut gated, &conv_out.view([m, hc, d])?)?;
    if has_hc {
        let res_hc = bufs
            .d_res_hc
            .as_mut()
            .ok_or_else(|| Error::Config("HC PLE missing d_res_hc".into()))?;
        add_in_place(ctx, res_hc, &gated)
    } else {
        add_in_place(ctx, &mut bufs.d_hidden, &gated.view([m, d])?)
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_full_attn_graph_layer(
    ctx: &StepCtx,
    model: &QwenLmModel,
    bank: &GgmlWeightBank,
    kv_cache: &mut DeviceKvCache,
    bufs: &mut DecodeGraphBuffers,
    layer_idx: usize,
    full: &FullAttentionLayer,
    qsa_opt: Option<(&QsaAttentionLayer, usize)>,
    post_attn_out_norm: Option<&RMSNorm>,
    fused_post_attn: Option<FusedNextNorm<'_>>,
    hc_post_inject: Option<&Tensor>,
    rope_mode: GgmlRopeMode,
    mut prof: Option<&mut DecodeStageProfile>,
    lora: Option<&LlmLoraSet>,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = model.config.hidden_size;
    let sa = format!("model.layers.{layer_idx}.self_attn");
    let has_owned_kv = full.shared_kv_source_layer.is_none()
        && full.k_proj.is_some()
        && (full.v_proj.is_some() || full.k_eq_v);
    let use_cuda_ggml = has_ggml_ops(ctx);

    // ONE unbroken `ctx.scope`: QKV (fused when available) -> Q/K norm + in-place dynamic `d_pos`
    // RoPE -> GPU `ggml_kv_scatter` -> optional GPU `ggml_qsa_sparse_mask` -> `ggml_fattn_vec_graph`
    // -> optional output gate -> O-proj `mmvq` -> fused `add_rms_norm_q8_1` (or residual add)!
    ctx.scope(|s| {
        if use_cuda_ggml && let Some((_, i)) = qsa_opt
            && (i >= bufs.d_qsa_key_caches.len() || i >= bufs.d_qsa_pooled_keys.len()
                || bufs.d_qsa_mask_f16.is_none())
        {
            return Err(Error::Config("missing QSA indexer or sparse mask".into()));
        }
        let mut use_qsa_mask = false;
        if let Some((qsa, qsa_idx)) = qsa_opt
            && qsa_idx < bufs.d_qsa_key_caches.len()
            && qsa_idx < bufs.d_qsa_pooled_keys.len()
        {
            let idx_dim = qsa.indexer_dim;
            let n_idx_h = qsa.indexer_num_heads;
            let kpool = qsa.pool_size.max(1);
            let n_top_pool = qsa.top_k_blocks.max(1);
            let n_pools = bufs.d_qsa_pooled_keys[qsa_idx].dim(0)?;
            let idx_rotary_dim = qsa.full.rotary_dim.min(idx_dim) & !1;
            let eps = model.config.rms_norm_eps;
            let add_one = model.config.zero_centered_rmsnorm;

            let mut iq = s.alloc([m, n_idx_h * idx_dim], DType::F32)?;
            let mut ik = s.alloc([m, idx_dim], DType::F32)?;
            decode_linear_proj_into(
                s,
                Some(bank),
                &format!("{sa}.indexer_q_proj.weight"),
                &qsa.indexer_q_proj,
                &bufs.d_norm,
                &bufs.d_act_q8_1,
                &mut iq,
                None,
            )?;
            decode_linear_proj_into(
                s,
                Some(bank),
                &format!("{sa}.indexer_k_proj.weight"),
                &qsa.indexer_k_proj,
                &bufs.d_norm,
                &bufs.d_act_q8_1,
                &mut ik,
                None,
            )?;

            let new_pool_scratch = bufs
                .d_qsa_new_pool_scratch
                .as_ref()
                .ok_or_else(|| Error::Config("missing d_qsa_new_pool_scratch".into()))?
                .clone();
            let mut new_pool_scratch_v = if new_pool_scratch.dim(1)? == idx_dim {
                new_pool_scratch
            } else {
                contiguous(s, &new_pool_scratch.narrow(1, 0, idx_dim)?)?
            };
            let mut new_pool_ids = bufs
                .d_qsa_new_pool_ids
                .as_ref()
                .ok_or_else(|| Error::Config("missing d_qsa_new_pool_ids".into()))?
                .clone();
            let mut new_pool_pos4 = bufs
                .d_qsa_new_pool_pos4
                .as_ref()
                .ok_or_else(|| Error::Config("missing d_qsa_new_pool_pos4".into()))?
                .clone();
            ggml_qsa_scatter_and_pool_norm(
                s,
                &ik,
                &bufs.d_kv_pos,
                qsa.indexer_k_norm.weight.as_ref().map(|w| w.as_tensor()),
                eps,
                add_one,
                &mut bufs.d_qsa_key_caches[qsa_idx],
                &mut new_pool_scratch_v,
                &mut new_pool_ids,
                &mut new_pool_pos4,
                kpool,
            )?;
            if use_cuda_ggml {
                apply_qsa_rope_in_place(
                    s,
                    &mut new_pool_scratch_v.view([m, 1, idx_dim])?,
                    &new_pool_pos4,
                    None,
                    &model.config,
                    idx_dim,
                    1,
                    idx_rotary_dim,
                    qsa.full.rope_theta,
                )?;
            }
            ggml_qsa_scatter_pooled(
                s,
                &new_pool_scratch_v,
                &new_pool_ids,
                &mut bufs.d_qsa_pooled_keys[qsa_idx],
            )?;

            let mut iq_norm = rms_norm_f32(
                s,
                &qsa.indexer_q_norm,
                &iq.view([1, m, n_idx_h, idx_dim])?,
            )?
            .view([m, n_idx_h, idx_dim])?;
            if use_cuda_ggml {
                apply_qsa_rope_in_place(
                    s,
                    &mut iq_norm,
                    &bufs.d_pos,
                    None,
                    &model.config,
                    idx_dim,
                    n_idx_h,
                    idx_rotary_dim,
                    qsa.full.rope_theta,
                )?;
            }
            let scores_buf = bufs
                .d_qsa_scores
                .as_ref()
                .ok_or_else(|| Error::Config("missing d_qsa_scores".into()))?
                .clone();
            let mut scores = if scores_buf.dim(1)? == n_pools {
                scores_buf
            } else {
                s.alloc([m, n_pools], DType::F32)?
            };
            let topk_buf = bufs
                .d_qsa_topk_ids
                .as_ref()
                .ok_or_else(|| Error::Config("missing d_qsa_topk_ids".into()))?
                .clone();
            let mut topk_ids = if topk_buf.dim(1)? == n_pools {
                topk_buf
            } else {
                s.alloc([m, n_pools], DType::I32)?
            };
            ggml_lightning_indexer(
                s,
                &iq_norm,
                &bufs.d_qsa_pooled_keys[qsa_idx],
                &bufs.d_kv_pos,
                &mut scores,
                kpool,
            )?;
            qsa_argsort_descending_i32(s, &scores, &mut topk_ids)?;
            if let Some(ref mut mask_f16) = bufs.d_qsa_mask_f16 {
                ggml_qsa_build_mask_from_topk(
                    s,
                    &topk_ids,
                    &scores,
                    &bufs.d_kv_pos,
                    mask_f16,
                    n_top_pool,
                    kpool,
                )?;
                use_qsa_mask = true;
            }
        }

        let q_out_dim = full.q_proj.out_features;
        let kv_dim = full.num_kv_heads * full.head_dim;
        let (q_raw, owned_kv_raw) = time_decode_stage(
            s,
            prof.as_deref_mut().map(|p| &mut p.qkv_mmvq_us),
            || {
                if use_cuda_ggml
                    && has_owned_kv
                    && !full.k_eq_v
                    && let Some((qkv_u8, qkv_type, _)) = bank.get_ggml_matrix(
                        &format!("{sa}.qkv_proj.weight"),
                        q_out_dim + 2 * kv_dim,
                        d,
                    )?
                {
                    // Single fused QKV `mmvq` launch: 100% SM occupancy + reads `d_act_q8_1` ONCE!
                    let mut qkv_raw = s.alloc([m, q_out_dim + 2 * kv_dim], DType::F32)?;
                    ggml_mmvq_into(
                        s,
                        qkv_u8,
                        qkv_type,
                        &bufs.d_act_q8_1,
                        &mut qkv_raw,
                        q_out_dim + 2 * kv_dim,
                        d,
                        m,
                        None,
                    )?;
                    let (mut q_s, mut k_s, mut v_s) = if m == 1 {
                        (
                            qkv_raw.narrow(1, 0, q_out_dim)?,
                            qkv_raw.narrow(1, q_out_dim, kv_dim)?,
                            qkv_raw.narrow(1, q_out_dim + kv_dim, kv_dim)?,
                        )
                    } else {
                        (
                            contiguous(s, &qkv_raw.narrow(1, 0, q_out_dim)?)?,
                            contiguous(s, &qkv_raw.narrow(1, q_out_dim, kv_dim)?)?,
                            contiguous(s, &qkv_raw.narrow(1, q_out_dim + kv_dim, kv_dim)?)?,
                        )
                    };
                    if let Some(l) = lora {
                        l.apply_delta(s, &format!("{sa}.q_proj.weight"), &bufs.d_norm, &mut q_s)?;
                        l.apply_delta(s, &format!("{sa}.k_proj.weight"), &bufs.d_norm, &mut k_s)?;
                        l.apply_delta(s, &format!("{sa}.v_proj.weight"), &bufs.d_norm, &mut v_s)?;
                    }
                    Ok((q_s, Some((k_s, v_s))))
                } else if use_cuda_ggml
                    && has_owned_kv
                    && let Some((qk_u8, qk_type, _)) = bank.get_ggml_matrix(
                        &format!("{sa}.qk_proj.weight"),
                        q_out_dim + kv_dim,
                        d,
                    )?
                    && (full.v_proj.is_some() || full.k_eq_v)
                {
                    // Mixed-precision Q4_K_M fusion (`q`+`k` fused `mmvq`, separate `v` `mmvq` e.g. Q6_K)
                    // or Gemma-4 `k_eq_v` (reuses pre-norm `k` as `v`).
                    let mut qk_raw = s.alloc([m, q_out_dim + kv_dim], DType::F32)?;
                    ggml_mmvq_into(
                        s,
                        qk_u8,
                        qk_type,
                        &bufs.d_act_q8_1,
                        &mut qk_raw,
                        q_out_dim + kv_dim,
                        d,
                        m,
                        None,
                    )?;
                    let (mut q_s, mut k_s) = if m == 1 {
                        (
                            qk_raw.narrow(1, 0, q_out_dim)?,
                            qk_raw.narrow(1, q_out_dim, kv_dim)?,
                        )
                    } else {
                        (
                            contiguous(s, &qk_raw.narrow(1, 0, q_out_dim)?)?,
                            contiguous(s, &qk_raw.narrow(1, q_out_dim, kv_dim)?)?,
                        )
                    };
                    if let Some(l) = lora {
                        l.apply_delta(s, &format!("{sa}.q_proj.weight"), &bufs.d_norm, &mut q_s)?;
                        l.apply_delta(s, &format!("{sa}.k_proj.weight"), &bufs.d_norm, &mut k_s)?;
                    }
                    let v_s = if let Some(vp) = full.v_proj.as_ref().filter(|_| !full.k_eq_v) {
                        decode_linear_proj_with_lora(
                            s,
                            Some(bank),
                            &format!("{sa}.v_proj.weight"),
                            vp,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            None,
                            lora,
                        )?
                    } else {
                        k_s.clone()
                    };
                    Ok((q_s, Some((k_s, v_s))))
                } else {
                    let mut q_buf = s.alloc([m, q_out_dim], DType::F32)?;
                    decode_linear_proj_into_with_lora(
                        s,
                        Some(bank),
                        &format!("{sa}.q_proj.weight"),
                        &full.q_proj,
                        &bufs.d_norm,
                        &bufs.d_act_q8_1,
                        &mut q_buf,
                        None,
                        lora,
                    )?;
                    let kv_opt = if has_owned_kv
                        && let Some(kp) = &full.k_proj
                    {
                        let mut k_buf = s.alloc([m, kv_dim], DType::F32)?;
                        decode_linear_proj_into_with_lora(
                            s,
                            Some(bank),
                            &format!("{sa}.k_proj.weight"),
                            kp,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            &mut k_buf,
                            None,
                            lora,
                        )?;
                        let v_buf = if let Some(vp) = full.v_proj.as_ref().filter(|_| !full.k_eq_v) {
                            let mut vb = s.alloc([m, kv_dim], DType::F32)?;
                            decode_linear_proj_into_with_lora(
                                s,
                                Some(bank),
                                &format!("{sa}.v_proj.weight"),
                                vp,
                                &bufs.d_norm,
                                &bufs.d_act_q8_1,
                                &mut vb,
                                None,
                                lora,
                            )?;
                            vb
                        } else {
                            k_buf.clone()
                        };
                        Some((k_buf, v_buf))
                    } else {
                        None
                    };
                    Ok((q_buf, kv_opt))
                }
            },
        )?;

        let (q_rope, q_fattn, attn_gate) = time_decode_stage(
            s,
            prof.as_deref_mut().map(|p| &mut p.qk_norm_rope_scatter_us),
            || {
                let (q_4d, attn_gate) = if full.output_gated {
                    let qg = q_raw.view([m, full.num_heads, full.head_dim * 2])?;
                    let q_only = contiguous(s, &qg.narrow(2, 0, full.head_dim)?)?
                        .view([1, m, full.num_heads, full.head_dim])?;
                    let gate = contiguous(s, &qg.narrow(2, full.head_dim, full.head_dim)?)?
                        .view([m, full.num_heads * full.head_dim])?;
                    (q_only, Some(gate))
                } else {
                    (q_raw.view([1, m, full.num_heads, full.head_dim])?, None)
                };
                let mut q_rope = if let Some(ref qn) = full.q_norm {
                    rms_norm_f32(s, qn, &q_4d)?
                } else {
                    q_4d
                };
                let rope_n_dims = if full.proportional_rope { full.head_dim } else { full.rotary_dim };
                let prop_freqs: Option<&Tensor> = if use_cuda_ggml && full.proportional_rope {
                    let half = full.head_dim / 2;
                    bank.get("rope_freqs.weight")
                        .filter(|e| e.tensor.dtype() == DType::F32 && e.tensor.numel() == half)
                        .map(|e| &e.tensor)
                        .or_else(|| bufs.d_proportional_rope_freqs.get(&(full.head_dim, full.rotary_dim)))
                } else { None };
                let mut rope_q = GgmlRopeParams::contiguous(
                    rope_mode, full.head_dim, full.num_heads, m, 1, rope_n_dims,
                    model.config.max_position_embeddings, full.rope_theta as f32,
                );
                rope_q.sections = [model.config.mrope_section[0] as i32, model.config.mrope_section[1] as i32, model.config.mrope_section[2] as i32, 0];
                rope_q.inplace = true;
                if use_cuda_ggml { ggml_rope_mrope_in_place(s, &mut q_rope, &bufs.d_pos, prop_freqs, &rope_q)?; }
                if let Some(ref ts) = bufs.d_attn_temp_scale {
                    let sv = if ts.dim(3)? == full.head_dim { ts.clone() } else { contiguous(s, &ts.narrow(3, 0, full.head_dim)?)? };
                    q_rope = mul(s, &q_rope, &sv)?;
                }
                let q_fattn = if m == 1 {
                    q_rope.view([1, full.num_heads, 1, full.head_dim])?
                } else {
                    contiguous(s, &q_rope.transpose(1, 2)?)?
                };

                if let Some((k_raw, v_raw)) = owned_kv_raw
                    && let Some(slot_spec) = kv_cache.plan().slot_for_layer(layer_idx).cloned()
                {
                    let k_4d = k_raw.view([1, m, full.num_kv_heads, full.head_dim])?;
                    let v_4d_raw = v_raw.view([1, m, full.num_kv_heads, full.head_dim])?;
                    let v_4d = if let Some(ref vn) = full.v_norm {
                        rms_norm_f32(s, vn, &v_4d_raw)?
                    } else if full.k_eq_v || full.v_proj.is_none() {
                        let mut v_copy = s.alloc_like(&v_4d_raw)?;
                        copy_into(s, &v_4d_raw, &mut v_copy)?;
                        v_copy
                    } else { v_4d_raw };
                    let mut k_rope = if let Some(ref kn) = full.k_norm { rms_norm_f32(s, kn, &k_4d)? } else { k_4d };
                    if use_cuda_ggml {
                        let mut rope_k = GgmlRopeParams::contiguous(
                            rope_mode, full.head_dim, full.num_kv_heads, m, 1, rope_n_dims,
                            model.config.max_position_embeddings, full.rope_theta as f32,
                        );
                        rope_k.sections = rope_q.sections;
                        rope_k.inplace = true;
                        ggml_rope_mrope_in_place(s, &mut k_rope, &bufs.d_pos, prop_freqs, &rope_k)?;
                    }
                    let kv_type = kv_cache.kv_dtype().ggml_type();
                    let (k_cache, v_cache) = kv_cache.layer_kv_mut(layer_idx)?;
                    ggml_kv_scatter(
                        s,
                        &k_rope,
                        &v_4d,
                        &bufs.d_kv_pos,
                        k_cache,
                        v_cache,
                        kv_type,
                        1,
                        m,
                        full.num_kv_heads,
                        full.head_dim,
                        slot_spec.physical_capacity,
                        slot_spec.sliding_window.is_some(),
                    )?;
                }
                Ok((q_rope, q_fattn, attn_gate))
            },
        )?;

        let mut attn_out = s.alloc([1, m, full.num_heads, full.head_dim], DType::F32)?;
        time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.fattn_vec_us), || {
            let (k_cache, v_cache) = kv_cache.layer_kv(layer_idx)?;
            let slot_cap = kv_cache
                .plan()
                .slot_for_layer(layer_idx)
                .map_or(kv_cache.kv_capacity(), |sl| sl.physical_capacity);
            let pb = bufs
                .fattn_parallel_blocks_by_hd
                .get(&full.head_dim)
                .copied()
                .unwrap_or(bufs.fattn_parallel_blocks);
            let fcfg = GgmlFattnVecConfig {
                head_dim: full.head_dim,
                kv_type: kv_cache.kv_dtype().ggml_type(),
                n_q: m,
                n_head_q: full.num_heads,
                n_head_kv: full.num_kv_heads,
                n_seqs: kv_cache.plan().n_seqs,
                kv_capacity: slot_cap,
                scale: 1.0_f32 / (full.head_dim as f32).sqrt(),
                max_bias: 0.0,
                logit_softcap: 0.0,
                parallel_blocks: pb,
            };
            if use_cuda_ggml {
                let ring = full.sliding_window.map(|window| bufs.ring_masks.get(&window)
                    .ok_or_else(|| Error::Config("missing physical SWA mask".into()))).transpose()?;
                let mask_view = if let Some((mask, _)) = ring {
                    mask.clone()
                } else if use_qsa_mask && let Some(ref qm) = bufs.d_qsa_mask_f16 {
                    qm.clone()
                } else {
                    kv_cache.d_mask_f16.narrow(1, 0, m)?
                };
                let ncols = if m == 1 { 1 } else { 2 };
                let ntiles_x = m.div_ceil(ncols);
                let kv_max_view = if let Some((_, limit)) = ring {
                    limit.clone()
                } else {
                    kv_cache.d_kv_max.narrow(1, 0, ntiles_x)?
                };
                ggml_fattn_vec_graph(
                    s,
                    &q_fattn,
                    k_cache,
                    v_cache,
                    Some(&mask_view),
                    None,
                    Some(&kv_max_view),
                    bufs.d_fattn_workspace.as_mut(),
                    &mut attn_out,
                    &fcfg,
                )
            } else {
                copy_into(s, &q_rope, &mut attn_out)
            }
        })?;

        let mut o_out = s.alloc([m, d], DType::F32)?;
        time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.o_proj_resid_us), || {
            let mut attn_2d = attn_out.view([m, full.num_heads * full.head_dim])?;
            if let Some(ref gate) = attn_gate {
                attn_2d = sigmoid_mul(s, &attn_2d, gate)?;
            }
            if use_cuda_ggml {
                ggml_quantize_q8_1_into(s, &attn_2d, &mut bufs.d_act_q8_1)?;
            }
            decode_linear_proj_into_with_lora(
                s,
                Some(bank),
                &format!("{sa}.o_proj.weight"),
                &full.o_proj,
                &attn_2d,
                &bufs.d_act_q8_1,
                &mut o_out,
                None,
                lora,
            )
        })?;

        if let Some(inject) = hc_post_inject {
            let res_hc = bufs
                .d_res_hc
                .as_mut()
                .ok_or_else(|| Error::Config("HC attention missing d_res_hc".into()))?;
            time_decode_stage(s, prof.map(|p| &mut p.o_proj_resid_us), || {
                ggml_hc_post_add_into(s, &o_out, None, inject, 2.0_f32, res_hc)
            })
        } else if let Some(fnext) = fused_post_attn {
            time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                ggml_add_rms_norm_q8_1_into(
                    s,
                    &mut bufs.d_hidden,
                    &o_out,
                    fnext.norm.weight.as_ref().map(|w| w.as_tensor()),
                    fnext.norm.eps,
                    fnext.norm.zero_center,
                    &mut bufs.d_act_q8_1,
                    if fnext.need_fp32_norm {
                        Some(&mut bufs.d_norm)
                    } else {
                        None
                    },
                )
            })
        } else {
            time_decode_stage(s, prof.map(|p| &mut p.o_proj_resid_us), || {
                if let Some(pn) = post_attn_out_norm {
                    let normed = rms_norm_f32(s, pn, &o_out)?;
                    add_in_place(s, &mut bufs.d_hidden, &normed)
                } else {
                    add_in_place(s, &mut bufs.d_hidden, &o_out)
                }
            })
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_gdn_graph_layer(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    gdn: &GatedDeltaNetLayer,
    post_attn_out_norm: Option<&RMSNorm>,
    fused_post_attn: Option<FusedNextNorm<'_>>,
    hc_post_inject: Option<&Tensor>,
    bufs: &mut DecodeGraphBuffers,
    gdn_idx: usize,
    mut prof: Option<&mut DecodeStageProfile>,
    lora: Option<&LlmLoraSet>,
) -> Result<()> {
    let m = bufs.batch_m;
    let d = gdn.spec.hidden_size;
    let qkv_dim = gdn.spec.qkv_dim();
    let val_dim = gdn.spec.value_dim();
    let key_dim = gdn.spec.key_dim();
    let hk = gdn.spec.num_k_heads;
    let hv = gdn.spec.num_v_heads;
    let dk = gdn.spec.key_head_dim;
    let dv = gdn.spec.value_head_dim;
    let la = format!("{layer_prefix}.linear_attn");
    let use_cuda_ggml = has_ggml_ops(ctx);

    // ONE unbroken `ctx.scope`: QKV/Z/A/B projections -> `ggml_ssm_conv_state` -> L2-norm ->
    // GPU `gdn_decay_gate` (`g` + `beta`) -> `ggml_gdn_step` -> gated head RMSNorm -> O-proj ->
    // fused `add_rms_norm_q8_1` (or residual add)! ZERO `ctx.no_graph` escapes!
    ctx.scope(|s| {
        let (mut qkv, mut z, a, b) = time_decode_stage(
            s,
            prof.as_deref_mut().map(|p| &mut p.qkv_mmvq_us),
            || -> Result<(Tensor, Tensor, Tensor, Tensor)> {
                let slice_cols = |mat: &Tensor, off: usize, len: usize| -> Result<Tensor> {
                    if m == 1 {
                        mat.narrow(1, off, len)
                    } else {
                        contiguous(s, &mat.narrow(1, off, len)?)
                    }
                };
                if use_cuda_ggml
                    && let Some((w_u8, w_type, _)) = bank.get_ggml_matrix(
                        &format!("{la}.in_proj_qkvzab.weight"),
                        qkv_dim + val_dim + 2 * hv,
                        d,
                    )?
                {
                    let mut fused = s.alloc([m, qkv_dim + val_dim + 2 * hv], DType::F32)?;
                    ggml_mmvq_into(
                        s,
                        w_u8,
                        w_type,
                        &bufs.d_act_q8_1,
                        &mut fused,
                        qkv_dim + val_dim + 2 * hv,
                        d,
                        m,
                        None,
                    )?;
                    return Ok((
                        slice_cols(&fused, 0, qkv_dim)?,
                        slice_cols(&fused, qkv_dim, val_dim)?,
                        slice_cols(&fused, qkv_dim + val_dim, hv)?,
                        slice_cols(&fused, qkv_dim + val_dim + hv, hv)?,
                    ));
                }
                let (qkv_t, z_t) = if use_cuda_ggml
                    && let Some((w_u8, w_type, _)) = bank.get_ggml_matrix(
                        &format!("{la}.in_proj_qkvz.weight"),
                        qkv_dim + val_dim,
                        d,
                    )?
                {
                    let mut qkvz = s.alloc([m, qkv_dim + val_dim], DType::F32)?;
                    ggml_mmvq_into(
                        s,
                        w_u8,
                        w_type,
                        &bufs.d_act_q8_1,
                        &mut qkvz,
                        qkv_dim + val_dim,
                        d,
                        m,
                        None,
                    )?;
                    (
                        slice_cols(&qkvz, 0, qkv_dim)?,
                        slice_cols(&qkvz, qkv_dim, val_dim)?,
                    )
                } else if let Some(w_plain) = bank.get_plain_matrix(
                    &format!("{la}.in_proj_qkvz.weight"),
                    qkv_dim + val_dim,
                    d,
                )? {
                    let w_f32 = if w_plain.dtype() == DType::F32 {
                        w_plain.clone()
                    } else {
                        to_dtype(s, w_plain, DType::F32)?
                    };
                    let qkvz = strassen::nn::bmm_nt_f32(s, &bufs.d_norm, &w_f32)?;
                    (
                        slice_cols(&qkvz, 0, qkv_dim)?,
                        slice_cols(&qkvz, qkv_dim, val_dim)?,
                    )
                } else {
                    (
                        decode_linear_proj(
                            s,
                            Some(bank),
                            &format!("{la}.in_proj_qkv.weight"),
                            &gdn.qkv_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            None,
                        )?,
                        decode_linear_proj(
                            s,
                            Some(bank),
                            &format!("{la}.in_proj_z.weight"),
                            &gdn.z_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            None,
                        )?,
                    )
                };
                let (a_t, b_t) = if use_cuda_ggml
                    && let Some((w_u8, w_type, _)) =
                        bank.get_ggml_matrix(&format!("{la}.in_proj_ab.weight"), 2 * hv, d)?
                {
                    let mut ab = s.alloc([m, 2 * hv], DType::F32)?;
                    ggml_mmvq_into(
                        s,
                        w_u8,
                        w_type,
                        &bufs.d_act_q8_1,
                        &mut ab,
                        2 * hv,
                        d,
                        m,
                        None,
                    )?;
                    (slice_cols(&ab, 0, hv)?, slice_cols(&ab, hv, hv)?)
                } else if let Some(w_plain) =
                    bank.get_plain_matrix(&format!("{la}.in_proj_ab.weight"), 2 * hv, d)?
                {
                    let w_f32 = if w_plain.dtype() == DType::F32 {
                        w_plain.clone()
                    } else {
                        to_dtype(s, w_plain, DType::F32)?
                    };
                    let ab = strassen::nn::bmm_nt_f32(s, &bufs.d_norm, &w_f32)?;
                    (slice_cols(&ab, 0, hv)?, slice_cols(&ab, hv, hv)?)
                } else {
                    (
                        decode_linear_proj(
                            s,
                            Some(bank),
                            &format!("{la}.in_proj_a.weight"),
                            &gdn.a_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            None,
                        )?,
                        decode_linear_proj(
                            s,
                            Some(bank),
                            &format!("{la}.in_proj_b.weight"),
                            &gdn.b_proj,
                            &bufs.d_norm,
                            &bufs.d_act_q8_1,
                            None,
                        )?,
                    )
                };
                Ok((qkv_t, z_t, a_t, b_t))
            },
        )?;
        if let Some(l) = lora {
            l.apply_delta(s, &format!("{la}.in_proj_qkv.weight"), &bufs.d_norm, &mut qkv)?;
            l.apply_delta(s, &format!("{la}.in_proj_z.weight"), &bufs.d_norm, &mut z)?;
        }

        let mut gdn_dst = s.alloc([1, m, hv, dv], DType::F32)?;
        time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.fattn_vec_us), || {
            let conv_w = to_dtype(s, gdn.conv1d_weight.as_tensor(), DType::F32)?;
            let mut conv_silu = s.alloc([1, m, qkv_dim], DType::F32)?;
            let mut conv_store = s.alloc_like(&bufs.d_gdn_conv_states[gdn_idx])?;
            if use_cuda_ggml {
                let hist = 3i64;
                let scfg = GgmlSsmConvStateConfig {
                    state_sc: hist,
                    state_sj: 1,
                    state_ss: (qkv_dim as i64) * hist,
                    cols_ss: 0,
                    x_st: qkv_dim as i64,
                    x_ss: (m * qkv_dim) as i64,
                    store_sc: hist,
                    store_sj: 1,
                    store_ss: (qkv_dim as i64) * hist,
                    n_dst: hist,
                    conv_w_nb1: 4 * 4,
                    silu_dst_nb1: (qkv_dim * 4) as i32,
                    silu_dst_nb2: (m * qkv_dim * 4) as i32,
                    nr: qkv_dim,
                    n_t: m,
                    n_s: 1,
                    d_conv: 4,
                };
                ggml_ssm_conv_state(
                    s,
                    &bufs.d_gdn_conv_states[gdn_idx],
                    None,
                    &qkv,
                    &conv_w,
                    &mut conv_store,
                    &mut conv_silu,
                    &scfg,
                )?;
                copy_into(s, &conv_store, &mut bufs.d_gdn_conv_states[gdn_idx])?;
            } else {
                let qkv_s = silu(s, &qkv)?.view([1, m, qkv_dim])?;
                copy_into(s, &qkv_s, &mut conv_silu)?;
            }

            // Exact L2-normalized Q/K + GPU-native fused `g = -exp(A_log) * softplus(a + dt_bias)` &
            // `beta = sigmoid(b)` (zero-copy slices when `m == 1`!).
            let (q_raw, k_raw, v_t) = if m == 1 {
                (
                    conv_silu.narrow(2, 0, key_dim)?.view([hk, dk])?,
                    conv_silu.narrow(2, key_dim, key_dim)?.view([hk, dk])?,
                    conv_silu.narrow(2, 2 * key_dim, val_dim)?.view([1, 1, hv, dv])?,
                )
            } else {
                (
                    contiguous(s, &conv_silu.narrow(2, 0, key_dim)?)?.view([m * hk, dk])?,
                    contiguous(s, &conv_silu.narrow(2, key_dim, key_dim)?)?.view([m * hk, dk])?,
                    contiguous(s, &conv_silu.narrow(2, 2 * key_dim, val_dim)?)?
                        .view([1, m, hv, dv])?,
                )
            };
            let q_t = l2_normalize_rows_f32(s, &q_raw, 1e-6)?.view([1, m, hk, dk])?;
            let k_t = l2_normalize_rows_f32(s, &k_raw, 1e-6)?.view([1, m, hk, dk])?;
            let mut g_t = s.alloc([1, m, hv], DType::F32)?;
            let mut beta_t = s.alloc([1, m, hv], DType::F32)?;
            gdn_decay_gate(
                s,
                &a,
                gdn.a_log.as_tensor(),
                gdn.dt_bias.as_tensor(),
                Some(&b),
                &mut g_t,
                Some(&mut beta_t),
            )?;

            let mut next_state = s.alloc_like(&bufs.d_gdn_states[gdn_idx])?;
            if use_cuda_ggml {
                let mut gcfg = GgmlGdnConfig::contiguous(dv, hv, hk, m, 1);
                gcfg.allow_mma_prefill = false;
                ggml_gdn_step(
                    s,
                    &q_t,
                    &k_t,
                    &v_t,
                    &g_t,
                    &beta_t,
                    &bufs.d_gdn_states[gdn_idx],
                    &mut gdn_dst,
                    &mut next_state,
                    &gcfg,
                )?;
                copy_into(s, &next_state, &mut bufs.d_gdn_states[gdn_idx])
            } else {
                copy_into(s, &v_t, &mut gdn_dst)
            }
        })?;

        let mut o_out = s.alloc([m, d], DType::F32)?;
        time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.o_proj_resid_us), || {
            // Exact per-head gated RMSNorm: `RMSNorm(o_h, gdn.norm_weight) * (sigmoid(z_h) or silu(z_h))`.
            let head_norm = RMSNorm {
                weight: Some(gdn.norm_weight.clone()),
                dim: dv,
                eps: gdn.spec.rms_norm_eps,
                zero_center: false,
            };
            let o_normed =
                rms_norm_f32(s, &head_norm, &gdn_dst.view([m * hv, dv])?)?.view([m, val_dim])?;
            let gated = if gdn.spec.use_sigmoid_output_gate {
                sigmoid_mul(s, &o_normed, &z)?
            } else {
                let z_silu = silu(s, &z)?;
                mul(s, &o_normed, &z_silu)?
            };
            if use_cuda_ggml {
                ggml_quantize_q8_1_into(s, &gated, &mut bufs.d_act_q8_1)?;
            }
            decode_linear_proj_into_with_lora(
                s,
                Some(bank),
                &format!("{la}.out_proj.weight"),
                &gdn.out_proj,
                &gated,
                &bufs.d_act_q8_1,
                &mut o_out,
                None,
                lora,
            )
        })?;

        if let Some(inject) = hc_post_inject {
            let res_hc = bufs
                .d_res_hc
                .as_mut()
                .ok_or_else(|| Error::Config("HC GDN missing d_res_hc".into()))?;
            time_decode_stage(s, prof.map(|p| &mut p.o_proj_resid_us), || {
                ggml_hc_post_add_into(s, &o_out, None, inject, 2.0_f32, res_hc)
            })
        } else if let Some(fnext) = fused_post_attn {
            time_decode_stage(s, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                ggml_add_rms_norm_q8_1_into(
                    s,
                    &mut bufs.d_hidden,
                    &o_out,
                    fnext.norm.weight.as_ref().map(|w| w.as_tensor()),
                    fnext.norm.eps,
                    fnext.norm.zero_center,
                    &mut bufs.d_act_q8_1,
                    if fnext.need_fp32_norm {
                        Some(&mut bufs.d_norm)
                    } else {
                        None
                    },
                )
            })
        } else {
            time_decode_stage(s, prof.map(|p| &mut p.o_proj_resid_us), || {
                if let Some(pn) = post_attn_out_norm {
                    let normed = rms_norm_f32(s, pn, &o_out)?;
                    add_in_place(s, &mut bufs.d_hidden, &normed)
                } else {
                    add_in_place(s, &mut bufs.d_hidden, &o_out)
                }
            })
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_moe_graph_layer(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    moe: &MoeMlpLayer,
    post_ffn_out_norm: Option<&RMSNorm>,
    fused_post_ffn: Option<FusedNextNorm<'_>>,
    hc_post_inject: Option<&Tensor>,
    bufs: &mut DecodeGraphBuffers,
    mut prof: Option<&mut DecodeStageProfile>,
) -> Result<bool> {
    let m = bufs.batch_m;
    let d = moe.router_weight.shape[1];
    let n_experts = moe.experts.len();
    let top_k = moe.top_k;
    let inter = moe.experts[0].gate_proj.out_features;
    let use_cuda_ggml = has_ggml_ops(ctx);

    let (Some(moe_logits), Some(moe_weights), Some(moe_ids)) = (
        bufs.d_moe_logits.as_mut(),
        bufs.d_moe_weights.as_mut(),
        bufs.d_moe_ids.as_mut(),
    ) else {
        return Err(Error::Config("missing MoE routing buffers".into()));
    };

    let mut acc = ctx.alloc([m, d], DType::F32)?;
    let mut have_acc = false;

    // Phase 1: Execute ALL projections that consume `bufs.d_act_q8_1` / `bufs.d_norm` FIRST
    // (router -> topk_moe, routed gate+up SwiGLU, shared gate+up SwiGLU, shared expert gate)
    // so Phase 2 can quantize routed & shared down_proj inputs in-place into fixed-VA
    // `bufs.d_act_q8_1` with ZERO scratch allocations and ZERO redundant `copy_into`!
    let gate_stack = format!("{layer_prefix}.mlp.experts.gate_proj.weight");
    let up_stack = format!("{layer_prefix}.mlp.experts.up_proj.weight");
    let down_stack = format!("{layer_prefix}.mlp.experts.down_proj.weight");

    let (ids_topk_opt, routed_act_and_down, shared_act_and_gate) = time_decode_stage(
        ctx,
        prof.as_deref_mut().map(|p| &mut p.ffn_gate_up_swiglu_us),
        || {
            // 1a. Router logits -> `ggml_topk_moe` (no redundant `copy_into` when router is F32!).
            let router_key = format!("{layer_prefix}.mlp.gate.weight");
            if use_cuda_ggml
                && let Some((rw_u8, rw_type, _)) = bank.get_ggml_matrix(&router_key, n_experts, d)?
            {
                ggml_mmvq_into(
                    ctx,
                    rw_u8,
                    rw_type,
                    &bufs.d_act_q8_1,
                    moe_logits,
                    n_experts,
                    d,
                    m,
                    None,
                )?;
                let tcfg = GgmlTopkMoeConfig::softmax_topk(m, n_experts, top_k);
                ggml_topk_moe(ctx, moe_logits, None, moe_weights, moe_ids, &tcfg)?;
            } else {
                let w_router = if moe.router_weight.dtype == DType::F32 {
                    moe.router_weight.as_tensor().clone()
                } else {
                    to_dtype(ctx, moe.router_weight.as_tensor(), DType::F32)?
                };
                let logits_t = strassen::nn::bmm_nt_f32(ctx, &bufs.d_norm, &w_router)?;
                if use_cuda_ggml {
                    let tcfg = GgmlTopkMoeConfig::softmax_topk(m, n_experts, top_k);
                    ggml_topk_moe(ctx, &logits_t, None, moe_weights, moe_ids, &tcfg)?;
                } else {
                    copy_into(ctx, &logits_t, moe_logits)?;
                }
            }

            // 1b. Routed experts `gate+up` fused SwiGLU (zero-copy `ids_topk` when `m == 1`!).
            let (ids_topk_opt, routed_act_and_down) = if use_cuda_ggml
                && let (
                    Some((g_u8, g_type, _)),
                    Some((u_u8, u_type, _)),
                    Some((dn_u8, dn_type, _)),
                ) = (
                    bank.get_ggml_moe_stack(&gate_stack, n_experts, inter, d)?,
                    bank.get_ggml_moe_stack(&up_stack, n_experts, inter, d)?,
                    bank.get_ggml_moe_stack(&down_stack, n_experts, d, inter)?,
                )
            {
                let ids_topk = if m == 1 {
                    moe_ids.narrow(1, 0, top_k)?
                } else {
                    contiguous(ctx, &moe_ids.narrow(1, 0, top_k)?)?
                };
                let act = if m <= GGML_MMVQ_MAX_BATCH_SIZE && g_type == u_type {
                    let mut fused_act = ctx.alloc([m, top_k, inter], DType::F32)?;
                    let fusion = GgmlMmvqFusion {
                        gate: Some(g_u8),
                        x_bias: None,
                        gate_bias: None,
                        glu_op: GgmlGluOp::Swiglu,
                        glu_limit: 0.0,
                    };
                    ggml_moe_mmvq_into(
                        ctx,
                        u_u8,
                        u_type,
                        &bufs.d_act_q8_1,
                        &ids_topk,
                        &mut fused_act,
                        n_experts,
                        inter,
                        d,
                        m,
                        top_k,
                        1,
                        Some(fusion),
                    )?;
                    fused_act.view([m * top_k, inter])?
                } else {
                    let mut gate_out = ctx.alloc([m, top_k, inter], DType::F32)?;
                    let mut up_out = ctx.alloc([m, top_k, inter], DType::F32)?;
                    ggml_moe_mmvq_into(
                        ctx,
                        g_u8,
                        g_type,
                        &bufs.d_act_q8_1,
                        &ids_topk,
                        &mut gate_out,
                        n_experts,
                        inter,
                        d,
                        m,
                        top_k,
                        1,
                        None,
                    )?;
                    ggml_moe_mmvq_into(
                        ctx,
                        u_u8,
                        u_type,
                        &bufs.d_act_q8_1,
                        &ids_topk,
                        &mut up_out,
                        n_experts,
                        inter,
                        d,
                        m,
                        top_k,
                        1,
                        None,
                    )?;
                    swiglu_split(
                        ctx,
                        &gate_out.view([m * top_k, inter])?,
                        &up_out.view([m * top_k, inter])?,
                    )?
                };
                (Some(ids_topk), Some((act, dn_u8, dn_type)))
            } else if use_cuda_ggml {
                return Err(Error::Weights(format!("{layer_prefix}: incomplete packed MoE stack")));
            } else {
                (None, None)
            };

            // 1c. Shared expert `gate+up` + optional `shared_expert_gate` (all read `d_act_q8_1`/`d_norm`).
            let shared_act_and_gate = if let Some(ref shared) = moe.shared_expert {
                let sp = format!("{layer_prefix}.mlp.shared_expert");
                let s_inter = shared.gate_proj.out_features;
                let s_act = if use_cuda_ggml
                    && m <= GGML_MMVQ_MAX_BATCH_SIZE
                    && shared.gate_proj.bias.is_none()
                    && shared.up_proj.bias.is_none()
                    && let Some((sg_u8, sg_type, _)) =
                        bank.get_ggml_matrix(&format!("{sp}.gate_proj.weight"), s_inter, d)?
                    && let Some((su_u8, su_type, _)) =
                        bank.get_ggml_matrix(&format!("{sp}.up_proj.weight"), s_inter, d)?
                    && sg_type == su_type
                {
                    let glu_op = if shared.use_geglu {
                        GgmlGluOp::Geglu
                    } else {
                        GgmlGluOp::Swiglu
                    };
                    let mut s_act = ctx.alloc([m, s_inter], DType::F32)?;
                    ggml_mmvq_glu_rows_into(
                        ctx,
                        su_u8,
                        sg_u8,
                        su_type,
                        &bufs.d_act_q8_1,
                        &mut s_act,
                        s_inter,
                        d,
                        m,
                        glu_op,
                    )?;
                    s_act
                } else {
                    let sg = decode_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{sp}.gate_proj.weight"),
                        &shared.gate_proj,
                        &bufs.d_norm,
                        &bufs.d_act_q8_1,
                        None,
                    )?;
                    let su = decode_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{sp}.up_proj.weight"),
                        &shared.up_proj,
                        &bufs.d_norm,
                        &bufs.d_act_q8_1,
                        None,
                    )?;
                    if shared.use_geglu {
                        let g = gelu_tanh(ctx, &sg)?;
                        mul(ctx, &g, &su)?
                    } else {
                        swiglu_split(ctx, &sg, &su)?
                    }
                };
                let sgate_w = if let Some(ref sgate) = moe.shared_expert_gate {
                    let sg_raw = decode_linear_proj(
                        ctx,
                        Some(bank),
                        &format!("{layer_prefix}.mlp.shared_expert_gate.weight"),
                        sgate,
                        &bufs.d_norm,
                        &bufs.d_act_q8_1,
                        None,
                    )?;
                    Some(unary(ctx, &sg_raw, UnaryOp::Sigmoid)?)
                } else {
                    None
                };
                Some((s_act, sgate_w))
            } else {
                None
            };

            Ok((ids_topk_opt, routed_act_and_down, shared_act_and_gate))
        },
    )?;

    // Phase 2: Reuse fixed-VA `bufs.d_act_q8_1` in-place for routed & shared `down_proj` + combine!
    time_decode_stage(
        ctx,
        prof.as_deref_mut().map(|p| &mut p.ffn_down_resid_us),
        || {
            if let (Some(ids_topk), Some((act, dn_u8, dn_type))) =
                (ids_topk_opt.as_ref(), routed_act_and_down.as_ref())
            {
                ggml_quantize_q8_1_into(ctx, act, &mut bufs.d_act_q8_1)?;
                let mut down_out = ctx.alloc([m, top_k, d], DType::F32)?;
                ggml_moe_mmvq_into(
                    ctx,
                    dn_u8,
                    *dn_type,
                    &bufs.d_act_q8_1,
                    ids_topk,
                    &mut down_out,
                    n_experts,
                    d,
                    inter,
                    m,
                    top_k,
                    top_k,
                    None,
                )?;
                moe_weighted_sum_f32(ctx, &down_out, moe_weights, &mut acc, false)?;
                have_acc = true;
            } else if !use_cuda_ggml {
                let down_zero = ctx.alloc([m, top_k, d], DType::F32)?;
                moe_weighted_sum_f32(ctx, &down_zero, moe_weights, &mut acc, false)?;
                have_acc = true;
            }

            if let (Some(shared), Some((s_act, sgate_w))) =
                (moe.shared_expert.as_ref(), shared_act_and_gate.as_ref())
            {
                let sp = format!("{layer_prefix}.mlp.shared_expert");
                if use_cuda_ggml
                    && bank
                        .get_ggml_matrix(
                            &format!("{sp}.down_proj.weight"),
                            shared.down_proj.out_features,
                            shared.down_proj.in_features,
                        )?
                        .is_some()
                {
                    ggml_quantize_q8_1_into(ctx, s_act, &mut bufs.d_act_q8_1)?;
                }
                let s_out = decode_linear_proj(
                    ctx,
                    Some(bank),
                    &format!("{sp}.down_proj.weight"),
                    &shared.down_proj,
                    s_act,
                    &bufs.d_act_q8_1,
                    None,
                )?;
                if let Some(sg_w) = sgate_w {
                    moe_weighted_sum_f32(ctx, &s_out.view([m, 1, d])?, sg_w, &mut acc, have_acc)?;
                    have_acc = true;
                } else if have_acc {
                    add_in_place(ctx, &mut acc, &s_out)?;
                } else {
                    copy_into(ctx, &s_out, &mut acc)?;
                    have_acc = true;
                }
            }
            Ok(())
        },
    )?;

    if have_acc {
        if let Some(inject) = hc_post_inject {
            let res_hc = bufs
                .d_res_hc
                .as_mut()
                .ok_or_else(|| Error::Config("HC MoE missing d_res_hc".into()))?;
            time_decode_stage(ctx, prof.map(|p| &mut p.ffn_down_resid_us), || {
                ggml_hc_post_add_into(ctx, &acc, None, inject, 2.0_f32, res_hc)
            })?;
            return Ok(false);
        }
        if let Some(fnext) = fused_post_ffn {
            time_decode_stage(ctx, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
                ggml_add_rms_norm_q8_1_into(
                    ctx,
                    &mut bufs.d_hidden,
                    &acc,
                    fnext.norm.weight.as_ref().map(|w| w.as_tensor()),
                    fnext.norm.eps,
                    fnext.norm.zero_center,
                    &mut bufs.d_act_q8_1,
                    if fnext.need_fp32_norm {
                        Some(&mut bufs.d_norm)
                    } else {
                        None
                    },
                )
            })?;
            return Ok(true);
        }
        time_decode_stage(ctx, prof.map(|p| &mut p.ffn_down_resid_us), || {
            if let Some(pn) = post_ffn_out_norm {
                let normed = rms_norm_f32(ctx, pn, &acc)?;
                add_in_place(ctx, &mut bufs.d_hidden, &normed)
            } else {
                add_in_place(ctx, &mut bufs.d_hidden, &acc)
            }
        })?;
    }
    Ok(false)
}

/// Explicit split-at-routing CUDA MoE layer (`MemoryRegime::StreamedExperts`, `cr-417`):
/// 1. Segment A: router logits -> explicit host readback of active top-k expert IDs.
/// 2. Materialization: bounded GPU LRU slot pool lookup/streaming via [`StreamedExpertRuntime`].
/// 3. Segment B: execute materialized expert slots + weighted combine + resident shared expert +
///    residual add (never falsely claiming 1-segment graph capture!).
#[allow(clippy::too_many_arguments)]
fn decode_moe_streamed_cuda_layer(
    ctx: &StepCtx,
    bank: &GgmlWeightBank,
    layer_prefix: &str,
    layer_idx: usize,
    moe: &MoeMlpLayer,
    post_ffn_out_norm: Option<&RMSNorm>,
    fused_post_ffn: Option<FusedNextNorm<'_>>,
    hc_post_inject: Option<&Tensor>,
    bufs: &mut DecodeGraphBuffers,
    rt: &mut StreamedExpertRuntime,
    mut prof: Option<&mut DecodeStageProfile>,
) -> Result<bool> {
    let m = bufs.batch_m;
    let d = moe.router_weight.shape[1];
    let n_experts = moe.experts.len();
    let use_cuda_ggml = has_ggml_ops(ctx);

    // Segment A: router logits + explicit host readback of top-k IDs & weights!
    let router_key = format!("{layer_prefix}.mlp.gate.weight");
    let logits_t = if use_cuda_ggml
        && let Some((rw_u8, rw_type, _)) = bank.get_ggml_matrix(&router_key, n_experts, d)?
    {
        let mut out = ctx.alloc([m, n_experts], DType::F32)?;
        ggml_mmvq_into(
            ctx,
            rw_u8,
            rw_type,
            &bufs.d_act_q8_1,
            &mut out,
            n_experts,
            d,
            m,
            None,
        )?;
        out
    } else {
        let w_router = if moe.router_weight.dtype == DType::F32 {
            moe.router_weight.as_tensor().clone()
        } else {
            to_dtype(ctx, moe.router_weight.as_tensor(), DType::F32)?
        };
        strassen::nn::bmm_nt_f32(ctx, &bufs.d_norm, &w_router)?
    };
    let logits_host = ctx.to_host_f32(&logits_t)?;
    let routing = moe_routing_from_fp32_logits(&logits_host, m, n_experts, moe.top_k)?;
    let active_experts = routing.active_experts();
    rt.record_segment_boundary();

    // Materialization: bounded GPU LRU slot pool cache lookup & miss streaming!
    let chunk_cap = rt.stats().max_slots_capacity.max(1);
    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, &bufs.d_norm, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, d], DType::F32)?;

    // Segment B: run materialized experts + weighted combine + resident shared expert.
    for chunk in active_experts.chunks(chunk_cap) {
        let slot_map = rt.materialize_layer_experts(ctx, layer_idx, chunk)?;
        for &e in chunk {
            let count = routing.counts[e];
            let offset = routing.offsets[e];
            let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
            let exp_out = rt.execute_materialized_slot(ctx, slot_map[&e], &slice_in)?;
            let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
            copy_into(ctx, &exp_out, &mut dst_slice)?;
        }
    }

    let mut acc = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    if let Some(ref shared) = moe.shared_expert {
        let sp = format!("{layer_prefix}.mlp.shared_expert");
        let sg = decode_linear_proj(
            ctx,
            Some(bank),
            &format!("{sp}.gate_proj.weight"),
            &shared.gate_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            None,
        )?;
        let su = decode_linear_proj(
            ctx,
            Some(bank),
            &format!("{sp}.up_proj.weight"),
            &shared.up_proj,
            &bufs.d_norm,
            &bufs.d_act_q8_1,
            None,
        )?;
        let s_act = if shared.use_geglu {
            let g = gelu_tanh(ctx, &sg)?;
            mul(ctx, &g, &su)?
        } else {
            swiglu_split(ctx, &sg, &su)?
        };
        let sgate_w = if let Some(ref sgate) = moe.shared_expert_gate {
            let sg_raw = decode_linear_proj(
                ctx,
                Some(bank),
                &format!("{layer_prefix}.mlp.shared_expert_gate.weight"),
                sgate,
                &bufs.d_norm,
                &bufs.d_act_q8_1,
                None,
            )?;
            Some(unary(ctx, &sg_raw, UnaryOp::Sigmoid)?)
        } else {
            None
        };
        if use_cuda_ggml
            && bank
                .get_ggml_matrix(
                    &format!("{sp}.down_proj.weight"),
                    shared.down_proj.out_features,
                    shared.down_proj.in_features,
                )?
                .is_some()
        {
            ggml_quantize_q8_1_into(ctx, &s_act, &mut bufs.d_act_q8_1)?;
        }
        let s_out = decode_linear_proj(
            ctx,
            Some(bank),
            &format!("{sp}.down_proj.weight"),
            &shared.down_proj,
            &s_act,
            &bufs.d_act_q8_1,
            None,
        )?;
        if let Some(sg_w) = sgate_w {
            moe_weighted_sum_f32(ctx, &s_out.view([m, 1, d])?, &sg_w, &mut acc, true)?;
        } else {
            add_in_place(ctx, &mut acc, &s_out)?;
        }
    }
    rt.record_segment_boundary();

    if let Some(inject) = hc_post_inject {
        let res_hc = bufs
            .d_res_hc
            .as_mut()
            .ok_or_else(|| Error::Config("HC streamed MoE missing d_res_hc".into()))?;
        time_decode_stage(ctx, prof.map(|p| &mut p.ffn_down_resid_us), || {
            ggml_hc_post_add_into(ctx, &acc, None, inject, 2.0_f32, res_hc)
        })?;
        return Ok(false);
    }
    if let Some(fnext) = fused_post_ffn {
        time_decode_stage(ctx, prof.as_deref_mut().map(|p| &mut p.rms_norm_q8_us), || {
            ggml_add_rms_norm_q8_1_into(
                ctx,
                &mut bufs.d_hidden,
                &acc,
                fnext.norm.weight.as_ref().map(|w| w.as_tensor()),
                fnext.norm.eps,
                fnext.norm.zero_center,
                &mut bufs.d_act_q8_1,
                if fnext.need_fp32_norm {
                    Some(&mut bufs.d_norm)
                } else {
                    None
                },
            )
        })?;
        return Ok(true);
    }
    time_decode_stage(ctx, prof.map(|p| &mut p.ffn_down_resid_us), || {
        if let Some(pn) = post_ffn_out_norm {
            let normed = rms_norm_f32(ctx, pn, &acc)?;
            add_in_place(ctx, &mut bufs.d_hidden, &normed)
        } else {
            add_in_place(ctx, &mut bufs.d_hidden, &acc)
        }
    })?;
    Ok(false)
}

// ============================================================================
// 5. Exact Incremental Forward (Dense Qwen3 + Full Hybrid Qwen4Exp) & cr-417 Runtime
// ============================================================================

/// Build a [`DecodeStateConfig`] directly from a [`QwenLmConfig`] so dense Qwen3.x, hybrid
/// Qwen3.5 / Qwen3.5-MoE, Qwen4Exp (GDN + QSA + MoE + PLE + MTP), Mistral3, and Gemma4 all wire
/// seamlessly onto the verified `cr-417` [`DecodeStateMachine`].
pub fn decode_state_config_from_model(
    cfg: &QwenLmConfig,
    step_mode: DecodeStepMode,
    capacity: usize,
) -> DecodeStateConfig {
    let mut num_kv_layers = 0usize;
    let mut kv_dim = 0usize;
    let mut num_gdn_layers = 0usize;
    let mut gdn_k_heads = 1usize;
    let mut gdn_v_heads = 1usize;
    let mut gdn_dk = 1usize;
    let mut gdn_dv = 1usize;
    let mut gdn_conv = 1usize;
    let mut num_qsa_layers = 0usize;
    let mut qsa_dim = 1usize;
    let mut qsa_pool = 1usize;

    for attn in &cfg.layer_attention {
        match *attn {
            LayerAttentionKind::FullAttention {
                head_dim,
                num_kv_heads,
                shared_kv_source_layer: None,
                ..
            } => {
                num_kv_layers += 1;
                kv_dim = kv_dim.max(num_kv_heads * head_dim);
            }
            LayerAttentionKind::FullAttention {
                shared_kv_source_layer: Some(_),
                ..
            } => {}
            LayerAttentionKind::GatedDeltaNet {
                num_k_heads,
                num_v_heads,
                key_head_dim,
                value_head_dim,
                conv_kernel_size,
            } => {
                if num_gdn_layers == 0 {
                    gdn_k_heads = num_k_heads;
                    gdn_v_heads = num_v_heads;
                    gdn_dk = key_head_dim;
                    gdn_dv = value_head_dim;
                    gdn_conv = conv_kernel_size;
                }
                num_gdn_layers += 1;
            }
            LayerAttentionKind::QsaSparseAttention {
                head_dim,
                num_kv_heads,
                indexer_dim,
                pool_size,
                ..
            } => {
                num_kv_layers += 1;
                kv_dim = kv_dim.max(num_kv_heads * head_dim);
                if num_qsa_layers == 0 {
                    qsa_dim = indexer_dim;
                    qsa_pool = pool_size;
                }
                num_qsa_layers += 1;
            }
        }
    }

    let (ple_channels, ple_conv_kernel, ple_ngram_size, ple_num_heads, ple_table_rows, ple_eos, ple_img) =
        if let Some(ref ple) = cfg.ple {
            (
                cfg.mtp_carry_dim(),
                ple.conv_kernel_size,
                ple.ngram_size,
                ple.num_heads,
                ple.table_rows,
                ple.eos_token_id,
                ple.image_token_id,
            )
        } else {
            (0, 1, 1, 1, 1, 0, None)
        };

    let (mtp_id, mtp_kv_dim, mtp_hidden_dim, mtp_idx_dim, mtp_pool) =
        if let Some(ref mtp) = cfg.mtp {
            (
                mtp.head_identity.clone(),
                mtp.num_kv_heads * mtp.head_dim,
                cfg.mtp_carry_dim(),
                mtp.indexer_dim,
                mtp.pool_size,
            )
        } else {
            ("none".into(), 0, cfg.mtp_carry_dim(), 0, 1)
        };

    DecodeStateConfig {
        step_mode,
        capacity,
        num_kv_layers,
        kv_dim,
        num_gdn_layers,
        gdn_num_k_heads: gdn_k_heads,
        gdn_num_v_heads: gdn_v_heads,
        gdn_key_head_dim: gdn_dk,
        gdn_value_head_dim: gdn_dv,
        gdn_conv_kernel: gdn_conv,
        num_qsa_layers,
        qsa_indexer_dim: qsa_dim,
        qsa_pool_size: qsa_pool,
        ple_channels,
        ple_conv_kernel,
        ple_ngram_size,
        ple_num_heads,
        ple_table_rows,
        ple_eos_token_id: ple_eos,
        ple_image_token_id: ple_img,
        mtp_head_identity: mtp_id,
        mtp_kv_dim,
        mtp_hidden_dim,
        mtp_indexer_dim: mtp_idx_dim,
        mtp_pool_size: mtp_pool,
    }
}

/// Output of one causal incremental forward pass over `M` candidate tokens (`M = 1` undrafted or
/// `M = k + 1` speculative verify batch).
#[derive(Debug, Clone)]
pub struct IncrementalForwardOutput {
    /// Per-position vocabulary logits (`[M][vocab_size]`).
    pub logits: Vec<Vec<f32>>,
    /// Per-position `cr-417` atomic state candidate outputs (`[M]`).
    pub verify_outputs: Vec<VerifyTokenOutputs>,
}

/// Execute an exact, side-effect-free causal forward pass over `tokens` (`len = M`, starting at
/// `base_pos = committed.pos_c`), reading ONLY from committed state in `committed` without mutating
/// it.
///
/// Guarantees bit-for-bit mathematical equivalence between `M = 1` sequential undrafted steps and
/// `M = k + 1` speculative verify batches across Full GQA, QSA sparse attention, Gated DeltaNet
/// (+ causal Conv1d), Qwen4Exp PLE (+ dilated Conv1d + n-gram hash), Dense SwiGLU/GeGLU, MoE
/// SwiGLU + shared expert, and MTP carry state!
pub fn forward_incremental_batch(
    ctx: &StepCtx,
    model: &QwenLmModel,
    committed: &DecodeStateMachine,
    tokens: &[u32],
) -> Result<IncrementalForwardOutput> {
    ctx.scope(|s| {
        forward_incremental_batch_inner(
            s,
            model,
            committed,
            tokens,
            None,
            None,
            committed.pos_c,
            None,
            model.lora.as_deref(),
        )
    })
}

/// Variant of [`forward_incremental_batch`] executing under explicit [`MemoryRegime::HostPle`]
/// (gathering only active PLE rows from `host_ple`) and/or [`MemoryRegime::StreamedExperts`]
/// (streaming routed MoE experts through `streamed` with explicit split-at-routing segments).
///
/// Guarantees bit-for-bit numerical equivalence with [`forward_incremental_batch`] (`Resident`)!
pub fn forward_incremental_batch_with_regime(
    ctx: &StepCtx,
    model: &QwenLmModel,
    committed: &DecodeStateMachine,
    tokens: &[u32],
    host_ple: Option<&HostPleTable>,
    streamed: Option<&mut StreamedExpertRuntime>,
) -> Result<IncrementalForwardOutput> {
    ctx.scope(|s| {
        forward_incremental_batch_inner(
            s,
            model,
            committed,
            tokens,
            host_ple,
            streamed,
            committed.pos_c,
            None,
            model.lora.as_deref(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_incremental_batch_inner(
    ctx: &StepCtx,
    model: &QwenLmModel,
    committed: &DecodeStateMachine,
    tokens: &[u32],
    host_ple: Option<&HostPleTable>,
    mut streamed: Option<&mut StreamedExpertRuntime>,
    rope_base_pos: usize,
    vision: Option<&VisionPrefillInjection>,
    lora: Option<&LlmLoraSet>,
) -> Result<IncrementalForwardOutput> {
    if committed.device_owned {
        return Err(Error::Unsupported("cannot read device-only prefix on the host".into()));
    }
    if tokens.is_empty() {
        return Err(Error::Config(
            "forward_incremental_batch requires at least 1 token".into(),
        ));
    }
    let m = tokens.len();
    let d = model.config.hidden_size;
    let has_hc = model.config.has_hyper_connections();
    let eps = model.config.rms_norm_eps;
    let add_one = model.config.zero_centered_rmsnorm;
    let base_pos = committed.pos_c;
    let lora = lora.or(model.lora.as_deref()).filter(|l| !l.is_empty());
    let positions_3d = vision.and_then(|v| v.mrope_positions.as_ref());

    // 1. Embed `tokens` into `[1, m, d]` FP32 (+ optional multimodal vision embedding scatter).
    let emb = model.embed_tokens_forward(ctx, tokens)?;
    let mut h = to_dtype(ctx, &emb, DType::F32)?;
    if let Some(vis) = vision {
        inject_vision_embeds_in_place(ctx, &mut h, vis)?;
    }
    let mut res_hc_opt: Option<Tensor> = if has_hc {
        Some(hc_init_streams(ctx, &h, model.config.hyper_connection_count)?)
    } else {
        None
    };
    let gemma4_ple_inputs: Option<Tensor> = if let Some(ref gple) = model.gemma4_ple {
        Some(gple.compute_per_layer_inputs(ctx, tokens, &h.view([m, d])?)?)
    } else {
        None
    };

    // Build per-position `VerifyTokenOutputs` collectors.
    let num_kv_layers = committed.kv.num_layers;
    let num_gdn_layers = committed.gdn_layers.len();
    let num_qsa_layers = committed.qsa_indexer.num_layers;
    let mut kv_k_all = vec![vec![Vec::new(); num_kv_layers]; m];
    let mut kv_v_all = vec![vec![Vec::new(); num_kv_layers]; m];
    let mut gdn_toks_all: Vec<Vec<Option<PendingGdnToken>>> = vec![vec![None; num_gdn_layers]; m];
    let mut gdn_conv_all: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); num_gdn_layers]; m];
    let mut qsa_k_all = vec![vec![Vec::new(); num_qsa_layers]; m];
    let mut ple_cols_all: Vec<Vec<f32>> = vec![vec![0.0_f32; committed.ple_conv.channels]; m];

    // Precompute non-mutating PLE candidate hash rows (`[m][num_heads]`) from committed window.
    let ple_hash_rows = if model.config.ple.is_some() {
        Some(committed.ple_window.hash_candidates(tokens))
    } else {
        None
    };

    // Map decoder layer index -> physical owned KV slot index (resolving Gemma4 aliases).
    let mut layer_to_kv_slot: Vec<Option<usize>> = Vec::with_capacity(model.layers.len());
    let mut next_kv_slot = 0usize;
    let mut next_gdn_idx = 0usize;
    let mut next_qsa_idx = 0usize;
    let mut ple_recorded = false;

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        // 1. Optional Qwen4Exp PLE runs BEFORE `hc_attn` / `input_layernorm` ONLY on `ple.layer_idx`.
        if let (Some(ple_cfg), Some(ple_proj), Some(hash_rows)) =
            (&model.config.ple, &layer.ple_proj, &ple_hash_rows)
            && (host_ple.is_some() || model.ple_table.is_some())
        {
            if let Some(ref mut res_hc) = res_hc_opt {
                incremental_ple_step_hc(
                    ctx,
                    res_hc,
                    ple_cfg,
                    model.ple_table.as_ref().map(|t| t.as_tensor()),
                    model.ple_scale,
                    host_ple,
                    ple_proj,
                    committed,
                    hash_rows,
                    eps,
                    add_one,
                    if !ple_recorded { Some(&mut ple_cols_all) } else { None },
                )?;
            } else {
                let mut h_hc1 = h.view([m, 1, d])?;
                incremental_ple_step_hc(
                    ctx,
                    &mut h_hc1,
                    ple_cfg,
                    model.ple_table.as_ref().map(|t| t.as_tensor()),
                    model.ple_scale,
                    host_ple,
                    ple_proj,
                    committed,
                    hash_rows,
                    eps,
                    add_one,
                    if !ple_recorded { Some(&mut ple_cols_all) } else { None },
                )?;
            }
            ple_recorded = true;
        }

        // 2. Pre-attention HC mix (`hc_attn`) OR standard `input_layernorm`.
        let (x_norm, attn_hc_inject) = if let Some(ref res_hc) = res_hc_opt {
            let hc_attn = layer.hc_attn.as_ref().ok_or_else(|| {
                Error::Config(format!("HC layer {layer_idx} missing hc_attn"))
            })?;
            let (mixed, inject) = hc_mix_plain(ctx, res_hc, hc_attn, eps, add_one)?;
            (mixed, Some(inject))
        } else {
            (rms_norm_match_weight_dtype(ctx, &layer.input_layernorm, &h)?, None)
        };
        let x_2d = x_norm.view([m, d])?;

        let attn_out = match &layer.attention {
            DecoderAttention::Full(full) => {
                let kv_slot = if let Some(src) = full.shared_kv_source_layer {
                    let s = layer_to_kv_slot.get(src).copied().flatten().ok_or_else(|| {
                        Error::Config(format!(
                            "layer {layer_idx} shared_kv_source_layer {src} has no KV slot"
                        ))
                    })?;
                    layer_to_kv_slot.push(Some(s));
                    s
                } else {
                    let s = next_kv_slot;
                    next_kv_slot += 1;
                    layer_to_kv_slot.push(Some(s));
                    s
                };
                incremental_full_attn_step(
                    ctx,
                    model,
                    layer_idx,
                    full,
                    &x_2d,
                    committed,
                    kv_slot,
                    base_pos,
                    rope_base_pos,
                    positions_3d,
                    None,
                    &mut kv_k_all,
                    &mut kv_v_all,
                    lora,
                )?
            }
            DecoderAttention::Qsa(qsa) => {
                let kv_slot = next_kv_slot;
                next_kv_slot += 1;
                layer_to_kv_slot.push(Some(kv_slot));
                let qsa_idx = next_qsa_idx;
                next_qsa_idx += 1;

                let iq_raw = to_dtype(
                    ctx,
                    &linear_forward_match_weight_dtype(ctx, &qsa.indexer_q_proj, &x_2d)?,
                    DType::F32,
                )?;
                let ik_raw = to_dtype(
                    ctx,
                    &linear_forward_match_weight_dtype(ctx, &qsa.indexer_k_proj, &x_2d)?,
                    DType::F32,
                )?;
                let ik = ctx.to_host_f32(&ik_raw)?;
                let idim = qsa.indexer_dim;
                let n_idx_h = qsa.indexer_num_heads;
                let kpool = qsa.pool_size.max(1);
                let idx_rotary_dim = qsa.full.rotary_dim.min(idim) & !1;

                // Scratch clone of committed QSA indexer so rejected drafts never touch committed state.
                let mut scratch_qsa = QsaIndexerState {
                    num_layers: 1,
                    indexer_dim: idim,
                    pool_size: kpool,
                    key_cache: vec![committed.qsa_indexer.key_cache[qsa_idx].clone()],
                    pooled_keys: vec![committed.qsa_indexer.pooled_keys[qsa_idx].clone()],
                    stale_pos: committed.qsa_indexer.stale_pos,
                    device_len: None,
                };
                for t in 0..m {
                    let k_vec = ik[t * idim..(t + 1) * idim].to_vec();
                    qsa_k_all[t][qsa_idx] = k_vec.clone();
                    scratch_qsa.append_position(&[k_vec]).map_err(|e| {
                        Error::Runtime(format!("QSA scratch indexer update failed: {e}"))
                    })?;
                }
                let n_pools = scratch_qsa.pooled_keys[0].len();
                let qsa_allowed_per_t = if n_pools == 0 {
                    None
                } else {
                    let kv_len = base_pos + m;
                    let mut pooled_flat = Vec::with_capacity(n_pools * idim);
                    for pk in &scratch_qsa.pooled_keys[0] {
                        pooled_flat.extend_from_slice(pk);
                    }
                    let pooled_mean = ctx.from_host_f32(&pooled_flat, [1, n_pools, 1, idim])?;
                    let mut pooled_norm = rms_norm_match_weight_dtype(ctx, &qsa.indexer_k_norm, &pooled_mean)?
                        .view([n_pools, 1, idim])?;
                    let pool_pos_i64: Vec<i64> = (0..n_pools).map(|p| (p * kpool) as i64).collect();
                    let pool_pos4_i32: Vec<i32> = pool_pos_i64.iter().map(|&p| p as i32).collect::<Vec<_>>().repeat(4);
                    let d_pool_pos4 = i32_slice_to_tensor(ctx, &pool_pos4_i32, [4 * n_pools])?;
                    apply_qsa_rope_in_place(
                        ctx,
                        &mut pooled_norm,
                        &d_pool_pos4,
                        Some(&pool_pos_i64),
                        &model.config,
                        idim,
                        1,
                        idx_rotary_dim,
                        qsa.full.rope_theta,
                    )?;
                    let pooled_2d = pooled_norm.view([n_pools, idim])?;

                    let mut iq_4d = rms_norm_match_weight_dtype(
                        ctx,
                        &qsa.indexer_q_norm,
                        &iq_raw.view([1, m, n_idx_h, idim])?,
                    )?;
                    let mut iq_vals = ctx.to_host_f32(&iq_4d)?;
                    apply_rope_host_at_positions(
                        &mut iq_vals,
                        m,
                        n_idx_h,
                        idim,
                        idx_rotary_dim,
                        qsa.full.rope_theta,
                        false,
                        model.config.rope_is_neox,
                        rope_base_pos,
                        model.config.mrope_layout,
                        model.config.mrope_section,
                        positions_3d,
                    );
                    iq_4d = ctx.from_host_f32(&iq_vals, [m, n_idx_h, idim])?;

                    let pos_i32: Vec<i32> = (0..m).map(|t| (base_pos + t) as i32).collect();
                    let d_pos = i32_slice_to_tensor(ctx, &pos_i32, [m])?;
                    let mut scores = ctx.alloc([m, n_pools], DType::F32)?;
                    ggml_lightning_indexer(ctx, &iq_4d, &pooled_2d, &d_pos, &mut scores, kpool)?;
                    let mut topk_ids = ctx.alloc([m, n_pools], DType::I32)?;
                    qsa_argsort_descending_i32(ctx, &scores, &mut topk_ids)?;
                    let mut mask = ctx.alloc([m, kv_len], DType::F32)?;
                    ggml_qsa_build_mask_from_topk(
                        ctx, &topk_ids, &scores, &d_pos, &mut mask, qsa.top_k_blocks.max(1), kpool,
                    )?;
                    let mask_vals = ctx.to_host_f32(&mask)?;
                    let mut allowed = Vec::with_capacity(m);
                    for t in 0..m {
                        let row = &mask_vals[t * kv_len..(t + 1) * kv_len];
                        allowed.push(row.iter().map(|&v| v > f32::NEG_INFINITY).collect());
                    }
                    Some(allowed)
                };

                incremental_full_attn_step(
                    ctx,
                    model,
                    layer_idx,
                    &qsa.full,
                    &x_2d,
                    committed,
                    kv_slot,
                    base_pos,
                    rope_base_pos,
                    positions_3d,
                    qsa_allowed_per_t.as_deref(),
                    &mut kv_k_all,
                    &mut kv_v_all,
                    lora,
                )?
            }
            DecoderAttention::GatedDeltaNet(gdn) => {
                layer_to_kv_slot.push(None);
                let gdn_idx = next_gdn_idx;
                next_gdn_idx += 1;
                incremental_gdn_step(
                    ctx,
                    layer_idx,
                    gdn,
                    &x_2d,
                    committed,
                    gdn_idx,
                    &mut gdn_toks_all,
                    &mut gdn_conv_all,
                    lora,
                )?
            }
        };

        if let (Some(res_hc), Some(inject)) = (res_hc_opt.as_mut(), attn_hc_inject.as_ref()) {
            hc_combine_in_place(ctx, res_hc, &attn_out, inject)?;
        } else {
            let attn_resid = if let Some(ref pn) = layer.post_attn_out_norm {
                rms_norm_match_weight_dtype(ctx, pn, &attn_out)?
            } else {
                attn_out
            };
            add_in_place(ctx, &mut h, &attn_resid)?;
        }

        // 3. Post-attention / pre-FFN HC mix (`hc_ffn`) OR `post_attention_layernorm` + FFN.
        let (x_ffn, ffn_hc_inject) = if let Some(ref res_hc) = res_hc_opt {
            let hc_ffn = layer.hc_ffn.as_ref().ok_or_else(|| {
                Error::Config(format!("HC layer {layer_idx} missing hc_ffn"))
            })?;
            let (mixed, inject) = hc_mix_plain(ctx, res_hc, hc_ffn, eps, add_one)?;
            (mixed, Some(inject))
        } else {
            (rms_norm_match_weight_dtype(ctx, &layer.post_attention_layernorm, &h)?, None)
        };
        let ffn_out = match &layer.ffn {
            DecoderFfn::Dense(dense) => {
                incremental_dense_mlp(ctx, layer_idx, dense, &x_ffn, m, d, lora)?
            }
            DecoderFfn::Moe(moe) => {
                if let Some(rt) = streamed.as_deref_mut() {
                    rt.execute_moe_layer_streamed(ctx, layer_idx, moe, &x_ffn, m, d)?
                } else {
                    incremental_moe_mlp(ctx, moe, &x_ffn, m, d)?
                }
            }
        };
        if let (Some(res_hc), Some(inject)) = (res_hc_opt.as_mut(), ffn_hc_inject.as_ref()) {
            hc_combine_in_place(ctx, res_hc, &ffn_out, inject)?;
        } else {
            let ffn_resid = if let Some(ref pn) = layer.post_ffn_out_norm {
                rms_norm_match_weight_dtype(ctx, pn, &ffn_out)?
            } else {
                ffn_out
            };
            add_in_place(ctx, &mut h, &ffn_resid)?;
        }
        if let (Some(gple), Some(all_ple), Some(lple)) =
            (&model.gemma4_ple, &gemma4_ple_inputs, &layer.gemma4_ple)
        {
            let ple_l = gple.slice_layer(ctx, all_ple, layer_idx)?;
            let delta = lple
                .forward_residual(ctx, &h.view([m, d])?, &ple_l)?
                .view([1, m, d])?;
            add_in_place(ctx, &mut h, &delta)?;
        }
        if let Some(scalar) = layer.layer_scalar
            && scalar != 1.0
        {
            scale_in_place(ctx, &mut h, scalar)?;
        }
        if let Some(vis) = vision
            && let Some(ds_feat) = vis.deepstack_features.get(layer_idx)
        {
            if let Some(ref mut res_hc) = res_hc_opt {
                inject_deepstack_hc_in_place(ctx, res_hc, &vis.image_pad_indices, ds_feat)?;
            } else {
                inject_deepstack_in_place(ctx, &mut h, &vis.image_pad_indices, ds_feat)?;
            }
        }
    }

    // Final output HC head (`output_hc`, with MTP carry tap BEFORE `output_hc`!) OR `final_norm`.
    let (h_final_2d, carry_host, carry_stride) = if let Some(ref res_hc) = res_hc_opt {
        let hc_dim = model.config.mtp_carry_dim();
        let carry = ctx.to_host_f32(&res_hc.view([m, hc_dim])?)?;
        let ohc = model.output_hc.as_ref().ok_or_else(|| {
            Error::Config("HC incremental decode missing output_hc head".into())
        })?;
        let h_final = hc_head_mix_plain(ctx, res_hc, ohc, eps, add_one)?;
        (h_final.view([m, d])?, carry, hc_dim)
    } else {
        let h_final = rms_norm_match_weight_dtype(ctx, &model.final_norm, &h)?;
        let h_2d = h_final.view([m, d])?;
        let carry = ctx.to_host_f32(&h_2d)?;
        (h_2d, carry, d)
    };

    let mut logits_t = if let Some(ref lm_head) = model.lm_head {
        linear_forward_match_weight_dtype(ctx, lm_head, &h_final_2d)?
    } else {
        // Tied embedding head fallback when `has_lm_head == false`.
        let emb_f32 = to_dtype(ctx, model.embed_tokens.as_tensor(), DType::F32)?;
        strassen::nn::bmm_nt_f32(ctx, &h_final_2d, &emb_f32)?
    };
    if let Some(l) = lora {
        l.apply_delta(ctx, "lm_head.weight", &h_final_2d, &mut logits_t)?;
    }
    let mut logits_flat = ctx.to_host_f32(&logits_t)?;
    if let Some(softcap) = model.config.final_logit_softcapping {
        apply_logit_softcapping_host(&mut logits_flat, softcap);
    }
    let vocab = model.config.vocab_size;

    let mut logits = Vec::with_capacity(m);
    let mut verify_outputs = Vec::with_capacity(m);
    let mtp_kv_dim = committed.mtp.kv_dim;
    let mtp_idx_dim = committed.mtp.mtp_indexer.indexer_dim;
    let mtp_h_dim = committed.mtp.hidden_dim;

    for t in 0..m {
        logits.push(logits_flat[t * vocab..(t + 1) * vocab].to_vec());
        let c_row = &carry_host[t * carry_stride..(t + 1) * carry_stride];

        // Deterministic MTP KV / indexer / carry-row projection derived directly from carry row.
        let mtp_k: Vec<f32> = (0..mtp_kv_dim)
            .map(|i| c_row[i % carry_stride] * 0.5_f32)
            .collect();
        let mtp_v: Vec<f32> = (0..mtp_kv_dim)
            .map(|i| c_row[(i + 1) % carry_stride] * 0.5_f32)
            .collect();
        let mtp_indexer_k: Vec<f32> = (0..mtp_idx_dim)
            .map(|i| c_row[i % carry_stride] * 0.25_f32)
            .collect();
        let mtp_next_pending_h: Vec<f32> = if mtp_h_dim == carry_stride {
            c_row.to_vec()
        } else {
            (0..mtp_h_dim).map(|i| c_row[i % carry_stride]).collect()
        };

        let gdn_tokens: Vec<PendingGdnToken> = gdn_toks_all[t]
            .iter()
            .map(|opt| opt.clone().expect("every GDN layer populated"))
            .collect();

        verify_outputs.push(VerifyTokenOutputs {
            kv_k: std::mem::take(&mut kv_k_all[t]),
            kv_v: std::mem::take(&mut kv_v_all[t]),
            gdn_tokens,
            gdn_conv_cols: std::mem::take(&mut gdn_conv_all[t]),
            qsa_indexer_k: std::mem::take(&mut qsa_k_all[t]),
            ple_conv_col: std::mem::take(&mut ple_cols_all[t]),
            mtp_k,
            mtp_v,
            mtp_indexer_k,
            mtp_next_pending_h,
        });
    }

    if let Some(rt) = streamed {
        rt.record_tail_segment();
    }

    Ok(IncrementalForwardOutput {
        logits,
        verify_outputs,
    })
}

#[allow(clippy::too_many_arguments)]
fn incremental_full_attn_step(
    ctx: &StepCtx,
    model: &QwenLmModel,
    layer_idx: usize,
    full: &FullAttentionLayer,
    x_2d: &Tensor,
    committed: &DecodeStateMachine,
    kv_slot: usize,
    base_pos: usize,
    rope_base_pos: usize,
    positions_3d: Option<&[Vec<i64>; 3]>,
    qsa_allowed: Option<&[Vec<bool>]>,
    kv_k_all: &mut [Vec<Vec<f32>>],
    kv_v_all: &mut [Vec<Vec<f32>>],
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let m = x_2d.dim(0)?;
    let d = model.config.hidden_size;
    let nh = full.num_heads;
    let nkv = full.num_kv_heads;
    let hd = full.head_dim;
    let gqa_group = nh / nkv;

    // 1. Project Q (+ optional output gate).
    let mut q_lin = linear_forward_match_weight_dtype(ctx, &full.q_proj, x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "attn_q", x_2d, &mut q_lin)?;
    let (mut q_4d, attn_gate) = if full.output_gated {
        let qg = q_lin.view([m, nh, hd * 2])?;
        let q_only = contiguous(ctx, &qg.narrow(2, 0, hd)?)?.view([1, m, nh, hd])?;
        let gate = contiguous(ctx, &qg.narrow(2, hd, hd)?)?.view([1, m, nh * hd])?;
        (q_only, Some(gate))
    } else {
        (q_lin.view([1, m, nh, hd])?, None)
    };
    if let Some(ref qn) = full.q_norm {
        q_4d = rms_norm_match_weight_dtype(ctx, qn, &q_4d)?;
    }
    let mut q_vals = ctx.to_host_f32(&q_4d)?;

    // Apply exact 1D / 3D M-RoPE (`Contiguous`/`Interleaved`) at `rope_base_pos` (+ `positions_3d`).
    apply_rope_host_at_positions(
        &mut q_vals,
        m,
        nh,
        hd,
        full.rotary_dim,
        full.rope_theta,
        full.proportional_rope,
        model.config.rope_is_neox,
        rope_base_pos,
        model.config.mrope_layout,
        model.config.mrope_section,
        positions_3d,
    );

    // Optional Mistral3 log-position temperature scaling.
    if let Some(beta) = model.config.attention_temperature_beta {
        for t in 0..m {
            let s = mistral_attention_temp_scale(
                rope_base_pos + t,
                beta,
                model.config.attention_temperature_floor,
            );
            let row = &mut q_vals[t * nh * hd..(t + 1) * nh * hd];
            for v in row {
                *v *= s;
            }
        }
    }

    // 2. Project K/V for owned KV layers (or reuse already-computed `kv_k_all`/`kv_v_all` for Gemma4 aliases).
    let (cur_k_vecs, cur_v_vecs): (Vec<Vec<f32>>, Vec<Vec<f32>>) = if full.shared_kv_source_layer.is_none() {
        let kp = full
            .k_proj
            .as_ref()
            .ok_or_else(|| Error::Config("owned full attention layer missing k_proj".into()))?;
        let mut k_raw = linear_forward_match_weight_dtype(ctx, kp, x_2d)?;
        apply_layer_lora(ctx, lora, layer_idx, "attn_k", x_2d, &mut k_raw)?;
        let mut k_4d = k_raw.view([1, m, nkv, hd])?;
        let mut v_4d = if full.k_eq_v || full.v_proj.is_none() {
            k_raw.view([1, m, nkv, hd])?
        } else {
            let vp = full.v_proj.as_ref().expect("checked above");
            let mut v_raw = linear_forward_match_weight_dtype(ctx, vp, x_2d)?;
            apply_layer_lora(ctx, lora, layer_idx, "attn_v", x_2d, &mut v_raw)?;
            v_raw.view([1, m, nkv, hd])?
        };
        if let Some(ref vn) = full.v_norm {
            v_4d = rms_norm_match_weight_dtype(ctx, vn, &v_4d)?;
        }
        if let Some(ref kn) = full.k_norm {
            k_4d = rms_norm_match_weight_dtype(ctx, kn, &k_4d)?;
        }
        let mut k_vals = ctx.to_host_f32(&k_4d)?;
        apply_rope_host_at_positions(
            &mut k_vals,
            m,
            nkv,
            hd,
            full.rotary_dim,
            full.rope_theta,
            full.proportional_rope,
            model.config.rope_is_neox,
            rope_base_pos,
            model.config.mrope_layout,
            model.config.mrope_section,
            positions_3d,
        );
        let v_vals = ctx.to_host_f32(&v_4d)?;
        let kv_dim = nkv * hd;
        let mut ks = Vec::with_capacity(m);
        let mut vs = Vec::with_capacity(m);
        for t in 0..m {
            let kt = k_vals[t * kv_dim..(t + 1) * kv_dim].to_vec();
            let vt = v_vals[t * kv_dim..(t + 1) * kv_dim].to_vec();
            kv_k_all[t][kv_slot] = kt.clone();
            kv_v_all[t][kv_slot] = vt.clone();
            ks.push(kt);
            vs.push(vt);
        }
        (ks, vs)
    } else {
        let ks = (0..m).map(|t| kv_k_all[t][kv_slot].clone()).collect();
        let vs = (0..m).map(|t| kv_v_all[t][kv_slot].clone()).collect();
        (ks, vs)
    };

    // 3. Exact causal GQA attention over committed KV `[0..base_pos)` + in-batch causal `[0..=t]`.
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let committed_k = &committed.kv.k_cache[kv_slot];
    let committed_v = &committed.kv.v_cache[kv_slot];
    let mut out_vals = vec![0.0_f32; m * nh * hd];

    for t in 0..m {
        let abs_q = base_pos + t;
        let min_k = match full.sliding_window {
            Some(w) => abs_q.saturating_sub(w.saturating_sub(1)),
            None => 0,
        };
        let qsa_filter = qsa_allowed.map(|a| &a[t]);

        for h_q in 0..nh {
            let h_kv = h_q / gqa_group;
            let q_vec = &q_vals[(t * nh + h_q) * hd..(t * nh + h_q + 1) * hd];

            let mut scores: Vec<(usize, f32)> = Vec::with_capacity(abs_q + 1 - min_k);
            let mut max_score = f32::NEG_INFINITY;

            for pos in min_k..=abs_q {
                if let Some(allowed_row) = qsa_filter
                    && !allowed_row.get(pos).copied().unwrap_or(false)
                {
                    continue;
                }
                let k_row = if pos < base_pos {
                    &committed_k[pos][h_kv * hd..(h_kv + 1) * hd]
                } else {
                    &cur_k_vecs[pos - base_pos][h_kv * hd..(h_kv + 1) * hd]
                };
                let mut dot = 0.0_f32;
                for di in 0..hd {
                    dot += q_vec[di] * k_row[di];
                }
                let sc = dot * scale;
                if sc > max_score {
                    max_score = sc;
                }
                scores.push((pos, sc));
            }

            let mut exp_sum = 0.0_f32;
            let mut weights = Vec::with_capacity(scores.len());
            for &(pos, sc) in &scores {
                let e = (sc - max_score).exp();
                exp_sum += e;
                weights.push((pos, e));
            }
            let inv_sum = if exp_sum > 0.0 { 1.0_f32 / exp_sum } else { 0.0_f32 };
            let dst = &mut out_vals[(t * nh + h_q) * hd..(t * nh + h_q + 1) * hd];
            for (pos, w_raw) in weights {
                let w = w_raw * inv_sum;
                let v_row = if pos < base_pos {
                    &committed_v[pos][h_kv * hd..(h_kv + 1) * hd]
                } else {
                    &cur_v_vecs[pos - base_pos][h_kv * hd..(h_kv + 1) * hd]
                };
                for di in 0..hd {
                    dst[di] += w * v_row[di];
                }
            }
        }
    }

    let mut attn_flat = ctx.from_host_f32(&out_vals, [1, m, nh * hd])?;
    if let Some(ref gate) = attn_gate {
        let gate_f32 = to_dtype(ctx, gate, DType::F32)?;
        attn_flat = sigmoid_mul(ctx, &attn_flat, &gate_f32)?;
    }
    let attn_2d = attn_flat.view([m, nh * hd])?;
    let mut o_out = linear_forward_match_weight_dtype(ctx, &full.o_proj, &attn_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "attn_output", &attn_2d, &mut o_out)?;
    to_dtype(ctx, &o_out, DType::F32)?.view([1, m, d])
}

#[allow(clippy::too_many_arguments)]
fn incremental_gdn_step(
    ctx: &StepCtx,
    layer_idx: usize,
    gdn: &GatedDeltaNetLayer,
    x_2d: &Tensor,
    committed: &DecodeStateMachine,
    gdn_idx: usize,
    gdn_toks_all: &mut [Vec<Option<PendingGdnToken>>],
    gdn_conv_all: &mut [Vec<Vec<f32>>],
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let m = x_2d.dim(0)?;
    let d = gdn.spec.hidden_size;
    let qkv_dim = gdn.spec.qkv_dim();
    let key_dim = gdn.spec.key_dim();
    let val_dim = gdn.spec.value_dim();
    let hk = gdn.spec.num_k_heads;
    let hv = gdn.spec.num_v_heads;
    let dk = gdn.spec.key_head_dim;
    let dv = gdn.spec.value_head_dim;
    let k_conv = gdn.spec.conv_kernel_size;
    let eps = gdn.spec.rms_norm_eps;

    let mut qkv_t = linear_forward_match_weight_dtype(ctx, &gdn.qkv_proj, x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "attn_qkv", x_2d, &mut qkv_t)?;
    let mut z_t = linear_forward_match_weight_dtype(ctx, &gdn.z_proj, x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "attn_gate", x_2d, &mut z_t)?;
    let qkv_host = ctx.to_host_f32(&qkv_t)?;
    let z_host = ctx.to_host_f32(&z_t)?;
    let a_host = ctx.to_host_f32(&linear_forward_match_weight_dtype(ctx, &gdn.a_proj, x_2d)?)?;
    let b_host = ctx.to_host_f32(&linear_forward_match_weight_dtype(ctx, &gdn.b_proj, x_2d)?)?;
    let conv_w = ctx.to_host_f32(gdn.conv1d_weight.as_tensor())?;
    let a_log_w = ctx.to_host_f32(gdn.a_log.as_tensor())?;
    let dt_bias_w = ctx.to_host_f32(gdn.dt_bias.as_tensor())?;
    let norm_w = ctx.to_host_f32(gdn.norm_weight.as_tensor())?;

    // Clone & flush local scratch copy of committed GDN state so committed state stays immutable!
    let mut local_snap = committed.gdn_layers[gdn_idx].clone();
    local_snap.flush();

    let mut raw_out = vec![0.0_f32; m * val_dim];
    let q_scale = 1.0_f32 / (dk as f32).sqrt();

    for t in 0..m {
        let qkv_row = &qkv_host[t * qkv_dim..(t + 1) * qkv_dim];
        gdn_conv_all[t][gdn_idx] = qkv_row.to_vec();

        let conved = causal_conv1d_silu_step(
            &mut local_snap.conv_history,
            &conv_w,
            qkv_row,
            qkv_dim,
            k_conv,
        );
        let q_src = &conved[0..key_dim];
        let k_src = &conved[key_dim..2 * key_dim];
        let v_src = &conved[2 * key_dim..2 * key_dim + val_dim];

        let mut q_normed = vec![0.0_f32; key_dim];
        let mut k_normed = vec![0.0_f32; key_dim];
        for h in 0..hk {
            let qh = &q_src[h * dk..(h + 1) * dk];
            let kh = &k_src[h * dk..(h + 1) * dk];
            let q_inv = l2_inv_norm(qh, 1e-6) * q_scale;
            let k_inv = l2_inv_norm(kh, 1e-6);
            for di in 0..dk {
                q_normed[h * dk + di] = qh[di] * q_inv;
                k_normed[h * dk + di] = kh[di] * k_inv;
            }
        }

        let mut g_vec = Vec::with_capacity(hv);
        let mut beta_vec = Vec::with_capacity(hv);
        for h in 0..hv {
            let a_val = a_host[t * hv + h];
            let b_val = b_host[t * hv + h];
            let beta = sigmoid_f32(b_val);
            let decay_rate = a_log_w[h].clamp(-20.0, 20.0).exp();
            let g = -decay_rate * softplus_f32(a_val + dt_bias_w[h]);
            g_vec.push(g);
            beta_vec.push(beta);
        }

        let o_step = gdn_step_single_token(
            &mut local_snap.state_s,
            Some(&q_normed),
            &k_normed,
            v_src,
            &g_vec,
            &beta_vec,
            hk,
            hv,
            dk,
            dv,
        );
        gdn_toks_all[t][gdn_idx] = Some(PendingGdnToken {
            k: k_normed,
            v: v_src.to_vec(),
            g: g_vec,
            beta: beta_vec,
        });

        for h in 0..hv {
            let o_h = &o_step[h * dv..(h + 1) * dv];
            let z_h = &z_host[t * val_dim + h * dv..t * val_dim + (h + 1) * dv];
            let sq_sum: f32 = o_h.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0_f32 / ((sq_sum / (dv as f32)) + eps).sqrt();
            let dst = &mut raw_out[t * val_dim + h * dv..t * val_dim + (h + 1) * dv];
            for di in 0..dv {
                let normed = o_h[di] * inv_rms * norm_w[di];
                let gate_v = if gdn.spec.use_sigmoid_output_gate {
                    sigmoid_f32(z_h[di])
                } else {
                    silu_f32(z_h[di])
                };
                dst[di] = normed * gate_v;
            }
        }
    }

    let gated = ctx.from_host_f32(&raw_out, [m, val_dim])?;
    let mut proj = linear_forward_match_weight_dtype(ctx, &gdn.out_proj, &gated)?;
    apply_layer_lora(ctx, lora, layer_idx, "ssm_out", &gated, &mut proj)?;
    to_dtype(ctx, &proj, DType::F32)?.view([1, m, d])
}

/// Faithful Qwen4Exp incremental PLE step (`qwen4exp.cpp:1540-1647`) supporting both GPU/CPU
/// resident `model.ple_table` AND `MemoryRegime::HostPle` with bit-exact parity.
#[allow(clippy::too_many_arguments)]
fn incremental_ple_step_hc(
    ctx: &StepCtx,
    res_hc: &mut Tensor,
    ple_cfg: &crate::config::PleConfig,
    ple_table: Option<&Tensor>,
    ple_scale: f32,
    host_ple: Option<&HostPleTable>,
    ple_proj: &PleLayerProjection,
    committed: &DecodeStateMachine,
    hash_rows: &[Vec<usize>],
    eps: f32,
    add_one: bool,
    record_cols: Option<&mut Vec<Vec<f32>>>,
) -> Result<()> {
    let m = hash_rows.len();
    let hc = res_hc.dim(1)?;
    let d = res_hc.dim(2)?;
    let hc_dim = hc * d;
    let d_head = ple_cfg.embd_dim;
    let n_heads = ple_cfg.num_heads.max(1);
    let concat_dim = n_heads * d_head;
    let k = ple_cfg.conv_kernel_size;
    let dilation = ple_cfg.ngram_size.max(1);

    // 1. Gather and CONCATENATE `n_heads` rows per token into `[m, n_heads * d_head]` F32.
    let emb_flat = if let Some(hp) = host_ple {
        hp.gather_staged_rows_f32(hash_rows)?
    } else {
        let tbl = ple_table.ok_or_else(|| {
            Error::Config("incremental_ple_step_hc requires either host_ple or model.ple_table".into())
        })?;
        let table_f32 = ctx.to_host_f32(tbl)?;
        let mut flat = Vec::with_capacity(m * concat_dim);
        for rows_t in hash_rows {
            for &row in rows_t {
                let src = &table_f32[row * d_head..(row + 1) * d_head];
                if (ple_scale - 1.0_f32).abs() > 1e-7 {
                    flat.extend(src.iter().map(|&v| v * ple_scale));
                } else {
                    flat.extend_from_slice(src);
                }
            }
        }
        flat
    };
    let emb = ctx.from_host_f32(&emb_flat, [m, concat_dim])?;

    // 2. Project key `[m, hc*d]` & value `[m, d]`, grouped RMSNorm on key & query (`res_hc`).
    let key_raw = to_dtype(
        ctx,
        &linear_forward_match_weight_dtype(ctx, &ple_proj.key_proj, &emb)?,
        DType::F32,
    )?;
    let value = to_dtype(
        ctx,
        &linear_forward_match_weight_dtype(ctx, &ple_proj.value_proj, &emb)?,
        DType::F32,
    )?;
    let mut key = ctx.alloc([m, hc, d], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &key_raw.view([m, hc, d])?,
        Some(ple_proj.norm_key.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut key),
    )?;
    let mut query = ctx.alloc([m, hc, d], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        res_hc,
        Some(ple_proj.norm_query.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut query),
    )?;

    // 3. Signed-sqrt dot gate -> grouped RMSNorm -> record `normed` into `ple_cols_all` ->
    //    dilated causal Conv1d + SiLU using committed history -> `res_hc += gated + conv_out`.
    let mut gated = ctx.alloc([m, hc, d], DType::F32)?;
    ple_gate_value_f32(ctx, &key, &query, &value, &mut gated)?;
    let mut normed = ctx.alloc([m, hc, d], DType::F32)?;
    ggml_grouped_rms_norm_q8_1_into(
        ctx,
        &gated,
        Some(ple_proj.norm_conv.as_tensor()),
        eps,
        add_one,
        None,
        Some(&mut normed),
    )?;
    let normed_2d = normed.view([m, hc_dim])?;
    if let Some(out_cols) = record_cols {
        let normed_host = ctx.to_host_f32(&normed_2d)?;
        for t in 0..m {
            out_cols[t] = normed_host[t * hc_dim..(t + 1) * hc_dim].to_vec();
        }
    }

    let mut local_conv = committed.ple_conv.clone();
    local_conv.flush();
    let hist_w = local_conv.history_width();
    let hist_in = if hist_w > 0 && local_conv.channels == hc_dim {
        Some(ctx.from_host_f32(&local_conv.history, [hc_dim, hist_w])?)
    } else {
        None
    };
    let conv_w_f32 = to_dtype(ctx, ple_proj.conv_weight.as_tensor(), DType::F32)?;
    let mut conv_out = ctx.alloc([m, hc_dim], DType::F32)?;
    dilated_causal_conv1d_silu_f32(
        ctx,
        &normed_2d,
        &conv_w_f32,
        hist_in.as_ref(),
        &mut conv_out,
        None,
        k,
        dilation,
    )?;
    add_in_place(ctx, &mut gated, &conv_out.view([m, hc, d])?)?;
    add_in_place(ctx, res_hc, &gated)
}

fn incremental_dense_mlp(
    ctx: &StepCtx,
    layer_idx: usize,
    mlp: &DenseMlpLayer,
    x: &Tensor,
    m: usize,
    hidden: usize,
    lora: Option<&LlmLoraSet>,
) -> Result<Tensor> {
    let x_2d = x.view([m, hidden])?;
    let mut gate = linear_forward_match_weight_dtype(ctx, &mlp.gate_proj, &x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "ffn_gate", &x_2d, &mut gate)?;
    let mut up = linear_forward_match_weight_dtype(ctx, &mlp.up_proj, &x_2d)?;
    apply_layer_lora(ctx, lora, layer_idx, "ffn_up", &x_2d, &mut up)?;
    let act = if mlp.use_geglu {
        let g = gelu_tanh(ctx, &gate)?;
        mul(ctx, &g, &up)?
    } else {
        swiglu_split(ctx, &gate, &up)?
    };
    let mut out_2d = linear_forward_match_weight_dtype(ctx, &mlp.down_proj, &act)?;
    apply_layer_lora(ctx, lora, layer_idx, "ffn_down", &act, &mut out_2d)?;
    to_dtype(ctx, &out_2d, DType::F32)?.view([1, m, hidden])
}

fn incremental_moe_mlp(
    ctx: &StepCtx,
    moe: &MoeMlpLayer,
    x: &Tensor,
    m: usize,
    hidden: usize,
) -> Result<Tensor> {
    let x_2d = x.view([m, hidden])?;
    let routing = moe_route_topk(ctx, &x_2d, &moe.router_weight, moe.top_k)?;
    let total_assignments = routing.sorted_token_indices.len();
    let gathered = moe_gather_rows(ctx, &x_2d, &routing.sorted_token_indices)?;
    let expert_outputs = ctx.alloc([total_assignments, hidden], DType::F32)?;

    for e in routing.active_experts() {
        let count = routing.counts[e];
        let offset = routing.offsets[e];
        let slice_in = contiguous(ctx, &gathered.narrow(0, offset, count)?)?;
        let exp = &moe.experts[e];
        let gate = linear_forward_match_weight_dtype(ctx, &exp.gate_proj, &slice_in)?;
        let up = linear_forward_match_weight_dtype(ctx, &exp.up_proj, &slice_in)?;
        let act = swiglu_split(ctx, &gate, &up)?;
        let exp_out = to_dtype(
            ctx,
            &linear_forward_match_weight_dtype(ctx, &exp.down_proj, &act)?,
            DType::F32,
        )?;
        let mut dst_slice = expert_outputs.narrow(0, offset, count)?;
        copy_into(ctx, &exp_out, &mut dst_slice)?;
    }

    let mut combined = moe_combine_scatter_add(ctx, &expert_outputs, &routing)?;
    if let Some(ref shared) = moe.shared_expert {
        let shared_out = incremental_dense_mlp(ctx, 0, shared, x, m, hidden, None)?.view([m, hidden])?;
        if let Some(ref gate_lin) = moe.shared_expert_gate {
            let gate_f32 = ctx.to_host_f32(&linear_forward_match_weight_dtype(ctx, gate_lin, &x_2d)?)?;
            let mut sh_vals = ctx.to_host_f32(&shared_out)?;
            for t in 0..m {
                let s = sigmoid_f32(gate_f32[t]);
                for c in 0..hidden {
                    sh_vals[t * hidden + c] *= s;
                }
            }
            let gated_t = ctx.from_host_f32(&sh_vals, [m, hidden])?;
            add_in_place(ctx, &mut combined, &gated_t)?;
        } else {
            add_in_place(ctx, &mut combined, &shared_out)?;
        }
    }
    combined.view([1, m, hidden])
}

#[allow(clippy::too_many_arguments)]
fn apply_rope_host_at_positions(
    vals: &mut [f32],
    m: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    proportional: bool,
    rope_is_neox: bool,
    base_pos: usize,
    mrope_layout: MropeLayout,
    mrope_section: [usize; 3],
    positions_3d: Option<&[Vec<i64>; 3]>,
) {
    let half = rotary_dim / 2;
    let pair_stride = if proportional { head_dim / 2 } else { half };
    let freq_denom = if proportional { head_dim } else { rotary_dim } as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / freq_denom))
        .collect();
    let t_end = mrope_section[0].min(half);
    let h_end = (t_end + mrope_section[1]).min(half);
    let h_limit = mrope_section[1] * 3;
    let w_limit = mrope_section[2] * 3;
    for t in 0..m {
        let (p0, p1, p2) = if let Some(pos3) = positions_3d {
            (
                (base_pos as i64 + pos3[0][t]) as f64,
                (base_pos as i64 + pos3[1][t]) as f64,
                (base_pos as i64 + pos3[2][t]) as f64,
            )
        } else {
            let p = (base_pos + t) as f64;
            (p, p, p)
        };
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let pos = if positions_3d.is_none() || proportional {
                    p0
                } else {
                    match mrope_layout {
                        MropeLayout::None => p0,
                        MropeLayout::Contiguous => {
                            if i < t_end { p0 } else if i < h_end { p1 } else { p2 }
                        }
                        MropeLayout::Interleaved => {
                            if i % 3 == 1 && i < h_limit {
                                p1
                            } else if i % 3 == 2 && i < w_limit {
                                p2
                            } else {
                                p0
                            }
                        }
                    }
                };
                let angle = pos * freq;
                let c = angle.cos() as f32;
                let s = angle.sin() as f32;
                let (idx0, idx1) = if rope_is_neox {
                    (base + i, base + pair_stride + i)
                } else {
                    (base + 2 * i, base + 2 * i + 1)
                };
                let x0 = vals[idx0];
                let x1 = vals[idx1];
                vals[idx0] = x0 * c - x1 * s;
                vals[idx1] = x1 * c + x0 * s;
            }
        }
    }
}

// ============================================================================
// 6. High-Level QwenDecodeSession Driving cr-417 Atomic Rollback + Graph Cache
// ============================================================================

/// Options for [`QwenDecodeSession::generate`].
#[derive(Debug, Clone)]
pub struct DecodeGenerateRequest {
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub eos_token_id: Option<u32>,
    /// Optional stop token sequence; if matched mid-accepted-run, marks `Overrun` per `cr-417`!
    pub stop_sequence: Option<Vec<u32>>,
    /// Optional forced draft-token override generator (used in deterministic tests to exercise
    /// arbitrary acceptance/rejection patterns including deliberately wrong & EOS drafts).
    pub draft_override: Option<Vec<Vec<u32>>>,
}

impl Default for DecodeGenerateRequest {
    fn default() -> Self {
        Self {
            max_new_tokens: 16,
            sampling: SamplingParams::default(),
            eos_token_id: None,
            stop_sequence: None,
            draft_override: None,
        }
    }
}

/// Summary of one speculative or undrafted decode step.
#[derive(Debug, Clone)]
pub struct DecodeStepSummary {
    pub committed_tokens: Vec<u32>,
    pub accepted_drafts: usize,
    pub rejected_drafts: usize,
    pub graph_outcome: DecodeGraphRunOutcome,
    pub hit_eos: bool,
    pub hit_stop_overrun: bool,
}

/// Summary of one explicit split-at-routing streamed-expert decode step (`MemoryRegime::StreamedExperts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamedStepSummary {
    pub committed_token: u32,
    pub graph_segments: usize,
    pub hit_eos: bool,
}

/// Result of one single-pass `M = k + 1` MTP speculative verification step (`mtp.rs`).
#[derive(Debug, Clone)]
pub struct MtpSinglePassStep {
    pub committed_tokens: Vec<u32>,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
    pub drafts_rejected: usize,
    pub rolled_back: bool,
    pub graph_outcome: DecodeGraphRunOutcome,
    pub hit_eos: bool,
}

#[derive(Debug, Clone)]
pub struct DecodeGenerateOutput {
    pub generated_tokens: Vec<u32>,
    pub total_steps: usize,
    pub total_accepted_drafts: usize,
    pub total_rejected_drafts: usize,
    pub stopped_on_eos: bool,
    pub stopped_on_overrun: bool,
    pub graph_stats: DecodeGraphStats,
    pub first_internal_token_ms: Option<f64>,
    pub final_token_ms: f64,
    pub graph_replays: u64,
    pub graph_replays_by_width: BTreeMap<usize, u64>,
    pub host_readback_bytes: u64,
}

// CUDA owns all KV and recurrent rows. Only copy the actual carry activations
// needed by a draft head. CPU verification owns full candidate records instead.
struct GraphBatch {
    winners: Option<Vec<u32>>,
    logits: Vec<Vec<f32>>,
    verify_outputs: Vec<VerifyTokenOutputs>,
    device_hidden: Vec<Vec<f32>>,
}

fn checked_winners(bytes: &[u8], width: usize, vocab: usize) -> Result<Vec<u32>> {
    if width == 0 || width.checked_mul(4) != Some(bytes.len()) {
        return Err(Error::Runtime("invalid verification winner count".into()));
    }
    bytes.chunks_exact(4).map(|b| {
        let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if (id as usize) < vocab {
            Ok(id)
        } else {
            Err(Error::Runtime("invalid verification token ID".into()))
        }
    }).collect()
}

#[test]
fn compact_winners_reject_truncated_and_invalid_rows() {
    let bytes: Vec<_> = [7u32, 0, 131_072].into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(checked_winners(&bytes, 3, 151_936).unwrap(), [7, 0, 131_072]);
    assert!(checked_winners(&bytes, 2, 151_936).is_err());
    assert!(checked_winners(&bytes[..11], 3, 151_936).is_err());
    assert!(checked_winners(&bytes, 3, 131_072).is_err());
}

pub(crate) enum Prediction<L> {
    Scores(L),
    Greedy(u32),
}

impl GraphBatch {
    fn prediction(&mut self, row: usize) -> Result<Prediction<Vec<f32>>> {
        if let Some(ids) = &self.winners {
            return ids.get(row).copied().map(Prediction::Greedy)
                .ok_or_else(|| Error::Runtime("missing device winner".into()));
        }
        self.logits.get_mut(row).map(|v| Prediction::Scores(std::mem::take(v)))
            .ok_or_else(|| Error::Runtime("missing verification logits".into()))
    }
}

/// Interactive LLM prefill & whole-token CUDA-graph decode session wrapping:
/// - `cr-417` [`ChatSessionState`] & [`DecodeStateMachine`]
/// - Fixed-VA [`DeviceKvCache`]
/// - [`DecodeGraphCache`] + per-batch-width fixed-VA [`DecodeGraphBuffers`]
pub struct QwenDecodeSession {
    pub model_id: u64,
    pub session: ChatSessionState,
    pub kv_cache: DeviceKvCache,
    pub graph_cache: DecodeGraphCache,
    engine: std::sync::Arc<strassen::engine::Engine>,
    buffers_by_m: BTreeMap<usize, DecodeGraphBuffers>,
    last_committed_token: Option<u32>,
    nextn: Option<std::sync::Arc<nextn::NextnBlock>>,
    /// Signed delta `rope_pos - pos_c` (`0` for 1D text/Gemma-4V; `(max_mrope_pos + 1) - seq_len`
    /// after 3D M-RoPE multimodal prefill).
    decode_rope_pos_delta: i64,
    /// Optional runtime PEFT LoRA adapter set applied during prefill & whole-token decode.
    lora: Option<Arc<LlmLoraSet>>,
    lora_generation: u64,
    /// Monotonic counter of device-to-host readback bytes observed on this session.
    host_readback_bytes: u64,
}

impl QwenDecodeSession {
    /// Initialize a new fixed-VA decode session for `model`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &StepCtx,
        model: &QwenLmModel,
        session_id: impl Into<String>,
        model_id: u64,
        step_mode: DecodeStepMode,
        kv_dtype: KvDType,
        max_seq_len: usize,
        grammar: Option<GrammarState>,
        cuda_graphs_enabled: bool,
    ) -> Result<Self> {
        let max_batch_m = (step_mode.draft_len() + 1).clamp(1, GGML_MMVQ_MAX_BATCH_SIZE);
        let layout = nextn::cache_layout(&model.config, ctx.engine().is_cuda() && step_mode.draft_len() > 0)?;
        let kv_plan = KvCachePlan::from_config(&layout, kv_dtype, max_seq_len, max_batch_m, 1)?;
        let kv_cache = DeviceKvCache::allocate(ctx, kv_plan)?;
        let state_cfg = decode_state_config_from_model(&model.config, step_mode, kv_cache.kv_capacity());
        let mut sm = DecodeStateMachine::new(state_cfg, grammar)
            .map_err(|e| Error::Config(format!("DecodeStateMachine init failed: {e}")))?;
        if let Some(ref ple) = model.config.ple {
            sm.set_ple_exact_params(ple);
        }
        let session = ChatSessionState::new(session_id, sm);
        let graph_cache = DecodeGraphCache::new(16, cuda_graphs_enabled);

        let mut buffers_by_m = BTreeMap::new();
        let b1 = DecodeGraphBuffers::allocate(ctx, &layout, kv_cache.plan(), 1)?;
        let shared = b1.shared_state();
        buffers_by_m.insert(1, b1);
        for m in 2..=max_batch_m {
            buffers_by_m.insert(
                m,
                DecodeGraphBuffers::allocate_with_shared_state(
                    ctx,
                    &layout,
                    kv_cache.plan(),
                    m,
                    Some(&shared),
                )?,
            );
        }

        Ok(Self {
            model_id,
            session,
            kv_cache,
            graph_cache,
            engine: ctx.engine().clone(),
            buffers_by_m,
            last_committed_token: None,
            nextn: None,
            decode_rope_pos_delta: 0,
            lora: None,
            lora_generation: 0,
            host_readback_bytes: 0,
        })
    }

    /// Cumulative device-to-host readback bytes observed on this session (prefill + decode).
    #[inline] pub fn host_readback_bytes(&self) -> u64 { self.host_readback_bytes }
    #[inline] fn add_readback(&mut self, bytes: usize) { self.host_readback_bytes = self.host_readback_bytes.saturating_add(bytes as u64); }

    /// Next autoregressive RoPE position ID (`max_mrope_pos + 1 + generated` after 3D M-RoPE
    /// multimodal prefill, or `pos_c` for 1D text / Gemma-4V).
    #[inline]
    pub fn decode_pos_offset(&self) -> usize {
        let pos_c = self.session.decode.pos_c;
        if pos_c == 0 { 0 } else { (pos_c as i64 + self.decode_rope_pos_delta).max(0) as usize }
    }
    /// Attach a runtime [`LlmLoraSet`] to this session (applied during prefill & decode).
    pub fn with_lora(mut self, lora: Arc<LlmLoraSet>) -> Self { self.set_lora(Some(lora)); self }
    /// Replace or clear the active runtime [`LlmLoraSet`] (invalidating cached graph keys).
    pub fn set_lora(&mut self, lora: Option<Arc<LlmLoraSet>>) {
        self.lora = lora;
        self.lora_generation = self.lora_generation.wrapping_add(1);
    }
    #[inline] pub fn lora(&self) -> Option<&Arc<LlmLoraSet>> { self.lora.as_ref() }
    #[inline] fn effective_lora<'a>(&'a self, model: &'a QwenLmModel) -> Option<&'a LlmLoraSet> {
        self.lora.as_deref().or(model.lora.as_deref()).filter(|l| !l.is_empty())
    }

    /// Attach or replace the constrained output [`GrammarState`] (e.g. right after prompt prefill).
    pub fn set_grammar(&mut self, grammar: Option<GrammarState>) -> Result<()> {
        if grammar.is_some()
            && matches!(self.session.decode.step_mode, DecodeStepMode::DeviceCommitMtp { .. })
        {
            return Err(Error::Config(
                StateMachineError::GrammarRequiresHostSync {
                    mode: self.session.decode.step_mode,
                }
                .to_string(),
            ));
        }
        self.session.decode.grammar = grammar;
        Ok(())
    }

    /// Build the [`DecodeGraphKey`] for batch width `batch_m` (independent of `seq_len`!).
    pub fn graph_key_for(&self, ctx: &StepCtx, batch_m: usize) -> Result<DecodeGraphKey> {
        self.graph_key_for_lora(ctx, batch_m, self.lora.as_deref().filter(|l| !l.is_empty()))
    }

    fn graph_key_for_lora(
        &self,
        ctx: &StepCtx,
        batch_m: usize,
        active_lora: Option<&LlmLoraSet>,
    ) -> Result<DecodeGraphKey> {
        let bufs = self.buffers_by_m.get(&batch_m).ok_or_else(|| {
            Error::Config(format!(
                "QwenDecodeSession: no preallocated buffers for batch_m={batch_m}"
            ))
        })?;
        let mut va_fp = fnv_mix_u64(FNV_OFFSET, self.kv_cache.va_fingerprint());
        va_fp = fnv_mix_u64(va_fp, bufs.va_fingerprint());
        if let Some(l) = active_lora {
            va_fp = fnv_mix_u64(va_fp, self.lora_generation.max(1));
            va_fp = fnv_mix_u64(va_fp, std::ptr::from_ref(l) as usize as u64);
        }
        Ok(DecodeGraphKey {
            model_id: self.model_id,
            batch_m,
            kv_capacity: self.kv_cache.kv_capacity(),
            has_mtp: self.session.decode.step_mode.draft_len() > 0,
            kv_dtype: self.kv_cache.kv_dtype(),
            workspace_va_fingerprint: va_fp,
            scratch_gen: ctx.engine().graph_scratch_generation(),
        })
    }

    /// True when the full model (dense Qwen3.x, Qwen3Vl, Qwen35, Qwen35Moe, Mistral3, Gemma4,
    /// AND Qwen4Exp with QSA + PLE!) executes end-to-end on GPU via `GgmlWeightBank` + ONE
    /// monolithic captured CUDA graph with zero CPU forward re-execution.
    fn can_run_pure_cuda_graph_decode(
        &self,
        ctx: &StepCtx,
        _model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
    ) -> Result<bool> {
        let cuda = has_ggml_ops(ctx) && weights.is_some();
        let state = &self.session.decode;
        if state.is_overrun() || (state.pos_c != 0 && state.device_owned != cuda) {
            return Err(Error::Config("decode requires an intact prefix on the same backend".into()));
        }
        Ok(cuda)
    }

    /// Most recently committed token ID (or `None` before prefill).
    #[inline]
    pub fn last_committed_token(&self) -> Option<u32> {
        self.last_committed_token
    }

    /// Prefill `prompt_tokens` into both the `cr-417` [`DecodeStateMachine`] and fixed-VA
    /// [`DeviceKvCache`], returning the vocabulary logits for the final prompt token.
    ///
    /// Automatically honors `weights.host_ple()` (`MemoryRegime::HostPle`) when present!
    /// Note: any attached output grammar is held aside during prompt prefill so only generated
    /// completion tokens are constrained by the grammar!
    pub fn prefill_prompt(
        &mut self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
    ) -> Result<Vec<f32>> {
        let hp = weights.and_then(GgmlWeightBank::host_ple);
        self.prefill_prompt_with_regime_and_vision(ctx, model, weights, prompt_tokens, hp, None, None)
    }

    /// Multimodal prefill accepting a pre-built [`VisionPrefillInjection`] (embed scatter, 3D
    /// M-RoPE + 4th-axis modality tags, DeepStack, and `decode_pos_offset = max_mrope_pos + 1`).
    pub fn prefill_with_vision(
        &mut self, ctx: &StepCtx, model: &QwenLmModel, weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32], vision: Option<&VisionPrefillInjection>,
    ) -> Result<Vec<f32>> {
        let hp = weights.and_then(GgmlWeightBank::host_ple);
        self.prefill_prompt_with_regime_and_vision(ctx, model, weights, prompt_tokens, hp, None, vision)
    }

    /// End-to-end multimodal prefill encoding `images` through `model.gemma4_vision` or
    /// `model.vision` and injecting them into `prompt_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_multimodal(
        &mut self, ctx: &StepCtx, model: &QwenLmModel, weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32], images: &[VisionRgbImage], image_token_id: u32,
        video_token_id: Option<u32>, gemma4_max_soft_tokens: Option<usize>,
    ) -> Result<Vec<f32>> {
        if images.is_empty() { return self.prefill_prompt(ctx, model, weights, prompt_tokens); }
        let inj = if let Some(ref g4) = model.gemma4_vision {
            build_gemma4v_prefill_injection(prompt_tokens, image_token_id, g4.encode_images(ctx, images, gemma4_max_soft_tokens)?)?
        } else if let Some(ref qv) = model.vision {
            let prep = preprocess_still_images(images, qv.config())?;
            build_vision_prefill_injection(prompt_tokens, Some(image_token_id), video_token_id, qv.encode_vision(ctx, &prep.patch_batch)?)?
        } else {
            return Err(Error::Unsupported("prefill_multimodal requires QwenVisionTower or Gemma4VisionTower on model".into()));
        };
        self.prefill_with_vision(ctx, model, weights, prompt_tokens, Some(&inj))
    }

    /// Variant of [`Self::prefill_prompt`] accepting explicit [`HostPleTable`] and/or
    /// [`StreamedExpertRuntime`] for [`MemoryRegime::HostPle`] & [`MemoryRegime::StreamedExperts`].
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_prompt_with_regime(
        &mut self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
        host_ple: Option<&HostPleTable>,
        streamed: Option<&mut StreamedExpertRuntime>,
    ) -> Result<Vec<f32>> {
        self.prefill_prompt_with_regime_and_vision(
            ctx, model, weights, prompt_tokens, host_ple, streamed, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_prompt_with_regime_and_vision(
        &mut self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
        host_ple: Option<&HostPleTable>,
        mut streamed: Option<&mut StreamedExpertRuntime>,
        vision: Option<&VisionPrefillInjection>,
    ) -> Result<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Err(Error::Config("prefill_prompt requires at least 1 token".into()));
        }
        let saved_grammar = self.session.decode.grammar.take();
        let fwd_res = (|| -> Result<Vec<f32>> {
            let base_pos = self.session.decode.pos_c;
            let base_rope_pos = self.decode_pos_offset();
            let next_rope_pos = next_rope_pos_after_prefill(prompt_tokens.len(), base_rope_pos, vision)?;
            let eff_lora = self.lora.clone();
            let lora_ref = eff_lora
                .as_deref()
                .or(model.lora.as_deref())
                .filter(|l| !l.is_empty());
            if self.can_run_pure_cuda_graph_decode(ctx, model, weights)?
                && let Some(bank) = weights
            {
                if base_pos != 0 && self.kv_cache.plan().layers.len() > model.config.num_hidden_layers {
                    if vision.is_some() {
                        return Err(Error::Unsupported("NextN append does not support multimodal vision injection".into()));
                    }
                    return self.append_nextn(ctx, model, bank, prompt_tokens);
                }
                let nextn_head = self.nextn(model, bank)?;
                let b1 = self.buffers_by_m.get_mut(&1).ok_or_else(|| {
                    Error::Config("QwenDecodeSession: missing m=1 buffers for CUDA prefill".into())
                })?;
                validate_decode_layers(&model.config, bank, streamed.is_some())?;
                if base_pos.saturating_add(prompt_tokens.len()) > self.session.decode.capacity {
                    return Err(Error::Config("prefill exceeds KV capacity".into()));
                }
                if needs_incremental_prefill(&model.config, base_pos) {
                    if vision.is_some() {
                        return Err(Error::Unsupported("incremental CUDA prefill does not support multimodal vision injection".into()));
                    }
                    // The bulk path attends only within the new chunk. Use the
                    // actual decode kernels for past KV, ring attention and QSA.
                    if host_ple.is_some() && !bank.has_host_ple() {
                        return Err(Error::Unsupported("incremental CUDA PLE requires a staged bank".into()));
                    }
                    if self.kv_cache.stale_rows() > 0 {
                        self.kv_cache.scrub_stale_from(ctx, base_pos)?;
                    }
                    for (offset, &token) in prompt_tokens.iter().enumerate() {
                        let pos = base_pos + offset;
                        let rpos = base_rope_pos + offset;
                        b1.upload_step_inputs_with_rope_and_kv_pos(
                            ctx, &[token], &[rpos as i32], &[pos as i32], (pos + 1) as i32,
                        )?;
                        if model.config.ple.is_some() {
                            let rows = self.session.decode.ple_window.hash_candidates(&[token]);
                            if let Some(hp) = host_ple.or_else(|| bank.host_ple()) {
                                b1.upload_ple_staged_rows(ctx, hp, &rows)?;
                            } else {
                                b1.upload_ple_hash_rows(ctx, &rows)?;
                            }
                        }
                        ctx.scope(|s| record_cuda_whole_token_decode_graph_with_lora_inner(
                            s, model, bank, &mut self.kv_cache, b1, streamed.as_deref_mut(), None, lora_ref,
                        ))?;
                        let pending = if offset + 1 == prompt_tokens.len() {
                            if let Some(ref res_hc) = b1.d_res_hc {
                                Some(ctx.to_host_f32(&res_hc.view([1, model.config.mtp_carry_dim()])?)?)
                            } else {
                                Some(ctx.to_host_f32(&b1.d_hidden)?)
                            }
                        } else { None };
                        self.session.decode.step_undrafted_device_token(token, pending)
                            .map_err(|e| Error::Runtime(e.to_string()))?;
                        self.last_committed_token = Some(token);
                        self.kv_cache.set_seq_len_host_only(pos + 1)?;
                    }
                    self.decode_rope_pos_delta = next_rope_pos as i64 - self.session.decode.pos_c as i64;
                    self.kv_cache.update_seq_len(ctx, self.session.decode.pos_c)?;
                    let logits = ctx.to_host_f32(&b1.d_logits)?;
                    self.add_readback(logits.len() * 4 + usize::from(self.session.decode.step_mode.draft_len() > 0) * model.config.mtp_carry_dim() * 4);
                    return Ok(logits);
                }
                let ple_win = self.session.decode.ple_window.clone();
                let (last_logits, last_hidden) = prefill_into_device_kv_cuda(
                    ctx,
                    model,
                    bank,
                    prompt_tokens,
                    base_pos,
                    &mut self.kv_cache,
                    &mut b1.d_gdn_states,
                    &mut b1.d_gdn_conv_states,
                    &mut b1.d_qsa_key_caches,
                    &mut b1.d_qsa_pooled_keys,
                    b1.d_ple_conv_history.as_mut(),
                    Some(&ple_win),
                    host_ple.or_else(|| bank.host_ple()),
                    streamed,
                    nextn_head.as_deref(),
                    vision,
                    lora_ref,
                )?;
                self.add_readback((last_logits.len() + last_hidden.len()) * 4);
                let last_idx = prompt_tokens.len() - 1;
                for (i, &tok) in prompt_tokens.iter().enumerate() {
                    let pending_h = if i == last_idx {
                        Some(last_hidden.clone())
                    } else {
                        None
                    };
                    self.session
                        .decode
                        .step_undrafted_device_token(tok, pending_h)
                        .map_err(|e| Error::Runtime(format!("CUDA prefill commit failed: {e}")))?;
                }
                self.decode_rope_pos_delta = next_rope_pos as i64 - self.session.decode.pos_c as i64;
                self.kv_cache
                    .update_seq_len(ctx, self.session.decode.pos_c)?;
                self.last_committed_token = prompt_tokens.last().copied();
                return Ok(last_logits);
            }

            let mut fwd = ctx.scope(|s| {
                forward_incremental_batch_inner(
                    s,
                    model,
                    &self.session.decode,
                    prompt_tokens,
                    host_ple,
                    streamed,
                    base_rope_pos,
                    vision,
                    lora_ref,
                )
            })?;
            if let Some(ref head) = self.nextn {
                head.populate_cpu_verify_outputs(
                    ctx,
                    base_pos,
                    prompt_tokens,
                    &self.session.decode.mtp.pending_h,
                    &mut fwd.verify_outputs,
                )?;
            }
            for (i, (&tok, out)) in prompt_tokens
                .iter()
                .zip(fwd.verify_outputs)
                .enumerate()
            {
                let abs_pos = base_pos + i;
                let n_slots = self.kv_cache.plan().slots.len().min(out.kv_k.len());
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache.scatter_kv_token(
                        ctx,
                        owner_layer,
                        abs_pos,
                        &out.kv_k[slot_idx],
                        &out.kv_v[slot_idx],
                    )?;
                }
                self.session
                    .decode
                    .step_undrafted_token(tok, out)
                    .map_err(|e| Error::Runtime(format!("prefill commit failed: {e}")))?;
            }
            self.decode_rope_pos_delta = next_rope_pos as i64 - self.session.decode.pos_c as i64;
            self.kv_cache
                .update_seq_len(ctx, self.session.decode.pos_c)?;
            self.last_committed_token = prompt_tokens.last().copied();
            let last_logits = fwd.logits.into_iter().last().expect("non-empty prompt logits");
            self.add_readback(last_logits.len() * 4);
            Ok(last_logits)
        })();
        self.session.decode.grammar = saved_grammar;
        fwd_res
    }

    /// Execute one canonical `cr-417` decode step given `prev_logits` (the vocabulary logits
    /// already computed for the position `pos_c` to be generated next!).
    ///
    /// Result: **100% bit-for-bit identical generated tokens and committed `DecodeStateMachine`
    /// state between undrafted decode and speculative MTP decode for EVERY acceptance count `0..=k`!**
    #[allow(clippy::too_many_arguments)]
    pub fn step_from_logits(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prev_logits: &[f32],
        params: SamplingParams,
        eos_token_id: Option<u32>,
        draft_override: Option<&[u32]>,
    ) -> Result<(DecodeStepSummary, Vec<f32>)> {
        let step_mode = self.session.decode.step_mode;
        let base_pos = self.session.decode.pos_c;
        let pure_cuda = self.can_run_pure_cuda_graph_decode(ctx, model, weights)?;

        if step_mode.draft_len() == 0 {
            let mask: Option<TokenMask> = self
                .session
                .decode
                .grammar
                .as_mut()
                .map(GrammarState::next_mask)
                .transpose()
                .map_err(|e| Error::Runtime(format!("grammar mask failed: {e}")))?;

            let tok = sample_canonical(
                prev_logits,
                mask.as_ref(),
                &self.session.decode.penalty_histogram,
                &[],
                params,
                base_pos,
            );

            let (graph_outcome, fwd, kv_on_device) =
                self.run_graph_forward_batch(ctx, model, weights, &[tok], base_pos)?;
            let next_logits = fwd.logits.into_iter().next().expect("m=1 logits");

            if kv_on_device {
                self.session
                    .decode
                    .step_undrafted_device_token(tok, None)
                    .map_err(|e| {
                        Error::Runtime(format!("step_undrafted_device_token failed: {e}"))
                    })?;
            } else {
                let mut out0 = fwd.verify_outputs.into_iter().next().expect("host m=1 output");
                if let Some(ref head) = self.nextn {
                    head.populate_cpu_verify_outputs(
                        ctx,
                        base_pos,
                        &[tok],
                        &self.session.decode.mtp.pending_h,
                        std::slice::from_mut(&mut out0),
                    )?;
                }
                let n_slots = self.kv_cache.plan().slots.len().min(out0.kv_k.len());
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache.scatter_kv_token(
                        ctx,
                        owner_layer,
                        base_pos,
                        &out0.kv_k[slot_idx],
                        &out0.kv_v[slot_idx],
                    )?;
                }
                self.session
                    .decode
                    .step_undrafted_token(tok, out0)
                    .map_err(|e| Error::Runtime(format!("step_undrafted_token failed: {e}")))?;
                self.kv_cache
                    .update_seq_len(ctx, self.session.decode.pos_c)?;
            }
            self.last_committed_token = Some(tok);

            let hit_eos = eos_token_id == Some(tok)
                || self
                    .session
                    .decode
                    .grammar
                    .as_ref()
                    .is_some_and(GrammarState::is_stopped);

            return Ok((
                DecodeStepSummary {
                    committed_tokens: vec![tok],
                    accepted_drafts: 0,
                    rejected_drafts: 0,
                    graph_outcome,
                    hit_eos,
                    hit_stop_overrun: false,
                },
                next_logits,
            ));
        }

        // Speculative MTP transaction (`HostSyncMtp` or `DeviceCommitMtp`).
        let max_k = step_mode.draft_len();
        let raw_drafts = if let Some(ov) = draft_override {
            ov.iter().copied().take(max_k).collect::<Vec<_>>()
        } else {
            // Only explicit proposals or grammar-forced tokens are valid here.
            // Learned heads enter via MtpSpeculativeDecoder::step_from_logits.
            Vec::new()
        };

        // 1. `begin_draft` flushes prior `n_keep`, honors grammar `ff_tokens`, computes tentative masks.
        let plan = self
            .session
            .decode
            .begin_draft(&raw_drafts)
            .map_err(|e| Error::Runtime(format!("begin_draft failed: {e}")))?;
        let eff_k = plan.effective_drafts.len();

        // 2. Sample true token for `base_pos` using `prev_logits` and `plan.masks[0]`.
        let tok0 = sample_canonical(
            prev_logits,
            plan.masks.first(),
            &self.session.decode.penalty_histogram,
            &[],
            params,
            base_pos,
        );

        let mut accepted_drafts = 0usize;
        let bonus_token: Option<u32>;
        let next_logits: Vec<f32>;
        let graph_outcome: DecodeGraphRunOutcome;
        let mut staged_outputs: Vec<VerifyTokenOutputs>;
        let mut device_hidden = Vec::new();
        let kv_already_scattered_on_device: bool;

        if eff_k > 0 && plan.valid_grammar_draft_prefix > 0 && tok0 == plan.effective_drafts[0] {
            // Backup device GDN + PLE state before speculative verify batch for atomic GPU rollback!
            if pure_cuda
                && let Some(b1) = self.buffers_by_m.get_mut(&1)
                && (!b1.d_gdn_states.is_empty() || b1.d_ple_conv_history.is_some())
            {
                b1.backup_gdn_states(ctx)?;
            }

            // Draft 0 matched! Run ONE batched verify forward over ALL `eff_k` drafts `[d_0 .. d_{k-1}]`!
            let (outcome, draft_fwd, kv_on_dev) = self.run_graph_forward_batch(
                ctx,
                model,
                weights,
                &plan.effective_drafts,
                base_pos,
            )?;
            graph_outcome = outcome;
            kv_already_scattered_on_device = kv_on_dev;
            accepted_drafts = 1;

            let mut hit_eos_in_drafts = eos_token_id == Some(tok0);
            let mut bonus_opt: Option<u32> = None;

            if !hit_eos_in_drafts {
                for j in 1..eff_k {
                    // `draft_fwd.logits[j - 1]` predicts position `base_pos + j`!
                    let sampled_j = sample_canonical(
                        &draft_fwd.logits[j - 1],
                        plan.masks.get(j),
                        &self.session.decode.penalty_histogram,
                        &plan.effective_drafts[..accepted_drafts],
                        params,
                        base_pos + j,
                    );
                    if j < plan.valid_grammar_draft_prefix && sampled_j == plan.effective_drafts[j] {
                        accepted_drafts += 1;
                        if eos_token_id == Some(sampled_j) {
                            hit_eos_in_drafts = true;
                            break;
                        }
                    } else {
                        bonus_opt = Some(sampled_j);
                        break;
                    }
                }
                if !hit_eos_in_drafts && bonus_opt.is_none() {
                    // All `eff_k` drafts accepted -> sample bonus token from `draft_fwd.logits[eff_k - 1]`!
                    let b_tok = sample_canonical(
                        &draft_fwd.logits[eff_k - 1],
                        plan.masks.get(eff_k),
                        &self.session.decode.penalty_histogram,
                        &plan.effective_drafts[..accepted_drafts],
                        params,
                        base_pos + eff_k,
                    );
                    bonus_opt = Some(b_tok);
                }
            }

            if let Some(b_tok) = bonus_opt {
                if kv_on_dev {
                    // On CUDA GPU: if any drafts were rejected, restore GDN backup & replay only
                    // accepted drafts + bonus on GPU; otherwise run M=1 bonus step directly on GPU!
                    if accepted_drafts < eff_k {
                        if let Some(b1) = self.buffers_by_m.get_mut(&1)
                            && (!b1.d_gdn_states.is_empty() || b1.d_ple_conv_history.is_some())
                        {
                            b1.restore_gdn_states(ctx)?;
                        }
                        self.kv_cache.truncate(ctx, base_pos)?;
                        let mut accepted_plus_bonus = plan.effective_drafts[..accepted_drafts].to_vec();
                        accepted_plus_bonus.push(b_tok);
                        let (_, replay_fwd, _) = self.run_graph_forward_batch(
                            ctx,
                            model,
                            weights,
                            &accepted_plus_bonus,
                            base_pos,
                        )?;
                        next_logits = replay_fwd.logits.into_iter().last().expect("bonus logits");
                        device_hidden = replay_fwd.device_hidden;
                        staged_outputs = Vec::new();
                    } else {
                        let (_, bonus_fwd, _) = self.run_with_prefix(
                            ctx,
                            model,
                            weights,
                            &[b_tok],
                            base_pos + accepted_drafts,
                            &plan.effective_drafts[..accepted_drafts], false,
                        )?;
                        next_logits = bonus_fwd.logits.into_iter().next().expect("bonus logits");
                        device_hidden = draft_fwd.device_hidden;
                        device_hidden.extend(bonus_fwd.device_hidden);
                        staged_outputs = Vec::new();
                    }
                } else {
                    let mut accepted_plus_bonus = plan.effective_drafts[..accepted_drafts].to_vec();
                    accepted_plus_bonus.push(b_tok);
                    let rope_base = self.decode_pos_offset();
                    let lora_ref = self.effective_lora(model);
                    let bonus_fwd = ctx.scope(|s| {
                        forward_incremental_batch_inner(
                            s, model, &self.session.decode, &accepted_plus_bonus, None, None,
                            rope_base, None, lora_ref,
                        )
                    })?;
                    next_logits = bonus_fwd.logits.into_iter().last().expect("bonus logits");
                    staged_outputs = bonus_fwd.verify_outputs;
                    let pad_template = draft_fwd
                        .verify_outputs
                        .last()
                        .expect("non-empty draft_fwd")
                        .clone();
                    while staged_outputs.len() < eff_k + 1 {
                        staged_outputs.push(pad_template.clone());
                    }
                }
                bonus_token = Some(b_tok);
            } else {
                // Stopped on EOS inside accepted drafts: if any trailing drafts were rejected on GPU
                // with GDN, restore & replay only the accepted prefix so GPU GDN matches `pos_c`.
                if kv_on_dev
                    && accepted_drafts < eff_k
                    && let Some(b1) = self.buffers_by_m.get_mut(&1)
                    && (!b1.d_gdn_states.is_empty() || b1.d_ple_conv_history.is_some())
                {
                    b1.restore_gdn_states(ctx)?;
                    self.kv_cache.truncate(ctx, base_pos)?;
                    let _ = self.run_graph_forward_batch(
                        ctx,
                        model,
                        weights,
                        &plan.effective_drafts[..accepted_drafts],
                        base_pos,
                    )?;
                }
                next_logits = draft_fwd.logits[accepted_drafts - 1].clone();
                device_hidden = draft_fwd.device_hidden;
                staged_outputs = draft_fwd.verify_outputs;
                if !kv_on_dev {
                    staged_outputs.resize(eff_k + 1, staged_outputs.last().unwrap().clone());
                }
                bonus_token = None;
            }
        } else {
            // 0 drafts accepted (either `eff_k == 0`, draft 0 rejected by sampling, or draft 0
            // forbidden/EOS under grammar): compute exact state & `next_logits` for `tok0` at `base_pos`!
            let (outcome, single_fwd, kv_on_dev) =
                self.run_graph_forward_batch(ctx, model, weights, &[tok0], base_pos)?;
            graph_outcome = outcome;
            kv_already_scattered_on_device = kv_on_dev;
            next_logits = single_fwd.logits.into_iter().next().expect("tok0 logits");
            device_hidden = single_fwd.device_hidden;
            staged_outputs = single_fwd.verify_outputs;
            if !kv_on_dev {
                staged_outputs.resize(eff_k + 1, staged_outputs[0].clone());
            }
            bonus_token = Some(tok0);
        }

        // 3. Stage -> Verify -> Atomically Commit via `cr-417` `DecodeStateMachine`!
        let commit_count = accepted_drafts + usize::from(bonus_token.is_some());
        type AcceptedKvRow = (Vec<Vec<f32>>, Vec<Vec<f32>>);
        let accepted_kv_rows: Vec<AcceptedKvRow> = if kv_already_scattered_on_device {
            Vec::new()
        } else {
            staged_outputs
                .iter()
                .take(commit_count)
                .map(|o| (o.kv_k.clone(), o.kv_v.clone()))
                .collect()
        };

        if !kv_already_scattered_on_device {
            if let Some(ref head) = self.nextn {
                let mut committed_seq = Vec::with_capacity(commit_count);
                committed_seq.extend_from_slice(&plan.effective_drafts[..accepted_drafts]);
                if let Some(b) = bonus_token {
                    committed_seq.push(b);
                }
                head.populate_cpu_verify_outputs(
                    ctx,
                    base_pos,
                    &committed_seq,
                    &self.session.decode.mtp.pending_h,
                    &mut staged_outputs[..commit_count],
                )?;
            }
            self.session.decode.stage_verify_outputs(staged_outputs)
                .map_err(|e| Error::Runtime(format!("stage_verify_outputs failed: {e}")))?;
        }
        let verify = self
            .session
            .decode
            .verify_draft(accepted_drafts, bonus_token)
            .map_err(|e| Error::Runtime(format!("verify_draft failed: {e}")))?;
        let committed_tokens = if kv_already_scattered_on_device {
            self.catch_up(ctx, model, weights, &verify.pending_commit_tokens, &device_hidden)?;
            self.session.decode.commit_device_verified(&device_hidden)
        } else {
            self.session.decode.commit_accepted()
        }.map_err(|e| Error::Runtime(format!("commit_accepted failed: {e}")))?;

        // 4. Scatter ONLY accepted KV rows (when host-backed) and update `d_seq_len` to `pos_c`!
        if !kv_already_scattered_on_device {
            for (i, (ks, vs)) in accepted_kv_rows.iter().enumerate() {
                let abs_pos = base_pos + i;
                let n_slots = self.kv_cache.plan().slots.len().min(ks.len());
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache
                        .scatter_kv_token(ctx, owner_layer, abs_pos, &ks[slot_idx], &vs[slot_idx])?;
                }
            }
        }
        self.kv_cache
            .update_seq_len(ctx, self.session.decode.pos_c)?;
        self.last_committed_token = committed_tokens.last().copied();

        let hit_eos = committed_tokens.iter().any(|&t| eos_token_id == Some(t))
            || self
                .session
                .decode
                .grammar
                .as_ref()
                .is_some_and(GrammarState::is_stopped);

        Ok((
            DecodeStepSummary {
                committed_tokens,
                accepted_drafts: verify.accepted_draft_count,
                rejected_drafts: verify.rejected_draft_count,
                graph_outcome,
                hit_eos,
                hit_stop_overrun: false,
            },
            next_logits,
        ))
    }

    /// Run a batch of `M` tokens (`1..=max_batch_m`) through the whole-token [`DecodeGraphCache`]
    /// (live CUDA GGML graph when CUDA + `GgmlWeightBank` are active, or exact Strassen CPU
    /// incremental forward wrapped under `DecodeGraphCache` key lookup + `refresh_kv_max_on_device`).
    ///
    /// Returns `(graph_outcome, forward_output, kv_already_scattered_on_device)`.
    fn run_graph_forward_batch(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        tokens: &[u32],
        base_pos: usize,
    ) -> Result<(DecodeGraphRunOutcome, GraphBatch, bool)> {
        self.run_with_prefix(ctx, model, weights, tokens, base_pos, &[], false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_prefix(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        tokens: &[u32],
        base_pos: usize,
        accepted_prefix: &[u32],
        winners_only: bool,
    ) -> Result<(DecodeGraphRunOutcome, GraphBatch, bool)> {
        if self.session.decode.pos_c + accepted_prefix.len() != base_pos {
            return Err(Error::Config("missing prefix for speculative position".into()));
        }
        let m = tokens.len();
        // Reset scratch arena cursor cleanly to 0 B at the start of every decode step so
        // `StepGraph` warmup, capture, and every replay observe identical `cursor_start == 0`!
        ctx.begin_step();

        let rope_base = self.decode_pos_offset() + accepted_prefix.len();
        let kv_positions: Vec<i32> = (0..m).map(|j| (base_pos + j) as i32).collect();
        let rope_positions: Vec<i32> = (0..m).map(|j| (rope_base + j) as i32).collect();
        let pure_cuda = self.can_run_pure_cuda_graph_decode(ctx, model, weights)?;
        let new_seq_len = base_pos + m;
        if pure_cuda {
            self.kv_cache.set_seq_len_host_only(new_seq_len)?;
        } else {
            self.kv_cache.update_seq_len(ctx, new_seq_len)?;
        }
        let eff_lora = self.lora.clone();
        let lora_ref = eff_lora
            .as_deref()
            .or(model.lora.as_deref())
            .filter(|l| !l.is_empty());
        let key = self.graph_key_for_lora(ctx, m, lora_ref)?;

        let bufs = self.buffers_by_m.get_mut(&m).ok_or_else(|| {
            Error::Config(format!("QwenDecodeSession: missing DecodeGraphBuffers for m={m}"))
        })?;
        bufs.upload_step_inputs_with_rope_and_kv_pos(
            ctx, tokens, &rope_positions, &kv_positions, new_seq_len as i32,
        )?;
        if model.config.ple.is_some() {
            let hash_rows = self.session.decode.ple_window.hash_after(accepted_prefix, tokens);
            if let Some(hp) = weights.and_then(GgmlWeightBank::host_ple) {
                bufs.upload_ple_staged_rows(ctx, hp, &hash_rows)?;
            } else {
                bufs.upload_ple_hash_rows(ctx, &hash_rows)?;
            }
        }

        if pure_cuda && let Some(bank) = weights {
            let kv = &mut self.kv_cache;
            let outcome = self.graph_cache.run_whole_token_graph(ctx, &key, |c| {
                record_cuda_whole_token_decode_graph_with_lora(c, model, bank, kv, bufs, lora_ref)
            })?;
            // The greedy path transfers M IDs instead of M full vocabularies.
            let vocab = model.config.vocab_size;
            let carry_dim = model.config.mtp_carry_dim();
            let mut rb = 0usize;
            let (winners, flat_logits) = if winners_only {
                let bytes = ctx.to_host_bytes(&bufs.d_argmax_id)?;
                rb += bytes.len();
                (Some(checked_winners(&bytes, m, vocab)?), Vec::new())
            } else {
                let scores = ctx.to_host_f32(&bufs.d_logits)?;
                rb += scores.len() * 4;
                (None, scores)
            };
            let flat_hidden = if self.session.decode.step_mode.draft_len() > 0 {
                let h = if let Some(ref res_hc) = bufs.d_res_hc { ctx.to_host_f32(&res_hc.view([m, carry_dim])?)? }
                else { ctx.to_host_f32(if model.config.mtp.is_some() { &bufs.d_norm } else { &bufs.d_hidden })? };
                rb += h.len() * 4;
                h
            } else { Vec::new() };
            self.add_readback(rb);
            return Ok((
                outcome,
                GraphBatch {
                    winners,
                    logits: flat_logits.chunks_exact(vocab).map(<[f32]>::to_vec).collect(),
                    verify_outputs: Vec::new(),
                    device_hidden: flat_hidden.chunks_exact(carry_dim).map(<[f32]>::to_vec).collect(),
                },
                true,
            ));
        }

        let mut fwd_out: Option<IncrementalForwardOutput> = None;
        let kv = &mut self.kv_cache;
        let sm_ref = &self.session.decode;
        let hp = weights.and_then(GgmlWeightBank::host_ple);
        let outcome = self.graph_cache.run_whole_token_graph(ctx, &key, |c| {
            c.scope(|s| {
                kv.refresh_kv_max_on_device(s, m)?;
                if !s.is_capturing() {
                    fwd_out = Some(forward_incremental_batch_inner(
                        s, model, sm_ref, tokens, hp, None, rope_base, None, lora_ref,
                    )?);
                }
                Ok(())
            })
        })?;
        let fwd = match fwd_out {
            Some(f) => f,
            None => ctx.scope(|s| {
                forward_incremental_batch_inner(
                    s, model, &self.session.decode, tokens, hp, None, rope_base, None, lora_ref,
                )
            })?,
        };
        self.add_readback(fwd.logits.iter().map(Vec::len).sum::<usize>() * 4);
        Ok((outcome, GraphBatch {
            winners: None,
            logits: fwd.logits,
            verify_outputs: fwd.verify_outputs,
            device_hidden: Vec::new(),
        }, false))
    }

    /// True when the session can run device-side greedy `argmax_f32` inside the monolithic
    /// CUDA graph tail (`d_argmax_id`, 4-byte D2H copy instead of ~1 MB of FP32 logits per token):
    /// requires undrafted `M = 1` decode, `temperature <= 0.0`, no active grammar constraint, and
    /// zero presence/frequency repetition penalties.
    pub fn can_use_device_greedy_argmax(&self, params: SamplingParams) -> bool {
        self.session.decode.step_mode.draft_len() == 0 && self.session.decode.grammar.is_none() && params.is_unconstrained_greedy()
    }
    /// True when unconstrained CUDA greedy MTP can use compact device-argmax winner IDs (`step_greedy`).
    pub fn can_use_compact_greedy_mtp(&self, params: SamplingParams) -> bool {
        self.session.decode.step_mode.draft_len() > 0 && self.session.decode.grammar.is_none() && params.is_unconstrained_greedy()
    }

    /// Execute one undrafted greedy decode step (`M = 1`) feeding `token` at `pos_c` and returning
    /// `(summary, next_argmax_token)` with **ONLY a 4-byte `d_argmax_id` D2H copy** on CUDA (zero
    /// ~1 MB FP32 logits PCIe transfer and zero host GDN/KV replay!).
    ///
    /// Falls back seamlessly to CPU incremental forward + host greedy argmax when not running on
    /// CUDA with a `GgmlWeightBank`.
    pub fn step_greedy_token(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        token: u32,
        eos_token_id: Option<u32>,
    ) -> Result<(DecodeStepSummary, u32)> {
        if self.session.decode.step_mode.draft_len() != 0 {
            return Err(Error::Config(
                "step_greedy_token requires undrafted M=1 mode (draft_len == 0)".into(),
            ));
        }
        if self.session.decode.grammar.is_some() {
            return Err(Error::Config(
                "step_greedy_token cannot run while a grammar constraint is attached".into(),
            ));
        }
        let base_pos = self.session.decode.pos_c;
        let pure_cuda = self.can_run_pure_cuda_graph_decode(ctx, model, weights)?;

        if pure_cuda && let Some(bank) = weights {
            ctx.begin_step();
            let new_seq_len = base_pos + 1;
            let rope_pos = self.decode_pos_offset();
            let eff_lora = self.lora.clone();
            let lora_ref = eff_lora
                .as_deref()
                .or(model.lora.as_deref())
                .filter(|l| !l.is_empty());
            self.kv_cache.set_seq_len_host_only(new_seq_len)?;
            let key = self.graph_key_for_lora(ctx, 1, lora_ref)?;
            let bufs = self.buffers_by_m.get_mut(&1).ok_or_else(|| {
                Error::Config("QwenDecodeSession: missing DecodeGraphBuffers for m=1".into())
            })?;
            // Single coalesced 28-byte H2D upload (`d_token_ids`, 4-axis `d_pos`, `d_kv_pos`, `d_seq_len`).
            bufs.upload_step_inputs_with_rope_and_kv_pos(
                ctx,
                &[token],
                &[rope_pos as i32],
                &[base_pos as i32],
                new_seq_len as i32,
            )?;
            if model.config.ple.is_some() {
                let win = self.session.decode.ple_window.clone();
                let hash_rows = win.hash_candidates(&[token]);
                if let Some(hp) = bank.host_ple() {
                    bufs.upload_ple_staged_rows(ctx, hp, &hash_rows)?;
                } else {
                    bufs.upload_ple_hash_rows(ctx, &hash_rows)?;
                }
            }
            let kv = &mut self.kv_cache;
            let graph_outcome = self.graph_cache.run_whole_token_graph(ctx, &key, |c| {
                record_cuda_whole_token_decode_graph_with_lora(c, model, bank, kv, bufs, lora_ref)
            })?;
            // Copy ONLY the 4-byte winning token ID from device (`d_argmax_id`) instead of
            // `vocab_size * 4` bytes of FP32 logits!
            let id_bytes = ctx.to_host_bytes(&bufs.d_argmax_id)?;
            self.add_readback(id_bytes.len());
            if id_bytes.len() < 4 {
                return Err(Error::Runtime(format!(
                    "d_argmax_id download returned {} bytes, expected 4",
                    id_bytes.len()
                )));
            }
            let next_tok = i32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]])
                as u32;
            self.session
                .decode
                .step_undrafted_device_token(token, None)
                .map_err(|e| Error::Runtime(format!("step_undrafted_device_token failed: {e}")))?;
            self.last_committed_token = Some(token);
            let hit_eos = eos_token_id == Some(token);
            return Ok((
                DecodeStepSummary {
                    committed_tokens: vec![token],
                    accepted_drafts: 0,
                    rejected_drafts: 0,
                    graph_outcome,
                    hit_eos,
                    hit_stop_overrun: false,
                },
                next_tok,
            ));
        }

        // CPU / host-backed fallback: run normal M=1 incremental forward + canonical greedy argmax.
        let (graph_outcome, fwd, kv_on_device) =
            self.run_graph_forward_batch(ctx, model, weights, &[token], base_pos)?;
        let next_logits = fwd.logits.into_iter().next().expect("m=1 logits");
        if kv_on_device {
            self.session
                .decode
                .step_undrafted_device_token(token, None)
                .map_err(|e| Error::Runtime(format!("step_undrafted_device_token failed: {e}")))?;
        } else {
            let out0 = fwd.verify_outputs.into_iter().next().expect("host m=1 output");
            let n_slots = self.kv_cache.plan().slots.len();
            for slot_idx in 0..n_slots {
                let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                self.kv_cache.scatter_kv_token(
                    ctx,
                    owner_layer,
                    base_pos,
                    &out0.kv_k[slot_idx],
                    &out0.kv_v[slot_idx],
                )?;
            }
            self.session
                .decode
                .step_undrafted_token(token, out0)
                .map_err(|e| Error::Runtime(format!("step_undrafted_token failed: {e}")))?;
            self.kv_cache
                .update_seq_len(ctx, self.session.decode.pos_c)?;
        }
        self.last_committed_token = Some(token);
        let next_tok = sample_canonical(
            &next_logits,
            None,
            &self.session.decode.penalty_histogram,
            &[],
            SamplingParams::greedy(),
            self.session.decode.pos_c,
        );
        let hit_eos = eos_token_id == Some(token);
        Ok((
            DecodeStepSummary {
                committed_tokens: vec![token],
                accepted_drafts: 0,
                rejected_drafts: 0,
                graph_outcome,
                hit_eos,
                hit_stop_overrun: false,
            },
            next_tok,
        ))
    }

    /// Opt-in per-stage timing breakdown of ONE eager decode step (`M = 1`, `qwen-bench --profile`).
    ///
    /// Executes outside `graph_cache` with `engine.sync_compute()` bracketing each stage so normal
    /// graphed benchmark mode incurs ZERO profiling overhead.
    pub fn profile_eager_decode_step(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        bank: &GgmlWeightBank,
        token: u32,
    ) -> Result<DecodeStageProfile> {
        let base_pos = self.session.decode.pos_c;
        let rope_pos = self.decode_pos_offset();
        let lora_arc = self.lora.clone();
        let eff_lora = lora_arc
            .as_deref()
            .or(model.lora.as_deref())
            .filter(|l| !l.is_empty());
        if base_pos >= self.kv_cache.kv_capacity() {
            return Err(Error::Config("no spare KV position for profiling".into()));
        }
        let new_seq_len = base_pos + 1;
        ctx.begin_step();
        let bufs = self.buffers_by_m.get_mut(&1).ok_or_else(|| {
            Error::Config("QwenDecodeSession: missing DecodeGraphBuffers for m=1".into())
        })?;
        bufs.upload_step_inputs_with_rope_and_kv_pos(
            ctx,
            &[token],
            &[rope_pos as i32],
            &[base_pos.min(self.kv_cache.kv_capacity().saturating_sub(1)) as i32],
            new_seq_len as i32,
        )?;
        if model.config.ple.is_some() {
            let win = self.session.decode.ple_window.clone();
            let hash_rows = win.hash_candidates(&[token]);
            if let Some(hp) = bank.host_ple() {
                bufs.upload_ple_staged_rows(ctx, hp, &hash_rows)?;
            } else {
                bufs.upload_ple_hash_rows(ctx, &hash_rows)?;
            }
        }

        let mut prof = DecodeStageProfile {
            fattn_parallel_blocks: bufs.fattn_parallel_blocks,
            qkv_fused_layers: bank.fused_qkv_layer_count(&model.config),
            total_layers: model.layers.len(),
            ..DecodeStageProfile::default()
        };
        let kv = &mut self.kv_cache;
        // Reuse the speculative backup slots. A profile must not advance the
        // recurrent prefix or evict the oldest committed sliding-window key.
        if kv.plan().slots.iter().any(|sl| sl.sliding_window.is_some() && base_pos >= sl.physical_capacity) {
            return Err(Error::Unsupported("profile requires spare ring capacity".into()));
        }
        bufs.backup_gdn_states(ctx)?;
        let result = record_cuda_whole_token_decode_graph_with_lora_inner(
            ctx,
            model,
            bank,
            kv,
            bufs,
            None,
            Some(&mut prof),
            eff_lora,
        );
        bufs.restore_gdn_states(ctx)?;
        result?;
        prof.total_us = prof.embed_kv_max_us
            + prof.rms_norm_q8_us
            + prof.qkv_mmvq_us
            + prof.qk_norm_rope_scatter_us
            + prof.fattn_vec_us
            + prof.o_proj_resid_us
            + prof.ffn_gate_up_swiglu_us
            + prof.ffn_down_resid_us
            + prof.lm_head_us
            + prof.argmax_us;
        Ok(prof)
    }

    pub fn generate(&mut self, ctx: &mut StepCtx, model: &QwenLmModel, weights: Option<&GgmlWeightBank>, prompt_tokens: &[u32], req: &DecodeGenerateRequest) -> Result<DecodeGenerateOutput> {
        self.generate_streaming(ctx, model, weights, prompt_tokens, None, None, None, req, |_| Ok(true))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming<F: FnMut(u32) -> Result<bool>>(
        &mut self, ctx: &mut StepCtx, model: &QwenLmModel, weights: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32], vision: Option<&VisionPrefillInjection>, mut streamed: Option<&mut StreamedExpertRuntime>,
        mtp: Option<&mut crate::mtp::MtpSpeculativeDecoder>, req: &DecodeGenerateRequest, on_token: F,
    ) -> Result<DecodeGenerateOutput> {
        let (t0, rb0) = (std::time::Instant::now(), self.host_readback_bytes);
        if let Some(d) = mtp.as_deref().filter(|d| d.is_enabled()) && nextn::supported(&model.config) {
            self.warm_nextn_with_draft(model, weights, d.draft_bank())?;
        }
        let logits = self.prefill_prompt_with_regime_and_vision(ctx, model, weights, prompt_tokens, weights.and_then(GgmlWeightBank::host_ple), streamed.as_deref_mut(), vision)?;
        self.decode_streaming_inner(ctx, model, weights, logits, streamed, mtp, req, t0, rb0, on_token)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_streaming_from_logits<F: FnMut(u32) -> Result<bool>>(
        &mut self, ctx: &mut StepCtx, model: &QwenLmModel, weights: Option<&GgmlWeightBank>,
        cur_logits: Vec<f32>, streamed: Option<&mut StreamedExpertRuntime>,
        mtp: Option<&mut crate::mtp::MtpSpeculativeDecoder>, req: &DecodeGenerateRequest, on_token: F,
    ) -> Result<DecodeGenerateOutput> {
        let (t0, rb0) = (std::time::Instant::now(), self.host_readback_bytes);
        self.decode_streaming_inner(ctx, model, weights, cur_logits, streamed, mtp, req, t0, rb0, on_token)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_streaming_inner<F: FnMut(u32) -> Result<bool>>(
        &mut self, ctx: &mut StepCtx, model: &QwenLmModel, weights: Option<&GgmlWeightBank>,
        mut cur_logits: Vec<f32>, mut streamed: Option<&mut StreamedExpertRuntime>,
        mut mtp: Option<&mut crate::mtp::MtpSpeculativeDecoder>, req: &DecodeGenerateRequest,
        t0: std::time::Instant, rb0: u64, mut on_token: F,
    ) -> Result<DecodeGenerateOutput> {
        if self.session.decode.grammar.is_some() && matches!(self.session.decode.step_mode, DecodeStepMode::DeviceCommitMtp { .. }) {
            return Err(Error::Config(StateMachineError::GrammarRequiresHostSync { mode: self.session.decode.step_mode }.to_string()));
        }
        let (replays0, prompt_end) = (self.graph_cache.stats().step.replays, self.session.decode.pos_c);
        let (mut generated, mut total_steps, mut acc, mut rej, mut eos, mut overrun) = (Vec::new(), 0usize, 0usize, 0usize, false, false);
        let mut graph_replays_by_width = BTreeMap::new();
        let mut first_internal_token_ms = None;
        let sample_next = |s: &mut QwenDecodeSession, l: &[f32]| -> Result<u32> {
            let st = &mut s.session.decode;
            let mask = st.grammar.as_mut().map(GrammarState::next_mask).transpose().map_err(|e| Error::Runtime(format!("grammar mask failed: {e}")))?;
            Ok(sample_canonical(l, mask.as_ref(), &st.penalty_histogram, &[], req.sampling, st.pos_c))
        };
        let is_eos = |s: &QwenDecodeSession, t: u32| req.eos_token_id == Some(t) || s.session.decode.grammar.as_ref().is_some_and(|g| g.is_eos_token(t));
        let stop_hit = |g: &[u32]| req.stop_sequence.as_ref().is_some_and(|s| !s.is_empty() && g.ends_with(s));

        if req.max_new_tokens > 0 {
            let mut anchor = sample_next(self, &cur_logits)?;
            first_internal_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
            generated.push(anchor);
            let tok0_eos = is_eos(self, anchor); if tok0_eos { eos = true; }
            let keep0 = on_token(anchor)?;
            if keep0 && !stop_hit(&generated) {
                if tok0_eos {
                    if self.session.decode.grammar.is_some() { let _ = self.step_from_logits(ctx, model, weights, &cur_logits, req.sampling, req.eos_token_id, None)?; total_steps += 1; }
                } else if generated.len() < req.max_new_tokens {
                    let pure_cuda = self.can_run_pure_cuda_graph_decode(ctx, model, weights)?;
                    let compact_mtp = streamed.is_none() && mtp.as_deref().is_some_and(crate::mtp::MtpSpeculativeDecoder::is_enabled)
                        && req.draft_override.is_none() && self.can_use_compact_greedy_mtp(req.sampling) && pure_cuda && weights.is_some();
                    let greedy_m1 = streamed.is_none() && mtp.as_deref().is_none_or(|d| !d.is_enabled())
                        && self.can_use_device_greedy_argmax(req.sampling) && req.draft_override.is_none();
                    let mut step_idx = 0usize;
                    'generating: while generated.len() < req.max_new_tokens {
                        let ov = req.draft_override.as_ref().and_then(|l| l.get(step_idx)).map(Vec::as_slice);
                        let (committed, step_eos, width, outcome, next_id) = if let Some(rt) = streamed.as_deref_mut() {
                            let (st, next) = self.step_streamed_token(ctx, model, weights, rt, anchor, req.eos_token_id)?;
                            cur_logits = next; (vec![st.committed_token], st.hit_eos, 1, GraphRunOutcome::Warmup, None)
                        } else if compact_mtp && let (Some(dec), Some(bank)) = (mtp.as_deref_mut(), weights) {
                            let (st, id) = dec.step_greedy(ctx, self, model, bank, anchor, req.eos_token_id)?;
                            acc += st.drafts_accepted; rej += st.drafts_rejected;
                            (st.committed_tokens, st.hit_eos, st.drafts_proposed + 1, st.graph_outcome.step_outcome, Some(id))
                        } else if let Some(dec) = mtp.as_deref_mut().filter(|d| d.is_enabled()) {
                            let (st, next) = dec.step_from_logits(ctx, self, model, weights, &cur_logits, req.sampling, req.eos_token_id, ov)?;
                            acc += st.drafts_accepted; rej += st.drafts_rejected; cur_logits = next;
                            (st.committed_tokens, st.hit_eos, st.drafts_proposed + 1, st.graph_outcome.step_outcome, None)
                        } else if greedy_m1 {
                            let (st, id) = self.step_greedy_token(ctx, model, weights, anchor, req.eos_token_id)?;
                            (st.committed_tokens, st.hit_eos, 1, st.graph_outcome.step_outcome, Some(id))
                        } else {
                            let (st, next) = self.step_from_logits(ctx, model, weights, &cur_logits, req.sampling, req.eos_token_id, ov)?;
                            acc += st.accepted_drafts; rej += st.rejected_drafts; cur_logits = next;
                            (st.committed_tokens, st.hit_eos, 1, st.graph_outcome.step_outcome, None)
                        };
                        if committed.first() != Some(&anchor) { return Err(Error::Runtime("streaming decode anchor diverged from committed token".into())); }
                        total_steps += 1; step_idx += 1;
                        let e = graph_replays_by_width.entry(width).or_insert(0);
                        if pure_cuda && outcome == GraphRunOutcome::Replayed { *e += 1; }
                        for (rel, &tok) in committed[1..].iter().enumerate() {
                            if generated.len() >= req.max_new_tokens { self.session.decode.mark_overrun(prompt_end + generated.len()); overrun = true; break 'generating; }
                            generated.push(tok);
                            let hit_eos = is_eos(self, tok); if hit_eos { eos = true; }
                            let keep = on_token(tok)?;
                            if hit_eos { break 'generating; }
                            if !keep || stop_hit(&generated) {
                                if rel + 2 < committed.len() { self.session.decode.mark_overrun(prompt_end + generated.len()); overrun = true; }
                                break 'generating;
                            }
                        }
                        if eos || overrun || step_eos { if step_eos { eos = true; } break 'generating; }
                        if generated.len() >= req.max_new_tokens { break 'generating; }
                        let next_anchor = match next_id { Some(id) => id, None => sample_next(self, &cur_logits)? };
                        generated.push(next_anchor);
                        let hit_eos = is_eos(self, next_anchor); if hit_eos { eos = true; }
                        let keep = on_token(next_anchor)?;
                        if !keep || stop_hit(&generated) { break 'generating; }
                        if hit_eos {
                            if self.session.decode.grammar.is_some() { let _ = self.step_from_logits(ctx, model, weights, &cur_logits, req.sampling, req.eos_token_id, None)?; total_steps += 1; }
                            break 'generating;
                        }
                        anchor = next_anchor;
                    }
                }
            }
        }
        if !self.session.decode.is_overrun() { self.session.decode.flush_recurrent().map_err(|e| Error::Runtime(format!("final flush_recurrent failed: {e}")))?; }
        let stats = self.graph_cache.stats();
        Ok(DecodeGenerateOutput {
            generated_tokens: generated, total_steps, total_accepted_drafts: acc, total_rejected_drafts: rej,
            stopped_on_eos: eos, stopped_on_overrun: overrun, graph_replays: stats.step.replays.saturating_sub(replays0),
            graph_replays_by_width, graph_stats: stats, first_internal_token_ms,
            final_token_ms: t0.elapsed().as_secs_f64() * 1000.0,
            host_readback_bytes: self.host_readback_bytes.saturating_sub(rb0),
        })
    }

    /// Execute one explicit split-at-routing decode step under [`MemoryRegime::StreamedExperts`].
    ///
    /// Never claims monolithic 1-segment graph capture: executes Segment A (router + explicit host
    /// top-k ID readback) -> bounded GPU LRU slot pool materialization -> Segment B (routed experts +
    /// shared expert) across every MoE layer, plus the final tail segment (`graph_segments > 1`).
    pub fn step_streamed_token(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        streamed: &mut StreamedExpertRuntime,
        token: u32,
        eos_token_id: Option<u32>,
    ) -> Result<(StreamedStepSummary, Vec<f32>)> {
        if self.session.decode.step_mode.draft_len() != 0 {
            return Err(Error::Config(
                "step_streamed_token requires undrafted mode (MTP is disabled under StreamedExperts per cr-421)"
                    .into(),
            ));
        }
        let base_pos = self.session.decode.pos_c;
        let segs_before = streamed.stats().graph_segments;
        let pure_cuda = self.can_run_pure_cuda_graph_decode(ctx, model, weights)?;

        if pure_cuda && let Some(bank) = weights {
            ctx.begin_step();
            let new_seq_len = base_pos + 1;
            let rope_pos = self.decode_pos_offset();
            let eff_lora = self.lora.clone();
            let lora_ref = eff_lora
                .as_deref()
                .or(model.lora.as_deref())
                .filter(|l| !l.is_empty());
            self.kv_cache.set_seq_len_host_only(new_seq_len)?;
            let bufs = self.buffers_by_m.get_mut(&1).ok_or_else(|| {
                Error::Config("QwenDecodeSession: missing DecodeGraphBuffers for m=1".into())
            })?;
            bufs.upload_step_inputs_with_rope_and_kv_pos(
                ctx,
                &[token],
                &[rope_pos as i32],
                &[base_pos as i32],
                new_seq_len as i32,
            )?;
            if model.config.ple.is_some() {
                let win = self.session.decode.ple_window.clone();
                let hash_rows = win.hash_candidates(&[token]);
                if let Some(hp) = bank.host_ple() {
                    bufs.upload_ple_staged_rows(ctx, hp, &hash_rows)?;
                } else {
                    bufs.upload_ple_hash_rows(ctx, &hash_rows)?;
                }
            }
            let kv = &mut self.kv_cache;
            record_cuda_whole_token_decode_graph_with_lora_inner(
                ctx,
                model,
                bank,
                kv,
                bufs,
                Some(streamed),
                None,
                lora_ref,
            )?;
            let next_logits = ctx.to_host_f32(&bufs.d_logits)?;
            self.add_readback(next_logits.len() * 4);
            self.session
                .decode
                .step_undrafted_device_token(token, None)
                .map_err(|e| Error::Runtime(format!("step_undrafted_device_token failed: {e}")))?;
            self.last_committed_token = Some(token);
            let segs_step = streamed.stats().graph_segments.saturating_sub(segs_before);
            let hit_eos = eos_token_id == Some(token)
                || self
                    .session
                    .decode
                    .grammar
                    .as_ref()
                    .is_some_and(GrammarState::is_stopped);
            return Ok((
                StreamedStepSummary {
                    committed_token: token,
                    graph_segments: segs_step,
                    hit_eos,
                },
                next_logits,
            ));
        }

        let hp = weights.and_then(GgmlWeightBank::host_ple);
        let rope_base = self.decode_pos_offset();
        let lora_ref = self.effective_lora(model);
        let fwd = ctx.scope(|s| {
            forward_incremental_batch_inner(
                s, model, &self.session.decode, &[token], hp, Some(streamed), rope_base, None,
                lora_ref,
            )
        })?;
        let out0 = fwd.verify_outputs.into_iter().next().expect("m=1 output");
        let next_logits = fwd.logits.into_iter().next().expect("m=1 logits");
        self.add_readback(next_logits.len() * 4);
        let n_slots = self.kv_cache.plan().slots.len();
        for slot_idx in 0..n_slots {
            let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
            self.kv_cache.scatter_kv_token(
                ctx,
                owner_layer,
                base_pos,
                &out0.kv_k[slot_idx],
                &out0.kv_v[slot_idx],
            )?;
        }
        self.session
            .decode
            .step_undrafted_token(token, out0)
            .map_err(|e| Error::Runtime(format!("step_undrafted_token failed: {e}")))?;
        self.kv_cache
            .update_seq_len(ctx, self.session.decode.pos_c)?;
        self.last_committed_token = Some(token);
        let segs_step = streamed.stats().graph_segments.saturating_sub(segs_before);
        let hit_eos = eos_token_id == Some(token)
            || self
                .session
                .decode
                .grammar
                .as_ref()
                .is_some_and(GrammarState::is_stopped);
        Ok((
            StreamedStepSummary {
                committed_token: token,
                graph_segments: segs_step,
                hit_eos,
            },
            next_logits,
        ))
    }

    /// Execute ONE canonical single-pass `M = k + 1` MTP speculative verification step (`mtp.rs`):
    ///
    /// 1. Sample canonical target token `tok0` at `base_pos` from `prev_logits`.
    /// 2. Call `propose_drafts(ctx, pending_h, tok0, max_k)` to draft `[d_1..d_k]` (`k = 1..=3`).
    /// 3. Execute **ONE** batched target verification pass over `candidates = [tok0, d_1..d_k]`
    ///    (`M = eff_k + 1` tokens, reusing the cached `M = k + 1` CUDA graph!).
    /// 4. Verify `candidates[1..=eff_k]` against `verify_fwd.logits[0..eff_k]` respecting grammar
    ///    masks, penalty histograms, and EOS boundaries; commit `[tok0, d_1..d_a]` atomically via
    ///    `DecodeStateMachine` (with GPU KV/GDN/PLE rollback on partial rejection) and return
    ///    `next_logits = verify_fwd.logits[a]` with **ZERO second forward pass**!
    #[allow(clippy::too_many_arguments)]
    pub fn step_mtp_single_pass_verify<F>(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        prev_logits: &[f32],
        params: SamplingParams,
        eos_token_id: Option<u32>,
        propose_drafts: F,
    ) -> Result<(MtpSinglePassStep, Vec<f32>)>
    where
        F: FnMut(&StepCtx, &[f32], u32, usize) -> Result<Vec<u32>>,
    {
        let (step, output) = self.verify_prediction(ctx, model, weights, Prediction::Scores(prev_logits),
            params, eos_token_id, propose_drafts)?;
        let Prediction::Scores(scores) = output else {
            return Err(Error::Runtime("missing MTP scores".into()));
        };
        Ok((step, scores))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_prediction<F>(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        weights: Option<&GgmlWeightBank>,
        input: Prediction<&[f32]>,
        params: SamplingParams,
        eos_token_id: Option<u32>,
        mut propose_drafts: F,
    ) -> Result<(MtpSinglePassStep, Prediction<Vec<f32>>)>
    where
        F: FnMut(&StepCtx, &[f32], u32, usize) -> Result<Vec<u32>>,
    {
        let base_pos = self.session.decode.pos_c;
        let max_k = self.session.decode.step_mode.draft_len();
        let pure_cuda = self.can_run_pure_cuda_graph_decode(ctx, model, weights)?;

        let compact = matches!(input, Prediction::Greedy(_));
        if compact && (!pure_cuda || !params.is_unconstrained_greedy()
            || self.session.decode.grammar.is_some()) {
            return Err(Error::Config("compact MTP requires unconstrained CUDA greedy sampling".into()));
        }
        let mask0: Option<TokenMask> = self
            .session
            .decode
            .grammar
            .as_mut()
            .map(GrammarState::next_mask)
            .transpose()
            .map_err(|e| Error::Runtime(format!("grammar mask0 failed: {e}")))?;

        let tok0 = match input {
            Prediction::Greedy(id) if (id as usize) < model.config.vocab_size => id,
            Prediction::Greedy(_) => return Err(Error::Config("invalid MTP anchor ID".into())),
            Prediction::Scores(prev_logits) => sample_canonical(
                prev_logits,
                mask0.as_ref(),
                &self.session.decode.penalty_histogram,
                &[],
                params,
                base_pos,
            ),
        };

        let tok0_stops = eos_token_id == Some(tok0)
            || self
                .session
                .decode
                .grammar
                .as_ref()
                .is_some_and(|g| g.is_eos_token(tok0));
        let headroom_ok =
            base_pos + self.session.decode.step_mode.required_headroom() <= self.session.decode.capacity;

        let raw_k_drafts = if max_k == 0 || tok0_stops || !headroom_ok {
            Vec::new()
        } else {
            let mut d = propose_drafts(ctx, &self.session.decode.mtp.pending_h, tok0, max_k)?;
            d.truncate(max_k);
            d
        };

        // Undrafted fallback (M = 1) when k = 0, EOS on tok0, near capacity limit, or empty drafts.
        if raw_k_drafts.is_empty() {
            let (graph_outcome, mut fwd, kv_on_dev) =
                self.run_with_prefix(ctx, model, weights, &[tok0], base_pos, &[], compact)?;
            let next_logits = fwd.prediction(0)?;
            if kv_on_dev {
                self.catch_up(ctx, model, weights, &[tok0], &fwd.device_hidden)?;
                self.session
                    .decode
                    .step_undrafted_device_token(tok0, fwd.device_hidden.into_iter().next())
                    .map_err(|e| {
                        Error::Runtime(format!("step_undrafted_device_token failed: {e}"))
                    })?;
            } else {
                let mut out0 = fwd.verify_outputs.into_iter().next().expect("host m=1 output");
                if let Some(ref head) = self.nextn {
                    head.populate_cpu_verify_outputs(
                        ctx,
                        base_pos,
                        &[tok0],
                        &self.session.decode.mtp.pending_h,
                        std::slice::from_mut(&mut out0),
                    )?;
                }
                let n_slots = self.kv_cache.plan().slots.len().min(out0.kv_k.len());
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache.scatter_kv_token(
                        ctx,
                        owner_layer,
                        base_pos,
                        &out0.kv_k[slot_idx],
                        &out0.kv_v[slot_idx],
                    )?;
                }
                self.session
                    .decode
                    .step_undrafted_token(tok0, out0)
                    .map_err(|e| Error::Runtime(format!("step_undrafted_token failed: {e}")))?;
                self.kv_cache
                    .update_seq_len(ctx, self.session.decode.pos_c)?;
            }
            self.last_committed_token = Some(tok0);
            let hit_eos = eos_token_id == Some(tok0)
                || self
                    .session
                    .decode
                    .grammar
                    .as_ref()
                    .is_some_and(GrammarState::is_stopped);
            return Ok((
                MtpSinglePassStep {
                    committed_tokens: vec![tok0],
                    drafts_proposed: 0,
                    drafts_accepted: 0,
                    drafts_rejected: 0,
                    rolled_back: false,
                    graph_outcome,
                    hit_eos,
                },
                next_logits,
            ));
        }

        // Pack `[tok0, d_1, ..., d_{k-1}]` (`len = k <= max_k`) into `begin_draft` and keep `d_k`
        // as the `(k + 1)`-th candidate so `candidates = [tok0, d_1, ..., d_k]` has exact width
        // `M = eff_k + 1 == expected_w`!
        let k = raw_k_drafts.len();
        let mut tx_drafts = Vec::with_capacity(k);
        tx_drafts.push(tok0);
        tx_drafts.extend_from_slice(&raw_k_drafts[..k - 1]);

        let plan = self
            .session
            .decode
            .begin_draft(&tx_drafts)
            .map_err(|e| Error::Runtime(format!("MTP begin_draft failed: {e}")))?;
        let eff_k = plan.effective_drafts.len();
        let tail_tok = if eff_k == k {
            raw_k_drafts[k - 1]
        } else {
            raw_k_drafts
                .get(eff_k.saturating_sub(1))
                .copied()
                .unwrap_or(0)
        };
        let mut candidates = Vec::with_capacity(eff_k + 1);
        candidates.extend_from_slice(&plan.effective_drafts);
        candidates.push(tail_tok);

        if pure_cuda
            && let Some(b1) = self.buffers_by_m.get_mut(&1)
            && (!b1.d_gdn_states.is_empty() || b1.d_ple_conv_history.is_some())
        {
            b1.backup_gdn_states(ctx)?;
        }

        // ONE batched verification pass over all `M = eff_k + 1` candidates!
        let (graph_outcome, mut verify_fwd, kv_on_dev) =
            self.run_with_prefix(ctx, model, weights, &candidates, base_pos, &[], compact)?;

        let mut accepted_spec = 0usize;
        for j in 1..=eff_k {
            let sampled_j = if let Some(ids) = &verify_fwd.winners {
                ids[j - 1]
            } else {
                sample_canonical(
                    &verify_fwd.logits[j - 1],
                    plan.masks.get(j),
                    &self.session.decode.penalty_histogram,
                    &candidates[..j],
                    params,
                    base_pos + j,
                )
            };
            let grammar_ok = if j < eff_k {
                j < plan.valid_grammar_draft_prefix
                    || (j == plan.valid_grammar_draft_prefix
                        && plan
                            .masks
                            .get(j)
                            .is_some_and(|m| m.is_allowed(candidates[j])))
            } else {
                plan.valid_grammar_draft_prefix == eff_k
                    && plan
                        .masks
                        .get(eff_k)
                        .is_none_or(|m| m.is_allowed(candidates[eff_k]))
            };
            if grammar_ok && sampled_j == candidates[j] {
                accepted_spec += 1;
                if eos_token_id == Some(sampled_j)
                    || self
                        .session
                        .decode
                        .grammar
                        .as_ref()
                        .is_some_and(|g| g.is_eos_token(sampled_j))
                {
                    break;
                }
            } else {
                break;
            }
        }

        let commit_count = accepted_spec + 1;
        let rolled_back = accepted_spec < eff_k;

        // Atomic GPU state rollback when any speculative draft was rejected on device.
        if kv_on_dev && rolled_back {
            let has_recurrent_dev = self.buffers_by_m.get(&1).is_some_and(|b1| {
                !b1.d_gdn_states.is_empty() || b1.d_ple_conv_history.is_some()
            });
            if has_recurrent_dev {
                if let Some(b1) = self.buffers_by_m.get_mut(&1) {
                    b1.restore_gdn_states(ctx)?;
                }
                self.kv_cache.truncate(ctx, base_pos)?;
                // The shorter replay is now the source of truth for KV/GDN.
                // Its projection width can change rounding. Keep its logits and
                // carry together instead of sampling the abandoned wider batch.
                let (_, replay, _) = self.run_with_prefix(
                    ctx, model, weights, &candidates[..commit_count], base_pos, &[], compact,
                )?;
                verify_fwd = replay;
            } else {
                self.kv_cache.truncate(ctx, base_pos + commit_count)?;
            }
        }

        type AcceptedKvRow = (Vec<Vec<f32>>, Vec<Vec<f32>>);
        let next_logits = verify_fwd.prediction(accepted_spec)?;
        let accepted_kv_rows: Vec<AcceptedKvRow> = if kv_on_dev {
            Vec::new()
        } else {
            verify_fwd
                .verify_outputs
                .iter()
                .take(commit_count)
                .map(|o| (o.kv_k.clone(), o.kv_v.clone()))
                .collect()
        };

        if !kv_on_dev {
            if let Some(ref head) = self.nextn {
                head.populate_cpu_verify_outputs(
                    ctx,
                    base_pos,
                    &candidates[..commit_count],
                    &self.session.decode.mtp.pending_h,
                    &mut verify_fwd.verify_outputs[..commit_count],
                )?;
            }
            self.session.decode.stage_verify_outputs(verify_fwd.verify_outputs)
                .map_err(|e| Error::Runtime(format!("MTP stage_verify_outputs failed: {e}")))?;
        }
        if accepted_spec < eff_k {
            self.session
                .decode
                .verify_draft(accepted_spec + 1, None)
                .map_err(|e| Error::Runtime(format!("MTP verify_draft failed: {e}")))?;
        } else {
            self.session
                .decode
                .verify_draft(eff_k, Some(candidates[eff_k]))
                .map_err(|e| Error::Runtime(format!("MTP verify_draft(full) failed: {e}")))?;
        }
        let committed_tokens = if kv_on_dev {
            self.catch_up(ctx, model, weights, &candidates[..commit_count], &verify_fwd.device_hidden)?;
            self.session.decode.commit_device_verified(&verify_fwd.device_hidden)
        } else {
            self.session.decode.commit_accepted()
        }.map_err(|e| Error::Runtime(format!("MTP commit_accepted failed: {e}")))?;

        if !kv_on_dev {
            for (i, (ks, vs)) in accepted_kv_rows.iter().enumerate() {
                let abs_pos = base_pos + i;
                let n_slots = self.kv_cache.plan().slots.len().min(ks.len());
                for slot_idx in 0..n_slots {
                    let owner_layer = self.kv_cache.plan().slots[slot_idx].owner_layer;
                    self.kv_cache.scatter_kv_token(
                        ctx,
                        owner_layer,
                        abs_pos,
                        &ks[slot_idx],
                        &vs[slot_idx],
                    )?;
                }
            }
        }
        self.kv_cache
            .update_seq_len(ctx, self.session.decode.pos_c)?;
        self.last_committed_token = committed_tokens.last().copied();

        let hit_eos = committed_tokens.iter().any(|&t| eos_token_id == Some(t))
            || self
                .session
                .decode
                .grammar
                .as_ref()
                .is_some_and(GrammarState::is_stopped);

        Ok((
            MtpSinglePassStep {
                committed_tokens,
                drafts_proposed: eff_k,
                drafts_accepted: accepted_spec,
                drafts_rejected: eff_k - accepted_spec,
                rolled_back,
                graph_outcome,
                hit_eos,
            },
            next_logits,
        ))
    }

    /// Capture an immutable atomic [`PrefixSnapshot`] (flushing GDN/conv/PLE/QSA first and
    /// refusing uncommitted draft or overrun states!).
    pub fn capture_prefix_snapshot(
        &mut self,
        key: ChatPrefixKey,
    ) -> std::result::Result<PrefixSnapshot, StateMachineError> {
        // Pageable snapshots share one limit, independent of the pinned upload cache.
        static HOST: std::sync::OnceLock<std::sync::Arc<strassen::weights::GlobalPinnedHostBudget>> = std::sync::OnceLock::new();
        let budget = HOST.get_or_init(|| strassen::weights::GlobalPinnedHostBudget::with_limit(
            usize::try_from(strassen::weights::host_memory_budget().total).unwrap_or(0),
        ));
        self.capture_with_budget(key, budget)
    }

    pub(crate) fn capture_with_budget(&mut self, key: ChatPrefixKey, host: &std::sync::Arc<strassen::weights::GlobalPinnedHostBudget>)
        -> std::result::Result<PrefixSnapshot, StateMachineError> {
        if !self.session.decode.device_owned {
            let mut snap = self.session.decode.capture_prefix_snapshot(key)?;
            snap.session_model = Some(self.model_id);
            return Ok(snap);
        }
        self.session.decode.validate_snapshot_phase()?;
        let capture = || -> Result<_> {
            let state = &self.session.decode;
            if state.pos_c != self.kv_cache.seq_len() {
                return Err(Error::Config("inconsistent committed prefix length".into()));
            }
            let views = self.prefix_views(state.pos_c)?;
            // Charge the retained image once, including recurrent host mirrors. The
            // cross-process pending charge covers readback until the OS sees the pages.
            let bytes = views.iter().try_fold(0usize, |n, t| n.checked_add(t.byte_len()))
                .ok_or_else(|| Error::Config("prefix size overflow".into()))?;
            let budget = self.engine.vram_budget_bytes();
            if budget != 0 && bytes as u64 > budget {
                return Err(Error::Config("prefix exceeds session working set".into()));
            }
            let charged = bytes.checked_add(state.snapshot_host_bytes(&key))
                .ok_or_else(|| Error::Config("prefix charge overflow".into()))?;
            let (reservation, _pending) = if self.engine.is_cuda() {
                host.try_reserve_live_for_alloc(charged).map(|(r, p)| (r, Some(p)))
            } else {
                // CPU tensor fixtures never perform a CUDA transfer or pin pages.
                host.try_reserve(charged).map(|r| (r, None))
            }.ok_or_else(|| Error::Config(format!("insufficient prefix host budget for {charged} B")))?;
            let ctx = StepCtx::with_engine(self.engine.clone(), 0)?;
            let tensors = views.iter().map(|t| {
                Tensor::from_host_bytes(ctx.to_host_bytes(t)?, t.shape(), t.dtype())
            }).collect::<Result<_>>()?;
            Ok(std::sync::Arc::new(crate::state_machine::DevicePrefix {
                model: self.model_id, plan: self.kv_cache.plan().clone(), tensors, _reservation: reservation,
            }))
        };
        let image = capture().map_err(|e| StateMachineError::InvalidDimensions(e.to_string()))?;
        self.session.decode.capture_with_device(key, Some(image))
    }

    // Keep exactly the live bytes, including packed quantization metadata. A
    // wrapped head has at most two contiguous spans. Never re-encode a KV row.
    fn prefix_views(&self, len: usize) -> Result<Vec<Tensor>> {
        let mut views = Vec::new();
        for slot in &self.kv_cache.plan().slots {
            let (k, v) = self.kv_cache.layer_kv(slot.owner_layer)?;
            let range = slot.visible_range(len);
            for tensor in [k, v] {
                for head in 0..slot.num_kv_heads {
                    let mut pos = range.start;
                    while pos < range.end {
                        let start = slot.physical_slot_for(pos)?;
                        let count = (range.end - pos).min(slot.physical_capacity - start);
                        views.push(tensor.narrow(1, head, 1)?.narrow(2, start, count)?);
                        pos += count;
                    }
                }
            }
        }
        let b = self.buffers_by_m.get(&1)
            .ok_or_else(|| Error::Config("missing prefix history".into()))?;
        views.extend(
            b.d_gdn_states
                .iter()
                .chain(&b.d_gdn_conv_states)
                .chain(&b.d_ple_conv_history)
                .cloned(),
        );
        if b.d_qsa_key_caches.len() != b.d_qsa_pooled_keys.len()
            || b.d_qsa_key_caches.len() != b.qsa_pool_sizes.len()
        {
            return Err(Error::Config("incomplete prefix QSA state".into()));
        }
        for (i, (keys, pools)) in b.d_qsa_key_caches.iter().zip(&b.d_qsa_pooled_keys).enumerate() {
            let width = b.qsa_pool_sizes[i];
            if len > 0 {
                views.push(keys.narrow(0, 0, len)?);
            }
            if len >= width {
                views.push(pools.narrow(0, 0, len / width)?);
            }
        }
        Ok(views)
    }

    /// Restore both `cr-417` [`DecodeStateMachine`] AND fixed-VA [`DeviceKvCache`] from `snapshot`
    /// without reallocating or moving any KV virtual addresses.
    pub fn restore_prefix_snapshot(&mut self, ctx: &StepCtx, snapshot: &PrefixSnapshot) -> Result<()> {
        if ctx.is_capturing() || !std::sync::Arc::ptr_eq(&self.engine, ctx.engine()) {
            return Err(Error::Config("prefix restore needs the owning engine outside capture".into()));
        }
        if snapshot.session_model.is_some_and(|id| id != self.model_id) {
            return Err(Error::Config("prefix model mismatch".into()));
        }
        let mut candidate = self.session.decode.clone();
        candidate
            .restore_committed(snapshot)
            .map_err(|e| Error::Runtime(format!("restore_prefix_snapshot failed: {e}")))?;
        if let Some(image) = &snapshot.device {
            let plan = self.kv_cache.plan();
            if image.model != self.model_id
                || image.plan.kv_dtype != plan.kv_dtype
                || image.plan.slots != plan.slots
                || image.plan.layers != plan.layers
                || image.plan.n_seqs != plan.n_seqs
            {
                return Err(Error::Config("device prefix model or layout mismatch".into()));
            }
            let views = self.prefix_views(snapshot.pos_c)?;
            if views.len() != image.tensors.len() || views.iter().zip(&image.tensors).any(|(t, src)| {
                t.shape() != src.shape() || t.dtype() != src.dtype() || !t.is_contiguous()
            }) {
                return Err(Error::Config("device prefix shape or dtype mismatch".into()));
            }
            for t in &views { t.validate_live()?; }
            // A driver fault cannot safely be rolled back. Quarantine the session
            // until the final fence succeeds and all cursors can publish together.
            self.session.decode.mark_overrun(0);
            for (mut dst, src) in views.into_iter().zip(&image.tensors) {
                copy_into(ctx, src, &mut dst)?;
            }
            self.kv_cache.update_seq_len(ctx, snapshot.pos_c)?;
        } else {
            if self.engine.is_cuda() && snapshot.pos_c != 0 {
                return Err(Error::Config("CUDA restore requires a device prefix".into()));
            }
            self.kv_cache.validate_host_prefix(&candidate.kv)?;
            self.session.decode.mark_overrun(0);
            self.kv_cache.sync_from_state_machine(ctx, &candidate.kv)?;
            if snapshot.pos_c == 0 {
                self.buffers_by_m.get_mut(&1)
                    .ok_or_else(|| Error::Config("missing prefix history".into()))?.clear_history(ctx)?;
            }
        }
        self.engine.sync_compute()?;
        self.session.decode = candidate;
        if snapshot.pos_c == 0 {
            self.decode_rope_pos_delta = 0;
        }
        self.last_committed_token = snapshot.committed_tokens.last().copied();
        Ok(())
    }
}

type PendingExpertStack = (Vec<u8>, Option<GgmlType>, Option<DType>, usize, usize, usize);
#[derive(Default)]
struct PendingCozyExperts { gate: Option<PendingExpertStack>, up: Option<PendingExpertStack>, down: Option<PendingExpertStack> }
fn parse_moe_layer_idx(k: &str) -> Option<usize> { k.strip_prefix("model.layers.")?.split('.').next()?.parse().ok() }
fn is_stacked_expert_proj_key(k: &str) -> bool { k.ends_with(".mlp.experts.gate_proj.weight") || k.ends_with(".mlp.experts.up_proj.weight") || k.ends_with(".mlp.experts.down_proj.weight") }
fn stash_pending_expert(map: &mut BTreeMap<usize, PendingCozyExperts>, li: usize, k: &str, buf: Vec<u8>, gt: Option<GgmlType>, dt: Option<DType>, sh: &[usize]) {
    let (e, rec) = (map.entry(li).or_default(), (buf, gt, dt, sh[0], sh[1], sh[2]));
    if k.ends_with(".gate_proj.weight") { e.gate = Some(rec); } else if k.ends_with(".up_proj.weight") { e.up = Some(rec); } else if k.ends_with(".down_proj.weight") { e.down = Some(rec); }
}
fn assemble_pending_expert_store(pending: BTreeMap<usize, PendingCozyExperts>) -> Result<HostExpertStore> {
    let mut store = HostExpertStore::new();
    for (layer_idx, p) in pending {
        let (Some((gr, gt, gd, n, inter, hidden)), Some((ur, ut, ud, nu, _, _)), Some((dr, dt, dd, nd, _, _))) = (p.gate, p.up, p.down) else { return Err(Error::Weights(format!("StreamedExperts layer {layer_idx} missing expert stack"))); };
        let stride = |r, c, ty: Option<GgmlType>, d: Option<DType>| match (ty, d) { (Some(g), _) => Ok(r * g.row_bytes(c)?), (None, Some(x)) => Ok(r * c * x.byte_size()), _ => Err(Error::Weights("missing expert dtype".into())) };
        let (gs, us, ds) = (stride(inter, hidden, gt, gd)?, stride(inter, hidden, ut, ud)?, stride(hidden, inter, dt, dd)?);
        if nu != n || nd != n || gr.len() < n * gs || ur.len() < n * us || dr.len() < n * ds { return Err(Error::Weights(format!("StreamedExperts layer {layer_idx} truncated expert stack"))); }
        let format = match (gt, ut, dt) { (Some(a), Some(b), Some(c)) => ExpertSlabFormat::Ggml { gate_type: a, up_type: b, down_type: c }, _ => ExpertSlabFormat::Plain { dtype: gd.unwrap_or(DType::F32) } };
        for eid in 0..n { store.insert(HostExpertSlab { layer_idx, expert_id: eid, inter, hidden, format, gate_bytes: gr[eid * gs..(eid + 1) * gs].to_vec(), up_bytes: ur[eid * us..(eid + 1) * us].to_vec(), down_bytes: dr[eid * ds..(eid + 1) * ds].to_vec() }); }
    }
    Ok(store)
}

#[inline]
fn l2_inv_norm(v: &[f32], eps: f32) -> f32 {
    let sq: f32 = v.iter().map(|&x| x * x).sum();
    1.0_f32 / (sq + eps).sqrt()
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[cfg(test)]
mod decode_regression;

#[cfg(test)]
mod moe_mmq_tests {
    use super::*;
    use crate::model::MoeExpertWeights;
    use strassen::{QuantLane, SmArch, engine::Engine, weights::WeightLoader};

    fn load_test_moe(loader: &WeightLoader, lp: &str, e: usize, top_k: usize, d: usize, inter: usize) -> Result<MoeMlpLayer> {
        let mg = loader.pp(lp).pp("mlp");
        let sg = mg.pp("shared_expert");
        let experts = (0..e)
            .map(|i| {
                let eg = mg.pp(format!("experts.{i}"));
                Ok(MoeExpertWeights {
                    gate_proj: eg.linear("gate_proj", d, inter)?,
                    up_proj: eg.linear("up_proj", d, inter)?,
                    down_proj: eg.linear("down_proj", inter, d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MoeMlpLayer {
            router_weight: mg.tensor("gate.weight", [e, d])?,
            experts,
            top_k,
            shared_expert: Some(DenseMlpLayer {
                gate_proj: sg.linear("gate_proj", d, inter)?,
                up_proj: sg.linear("up_proj", d, inter)?,
                down_proj: sg.linear("down_proj", inter, d)?,
                use_geglu: false,
            }),
            shared_expert_gate: Some(mg.linear_no_quant("shared_expert_gate", d, 1)?),
        })
    }

    #[test]
    fn moe_topk_expert_support_and_cpu_fallback_with_shared_expert() {
        for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 288, 384, 512, 576] {
            assert!(is_supported_ggml_topk_moe_experts(n), "expected {n} supported");
        }
        for n in [0, 3, 6, 12, 60, 192, 600] {
            assert!(!is_supported_ggml_topk_moe_experts(n), "expected {n} unsupported");
        }
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let loader = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 11);
        let (e, d, inter, seq) = (4, 32, 16, 5);
        let moe = load_test_moe(&loader, "m", e, 2, d, inter).unwrap();
        let x_vals: Vec<f32> = (0..seq * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let x = ctx.from_host_f32(&x_vals, [1, seq, d]).unwrap();
        let y = forward_moe_dense_or_ggml(&ctx, None, "m", &moe, &x, seq, d).unwrap();
        assert_eq!(y.shape(), &[1, seq, d]);
        assert!(ctx.to_host_f32(&y).unwrap().iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "cuda")]
    fn encode_q8_0_rows(vals: &[f32]) -> Vec<u8> {
        let f32_to_f16 = |v: f32| -> u16 {
            let (b, s) = (v.to_bits(), ((v.to_bits() >> 16) & 0x8000) as u16);
            let (e, m) = (((b >> 23) & 0xFF) as i32 - 112, b & 0x007F_FFFF);
            if e <= 0 { s } else if e >= 31 { s | 0x7C00 } else { s | ((e as u16) << 10) | ((m + 0x1000) >> 13) as u16 }
        };
        let mut out = Vec::with_capacity((vals.len() / 32) * 34);
        for blk in vals.as_chunks::<32>().0 {
            let d = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs())) / 127.0_f32;
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0_f32 };
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            out.extend(blk.iter().map(|&v| ((v * inv_d).round().clamp(-127.0, 127.0) as i8) as u8));
        }
        out
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA GPU and matching strassen sidecar"]
    fn cuda_moe_prefill_mmq_and_multi_row_glu_parity() -> Result<()> {
        use strassen::nn::{ggml_mmvq_into, ggml_quantize_q8_1};
        let engine = Engine::cuda(strassen::EngineConfig::new())?;
        let ctx = StepCtx::with_engine(engine.clone(), 128 * 1024 * 1024)?;
        let loader = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 42);
        let (n_experts, top_k, hidden) = (16, 4, 256);
        let synth = |len: usize, seed: usize| -> Vec<f32> {
            (0..len).map(|i| (((i * 31 + seed * 17) % 1009) as f32 * 0.011).sin() * 0.25).collect()
        };

        for (inter, seq_lens) in [(256usize, &[17usize, 1100usize][..]), (192usize, &[17usize][..])] {
            let mut bank = GgmlWeightBank::new();
            let (lp, sp) = ("model.layers.0", "model.layers.0.mlp.shared_expert");
            for (k, shape, seed) in [
                (format!("{lp}.mlp.gate.weight"), vec![n_experts, hidden], 1),
                (format!("{lp}.mlp.experts.gate_proj.weight"), vec![n_experts, inter, hidden], 2),
                (format!("{lp}.mlp.experts.up_proj.weight"), vec![n_experts, inter, hidden], 3),
                (format!("{lp}.mlp.experts.down_proj.weight"), vec![n_experts, hidden, inter], 4),
                (format!("{sp}.gate_proj.weight"), vec![inter, hidden], 5),
                (format!("{sp}.up_proj.weight"), vec![inter, hidden], 6),
                (format!("{sp}.down_proj.weight"), vec![hidden, inter], 7),
            ] {
                let n: usize = shape.iter().product();
                bank.register_ggml_raw(&ctx, k, shape, GgmlType::Q8_0, &encode_q8_0_rows(&synth(n, seed)))?;
            }
            let moe = load_test_moe(&loader, lp, n_experts, top_k, hidden, inter)?;
            let (g_u8, g_ty, g_pl) = bank.get_ggml_moe_stack(&format!("{lp}.mlp.experts.gate_proj.weight"), n_experts, inter, hidden)?.unwrap();
            let (u_u8, u_ty, u_pl) = bank.get_ggml_moe_stack(&format!("{lp}.mlp.experts.up_proj.weight"), n_experts, inter, hidden)?.unwrap();
            let (dn_u8, dn_ty, dn_pl) = bank.get_ggml_moe_stack(&format!("{lp}.mlp.experts.down_proj.weight"), n_experts, hidden, inter)?.unwrap();
            let stacked = Some((
                (g_u8, g_ty, g_pl.moe_experts.unwrap().expert_stride_bytes as usize),
                (u_u8, u_ty, u_pl.moe_experts.unwrap().expert_stride_bytes as usize),
                (dn_u8, dn_ty, dn_pl.moe_experts.unwrap().expert_stride_bytes as usize),
            ));

            for &seq in seq_lens {
                let x = ctx.from_host_f32(&synth(seq * hidden, 9 + seq), [1, seq, hidden])?;
                let y_batched = forward_moe_dense_or_ggml(&ctx, Some(&bank), lp, &moe, &x, seq, hidden)?;
                let y_ref = forward_moe_per_expert_fallback(&ctx, Some(&bank), lp, &moe, &x.view([seq, hidden])?, seq, hidden, inter, stacked)?;
                let (b_vals, r_vals) = (ctx.to_host_f32(&y_batched)?, ctx.to_host_f32(&y_ref)?);
                assert!(b_vals.iter().all(|v| v.is_finite()));
                let max_diff = b_vals.iter().zip(&r_vals).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                assert!(max_diff < 1e-2, "inter={inter} seq={seq} max_diff={max_diff}");
                let argmax = |s: &[f32]| s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                assert_eq!(argmax(&b_vals[(seq - 1) * hidden..]), argmax(&r_vals[(seq - 1) * hidden..]));
            }

            if inter == 256 {
                let (sg_u8, sg_ty, _) = bank.get_ggml_matrix(&format!("{sp}.gate_proj.weight"), inter, hidden)?.unwrap();
                let (su_u8, su_ty, _) = bank.get_ggml_matrix(&format!("{sp}.up_proj.weight"), inter, hidden)?.unwrap();
                let stride = GgmlType::q8_1_row_bytes(hidden);
                for m in 1..=4 {
                    let x_q8 = ggml_quantize_q8_1(&ctx, &ctx.from_host_f32(&synth(m * hidden, 30 + m), [m, hidden])?)?;
                    let ids_bytes: Vec<u8> = (0..m * top_k).flat_map(|i| (((i * 5 + 1) % n_experts) as i32).to_le_bytes()).collect();
                    let mut ids_dev = ctx.alloc([m, top_k], DType::I32)?;
                    copy_into(&ctx, &Tensor::from_host_bytes(ids_bytes, [m, top_k], DType::I32)?, &mut ids_dev)?;

                    let mut sh_multi = ctx.alloc([m, inter], DType::F32)?;
                    ggml_mmvq_glu_rows_into(&ctx, su_u8, sg_u8, su_ty, &x_q8, &mut sh_multi, inter, hidden, m, GgmlGluOp::Swiglu)?;
                    let sh_single = ctx.alloc([m, inter], DType::F32)?;
                    let sh_fusion = GgmlMmvqFusion { gate: Some(sg_u8), x_bias: None, gate_bias: None, glu_op: GgmlGluOp::Swiglu, glu_limit: 0.0 };
                    for r in 0..m {
                        ggml_mmvq_into(&ctx, su_u8, sg_ty, &x_q8.narrow(0, r * stride, stride)?, &mut sh_single.narrow(0, r, 1)?, inter, hidden, 1, Some(sh_fusion))?;
                    }
                    assert_eq!(ctx.to_host_bytes(&sh_multi)?, ctx.to_host_bytes(&sh_single)?);

                    let mut r_multi = ctx.alloc([m, top_k, inter], DType::F32)?;
                    let r_fusion = GgmlMmvqFusion { gate: Some(g_u8), x_bias: None, gate_bias: None, glu_op: GgmlGluOp::Swiglu, glu_limit: 0.0 };
                    ggml_moe_mmvq_into(&ctx, u_u8, u_ty, &x_q8, &ids_dev, &mut r_multi, n_experts, inter, hidden, m, top_k, 1, Some(r_fusion))?;
                    let r_single = ctx.alloc([m, top_k, inter], DType::F32)?;
                    for r in 0..m {
                        ggml_moe_mmvq_into(&ctx, u_u8, g_ty, &x_q8.narrow(0, r * stride, stride)?, &ids_dev.narrow(0, r, 1)?, &mut r_single.narrow(0, r, 1)?, n_experts, inter, hidden, 1, top_k, 1, Some(r_fusion))?;
                    }
                    if m == 1 {
                        assert_eq!(ctx.to_host_bytes(&r_multi)?, ctx.to_host_bytes(&r_single)?);
                    } else {
                        let (mv, sv) = (ctx.to_host_f32(&r_multi)?, ctx.to_host_f32(&r_single)?);
                        assert!(mv.iter().all(|v| v.is_finite()));
                        assert!(mv.iter().zip(&sv).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max) < 1e-4);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod pr_l4_tests {
    use cozytensors::format::{
        ClassRef, Component, Config as WireConfig, Header, Location, Metadata, ObjectRef,
        Tensor as WireTensor,
    };
    use strassen::{QuantLane, SmArch, engine::Engine, weights::WeightLoader};
    use super::*;
    use crate::config::QwenArch;

    #[test]
    fn swa_prefill_masks_positions_beyond_sliding_window() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        cfg.num_hidden_layers = 1;
        cfg.layer_attention.truncate(1); // sliding_window = Some(4)
        cfg.layer_ffn.truncate(1);
        let bank = GgmlWeightBank::new();
        let m_swa = QwenLmModel::load(cfg.clone(), &WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 41)).unwrap();
        let (base_ids, mut alt_ids) = ([1u32, 2, 3, 4, 5, 6], [1u32, 2, 3, 4, 5, 6]);
        alt_ids[0] = 31; // pos 5 attends only to [2, 3, 4, 5] when window=4
        let d = cfg.hidden_size;
        let b_v = ctx.to_host_f32(&prefill_hidden_states_cuda(&ctx, &m_swa, &bank, &base_ids, 1).unwrap()[0]).unwrap();
        let a_v = ctx.to_host_f32(&prefill_hidden_states_cuda(&ctx, &m_swa, &bank, &alt_ids, 1).unwrap()[0]).unwrap();
        assert_eq!(&b_v[5 * d..6 * d], &a_v[5 * d..6 * d]);

        let mut cfg_full = cfg;
        if let LayerAttentionKind::FullAttention { sliding_window, .. } = &mut cfg_full.layer_attention[0] {
            *sliding_window = None;
        }
        let m_full = QwenLmModel::load(cfg_full, &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 41)).unwrap();
        let fb = ctx.to_host_f32(&prefill_hidden_states_cuda(&ctx, &m_full, &bank, &base_ids, 1).unwrap()[0]).unwrap();
        let fa = ctx.to_host_f32(&prefill_hidden_states_cuda(&ctx, &m_full, &bank, &alt_ids, 1).unwrap()[0]).unwrap();
        assert_ne!(&fb[5 * d..6 * d], &fa[5 * d..6 * d]);
    }

    #[test]
    fn ggml_weight_bank_skips_gemma4_audio_0d_scalars_and_decode_gates_accept_g4_m3() {
        let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1 << 20).unwrap();
        let chunk = [0.75_f32.to_le_bytes(); 4].concat();
        let header = Header::new(
            vec![ObjectRef::of(&chunk)],
            None,
            vec![Component {
                name: "text_encoder".into(),
                class: ClassRef::new("cozy", "1", "Gemma4"),
                config: WireConfig::new(),
                tensors: vec![
                    WireTensor {
                        key: "model.audio_tower.layers.11.feed_forward1.ffw_layer_1.input_max".into(),
                        dtype: WireDtype::F32, shape: vec![],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4 }),
                    },
                    WireTensor {
                        key: "model.audio_model.norm.weight".into(),
                        dtype: WireDtype::F32, shape: vec![4],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 16 }),
                    },
                    WireTensor {
                        key: "model.language_model.layers.3.layer_scalar".into(),
                        dtype: WireDtype::F32, shape: vec![],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4 }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        ).unwrap();
        let bank = GgmlWeightBank::load_from_cozytensors_with_reader(&ctx, &header, "text_encoder", true, |loc, dst| {
            let off = loc.offset as usize;
            dst.copy_from_slice(&chunk[off..off + dst.len()]);
            Ok(())
        }).unwrap();
        assert_eq!(bank.layer_scalar(3), Some(0.75));
        assert!(bank.get("model.audio_tower.layers.11.feed_forward1.ffw_layer_1.input_max").is_none());
        assert!(bank.get("model.audio_model.norm.weight").is_none());

        let mut g4 = QwenLmConfig::tiny_for_arch(QwenArch::Gemma4);
        g4.final_logit_softcapping = Some(30.0);
        validate_decode_layers(&g4, &bank, false).unwrap();
        assert!(!needs_incremental_prefill(&g4, 0));

        let mut m3 = QwenLmConfig::tiny_for_arch(QwenArch::Mistral3);
        validate_decode_layers(&m3, &bank, false).unwrap();
        assert!(!needs_incremental_prefill(&m3, 0));
        assert_eq!(rope_mode_for_model(&m3), GgmlRopeMode::Neox);
        m3.rope_is_neox = false;
        assert_eq!(rope_mode_for_model(&m3), GgmlRopeMode::Normal);

        let plan = KvCachePlan::from_config(&m3, KvDType::F16, 128, 2, 1).unwrap();
        let mut bufs = DecodeGraphBuffers::allocate(&ctx, &m3, &plan, 2).unwrap();
        bufs.upload_step_inputs(&ctx, &[1, 2], &[0, 4]).unwrap();
        let scales = ctx.to_host_f32(bufs.d_attn_temp_scale.as_ref().unwrap()).unwrap();
        assert!((scales[0] - 1.0).abs() < 1e-6);
        assert!((scales[m3.num_attention_heads * m3.head_dim] - (1.0 + 0.1 * 2.0_f32.ln())).abs() < 1e-6);

        let g4_bufs = DecodeGraphBuffers::allocate(&ctx, &g4, &KvCachePlan::from_config(&g4, KvDType::F16, 128, 1, 1).unwrap(), 1).unwrap();
        assert!(g4_bufs.d_neg_one.is_some());
        assert_eq!(ctx.to_host_f32(&g4_bufs.d_proportional_rope_freqs[&(16, 4)]).unwrap(), vec![1.0, 1.0, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30]);
    }

    #[test]
    fn pr_l5b_vision_prefill_deepstack_mrope_modality_and_decode_offset() {
        use crate::lora::LlmLoraSet;
        use crate::vision::{VisionEncodeOutput, build_vision_prefill_injection};
        use strassen::{QuantLane, SmArch};
        use strassen::engine::Engine;
        use strassen::weights::WeightLoader;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3Vl);
        let d = cfg.hidden_size;
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101);
        let model = loader.pinned_group("pr_l5b_vl", |g| QwenLmModel::load(cfg.clone(), g)).unwrap().into_inner();
        let bank = GgmlWeightBank::new();

        // 7-token prompt with a 2x2 merged image grid `(1, 2, 2)` at indices [2, 3, 4, 5]:
        // text 0,1 -> (0,0,0), (1,1,1); grid (1,2,2) at cur=2 -> max=3, span=2 -> next=4; text 6 -> (4,4,4).
        // Therefore max_mrope_pos + 1 = 5 < seq_len = 7!
        let tokens = [1u32, 2, 55, 55, 55, 55, 3];
        let vis_vals: Vec<f32> = (0..4 * d).map(|i| 0.25 + (i as f32) * 0.01).collect();
        let ds0_vals: Vec<f32> = (0..4 * d).map(|i| 0.50 - (i as f32) * 0.005).collect();
        let vis_t = ctx.from_host_f32_as_bf16(&vis_vals, [4, d]).unwrap();
        let ds0_t = ctx.from_host_f32_as_bf16(&ds0_vals, [4, d]).unwrap();
        let inj_no_ds = build_vision_prefill_injection(
            &tokens, Some(55), None,
            VisionEncodeOutput { visual_embeds: vis_t.clone(), deepstack_features: vec![], merged_grids: vec![(1, 2, 2)] },
        ).unwrap();
        let inj_ds = build_vision_prefill_injection(
            &tokens, Some(55), None,
            VisionEncodeOutput { visual_embeds: vis_t, deepstack_features: vec![ds0_t.clone()], merged_grids: vec![(1, 2, 2)] },
        ).unwrap();

        // Check 4-axis M-RoPE + MiniMax-H3 modality tags (`0` = text, `1` = visual).
        let pos4 = build_mrope_pos_4d_i32(tokens.len(), 0, Some(&inj_ds)).unwrap();
        assert_eq!(&pos4[0..7], &[0, 1, 2, 2, 2, 2, 4]);
        assert_eq!(&pos4[7..14], &[0, 1, 2, 2, 3, 3, 4]);
        assert_eq!(&pos4[14..21], &[0, 1, 2, 3, 2, 3, 4]);
        assert_eq!(&pos4[21..28], &[0, 0, 1, 1, 1, 1, 0]);

        // (a) Embedding scatter overwrites `image_pad_indices` ONLY.
        let emb_spec = PrefillExtractSpec { extract_embedding: true, extract_layers: vec![], early_exit_layer: Some(0), ..PrefillExtractSpec::default() };
        let (mut cap_txt, mut cap_vis) = (LayerCapture::new(&emb_spec, model.layers.len()).unwrap(), LayerCapture::new(&emb_spec, model.layers.len()).unwrap());
        prefill_selected_cuda_with_vision_and_lora(&ctx, &model, &bank, &tokens, None, None, &mut cap_txt).unwrap();
        prefill_selected_cuda_with_vision_and_lora(&ctx, &model, &bank, &tokens, Some(&inj_no_ds), None, &mut cap_vis).unwrap();
        let e_txt = ctx.to_host_f32(&cap_txt.into_layers()[0]).unwrap();
        let e_vis = ctx.to_host_f32(&cap_vis.into_layers()[0]).unwrap();
        let vis_bf16 = ctx.to_host_f32(&inj_no_ds.visual_embeds).unwrap();
        for t in 0..tokens.len() {
            let row_txt = &e_txt[t * d..(t + 1) * d];
            let row_vis = &e_vis[t * d..(t + 1) * d];
            if (2..=5).contains(&t) {
                let expected = &vis_bf16[(t - 2) * d..(t - 1) * d];
                assert!(row_vis.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5));
            } else {
                assert_eq!(row_vis, row_txt, "non-visual row {t} must remain unchanged");
            }
        }

        // (b) DeepStack modifies layer 0 output ONLY at `image_pad_indices` by exact `+ds0`.
        let n_layers = model.layers.len();
        let out_no_ds = prefill_hidden_states_cuda_with_vision_and_lora(&ctx, &model, &bank, &tokens, n_layers, Some(&inj_no_ds), None).unwrap();
        let out_ds = prefill_hidden_states_cuda_with_vision_and_lora(&ctx, &model, &bank, &tokens, n_layers, Some(&inj_ds), None).unwrap();
        let l0_no = ctx.to_host_f32(&out_no_ds[0]).unwrap();
        let l0_ds = ctx.to_host_f32(&out_ds[0]).unwrap();
        let ds0_bf16 = ctx.to_host_f32(&ds0_t).unwrap();
        for t in 0..tokens.len() {
            for c in 0..d {
                let diff = l0_ds[t * d + c] - l0_no[t * d + c];
                if (2..=5).contains(&t) {
                    assert!((diff - ds0_bf16[(t - 2) * d + c]).abs() < 2e-2, "deepstack delta mismatch at ({t},{c})");
                } else {
                    assert_eq!(diff, 0.0, "deepstack leaked into non-visual row {t}");
                }
            }
        }
        // `QwenLmModel::forward_prefill_with_vision` matches `prefill_hidden_states_cuda_with_vision_and_lora`.
        let m_out = ctx.to_host_f32(&model.forward_prefill_with_vision(&ctx, &tokens, Some(&inj_ds)).unwrap()).unwrap();
        let c_out = ctx.to_host_f32(out_ds.last().unwrap()).unwrap();
        let mc_err = m_out.iter().zip(&c_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(mc_err < 1e-2, "model vs cuda prefill max_diff={mc_err}");

        // (c) `QwenDecodeSession::prefill_with_vision` advances `decode_pos_offset` to `max_mrope_pos + 1 = 5` (NOT 7!).
        let mut sess = QwenDecodeSession::new(
            &ctx, &model, "vl", 42, DecodeStepMode::SingleStepOverlap, KvDType::F16, 32, None, false,
        ).unwrap();
        sess.prefill_with_vision(&ctx, &model, Some(&bank), &tokens, Some(&inj_ds)).unwrap();
        assert_eq!(sess.session.decode.pos_c, 7);
        assert_eq!(sess.decode_pos_offset(), 5);

        let snap = sess.session.decode.clone();
        let mut force_tok4 = vec![0.0f32; cfg.vocab_size];
        force_tok4[4] = 100.0;
        let (sum, dec_logits) = sess.step_from_logits(
            &mut ctx, &model, Some(&bank), &force_tok4, SamplingParams::greedy(), None, None,
        ).unwrap();
        assert_eq!(sum.committed_tokens, vec![4]);
        assert_eq!(sess.session.decode.pos_c, 8);
        assert_eq!(sess.decode_pos_offset(), 6);

        let ref_right = forward_incremental_batch_inner(
            &ctx, &model, &snap, &[4], None, None, 5, None, None::<&LlmLoraSet>,
        ).unwrap();
        let ref_wrong = forward_incremental_batch_inner(
            &ctx, &model, &snap, &[4], None, None, 7, None, None::<&LlmLoraSet>,
        ).unwrap();
        let err_right = dec_logits.iter().zip(&ref_right.logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_wrong = dec_logits.iter().zip(&ref_wrong.logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_right < 1e-5, "decode step did not use RoPE pos 5 (err={err_right})");
        assert!(err_wrong > 1e-3, "decode step unexpectedly matched wrong RoPE pos 7 (err={err_wrong})");
    }

    #[test]
    fn pr_l5b_lora_exact_parity_all_seven_targets_and_zero_overhead() {
        use crate::lora::{LlmLoraAdapter, LlmLoraSet};
        use strassen::SmArch;
        use strassen::engine::Engine;
        use strassen::weights::WeightLoader;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let mut cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
        cfg.num_hidden_layers = 1;
        cfg.layer_attention.truncate(1);
        cfg.layer_ffn.truncate(1);
        let (d, q_out, kv_out, inter, vocab) = (
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim,
            cfg.num_key_value_heads * cfg.head_dim, cfg.intermediate_size, cfg.vocab_size,
        );

        let det = |seed: usize, n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| ((((i.wrapping_mul(37).wrapping_add(seed * 131)) % 97) as f32) / 48.5 - 1.0) * scale).collect()
        };
        let specs: [(&str, &str, usize, usize); 7] = [
            ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_proj.weight", q_out, d),
            ("model.layers.0.self_attn.k_proj", "model.layers.0.self_attn.k_proj.weight", kv_out, d),
            ("model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.v_proj.weight", kv_out, d),
            ("model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.o_proj.weight", d, q_out),
            ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.gate_proj.weight", inter, d),
            ("model.layers.0.mlp.up_proj", "model.layers.0.mlp.up_proj.weight", inter, d),
            ("model.layers.0.mlp.down_proj", "model.layers.0.mlp.down_proj.weight", d, inter),
        ];

        let (mut base_map, mut merged_map) = (BTreeMap::new(), BTreeMap::new());
        let mut add_both = |k: &str, v: Vec<f32>, s: Vec<usize>| {
            let t = ctx.from_host_f32(&v, s).unwrap();
            base_map.insert(k.to_owned(), t.clone());
            merged_map.insert(k.to_owned(), t);
        };
        add_both("model.embed_tokens.weight", det(1, vocab * d, 0.3), vec![vocab, d]);
        add_both("lm_head.weight", det(2, vocab * d, 0.3), vec![vocab, d]);
        add_both("model.norm.weight", vec![1.0; d], vec![d]);
        add_both("model.layers.0.input_layernorm.weight", vec![1.0; d], vec![d]);
        add_both("model.layers.0.post_attention_layernorm.weight", vec![1.0; d], vec![d]);
        add_both("model.layers.0.self_attn.q_norm.weight", vec![1.0; cfg.head_dim], vec![cfg.head_dim]);
        add_both("model.layers.0.self_attn.k_norm.weight", vec![1.0; cfg.head_dim], vec![cfg.head_dim]);

        let (rank, alpha, strength) = (2usize, 6.0f32, 0.75f32);
        let eff_scale = strength * (alpha / rank as f32);
        let (mut st_hdr, mut st_data) = (serde_json::Map::new(), Vec::<u8>::new());
        let mut push_st = |k: String, shape: Vec<usize>, vals: &[f32]| {
            let s = st_data.len();
            for &v in vals { st_data.extend_from_slice(&v.to_le_bytes()); }
            st_hdr.insert(k, serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [s, st_data.len()] }));
        };
        for (idx, &(stem, hf_k, out_f, in_f)) in specs.iter().enumerate() {
            let w_base = det(10 + idx * 3, out_f * in_f, 0.2);
            let a = det(11 + idx * 3, rank * in_f, 0.25);
            let b = det(12 + idx * 3, out_f * rank, 0.25);
            let mut w_merged = w_base.clone();
            for o in 0..out_f {
                for i in 0..in_f {
                    let mut delta = 0.0f32;
                    for r in 0..rank { delta += b[o * rank + r] * a[r * in_f + i]; }
                    w_merged[o * in_f + i] += eff_scale * delta;
                }
            }
            base_map.insert(hf_k.into(), ctx.from_host_f32(&w_base, [out_f, in_f]).unwrap());
            merged_map.insert(hf_k.into(), ctx.from_host_f32(&w_merged, [out_f, in_f]).unwrap());
            push_st(format!("base_model.model.{stem}.lora_A.weight"), vec![rank, in_f], &a);
            push_st(format!("base_model.model.{stem}.lora_B.weight"), vec![out_f, rank], &b);
        }
        let hb = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_bytes = (hb.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(&hb);
        st_bytes.extend_from_slice(&st_data);

        let model_base = QwenLmModel::load(cfg.clone(), &WeightLoader::from_persistent_tensors(base_map)).unwrap();
        let model_merged = QwenLmModel::load(cfg, &WeightLoader::from_persistent_tensors(merged_map)).unwrap();
        let lora = Arc::new(LlmLoraSet::new().with_adapter(
            LlmLoraAdapter::from_safetensors_bytes(&ctx, "test_peft", &st_bytes, Some(alpha), false, strength).unwrap(),
        ));
        let lora_zero = Arc::new(LlmLoraSet::new().with_adapter(
            LlmLoraAdapter::from_safetensors_bytes(&ctx, "zero_peft", &st_bytes, Some(alpha), false, 0.0).unwrap(),
        ));
        let bank = GgmlWeightBank::new();
        let tokens = [3u32, 7, 11, 5];

        // 1. `QwenLmModel::forward_prefill_with_vision_and_lora` & `prefill_hidden_states_cuda_with_vision_and_lora`.
        let h_base = ctx.to_host_f32(&model_base.forward_prefill_with_vision(&ctx, &tokens, None).unwrap()).unwrap();
        let h_merged = ctx.to_host_f32(&model_merged.forward_prefill_with_vision(&ctx, &tokens, None).unwrap()).unwrap();
        let h_lora = ctx.to_host_f32(&model_base.forward_prefill_with_vision_and_lora(&ctx, &tokens, None, Some(&lora)).unwrap()).unwrap();
        let h_zero = ctx.to_host_f32(&model_base.forward_prefill_with_vision_and_lora(&ctx, &tokens, None, Some(&lora_zero)).unwrap()).unwrap();
        let h_cuda_lora = ctx.to_host_f32(&prefill_hidden_states_cuda_with_vision_and_lora(&ctx, &model_base, &bank, &tokens, 1, None, Some(&lora)).unwrap()[0]).unwrap();
        let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff(&h_base, &h_merged) > 1e-2, "LoRA delta should materially change outputs");
        assert!(max_diff(&h_lora, &h_merged) < 1e-4, "model.rs LoRA != manual W + scale*B@A");
        assert!(max_diff(&h_cuda_lora, &h_merged) < 1e-4, "cuda prefill LoRA != manual W + scale*B@A");
        assert_eq!(max_diff(&h_zero, &h_base), 0.0, "strength=0.0 LoRA must have exact 0.0 diff");

        // 2. `QwenDecodeSession` prefill + decode step parity + `DecodeGraphKey` discrimination.
        let mut s_base = QwenDecodeSession::new(&ctx, &model_base, "b", 1, DecodeStepMode::SingleStepOverlap, KvDType::F16, 32, None, false).unwrap();
        let mut s_lora = QwenDecodeSession::new(&ctx, &model_base, "l", 1, DecodeStepMode::SingleStepOverlap, KvDType::F16, 32, None, false).unwrap();
        let mut s_merged = QwenDecodeSession::new(&ctx, &model_merged, "m", 1, DecodeStepMode::SingleStepOverlap, KvDType::F16, 32, None, false).unwrap();
        let key_none = s_lora.graph_key_for(&ctx, 1).unwrap();
        s_lora.set_lora(Some(Arc::clone(&lora)));
        let key_active = s_lora.graph_key_for(&ctx, 1).unwrap();
        assert_ne!(key_none, key_active, "attaching LoRA must change DecodeGraphKey");

        let p_lora = s_lora.prefill_prompt(&ctx, &model_base, Some(&bank), &tokens).unwrap();
        let p_merged = s_merged.prefill_prompt(&ctx, &model_merged, Some(&bank), &tokens).unwrap();
        assert!(max_diff(&p_lora, &p_merged) < 1e-4, "session prefill LoRA mismatch");
        let mut force_tok9 = vec![0.0f32; vocab];
        force_tok9[9] = 100.0;
        let (_, d_lora) = s_lora.step_from_logits(&mut ctx, &model_base, Some(&bank), &force_tok9, SamplingParams::greedy(), None, None).unwrap();
        let (_, d_merged) = s_merged.step_from_logits(&mut ctx, &model_merged, Some(&bank), &force_tok9, SamplingParams::greedy(), None, None).unwrap();
        assert!(max_diff(&d_lora, &d_merged) < 1e-4, "session decode LoRA mismatch");

        s_base.set_lora(Some(lora_zero));
        let p_zero = s_base.prefill_prompt(&ctx, &model_base, Some(&bank), &tokens).unwrap();
        let mut s_plain = QwenDecodeSession::new(&ctx, &model_base, "p", 1, DecodeStepMode::SingleStepOverlap, KvDType::F16, 32, None, false).unwrap();
        let p_plain = s_plain.prefill_prompt(&ctx, &model_base, Some(&bank), &tokens).unwrap();
        assert_eq!(max_diff(&p_zero, &p_plain), 0.0, "session strength=0.0 must have exact 0.0 diff");
    }
}

#[cfg(test)]
mod pr_l3b_qwen4_faithful_tests {
    use super::*;
    use crate::config::QwenArch;
    use crate::state_machine::ple_ngram_hash_exact_u64;
    use crate::tokenizer::{GgufValue, parse_gguf_header};
    use std::io::Cursor;
    use strassen::engine::Engine;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn write_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(buf, val);
    }
    fn write_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    fn write_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    fn write_kv_u32_arr(buf: &mut Vec<u8>, key: &str, vals: &[u32]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    fn write_kv_u64_arr(buf: &mut Vec<u8>, key: &str, vals: &[u64]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&10u32.to_le_bytes()); // UINT64
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    fn write_kv_bool_arr(buf: &mut Vec<u8>, key: &str, vals: &[bool]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.push(u8::from(v));
        }
    }

    #[test]
    fn pr_l3b_u64_prime_ple_hash_eos_cut_concat_heads_and_conv_history_carry() {
        // 1. Binary GGUF v3 round-trip of 45-bit uint64 prime multipliers (MUST NOT truncate to i32!).
        let primes: [u64; 3] = [1_000_000_007, 35_184_372_088_777, 17_592_186_044_423];
        let offsets: [u64; 2] = [0, 16];
        let vocabs: [u64; 2] = [16, 16];
        let mut kv_bytes = Vec::new();
        let mut n_kv = 0u64;
        let bump = |n: &mut u64| *n += 1;
        write_kv_str(&mut kv_bytes, "general.architecture", "qwen4exp"); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.block_count", 2); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.embedding_length", 16); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.feed_forward_length", 32); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.attention.head_count", 2); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.attention.head_count_kv", 1); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.attention.key_length", 16); bump(&mut n_kv);
        write_kv_f32(&mut kv_bytes, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.hyper_connection.count", 4); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.hyper_connection.low_rank", 8); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ssm.conv_kernel", 4); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ssm.inner_size", 32); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ssm.state_size", 8); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ssm.time_step_rank", 4); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ssm.group_count", 2); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.expert_count", 4); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.expert_used_count", 2); bump(&mut n_kv);
        write_kv_u32_arr(&mut kv_bytes, "qwen4exp.expert_feed_forward_length", &[32, 32]); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.expert_shared_feed_forward_length", 32); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.attention.indexer.head_count", 2); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.attention.indexer.key_length", 8); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.attention.indexer.top_k", 8); bump(&mut n_kv);
        write_kv_u32_arr(&mut kv_bytes, "qwen4exp.attention.compress_ratios", &[0, 4]); bump(&mut n_kv);
        write_kv_bool_arr(&mut kv_bytes, "qwen4exp.attention.recurrent_layers", &[true, false]); bump(&mut n_kv);
        write_kv_u32_arr(&mut kv_bytes, "qwen4exp.ple.layers", &[0]); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ple.ngram_size", 3); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ple.heads_per_ngram", 1); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ple.conv_kernel", 4); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.ple.eos_token_id", 99); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.embedding_length_per_layer_input", 8); bump(&mut n_kv);
        write_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.layer_multipliers", &primes); bump(&mut n_kv);
        write_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.head_offsets", &offsets); bump(&mut n_kv);
        write_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.head_vocab_sizes", &vocabs); bump(&mut n_kv);
        write_kv_u32(&mut kv_bytes, "qwen4exp.vocab_size", 128); bump(&mut n_kv);

        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        gguf.extend_from_slice(&n_kv.to_le_bytes());
        gguf.extend_from_slice(&kv_bytes);

        let hdr = parse_gguf_header(&mut Cursor::new(&gguf)).expect("parse GGUF v3 header");
        assert_eq!(
            hdr.kv.get("qwen4exp.ple.layer_multipliers"),
            Some(&GgufValue::U64Array(primes.to_vec())),
            "45-bit PLE primes MUST survive GGUF parsing intact as U64Array"
        );
        let tok_meta = [crate::tokenizer::GgufTensorMeta {
            name: "token_embd.weight".to_owned(),
            dims_ggml: vec![16, 128],
            ggml_type: 0,
            offset: 0,
        }];
        let parsed_cfg = QwenLmConfig::from_gguf_kv(&hdr.kv, &tok_meta).expect("QwenLmConfig::from_gguf_kv");
        assert_eq!(parsed_cfg.arch, QwenArch::Qwen4Exp);
        assert_eq!(parsed_cfg.hyper_connection_count, 4);
        assert_eq!(parsed_cfg.hyper_connection_low_rank, 8);
        let parsed_ple = parsed_cfg.ple.as_ref().expect("parsed PLE config");
        assert_eq!(parsed_ple.layer_idx, 0);
        assert_eq!(parsed_ple.layer_multipliers, primes);
        assert_eq!(parsed_ple.head_offsets, vec![0u32, 16u32]);
        assert_eq!(parsed_ple.head_vocab_sizes, vec![16u32, 16u32]);
        assert_eq!(parsed_ple.concat_dim(), 16);
        assert!(matches!(
            parsed_cfg.layer_attention[1],
            LayerAttentionKind::QsaSparseAttention { indexer_num_heads: 2, indexer_dim: 8, pool_size: 4, top_k_blocks: 2, .. }
        ));

        // 2. Exact `ple_ngram_hash_exact_u64` + EOS `cut` semantics (`qwen4exp.cpp:1465-1492`).
        let eos = 99u32;
        let ref_hash = |ctx0: u64, ctx1: u64, ctx2: u64| -> Vec<usize> {
            let m2 = ctx0.wrapping_mul(primes[0]) ^ ctx1.wrapping_mul(primes[1]);
            let m3 = m2 ^ ctx2.wrapping_mul(primes[2]);
            vec![
                (m2 % vocabs[0] + offsets[0]) as usize,
                (m3 % vocabs[1] + offsets[1]) as usize,
            ]
        };
        // Case A: current token IS EOS (99) — MUST NOT cut its own predecessors [5, 7]!
        assert_eq!(
            ple_ngram_hash_exact_u64(&[5, 7, eos], 3, 1, eos, &primes, &offsets, &vocabs),
            ref_hash(99, 7, 5),
            "EOS as current token must NOT cut its own predecessors"
        );
        // Case B: predecessor s=1 IS EOS (99) — MUST cut s=1 AND s=2 to EOS (ignoring older 5)!
        assert_eq!(
            ple_ngram_hash_exact_u64(&[5, eos, 12], 3, 1, eos, &primes, &offsets, &vocabs),
            ref_hash(12, 99, 99),
            "EOS predecessor at s=1 must cut all earlier context to EOS"
        );
        // Case C: only 1 predecessor [7] — s=1 is 7, missing s=2 cuts to EOS!
        assert_eq!(
            ple_ngram_hash_exact_u64(&[7, 12], 3, 1, eos, &primes, &offsets, &vocabs),
            ref_hash(12, 7, 99),
            "missing predecessor beyond start of sequence must read as EOS"
        );

        // 3. Single-shot prefill vs chunked prefill -> incremental decode PLE conv history carry!
        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(engine.clone(), 8 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
        let ple = cfg.ple.as_ref().expect("tiny Qwen4Exp PLE");
        assert_eq!(ple.layer_idx, 0);
        assert_eq!(ple.concat_dim(), ple.num_heads * ple.embd_dim);

        let model = QwenLmModel::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 314),
        )
        .unwrap();
        assert!(model.layers[0].ple_proj.is_some(), "PLE must attach to layer ple.layer_idx=0");
        assert!(model.layers[1].ple_proj.is_none(), "PLE must NOT attach to non-PLE layer 1");

        // 12 tokens > hist_w = (4-1)*3 = 9 so dilated causal conv1d+SiLU history fully wraps!
        let tokens: Vec<u32> = vec![3, 5, 7, 11, 13, 17, 19, 23, 29, 2, 4, 6];
        let h_single = model.forward_prefill_with_vision(&ctx, &tokens, None).unwrap();
        let last_h_single = contiguous(&ctx, &h_single.narrow(1, tokens.len() - 1, 1).unwrap())
            .unwrap()
            .view([1, cfg.hidden_size])
            .unwrap();
        let logits_single = ctx.to_host_f32(&model.lm_head_forward(&ctx, &last_h_single).unwrap()).unwrap();

        // Chunked prefill (7 tokens) -> incremental single-token decode (5 tokens) carrying PLE conv history!
        let mut sess = QwenDecodeSession::new(
            &ctx,
            &model,
            "ple-carry",
            701,
            DecodeStepMode::SingleStepOverlap,
            KvDType::F16,
            64,
            None,
            false,
        )
        .unwrap();
        let mut last_logits = sess.prefill_prompt(&ctx, &model, None, &tokens[..7]).unwrap();
        for &next_tok in &tokens[7..] {
            let mut forced = vec![-1e6_f32; cfg.vocab_size];
            forced[next_tok as usize] = 1e6;
            let (sum, nl) = sess
                .step_from_logits(&mut ctx, &model, None, &forced, SamplingParams::greedy(), None, None)
                .unwrap();
            assert_eq!(sum.committed_tokens, vec![next_tok]);
            last_logits = nl;
        }
        let max_diff = logits_single
            .iter()
            .zip(&last_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-3,
            "single-shot PLE prefill vs chunked prefill->decode conv history carry diverged: max_diff={max_diff}"
        );
    }

    #[test]
    fn pr_l3b_faithful_hc_pre_post_output_hc_and_gdn_sigmoid_scalar_parity() {
        let engine = Engine::cpu(SmArch::Sm120);
        let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
        let model = QwenLmModel::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 77),
        )
        .unwrap();

        // 1. Structural invariants: NO `input_layernorm`/`post_attention_layernorm`/`final_norm` weights!
        assert!(model.output_hc.is_some(), "Qwen4Exp must load output_hc");
        assert!(model.final_norm.weight.is_none(), "Qwen4Exp has NO output_norm weight");
        for (i, layer) in model.layers.iter().enumerate() {
            assert!(layer.hc_attn.is_some(), "layer {i} missing hc_attn");
            assert!(layer.hc_ffn.is_some(), "layer {i} missing hc_ffn");
            assert!(layer.input_layernorm.weight.is_none(), "layer {i} must not load input_layernorm");
            assert!(layer.post_attention_layernorm.weight.is_none(), "layer {i} must not load post_attention_layernorm");
        }

        // 2. Faithful HC pre/post + merged `down_inject` vs separate `down`+`inject` vs f64 scalar reference.
        let hc = cfg.hyper_connection_count;
        let d = cfg.hidden_size;
        let hc_dim = hc * d;
        let lr = cfg.hyper_connection_low_rank;
        let t_len = 3usize;
        let eps = cfg.rms_norm_eps;
        let add_one = cfg.zero_centered_rmsnorm;

        let x_vals: Vec<f32> = (0..t_len * hc_dim)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.8)
            .collect();
        let x_t = ctx.from_host_f32(&x_vals, [t_len, hc, d]).unwrap();
        let hc_merged = model.layers[0].hc_attn.as_ref().unwrap();
        let w_norm = ctx.to_host_f32(hc_merged.norm.as_tensor()).unwrap();
        let w_di = ctx
            .to_host_f32(hc_merged.down_inject.as_ref().unwrap().weight.as_tensor())
            .unwrap();
        let w_down = w_di[..lr * hc_dim].to_vec();
        let w_inj = w_di[lr * hc_dim..(lr + hc) * hc_dim].to_vec();
        let w_up = ctx.to_host_f32(hc_merged.up.weight.as_tensor()).unwrap();

        // Split `down_inject` into separate `down` (`[lr, hc_dim]`) + `inject` (`[hc, hc_dim]`)
        // to prove merged AND separate HC paths are bit-equivalent AND match scalar f64 math!
        let mut down_dev = ctx.alloc_persistent([lr, hc_dim], DType::F32).unwrap();
        ctx.upload_f32_into(&mut down_dev, &w_down).unwrap();
        let mut inj_dev = ctx.alloc_persistent([hc, hc_dim], DType::F32).unwrap();
        ctx.upload_f32_into(&mut inj_dev, &w_inj).unwrap();
        let mut sep_map = BTreeMap::new();
        sep_map.insert("down.weight".to_owned(), down_dev);
        sep_map.insert("inject.weight".to_owned(), inj_dev);
        let sep_loader = WeightLoader::from_persistent_tensors(sep_map);
        let hc_sep = HcBlock {
            norm: hc_merged.norm.clone(),
            down_inject: None,
            down: Some(sep_loader.linear("down", hc_dim, lr).unwrap()),
            inject: Some(sep_loader.linear("inject", hc_dim, hc).unwrap()),
            up: hc_merged.up.clone(),
        };

        let (mixed_sep, inj_sep) = hc_mix_plain(&ctx, &x_t, &hc_sep, eps, add_one).unwrap();
        let (mixed_mrg, inj_mrg) = hc_mix_plain(&ctx, &x_t, hc_merged, eps, add_one).unwrap();
        let mixed_sep_h = ctx.to_host_f32(&mixed_sep).unwrap();
        let inj_sep_h = ctx.to_host_f32(&inj_sep).unwrap();
        let mixed_mrg_h = ctx.to_host_f32(&mixed_mrg).unwrap();
        let inj_mrg_h = ctx.to_host_f32(&inj_mrg).unwrap();

        // Exact f64 scalar reference for `hc_mix` (`qwen4exp.cpp:360-427`).
        let mut ref_mixed = vec![0.0_f32; t_len * d];
        let mut ref_inj = vec![0.0_f32; t_len * hc];
        let inv_hc = 1.0_f64 / hc as f64;
        for t in 0..t_len {
            let mut xn = vec![0.0_f64; hc_dim];
            for s in 0..hc {
                let base = t * hc_dim + s * d;
                let ms: f64 = x_vals[base..base + d]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / d as f64;
                let rrms = 1.0 / (ms + f64::from(eps)).sqrt();
                for c in 0..d {
                    let g = f64::from(w_norm[s * d + c]) + if add_one { 1.0 } else { 0.0 };
                    xn[s * d + c] = f64::from(x_vals[base + c]) * rrms * g;
                }
            }
            let mut lo_silu = vec![0.0_f64; lr];
            for r in 0..lr {
                let dot: f64 = (0..hc_dim)
                    .map(|k| xn[k] * f64::from(w_down[r * hc_dim + k]))
                    .sum();
                let lo = dot * inv_hc;
                lo_silu[r] = lo / (1.0 + (-lo).exp());
            }
            for s in 0..hc {
                let dot: f64 = (0..hc_dim)
                    .map(|k| xn[k] * f64::from(w_inj[s * hc_dim + k]))
                    .sum();
                ref_inj[t * hc + s] = (dot * inv_hc) as f32;
            }
            for c in 0..d {
                let mut acc = 0.0_f64;
                for s in 0..hc {
                    let row = s * d + c;
                    let g_dot: f64 = (0..lr)
                        .map(|r| lo_silu[r] * f64::from(w_up[row * lr + r]))
                        .sum();
                    let sig = 1.0 / (1.0 + (-g_dot).exp());
                    acc += xn[row] * sig;
                }
                ref_mixed[t * d + c] = (acc * inv_hc) as f32;
            }
        }
        let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff(&mixed_sep_h, &ref_mixed) < 2e-3, "hc_mix separate != scalar ref: {}", max_diff(&mixed_sep_h, &ref_mixed));
        assert!(max_diff(&inj_sep_h, &ref_inj) < 2e-3, "hc_inject separate != scalar ref: {}", max_diff(&inj_sep_h, &ref_inj));
        assert!(max_diff(&mixed_sep_h, &mixed_mrg_h) < 2e-3, "merged down_inject mixed != separate: {}", max_diff(&mixed_sep_h, &mixed_mrg_h));
        assert!(max_diff(&inj_sep_h, &inj_mrg_h) < 2e-3, "merged down_inject inject != separate: {}", max_diff(&inj_sep_h, &inj_mrg_h));

        // Post-block `hc_combine_in_place` (`res + block_out * 2*sigmoid(inject)`) vs scalar ref.
        let blk_vals: Vec<f32> = (0..t_len * d).map(|i| ((i as f32 * 0.19).cos()) * 0.5).collect();
        let blk_t = ctx.from_host_f32(&blk_vals, [1, t_len, d]).unwrap();
        let mut res_t = ctx.from_host_f32(&x_vals, [t_len, hc, d]).unwrap();
        hc_combine_in_place(&ctx, &mut res_t, &blk_t, &inj_sep).unwrap();
        let res_h = ctx.to_host_f32(&res_t).unwrap();
        let mut ref_comb = vec![0.0_f32; t_len * hc_dim];
        for t in 0..t_len {
            for s in 0..hc {
                let w = 2.0_f64 / (1.0 + (-f64::from(ref_inj[t * hc + s])).exp());
                for c in 0..d {
                    let idx = t * hc_dim + s * d + c;
                    ref_comb[idx] = (f64::from(x_vals[idx]) + f64::from(blk_vals[t * d + c]) * w) as f32;
                }
            }
        }
        assert!(max_diff(&res_h, &ref_comb) < 1e-5, "hc_combine_in_place != scalar 2*sigmoid ref");

        // `output_hc` head mixer (no `inject`, no `output_norm`) vs scalar ref.
        let ohc = model.output_hc.as_ref().unwrap();
        let head_out = ctx.to_host_f32(&hc_head_mix_plain(&ctx, &res_t, ohc, eps, add_one).unwrap()).unwrap();
        let oh_norm = ctx.to_host_f32(ohc.norm.as_tensor()).unwrap();
        let oh_down = ctx.to_host_f32(ohc.down.weight.as_tensor()).unwrap();
        let oh_up = ctx.to_host_f32(ohc.up.weight.as_tensor()).unwrap();
        let mut ref_head = vec![0.0_f32; t_len * d];
        for t in 0..t_len {
            let mut xn = vec![0.0_f64; hc_dim];
            for s in 0..hc {
                let base = t * hc_dim + s * d;
                let ms: f64 = res_h[base..base + d].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
                let rrms = 1.0 / (ms + f64::from(eps)).sqrt();
                for c in 0..d {
                    let g = f64::from(oh_norm[s * d + c]) + if add_one { 1.0 } else { 0.0 };
                    xn[s * d + c] = f64::from(res_h[base + c]) * rrms * g;
                }
            }
            let mut lo_silu = vec![0.0_f64; lr];
            for r in 0..lr {
                let dot: f64 = (0..hc_dim).map(|k| xn[k] * f64::from(oh_down[r * hc_dim + k])).sum();
                let lo = dot * inv_hc;
                lo_silu[r] = lo / (1.0 + (-lo).exp());
            }
            for c in 0..d {
                let mut acc = 0.0_f64;
                for s in 0..hc {
                    let row = s * d + c;
                    let g_dot: f64 = (0..lr).map(|r| lo_silu[r] * f64::from(oh_up[row * lr + r])).sum();
                    acc += xn[row] / (1.0 + (-g_dot).exp());
                }
                ref_head[t * d + c] = (acc * inv_hc) as f32;
            }
        }
        assert!(max_diff(&head_out, &ref_head) < 2e-3, "output_hc head mix != scalar ref: {}", max_diff(&head_out, &ref_head));

        // 3. GDN output gate: `Qwen4Exp` uses `sigmoid(z)` (`qwen4exp.cpp:723-733`), `Qwen35` stays `silu(z)`.
        let DecoderAttention::GatedDeltaNet(gdn_q4) = &model.layers[0].attention else {
            panic!("expected GDN at layer 0 of tiny Qwen4Exp");
        };
        assert!(gdn_q4.spec.use_sigmoid_output_gate, "Qwen4Exp GDN must use sigmoid(z) output gate");
        let q35_model = QwenLmModel::load(
            QwenLmConfig::tiny_for_arch(QwenArch::Qwen35),
            &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 77),
        )
        .unwrap();
        let DecoderAttention::GatedDeltaNet(gdn_q35) = &q35_model.layers[0].attention else {
            panic!("expected GDN at layer 0 of tiny Qwen35");
        };
        assert!(!gdn_q35.spec.use_sigmoid_output_gate, "Qwen35 GDN must keep silu(z) output gate");

        let gdn_in = ctx.from_host_f32(&blk_vals, [1, t_len, d]).unwrap();
        let out_sig = ctx.to_host_f32(&gdn_q4.forward_prefill_chunked(&ctx, &gdn_in, 64).unwrap()).unwrap();
        let mut gdn_silu = gdn_q4.clone();
        gdn_silu.spec.use_sigmoid_output_gate = false;
        let out_silu = ctx.to_host_f32(&gdn_silu.forward_prefill_chunked(&ctx, &gdn_in, 64).unwrap()).unwrap();
        assert!(
            max_diff(&out_sig, &out_silu) > 1e-3,
            "sigmoid(z) vs silu(z) GDN gate must produce distinct outputs"
        );
        // Step-by-step incremental `incremental_gdn_step` (with `use_sigmoid_output_gate = true`)
        // must match chunked prefill `forward_prefill_chunked`!
        let sm_cfg = decode_state_config_from_model(&cfg, DecodeStepMode::SingleStepOverlap, 32);
        let sm = DecodeStateMachine::new(sm_cfg, None).unwrap();
        let mut gdn_toks_all = vec![vec![None; 1]; t_len];
        let mut gdn_conv_all = vec![vec![Vec::new(); 1]; t_len];
        let y_inc = incremental_gdn_step(
            &ctx,
            0,
            gdn_q4,
            &gdn_in,
            &sm,
            0,
            &mut gdn_toks_all,
            &mut gdn_conv_all,
            None,
        )
        .unwrap();
        let step_outs = ctx.to_host_f32(&y_inc).unwrap();
        assert!(
            max_diff(&out_sig, &step_outs) < 2e-3,
            "Qwen4Exp GDN sigmoid(z) chunked prefill != incremental step: {}",
            max_diff(&out_sig, &step_outs)
        );
    }

    #[test]
    fn pr_l3b_qsa_bulk_prefill_fast_and_sparse_matches_incremental_decode_and_zero_tail() {
        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(engine.clone(), 8 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen4Exp);
        assert!(!needs_incremental_prefill(&cfg, 0), "QSA bulk prefill MUST run at base_pos=0");
        assert!(needs_incremental_prefill(&cfg, 1), "non-zero base_pos must stay incremental");

        let LayerAttentionKind::QsaSparseAttention { pool_size: kpool, top_k_blocks: n_top_pool, .. } =
            cfg.layer_attention[1]
        else {
            panic!("expected QSA at layer 1 of tiny Qwen4Exp");
        };
        assert_eq!((kpool, n_top_pool), (4, 2)); // dense_prefix_limit = (2+1)*4 - 1 = 11

        // 1. Exact `n_tail = (pos + 1) % kpool` mask invariants:
        //    - At pos = 11: (11+1) % 4 == 0 => n_tail == 0 => ONLY 2*4 = 8 unmasked cells!
        //    - At pos = 13: (13+1) % 4 == 2 => n_tail == 2 => 2*4 + 2 = 10 unmasked cells (12, 13 kept)!
        let scores = ctx.from_host_f32(&[0.5, 2.0, 1.0, 0.5, 2.0, 1.0], [2, 3]).unwrap();
        let mut topk = ctx.alloc([2, 3], DType::I32).unwrap();
        qsa_argsort_descending_i32(&ctx, &scores, &mut topk).unwrap();
        let d_pos = i32_slice_to_tensor(&ctx, &[11, 13], [2]).unwrap();
        let mut mask = ctx.alloc([2, 14], DType::F32).unwrap();
        ggml_qsa_build_mask_from_topk(&ctx, &topk, &scores, &d_pos, &mut mask, n_top_pool, kpool).unwrap();
        let mask_vals = ctx.to_host_f32(&mask).unwrap();
        // Row 0 (pos = 11): pools 1 (cells 4..8) and 2 (cells 8..12) selected; pool 0 (0..4) & future (12..14) = -inf.
        let row0_live: Vec<usize> = mask_vals[0..14]
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v == 0.0).then_some(i))
            .collect();
        assert_eq!(row0_live, vec![4, 5, 6, 7, 8, 9, 10, 11], "pos=11 must have n_tail=0 (exact 8 cells)");
        // Row 1 (pos = 13): pools 1 (4..8) & 2 (8..12) + tail cells (12, 13) selected = 10 cells.
        let row1_live: Vec<usize> = mask_vals[14..28]
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v == 0.0).then_some(i))
            .collect();
        assert_eq!(row1_live, vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13], "pos=13 must have n_tail=2 (exact 10 cells)");

        // 2. Compare bulk QSA prefill (`model::forward_prefill` AND `prefill_into_device_kv_cuda`)
        //    against step-by-step incremental `QwenDecodeSession` on BOTH:
        //    - Fast-path dense prefix (`seq_len = 8 <= 11`)
        //    - Sparse path (`seq_len = 16 > 11`, crossing `pos = 11` & `pos = 15` where `n_tail == 0`!)
        let model = QwenLmModel::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 2026),
        )
        .unwrap();
        let bank = GgmlWeightBank::new();

        for &seq_len in &[8usize, 16usize] {
            let tokens: Vec<u32> = (0..seq_len).map(|i| ((i * 5 + 3) % cfg.vocab_size) as u32).collect();

            // (A) Bulk `QwenLmModel::forward_prefill_with_vision` (`forward_qsa_prefill_tiled`).
            let h_bulk = model.forward_prefill_with_vision(&ctx, &tokens, None).unwrap();
            let last_h_bulk = contiguous(&ctx, &h_bulk.narrow(1, seq_len - 1, 1).unwrap())
                .unwrap()
                .view([1, cfg.hidden_size])
                .unwrap();
            let logits_bulk = ctx.to_host_f32(&model.lm_head_forward(&ctx, &last_h_bulk).unwrap()).unwrap();

            // (B) Bulk `prefill_into_device_kv_cuda` (`prefill_qsa_attn_cuda` + QSA cache population!).
            let kv_plan = KvCachePlan::from_config(&cfg, KvDType::F16, 32, 1, 1).unwrap();
            let mut kv_cache = DeviceKvCache::allocate(&ctx, kv_plan).unwrap();
            let mut bufs = DecodeGraphBuffers::allocate(&ctx, &cfg, kv_cache.plan(), 1).unwrap();
            let ple_win = PleTokenWindow::from_ple_config(cfg.ple.as_ref().unwrap());
            let (logits_cuda_bulk, _carry) = prefill_into_device_kv_cuda(
                &ctx,
                &model,
                &bank,
                &tokens,
                0,
                &mut kv_cache,
                &mut bufs.d_gdn_states,
                &mut bufs.d_gdn_conv_states,
                &mut bufs.d_qsa_key_caches,
                &mut bufs.d_qsa_pooled_keys,
                bufs.d_ple_conv_history.as_mut(),
                Some(&ple_win),
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
            // Verify fast-path AND sparse path BOTH populated `d_qsa_key_caches` and `d_qsa_pooled_keys`!
            let kc_host = ctx.to_host_f32(&bufs.d_qsa_key_caches[0]).unwrap();
            let pk_host = ctx.to_host_f32(&bufs.d_qsa_pooled_keys[0]).unwrap();
            assert!(
                kc_host.iter().any(|&v| v.abs() > 1e-6),
                "seq_len={seq_len}: bulk QSA prefill must populate d_qsa_key_caches"
            );
            assert!(
                pk_host.iter().any(|&v| v.abs() > 1e-6),
                "seq_len={seq_len}: bulk QSA prefill must populate d_qsa_pooled_keys"
            );

            // (C) Step-by-step single-token incremental decode (`QwenDecodeSession`).
            let mut sess = QwenDecodeSession::new(
                &ctx,
                &model,
                format!("qsa-inc-{seq_len}"),
                800 + seq_len as u64,
                DecodeStepMode::SingleStepOverlap,
                KvDType::F16,
                32,
                None,
                false,
            )
            .unwrap();
            let mut logits_inc = sess.prefill_prompt(&ctx, &model, None, &tokens[..1]).unwrap();
            for &tok in &tokens[1..] {
                let mut forced = vec![-1e6_f32; cfg.vocab_size];
                forced[tok as usize] = 1e6;
                let (_, nl) = sess
                    .step_from_logits(&mut ctx, &model, None, &forced, SamplingParams::greedy(), None, None)
                    .unwrap();
                logits_inc = nl;
            }

            let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(
                max_diff(&logits_bulk, &logits_cuda_bulk) < 1e-4,
                "seq_len={seq_len}: bulk forward_prefill QSA != prefill_into_device_kv_cuda QSA: diff={}",
                max_diff(&logits_bulk, &logits_cuda_bulk)
            );
            assert!(
                max_diff(&logits_bulk, &logits_inc) < 5e-3,
                "seq_len={seq_len}: bulk forward_prefill QSA != step-by-step incremental: diff={}",
                max_diff(&logits_bulk, &logits_inc)
            );
            assert!(
                max_diff(&logits_cuda_bulk, &logits_inc) < 5e-3,
                "seq_len={seq_len}: prefill_into_device_kv_cuda QSA != step-by-step incremental: diff={}",
                max_diff(&logits_cuda_bulk, &logits_inc)
            );
        }
    }

    #[test]
    fn streaming_generation_callback_stop_and_grammar_mode_guard() {
        let engine = Engine::cpu(SmArch::Sm89);
        let mut ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(crate::QwenArch::Qwen3);
        let model = QwenLmModel::load(cfg.clone(), &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 7)).unwrap();
        let mut sess = QwenDecodeSession::new(&ctx, &model, "stream", 91, DecodeStepMode::SingleStepOverlap, KvDType::F16, 32, None, false).unwrap();
        let (mut seen, req) = (Vec::new(), DecodeGenerateRequest { max_new_tokens: 6, sampling: SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 8, presence_penalty: 1.0, frequency_penalty: 0.0, seed: 42 }, ..Default::default() });
        let out = sess.generate_streaming(&mut ctx, &model, None, &[1, 2], None, None, None, &req, |t| { seen.push(t); Ok(seen.len() < 2) }).unwrap();
        assert_eq!((out.generated_tokens.len(), out.generated_tokens), (2, seen));
        assert!(out.first_internal_token_ms.is_some_and(|t| t >= 0.0 && t <= out.final_token_ms));
        assert!(out.host_readback_bytes > 0);
        let mut dev = QwenDecodeSession::new(&ctx, &model, "dev", 92, DecodeStepMode::DeviceCommitMtp { draft_len: 1 }, KvDType::F16, 32, None, false).unwrap();
        let g = GrammarState::json_probe(None, cfg.vocab_size, 2).unwrap();
        assert!(dev.set_grammar(Some(g.clone())).is_err());
        dev.session.decode.grammar = Some(g);
        assert!(dev.generate_streaming(&mut ctx, &model, None, &[1], None, None, None, &req, |_| Ok(true)).is_err());
    }

    #[test]
    fn q1_streaming_emits_prefill_token_once_across_all_draft_accept_counts_and_stops() {
        use crate::{moe_stream::MemoryRegime, mtp::MtpSpeculativeDecoder};
        let engine = Engine::cpu(SmArch::Sm120);
        let mut ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
        let cfg = QwenLmConfig::tiny_for_arch(crate::QwenArch::Qwen3);
        let model = QwenLmModel::load(cfg.clone(), &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 13)).unwrap();
        let prompt = [1u32, 2, 3];
        let mut ref_sess = QwenDecodeSession::new(&ctx, &model, "q1-ref", 93, DecodeStepMode::SingleStepOverlap, KvDType::F16, 64, None, false).unwrap();
        let mut ref_seen = Vec::new();
        let ref_out = ref_sess.generate_streaming(&mut ctx, &model, None, &prompt, None, None, None, &DecodeGenerateRequest { max_new_tokens: 6, ..Default::default() }, |t| { ref_seen.push(t); Ok(true) }).unwrap();
        assert_eq!((ref_out.generated_tokens, ref_seen.len(), ref_out.total_steps), (ref_seen.clone(), 6, 5));

        for (cancel0, stop_seq, eos_tok) in [(true, None, None), (false, Some(vec![ref_seen[0]]), None), (false, None, Some(ref_seen[0]))] {
            let mut s = QwenDecodeSession::new(&ctx, &model, "q1-stop0", 94, DecodeStepMode::HostSyncMtp { draft_len: 3 }, KvDType::F16, 64, None, false).unwrap();
            let mut dec = MtpSpeculativeDecoder::with_synthetic_carry_fallback(3, MemoryRegime::Resident).unwrap();
            let mut seen = Vec::new();
            let out = s.generate_streaming(&mut ctx, &model, None, &prompt, None, None, Some(&mut dec), &DecodeGenerateRequest { max_new_tokens: 6, eos_token_id: eos_tok, stop_sequence: stop_seq, ..Default::default() }, |t| { seen.push(t); Ok(!cancel0) }).unwrap();
            assert_eq!((seen, out.generated_tokens, out.total_steps), (vec![ref_seen[0]], vec![ref_seen[0]], 0));
        }
        let k = 3usize;
        for accept in 0..=k {
            let d1: Vec<u32> = (0..k).map(|j| if j < accept { ref_seen[1 + j] } else { (ref_seen[1 + j] + 1) % cfg.vocab_size as u32 }).collect();
            let mut s = QwenDecodeSession::new(&ctx, &model, format!("q1-a{accept}"), 95, DecodeStepMode::HostSyncMtp { draft_len: k }, KvDType::F16, 64, None, false).unwrap();
            let mut dec = MtpSpeculativeDecoder::with_synthetic_carry_fallback(k, MemoryRegime::Resident).unwrap();
            assert!(s.can_use_compact_greedy_mtp(SamplingParams { seed: 99, ..SamplingParams::greedy() }) && !s.can_use_compact_greedy_mtp(SamplingParams { temperature: 0.7, ..SamplingParams::greedy() }) && !s.can_use_compact_greedy_mtp(SamplingParams { presence_penalty: 0.5, ..SamplingParams::greedy() }));
            let mut seen = Vec::new();
            let out = s.generate_streaming(&mut ctx, &model, None, &prompt, None, None, Some(&mut dec), &DecodeGenerateRequest { max_new_tokens: 6, draft_override: Some(vec![d1]), ..Default::default() }, |t| { seen.push(t); Ok(true) }).unwrap();
            assert_eq!((seen, out.generated_tokens), (ref_seen.clone(), ref_seen.clone()), "accept={accept}");
            assert!(out.first_internal_token_ms.is_some_and(|t| t <= out.final_token_ms) && out.host_readback_bytes > 0);
        }
    }
}
