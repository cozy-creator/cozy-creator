//! Native zero-Python SDXL Dual CLIP Text Encoders (`CLIPTextModel` ViT-L, 196 tensors +
//! `CLIPTextModelWithProjection` OpenCLIP ViT-bigG, 517 tensors), dual ByteLevel CLIP `</w>` BPE
//! tokenization (`SdxlClipTokenizerPair`), LoRA/DoRA baking & runtime scoping helpers, and CFG
//! zero-unconditional prompt conditioning (`SdxlPromptEncoder`) built cleanly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`
//! (`#![forbid(unsafe_code)]`).
//!
//! 100% inside `cuda_bind.rs` (zero `Permute`, zero `WeightConst`).

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(test)]
use serde_json::json;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use strassen::DType;
use strassen::adapter::{LoraAdapter, LoraLayerDelta, LoraSet};
use strassen::author::{AuthorResult, MemoryWeightResolver, Net, Value as NetValue, compile_plan_for};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, HardwareBudget, OpGraph,
    PlanLadder, TensorDesc, WeightByteSource, WeightEncoding,
};
use strassen::models::ExpectedTensor;
use strassen::tokenizer::Tokenizer;

use crate::{
    ManifestProbeResolver, Result, SdxlError, SdxlWeightSource, decode_f32_slice,
    default_hw_budget, derive_manifest_from_graph, encode_f32_slice, quick_gelu_net,
    run_plan_ladder,
};

pub use strassen_components::clip::{
    CLIP_1_PAD_TOKEN_ID, CLIP_2_PAD_TOKEN_ID, CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID,
    CLIP_MAX_SEQUENCE_LENGTH, load_clip_bpe_tokenizer,
};
use strassen_components::clip::{build_clip_bpe_tokenizer, pack_clip_sequence};

/// Standard CLIP LayerNorm epsilon (`1e-5`).
pub const CLIP_LAYER_NORM_EPS: f32 = 1e-5;
/// Exact safetensors key count of SDXL `text_encoder` (`CLIPTextModel`, ViT-L/14).
pub const CLIP_VIT_L_TENSOR_COUNT: usize = 196;
/// Exact safetensors key count of SDXL `text_encoder_2` (`CLIPTextModelWithProjection`, ViT-bigG).
pub const CLIP_VIT_BIGG_TENSOR_COUNT: usize = 517;

// ============================================================================
// Activations: QuickGELU (ViT-L) vs Exact GELU(erf) (ViT-bigG)
// ============================================================================

/// MLP hidden activation used by a CLIP text encoder tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipActivation {
    /// OpenAI CLIP ViT-L activation: `x * sigmoid(1.702 * x)`.
    QuickGelu,
    /// OpenCLIP ViT-bigG activation: exact `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
}

/// Pure-Rust `erf(x)` via Abramowitz & Stegun 7.1.26 (`|err| < 1.5e-7`, exact `0.0` at `0.0`).
#[inline]
fn erf_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// OpenAI CLIP `QuickGELU` scalar: `x * sigmoid(1.702 * x)` (overflow-safe across all finite `f32`).
#[inline]
pub fn quick_gelu_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    let z = 1.702 * xf;
    let sig = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    };
    (xf * sig) as f32
}

/// Exact `GELU(approximate="none")` scalar: `0.5 * x * (1 + erf(x / sqrt(2)))`.
#[inline]
pub fn gelu_erf_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

pub(crate) fn apply_clip_activation_net<'p>(
    net: &Net<'p>,
    x: NetValue<'p>,
    activation: ClipActivation,
) -> AuthorResult<NetValue<'p>> {
    match activation {
        ClipActivation::QuickGelu => quick_gelu_net(net, x),
        ClipActivation::GeluErf => net.gelu_erf(x),
    }
}

// ============================================================================
// Dual CLIP Tokenization Helper (SdxlClipTokenizerPair)
// ============================================================================

/// Return the first index attaining the maximum token ID in `input_ids` (`0` if empty).
#[inline]
pub fn argmax_token_pos(input_ids: &[u32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = 0u32;
    for (idx, &id) in input_ids.iter().enumerate() {
        if idx == 0 || id > best_val {
            best_val = id;
            best_idx = idx;
        }
    }
    best_idx
}

/// Output of tokenizing one prompt through both SDXL CLIP BPE tokenizers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdxlTokenizedPrompt {
    /// CLIP-L (`tokenizer_1`) token IDs of exact length `max_len` (`77`), padded with `pad_1` (`49407`).
    pub input_ids_1: Vec<u32>,
    /// OpenCLIP-bigG (`tokenizer_2`) token IDs of exact length `max_len` (`77`), padded with `pad_2` (`0`).
    pub input_ids_2: Vec<u32>,
    /// EOS token position in `input_ids_2` (equals `argmax(input_ids_2)` when `pad = 0`).
    pub eos_pos_2: usize,
    /// Whether either tokenizer truncated body tokens past `max_len - 2`.
    pub truncated: bool,
}

/// Paired SDXL CLIP BPE tokenizers (`tokenizer_1` ViT-L + `tokenizer_2` OpenCLIP ViT-bigG).
#[derive(Debug, Clone)]
pub struct SdxlClipTokenizerPair {
    tokenizer_1: Tokenizer,
    tokenizer_2: Tokenizer,
    bos_1: u32,
    eos_1: u32,
    pad_1: u32,
    bos_2: u32,
    eos_2: u32,
    pad_2: u32,
    max_len: usize,
}

impl SdxlClipTokenizerPair {
    pub fn from_vocab_and_merges(
        vocab_1: &[u8],
        merges_1: &[u8],
        vocab_2: &[u8],
        merges_2: &[u8],
    ) -> Result<Self> {
        let (tok1, bos_1, eos_1, pad_1) =
            build_clip_bpe_tokenizer(vocab_1, merges_1, "<|endoftext|>", CLIP_1_PAD_TOKEN_ID)
                .map_err(|e| SdxlError::Config(e.to_string()))?;
        let (tok2, bos_2, eos_2, pad_2) =
            build_clip_bpe_tokenizer(vocab_2, merges_2, "!", CLIP_2_PAD_TOKEN_ID)
                .map_err(|e| SdxlError::Config(e.to_string()))?;
        Ok(Self {
            tokenizer_1: tok1,
            tokenizer_2: tok2,
            bos_1,
            eos_1,
            pad_1,
            bos_2,
            eos_2,
            pad_2,
            max_len: CLIP_MAX_SEQUENCE_LENGTH,
        })
    }

    pub fn from_tokenizer_json(tok1_json: &[u8], tok2_json: &[u8]) -> Result<Self> {
        let tok1 = Tokenizer::from_json_bytes(tok1_json)
            .map_err(|e| SdxlError::Config(format!("failed to parse tokenizer_1 JSON: {e}")))?;
        let tok2 = Tokenizer::from_json_bytes(tok2_json)
            .map_err(|e| SdxlError::Config(format!("failed to parse tokenizer_2 JSON: {e}")))?;
        Ok(Self::from_tokenizers(tok1, tok2))
    }

    pub fn from_tokenizers(tokenizer_1: Tokenizer, tokenizer_2: Tokenizer) -> Self {
        let bos_1 = tokenizer_1
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer_1.token_to_id("<|startoftext|>"))
            .unwrap_or(CLIP_BOS_TOKEN_ID);
        let eos_1 = tokenizer_1
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer_1.token_to_id("<|endoftext|>"))
            .unwrap_or(CLIP_EOS_TOKEN_ID);
        let pad_1 = eos_1;

        let bos_2 = tokenizer_2
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer_2.token_to_id("<|startoftext|>"))
            .unwrap_or(CLIP_BOS_TOKEN_ID);
        let eos_2 = tokenizer_2
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer_2.token_to_id("<|endoftext|>"))
            .unwrap_or(CLIP_EOS_TOKEN_ID);
        let pad_2 = tokenizer_2
            .token_to_id("!")
            .unwrap_or(CLIP_2_PAD_TOKEN_ID);

        Self {
            tokenizer_1,
            tokenizer_2,
            bos_1,
            eos_1,
            pad_1,
            bos_2,
            eos_2,
            pad_2,
            max_len: CLIP_MAX_SEQUENCE_LENGTH,
        }
    }

    pub fn with_max_len(mut self, max_len: usize) -> Result<Self> {
        if max_len < 2 {
            return Err(SdxlError::Config(format!(
                "CLIP max_len must be >= 2 (BOS + EOS), got {max_len}"
            )));
        }
        self.max_len = max_len;
        Ok(self)
    }

    #[inline]
    pub fn tokenizer_1(&self) -> &Tokenizer {
        &self.tokenizer_1
    }

    #[inline]
    pub fn tokenizer_2(&self) -> &Tokenizer {
        &self.tokenizer_2
    }

    #[inline]
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    #[inline]
    pub fn pad_1(&self) -> u32 {
        self.pad_1
    }

    #[inline]
    pub fn pad_2(&self) -> u32 {
        self.pad_2
    }

    #[inline]
    pub fn bos_1(&self) -> u32 {
        self.bos_1
    }

    #[inline]
    pub fn eos_1(&self) -> u32 {
        self.eos_1
    }

    #[inline]
    pub fn bos_2(&self) -> u32 {
        self.bos_2
    }

    #[inline]
    pub fn eos_2(&self) -> u32 {
        self.eos_2
    }

    pub fn encode(&self, prompt: &str) -> SdxlTokenizedPrompt {
        let body_1 = self.tokenizer_1.encode(prompt);
        let body_2 = self.tokenizer_2.encode(prompt);
        let (input_ids_1, _eos_1, trunc_1) =
            pack_clip_sequence(&body_1, self.bos_1, self.eos_1, self.pad_1, self.max_len);
        let (input_ids_2, _eos_2, trunc_2) =
            pack_clip_sequence(&body_2, self.bos_2, self.eos_2, self.pad_2, self.max_len);
        let eos_pos_2 = argmax_token_pos(&input_ids_2);
        SdxlTokenizedPrompt {
            input_ids_1,
            input_ids_2,
            eos_pos_2,
            truncated: trunc_1 || trunc_2,
        }
    }

    pub fn encode_pair(&self, prompt: &str) -> (Vec<u32>, Vec<u32>, usize) {
        let enc = self.encode(prompt);
        (enc.input_ids_1, enc.input_ids_2, enc.eos_pos_2)
    }
}

// ============================================================================
// ClipTextConfig & Single-Source-of-Truth Topology Manifest
// ============================================================================

/// Structural hyperparameters of an SDXL CLIP text encoder tower (`CLIPTextModel` ViT-L or
/// `CLIPTextModelWithProjection` OpenCLIP ViT-bigG).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub activation: ClipActivation,
    pub with_projection: bool,
    pub projection_dim: usize,
    pub eos_token_id: u32,
}

impl ClipTextConfig {
    /// SDXL `text_encoder`: OpenAI CLIP ViT-L/14 (`CLIPTextModel`, 196 tensors, `QuickGELU`).
    pub fn sdxl_vit_l() -> Self {
        Self {
            vocab_size: 49408,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: false,
            projection_dim: 768,
            eos_token_id: CLIP_EOS_TOKEN_ID,
        }
    }

    /// SDXL `text_encoder_2`: OpenCLIP ViT-bigG/14 (`CLIPTextModelWithProjection`, 517 tensors,
    /// exact `GELU(erf)` + `text_projection.weight`).
    pub fn sdxl_vit_bigg() -> Self {
        Self {
            vocab_size: 49408,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            hidden_size: 1280,
            intermediate_size: 5120,
            num_hidden_layers: 32,
            num_attention_heads: 20,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 1280,
            eos_token_id: CLIP_EOS_TOKEN_ID,
        }
    }

    /// Infer exact [`ClipTextConfig`] from a `tensorfs::format::Component`.
    pub fn from_component(component: &Component) -> Result<Self> {
        let json: Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| Value::Object(Default::default()));

        let has_proj = component
            .tensors
            .iter()
            .any(|t| t.key == "text_projection.weight")
            || component.class.name == "CLIPTextModelWithProjection";
        let mut cfg = if has_proj {
            Self::sdxl_vit_bigg()
        } else {
            Self::sdxl_vit_l()
        };
        cfg.with_projection = has_proj;

        let mut max_layer: Option<usize> = None;
        for t in &component.tensors {
            match (t.key.as_str(), t.shape.as_slice()) {
                ("text_model.embeddings.token_embedding.weight", &[v, h]) => {
                    cfg.vocab_size = v as usize;
                    cfg.hidden_size = h as usize;
                }
                ("text_model.embeddings.position_embedding.weight", &[p, h]) => {
                    cfg.max_position_embeddings = p as usize;
                    cfg.hidden_size = h as usize;
                }
                ("text_model.encoder.layers.0.mlp.fc1.weight", &[inter, h]) => {
                    cfg.intermediate_size = inter as usize;
                    cfg.hidden_size = h as usize;
                }
                ("text_projection.weight", &[proj, _]) => {
                    cfg.projection_dim = proj as usize;
                    cfg.with_projection = true;
                }
                _ => {}
            }
            if let Some(idx) = t
                .key
                .strip_prefix("text_model.encoder.layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }
        if let Some(m) = max_layer {
            cfg.num_hidden_layers = m + 1;
        }
        if !cfg.with_projection {
            cfg.projection_dim = cfg.hidden_size;
        }

        let get_usize = |k: &str| json.get(k).and_then(Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("vocab_size") {
            cfg.vocab_size = v;
        }
        if let Some(v) = get_usize("max_position_embeddings") {
            cfg.max_position_embeddings = v;
        }
        if let Some(v) = get_usize("hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = get_usize("intermediate_size") {
            cfg.intermediate_size = v;
        }
        if let Some(v) = get_usize("num_hidden_layers") {
            cfg.num_hidden_layers = v;
        }
        if let Some(v) = get_usize("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if cfg.hidden_size.is_multiple_of(64) {
            cfg.num_attention_heads = cfg.hidden_size / 64;
        }
        if let Some(v) = get_usize("projection_dim") {
            cfg.projection_dim = v;
        }
        if let Some(v) = json.get("layer_norm_eps").and_then(Value::as_f64) {
            cfg.layer_norm_eps = v as f32;
        }
        if let Some(v) = json.get("eos_token_id").and_then(Value::as_u64) {
            cfg.eos_token_id = v as u32;
        }
        if let Some(act) = json.get("hidden_act").and_then(Value::as_str) {
            cfg.activation = match act.trim().to_ascii_lowercase().as_str() {
                "quick_gelu" => ClipActivation::QuickGelu,
                "gelu" | "gelu_new" => ClipActivation::GeluErf,
                other => {
                    return Err(SdxlError::Config(format!(
                        "unsupported CLIP hidden_act {other:?}"
                    )));
                }
            };
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.max_position_embeddings == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err(SdxlError::Config(format!(
                "invalid ClipTextConfig dimensions: vocab={}, max_pos={}, hidden={}, inter={}, layers={}, heads={}",
                self.vocab_size,
                self.max_position_embeddings,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
            )));
        }
        if self.with_projection && self.projection_dim == 0 {
            return Err(SdxlError::Config(
                "ClipTextConfig with_projection=true requires projection_dim > 0".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        4 + self.num_hidden_layers * 16 + usize::from(self.with_projection)
    }

    #[inline]
    pub fn component_name(&self) -> &'static str {
        if self.with_projection {
            "text_encoder_2"
        } else {
            "text_encoder"
        }
    }
}

// ============================================================================
// LoRA Baking & Tower-Scoping Helpers
// ============================================================================

/// Eagerly bake matching adapters from `loras` into a little-endian BF16 host weight map for a
/// CLIP text encoder tower (`text_encoder` or `text_encoder_2`).
pub fn bake_clip_loras_bf16(
    config: &ClipTextConfig,
    component_prefix: Option<&str>,
    weights: &mut BTreeMap<String, Vec<u8>>,
    loras: &LoraSet,
) -> Result<usize> {
    config.validate()?;
    if loras.is_empty() {
        return Ok(0);
    }

    let expected = ClipTextEncoderModel::new(config.clone()).expected_tensors();
    let mut baked_count = 0usize;

    for w in &expected {
        if w.shape.len() != 2 {
            continue;
        }
        let Some(module_key) = w.key.strip_suffix(".weight") else {
            continue;
        };
        if module_key.starts_with("text_model.embeddings.") {
            continue;
        }
        let (out_f, in_f) = (w.shape[0] as usize, w.shape[1] as usize);
        let Some(base_bytes) = weights.get(&w.key) else {
            continue;
        };

        let mut current = base_bytes.clone();
        let mut touched = false;

        if let Some(prefix) = component_prefix {
            let prefixed = format!("{prefix}.{module_key}");
            if !loras.deltas_for(&prefixed).is_empty() {
                current = loras
                    .bake_bf16_weight(&prefixed, &current, out_f, in_f)
                    .map_err(|e| SdxlError::Weights(e.to_string()))?;
                touched = true;
            }
        }
        if !loras.deltas_for(module_key).is_empty() {
            current = loras
                .bake_bf16_weight(module_key, &current, out_f, in_f)
                .map_err(|e| SdxlError::Weights(e.to_string()))?;
            touched = true;
        }

        if touched {
            weights.insert(w.key.clone(), current);
            baked_count += 1;
        }
    }

    Ok(baked_count)
}

/// Produce a tower-scoped [`LoraSet`] isolating one SDXL CLIP tower (`"text_encoder"` or
/// `"text_encoder_2"`), stripping `"{component_prefix}."` from matching layer targets.
pub fn scope_loras_for_clip_tower(loras: &LoraSet, component_prefix: &str) -> Result<LoraSet> {
    let mut out = LoraSet::empty();
    let prefix_dot = format!("{component_prefix}.");
    let prefix_underscore = format!("{component_prefix}_");

    for adapter in loras.adapters() {
        let mut kept_layers = Vec::new();
        for target in adapter.target_modules() {
            let Some(layer) = adapter.get(target) else {
                continue;
            };
            let mapped_target = if let Some(rest) = target.strip_prefix(&prefix_dot) {
                Some(rest.to_owned())
            } else if let Some(rest) = target.strip_prefix(&prefix_underscore)
                && (rest.starts_with("text_model") || rest == "text_projection")
            {
                Some(rest.to_owned())
            } else if target.starts_with("text_model.")
                || target.starts_with("text_model_")
                || target == "text_projection"
            {
                Some(target.to_owned())
            } else {
                None
            };

            if let Some(new_target) = mapped_target {
                let delta = LoraLayerDelta::new(
                    new_target,
                    layer.in_features,
                    layer.out_features,
                    layer.rank,
                    layer.alpha,
                    layer.down.clone(),
                    layer.up.clone(),
                    layer.dora_magnitude.clone(),
                    layer.format,
                )
                .map_err(|e| SdxlError::Weights(e.to_string()))?;
                kept_layers.push(delta);
            }
        }
        if !kept_layers.is_empty() {
            out.push(LoraAdapter::from_layers(
                adapter.name.clone(),
                adapter.format,
                adapter.strength,
                kept_layers,
            ));
        }
    }

    Ok(out)
}

// ============================================================================
// Pure `strassen::author::Net` CLIP Text Encoder Forward (100% Inside `cuda_bind.rs`)
// ============================================================================

/// Single-source-of-truth CLIP text encoder forward pass on `strassen::author::Net`.
///
/// Takes pre-embedded `[1, seq_len, hidden_size]` (`token_embedding[ids] + position_embedding`)
/// and emits `[penultimate_hidden_state, last_hidden_state, pooled_output]`.
pub fn clip_text_forward<'p>(
    net: &Net<'p>,
    x: NetValue<'p>,
    eos_pos: usize,
    cfg: &ClipTextConfig,
) -> AuthorResult<Vec<NetValue<'p>>> {
    let sh = net.shape(x)?;
    let seq_len = sh[1];
    let hidden = cfg.hidden_size;
    let heads = cfg.num_attention_heads;
    let head_dim = cfg.head_dim();
    let eps = cfg.layer_norm_eps;

    let mut cur = x;
    let mut penultimate = x;
    let num_layers = cfg.num_hidden_layers;

    let enc = net.sub("text_model.encoder");
    for layer_idx in 0..num_layers {
        if layer_idx + 1 == num_layers {
            penultimate = cur;
        }
        cur = enc.block(layer_idx, "layers", |blk| {
            // Self-attention residual: cur += self_attn(layer_norm1(cur))
            let n1 = blk.layer_norm("layer_norm1", cur, eps, true)?;
            let attn = blk.sub("self_attn");
            let q = attn.reshape(attn.linear_bias("q_proj", n1, hidden)?, [1, seq_len, heads, head_dim])?;
            let k = attn.reshape(attn.linear_bias("k_proj", n1, hidden)?, [1, seq_len, heads, head_dim])?;
            let v = attn.reshape(attn.linear_bias("v_proj", n1, hidden)?, [1, seq_len, heads, head_dim])?;
            let ao = attn.attention(
                q,
                k,
                v,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim,
                    mask: AttentionMask::Causal,
                    scale: None,
                },
            )?;
            let attn_out = attn.linear_bias("out_proj", attn.reshape(ao, [1, seq_len, hidden])?, hidden)?;
            let h = blk.add(cur, attn_out)?;

            // MLP residual: h += mlp(layer_norm2(h))
            let n2 = blk.layer_norm("layer_norm2", h, eps, true)?;
            let mlp = blk.sub("mlp");
            let fc1 = mlp.linear_bias("fc1", n2, cfg.intermediate_size)?;
            let act = apply_clip_activation_net(&mlp, fc1, cfg.activation)?;
            let fc2 = mlp.linear_bias("fc2", act, hidden)?;
            blk.add(h, fc2)
        })?;
    }

    let last = net
        .sub("text_model")
        .layer_norm("final_layer_norm", cur, eps, true)?;
    let eos_row = net.reshape(net.slice(last, 1, eos_pos, 1)?, [1, hidden])?;
    let pooled = if cfg.with_projection {
        net.linear("text_projection", eos_row, cfg.projection_dim)?
    } else {
        eos_row
    };
    Ok(vec![penultimate, last, pooled])
}

/// Output host FP32 tensors produced by a single [`ClipTextEncoder::forward`] call.
#[derive(Debug, Clone)]
pub struct ClipTextEncoderOutput {
    /// Penultimate hidden state `[1, seq_len, hidden_size]` (output of layer `N - 2`).
    pub penultimate_hidden_state: Vec<f32>,
    /// Final normalized hidden state `[1, seq_len, hidden_size]` (`final_layer_norm(layer_{N-1})`).
    pub last_hidden_state: Vec<f32>,
    /// Pooled embedding `[1, pooled_dim]` at `pooled_token_index`.
    pub pooled_output: Vec<f32>,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub pooled_dim: usize,
    /// Token position selected by `argmax(input_ids)`.
    pub pooled_token_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ClipPlanKey {
    seq_len: usize,
    eos_pos: usize,
    lora_epoch: u64,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

/// Executable SDXL CLIP text encoder (`CLIPTextModel` ViT-L or `CLIPTextModelWithProjection`
/// OpenCLIP ViT-bigG) on `strassen::author` + `CudaExecBackend` + `OomStepDownRunner`.
pub struct ClipTextEncoder {
    pub config: ClipTextConfig,
    resolver: MemoryWeightResolver,
    source: Arc<SdxlWeightSource>,
    backend: CudaExecBackend,
    hw_budget: HardwareBudget,
    dtype: DType,
    lora_epoch: u64,
    plan_cache: BTreeMap<ClipPlanKey, (OpGraph, PlanLadder)>,
}

impl std::fmt::Debug for ClipTextEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClipTextEncoder")
            .field("config", &self.config)
            .field("dtype", &self.dtype)
            .field("lora_epoch", &self.lora_epoch)
            .finish()
    }
}

impl ClipTextEncoder {
    /// Load a CLIP text encoder from a TensorFS `Checkpoint` component (`"text_encoder"` or
    /// `"text_encoder_2"`).
    pub fn from_checkpoint(
        config: ClipTextConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_checkpoint(
            checkpoint,
            component,
            None,
            dtype,
            LoraSet::empty_arc(),
            Some(config.component_name()),
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            hw_budget,
            dtype,
        ))
    }

    /// Load a CLIP text encoder from a little-endian BF16 host weight map with optional eager
    /// [`LoraSet`] baking onto all matching linear weights.
    pub fn load_from_host_bf16(
        config: ClipTextConfig,
        mut weights: BTreeMap<String, Vec<u8>>,
        loras: Option<&LoraSet>,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        config.validate()?;
        if let Some(lora_set) = loras {
            bake_clip_loras_bf16(&config, Some(config.component_name()), &mut weights, lora_set)?;
        }
        let shapes: BTreeMap<String, Vec<usize>> = ClipTextEncoderModel::new(config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_host_map(
            weights,
            shapes,
            DType::Bf16,
            dtype,
            LoraSet::empty_arc(),
            Some(config.component_name()),
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    /// Construct a deterministic synthetic CLIP text encoder (for tests).
    pub fn synthetic(config: ClipTextConfig, engine: Arc<Engine>, seed: u64) -> Result<Self> {
        config.validate()?;
        let shapes: BTreeMap<String, Vec<usize>> = ClipTextEncoderModel::new(config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::synthetic(
            shapes,
            seed,
            dtype,
            LoraSet::empty_arc(),
            Some(config.component_name()),
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    fn from_parts(
        config: ClipTextConfig,
        resolver: MemoryWeightResolver,
        source: Arc<SdxlWeightSource>,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
        dtype: DType,
    ) -> Self {
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        Self {
            config,
            resolver,
            source,
            backend,
            hw_budget,
            dtype,
            lora_epoch: 0,
            plan_cache: BTreeMap::new(),
        }
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    /// Update active runtime LoRA / DoRA adapters scoped to this CLIP tower.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        if Arc::ptr_eq(self.source.loras(), &loras)
            || (self.source.loras().is_empty() && loras.is_empty())
        {
            return;
        }
        self.source = Arc::new(self.source.with_loras(loras));
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.backend
            .bind_weight_source(Arc::clone(&self.source) as Arc<dyn WeightByteSource>);
        self.plan_cache.clear();
    }

    /// Release ephemeral GPU buffers via `ExecBackend::drain_and_release_ephemeral`.
    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    fn embed_tokens_host(&self, input_ids: &[u32]) -> Result<Vec<f32>> {
        let seq_len = input_ids.len();
        let hidden = self.config.hidden_size;
        let (tok_vals, _) = self
            .source
            .read_raw_f32("text_model.embeddings.token_embedding.weight")?;
        let (pos_vals, _) = self
            .source
            .read_raw_f32("text_model.embeddings.position_embedding.weight")?;
        let mut combined = Vec::with_capacity(seq_len * hidden);
        for (pos, &id) in input_ids.iter().enumerate() {
            let tok_row = &tok_vals[(id as usize) * hidden..(id as usize + 1) * hidden];
            let pos_row = &pos_vals[pos * hidden..(pos + 1) * hidden];
            for d in 0..hidden {
                combined.push(tok_row[d] + pos_row[d]);
            }
        }
        Ok(combined)
    }

    /// Execute the full CLIP text tower on `input_ids` (`1 <= input_ids.len() <= max_pos`).
    pub fn forward(&mut self, input_ids: &[u32]) -> Result<ClipTextEncoderOutput> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.config.max_position_embeddings {
            return Err(SdxlError::Config(format!(
                "CLIP input_ids length {seq_len} out of range 1..={}",
                self.config.max_position_embeddings
            )));
        }
        for (pos, &id) in input_ids.iter().enumerate() {
            if (id as usize) >= self.config.vocab_size {
                return Err(SdxlError::Config(format!(
                    "CLIP input_ids[{pos}] = {id} out of range for vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }

        let hidden = self.config.hidden_size;
        let pooled_dim = if self.config.with_projection {
            self.config.projection_dim
        } else {
            hidden
        };
        let eos_pos = argmax_token_pos(input_ids);
        let embedded = self.embed_tokens_host(input_ids)?;

        let key = ClipPlanKey {
            seq_len,
            eos_pos,
            lora_epoch: self.lora_epoch,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
        };
        if !self.plan_cache.contains_key(&key) {
            let x_desc = TensorDesc::contiguous(vec![1, seq_len, hidden], self.dtype);
            let graph = Net::record_multi(&[("x", x_desc)], &self.resolver, |net, xs| {
                clip_text_forward(net, xs[0], eos_pos, &self.config)
            })?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)?;
            if self.plan_cache.len() >= 8 {
                self.plan_cache.clear();
            }
            self.plan_cache.insert(key, (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&key).expect("cached CLIP plan");
        let mut inputs = BTreeMap::new();
        inputs.insert(graph.inputs[0], encode_f32_slice(&embedded, self.dtype));
        let (out, _) = run_plan_ladder(graph, ladder, &mut self.backend, &inputs)?;
        let penultimate_hidden_state = decode_f32_slice(&out.outputs[&graph.outputs[0]], self.dtype)?;
        let last_hidden_state = decode_f32_slice(&out.outputs[&graph.outputs[1]], self.dtype)?;
        let pooled_output = decode_f32_slice(&out.outputs[&graph.outputs[2]], self.dtype)?;

        Ok(ClipTextEncoderOutput {
            penultimate_hidden_state,
            last_hidden_state,
            pooled_output,
            seq_len,
            hidden_size: hidden,
            pooled_dim,
            pooled_token_index: eos_pos,
        })
    }
}

/// Offline architecture & single-source-of-truth manifest helper for CLIP text towers
/// (`196` tensors for `CLIPTextModel` ViT-L, `517` tensors for `CLIPTextModelWithProjection` bigG).
#[derive(Debug, Clone)]
pub struct ClipTextEncoderModel {
    pub config: ClipTextConfig,
}

impl ClipTextEncoderModel {
    pub fn new(config: ClipTextConfig) -> Self {
        Self { config }
    }

    pub fn sdxl_vit_l() -> Self {
        Self::new(ClipTextConfig::sdxl_vit_l())
    }

    pub fn sdxl_vit_bigg() -> Self {
        Self::new(ClipTextConfig::sdxl_vit_bigg())
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let probe = ManifestProbeResolver {
            encoding: WeightEncoding::Bf16,
        };
        let x_desc = TensorDesc::contiguous(vec![1, 4, self.config.hidden_size], DType::Bf16);
        let graph = Net::record_multi(&[("x", x_desc)], &probe, |net, xs| {
            clip_text_forward(net, xs[0], 1, &self.config)
        })
        .expect("valid ClipTextConfig forward recording");
        let layer_names: Vec<String> = (0..self.config.num_hidden_layers)
            .map(|i| format!("text_model.encoder.layers.{i}"))
            .collect();
        let stage_refs: Vec<&str> = layer_names.iter().map(String::as_str).collect();
        let extra_pinned = [
            (
                "text_model.embeddings.token_embedding.weight",
                vec![self.config.vocab_size as u64, self.config.hidden_size as u64],
                false,
            ),
            (
                "text_model.embeddings.position_embedding.weight",
                vec![
                    self.config.max_position_embeddings as u64,
                    self.config.hidden_size as u64,
                ],
                false,
            ),
        ];
        derive_manifest_from_graph(
            &graph,
            self.config.component_name(),
            &stage_refs,
            &extra_pinned,
            |key, _| key != "text_projection.weight",
        )
        .0
    }
}

// ============================================================================
// Dual-Tower Prompt Encoder & Zero-Unconditional CFG Helper (SdxlPromptEncoder)
// ============================================================================

/// Single-prompt dual-CLIP output before CFG batch concatenation.
#[derive(Debug, Clone)]
pub struct SdxlEncodedPrompt {
    /// Concatenated penultimate hidden states `[1, seq_len, hidden_1 + hidden_2]`.
    pub prompt_embeds: Vec<f32>,
    /// Projected pooled embedding from `text_encoder_2` `[1, projection_dim_2]`.
    pub pooled_embeds: Vec<f32>,
    pub seq_len: usize,
    pub prompt_dim: usize,
    pub pooled_dim: usize,
    /// EOS token position selected in `input_ids_2` for pooling.
    pub eos_pos_2: usize,
}

/// Complete CFG-ready SDXL conditioning produced by [`SdxlPromptEncoder::encode_for_cfg`].
#[derive(Debug, Clone)]
pub struct SdxlConditioning {
    /// Effective UNet batch size (`1` when `guidance <= 1.0`, `2` when `guidance > 1.0`).
    pub batch: usize,
    pub seq_len: usize,
    pub prompt_dim: usize,
    pub pooled_dim: usize,
    /// Prompt conditioning tensor `[batch, seq_len, hidden_1 + hidden_2]`.
    pub prompt_embeds: Vec<f32>,
    /// Pooled text conditioning tensor `[batch, projection_dim_2]`.
    pub pooled_embeds: Vec<f32>,
    /// True when `guidance > 1.0` and SDXL's zero-uncond rule emitted all-zero negative tensors.
    pub used_zero_uncond: bool,
    /// Number of dual-CLIP forward passes executed (`1` or `2`).
    pub clip_passes_executed: usize,
}

/// Dual-tower SDXL prompt encoder combining [`SdxlClipTokenizerPair`], ViT-L (`text_encoder`),
/// OpenCLIP ViT-bigG (`text_encoder_2`), and SDXL's exact zero-unconditional CFG rule.
#[derive(Debug)]
pub struct SdxlPromptEncoder {
    pub tokenizer_pair: SdxlClipTokenizerPair,
    pub text_encoder: ClipTextEncoder,
    pub text_encoder_2: ClipTextEncoder,
}

impl SdxlPromptEncoder {
    pub fn new(
        tokenizer_pair: SdxlClipTokenizerPair,
        text_encoder: ClipTextEncoder,
        text_encoder_2: ClipTextEncoder,
    ) -> Result<Self> {
        if !text_encoder_2.config.with_projection {
            return Err(SdxlError::Config(
                "SdxlPromptEncoder requires text_encoder_2 with_projection=true (CLIPTextModelWithProjection)".into(),
            ));
        }
        let max_len = tokenizer_pair.max_len();
        if max_len > text_encoder.config.max_position_embeddings
            || max_len > text_encoder_2.config.max_position_embeddings
        {
            return Err(SdxlError::Config(format!(
                "tokenizer max_len ({max_len}) exceeds encoder max_position_embeddings ({}, {})",
                text_encoder.config.max_position_embeddings,
                text_encoder_2.config.max_position_embeddings,
            )));
        }
        Ok(Self {
            tokenizer_pair,
            text_encoder,
            text_encoder_2,
        })
    }

    #[inline]
    pub fn prompt_embed_dim(&self) -> usize {
        self.text_encoder.config.hidden_size + self.text_encoder_2.config.hidden_size
    }

    #[inline]
    pub fn pooled_embed_dim(&self) -> usize {
        self.text_encoder_2.config.projection_dim
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.text_encoder.set_hw_budget(hw_budget.clone());
        self.text_encoder_2.set_hw_budget(hw_budget);
    }

    pub fn set_loras(&mut self, loras: &LoraSet) -> Result<()> {
        if loras.is_empty() {
            self.text_encoder.set_loras(LoraSet::empty_arc());
            self.text_encoder_2.set_loras(LoraSet::empty_arc());
        } else {
            let l1 = Arc::new(scope_loras_for_clip_tower(loras, "text_encoder")?);
            let l2 = Arc::new(scope_loras_for_clip_tower(loras, "text_encoder_2")?);
            self.text_encoder.set_loras(l1);
            self.text_encoder_2.set_loras(l2);
        }
        Ok(())
    }

    pub fn release_ephemera(&mut self) {
        self.text_encoder.release_ephemera();
        self.text_encoder_2.release_ephemera();
    }

    /// Encode pre-tokenized `(input_ids_1, input_ids_2)` through both CLIP towers and concatenate
    /// `[penultimate_1, penultimate_2]` along the last axis.
    pub fn encode_token_ids(
        &mut self,
        input_ids_1: &[u32],
        input_ids_2: &[u32],
    ) -> Result<SdxlEncodedPrompt> {
        if input_ids_1.len() != input_ids_2.len() {
            return Err(SdxlError::Config(format!(
                "dual CLIP token length mismatch: tokenizer_1={} vs tokenizer_2={}",
                input_ids_1.len(),
                input_ids_2.len()
            )));
        }
        let seq_len = input_ids_1.len();
        let d1 = self.text_encoder.config.hidden_size;
        let d2 = self.text_encoder_2.config.hidden_size;
        let total_dim = d1 + d2;

        let o1 = self.text_encoder.forward(input_ids_1)?;
        let o2 = self.text_encoder_2.forward(input_ids_2)?;

        let mut prompt_embeds = Vec::with_capacity(seq_len * total_dim);
        for t in 0..seq_len {
            prompt_embeds.extend_from_slice(&o1.penultimate_hidden_state[t * d1..(t + 1) * d1]);
            prompt_embeds.extend_from_slice(&o2.penultimate_hidden_state[t * d2..(t + 1) * d2]);
        }

        Ok(SdxlEncodedPrompt {
            prompt_embeds,
            pooled_embeds: o2.pooled_output,
            seq_len,
            prompt_dim: total_dim,
            pooled_dim: o2.pooled_dim,
            eos_pos_2: o2.pooled_token_index,
        })
    }

    pub fn encode_prompt(&mut self, prompt: &str) -> Result<SdxlEncodedPrompt> {
        let tok = self.tokenizer_pair.encode(prompt);
        self.encode_token_ids(&tok.input_ids_1, &tok.input_ids_2)
    }

    /// Encode positive + optional negative prompt with SDXL's exact CFG & zero-unconditional rule.
    pub fn encode_for_cfg(
        &mut self,
        prompt: &str,
        negative_prompt: Option<&str>,
        guidance: f32,
    ) -> Result<SdxlConditioning> {
        let pos = self.encode_prompt(prompt)?;
        if guidance <= 1.0 {
            return Ok(SdxlConditioning {
                batch: 1,
                seq_len: pos.seq_len,
                prompt_dim: pos.prompt_dim,
                pooled_dim: pos.pooled_dim,
                prompt_embeds: pos.prompt_embeds,
                pooled_embeds: pos.pooled_embeds,
                used_zero_uncond: false,
                clip_passes_executed: 1,
            });
        }

        let neg_trimmed = negative_prompt.map(str::trim).filter(|s| !s.is_empty());
        let (neg_prompt, neg_pooled, used_zero_uncond, clip_passes_executed) =
            if let Some(neg_text) = neg_trimmed {
                let neg = self.encode_prompt(neg_text)?;
                (neg.prompt_embeds, neg.pooled_embeds, false, 2usize)
            } else {
                (
                    vec![0.0_f32; pos.seq_len * pos.prompt_dim],
                    vec![0.0_f32; pos.pooled_dim],
                    true,
                    1usize,
                )
            };

        let mut prompt_embeds = Vec::with_capacity(2 * pos.seq_len * pos.prompt_dim);
        prompt_embeds.extend_from_slice(&neg_prompt);
        prompt_embeds.extend_from_slice(&pos.prompt_embeds);

        let mut pooled_embeds = Vec::with_capacity(2 * pos.pooled_dim);
        pooled_embeds.extend_from_slice(&neg_pooled);
        pooled_embeds.extend_from_slice(&pos.pooled_embeds);

        Ok(SdxlConditioning {
            batch: 2,
            seq_len: pos.seq_len,
            prompt_dim: pos.prompt_dim,
            pooled_dim: pos.pooled_dim,
            prompt_embeds,
            pooled_embeds,
            used_zero_uncond,
            clip_passes_executed,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::SmArch;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::diffusion::f32_to_bf16_bits;
    use strassen::engine::Engine;
    use strassen::exec::OomStepDownRunner;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;

    fn load_sdxl_family_keys(component: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!(
            "{}/../../tensorfs-tools/families/sdxl.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let spec: Value = serde_json::from_str(&raw).unwrap();
        let mut map = BTreeMap::new();
        for item in spec["components"][component]["keys"].as_array().unwrap() {
            let k = item[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = item[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            map.insert(k, shape);
        }
        map
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    fn tiny_clip_vocab_and_merges(max_tok_id: u32) -> (Vec<u8>, Vec<u8>) {
        let bos = max_tok_id - 1;
        let eos = max_tok_id;
        let vocab = json!({
            "!": 0,
            "a": 1,
            "c": 2,
            "t": 3,
            "t</w>": 4,
            "ca": 5,
            "cat</w>": 6,
            "a</w>": 7,
            "d": 8,
            "o": 9,
            "g": 10,
            "g</w>": 11,
            "do": 12,
            "dog</w>": 13,
            "<|startoftext|>": bos,
            "<|endoftext|>": eos,
        });
        let merges = "#version: 0.2\nc a\nca t</w>\nd o\ndo g</w>\n";
        (serde_json::to_vec(&vocab).unwrap(), merges.as_bytes().to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn tiny_clip_config(
        vocab_size: usize,
        max_pos: usize,
        hidden: usize,
        inter: usize,
        layers: usize,
        heads: usize,
        activation: ClipActivation,
        with_projection: bool,
    ) -> ClipTextConfig {
        ClipTextConfig {
            vocab_size,
            max_position_embeddings: max_pos,
            hidden_size: hidden,
            intermediate_size: inter,
            num_hidden_layers: layers,
            num_attention_heads: heads,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation,
            with_projection,
            projection_dim: hidden,
            eos_token_id: (vocab_size - 1) as u32,
        }
    }

    fn deterministic_weight_map(cfg: &ClipTextConfig, seed_offset: u64) -> BTreeMap<String, Vec<u8>> {
        let expected = ClipTextEncoderModel::new(cfg.clone()).expected_tensors();
        let mut map = BTreeMap::new();
        for (idx, w) in expected.iter().enumerate() {
            let numel: usize = w.shape.iter().map(|&d| d as usize).product();
            let mut vals = Vec::with_capacity(numel);
            let is_ln_weight = w.key.ends_with("layer_norm1.weight")
                || w.key.ends_with("layer_norm2.weight")
                || w.key.ends_with("final_layer_norm.weight");
            let is_bias = w.key.ends_with(".bias");
            let mut state = (idx as u64 + 1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(seed_offset);
            for _ in 0..numel {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
                let unit = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                let v = if is_ln_weight {
                    1.0 + unit * 0.1
                } else if is_bias {
                    unit * 0.05
                } else {
                    unit * 0.25
                };
                vals.push(v);
            }
            map.insert(w.key.clone(), bf16_bytes(&vals));
        }
        map
    }

    #[test]
    fn sdxl_dual_clip_manifests_biject_100_percent_with_tensorfs_family_spec() {
        let te1_spec = load_sdxl_family_keys("text_encoder");
        assert_eq!(te1_spec.len(), CLIP_VIT_L_TENSOR_COUNT);
        let te1_model = ClipTextEncoderModel::sdxl_vit_l();
        let te1_expected = te1_model.expected_tensors();
        assert_eq!(te1_expected.len(), CLIP_VIT_L_TENSOR_COUNT);
        assert_eq!(te1_model.config.expected_tensor_count(), CLIP_VIT_L_TENSOR_COUNT);

        let mut te1_rust = BTreeMap::new();
        for t in &te1_expected {
            assert!(
                te1_rust.insert(t.key.clone(), t.shape.clone()).is_none(),
                "duplicate text_encoder key: {}",
                t.key
            );
        }
        assert_eq!(te1_rust, te1_spec);

        let te2_spec = load_sdxl_family_keys("text_encoder_2");
        assert_eq!(te2_spec.len(), CLIP_VIT_BIGG_TENSOR_COUNT);
        let te2_model = ClipTextEncoderModel::sdxl_vit_bigg();
        let te2_expected = te2_model.expected_tensors();
        assert_eq!(te2_expected.len(), CLIP_VIT_BIGG_TENSOR_COUNT);
        assert_eq!(
            te2_model.config.expected_tensor_count(),
            CLIP_VIT_BIGG_TENSOR_COUNT
        );

        let mut te2_rust = BTreeMap::new();
        for t in &te2_expected {
            assert!(
                te2_rust.insert(t.key.clone(), t.shape.clone()).is_none(),
                "duplicate text_encoder_2 key: {}",
                t.key
            );
        }
        assert_eq!(te2_rust, te2_spec);

        let make_comp = |name: &str, class: &str, map: BTreeMap<String, Vec<u64>>| Component {
            name: name.into(),
            class: ClassRef::new("transformers", "4.40.0", class),
            config: Config::new(),
            tensors: map
                .into_iter()
                .map(|(key, shape)| TfTensor {
                    key,
                    dtype: Dtype::BF16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::BF16.byte_len(&shape).unwrap_or(0),
                    }),
                    shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            ClipTextConfig::from_component(&make_comp("text_encoder", "CLIPTextModel", te1_spec))
                .unwrap(),
            ClipTextConfig::sdxl_vit_l()
        );
        assert_eq!(
            ClipTextConfig::from_component(&make_comp(
                "text_encoder_2",
                "CLIPTextModelWithProjection",
                te2_spec
            ))
            .unwrap(),
            ClipTextConfig::sdxl_vit_bigg()
        );
    }

    #[test]
    fn dual_tokenizer_pair_handles_clip1_eos_pad_clip2_zero_pad_and_truncation() {
        let (vocab, merges) = tiny_clip_vocab_and_merges(CLIP_EOS_TOKEN_ID);
        let pair =
            SdxlClipTokenizerPair::from_vocab_and_merges(&vocab, &merges, &vocab, &merges).unwrap();
        assert_eq!(pair.bos_1(), CLIP_BOS_TOKEN_ID);
        assert_eq!(pair.eos_1(), CLIP_EOS_TOKEN_ID);
        assert_eq!(pair.pad_1(), CLIP_1_PAD_TOKEN_ID);
        assert_eq!(pair.bos_2(), CLIP_BOS_TOKEN_ID);
        assert_eq!(pair.eos_2(), CLIP_EOS_TOKEN_ID);
        assert_eq!(pair.pad_2(), CLIP_2_PAD_TOKEN_ID);
        assert_eq!(pair.max_len(), 77);

        let enc = pair.encode("A CAT");
        assert_eq!(enc.input_ids_1.len(), 77);
        assert_eq!(enc.input_ids_2.len(), 77);
        assert!(!enc.truncated);
        assert_eq!(&enc.input_ids_1[..4], &[49406, 7, 6, 49407]);
        assert!(enc.input_ids_1[4..].iter().all(|&id| id == 49407));
        assert_eq!(&enc.input_ids_2[..4], &[49406, 7, 6, 49407]);
        assert!(enc.input_ids_2[4..].iter().all(|&id| id == 0));
        assert_eq!(enc.eos_pos_2, 3);
        assert_eq!(argmax_token_pos(&enc.input_ids_2), 3);

        let long_prompt = vec!["cat"; 100].join(" ");
        let (ids1, ids2, eos_pos_2) = pair.encode_pair(&long_prompt);
        assert_eq!(ids1.len(), 77);
        assert_eq!(ids2.len(), 77);
        assert_eq!(ids1[0], 49406);
        assert_eq!(ids1[76], 49407);
        assert!(ids1[1..76].iter().all(|&id| id == 6));
        assert_eq!(ids2[0], 49406);
        assert_eq!(ids2[76], 49407);
        assert!(ids2[1..76].iter().all(|&id| id == 6));
        assert_eq!(eos_pos_2, 76);
    }

    #[test]
    fn quick_gelu_and_exact_gelu_erf_match_analytic_reference_and_author_net() {
        let xs = [-3.0_f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0];
        let ref_gelu_erf = [
            -0.004_049_69_f32,
            -0.100_210_82,
            -0.158_655_26,
            -0.154_268_77,
            0.0,
            0.345_731_23,
            0.841_344_8,
            1.399_789_2,
            2.995_950_3,
        ];
        let ref_quick_gelu: Vec<f32> = xs
            .iter()
            .map(|&x| (f64::from(x) / (1.0 + (-1.702 * f64::from(x)).exp())) as f32)
            .collect();

        for (i, &x) in xs.iter().enumerate() {
            assert!((quick_gelu_f32(x) - ref_quick_gelu[i]).abs() < 1e-6);
            assert!((gelu_erf_f32(x) - ref_gelu_erf[i]).abs() < 1e-6);
        }
        assert!((quick_gelu_f32(1.0) - gelu_erf_f32(1.0)).abs() > 4e-3);
        assert_eq!(quick_gelu_f32(-1000.0), 0.0);
        assert_eq!(gelu_erf_f32(-1000.0), 0.0);
        assert!((quick_gelu_f32(100.0) - 100.0).abs() < 1e-4);
        assert!((gelu_erf_f32(100.0) - 100.0).abs() < 1e-4);

        // Verify `strassen::author::Net` activation lowering in F32 on CudaExecBackend (CpuRef).
        let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm89));
        let budget = default_hw_budget(1);
        let resolver = MemoryWeightResolver::new();
        let x_desc = TensorDesc::contiguous(vec![1, xs.len()], DType::F32);
        let graph = Net::record_multi(&[("x", x_desc)], &resolver, |net, ins| {
            Ok(vec![
                apply_clip_activation_net(net, ins[0], ClipActivation::QuickGelu)?,
                apply_clip_activation_net(net, ins[0], ClipActivation::GeluErf)?,
            ])
        })
        .unwrap();
        let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
        let mut inputs = BTreeMap::new();
        inputs.insert(graph.inputs[0], encode_f32_slice(&xs, DType::F32));
        let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
        let qg_out = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();
        let ge_out = decode_f32_slice(&out.outputs[&graph.outputs[1]], DType::F32).unwrap();
        for i in 0..xs.len() {
            assert!((qg_out[i] - ref_quick_gelu[i]).abs() < 1e-5);
            assert!((ge_out[i] - ref_gelu_erf[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn clip_causal_attention_blocks_future_token_leakage() {
        let cfg = tiny_clip_config(32, 8, 16, 32, 3, 4, ClipActivation::QuickGelu, false);
        let weights = deterministic_weight_map(&cfg, 0x101);
        let mut enc =
            ClipTextEncoder::load_from_host_bf16(cfg, weights, None, Engine::cpu(SmArch::Sm89))
                .unwrap();

        let seq_a = [30u32, 7, 6, 13, 31, 31];
        let seq_b = [30u32, 7, 6, 9, 2, 31];

        let out_a = enc.forward(&seq_a).unwrap();
        let out_b = enc.forward(&seq_b).unwrap();

        let hidden = 16;
        assert_eq!(
            &out_a.penultimate_hidden_state[..3 * hidden],
            &out_b.penultimate_hidden_state[..3 * hidden]
        );
        assert_eq!(
            &out_a.last_hidden_state[..3 * hidden],
            &out_b.last_hidden_state[..3 * hidden]
        );

        let suffix_diff: f32 = out_a.last_hidden_state[3 * hidden..4 * hidden]
            .iter()
            .zip(out_b.last_hidden_state[3 * hidden..4 * hidden].iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(suffix_diff > 1e-2, "expected suffix token 3 to change, diff={suffix_diff}");
    }

    #[test]
    fn clip_text_encoder_supports_lora_baking_and_runtime_lora_parity() {
        let cfg = tiny_clip_config(32, 8, 16, 32, 2, 4, ClipActivation::GeluErf, true);
        let base_weights = deterministic_weight_map(&cfg, 0x202);
        let ids = [30u32, 7, 6, 31, 0, 0];

        let rank = 2usize;
        let down: Vec<f32> = (0..(rank * 16))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.08)
            .collect();
        let up: Vec<f32> = (0..(16 * rank))
            .map(|i| ((i % 5) as f32 - 2.0) * 0.09)
            .collect();
        let delta_q = LoraLayerDelta::new(
            "text_encoder_2.text_model.encoder.layers.0.self_attn.q_proj",
            16,
            16,
            rank,
            4.0,
            down.clone(),
            up.clone(),
            None,
            LoraFormat::DiffusersLora,
        )
        .unwrap();
        let delta_proj = LoraLayerDelta::new(
            "text_encoder_2.text_projection",
            16,
            16,
            rank,
            4.0,
            down,
            up,
            None,
            LoraFormat::DiffusersLora,
        )
        .unwrap();
        let combined_loras = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "sdxl_clip_test",
            LoraFormat::DiffusersLora,
            0.75,
            vec![delta_q, delta_proj],
        ));

        let engine = Engine::cpu(SmArch::Sm89);
        let mut base_enc = ClipTextEncoder::load_from_host_bf16(
            cfg.clone(),
            base_weights.clone(),
            None,
            Arc::clone(&engine),
        )
        .unwrap();
        let mut baked_enc = ClipTextEncoder::load_from_host_bf16(
            cfg.clone(),
            base_weights,
            Some(&combined_loras),
            Arc::clone(&engine),
        )
        .unwrap();

        let out_base = base_enc.forward(&ids).unwrap();
        let out_baked = baked_enc.forward(&ids).unwrap();

        let scoped = Arc::new(scope_loras_for_clip_tower(&combined_loras, "text_encoder_2").unwrap());
        base_enc.set_loras(scoped);
        let out_runtime = base_enc.forward(&ids).unwrap();

        let base_vs_baked: f32 = out_base
            .pooled_output
            .iter()
            .zip(out_baked.pooled_output.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(base_vs_baked > 1e-2, "LoRA baking had negligible effect: {base_vs_baked}");

        for (a, b) in out_baked
            .pooled_output
            .iter()
            .zip(out_runtime.pooled_output.iter())
        {
            assert!(
                (a - b).abs() < 3e-2,
                "baked ({a}) vs runtime LoRA ({b}) diverged beyond BF16 tolerance"
            );
        }
    }

    #[test]
    fn sdxl_prompt_encoder_end_to_end_penultimate_pooling_concat_and_zero_uncond_cfg() {
        let max_len = 8usize;
        let vocab_size = 32usize;
        let (vocab, merges) = tiny_clip_vocab_and_merges((vocab_size - 1) as u32);
        let tok_pair =
            SdxlClipTokenizerPair::from_vocab_and_merges(&vocab, &merges, &vocab, &merges)
                .unwrap()
                .with_max_len(max_len)
                .unwrap();

        let cfg1 = tiny_clip_config(vocab_size, max_len, 16, 32, 3, 4, ClipActivation::QuickGelu, false);
        let cfg2 = tiny_clip_config(vocab_size, max_len, 24, 48, 3, 4, ClipActivation::GeluErf, true);

        let w1 = deterministic_weight_map(&cfg1, 0x303);
        let w2 = deterministic_weight_map(&cfg2, 0x404);
        let engine = Engine::cpu(SmArch::Sm89);

        let mut te1 =
            ClipTextEncoder::load_from_host_bf16(cfg1, w1, None, Arc::clone(&engine)).unwrap();
        let mut te2 = ClipTextEncoder::load_from_host_bf16(cfg2, w2, None, engine).unwrap();

        let tokenized = tok_pair.encode("a cat");
        assert_eq!(tokenized.eos_pos_2, 3);
        assert_eq!(tokenized.input_ids_2[3], 31);
        assert!(tokenized.input_ids_2[4..].iter().all(|&id| id == 0));

        let out1 = te1.forward(&tokenized.input_ids_1).unwrap();
        let out2 = te2.forward(&tokenized.input_ids_2).unwrap();

        let pen_vs_last_1: f32 = out1
            .penultimate_hidden_state
            .iter()
            .zip(out1.last_hidden_state.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(pen_vs_last_1 > 1.0);

        let pen_vs_last_2: f32 = out2
            .penultimate_hidden_state
            .iter()
            .zip(out2.last_hidden_state.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(pen_vs_last_2 > 1.0);
        assert_eq!(out2.pooled_token_index, 3);

        let eos_hidden = &out2.last_hidden_state[3 * 24..4 * 24];
        let proj_diff: f32 = eos_hidden
            .iter()
            .zip(out2.pooled_output.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(proj_diff > 1e-1);

        let mut encoder = SdxlPromptEncoder::new(tok_pair, te1, te2).unwrap();
        assert_eq!(encoder.prompt_embed_dim(), 40);
        assert_eq!(encoder.pooled_embed_dim(), 24);

        let single = encoder.encode_prompt("a cat").unwrap();
        assert_eq!(single.prompt_embeds.len(), max_len * 40);
        assert_eq!(single.pooled_embeds.len(), 24);
        assert_eq!(single.eos_pos_2, 3);
        for t in 0..max_len {
            assert_eq!(
                &single.prompt_embeds[t * 40..t * 40 + 16],
                &out1.penultimate_hidden_state[t * 16..(t + 1) * 16]
            );
            assert_eq!(
                &single.prompt_embeds[t * 40 + 16..(t + 1) * 40],
                &out2.penultimate_hidden_state[t * 24..(t + 1) * 24]
            );
        }

        // CFG rule A: guidance <= 1.0 skips negative branch (batch = 1).
        let no_cfg = encoder.encode_for_cfg("a cat", Some("a dog"), 1.0).unwrap();
        assert_eq!(no_cfg.batch, 1);
        assert!(!no_cfg.used_zero_uncond);
        assert_eq!(no_cfg.clip_passes_executed, 1);
        assert_eq!(no_cfg.prompt_embeds, single.prompt_embeds);

        // CFG rule B: guidance > 1.0 with empty/whitespace negative prompt -> ALL-ZERO neg!
        for empty_neg in [None, Some(""), Some("   \t\n  ")] {
            let zero_cfg = encoder.encode_for_cfg("a cat", empty_neg, 7.0).unwrap();
            assert_eq!(zero_cfg.batch, 2);
            assert!(zero_cfg.used_zero_uncond);
            assert_eq!(zero_cfg.clip_passes_executed, 1);
            let half_p = max_len * 40;
            assert!(zero_cfg.prompt_embeds[..half_p].iter().all(|&v| v == 0.0));
            assert_eq!(&zero_cfg.prompt_embeds[half_p..], single.prompt_embeds.as_slice());
            assert!(zero_cfg.pooled_embeds[..24].iter().all(|&v| v == 0.0));
            assert_eq!(&zero_cfg.pooled_embeds[24..], out2.pooled_output.as_slice());
        }

        // CFG rule C: guidance > 1.0 with non-empty negative prompt -> real CLIP encoding!
        let neg_single = encoder.encode_prompt("a dog").unwrap();
        let full_cfg = encoder.encode_for_cfg("a cat", Some("a dog"), 7.0).unwrap();
        assert_eq!(full_cfg.batch, 2);
        assert!(!full_cfg.used_zero_uncond);
        assert_eq!(full_cfg.clip_passes_executed, 2);
        let half_p = max_len * 40;
        assert_eq!(&full_cfg.prompt_embeds[..half_p], neg_single.prompt_embeds.as_slice());
        assert_eq!(&full_cfg.prompt_embeds[half_p..], single.prompt_embeds.as_slice());
        assert_eq!(&full_cfg.pooled_embeds[..24], neg_single.pooled_embeds.as_slice());
        assert_eq!(&full_cfg.pooled_embeds[24..], out2.pooled_output.as_slice());
        assert!(neg_single.prompt_embeds.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn clip_text_encoder_synthetic_engine_forward_produces_finite_outputs() {
        let cfg = tiny_clip_config(32, 8, 16, 32, 2, 4, ClipActivation::QuickGelu, true);
        let mut enc = ClipTextEncoder::synthetic(cfg, Engine::cpu(SmArch::Sm89), 42).unwrap();
        let out = enc.forward(&[30, 5, 6, 31, 0, 0]).unwrap();
        assert_eq!(out.penultimate_hidden_state.len(), 6 * 16);
        assert_eq!(out.last_hidden_state.len(), 6 * 16);
        assert_eq!(out.pooled_output.len(), 16);
        assert_eq!(out.pooled_token_index, 3);
        assert!(out.penultimate_hidden_state.iter().all(|v| v.is_finite()));
        assert!(out.pooled_output.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn scope_loras_isolates_text_encoder_1_and_2_and_unet() {
        let mk = |target: &str| {
            LoraLayerDelta::new(
                target,
                4,
                4,
                2,
                2.0,
                vec![0.1; 8],
                vec![0.2; 8],
                None,
                LoraFormat::DiffusersLora,
            )
            .unwrap()
        };
        let combined = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "mixed",
            LoraFormat::DiffusersLora,
            1.0,
            vec![
                mk("text_encoder.text_model.encoder.layers.0.self_attn.q_proj"),
                mk("text_encoder_2.text_model.encoder.layers.0.self_attn.q_proj"),
                mk("text_encoder_2.text_projection"),
                mk("down_blocks.1.attentions.0.proj_in"),
            ],
        ));

        let te1 = scope_loras_for_clip_tower(&combined, "text_encoder").unwrap();
        assert_eq!(
            te1.deltas_for("text_model.encoder.layers.0.self_attn.q_proj")
                .len(),
            1
        );
        assert!(te1.deltas_for("text_projection").is_empty());
        assert!(te1.deltas_for("2.text_model.encoder.layers.0.self_attn.q_proj").is_empty());
        assert!(te1.deltas_for("down_blocks.1.attentions.0.proj_in").is_empty());

        let te2 = scope_loras_for_clip_tower(&combined, "text_encoder_2").unwrap();
        assert_eq!(
            te2.deltas_for("text_model.encoder.layers.0.self_attn.q_proj")
                .len(),
            1
        );
        assert_eq!(te2.deltas_for("text_projection").len(), 1);
        assert!(te2.deltas_for("down_blocks.1.attentions.0.proj_in").is_empty());
    }

    #[test]
    fn clip_bpe_tokenizer_matches_transformers_golden_ids_for_punct_digits_contractions_and_tags() {
        let assets_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let vocab_bytes = std::fs::read(assets_dir.join("clip_vocab.json"))
            .expect("real OpenAI CLIP vocab fixture must exist");
        let merges_bytes = std::fs::read(assets_dir.join("clip_merges.txt"))
            .expect("real OpenAI CLIP merges fixture must exist");

        let pair = SdxlClipTokenizerPair::from_vocab_and_merges(
            &vocab_bytes,
            &merges_bytes,
            &vocab_bytes,
            &merges_bytes,
        )
        .unwrap();

        let cases: &[(&str, &[u32])] = &[
            (
                "a cat, sitting on a mat.",
                &[320, 2368, 267, 4919, 525, 320, 9063, 269],
            ),
            (
                "cinematic photo of a woman, dramatic lighting, 8k, detailed.",
                &[
                    25602, 1125, 539, 320, 2308, 267, 11240, 5799, 267, 279, 330, 267, 12609, 269,
                ],
            ),
            (
                "don't stop, 1980s retro-futuristic portrait.",
                &[
                    847, 713, 1691, 267, 272, 280, 279, 271, 338, 7755, 268, 30987, 5352, 269,
                ],
            ),
            (
                "score_9, score_8_up, 1girl, solo, blue_eyes, looking_at_viewer.",
                &[
                    4431, 318, 280, 267, 4431, 318, 279, 318, 705, 267, 272, 1611, 267, 5797, 267,
                    1746, 318, 3095, 267, 1312, 318, 536, 318, 15061, 269,
                ],
            ),
        ];

        for &(prompt, expected_body) in cases {
            let enc = pair.encode(prompt);
            assert_eq!(enc.input_ids_1.len(), CLIP_MAX_SEQUENCE_LENGTH);
            assert_eq!(enc.input_ids_2.len(), CLIP_MAX_SEQUENCE_LENGTH);
            assert_eq!(enc.input_ids_1[0], CLIP_BOS_TOKEN_ID, "prompt={prompt:?}");
            assert_eq!(enc.input_ids_2[0], CLIP_BOS_TOKEN_ID, "prompt={prompt:?}");
            let body_end = 1 + expected_body.len();
            assert_eq!(&enc.input_ids_1[1..body_end], expected_body);
            assert_eq!(&enc.input_ids_2[1..body_end], expected_body);
            assert_eq!(enc.input_ids_1[body_end], CLIP_EOS_TOKEN_ID);
            assert_eq!(enc.input_ids_2[body_end], CLIP_EOS_TOKEN_ID);
            assert_eq!(enc.eos_pos_2, body_end);
            assert!(enc.input_ids_1[body_end + 1..].iter().all(|&id| id == CLIP_1_PAD_TOKEN_ID));
            assert!(enc.input_ids_2[body_end + 1..].iter().all(|&id| id == CLIP_2_PAD_TOKEN_ID));
        }

        let noisy = pair.encode("  A  Cat,   SITTING\ton\na MAT.  ");
        let clean = pair.encode("a cat, sitting on a mat.");
        assert_eq!(noisy.input_ids_1, clean.input_ids_1);
        assert_eq!(noisy.input_ids_2, clean.input_ids_2);
    }
}
