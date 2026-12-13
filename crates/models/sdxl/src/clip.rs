//! Native zero-Python SDXL Dual CLIP Text Encoders (`CLIPTextModel` ViT-L, 196 tensors +
//! `CLIPTextModelWithProjection` OpenCLIP ViT-bigG, 517 tensors), dual ByteLevel CLIP `</w>` BPE
//! tokenization (`SdxlClipTokenizerPair`), LoRA baking helpers, and CFG zero-unconditional
//! prompt conditioning (`SdxlPromptEncoder`) built cleanly on `strassen::v1`
//! (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`ClipTextEncoder::load`] drives both live execution (CPU & CUDA) and
//! offline checkpoint manifests ([`ClipTextEncoderModel::expected_tensors`]).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tensorfs::format::Component;

use strassen::adapter::{LoraAdapter, LoraLayerDelta, LoraSet};
use strassen::ctx::StepCtx;
use strassen::models::ExpectedTensor;
use strassen::nn::{self, AttnSpec, Attention, LayerNorm, Linear, UlyssesMode};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tokenizer::Tokenizer;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};

use crate::{Result, SdxlError};

/// Standard CLIP `<|startoftext|>` token ID (`49406`).
pub const CLIP_BOS_TOKEN_ID: u32 = 49406;
/// Standard CLIP `<|endoftext|>` token ID (`49407`).
pub const CLIP_EOS_TOKEN_ID: u32 = 49407;
/// SDXL `tokenizer` (CLIP ViT-L) pad token ID (`<|endoftext|>` = `49407`).
pub const CLIP_1_PAD_TOKEN_ID: u32 = 49407;
/// SDXL `tokenizer_2` (OpenCLIP ViT-bigG) pad token ID (`"!"` = `0`).
pub const CLIP_2_PAD_TOKEN_ID: u32 = 0;
/// Standard SDXL CLIP sequence length (`77` tokens including BOS & EOS).
pub const CLIP_MAX_SEQUENCE_LENGTH: usize = 77;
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

/// Apply [`ClipActivation`] elementwise to a contiguous BF16 or F32 tensor on CPU or CUDA.
pub fn apply_clip_activation(
    ctx: &StepCtx,
    x: &Tensor,
    activation: ClipActivation,
) -> strassen::Result<Tensor> {
    x.validate_live()?;
    let x_c = x.contiguous(ctx)?;
    let dtype = x_c.dtype();
    let shape = x_c.dim_vec();
    ctx.scoped_out(shape, dtype, |s, out| {
        let vals = s.to_host_f32(&x_c)?;
        let activated: Vec<f32> = match activation {
            ClipActivation::QuickGelu => vals.into_iter().map(quick_gelu_f32).collect(),
            ClipActivation::GeluErf => vals.into_iter().map(gelu_erf_f32).collect(),
        };
        let host = f32_slice_to_host_tensor(&activated, shape, dtype)?;
        nn::copy_into(s, &host, out)
    })
}

fn f32_slice_to_host_tensor(
    values: &[f32],
    shape: strassen::v1::tensor::DimVec,
    dtype: DType,
) -> strassen::Result<Tensor> {
    match dtype {
        DType::Bf16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &v in values {
                bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Tensor::from_host_bf16(&bytes, shape)
        }
        DType::F32 => Tensor::from_host_f32(values, shape),
        other => Err(strassen::Error::Unsupported(format!(
            "CLIP activation expects BF16 or F32 tensor, got {other}"
        ))),
    }
}

// ============================================================================
// Dual CLIP Tokenization Helper (SdxlClipTokenizerPair)
// ============================================================================

/// Return the first index attaining the maximum token ID in `input_ids` (`0` if empty).
///
/// For OpenCLIP ViT-bigG (`tokenizer_2`, `bos = 49406`, `eos = 49407`, `pad = 0`), `49407` is
/// the strict unique maximum so `argmax(input_ids_2)` selects the EOS token position.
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
///
/// - `tokenizer_1`: `bos = 49406`, `eos = 49407`, `pad = 49407` (`<|endoftext|>`), `max_len = 77`.
/// - `tokenizer_2`: `bos = 49406`, `eos = 49407`, `pad = 0` (`"!"`), `max_len = 77`.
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
    /// Construct from HuggingFace CLIP `vocab.json` + `merges.txt` asset byte slices for both
    /// `tokenizer` (`pad = "<|endoftext|>"`) and `tokenizer_2` (`pad = "!"`).
    pub fn from_vocab_and_merges(
        vocab_1: &[u8],
        merges_1: &[u8],
        vocab_2: &[u8],
        merges_2: &[u8],
    ) -> Result<Self> {
        let (tok1, bos_1, eos_1, pad_1) =
            build_clip_bpe_tokenizer(vocab_1, merges_1, "<|endoftext|>", CLIP_1_PAD_TOKEN_ID)?;
        let (tok2, bos_2, eos_2, pad_2) =
            build_clip_bpe_tokenizer(vocab_2, merges_2, "!", CLIP_2_PAD_TOKEN_ID)?;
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

    /// Construct from two HuggingFace `tokenizer.json` byte buffers.
    pub fn from_tokenizer_json(tok1_json: &[u8], tok2_json: &[u8]) -> Result<Self> {
        let tok1 = Tokenizer::from_json_bytes(tok1_json)
            .map_err(|e| SdxlError::Config(format!("failed to parse tokenizer_1 JSON: {e}")))?;
        let tok2 = Tokenizer::from_json_bytes(tok2_json)
            .map_err(|e| SdxlError::Config(format!("failed to parse tokenizer_2 JSON: {e}")))?;
        Ok(Self::from_tokenizers(tok1, tok2))
    }

    /// Wrap two already-parsed [`strassen::tokenizer::Tokenizer`] instances with SDXL's exact
    /// BOS/EOS/PAD rules (`pad_1 = eos_1`, `pad_2 = id("!")` or `0`, `max_len = 77`).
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

    /// Override `max_len` (default `77`; must be `>= 2` to fit BOS and EOS).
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

    /// Encode `prompt` into exact length-`max_len` (`77`) padded sequences for both CLIP towers.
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

    /// Convenience tuple form returning `(input_ids_1, input_ids_2, eos_pos_2)`.
    pub fn encode_pair(&self, prompt: &str) -> (Vec<u32>, Vec<u32>, usize) {
        let enc = self.encode(prompt);
        (enc.input_ids_1, enc.input_ids_2, enc.eos_pos_2)
    }
}

fn pack_clip_sequence(
    body: &[u32],
    bos: u32,
    eos: u32,
    pad: u32,
    max_len: usize,
) -> (Vec<u32>, usize, bool) {
    let body_cap = max_len.saturating_sub(2);
    let truncated = body.len() > body_cap;
    let kept = &body[..body.len().min(body_cap)];
    let mut ids = Vec::with_capacity(max_len);
    ids.push(bos);
    ids.extend_from_slice(kept);
    let eos_pos = ids.len();
    ids.push(eos);
    ids.resize(max_len, pad);
    (ids, eos_pos, truncated)
}

/// Build a single HuggingFace CLIP ByteLevel `</w>` BPE [`Tokenizer`] directly from
/// `vocab.json` + `merges.txt` bytes (the standard asset layout stored in TensorFS SDXL
/// `tokenizer` and `tokenizer_2` components when `tokenizer.json` is absent).
pub fn load_clip_bpe_tokenizer(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    pad_token: &str,
    default_pad_id: u32,
) -> Result<Tokenizer> {
    let (tok, _, _, _) =
        build_clip_bpe_tokenizer(vocab_bytes, merges_bytes, pad_token, default_pad_id)?;
    Ok(tok)
}

fn build_clip_bpe_tokenizer(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    pad_token: &str,
    default_pad_id: u32,
) -> Result<(Tokenizer, u32, u32, u32)> {
    let vocab_val: Value = serde_json::from_slice(vocab_bytes)?;
    let vocab_obj = vocab_val
        .as_object()
        .ok_or_else(|| SdxlError::Config("CLIP vocab.json root must be a JSON object".into()))?;

    let lookup_id = |tok: &str| -> Option<u32> {
        vocab_obj
            .get(tok)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
    };
    let bos_id = lookup_id("<|startoftext|>").unwrap_or(CLIP_BOS_TOKEN_ID);
    let eos_id = lookup_id("<|endoftext|>").unwrap_or(CLIP_EOS_TOKEN_ID);
    let pad_id = lookup_id(pad_token).unwrap_or(default_pad_id);

    let merges_str = std::str::from_utf8(merges_bytes)
        .map_err(|e| SdxlError::Config(format!("CLIP merges.txt is not valid UTF-8: {e}")))?;
    let mut merges_json = Vec::new();
    for raw_line in merges_str.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        if let Some((a, b)) = line.split_once(' ') {
            merges_json.push(json!([a, b]));
        }
    }

    let mut vocab_clone: Map<String, Value> = vocab_obj.clone();
    vocab_clone
        .entry("<|startoftext|>".to_owned())
        .or_insert_with(|| json!(bos_id));
    vocab_clone
        .entry("<|endoftext|>".to_owned())
        .or_insert_with(|| json!(eos_id));

    let doc = json!({
        "version": "1.0",
        "truncation": { "max_length": CLIP_MAX_SEQUENCE_LENGTH },
        "padding": {
            "length": CLIP_MAX_SEQUENCE_LENGTH,
            "pad_id": pad_id,
            "pad_token": pad_token,
        },
        "added_tokens": [
            { "id": bos_id, "content": "<|startoftext|>", "special": true },
            { "id": eos_id, "content": "<|endoftext|>", "special": true },
        ],
        "normalizer": { "type": "Lowercase" },
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "use_regex": true,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "<|startoftext|>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "<|endoftext|>", "type_id": 0 } },
            ],
            "special_tokens": {
                "<|startoftext|>": { "id": "<|startoftext|>", "ids": [bos_id], "tokens": ["<|startoftext|>"] },
                "<|endoftext|>": { "id": "<|endoftext|>", "ids": [eos_id], "tokens": ["<|endoftext|>"] },
            }
        },
        "model": {
            "type": "BPE",
            "end_of_word_suffix": "</w>",
            "unk_token": "<|endoftext|>",
            "vocab": Value::Object(vocab_clone),
            "merges": Value::Array(merges_json),
        }
    });

    let tok = Tokenizer::from_json_value(&doc)
        .map_err(|e| SdxlError::Config(format!("failed to build CLIP BPE tokenizer: {e}")))?;
    Ok((tok, bos_id, eos_id, pad_id))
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

    /// Infer exact [`ClipTextConfig`] from a `tensorfs::format::Component` (`text_encoder` or
    /// `text_encoder_2`).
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

    /// Validate structural invariants (non-zero dimensions, head divisibility, non-empty layers).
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

    /// Total expected safetensors key count for this configuration (`196` for ViT-L, `517` for bigG).
    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        4 + self.num_hidden_layers * 16 + usize::from(self.with_projection)
    }

    /// Canonical component name (`"text_encoder"` vs `"text_encoder_2"`).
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
///
/// Matches both component-prefixed adapter keys (e.g.
/// `text_encoder.text_model.encoder.layers.0.self_attn.q_proj`) and bare tower keys (e.g.
/// `text_model.encoder.layers.0.self_attn.q_proj` or Kohya flattened keys).
///
/// Returns the number of linear weight matrices modified by active adapters.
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

    let manifest = ClipTextEncoderModel::new(config.clone()).weight_manifest();
    let mut baked_count = 0usize;

    for w in &manifest.weights {
        let Some(ref module_key) = w.lora_target else {
            continue;
        };
        if w.shape.len() != 2 {
            continue;
        }
        let (out_f, in_f) = (w.shape[0], w.shape[1]);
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

/// Produce a tower-scoped [`LoraSet`] for runtime [`StepCtx::with_loras`] execution on one SDXL
/// CLIP tower (`component_prefix` = `"text_encoder"` or `"text_encoder_2"`).
///
/// Strips `"{component_prefix}."` from matching layer targets, retains bare `text_model.` /
/// `text_projection` keys, and filters out layers belonging to other components (such as `unet.`
/// or the sibling CLIP tower).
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
// Strassen v1 Declarative CLIP Text Encoder Modules
// ============================================================================

/// Causal multi-head self-attention block inside a CLIP encoder layer.
#[derive(Debug)]
pub struct ClipAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub attn: Attention,
}

impl ClipAttention {
    pub fn load(w: &WeightLoader, hidden_size: usize, num_heads: usize) -> strassen::Result<Self> {
        let head_dim = hidden_size / num_heads;
        Ok(Self {
            q_proj: w.linear_bias("q_proj", hidden_size, hidden_size)?,
            k_proj: w.linear_bias("k_proj", hidden_size, hidden_size)?,
            v_proj: w.linear_bias("v_proj", hidden_size, hidden_size)?,
            out_proj: w.linear_bias("out_proj", hidden_size, hidden_size)?,
            attn: Attention::new(num_heads, head_dim),
        })
    }

    /// Execute causal self-attention on `[seq_len, hidden_size] -> [seq_len, hidden_size]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let seq_len = x.dim(0)?;
        let hidden = x.dim(1)?;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scoped_out([seq_len, hidden], x.dtype(), |s, out| {
            let q = self.q_proj.forward(s, x)?.view([1, seq_len, h, hd])?;
            let k = self.k_proj.forward(s, x)?.view([1, seq_len, h, hd])?;
            let v = self.v_proj.forward(s, x)?.view([1, seq_len, h, hd])?;
            let spec = AttnSpec::new()
                .with_causal(true)
                .with_ulysses(UlyssesMode::Disabled);
            let ao = match self.attn.forward(s, &q, &k, &v, spec) {
                Ok(t) => t.view([seq_len, hidden])?,
                Err(strassen::Error::Unsupported(_)) => {
                    // Fallback when CUDA sidecar does not yet export causal SDPA: CLIP sequences
                    // are tiny (`seq_len <= 77`), so exact FP32 causal SDPA runs in < 0.2 ms/layer.
                    causal_sdpa_fallback(s, &q, &k, &v, h, hd)?.view([seq_len, hidden])?
                }
                Err(err) => return Err(err),
            };
            self.out_proj.forward_into(s, &ao, out)
        })
    }
}

/// Exact FP32-accumulated causal SDPA fallback for `[B, S, H, D]` tensors when CUDA sidecar
/// causal masking is unavailable.
fn causal_sdpa_fallback(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    head_dim: usize,
) -> strassen::Result<Tensor> {
    let (b, seq, h, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    debug_assert_eq!(h, heads);
    debug_assert_eq!(d, head_dim);
    let dtype = q.dtype();
    let scale = 1.0f32 / (d as f32).sqrt();

    let q_vals = ctx.to_host_f32(&q.contiguous(ctx)?)?;
    let k_vals = ctx.to_host_f32(&k.contiguous(ctx)?)?;
    let v_vals = ctx.to_host_f32(&v.contiguous(ctx)?)?;

    let mut out_vals = vec![0.0f32; b * seq * h * d];
    let mut scores = vec![0.0f32; seq];

    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..seq {
                let q_base = ((bi * seq + qi) * h + hi) * d;
                let max_ki = qi + 1;
                let mut max_score = f32::NEG_INFINITY;
                for (ki, slot) in scores.iter_mut().enumerate().take(max_ki) {
                    let k_base = ((bi * seq + ki) * h + hi) * d;
                    let mut dot = 0.0f32;
                    for di in 0..d {
                        dot += q_vals[q_base + di] * k_vals[k_base + di];
                    }
                    let sc = dot * scale;
                    *slot = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }
                let mut denom = 0.0f32;
                for slot in scores.iter_mut().take(max_ki) {
                    let e = (*slot - max_score).exp();
                    *slot = e;
                    denom += e;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let o_base = ((bi * seq + qi) * h + hi) * d;
                for di in 0..d {
                    let mut acc = 0.0f32;
                    for (ki, &p) in scores.iter().enumerate().take(max_ki) {
                        let v_base = ((bi * seq + ki) * h + hi) * d;
                        acc += (p * inv_denom) * v_vals[v_base + di];
                    }
                    out_vals[o_base + di] = acc;
                }
            }
        }
    }

    let out_shape = q.dim_vec();
    let host = f32_slice_to_host_tensor(&out_vals, out_shape, dtype)?;
    ctx.scoped_out(out_shape, dtype, |s, out| nn::copy_into(s, &host, out))
}

/// CLIP MLP block (`fc1 -> QuickGELU | GELU(erf) -> fc2`).
#[derive(Debug)]
pub struct ClipMlp {
    pub fc1: Linear,
    pub fc2: Linear,
    pub activation: ClipActivation,
}

impl ClipMlp {
    pub fn load(
        w: &WeightLoader,
        hidden_size: usize,
        intermediate_size: usize,
        activation: ClipActivation,
    ) -> strassen::Result<Self> {
        Ok(Self {
            fc1: w.linear_bias("fc1", hidden_size, intermediate_size)?,
            fc2: w.linear_bias("fc2", intermediate_size, hidden_size)?,
            activation,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let seq_len = x.dim(0)?;
        let hidden = x.dim(1)?;
        ctx.scoped_out([seq_len, hidden], x.dtype(), |s, out| {
            let h = self.fc1.forward(s, x)?;
            let act = apply_clip_activation(s, &h, self.activation)?;
            self.fc2.forward_into(s, &act, out)
        })
    }
}

/// Single CLIP pre-LayerNorm transformer block (`16` weight tensors).
#[derive(Debug)]
pub struct ClipEncoderLayer {
    pub layer_norm1: LayerNorm,
    pub self_attn: ClipAttention,
    pub layer_norm2: LayerNorm,
    pub mlp: ClipMlp,
}

impl ClipEncoderLayer {
    pub fn load(w: &WeightLoader, cfg: &ClipTextConfig) -> strassen::Result<Self> {
        Ok(Self {
            layer_norm1: w.layer_norm("layer_norm1", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            self_attn: ClipAttention::load(
                &w.pp("self_attn"),
                cfg.hidden_size,
                cfg.num_attention_heads,
            )?,
            layer_norm2: w.layer_norm("layer_norm2", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            mlp: ClipMlp::load(
                &w.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.activation,
            )?,
        })
    }

    pub fn forward_into(&self, ctx: &StepCtx, x: &Tensor, out: &mut Tensor) -> strassen::Result<()> {
        ctx.scope(|s| {
            let mut h = s.alloc_like(x)?;
            nn::copy_into(s, x, &mut h)?;

            // Self-attention residual: h += self_attn(layer_norm1(h))
            s.scope(|s1| {
                let n1 = self.layer_norm1.forward(s1, &h)?;
                let attn_out = self.self_attn.forward(s1, &n1)?;
                nn::add_in_place(s1, &mut h, &attn_out)
            })?;

            // MLP residual: h += mlp(layer_norm2(h))
            s.scope(|s2| {
                let n2 = self.layer_norm2.forward(s2, &h)?;
                let mlp_out = self.mlp.forward(s2, &n2)?;
                nn::add_in_place(s2, &mut h, &mlp_out)
            })?;

            nn::copy_into(s, &h, out)
        })
    }
}

#[derive(Debug)]
struct ClipTextEncoderInner {
    token_embedding: WeightTensor,
    position_embedding: WeightTensor,
    layers: Vec<ClipEncoderLayer>,
    final_layer_norm: LayerNorm,
    text_projection: Option<Linear>,
}

impl ClipTextEncoderInner {
    fn load(cfg: &ClipTextConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let tm = w.pp("text_model");
        let emb = tm.pp("embeddings");
        let token_embedding = emb.tensor(
            "token_embedding.weight",
            [cfg.vocab_size, cfg.hidden_size],
        )?;
        let position_embedding = emb.tensor(
            "position_embedding.weight",
            [cfg.max_position_embeddings, cfg.hidden_size],
        )?;

        let enc = tm.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipEncoderLayer::load(&enc.pp(format!("layers.{i}")), cfg)?);
        }

        let final_layer_norm =
            tm.layer_norm("final_layer_norm", cfg.hidden_size, cfg.layer_norm_eps, true)?;
        let text_projection = if cfg.with_projection {
            Some(w.linear_no_quant("text_projection", cfg.hidden_size, cfg.projection_dim)?)
        } else {
            None
        };

        Ok(Self {
            token_embedding,
            position_embedding,
            layers,
            final_layer_norm,
            text_projection,
        })
    }
}

/// Output tensors produced by a single [`ClipTextEncoder::forward`] call.
#[derive(Debug)]
pub struct ClipTextEncoderOutput {
    /// Penultimate hidden state (output of layer `N - 2`, BEFORE layer `N - 1` and
    /// `final_layer_norm`), shape `[1, seq_len, hidden_size]`.
    pub penultimate_hidden_state: Tensor,
    /// Final normalized hidden state (`final_layer_norm(layer_{N - 1})`),
    /// shape `[1, seq_len, hidden_size]`.
    pub last_hidden_state: Tensor,
    /// Pooled embedding at `pooled_token_index`:
    /// - `with_projection == true`: `last_hidden_state[0, idx] @ text_projection.T` (`[1, projection_dim]`)
    /// - `with_projection == false`: `last_hidden_state[0, idx]` (`[1, hidden_size]`)
    pub pooled_output: Tensor,
    /// Token position selected by `argmax(input_ids)`.
    pub pooled_token_index: usize,
}

/// Executable SDXL CLIP text encoder (`CLIPTextModel` ViT-L or `CLIPTextModelWithProjection`
/// OpenCLIP ViT-bigG) on `strassen::v1` (runs identically on CPU & CUDA).
#[derive(Debug)]
pub struct ClipTextEncoder {
    pub config: ClipTextConfig,
    inner: PinnedModule<ClipTextEncoderInner>,
    pub manifest: WeightManifest,
    host_token_embedding: Option<Tensor>,
    host_position_embedding: Option<Tensor>,
}

impl ClipTextEncoder {
    /// Load a CLIP text encoder from any [`WeightLoader`] (manifest dry-run, synthetic, host map,
    /// or live CUDA checkpoint).
    pub fn load(config: ClipTextConfig, w: &WeightLoader) -> strassen::Result<Self> {
        config
            .validate()
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let group_name = config.component_name();
        let inner = w.pinned_group(group_name, |g| ClipTextEncoderInner::load(&config, g))?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            inner,
            manifest,
            host_token_embedding: None,
            host_position_embedding: None,
        })
    }

    /// Load a CLIP text encoder from a little-endian BF16 host weight map with optional eager
    /// [`LoraSet`] baking onto all matching linear weights.
    ///
    /// Preserves exact host embedding tables (`token_embedding` & `position_embedding`) for CPU
    /// numerical parity and unit tests while baking LoRA / DoRA deltas directly into BF16 linear
    /// weights.
    pub fn load_from_host_bf16(
        config: ClipTextConfig,
        mut weights: BTreeMap<String, Vec<u8>>,
        loras: Option<&LoraSet>,
        seed: u64,
    ) -> Result<Self> {
        config.validate()?;
        if let Some(lora_set) = loras {
            bake_clip_loras_bf16(&config, Some(config.component_name()), &mut weights, lora_set)?;
        }

        let host_token_embedding = weights
            .get("text_model.embeddings.token_embedding.weight")
            .map(|b| Tensor::from_host_bf16(b, [config.vocab_size, config.hidden_size]))
            .transpose()
            .map_err(|e| SdxlError::Weights(e.to_string()))?;
        let host_position_embedding = weights
            .get("text_model.embeddings.position_embedding.weight")
            .map(|b| {
                Tensor::from_host_bf16(b, [config.max_position_embeddings, config.hidden_size])
            })
            .transpose()
            .map_err(|e| SdxlError::Weights(e.to_string()))?;

        let loader = WeightLoader::from_host_bytes_map(weights, seed);
        let mut enc = Self::load(config, &loader).map_err(|e| SdxlError::Weights(e.to_string()))?;
        enc.host_token_embedding = host_token_embedding;
        enc.host_position_embedding = host_position_embedding;
        Ok(enc)
    }

    /// Execute the full CLIP text tower on `input_ids` (`1 <= input_ids.len() <= max_pos`).
    ///
    /// Returns:
    /// - `penultimate_hidden_state`: output of layer `N - 2` (before layer `N - 1` and
    ///   `final_layer_norm`), shape `[1, seq_len, hidden_size]`.
    /// - `last_hidden_state`: output of `final_layer_norm(layer_{N - 1})`,
    ///   shape `[1, seq_len, hidden_size]`.
    /// - `pooled_output`: `last_hidden_state[0, argmax(input_ids)]` (projected through
    ///   `text_projection.weight` when `with_projection == true`).
    pub fn forward(
        &self,
        ctx: &StepCtx,
        input_ids: &[u32],
    ) -> strassen::Result<ClipTextEncoderOutput> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.config.max_position_embeddings {
            return Err(strassen::Error::Config(format!(
                "CLIP input_ids length {seq_len} out of range 1..={}",
                self.config.max_position_embeddings
            )));
        }
        for (pos, &id) in input_ids.iter().enumerate() {
            if (id as usize) >= self.config.vocab_size {
                return Err(strassen::Error::Config(format!(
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
        let pooled_token_index = argmax_token_pos(input_ids);

        let penultimate_out = ctx.alloc([1, seq_len, hidden], DType::Bf16)?;
        let last_out = ctx.alloc([1, seq_len, hidden], DType::Bf16)?;
        let mut pooled_out = ctx.alloc([1, pooled_dim], DType::Bf16)?;

        self.inner.with_pinned(ctx, |enc| {
            ctx.scope(|s| {
                let mut buf_a = s.alloc([seq_len, hidden], DType::Bf16)?;
                let mut buf_b = s.alloc([seq_len, hidden], DType::Bf16)?;

                self.embed_tokens_into(s, enc, input_ids, &mut buf_a)?;

                let num_layers = enc.layers.len();
                let mut cur_is_a = true;
                for (layer_idx, layer) in enc.layers.iter().enumerate() {
                    if layer_idx + 1 == num_layers {
                        let pen_src = if cur_is_a { &buf_a } else { &buf_b };
                        let mut pen_dst = penultimate_out.view([seq_len, hidden])?;
                        nn::copy_into(s, pen_src, &mut pen_dst)?;
                    }
                    if cur_is_a {
                        layer.forward_into(s, &buf_a, &mut buf_b)?;
                    } else {
                        layer.forward_into(s, &buf_b, &mut buf_a)?;
                    }
                    cur_is_a = !cur_is_a;
                }

                let final_raw = if cur_is_a { &buf_a } else { &buf_b };
                let final_normed = enc.final_layer_norm.forward(s, final_raw)?;
                let mut last_dst = last_out.view([seq_len, hidden])?;
                nn::copy_into(s, &final_normed, &mut last_dst)?;

                let eos_row = final_normed.narrow(0, pooled_token_index, 1)?;
                if let Some(ref proj) = enc.text_projection {
                    proj.forward_into(s, &eos_row, &mut pooled_out)?;
                } else {
                    nn::copy_into(s, &eos_row, &mut pooled_out)?;
                }
                Ok(())
            })
        })?;

        Ok(ClipTextEncoderOutput {
            penultimate_hidden_state: penultimate_out,
            last_hidden_state: last_out,
            pooled_output: pooled_out,
            pooled_token_index,
        })
    }

    fn embed_tokens_into(
        &self,
        ctx: &StepCtx,
        enc: &ClipTextEncoderInner,
        input_ids: &[u32],
        out: &mut Tensor,
    ) -> strassen::Result<()> {
        let seq_len = input_ids.len();
        let hidden = self.config.hidden_size;

        // CUDA fast path (when backed by GPU weight region without host overrides):
        // gather token rows via zero-copy narrow + device-to-device cat, then add position slice.
        if ctx.engine().is_cuda()
            && self.host_token_embedding.is_none()
            && self.host_position_embedding.is_none()
        {
            return ctx.scope(|s| {
                let tok_table = enc.token_embedding.as_tensor();
                let mut rows = Vec::with_capacity(seq_len);
                for &id in input_ids {
                    rows.push(tok_table.narrow(0, id as usize, 1)?);
                }
                let row_refs: Vec<&Tensor> = rows.iter().collect();
                let mut embedded = nn::cat(s, &row_refs, 0)?;
                let pos_slice = enc.position_embedding.as_tensor().narrow(0, 0, seq_len)?;
                nn::add_in_place(s, &mut embedded, &pos_slice)?;
                nn::copy_into(s, &embedded, out)
            });
        }

        // CPU (or host-override) path: read each embedding table once, gather rows + add positions.
        let tok_src = self
            .host_token_embedding
            .as_ref()
            .unwrap_or_else(|| enc.token_embedding.as_tensor());
        let pos_src = self
            .host_position_embedding
            .as_ref()
            .unwrap_or_else(|| enc.position_embedding.as_tensor());

        let tok_vals = ctx.to_host_f32(tok_src)?;
        let pos_vals = ctx.to_host_f32(pos_src)?;
        let mut combined = Vec::with_capacity(seq_len * hidden);
        for (pos, &id) in input_ids.iter().enumerate() {
            let tok_row = &tok_vals[(id as usize) * hidden..(id as usize + 1) * hidden];
            let pos_row = &pos_vals[pos * hidden..(pos + 1) * hidden];
            for d in 0..hidden {
                combined.push(tok_row[d] + pos_row[d]);
            }
        }
        let shape = strassen::v1::tensor::DimVec::from_slice(&[seq_len, hidden])?;
        let host = f32_slice_to_host_tensor(&combined, shape, out.dtype())?;
        nn::copy_into(ctx, &host, out)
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

    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        ClipTextEncoder::load(self.config.clone(), &loader)
            .expect("valid ClipTextConfig manifest dry-run")
            .manifest
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }
}

// ============================================================================
// Dual-Tower Prompt Encoder & Zero-Unconditional CFG Helper (SdxlPromptEncoder)
// ============================================================================

/// Single-prompt dual-CLIP output before CFG batch concatenation.
#[derive(Debug)]
pub struct SdxlEncodedPrompt {
    /// Concatenated penultimate hidden states `[penultimate_1, penultimate_2]`,
    /// shape `[1, seq_len, hidden_1 + hidden_2]` (`[1, 77, 2048]` for SDXL).
    pub prompt_embeds: Tensor,
    /// Projected pooled embedding from `text_encoder_2`,
    /// shape `[1, projection_dim_2]` (`[1, 1280]` for SDXL).
    pub pooled_embeds: Tensor,
    /// EOS token position selected in `input_ids_2` for pooling.
    pub eos_pos_2: usize,
}

/// Complete CFG-ready SDXL conditioning produced by [`SdxlPromptEncoder::encode_for_cfg`].
#[derive(Debug)]
pub struct SdxlConditioning {
    /// Effective UNet batch size (`1` when `guidance <= 1.0`, `2` when `guidance > 1.0`).
    pub batch: usize,
    /// Prompt conditioning tensor:
    /// - `batch == 1`: `[1, seq_len, hidden_1 + hidden_2]` (positive prompt only)
    /// - `batch == 2`: `[2, seq_len, hidden_1 + hidden_2]` (`[negative; positive]`)
    pub prompt_embeds: Tensor,
    /// Pooled text conditioning tensor:
    /// - `batch == 1`: `[1, projection_dim_2]` (positive prompt only)
    /// - `batch == 2`: `[2, projection_dim_2]` (`[negative; positive]`)
    pub pooled_embeds: Tensor,
    /// True when `guidance > 1.0` and SDXL's zero-uncond rule emitted all-zero negative tensors
    /// without running CLIP on an empty/whitespace negative prompt.
    pub used_zero_uncond: bool,
    /// Number of dual-CLIP forward passes executed (`1` when `guidance <= 1.0` or negative prompt
    /// is empty/whitespace; `2` when `guidance > 1.0` with a non-empty negative prompt).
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
    /// Assemble a dual-tower SDXL prompt encoder and validate cross-tower compatibility.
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

    /// Combined cross-attention embedding width (`768 + 1280 = 2048` for SDXL).
    #[inline]
    pub fn prompt_embed_dim(&self) -> usize {
        self.text_encoder.config.hidden_size + self.text_encoder_2.config.hidden_size
    }

    /// Pooled embedding width from `text_encoder_2` (`1280` for SDXL).
    #[inline]
    pub fn pooled_embed_dim(&self) -> usize {
        self.text_encoder_2.config.projection_dim
    }

    /// Encode pre-tokenized `(input_ids_1, input_ids_2)` through both CLIP towers and concatenate
    /// `[penultimate_1, penultimate_2]` along the last axis.
    pub fn encode_token_ids(
        &self,
        ctx: &StepCtx,
        input_ids_1: &[u32],
        input_ids_2: &[u32],
    ) -> strassen::Result<SdxlEncodedPrompt> {
        if input_ids_1.len() != input_ids_2.len() {
            return Err(strassen::Error::Config(format!(
                "dual CLIP token length mismatch: tokenizer_1={} vs tokenizer_2={}",
                input_ids_1.len(),
                input_ids_2.len()
            )));
        }
        let seq_len = input_ids_1.len();
        let total_dim = self.prompt_embed_dim();
        let pooled_dim = self.pooled_embed_dim();

        let mut prompt_out = ctx.alloc([1, seq_len, total_dim], DType::Bf16)?;
        let mut pooled_out = ctx.alloc([1, pooled_dim], DType::Bf16)?;
        let mut eos_pos_2 = 0usize;

        ctx.scope(|s| {
            let out_1 = self.text_encoder.forward(s, input_ids_1)?;
            let out_2 = self.text_encoder_2.forward(s, input_ids_2)?;
            eos_pos_2 = out_2.pooled_token_index;

            let cat_embeds = nn::cat(
                s,
                &[
                    &out_1.penultimate_hidden_state,
                    &out_2.penultimate_hidden_state,
                ],
                2,
            )?;
            nn::copy_into(s, &cat_embeds, &mut prompt_out)?;
            nn::copy_into(s, &out_2.pooled_output, &mut pooled_out)
        })?;

        Ok(SdxlEncodedPrompt {
            prompt_embeds: prompt_out,
            pooled_embeds: pooled_out,
            eos_pos_2,
        })
    }

    /// Tokenize and encode a single prompt through both CLIP towers.
    pub fn encode_prompt(
        &self,
        ctx: &StepCtx,
        prompt: &str,
    ) -> strassen::Result<SdxlEncodedPrompt> {
        let tok = self.tokenizer_pair.encode(prompt);
        self.encode_token_ids(ctx, &tok.input_ids_1, &tok.input_ids_2)
    }

    /// Encode positive + optional negative prompt with SDXL's exact CFG & zero-unconditional rule:
    /// - `guidance <= 1.0`: skip the negative branch completely (`batch = 1`, 1 CLIP pass).
    /// - `guidance > 1.0` and `negative_prompt` is `None` or empty/whitespace: emit **all-zero**
    ///   `neg_prompt_embeds [1, seq_len, dim_1 + dim_2]` and `neg_pooled [1, projection_dim_2]`
    ///   without executing CLIP on `""` (`batch = 2`, 1 CLIP pass, `used_zero_uncond = true`).
    /// - `guidance > 1.0` and `negative_prompt` is non-empty: encode `negative_prompt` through
    ///   both CLIP towers and stack `[negative; positive]` (`batch = 2`, 2 CLIP passes).
    pub fn encode_for_cfg(
        &self,
        ctx: &StepCtx,
        prompt: &str,
        negative_prompt: Option<&str>,
        guidance: f32,
    ) -> strassen::Result<SdxlConditioning> {
        let pos = self.encode_prompt(ctx, prompt)?;
        if guidance <= 1.0 {
            return Ok(SdxlConditioning {
                batch: 1,
                prompt_embeds: pos.prompt_embeds,
                pooled_embeds: pos.pooled_embeds,
                used_zero_uncond: false,
                clip_passes_executed: 1,
            });
        }

        let seq_len = pos.prompt_embeds.dim(1)?;
        let total_dim = pos.prompt_embeds.dim(2)?;
        let pooled_dim = pos.pooled_embeds.dim(1)?;

        let neg_trimmed = negative_prompt.map(str::trim).filter(|s| !s.is_empty());
        let mut combined_prompt = ctx.alloc([2, seq_len, total_dim], DType::Bf16)?;
        let mut combined_pooled = ctx.alloc([2, pooled_dim], DType::Bf16)?;

        let (used_zero_uncond, clip_passes_executed) = ctx.scope(|s| {
            let (neg_prompt, neg_pooled, used_zero, passes) = if let Some(neg_text) = neg_trimmed {
                let neg = self.encode_prompt(s, neg_text)?;
                (neg.prompt_embeds, neg.pooled_embeds, false, 2usize)
            } else {
                let z_prompt = alloc_zero_bf16(s, [1, seq_len, total_dim])?;
                let z_pooled = alloc_zero_bf16(s, [1, pooled_dim])?;
                (z_prompt, z_pooled, true, 1usize)
            };

            let cat_p = nn::cat(s, &[&neg_prompt, &pos.prompt_embeds], 0)?;
            let cat_pl = nn::cat(s, &[&neg_pooled, &pos.pooled_embeds], 0)?;
            nn::copy_into(s, &cat_p, &mut combined_prompt)?;
            nn::copy_into(s, &cat_pl, &mut combined_pooled)?;
            Ok((used_zero, passes))
        })?;

        Ok(SdxlConditioning {
            batch: 2,
            prompt_embeds: combined_prompt,
            pooled_embeds: combined_pooled,
            used_zero_uncond,
            clip_passes_executed,
        })
    }
}

fn alloc_zero_bf16<const N: usize>(ctx: &StepCtx, shape: [usize; N]) -> strassen::Result<Tensor> {
    let numel: usize = shape.iter().copied().product();
    let zeros = vec![0u8; numel * 2];
    let host = Tensor::from_host_bf16(&zeros, shape)?;
    let mut dst = ctx.alloc(shape, DType::Bf16)?;
    nn::copy_into(ctx, &host, &mut dst)?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;

    fn load_sdxl_family_keys(component: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!("{}/../../tensorfs/families/sdxl.json", env!("CARGO_MANIFEST_DIR"));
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
        let manifest = ClipTextEncoderModel::new(cfg.clone()).weight_manifest();
        let mut map = BTreeMap::new();
        for (idx, w) in manifest.weights.iter().enumerate() {
            let numel = w.shape.numel().unwrap();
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
        assert_eq!(te2_model.config.expected_tensor_count(), CLIP_VIT_BIGG_TENSOR_COUNT);

        let mut te2_rust = BTreeMap::new();
        for t in &te2_expected {
            assert!(
                te2_rust.insert(t.key.clone(), t.shape.clone()).is_none(),
                "duplicate text_encoder_2 key: {}",
                t.key
            );
        }
        assert_eq!(te2_rust, te2_spec);

        // Verify ClipTextConfig::from_component infers both SDXL towers cleanly.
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
        let pair = SdxlClipTokenizerPair::from_vocab_and_merges(&vocab, &merges, &vocab, &merges)
            .unwrap();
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

        // Long prompt (> 75 body tokens) truncates cleanly to [bos, t_0..t_74, eos].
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
    fn quick_gelu_and_exact_gelu_erf_match_analytic_reference_and_differ_distinctly() {
        let xs = [-3.0_f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0];
        // High-precision analytic reference values for exact GELU(erf) and QuickGELU.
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
            let qg = quick_gelu_f32(x);
            let ge = gelu_erf_f32(x);
            assert!(
                (qg - ref_quick_gelu[i]).abs() < 1e-6,
                "QuickGELU({x}): got {qg}, expected {}",
                ref_quick_gelu[i]
            );
            assert!(
                (ge - ref_gelu_erf[i]).abs() < 1e-6,
                "GELU_erf({x}): got {ge}, expected {}",
                ref_gelu_erf[i]
            );
        }
        // QuickGELU and exact GELU(erf) must be meaningfully distinct at x = 1.0 (~0.00445 delta).
        assert!((quick_gelu_f32(1.0) - gelu_erf_f32(1.0)).abs() > 4e-3);

        // Extreme negative / positive inputs remain finite (no NaN/Inf from exp overflow).
        assert_eq!(quick_gelu_f32(-1000.0), 0.0);
        assert_eq!(gelu_erf_f32(-1000.0), 0.0);
        assert!((quick_gelu_f32(100.0) - 100.0).abs() < 1e-4);
        assert!((gelu_erf_f32(100.0) - 100.0).abs() < 1e-4);

        // Verify tensor-level apply_clip_activation in F32 on StepCtx.
        let ctx = StepCtx::new(1024 * 1024);
        let x_t = ctx.from_host_f32(&xs, [1, xs.len()]).unwrap();
        let qg_t = apply_clip_activation(&ctx, &x_t, ClipActivation::QuickGelu).unwrap();
        let ge_t = apply_clip_activation(&ctx, &x_t, ClipActivation::GeluErf).unwrap();
        let qg_out = ctx.to_host_f32(&qg_t).unwrap();
        let ge_out = ctx.to_host_f32(&ge_t).unwrap();
        for i in 0..xs.len() {
            assert!((qg_out[i] - ref_quick_gelu[i]).abs() < 1e-6);
            assert!((ge_out[i] - ref_gelu_erf[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn clip_causal_attention_blocks_future_token_leakage() {
        let cfg = tiny_clip_config(32, 8, 16, 32, 3, 4, ClipActivation::QuickGelu, false);
        let weights = deterministic_weight_map(&cfg, 0x101);
        let enc = ClipTextEncoder::load_from_host_bf16(cfg, weights, None, 11).unwrap();

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();

        let seq_a = [30u32, 7, 6, 13, 31, 31];
        let seq_b = [30u32, 7, 6, 9, 2, 31]; // identical for positions 0, 1, 2; differs at 3, 4, 5

        let out_a = enc.forward(&ctx, &seq_a).unwrap();
        let out_b = enc.forward(&ctx, &seq_b).unwrap();

        let pen_a = ctx.to_host_f32(&out_a.penultimate_hidden_state).unwrap();
        let pen_b = ctx.to_host_f32(&out_b.penultimate_hidden_state).unwrap();
        let last_a = ctx.to_host_f32(&out_a.last_hidden_state).unwrap();
        let last_b = ctx.to_host_f32(&out_b.last_hidden_state).unwrap();

        // Prefix positions 0..3 MUST be bit-identical (zero future-token leakage across 3 causal layers).
        let hidden = 16;
        assert_eq!(&pen_a[..3 * hidden], &pen_b[..3 * hidden]);
        assert_eq!(&last_a[..3 * hidden], &last_b[..3 * hidden]);

        // Suffix positions 3..6 MUST diverge because token 3 changed!
        let suffix_diff: f32 = last_a[3 * hidden..4 * hidden]
            .iter()
            .zip(last_b[3 * hidden..4 * hidden].iter())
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
        let down: Vec<f32> = (0..(rank * 16)).map(|i| ((i % 7) as f32 - 3.0) * 0.08).collect();
        let up: Vec<f32> = (0..(16 * rank)).map(|i| ((i % 5) as f32 - 2.0) * 0.09).collect();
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

        let base_enc =
            ClipTextEncoder::load_from_host_bf16(cfg.clone(), base_weights.clone(), None, 3)
                .unwrap();
        let baked_enc = ClipTextEncoder::load_from_host_bf16(
            cfg.clone(),
            base_weights,
            Some(&combined_loras),
            3,
        )
        .unwrap();

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx_plain = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let scoped = scope_loras_for_clip_tower(&combined_loras, "text_encoder_2").unwrap();
        let ctx_runtime_lora = StepCtx::with_engine(engine, 4 * 1024 * 1024)
            .unwrap()
            .with_loras(Arc::new(scoped));

        let out_base = base_enc.forward(&ctx_plain, &ids).unwrap();
        let out_baked = baked_enc.forward(&ctx_plain, &ids).unwrap();
        let out_runtime = base_enc.forward(&ctx_runtime_lora, &ids).unwrap();

        let base_pooled = ctx_plain.to_host_f32(&out_base.pooled_output).unwrap();
        let baked_pooled = ctx_plain.to_host_f32(&out_baked.pooled_output).unwrap();
        let runtime_pooled = ctx_runtime_lora.to_host_f32(&out_runtime.pooled_output).unwrap();

        // LoRA must meaningfully move the output relative to the unadapted base weights.
        let base_vs_baked: f32 = base_pooled
            .iter()
            .zip(baked_pooled.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(base_vs_baked > 1e-2, "LoRA baking had negligible effect: {base_vs_baked}");

        // Eager BF16 baked weights and runtime low-rank deltas must agree closely.
        for (a, b) in baked_pooled.iter().zip(runtime_pooled.iter()) {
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
        let tok_pair = SdxlClipTokenizerPair::from_vocab_and_merges(&vocab, &merges, &vocab, &merges)
            .unwrap()
            .with_max_len(max_len)
            .unwrap();

        let cfg1 = tiny_clip_config(vocab_size, max_len, 16, 32, 3, 4, ClipActivation::QuickGelu, false);
        let cfg2 = tiny_clip_config(vocab_size, max_len, 24, 48, 3, 4, ClipActivation::GeluErf, true);

        let w1 = deterministic_weight_map(&cfg1, 0x303);
        let w2 = deterministic_weight_map(&cfg2, 0x404);

        let te1 = ClipTextEncoder::load_from_host_bf16(cfg1.clone(), w1, None, 7).unwrap();
        let te2 = ClipTextEncoder::load_from_host_bf16(cfg2.clone(), w2, None, 9).unwrap();

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 8 * 1024 * 1024).unwrap();

        // 1. Verify penultimate hidden state is strictly distinct from final normalized layer!
        let tokenized = tok_pair.encode("a cat");
        assert_eq!(tokenized.eos_pos_2, 3);
        assert_eq!(tokenized.input_ids_2[3], 31);
        assert!(tokenized.input_ids_2[4..].iter().all(|&id| id == 0));

        let out1 = te1.forward(&ctx, &tokenized.input_ids_1).unwrap();
        let out2 = te2.forward(&ctx, &tokenized.input_ids_2).unwrap();

        let pen1 = ctx.to_host_f32(&out1.penultimate_hidden_state).unwrap();
        let last1 = ctx.to_host_f32(&out1.last_hidden_state).unwrap();
        let pen_vs_last_1: f32 = pen1.iter().zip(last1.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(pen_vs_last_1 > 1.0, "text_encoder penultimate must differ from final layer");

        let pen2 = ctx.to_host_f32(&out2.penultimate_hidden_state).unwrap();
        let last2 = ctx.to_host_f32(&out2.last_hidden_state).unwrap();
        let pen_vs_last_2: f32 = pen2.iter().zip(last2.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(pen_vs_last_2 > 1.0, "text_encoder_2 penultimate must differ from final layer");

        // Verify EOS-argmax pooling index matches `eos_pos_2` with `pad = 0`.
        assert_eq!(out2.pooled_token_index, 3);
        // Verify pooled_output equals `last_hidden_state[0, 3] @ text_projection.T` (not unprojected).
        let eos_hidden = &last2[3 * 24..4 * 24];
        let pooled2 = ctx.to_host_f32(&out2.pooled_output).unwrap();
        let proj_diff: f32 = eos_hidden.iter().zip(pooled2.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(proj_diff > 1e-1, "text_encoder_2 pooled output must apply text_projection");

        // 2. Assemble SdxlPromptEncoder and verify [1, max_len, dim1 + dim2] concat.
        let encoder = SdxlPromptEncoder::new(tok_pair, te1, te2).unwrap();
        assert_eq!(encoder.prompt_embed_dim(), 16 + 24);
        assert_eq!(encoder.pooled_embed_dim(), 24);

        let single = encoder.encode_prompt(&ctx, "a cat").unwrap();
        assert_eq!(single.prompt_embeds.shape(), &[1, max_len, 40]);
        assert_eq!(single.pooled_embeds.shape(), &[1, 24]);
        assert_eq!(single.eos_pos_2, 3);
        let single_vals = ctx.to_host_f32(&single.prompt_embeds).unwrap();
        for t in 0..max_len {
            assert_eq!(&single_vals[t * 40..t * 40 + 16], &pen1[t * 16..(t + 1) * 16]);
            assert_eq!(&single_vals[t * 40 + 16..(t + 1) * 40], &pen2[t * 24..(t + 1) * 24]);
        }

        // 3. CFG rule A: guidance <= 1.0 skips negative branch (batch = 1).
        let no_cfg = encoder.encode_for_cfg(&ctx, "a cat", Some("a dog"), 1.0).unwrap();
        assert_eq!(no_cfg.batch, 1);
        assert!(!no_cfg.used_zero_uncond);
        assert_eq!(no_cfg.clip_passes_executed, 1);
        assert_eq!(no_cfg.prompt_embeds.shape(), &[1, max_len, 40]);
        assert_eq!(no_cfg.pooled_embeds.shape(), &[1, 24]);
        assert_eq!(ctx.to_host_f32(&no_cfg.prompt_embeds).unwrap(), single_vals);

        // 4. CFG rule B: guidance > 1.0 with empty / whitespace negative prompt -> ALL-ZERO neg!
        for empty_neg in [None, Some(""), Some("   \t\n  ")] {
            let zero_cfg = encoder.encode_for_cfg(&ctx, "a cat", empty_neg, 7.0).unwrap();
            assert_eq!(zero_cfg.batch, 2);
            assert!(zero_cfg.used_zero_uncond);
            assert_eq!(zero_cfg.clip_passes_executed, 1);
            assert_eq!(zero_cfg.prompt_embeds.shape(), &[2, max_len, 40]);
            assert_eq!(zero_cfg.pooled_embeds.shape(), &[2, 24]);

            let p_vals = ctx.to_host_f32(&zero_cfg.prompt_embeds).unwrap();
            let pl_vals = ctx.to_host_f32(&zero_cfg.pooled_embeds).unwrap();
            let half_p = max_len * 40;
            assert!(
                p_vals[..half_p].iter().all(|&v| v == 0.0),
                "empty negative prompt must yield exact all-zero neg_prompt_embeds"
            );
            assert_eq!(&p_vals[half_p..], single_vals.as_slice());
            assert!(
                pl_vals[..24].iter().all(|&v| v == 0.0),
                "empty negative prompt must yield exact all-zero neg_pooled"
            );
            assert_eq!(&pl_vals[24..], pooled2.as_slice());
        }

        // 5. CFG rule C: guidance > 1.0 with non-empty negative prompt -> real CLIP encoding!
        let neg_single = encoder.encode_prompt(&ctx, "a dog").unwrap();
        let neg_vals = ctx.to_host_f32(&neg_single.prompt_embeds).unwrap();
        let neg_pl = ctx.to_host_f32(&neg_single.pooled_embeds).unwrap();

        let full_cfg = encoder.encode_for_cfg(&ctx, "a cat", Some("a dog"), 7.0).unwrap();
        assert_eq!(full_cfg.batch, 2);
        assert!(!full_cfg.used_zero_uncond);
        assert_eq!(full_cfg.clip_passes_executed, 2);
        let fp = ctx.to_host_f32(&full_cfg.prompt_embeds).unwrap();
        let fpl = ctx.to_host_f32(&full_cfg.pooled_embeds).unwrap();
        let half_p = max_len * 40;
        assert_eq!(&fp[..half_p], neg_vals.as_slice());
        assert_eq!(&fp[half_p..], single_vals.as_slice());
        assert_eq!(&fpl[..24], neg_pl.as_slice());
        assert_eq!(&fpl[24..], pooled2.as_slice());
        assert!(neg_vals.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn clip_text_encoder_synthetic_engine_forward_produces_finite_outputs() {
        let cfg = tiny_clip_config(32, 8, 16, 32, 2, 4, ClipActivation::QuickGelu, true);
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let enc = ClipTextEncoder::load(cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let out = enc.forward(&ctx, &[30, 5, 6, 31, 0, 0]).unwrap();
        assert_eq!(out.penultimate_hidden_state.shape(), &[1, 6, 16]);
        assert_eq!(out.last_hidden_state.shape(), &[1, 6, 16]);
        assert_eq!(out.pooled_output.shape(), &[1, 16]);
        assert_eq!(out.pooled_token_index, 3);
        assert!(ctx.to_host_f32(&out.penultimate_hidden_state).unwrap().iter().all(|v| v.is_finite()));
        assert!(ctx.to_host_f32(&out.pooled_output).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn causal_sdpa_fallback_matches_strassen_attention_exactly() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();
        let (b, seq, heads, hd) = (1usize, 6usize, 4usize, 8usize);
        let numel = b * seq * heads * hd;
        let q_f32: Vec<f32> = (0..numel).map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.1).collect();
        let k_f32: Vec<f32> = (0..numel).map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.1).collect();
        let v_f32: Vec<f32> = (0..numel).map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.1).collect();

        let q = ctx.from_host_f32(&q_f32, [b, seq, heads, hd]).unwrap();
        let k = ctx.from_host_f32(&k_f32, [b, seq, heads, hd]).unwrap();
        let v = ctx.from_host_f32(&v_f32, [b, seq, heads, hd]).unwrap();

        let attn = Attention::new(heads, hd);
        let ref_t = attn
            .forward(
                &ctx,
                &q,
                &k,
                &v,
                AttnSpec::new()
                    .with_causal(true)
                    .with_ulysses(UlyssesMode::Disabled),
            )
            .unwrap();
        let fb_t = causal_sdpa_fallback(&ctx, &q, &k, &v, heads, hd).unwrap();
        let ref_vals = ctx.to_host_f32(&ref_t).unwrap();
        let fb_vals = ctx.to_host_f32(&fb_t).unwrap();
        for (a, b) in ref_vals.iter().zip(fb_vals.iter()) {
            assert!((a - b).abs() < 1e-6, "causal fallback {b} != nn::Attention {a}");
        }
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
        assert_eq!(te1.deltas_for("text_model.encoder.layers.0.self_attn.q_proj").len(), 1);
        assert!(te1.deltas_for("text_projection").is_empty());
        assert!(te1.deltas_for("2.text_model.encoder.layers.0.self_attn.q_proj").is_empty());
        assert!(te1.deltas_for("down_blocks.1.attentions.0.proj_in").is_empty());

        let te2 = scope_loras_for_clip_tower(&combined, "text_encoder_2").unwrap();
        assert_eq!(te2.deltas_for("text_model.encoder.layers.0.self_attn.q_proj").len(), 1);
        assert_eq!(te2.deltas_for("text_projection").len(), 1);
        assert!(te2.deltas_for("down_blocks.1.attentions.0.proj_in").is_empty());
    }

    #[test]
    fn clip_bpe_tokenizer_matches_transformers_golden_ids_for_punct_digits_contractions_and_tags() {
        let assets_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../e2e/cpu/tiny/assets/sdxl");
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
            assert_eq!(
                &enc.input_ids_1[1..body_end],
                expected_body,
                "CLIP-1 body IDs mismatch for {prompt:?}"
            );
            assert_eq!(
                &enc.input_ids_2[1..body_end],
                expected_body,
                "CLIP-2 body IDs mismatch for {prompt:?}"
            );
            assert_eq!(enc.input_ids_1[body_end], CLIP_EOS_TOKEN_ID);
            assert_eq!(enc.input_ids_2[body_end], CLIP_EOS_TOKEN_ID);
            assert_eq!(enc.eos_pos_2, body_end);
            assert!(enc.input_ids_1[body_end + 1..].iter().all(|&id| id == CLIP_1_PAD_TOKEN_ID));
            assert!(enc.input_ids_2[body_end + 1..].iter().all(|&id| id == CLIP_2_PAD_TOKEN_ID));
        }

        // Case-insensitivity & whitespace cleaning match `whitespace_clean(text).lower()`.
        let noisy = pair.encode("  A  Cat,   SITTING\ton\na MAT.  ");
        let clean = pair.encode("a cat, sitting on a mat.");
        assert_eq!(noisy.input_ids_1, clean.input_ids_1);
        assert_eq!(noisy.input_ids_2, clean.input_ids_2);
    }
}
