//! CLIP ViT-L/14 text encoder (`CLIPTextModel`, 196 tensors) and BPE tokenizer for Kandinsky 6.0's
//! `text_encoder_2` / `tokenizer_2` pooled 768-dim text embeddings (`pooler_output`), delegating
//! cleanly to [`strassen_components::clip::ClipTextEncoder`] (zero duplicated encoder layers).
//!
//! Supports both Diffusers bare keys (`embeddings.*`, `encoder.layers.*`, `final_layer_norm.*`)
//! and full-CLIP prefixed keys (`text_model.embeddings.*`, `text_model.encoder.layers.*`,
//! `text_model.final_layer_norm.*`), strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::ctx::StepCtx;
use strassen::tensor::Tensor;
use strassen::weights::{WeightLoader, WeightManifest};
use strassen_components::clip::{
    ClipActivation, ClipTextConfig as SharedClipTextConfig,
    ClipTextEncoder as SharedClipTextEncoder,
};
pub use strassen_components::clip::{
    CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID, CLIP_MAX_SEQUENCE_LENGTH, ClipTokenizer,
};
use tensorfs::format::Component;

use crate::{Kandinsky6Error, Result};

/// Exact safetensors key count of CLIP ViT-L/14 `CLIPTextModel`.
pub const CLIP_VIT_L_TENSOR_COUNT: usize = 196;

/// Configuration for CLIP ViT-L/14 (`text_encoder_2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    /// Optional prefix (`""` for Diffusers `CLIPTextModel`, `"text_model."` for full CLIP).
    pub key_prefix: String,
}

impl Default for ClipTextConfig {
    fn default() -> Self {
        Self::vit_l_14()
    }
}

impl ClipTextConfig {
    pub fn vit_l_14() -> Self {
        Self {
            vocab_size: 49_408,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            layer_norm_eps: 1e-5,
            key_prefix: String::new(),
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            vocab_size: 64,
            hidden_size: 12,
            intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            layer_norm_eps: 1e-5,
            key_prefix: String::new(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::vit_l_14();
        let json: Value = serde_json::from_slice(&tensorfs::format::config_json(&component.config))
            .unwrap_or_else(|_| Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("vocab_size") {
            cfg.vocab_size = v;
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
        }
        if let Some(v) = get_usize("max_position_embeddings") {
            cfg.max_position_embeddings = v;
        }
        if let Some(eps) = json.get("layer_norm_eps").and_then(Value::as_f64) {
            cfg.layer_norm_eps = eps as f32;
        }
        if component
            .tensors
            .iter()
            .any(|t| t.key.starts_with("text_model."))
        {
            cfg.key_prefix = "text_model.".to_owned();
        }
        Ok(cfg)
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    fn to_shared(&self) -> SharedClipTextConfig {
        SharedClipTextConfig {
            vocab_size: self.vocab_size,
            max_position_embeddings: self.max_position_embeddings,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            layer_norm_eps: self.layer_norm_eps,
            activation: ClipActivation::QuickGelu,
            with_projection: false,
            projection_dim: self.hidden_size,
            key_prefix: self.key_prefix.clone(),
        }
    }
}

/// Kandinsky 6.0 CLIP ViT-L/14 text encoder returning `[B, 768]` `pooler_output`.
pub struct ClipTextEncoder {
    config: ClipTextConfig,
    inner: SharedClipTextEncoder,
}

impl ClipTextEncoder {
    pub fn load(config: &ClipTextConfig, w: WeightLoader) -> Result<Self> {
        let inner =
            SharedClipTextEncoder::load(config.to_shared(), &w).map_err(Kandinsky6Error::from)?;
        Ok(Self {
            config: config.clone(),
            inner,
        })
    }

    pub fn config(&self) -> &ClipTextConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        self.inner.manifest()
    }

    /// Run CLIP ViT-L/14 on `input_ids` (`[B][S]`, `S <= max_position_embeddings`) and return
    /// `(last_hidden_state [B, S, D], pooler_output [B, D])` where `pooler_output` is gathered at
    /// the EOS token position (`eos_positions[b]`, or `first_eos_or_argmax(input_ids[b])` when `None`).
    pub fn forward(
        &self,
        ctx: &StepCtx,
        input_ids: &[Vec<u32>],
        eos_positions: Option<&[usize]>,
    ) -> Result<(Tensor, Tensor)> {
        if input_ids.is_empty() {
            return Err(Kandinsky6Error::Config(
                "CLIP input_ids batch cannot be empty".into(),
            ));
        }
        let seq = input_ids[0].len();
        if seq == 0 || seq > self.config.max_position_embeddings {
            return Err(Kandinsky6Error::Config(format!(
                "CLIP sequence length ({seq}) must be in 1..={}",
                self.config.max_position_embeddings
            )));
        }
        let resolved_eos: Vec<usize> = input_ids
            .iter()
            .enumerate()
            .map(|(b, ids)| {
                eos_positions
                    .and_then(|p| p.get(b).copied())
                    .unwrap_or_else(|| first_eos_or_argmax(ids))
                    .min(seq - 1)
            })
            .collect();
        let slices: Vec<&[u32]> = input_ids.iter().map(Vec::as_slice).collect();
        let out = self
            .inner
            .forward(ctx, &slices, Some(&resolved_eos))
            .map_err(Kandinsky6Error::from)?;
        Ok((out.last_hidden_state, out.pooled_output))
    }
}

/// Locate the first EOS (`49407`) or argmax token position (matches HuggingFace `CLIPTextModel` pooling).
#[inline]
pub fn first_eos_or_argmax(input_ids: &[u32]) -> usize {
    if let Some(pos) = input_ids.iter().position(|&id| id == CLIP_EOS_TOKEN_ID) {
        return pos;
    }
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
