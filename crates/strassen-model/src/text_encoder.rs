//! Text-encoder service trait exposed on [`crate::RunCtx::text_encoder`] so `cr-401` wires
//! native Strassen text encoders through `RunCtx` instead of `*_app.rs`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};

/// Model-agnostic text-encoding request issued by a [`crate::ModelPlugin`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEncodeRequest {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    pub max_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_indices: Vec<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
}

impl TextEncodeRequest {
    pub fn new(prompt: impl Into<String>, max_tokens: usize) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            max_tokens,
            layer_indices: Vec::new(),
            system_prompt: None,
        }
    }

    pub fn with_negative_prompt(mut self, negative: impl Into<String>) -> Self {
        self.negative_prompt = Some(negative.into());
        self
    }

    pub fn with_layer_indices(mut self, layers: Vec<i32>) -> Self {
        self.layer_indices = layers;
        self
    }
}

/// Encoded prompt embeddings returned by [`TextEncoderService::encode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextEncodeOutput {
    pub hidden_states: Vec<f32>,
    pub shape: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_mask: Option<Vec<u8>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooled: Option<Vec<f32>>,
    pub token_count: usize,
}

/// Abstract text-encoder provider injected into [`crate::RunCtx`].
pub trait TextEncoderService: Send + Sync {
    /// Encode `req` into floating-point hidden states (+ optional mask / pooled vector).
    fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput>;

    /// Whether this backend supports multi-layer hidden-state extraction (`layer_indices`).
    fn supports_layer_extraction(&self) -> bool {
        false
    }
}

/// Default placeholder text encoder returning a clear error when no encoder is attached.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullTextEncoder;

impl TextEncoderService for NullTextEncoder {
    fn encode(&self, _req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
        Err(ModelError::TextEncoder(
            "no text encoder is wired into RunCtx".into(),
        ))
    }
}
