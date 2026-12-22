//! Structured role-scoped text & multimodal conditioning (`TextEncode<'a>`, `Encoded<'r>`,
//! `TextMeta`, `TextEncoderRole`) (`API-REVISION.md` A10, `cr-444` Spec #2).
//!
//! Preserves exact ordered reference handles, attention masks, image-position spans/masks,
//! pooled outputs, and multi-layer hidden states. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use cozytensors::sha256::Sha256;
use serde::{Deserialize, Serialize};

use crate::author::facade::Tensor;
use crate::author::host_tensor::HostTensor;
use crate::author::media::{ArtifactStore, Image};
use crate::author::net::AuthorResult;

/// Chat / prompt template convention for [`TextEncode`] (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Template<'a> {
    Raw,
    Chat {
        system: Option<&'a str>,
        drop_system: bool,
    },
}

/// Multi-layer hidden state packing convention (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerPack {
    Concat,
    Stack,
    Interleaved,
}

/// Requested hidden-state extraction taps (`API-REVISION.md` A10).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Taps {
    Final,
    FinalNorm,
    PreFinalNorm,
    Layers { ids: Vec<i32>, pack: LayerPack },
}

/// Special-token tokenization flags (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub add_special: bool,
    pub parse_special: bool,
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            add_special: true,
            parse_special: false,
        }
    }
}

/// Token-budget overflow policy (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Overflow {
    #[default]
    Truncate,
    Fail,
}

/// Package-declared text/multimodal encoding specification passed to
/// `req.encode_text(role, &spec)` (`API-REVISION.md` A10, `cr-444` Spec #2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextEncode<'a> {
    pub text: &'a str,
    pub images: &'a [Image],
    pub template: Template<'a>,
    pub taps: Taps,
    pub special: SpecialTokens,
    pub drop_prefix: u32,
    pub pad_to: Option<u32>,
    pub max_tokens: Option<u32>,
    pub overflow: Overflow,
}

impl<'a> TextEncode<'a> {
    /// Construct a chat-templated encoding request with default taps and no reference images.
    pub const fn chat(text: &'a str) -> Self {
        Self {
            text,
            images: &[],
            template: Template::Chat {
                system: None,
                drop_system: false,
            },
            taps: Taps::Final,
            special: SpecialTokens {
                add_special: true,
                parse_special: false,
            },
            drop_prefix: 0,
            pad_to: None,
            max_tokens: None,
            overflow: Overflow::Truncate,
        }
    }

    /// Construct a raw (non-chat-templated) encoding request.
    pub const fn raw(text: &'a str) -> Self {
        Self {
            text,
            images: &[],
            template: Template::Raw,
            taps: Taps::Final,
            special: SpecialTokens {
                add_special: true,
                parse_special: false,
            },
            drop_prefix: 0,
            pad_to: None,
            max_tokens: None,
            overflow: Overflow::Truncate,
        }
    }

    pub const fn with_images(mut self, images: &'a [Image]) -> Self {
        self.images = images;
        self
    }

    pub const fn with_system(mut self, system: &'a str, drop_system: bool) -> Self {
        self.template = Template::Chat {
            system: Some(system),
            drop_system,
        };
        self
    }

    pub fn with_taps(mut self, taps: Taps) -> Self {
        self.taps = taps;
        self
    }

    pub const fn with_special(mut self, add_special: bool, parse_special: bool) -> Self {
        self.special = SpecialTokens {
            add_special,
            parse_special,
        };
        self
    }

    pub const fn with_drop_prefix(mut self, drop_prefix: u32) -> Self {
        self.drop_prefix = drop_prefix;
        self
    }

    pub const fn with_pad_to(mut self, pad_to: u32) -> Self {
        self.pad_to = Some(pad_to);
        self
    }

    pub const fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub const fn with_overflow(mut self, overflow: Overflow) -> Self {
        self.overflow = overflow;
        self
    }

    /// Exact ordered content digests of all attached reference images.
    /// Swapping `images[0]` and `images[1]` changes both `reference_digests()` and
    /// `conditioning_digest(...)` (`cr-444` Spec #2).
    pub fn reference_digests(&self) -> Vec<[u8; 32]> {
        self.images.iter().map(Image::content_digest).collect()
    }

    /// Canonical SHA-256 conditioning cache key over role, backend identity, text, ordered
    /// references, template, taps, special tokens, padding, and overflow policy.
    pub fn conditioning_digest(&self, role: &str, backend_id: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"strassen.text_encode/1:");
        h.update(&(role.len() as u64).to_le_bytes());
        h.update(role.as_bytes());
        h.update(&(backend_id.len() as u64).to_le_bytes());
        h.update(backend_id.as_bytes());
        h.update(&(self.text.len() as u64).to_le_bytes());
        h.update(self.text.as_bytes());
        h.update(&(self.images.len() as u64).to_le_bytes());
        for (idx, img) in self.images.iter().enumerate() {
            h.update(&(idx as u64).to_le_bytes());
            h.update(&img.content_digest());
            h.update(&img.width().to_le_bytes());
            h.update(&img.height().to_le_bytes());
        }
        match self.template {
            Template::Raw => h.update(&[0u8]),
            Template::Chat {
                system,
                drop_system,
            } => {
                h.update(&[1u8, u8::from(drop_system)]);
                if let Some(sys) = system {
                    h.update(&(sys.len() as u64).to_le_bytes());
                    h.update(sys.as_bytes());
                } else {
                    h.update(&0u64.to_le_bytes());
                }
            }
        }
        match &self.taps {
            Taps::Final => h.update(&[0u8]),
            Taps::FinalNorm => h.update(&[1u8]),
            Taps::PreFinalNorm => h.update(&[2u8]),
            Taps::Layers { ids, pack } => {
                h.update(&[3u8, *pack as u8]);
                h.update(&(ids.len() as u64).to_le_bytes());
                for &id in ids {
                    h.update(&id.to_le_bytes());
                }
            }
        }
        h.update(&[
            u8::from(self.special.add_special),
            u8::from(self.special.parse_special),
        ]);
        h.update(&self.drop_prefix.to_le_bytes());
        h.update(&self.pad_to.unwrap_or(0).to_le_bytes());
        h.update(&self.max_tokens.unwrap_or(0).to_le_bytes());
        h.update(&[self.overflow as u8]);
        h.finish()
    }
}

/// Per-token modality tag carried on [`TextMeta::kinds`] (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenKind {
    Text,
    Vision,
    Special,
    Pad,
}

/// Contiguous vision-token span corresponding to one ordered reference image (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageSpan {
    pub image_index: usize,
    pub start_token: usize,
    pub token_count: usize,
}

/// Bounded host metadata returned alongside encoded hidden-state tensors (`API-REVISION.md` A10,
/// `cr-444` Spec #2).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TextMeta {
    pub token_count: usize,
    pub effective_prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_spans: Vec<ImageSpan>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kinds: Vec<TokenKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_pad_mask: Option<Vec<bool>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reference_digests: Vec<[u8; 32]>,
    pub conditioning_digest: [u8; 32],
    pub backend_id: String,
}

impl TextMeta {
    /// Derive contiguous [`ImageSpan`] runs from a boolean `<|image_pad|>` token mask.
    pub fn spans_from_image_pad_mask(mask: &[bool]) -> Vec<ImageSpan> {
        let mut spans = Vec::new();
        let mut idx = 0usize;
        let mut img_idx = 0usize;
        while idx < mask.len() {
            if mask[idx] {
                let start = idx;
                while idx < mask.len() && mask[idx] {
                    idx += 1;
                }
                spans.push(ImageSpan {
                    image_index: img_idx,
                    start_token: start,
                    token_count: idx - start,
                });
                img_idx += 1;
            } else {
                idx += 1;
            }
        }
        spans
    }
}

/// Structured conditioning result returned by `req.encode_text(role, &spec)` (`API-REVISION.md` A10,
/// `cr-444` Spec #2).
///
/// Preserves hidden states, multi-layer outputs, attention mask, pooled vector, and bounded
/// token/image-span metadata on device.
#[derive(Debug, Clone)]
pub struct Encoded<'r> {
    pub hidden: Tensor<'r>,
    pub layers: Vec<Tensor<'r>>,
    pub mask: Option<Tensor<'r>>,
    pub pooled: Option<Tensor<'r>>,
    pub meta: TextMeta,
}

/// Host-side encoded conditioning bundle imported into request-scoped device [`Tensor<'r>`]
/// handles by [`crate::author::facade::SessionRequestHost`] (NEVER exported in `strassen::prelude`).
#[derive(Debug, Clone)]
pub struct EncodedHostOutput {
    pub hidden: HostTensor,
    pub layers: Vec<HostTensor>,
    pub mask: Option<HostTensor>,
    pub pooled: Option<HostTensor>,
    pub meta: TextMeta,
}

/// Host-side role-bound text/multimodal encoder service backing `Request::encode_text` &
/// `Request::encode_texts` (NEVER exported in `strassen::prelude`).
pub trait TextEncoderRole: Send + Sync {
    /// Canonical backend identity included in conditioning cache keys & receipts (e.g. `"cozy-llama"`, `"strassen-llm"`).
    fn backend_id(&self) -> &str;

    /// Encode a single prompt + ordered reference handles into structured host tensors & metadata.
    fn encode(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        artifacts: &ArtifactStore,
    ) -> AuthorResult<EncodedHostOutput>;

    /// Encode a batch of requests inside one encoder session window.
    fn encode_batch(
        &self,
        role: &str,
        specs: &[TextEncode<'_>],
        artifacts: &ArtifactStore,
    ) -> AuthorResult<Vec<EncodedHostOutput>> {
        specs
            .iter()
            .map(|s| self.encode(role, s, artifacts))
            .collect()
    }
}
