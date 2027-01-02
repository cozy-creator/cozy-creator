//! Structured role-scoped text & multimodal conditioning (`Tap`, `Taps`, `TextEncode<'a>`,
//! `Encoded<'r>`, `TextMeta`, `TextEncoderRole`) (`API-REVISION.md` A10, `f0fb08ccc` §4).
//!
//! Preserves linked `&'static Lm` models, ordered multimodal `Media` inputs, mixed ordered `Taps`,
//! attention masks, image-position spans/masks, pooled outputs, and multi-layer hidden states.
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use cozytensors::sha256::Sha256;
use serde::{Deserialize, Serialize};

use crate::author::facade::Tensor;
use crate::author::host_tensor::HostTensor;
use crate::author::llm::{Lm, Media};
use crate::author::media::ArtifactStore;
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

/// One upstream hidden-state tap site (`f0fb08ccc` §4).
///
/// Uses zero-based block indices (`BlockOut(i)` = upstream `l_out` at `i`, `AfterMedia(i)` =
/// post-DeepStack output at `i`, `PreFinalNorm` = input of final norm, `FinalNorm` = output of
/// final norm, `Named(name, layer)` = explicit upstream `ops.tap` site).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tap {
    Embedding,
    BlockOut(u32),
    AfterMedia(u32),
    PreFinalNorm,
    FinalNorm,
    Named(&'static str, Option<u32>),
}

/// Nonempty, ordered, mixed hidden-state tap selection & packing rule (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Taps {
    pub ordered: Vec<Tap>,
    pub pack: LayerPack,
}

impl Taps {
    /// Construct an ordered mixed tap list with explicit packing rule.
    pub fn new(ordered: Vec<Tap>, pack: LayerPack) -> Self {
        Self { ordered, pack }
    }

    /// Select a single tap site.
    pub fn single(tap: Tap) -> Self {
        Self {
            ordered: vec![tap],
            pack: LayerPack::Concat,
        }
    }

    /// Select only [`Tap::FinalNorm`].
    pub fn final_norm() -> Self {
        Self::single(Tap::FinalNorm)
    }

    /// Select only [`Tap::PreFinalNorm`].
    pub fn pre_final_norm() -> Self {
        Self::single(Tap::PreFinalNorm)
    }

    /// Select an ordered list of zero-based block outputs (`Tap::BlockOut(i)`).
    pub fn layers(ids: impl IntoIterator<Item = u32>, pack: LayerPack) -> Self {
        Self {
            ordered: ids.into_iter().map(Tap::BlockOut).collect(),
            pack,
        }
    }
}

impl Default for Taps {
    fn default() -> Self {
        Self::final_norm()
    }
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
/// `req.encode_text(role, &spec)` (`f0fb08ccc` §4, `cr-445`).
#[derive(Debug, Clone, PartialEq)]
pub struct TextEncode<'a> {
    pub model: &'static Lm,
    pub text: &'a str,
    pub media: &'a [Media],
    pub template: Template<'a>,
    pub taps: Taps,
    pub special: SpecialTokens,
    pub drop_prefix: u32,
    pub pad_to: Option<u32>,
    pub max_tokens: Option<u32>,
    pub overflow: Overflow,
    /// Characters that are read one by one, whatever the tokenizer would join them to.
    pub alone: &'static [(char, char)],
    /// See [`with_inputs_whole`](Self::with_inputs_whole).
    pub inputs_whole: bool,
    /// See [`with_before`](Self::with_before).
    pub before: &'a [&'a str],
}

impl<'a> TextEncode<'a> {
    /// Construct a chat-templated encoding request with default `FinalNorm` tap and no media.
    pub fn chat(model: &'static Lm, text: &'a str) -> Self {
        Self {
            model,
            text,
            media: &[],
            template: Template::Chat {
                system: None,
                drop_system: false,
            },
            taps: Taps::final_norm(),
            special: SpecialTokens {
                add_special: true,
                parse_special: false,
            },
            drop_prefix: 0,
            pad_to: None,
            max_tokens: None,
            overflow: Overflow::Truncate,
            alone: &[],
            inputs_whole: false,
            before: &[],
        }
    }

    /// Construct a raw (non-chat-templated) encoding request.
    pub fn raw(model: &'static Lm, text: &'a str) -> Self {
        Self {
            model,
            text,
            media: &[],
            template: Template::Raw,
            taps: Taps::final_norm(),
            special: SpecialTokens {
                add_special: true,
                parse_special: false,
            },
            drop_prefix: 0,
            pad_to: None,
            max_tokens: None,
            overflow: Overflow::Truncate,
            alone: &[],
            inputs_whole: false,
            before: &[],
        }
    }

    pub fn with_media(mut self, media: &'a [Media]) -> Self {
        self.media = media;
        self
    }

    pub fn with_system(mut self, system: &'a str, drop_system: bool) -> Self {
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

    pub fn with_special(mut self, add_special: bool, parse_special: bool) -> Self {
        self.special = SpecialTokens {
            add_special,
            parse_special,
        };
        self
    }

    pub fn with_drop_prefix(mut self, drop_prefix: u32) -> Self {
        self.drop_prefix = drop_prefix;
        self
    }

    pub fn with_pad_to(mut self, pad_to: u32) -> Self {
        self.pad_to = Some(pad_to);
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_overflow(mut self, overflow: Overflow) -> Self {
        self.overflow = overflow;
        self
    }

    /// Every character of these ranges is split off by itself before the tokenizer's own rule, as an extra `Split(…, "isolated")` in
    /// front of a Hugging Face pre-tokenizer does.
    pub fn with_chars_alone(mut self, ranges: &'static [(char, char)]) -> Self {
        self.alone = ranges;
        self
    }

    /// `text` in the pieces that the tokenizer reads apart.
    pub(crate) fn pieces(&self) -> impl Iterator<Item = &'a str> {
        let alone = self.alone;
        let is_alone = move |c: char| alone.iter().any(|(from, to)| (*from..=*to).contains(&c));
        let mut rest = self.text;
        std::iter::from_fn(move || {
            let first = rest.chars().next()?;
            let end = if is_alone(first) { first.len_utf8() } else { rest.find(is_alone).unwrap_or(rest.len()) };
            let (piece, after) = rest.split_at(end);
            rest = after;
            Some(piece)
        })
    }

    /// What is read before a raw text, each piece apart from the next and from the text. Only the text's own tokens give features.
    pub fn with_before(mut self, pieces: &'a [&'a str]) -> Self {
        self.before = pieces;
        self
    }

    /// A checkpoint in one of ggml's formats multiplies without rounding what goes in: nearer to the model in 16 bits than ggml's own
    /// product. The card needs room to unpack the largest matrix. Other formats aren't touched.
    pub fn with_inputs_whole(mut self) -> Self {
        self.inputs_whole = true;
        self
    }

    /// Exact ordered content digests of all attached reference media items.
    /// Swapping `media[0]` and `media[1]` changes both `reference_digests()` and
    /// `conditioning_digest(...)` (`cr-444` Spec #2).
    pub fn reference_digests(&self) -> Vec<[u8; 32]> {
        self.media.iter().map(Media::content_digest).collect()
    }

    /// Canonical SHA-256 conditioning cache key over role, model identity, backend identity, text,
    /// ordered media, template, ordered taps, special tokens, padding, and overflow policy.
    pub fn conditioning_digest(&self, role: &str, backend_id: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"strassen.text_encode/2:");
        h.update(&(self.model.semantic_id() as u64).to_le_bytes());
        h.update(&(role.len() as u64).to_le_bytes());
        h.update(role.as_bytes());
        h.update(&(backend_id.len() as u64).to_le_bytes());
        h.update(backend_id.as_bytes());
        h.update(&(self.text.len() as u64).to_le_bytes());
        h.update(self.text.as_bytes());
        for (from, to) in self.alone {
            h.update(&[u32::from(*from).to_le_bytes(), u32::from(*to).to_le_bytes()].concat());
        }
        h.update(&(self.media.len() as u64).to_le_bytes());
        for (idx, item) in self.media.iter().enumerate() {
            h.update(&(idx as u64).to_le_bytes());
            let kind_tag: u8 = match item {
                Media::Image(_) => 0,
                Media::Video { .. } => 1,
                Media::Audio(_) => 2,
            };
            h.update(&[kind_tag]);
            h.update(&item.content_digest());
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
        h.update(&[self.taps.pack as u8]);
        h.update(&(self.taps.ordered.len() as u64).to_le_bytes());
        for tap in &self.taps.ordered {
            match tap {
                Tap::Embedding => h.update(&[0u8]),
                Tap::BlockOut(i) => {
                    h.update(&[1u8]);
                    h.update(&i.to_le_bytes());
                }
                Tap::AfterMedia(i) => {
                    h.update(&[2u8]);
                    h.update(&i.to_le_bytes());
                }
                Tap::PreFinalNorm => h.update(&[3u8]),
                Tap::FinalNorm => h.update(&[4u8]),
                Tap::Named(name, layer) => {
                    h.update(&[5u8]);
                    h.update(&(name.len() as u64).to_le_bytes());
                    h.update(name.as_bytes());
                    match layer {
                        Some(l) => {
                            h.update(&[1u8]);
                            h.update(&l.to_le_bytes());
                        }
                        None => h.update(&[0u8]),
                    }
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
        if self.inputs_whole {
            h.update(b"inputs whole");
        }
        for piece in self.before {
            h.update(b"before");
            h.update(&(piece.len() as u64).to_le_bytes());
            h.update(piece.as_bytes());
        }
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

/// Host-only role for a separately mounted encoder or an external provider.
/// Direct encoders use the active session without going through this bridge.
pub trait TextEncoderRole: Send + Sync {
    /// Canonical backend identity included in conditioning cache keys & receipts.
    fn backend_id(&self) -> &str;

    /// Legacy advisory metadata. Never used to reserve, allocate or evict.
    fn required_vram_bytes(&self) -> u64 {
        0
    }

    /// Only a native encoder submitting a concrete plan needs the borrow.
    #[doc(hidden)]
    fn encode_scoped(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        artifacts: &ArtifactStore,
        _parent: Option<&mut super::session::EncoderParent<'_>>,
    ) -> AuthorResult<EncodedHostOutput> {
        self.encode(role, spec, artifacts)
    }

    #[doc(hidden)]
    fn encode_batch_scoped(
        &self,
        role: &str,
        specs: &[TextEncode<'_>],
        artifacts: &ArtifactStore,
        _parent: Option<&mut super::session::EncoderParent<'_>>,
    ) -> AuthorResult<Vec<EncodedHostOutput>> {
        self.encode_batch(role, specs, artifacts)
    }

    /// Encode a single prompt + ordered media handles into structured host tensors & metadata.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_named_characters_are_read_by_themselves() {
        static MODEL: Lm = Lm { forward: |_, _, _, _| unreachable!("nothing is computed"), media: None, draft: None, chat_dialect: None };
        let pieces = |spec: TextEncode<'static>| spec.pieces().collect::<Vec<_>>();
        assert_eq!(pieces(TextEncode::raw(&MODEL, "At 10 he runs.")), ["At 10 he runs."]);
        let alone = TextEncode::raw(&MODEL, "At 10 é runs").with_chars_alone(&[('0', '9'), ('é', 'é')]);
        assert_eq!(pieces(alone), ["At ", "1", "0", " ", "é", " runs"]);
    }
}
