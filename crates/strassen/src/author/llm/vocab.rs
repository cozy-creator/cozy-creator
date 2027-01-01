use std::sync::{Arc, OnceLock};

use cozytensors::sha256::Sha256;
use serde::{Deserialize, Serialize};

use crate::author::json_schema::{JsonSchema, Refused};
use crate::author::media::{Artifact, Audio, Bounded, Image, Video};
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::text::TokenKind;
use crate::author::tool_calls::{Calls, Tools};

use super::{MediaLayout, PrefixMediaSpan};

// ============================================================================
// Caller Vocabulary (`Tokens`, `Media`, `Chat`, `GenerateOptions`, `Generated`)
// ============================================================================

/// Multimodal media handle passed in [`TextEncode::media`] and [`UserPart::Media`].
#[derive(Debug, Clone, PartialEq)]
pub enum Media {
    Image(Image),
    Video {
        video: Video,
        /// Target conditioning sampling rate in frames per second (separate from source `video.fps()`).
        fps: f32,
        /// Optional explicit per-frame source timestamps in seconds (`len == video.frame_count()`
        /// when present; empty falls back to `video.frame_times_secs()` or uniform `i / video.fps()`).
        frame_times: Vec<f64>,
    },
    Audio(Audio),
}

impl Media {
    /// Stable content digest for reference lineage and conditioning/prefix cache keys.
    ///
    /// Preserves the exact [`Artifact::content_digest`] for images and audio, and folds source
    /// FPS, target sampling `fps`, and any explicit `frame_times` into video digests so changing
    /// video sampling or timestamps invalidates cached conditioning/KV.
    pub fn content_digest(&self) -> [u8; 32] {
        match self {
            Self::Image(img) => img.content_digest(),
            Self::Video {
                video,
                fps,
                frame_times,
            } => {
                let mut h = Sha256::new();
                h.update(b"strassen.media.video/2:");
                h.update(&video.content_digest());
                h.update(&video.fps().num.to_le_bytes());
                h.update(&video.fps().den.to_le_bytes());
                h.update(&fps.to_bits().to_le_bytes());
                h.update(&(frame_times.len() as u64).to_le_bytes());
                for &t in frame_times {
                    let norm = if t == 0.0 { 0.0_f64 } else { t };
                    h.update(&norm.to_bits().to_le_bytes());
                }
                h.finish()
            }
            Self::Audio(audio) => audio.content_digest(),
        }
    }
}

/// Checked multimodal span tracked inside [`Tokens`].
#[derive(Debug, Clone, PartialEq)]
pub struct MediaSpan {
    pub media_index: usize,
    pub media: Media,
    pub start: usize,
    pub len: usize,
    pub digest: [u8; 32],
}

/// Checked token sequence carrying media spans, per-token kinds, logical positions, and legal
/// turn boundaries (`f0fb08ccc` §4).
///
/// Implements `Bindings<'r>` binding its token IDs as an `[n]` `I32` `Value<'g>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tokens {
    pub(super) ids: Vec<u32>,
    pub(super) media_spans: Vec<MediaSpan>,
    pub(super) media_layouts: Vec<MediaLayout>,
    pub(super) kinds: Vec<TokenKind>,
    pub(super) positions: Vec<i32>,
    /// Optional 4-axis M-RoPE positions `[4 * len]` (`[T..., H..., W..., 0...]`) when multimodal
    /// media spans are present (Qwen3-VL / Qwen3.5).
    pub(super) mrope_positions: Option<Vec<i32>>,
    /// Next logical M-RoPE position coordinate after the current sequence (`max(T, H, W) + 1`).
    pub(super) next_mrope_pos: i32,
    pub(super) turn_boundaries: Vec<usize>,
    pub(super) role: Option<String>,
    pub(super) vocab_size: Option<usize>,
    pub(super) template_id: Option<String>,
    pub(super) generation_prefix: String,
    pub(super) effective_prompt: String,
    pub(super) system_prefix_len: usize,
    /// The functions it offers the model.
    pub(super) calls: Option<Arc<Calls>>,
}

impl Tokens {
    /// Construct a text-only token sequence checked against the bound vocabulary before use.
    pub fn from_ids(ids: &[u32]) -> Self {
        let n = ids.len();
        Self {
            ids: ids.to_vec(),
            media_spans: Vec::new(),
            media_layouts: Vec::new(),
            kinds: vec![TokenKind::Text; n],
            positions: (0..n as i32).collect(),
            mrope_positions: None,
            next_mrope_pos: n as i32,
            turn_boundaries: Vec::new(),
            role: None,
            vocab_size: None,
            template_id: None,
            generation_prefix: String::new(),
            effective_prompt: String::new(),
            system_prefix_len: 0,
            calls: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        ids: Vec<u32>,
        media_spans: Vec<MediaSpan>,
        kinds: Vec<TokenKind>,
        positions: Vec<i32>,
        turn_boundaries: Vec<usize>,
        role: Option<String>,
        vocab_size: Option<usize>,
        template_id: Option<String>,
        generation_prefix: String,
        effective_prompt: String,
        system_prefix_len: usize,
    ) -> Self {
        let next_mrope_pos = positions.last().map_or(0, |&p| p + 1);
        Self {
            ids,
            media_spans,
            media_layouts: Vec::new(),
            kinds,
            positions,
            mrope_positions: None,
            next_mrope_pos,
            turn_boundaries,
            role,
            vocab_size,
            template_id,
            generation_prefix,
            effective_prompt,
            system_prefix_len,
            calls: None,
        }
    }

    pub(crate) fn with_media_mrope(
        mut self,
        media_layouts: Vec<MediaLayout>,
        mrope_positions: Option<Vec<i32>>,
        next_mrope_pos: i32,
    ) -> Self {
        self.media_layouts = media_layouts;
        self.mrope_positions = mrope_positions;
        self.next_mrope_pos = next_mrope_pos;
        self
    }

    #[inline]
    pub(crate) fn media_layouts(&self) -> &[MediaLayout] {
        &self.media_layouts
    }

    #[inline]
    pub(crate) fn mrope_positions(&self) -> Option<&[i32]> {
        self.mrope_positions.as_deref()
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn next_mrope_pos(&self) -> i32 {
        self.next_mrope_pos
    }

    #[inline]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn kinds(&self) -> &[TokenKind] {
        &self.kinds
    }

    #[inline]
    pub fn positions(&self) -> &[i32] {
        &self.positions
    }

    #[inline]
    pub fn media_spans(&self) -> &[MediaSpan] {
        &self.media_spans
    }

    #[inline]
    pub fn turn_boundaries(&self) -> &[usize] {
        &self.turn_boundaries
    }

    #[inline]
    pub(crate) fn template_id(&self) -> Option<&str> {
        self.template_id.as_deref()
    }

    #[inline]
    pub fn generation_prefix(&self) -> &str {
        &self.generation_prefix
    }

    #[inline]
    pub fn effective_prompt(&self) -> &str {
        &self.effective_prompt
    }

    #[inline]
    pub(crate) fn system_prefix_len(&self) -> usize {
        self.system_prefix_len
    }

    #[allow(dead_code)]
    pub(crate) fn media_digests(&self) -> Vec<[u8; 32]> {
        self.media_spans.iter().map(|s| s.digest).collect()
    }

    pub(crate) fn prefix_media_spans(&self) -> Vec<PrefixMediaSpan> {
        self.media_spans
            .iter()
            .enumerate()
            .map(|(idx, s)| PrefixMediaSpan {
                start: s.start,
                len: s.len,
                digest: s.digest,
                layout: self.media_layouts.get(idx).cloned(),
            })
            .collect()
    }

    pub(crate) fn prefix_media_spans_up_to(&self, max_len: usize) -> Vec<PrefixMediaSpan> {
        self.media_spans
            .iter()
            .enumerate()
            .filter(|(_, s)| s.start + s.len <= max_len)
            .map(|(idx, s)| PrefixMediaSpan {
                start: s.start,
                len: s.len,
                digest: s.digest,
                layout: self.media_layouts.get(idx).cloned(),
            })
            .collect()
    }

    /// Positions of tokens `start..end`, and whether each has four.
    pub(super) fn positions_of(&self, start: usize, end: usize) -> (Vec<i32>, bool) {
        match self.mrope_positions() {
            Some(four) => {
                let axes = four.chunks(self.ids.len());
                (axes.flat_map(|axis| &axis[start..end]).copied().collect(), true)
            }
            None => (self.positions[start..end].to_vec(), false),
        }
    }

    pub(crate) fn slice_mrope_positions(&self, len: usize) -> Option<Vec<i32>> {
        let mr = self.mrope_positions.as_deref()?;
        let full = self.ids.len();
        let n = len.min(full);
        let mut out = Vec::with_capacity(4 * n);
        for ax in 0..4 {
            out.extend_from_slice(&mr[ax * full..ax * full + n]);
        }
        Some(out)
    }

    pub(crate) fn validate_vocab(&self, vocab_size: usize) -> AuthorResult<()> {
        for (i, &id) in self.ids.iter().enumerate() {
            if (id as usize) >= vocab_size {
                return Err(AuthorError::InvalidOp {
                    op: "Tokens::validate_vocab".into(),
                    detail: format!(
                        "token id {id} at index {i} exceeds bound vocabulary size {vocab_size}"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Append text token IDs, advancing logical positions and validating against any bound vocab.
    pub fn push(&mut self, ids: &[u32]) -> AuthorResult<()> {
        if let Some(vs) = self.vocab_size {
            for &id in ids {
                if (id as usize) >= vs {
                    return Err(AuthorError::InvalidOp {
                        op: "Tokens::push".into(),
                        detail: format!("token id {id} exceeds bound vocabulary size {vs}"),
                    });
                }
            }
        }
        let next_pos = self.next_mrope_pos;
        for (offset, &id) in ids.iter().enumerate() {
            let p = next_pos + offset as i32;
            self.ids.push(id);
            self.kinds.push(TokenKind::Text);
            self.positions.push(p);
        }
        self.next_mrope_pos = next_pos + ids.len() as i32;
        if let Some(ref mut mr) = self.mrope_positions {
            let old_len = self.ids.len() - ids.len();
            let new_len = self.ids.len();
            let mut rebuilt = vec![0i32; 4 * new_len];
            for ax in 0..4 {
                rebuilt[ax * new_len..ax * new_len + old_len]
                    .copy_from_slice(&mr[ax * old_len..(ax + 1) * old_len]);
                for (offset, _) in ids.iter().enumerate() {
                    rebuilt[ax * new_len + old_len + offset] = next_pos + offset as i32;
                }
            }
            *mr = rebuilt;
        }
        Ok(())
    }

    /// Append another checked [`Tokens`], verifying role/vocab provenance and rebasing media
    /// spans, positions, and turn boundaries (`f0fb08ccc` §4).
    pub fn extend(&mut self, other: &Tokens) -> AuthorResult<()> {
        if let (Some(r1), Some(r2)) = (&self.role, &other.role)
            && r1 != r2
        {
            return Err(AuthorError::InvalidOp {
                op: "Tokens::extend".into(),
                detail: format!("cannot extend tokens from role '{r1}' with role '{r2}'"),
            });
        }
        if let (Some(v1), Some(v2)) = (self.vocab_size, other.vocab_size)
            && v1 != v2
        {
            return Err(AuthorError::InvalidOp {
                op: "Tokens::extend".into(),
                detail: format!("vocab size mismatch {v1} != {v2}"),
            });
        }
        if let Some(vs) = self.vocab_size {
            other.validate_vocab(vs)?;
        }
        if self.role.is_none() {
            self.role = other.role.clone();
        }
        if self.vocab_size.is_none() {
            self.vocab_size = other.vocab_size;
        }
        let base_idx = self.ids.len();
        let pos_offset = self.next_mrope_pos;
        let base_media_idx = self.media_spans.len();
        self.ids.extend_from_slice(&other.ids);
        self.kinds.extend_from_slice(&other.kinds);
        for &p in &other.positions {
            self.positions.push(p + pos_offset);
        }
        for span in &other.media_spans {
            self.media_spans.push(MediaSpan {
                media_index: base_media_idx + span.media_index,
                media: span.media.clone(),
                start: base_idx + span.start,
                len: span.len,
                digest: span.digest,
            });
        }
        self.media_layouts.extend(other.media_layouts.iter().cloned());
        self.next_mrope_pos = pos_offset + other.next_mrope_pos;
        if self.mrope_positions.is_some() || other.mrope_positions.is_some() {
            let new_len = self.ids.len();
            let other_len = other.ids.len();
            let mut rebuilt = vec![0i32; 4 * new_len];
            for ax in 0..4 {
                if let Some(ref mr) = self.mrope_positions {
                    rebuilt[ax * new_len..ax * new_len + base_idx]
                        .copy_from_slice(&mr[ax * base_idx..(ax + 1) * base_idx]);
                } else {
                    rebuilt[ax * new_len..ax * new_len + base_idx]
                        .copy_from_slice(&self.positions[..base_idx]);
                }
                if let Some(ref omr) = other.mrope_positions {
                    for j in 0..other_len {
                        rebuilt[ax * new_len + base_idx + j] =
                            omr[ax * other_len + j] + pos_offset;
                    }
                } else {
                    for j in 0..other_len {
                        rebuilt[ax * new_len + base_idx + j] = other.positions[j] + pos_offset;
                    }
                }
            }
            self.mrope_positions = Some(rebuilt);
        }
        for &b in &other.turn_boundaries {
            self.turn_boundaries.push(base_idx + b);
        }
        Ok(())
    }

    pub(crate) fn push_generated_id(&mut self, id: u32, kind: TokenKind) {
        let next_pos = self.next_mrope_pos;
        let old_len = self.ids.len();
        self.ids.push(id);
        self.kinds.push(kind);
        self.positions.push(next_pos);
        self.next_mrope_pos = next_pos + 1;
        if let Some(ref mut mr) = self.mrope_positions {
            let new_len = old_len + 1;
            let mut rebuilt = vec![0i32; 4 * new_len];
            for ax in 0..4 {
                rebuilt[ax * new_len..ax * new_len + old_len]
                    .copy_from_slice(&mr[ax * old_len..(ax + 1) * old_len]);
                rebuilt[ax * new_len + old_len] = next_pos;
            }
            *mr = rebuilt;
        }
    }

    pub(crate) fn truncate_preserving_media(&mut self, max_len: usize) -> AuthorResult<()> {
        if self.ids.len() <= max_len {
            return Ok(());
        }
        let old_len = self.ids.len();
        for span in &self.media_spans {
            if span.start < max_len && span.start + span.len > max_len {
                return Err(AuthorError::InvalidOp {
                    op: "Tokens::truncate".into(),
                    detail: format!(
                        "truncating at {max_len} would split protected media span [{}..{})",
                        span.start,
                        span.start + span.len
                    ),
                });
            }
        }
        self.ids.truncate(max_len);
        self.kinds.truncate(max_len);
        self.positions.truncate(max_len);
        if let Some(ref mut mr) = self.mrope_positions {
            let mut rebuilt = vec![0i32; 4 * max_len];
            for ax in 0..4 {
                rebuilt[ax * max_len..(ax + 1) * max_len]
                    .copy_from_slice(&mr[ax * old_len..ax * old_len + max_len]);
            }
            *mr = rebuilt;
        }
        let keep_spans = self
            .media_spans
            .iter()
            .filter(|s| s.start + s.len <= max_len)
            .count();
        self.media_spans.truncate(keep_spans);
        self.media_layouts.truncate(keep_spans);
        self.turn_boundaries.retain(|&b| b <= max_len);
        self.next_mrope_pos = if let Some(ref mr) = self.mrope_positions {
            mr[..3 * max_len].iter().copied().max().map_or(0, |p| p + 1)
        } else {
            self.positions.last().map_or(0, |&p| p + 1)
        };
        Ok(())
    }
}

/// Structured assistant output part (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Part {
    Thinking(String),
    Text(String),
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
    /// Only streamed, never in an answer: what a call is, while it's being written, as a line of JSON with the call's place (`index`), its
    /// function (`name`) and, in another line, its first argument (`arguments`). The whole call comes as `ToolCall`.
    Calling(String),
}

/// Ordered user message segment interleaving text and media (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq)]
pub enum UserPart<'a> {
    Text(&'a str),
    Media(&'a Media),
}

/// One conversation turn in [`Chat`].
#[derive(Debug, Clone, PartialEq)]
pub enum Turn<'a> {
    System(&'a str),
    User(&'a [UserPart<'a>]),
    Assistant(&'a [Part]),
    /// What the call `id` returned.
    Tool { id: &'a str, content: &'a [UserPart<'a>] },
}

/// Model-dependent reasoning / thinking mode (`f0fb08ccc` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reasoning {
    #[default]
    Default,
    Off,
    On,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl Reasoning {
    /// About how many tokens a thought may take. `On` names no effort, so it gets `Medium`'s.
    #[must_use]
    pub const fn thinking_limit(self) -> Option<u32> {
        match self {
            Self::Minimal => Some(512),
            Self::Low => Some(1024),
            Self::Medium | Self::On => Some(4096),
            Self::High => Some(16_384),
            Self::XHigh | Self::Off | Self::Default => None,
        }
    }
}

/// Structured chat template input passed to `req.template(role, model, &chat)` (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq)]
pub struct Chat<'a> {
    pub turns: &'a [Turn<'a>],
    pub generation_prompt: bool,
    pub reasoning: Reasoning,
    pub tools: Option<&'a Tools>,
}

/// Token selection rule for [`GenerateOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Sampling {
    #[default]
    Greedy,
    Sample {
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    },
}

/// Repetition, frequency, and presence penalties applied BEFORE BOTH `Greedy` and `Sample`
/// (`f0fb08ccc` §4 & Codex review).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Penalties {
    pub presence: f32,
    pub frequency: f32,
    pub repeat: f32,
    pub last_n: u32,
}

impl Default for Penalties {
    fn default() -> Self {
        Self {
            presence: 0.0,
            frequency: 0.0,
            repeat: 1.0,
            last_n: u32::MAX,
        }
    }
}

/// Constrained decoding grammar (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Grammar {
    JsonSchema(Schema),
    Lark(String),
    Regex(String),
    Tokens(Vec<u32>),
}

impl Grammar {
    pub fn json_schema(text: impl Into<String>) -> Self {
        Self::JsonSchema(Schema { text: text.into(), read: OnceLock::new() })
    }

    /// Validate this grammar eagerly (for JSON schemas, checks the full `JsonSchema::parse`
    /// grammar subset before generation).
    pub fn validate(&self) -> AuthorResult<()> {
        match self {
            Self::JsonSchema(schema) => schema.read().map(|_| ()),
            _ => Ok(()),
        }
    }
}

/// A JSON schema as it was written. The first answer held to it reads it, once for all.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Schema {
    text: String,
    #[serde(skip)]
    read: OnceLock<Result<JsonSchema, Refused>>,
}

impl Schema {
    pub(super) fn read(&self) -> AuthorResult<&JsonSchema> {
        let op = || "Grammar::JsonSchema".to_owned();
        self.read.get_or_init(|| JsonSchema::parse(&self.text)).as_ref().map_err(|refused| match refused.clone() {
            Refused::Unsupported(detail) => AuthorError::Unsupported { op: op(), detail },
            Refused::Invalid(detail) => AuthorError::InvalidOp { op: op(), detail },
        })
    }
}

impl PartialEq for Schema {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Eq for Schema {}

impl std::hash::Hash for Schema {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.text.hash(state);
    }
}

/// Speculative drafting policy (`Off` default on raw [`GenerateOptions`]; `Auto` enables adaptive
/// `ShiftedOwnKv` MTP speculation when eligible — text-only, `has_mtp_draft=true`, a stated
/// [`Draft::round_cost`], no logit filter of the host's, room for the head that pays,
/// `max_tokens > 2` — with lossless rejection sampling and adaptive `k` backoff; `Force(k)` forces
/// fixed `k` proposals per round for diagnostics, and warns
/// if the answer goes on undrafted because the head doesn't fit beside the weights). The head
/// proposes freely under a [`Grammar`] too: a word that doesn't fit is a wrong one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftPolicy {
    #[default]
    Off,
    Auto,
    Force(u32),
}

/// Event streaming policy on [`GenerateOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stream {
    #[default]
    Off,
    Parts,
}

/// The longest answer a language model's functions let anyone ask for.
pub const MAX_ANSWER_TOKENS: u32 = 32_768;

/// Options passed to `req.generate(&mut session, &prompt, model, &opts)` (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateOptions {
    pub sampling: Sampling,
    pub penalties: Penalties,
    pub max_tokens: u32,
    /// Tokens a thought may take before Qwen's own early-stop sentence ends it, at the end of a line.
    pub thinking_limit: Option<u32>,
    pub stop: Bounded<String, 32>,
    pub stop_tokens: Bounded<u32, 16>,
    pub grammar: Option<Grammar>,
    pub draft: DraftPolicy,
    pub stream: Stream,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            sampling: Sampling::Greedy,
            penalties: Penalties::default(),
            max_tokens: 256,
            thinking_limit: None,
            stop: Bounded::empty(),
            stop_tokens: Bounded::empty(),
            grammar: None,
            draft: DraftPolicy::Off,
            stream: Stream::Off,
        }
    }
}

/// Terminal stop reason reported on [`Generated::stop`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum StopReason {
    Eos,
    StopString(String),
    StopToken(u32),
    MaxTokens,
    Capacity { resource: String, retryable: bool },
    Cancelled,
}

/// Per-call token & speculation accounting (`f0fb08ccc` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub struct Usage {
    pub prompt: u32,
    pub cached: u32,
    pub generated: u32,
    pub drafted: u32,
    pub accepted: u32,
}

/// Complete generation outcome produced by awaiting [`Generating<'s>`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Generated {
    pub tokens: Vec<u32>,
    pub text: String,
    pub parts: Vec<Part>,
    pub stop: StopReason,
    pub usage: Usage,
}

/// Ordered, lossless committed stream delta emitted by [`Generating<'s>`] when `stream = Parts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDelta {
    pub item: usize,
    pub part_index: usize,
    pub seq: u64,
    pub byte_offset: usize,
    pub part: Part,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::llm::contract::pack_mrope_planes;
    use crate::author::media::ArtifactStore;

    /// Build a token sequence `[text(0), text(1), media 2x3 at base=2 (6 vision tokens), trailing_text(5)?]`.
    fn tokens_with_2x3_media(trailing_text: bool) -> Tokens {
        let mut store = ArtifactStore::new();
        let img = store.register_image_rgb8(1, 1, vec![0; 3]).unwrap();
        let media = Media::Image(img);
        let digest = media.content_digest();
        let mut ids = vec![10, 11, 99, 99, 99, 99, 99, 99];
        let mut kinds = vec![
            TokenKind::Text,
            TokenKind::Text,
            TokenKind::Vision,
            TokenKind::Vision,
            TokenKind::Vision,
            TokenKind::Vision,
            TokenKind::Vision,
            TokenKind::Vision,
        ];
        // 2x3 image at base=2: T=2 for all 6 tokens, H in 2..4, W in 2..5 -> next_mrope_pos = 2 + max(1, 2, 3) = 5.
        let mut positions = vec![0, 1, 2, 2, 2, 2, 2, 2];
        let mut mt = vec![0, 1, 2, 2, 2, 2, 2, 2];
        let mut mh = vec![0, 1, 2, 2, 2, 3, 3, 3];
        let mut mw = vec![0, 1, 2, 3, 4, 2, 3, 4];
        let mut next_pos = 5;
        if trailing_text {
            ids.push(12);
            kinds.push(TokenKind::Text);
            positions.push(5);
            mt.push(5);
            mh.push(5);
            mw.push(5);
            next_pos = 6;
        }
        let span = MediaSpan {
            media_index: 0,
            media,
            start: 2,
            len: 6,
            digest,
        };
        let mrope = pack_mrope_planes(&mt, &mh, &mw);
        Tokens::from_parts(
            ids,
            vec![span],
            kinds,
            positions,
            Vec::new(),
            Some("m".into()),
            None,
            None,
            String::new(),
            String::new(),
            0,
        )
        .with_media_mrope(Vec::new(), Some(mrope), next_pos)
    }

    #[test]
    fn tokens_extend_preserves_next_mrope_pos_after_trailing_media_span() {
        let mut lhs = tokens_with_2x3_media(false);
        assert_eq!(lhs.next_mrope_pos(), 5);
        assert_eq!(lhs.positions().last(), Some(&2));

        let rhs = Tokens::from_ids(&[20, 21]);
        lhs.extend(&rhs).expect("extend after trailing media span");

        // Appended text tokens must start at next_mrope_pos=5 (not positions.last()+1 = 3!).
        assert_eq!(&lhs.positions()[8..10], &[5, 6]);
        assert_eq!(lhs.next_mrope_pos(), 7);
        let mr = lhs.mrope_positions().expect("mrope positions present");
        let n = lhs.len();
        assert_eq!(n, 10);
        for ax in 0..4 {
            assert_eq!(
                &mr[ax * n + 8..ax * n + 10],
                &[5, 6],
                "axis {ax} collided with trailing media span coordinates"
            );
        }
    }

    #[test]
    fn tokens_truncate_preserving_media_recomputes_next_mrope_pos_from_3d_max() {
        let mut toks = tokens_with_2x3_media(true);
        assert_eq!(toks.len(), 9);
        assert_eq!(toks.next_mrope_pos(), 6);

        // Truncating inside the media span must fail loudly.
        assert!(toks.truncate_preserving_media(5).is_err());

        // Truncating right after the 2x3 media span (len=8) must set next_mrope_pos = max(T,H,W)+1 = 5
        // rather than positions.last()+1 = 3.
        toks.truncate_preserving_media(8)
            .expect("truncate right after media span");
        assert_eq!(toks.len(), 8);
        assert_eq!(toks.next_mrope_pos(), 5);

        // Subsequent push / extend must start cleanly at position 5 without colliding with H/W in [2..=4].
        toks.push(&[30]).expect("push after truncate");
        assert_eq!(toks.positions()[8], 5);
        assert_eq!(toks.next_mrope_pos(), 6);

        // Truncating to empty resets next_mrope_pos cleanly to 0.
        toks.truncate_preserving_media(0)
            .expect("truncate to empty");
        assert_eq!(toks.next_mrope_pos(), 0);
    }
}
