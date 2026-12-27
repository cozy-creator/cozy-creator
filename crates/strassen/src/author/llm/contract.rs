use std::marker::PhantomData;
use std::sync::Arc;

use cozytensors::sha256::Sha256;
use serde::{Deserialize, Serialize};

use crate::author::needs::SlotConfig;
use crate::author::net::{AuthorError, AuthorResult, Index, Value};
use crate::author::ops::{Ops, Seq};
use crate::author::text::TokenKind;
use crate::author::tool_calls::CallForm;
use crate::exec::graph::{DType, OpGraph, WeightEncoding};

use super::{Chat, Kv, Pos, PromptBuilder, Toks};

/// Mixed host/device/direct-VA graph input passed to `RequestHost::run_lm_graph`.
#[allow(dead_code)]
pub(crate) enum FastGraphInput<'a> {
    Host(&'a [u8]),
    Device(u64),
    DeviceDirect(u64),
}

/// What a step of a language model does for its draft head, for `RequestHost::run_lm_graph`.
#[derive(Clone, Copy)]
pub(crate) enum Drafted<'g> {
    No,
    /// The draft head's step `head` comes after this one of the target's, with `state` bytes more to keep. Room for both
    /// stays free if a round costs at most `round_cost` undrafted steps with it.
    Target { head: &'g OpGraph, state: u64, round_cost: f64 },
    /// The draft head's own: refused as out of memory if weights would have to leave the device for it.
    Head,
}

pub(super) type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

// How the inputs that bind kept values, and the room for their copies, are named.
pub(super) const STATE_INPUT: &str = "state.";
pub(super) const COPIES_INPUT: &str = "copies.";


// ============================================================================
// Model Export Contract (`f0fb08ccc` §4 — zero Request capability!)
// ============================================================================

/// Pure model-math forward function shared across encoding, prefill, decode, and verification.
pub type ForwardFn =
    for<'g> fn(&Ops<'g>, &Toks<'g>, &Pos<'g>, &mut Kv<'g>) -> AuthorResult<LmOut<'g>>;

/// Pure host media layout function resolving resize, patch grid, delimiters, and M-RoPE positions
/// BEFORE token counting, admission, or prefix cache lookup.
pub type MediaLayoutFn = fn(&SlotFacts, &MediaInfo) -> AuthorResult<MediaLayout>;

/// Vision/audio encoder tower forward returning primary media rows plus DeepStack extras.
pub type MediaFn = for<'g> fn(&Ops<'g>, &Patches<'g>) -> AuthorResult<MediaRows<'g>>;

/// Speculative / MTP draft head forward taking aligned target or recursive draft carry `h_prev`.
pub type DraftFn =
    for<'g> fn(&Ops<'g>, &Toks<'g>, Value<'g>, &Pos<'g>, &mut Kv<'g>) -> AuthorResult<LmOut<'g>>;

/// Declared speculative draft cache protocol (`f0fb08ccc` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftMode {
    /// Private shifted KV cache paired with target carry `i - 1` (Qwen3.5, Qwen4 MTP).
    ShiftedOwnKv,
    /// Fixed-position read-only shared target KV cache (Gemma 4 assistant).
    FixedPositionSharedKv,
}

/// What a round with two drafts costs in undrafted steps while the whole model is on the card, measured with `force:2`
/// against `off`. [`DraftPolicy::Auto`] drafts where that pays. `None` for a model or a precision that wasn't measured, or
/// whose drafted answers weren't shown to be as good: `Auto` never drafts it.
pub type RoundCostFn = fn(&SlotFacts) -> Option<f64>;

/// Optional speculative draft head exported on [`Lm`].
#[derive(Clone, Copy)]
pub struct Draft {
    pub run: DraftFn,
    pub mode: DraftMode,
    pub round_cost: RoundCostFn,
}

impl std::fmt::Debug for Draft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Draft")
            .field("mode", &self.mode)
            .field("round_cost", &(self.round_cost as usize))
            .field("run", &(self.run as usize))
            .finish()
    }
}

/// Pure function pointer building flat `[4 * n_patches]` 4D patch position IDs for a vision tower.
pub type MediaPositionsFn = fn(PatchGrid, u32) -> AuthorResult<Vec<i32>>;

/// Optional multimodal layout + encoder tower exported on [`Lm`].
#[derive(Clone, Copy)]
pub struct MediaModel {
    pub layout: MediaLayoutFn,
    pub encode: MediaFn,
    /// Optional 4D patch-position builder (`[4, n_patches]` flat `I32`).
    /// When `None`, zero-filled `[4, n_patches]` positions are supplied to `encode`.
    pub positions: Option<MediaPositionsFn>,
}

impl std::fmt::Debug for MediaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaModel")
            .field("layout", &(self.layout as usize))
            .field("encode", &(self.encode as usize))
            .field("positions", &self.positions.map(|p| p as usize))
            .finish()
    }
}

/// Function pointer rendering a structured [`Chat`] into a [`PromptBuilder`].
pub type ChatRenderFn =
    fn(&Chat<'_>, Option<CallForm>, &mut PromptBuilder<'_>) -> AuthorResult<()>;

/// Function pointer returning the forced early-termination string injected when a model's
/// thinking budget reaches zero, given the prompt's `generation_prefix`.
pub type ThinkingCutoffFn = fn(&str) -> String;

/// Function pointer sniffing the tool-call wire syntax ([`CallForm`]) from the checkpoint's
/// optional chat template (`Tokenizer::chat_template()`).
pub type CallFormFn = fn(Option<&str>) -> Option<CallForm>;

/// Optional model-family chat templating, tool-call sniffing, and thinking-cutoff dialect
/// exported on [`Lm`].
#[derive(Clone, Copy)]
pub struct ChatDialectSpec {
    pub render: ChatRenderFn,
    pub thinking_cutoff: ThinkingCutoffFn,
    pub call_form: CallFormFn,
}

impl std::fmt::Debug for ChatDialectSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatDialectSpec")
            .field("render", &(self.render as usize))
            .field("thinking_cutoff", &(self.thinking_cutoff as usize))
            .field("call_form", &(self.call_form as usize))
            .finish()
    }
}

/// Linked native language model exported by an LLM crate (`pub const MODEL: Lm = ...`).
///
/// Carries pure math & dialect function pointers only — no request, allocator, or backend capability.
#[derive(Clone, Copy)]
pub struct Lm {
    pub forward: ForwardFn,
    pub media: Option<MediaModel>,
    pub draft: Option<Draft>,
    pub chat_dialect: Option<ChatDialectSpec>,
}

impl std::fmt::Debug for Lm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lm")
            .field("forward", &(self.forward as usize))
            .field("media", &self.media)
            .field("draft", &self.draft)
            .field("chat_dialect", &self.chat_dialect)
            .finish()
    }
}

impl PartialEq for Lm {
    fn eq(&self, other: &Self) -> bool {
        (self.forward as usize) == (other.forward as usize)
            && self
                .media
                .map(|m| (m.layout as usize, m.encode as usize, m.positions.map(|p| p as usize)))
                == other
                    .media
                    .map(|m| (m.layout as usize, m.encode as usize, m.positions.map(|p| p as usize)))
            && self.draft.map(|d| (d.run as usize, d.mode))
                == other.draft.map(|d| (d.run as usize, d.mode))
            && self.chat_dialect.map(|d| {
                (d.render as usize, d.thinking_cutoff as usize, d.call_form as usize)
            }) == other.chat_dialect.map(|d| {
                (d.render as usize, d.thinking_cutoff as usize, d.call_form as usize)
            })
    }
}

impl Eq for Lm {}

impl Lm {
    /// Full implementation identity hashing `forward`, `media` (`layout` + `encode` + `positions`),
    /// `draft` (`run` + `mode`), and `chat_dialect` (`render` + `thinking_cutoff` + `call_form`)
    /// so two declarations sharing text forward math with different towers, drafts, or dialects
    /// never collide (`cr-445` / Codex P2).
    #[inline]
    pub(crate) fn semantic_id(&self) -> usize {
        let mut h = Sha256::new();
        h.update(b"strassen.llm.semantic_id/3:");
        h.update(&(self.forward as usize as u64).to_le_bytes());
        match self.media {
            Some(m) => {
                h.update(&[1]);
                h.update(&(m.layout as usize as u64).to_le_bytes());
                h.update(&(m.encode as usize as u64).to_le_bytes());
                match m.positions {
                    Some(p) => {
                        h.update(&[1]);
                        h.update(&(p as usize as u64).to_le_bytes());
                    }
                    None => h.update(&[0]),
                }
            }
            None => h.update(&[0]),
        }
        match self.draft {
            Some(d) => {
                h.update(&[1]);
                h.update(&(d.run as usize as u64).to_le_bytes());
                let mode_tag: u8 = match d.mode {
                    DraftMode::ShiftedOwnKv => 1,
                    DraftMode::FixedPositionSharedKv => 2,
                };
                h.update(&[mode_tag]);
            }
            None => h.update(&[0]),
        }
        match self.chat_dialect {
            Some(d) => {
                h.update(&[1]);
                h.update(&(d.render as usize as u64).to_le_bytes());
                h.update(&(d.thinking_cutoff as usize as u64).to_le_bytes());
                h.update(&(d.call_form as usize as u64).to_le_bytes());
            }
            None => h.update(&[0]),
        }
        let d = h.finish();
        u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]) as usize
    }
}

/// Single authoritative 4-plane M-RoPE packer (`[T, H, W, T]`) shared across full prefill,
/// incremental `Tokens::push` / `Tokens::extend` / `push_generated_id`, fast CUDA-Graph decode,
/// lockstep decode, and speculative verify/rollback so plane 4 is 100% consistent across every
/// stage (aligning with `#5418` and HF Qwen3-VL / Qwen3.5).
#[inline]
pub(super) fn pack_mrope_planes(t: &[i32], h: &[i32], w: &[i32]) -> Vec<i32> {
    let n = t.len();
    let mut flat = Vec::with_capacity(4 * n);
    flat.extend_from_slice(t);
    flat.extend_from_slice(h);
    flat.extend_from_slice(w);
    flat.extend_from_slice(t);
    flat
}

#[inline]
pub(super) fn pack_mrope_1d_slice(pos_1d: &[i32]) -> Vec<i32> {
    let n = pos_1d.len();
    let mut flat = Vec::with_capacity(4 * n);
    for _ in 0..4 {
        flat.extend_from_slice(pos_1d);
    }
    flat
}

/// Output of [`ForwardFn`] / [`DraftFn`].
///
/// `logits` is `Some(...)` ONLY when `pos.needs_logits()` is true; headless encoders and
/// intermediate prefill chunks return `logits: None` without touching output-head weights.
#[derive(Debug, Clone, Copy)]
pub struct LmOut<'g> {
    pub logits: Option<Value<'g>>,
    pub hidden: Option<Value<'g>>,
}

/// Per-layer media attention visibility policy requested via [`Pos::seq`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaAttention {
    Causal,
    Blocks,
}

/// Per-layer KV cache residency & aliasing policy passed to [`Kv::attend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Cache {
    Full,
    Sliding(u32),
    Shared(usize),
}

/// What [`Kv::rows`] returns.
#[derive(Debug, Clone, Copy)]
pub struct KvRows<'g> {
    /// Every row so far, with room after them: `[room, ..]`.
    pub all: Value<'g>,
    /// Where this step's rows start in `all`.
    pub start: Index<'g>,
}

/// Input operands for [`Kv::delta_net`] (Gated DeltaNet recurrent attention).
#[derive(Debug, Clone, Copy)]
pub struct DeltaNet<'g> {
    pub q: Value<'g>,
    pub k: Value<'g>,
    pub v: Value<'g>,
    pub gate: Value<'g>,
    pub beta: Value<'g>,
}

/// Read-only context handed to a [`HostTableGatherFn`] when materializing a host-resident table
/// input declared via [`Toks::host_table`] (0 B GPU VRAM for multi-GB tables).
pub struct HostTableCtx<'a> {
    pub resolver: &'a dyn crate::author::net::WeightResolver,
    pub role: &'a str,
    /// What the model attached to [`HostTableSpec::payload`], such as its config. A lookup gets no other: it runs before
    /// every step.
    pub payload: Option<&'a (dyn std::any::Any + Send + Sync)>,
    pub tag: &'a str,
    pub cols: usize,
    pub dtype: DType,
    pub history_ids: &'a [u32],
    /// Token kinds parallel to `history_ids` (same length, or empty if unavailable).
    pub history_kinds: &'a [TokenKind],
    pub cursor: usize,
    pub token_ids: &'a [u32],
    /// Token kinds parallel to `token_ids[..valid_rows]` (or empty for pure text decode steps).
    pub token_kinds: &'a [TokenKind],
    pub valid_rows: usize,
}

/// Pure function pointer gathering `[token_ids.len(), cols]` bytes of `dtype` for a host-resident
/// table input declared via [`Toks::host_table`].
pub type HostTableGatherFn = fn(&HostTableCtx<'_>) -> AuthorResult<Vec<u8>>;

pub(super) fn token_rows(ctx: &HostTableCtx<'_>) -> AuthorResult<Vec<u8>> {
    let rows: Vec<usize> = ctx.token_ids.iter().map(|&id| id as usize).collect();
    ctx.resolver.load_weight_rows(ctx.role, ctx.tag, &rows, ctx.cols, 1.0, ctx.dtype)
}

/// Generic host-resident per-token table lookup specification for [`Toks::host_table`].
///
/// A step's rows are read from host storage together (e.g. via
/// `WeightResolver::load_weight_rows`, keeping multi-GB tables completely out of GPU VRAM)
/// while streaming only `[seq_len, cols]` bytes per step as a `FastGraphInput::Host` input
/// (preserving warm CUDA-graph decode replay).
#[derive(Clone)]
pub struct HostTableSpec {
    pub tag: String,
    pub cols: usize,
    pub dtype: DType,
    pub gather: HostTableGatherFn,
    /// Optional opaque pre-parsed payload forwarded to [`HostTableCtx::payload`] on every gather.
    pub payload: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl std::fmt::Debug for HostTableSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostTableSpec")
            .field("tag", &self.tag)
            .field("cols", &self.cols)
            .field("dtype", &self.dtype)
            .field("gather", &(self.gather as usize))
            .field("has_payload", &self.payload.is_some())
            .finish()
    }
}

impl PartialEq for HostTableSpec {
    fn eq(&self, other: &Self) -> bool {
        let same_payload = match (&self.payload, &other.payload) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.tag == other.tag
            && self.cols == other.cols
            && self.dtype == other.dtype
            && (self.gather as usize) == (other.gather as usize)
            && same_payload
    }
}

impl Eq for HostTableSpec {}

/// Step-local cursor exposed by [`Kv::step_cursor`] for stateful kernels that read and update
/// row-indexed buffers declared via [`Kv::declare_in_place_rows`].
#[derive(Debug, Clone, Copy)]
pub struct InPlaceCursor<'g> {
    pub stateless: bool,
    pub kv_cap: usize,
    pub prefix_len: Option<Value<'g>>,
    pub valid_q_len: Value<'g>,
    pub scatter_pos: Option<Value<'g>>,
    pub scatter_into_prefix: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedHostTableSpec {
    pub(crate) name: String,
    pub(crate) spec: HostTableSpec,
}

// ============================================================================
// Media Layout & Vision Tower Types (`f0fb08ccc` §4)
// ============================================================================

/// Modality discriminant on [`MediaInfo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

/// Pure host-side media descriptor passed into [`MediaLayoutFn`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaInfo {
    pub kind: MediaKind,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Underlying source video frame rate in frames per second (`0.0` for non-video or pre-sampled
    /// clips without a source rate).
    pub fps: f32,
    /// Optional target sampling rate requested by `Media::Video { fps }` (separate from source
    /// `fps` so 5-minute 24 fps clips sampled at 2 fps preserve real timestamps up to ~300s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_fps: Option<f32>,
    /// Actual per-frame source timestamps in seconds (`len == frames` when populated).
    pub frame_times: Vec<f64>,
    pub samples: u64,
    pub sample_rate: u32,
    pub channels: u32,
}

/// Selected source frame/sample range with exact timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceRange {
    pub start: u64,
    pub end: u64,
    pub times: Vec<f64>,
}

/// Declared media preprocessing transform (resize, normalization, temporal pairing, patch grid).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaTransform {
    pub width: u32,
    pub height: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub merge_size: u32,
}

/// Multimodal 3D M-RoPE coordinates for a media span.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MediaPositions {
    pub dims: [u32; 3],
    pub temporal: Vec<i32>,
    pub height: Vec<i32>,
    pub width: Vec<i32>,
}

/// Vision tower patch grid dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PatchGrid {
    pub temporal: u32,
    pub height: u32,
    pub width: u32,
}

/// One interleaved delimiter or media span produced by [`MediaLayoutFn`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MediaPiece {
    Delimiter(Vec<u32>),
    Span {
        source: SourceRange,
        transform: MediaTransform,
        positions: MediaPositions,
        rows: u32,
    },
}

/// Complete resolved layout of one media item before token counting & prefix lookup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaLayout {
    pub pieces: Vec<MediaPiece>,
}

/// Vision/audio patch inputs passed into [`MediaFn`].
#[derive(Debug, Clone, Copy)]
pub struct Patches<'g> {
    pub data: Value<'g>,
    pub positions: Value<'g>,
    pub grid: PatchGrid,
    pub valid: Seq<'g>,
}

/// Encoded multimodal features returned by [`MediaFn`].
#[derive(Debug, Clone)]
pub struct MediaRows<'g> {
    pub primary: Value<'g>,
    pub deepstack: Vec<(usize, Value<'g>)>,
}

/// Read-only validated slot facts passed into pure host functions like [`MediaLayoutFn`].
#[derive(Debug, Clone)]
pub struct SlotFacts {
    role: String,
    config_json: serde_json::Value,
    encoding: Option<WeightEncoding>,
}

impl SlotFacts {
    pub(crate) fn new(role: impl Into<String>, config_json: serde_json::Value) -> Self {
        Self {
            role: role.into(),
            config_json,
            encoding: None,
        }
    }

    pub(crate) fn with_encoding(self, encoding: Option<WeightEncoding>) -> Self {
        Self { encoding, ..self }
    }

    /// The precision of the slot's weights: the encoding that holds most of their bytes. `None` for a [`MediaLayoutFn`],
    /// which is asked without them.
    pub fn encoding(&self) -> Option<WeightEncoding> {
        self.encoding
    }

    /// Decode the role's validated typed configuration (`SlotConfig`) without recording a graph.
    pub fn config<C: SlotConfig>(&self) -> AuthorResult<C> {
        serde_json::from_value(self.config_json.clone()).map_err(|e| AuthorError::InvalidOp {
            op: "SlotFacts::config".into(),
            detail: format!("slot '{}' config decode failed: {e}", self.role),
        })
    }
}
