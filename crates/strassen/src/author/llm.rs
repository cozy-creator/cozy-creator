//! Native LLM & multimodal text-encoder developer API (`f0fb08ccc` §4 & §5, `cr-445`).
//!
//! Defines:
//! - Model export contract (`Lm`, `Draft`, `DraftMode`, `MediaModel`, `ForwardFn`, `MediaLayoutFn`,
//!   `MediaFn`, `DraftFn`, `LmOut`, `Toks`, `Pos`, `MediaAttention`, `Cache`, `Kv`, `KvRows`,
//!   `DeltaNet`, `MediaInfo`, `MediaKind`, `MediaLayout`, `MediaPiece`, `SourceRange`,
//!   `MediaTransform`, `MediaPositions`, `PatchGrid`, `Patches`, `MediaRows`, `SlotFacts`) with
//!   ZERO request capability.
//! - Caller & runtime service vocabulary (`Tokens`, `Media`, `MediaSpan`, `Part`, `UserPart`,
//!   `Turn`, `Chat`, `Reasoning`, `DetokenizeOpts`, `Sampling`, `Penalties`, `Grammar`,
//!   `DraftPolicy`, `Stream`, `GenerateOptions`, `StopReason`, `Usage`, `Generated`, `TextDelta`,
//!   `Session`, `KvView`, `Generating`).
//! - Shared runtime execution engines running headless `Request::encode_text` and lockstep
//!   zero-re-recording `Request::generate` through the ONE shared Strassen `Ops` recorder,
//!   planner, `DeviceTensorStore`, and `AuthorSession` (`Engine` + `varena`).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll};
use std::time::Instant;

use cozytensors::sha256::Sha256;
use serde::{Deserialize, Serialize};

use crate::author::facade::{
    HandleRecord, Request, RequestHost, SharedHost, Tensor, lineage_for_host_tensor,
    lineage_for_llm_encoded,
};
use crate::exec::ExecError;
use crate::author::host_tensor::HostTensor;
use crate::author::json_schema::{self, JsonSchema, Refused};
use crate::author::media::{Artifact, Audio, Bounded, Image, Video};
use crate::author::needs::SlotConfig;
use crate::author::net::{AuthorError, AuthorResult, Index, Value};
use crate::author::ops::{Approx, Attn, Causal, Ops, SegKind, Seq, SeqLayout};
use crate::author::pending::Pending;
use crate::author::saved_chats;
use crate::author::session::ReusableResultKey;
use crate::author::text::{
    Encoded, ImageSpan, LayerPack, Overflow, Tap, Template, TextEncode, TextMeta, TokenKind,
};
use crate::author::tool_calls::{self, CALL, CALL_END, CallForm, CallReader, Calls, ToolChoice, Tools};
use crate::exec::expert_slots::SlotLayers;
use crate::exec::graph::{
    AttentionMask, CanonicalF32, DType, GraphFingerprint, Layout, OpGraph, PrecisionReq,
    TensorDesc, WeightEncoding,
};
use crate::exec::tensor_store::DeviceTensorId;
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::tokenizer::Tokenizer;
use crate::adapter::{f16_bits_to_f32, f32_to_f16_bits};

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

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

// How the inputs that bind kept values, and the room for their copies, are named.
const STATE_INPUT: &str = "state.";
const COPIES_INPUT: &str = "copies.";

/// Monotonic branch counter so `Session::fork()` yields independent deterministic RNG branches.
static NEXT_SESSION_BRANCH: AtomicU64 = AtomicU64::new(1);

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
fn pack_mrope_planes(t: &[i32], h: &[i32], w: &[i32]) -> Vec<i32> {
    let n = t.len();
    let mut flat = Vec::with_capacity(4 * n);
    flat.extend_from_slice(t);
    flat.extend_from_slice(h);
    flat.extend_from_slice(w);
    flat.extend_from_slice(t);
    flat
}

#[inline]
fn pack_mrope_1d_slice(pos_1d: &[i32]) -> Vec<i32> {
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
    pub cursor: usize,
    pub token_ids: &'a [u32],
    pub valid_rows: usize,
}

/// Pure function pointer gathering `[token_ids.len(), cols]` bytes of `dtype` for a host-resident
/// table input declared via [`Toks::host_table`].
pub type HostTableGatherFn = fn(&HostTableCtx<'_>) -> AuthorResult<Vec<u8>>;

fn token_rows(ctx: &HostTableCtx<'_>) -> AuthorResult<Vec<u8>> {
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

// ============================================================================
// Recording-Scoped `Toks<'g>`, `Pos<'g>`, and `Kv<'g>`
// ============================================================================

/// Recording-scoped token & multimodal embedding bindings passed into [`ForwardFn`].
pub struct Toks<'g> {
    ids: Value<'g>,
    seq_len: usize,
    media_primary: Option<Value<'g>>,
    vis_gather_idx: Option<Value<'g>>,
    text_mask: Option<Value<'g>>,
    deepstack: BTreeMap<usize, Value<'g>>,
    window_requests: std::cell::RefCell<Vec<(usize, u32, Value<'g>)>>,
    host_table_requests: std::cell::RefCell<Vec<(RecordedHostTableSpec, Value<'g>)>>,
    recorder: crate::author::net::InputRecorder<'g>,
    _brand: Brand<'g>,
}

impl<'g> Toks<'g> {
    pub(crate) fn new(
        ids: Value<'g>,
        seq_len: usize,
        media_primary: Option<Value<'g>>,
        deepstack: BTreeMap<usize, Value<'g>>,
        recorder: crate::author::net::InputRecorder<'g>,
    ) -> Self {
        Self {
            ids,
            seq_len,
            media_primary,
            vis_gather_idx: None,
            text_mask: None,
            deepstack,
            window_requests: std::cell::RefCell::new(Vec::new()),
            host_table_requests: std::cell::RefCell::new(Vec::new()),
            recorder,
            _brand: PhantomData,
        }
    }

    pub(crate) fn new_with_media(
        ids: Value<'g>,
        seq_len: usize,
        media_primary: Option<Value<'g>>,
        vis_gather_idx: Option<Value<'g>>,
        text_mask: Option<Value<'g>>,
        deepstack: BTreeMap<usize, Value<'g>>,
        recorder: crate::author::net::InputRecorder<'g>,
    ) -> Self {
        Self {
            ids,
            seq_len,
            media_primary,
            vis_gather_idx,
            text_mask,
            deepstack,
            window_requests: std::cell::RefCell::new(Vec::new()),
            host_table_requests: std::cell::RefCell::new(Vec::new()),
            recorder,
            _brand: PhantomData,
        }
    }

    /// Bound `[n]` `I32` token IDs; media rows read as `media_id`.
    #[inline]
    pub fn ids(&self, _media_id: u32) -> Value<'g> {
        self.ids
    }

    /// Bound `[n, k]` `I32` n-gram window: current token first, then `k - 1` predecessors across
    /// chunk boundaries, `-1` where absent (Qwen4 PLE).
    pub fn window(&self, k: usize, media_id: u32) -> Value<'g> {
        let mut reqs = self.window_requests.borrow_mut();
        if let Some(&(_, _, v)) = reqs
            .iter()
            .find(|&&(wk, mid, _)| wk == k && mid == media_id)
        {
            return v;
        }
        let name = format!("tok_window_{k}_{media_id}");
        let v = self.recorder.add_input(
            &name,
            TensorDesc::contiguous(vec![self.seq_len, k], DType::I32),
        );
        reqs.push((k, media_id, v));
        v
    }

    /// Gather logical rows from `table`, scaling text rows by `text_scale` and splicing media rows
    /// unscaled (replacing vision placeholder rows) when present.
    pub fn embed(&self, ops: &Ops<'g>, table: &str, text_scale: f32) -> AuthorResult<Value<'g>> {
        self.with_media(ops, ops.embedding(table, self.ids)?, text_scale)
    }

    /// Like [`Self::embed`], but the processor looks the rows up and `table` takes no room on the card. For a table that
    /// nothing else in the model reads. One changed by a LoRA goes to the card as before.
    pub fn embed_off_card(&self, ops: &Ops<'g>, table: &str, text_scale: f32) -> AuthorResult<Value<'g>> {
        let Some((tag, cols, dtype)) = ops.rows_off_card(table)? else {
            return self.embed(ops, table, text_scale);
        };
        let rows = self.host_table(&HostTableSpec { tag, cols, dtype, gather: token_rows, payload: None })?;
        self.with_media(ops, rows, text_scale)
    }

    fn with_media(&self, ops: &Ops<'g>, mut emb: Value<'g>, text_scale: f32) -> AuthorResult<Value<'g>> {
        if (text_scale - 1.0).abs() > f32::EPSILON {
            emb = ops.scale(emb, text_scale)?;
        }
        if let Some(media) = self.media_primary {
            let emb_desc = ops.desc(emb)?;
            if let (Some(vis_idx), Some(text_mask)) = (self.vis_gather_idx, self.text_mask) {
                let padded = ops.pad(media, &[(1, 0), (0, 0)])?;
                let scattered = ops.gather_rows(padded, vis_idx, 0)?;
                let mask_exp = ops.expand(text_mask, &emb_desc.shape)?;
                let masked_emb = ops.mul(emb, mask_exp)?;
                emb = ops.add(masked_emb, scattered)?;
            } else {
                let media_desc = ops.desc(media)?;
                if emb_desc.shape == media_desc.shape && emb_desc.dtype == media_desc.dtype {
                    emb = ops.add(emb, media)?;
                }
            }
        }
        Ok(emb)
    }

    /// Host-resident per-token table lookup (`[n, spec.cols]`, 0 B GPU VRAM).
    ///
    /// Keeps the backing table on host storage and streams only the gathered rows for the current
    /// step via `spec.gather` as a `FastGraphInput::Host` dynamic input (compatible with warm
    /// CUDA-graph decode replay).
    pub fn host_table(&self, spec: &HostTableSpec) -> AuthorResult<Value<'g>> {
        if spec.cols == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Toks::host_table".into(),
                detail: format!("host table '{}' cols must be > 0", spec.tag),
            });
        }
        let mut reqs = self.host_table_requests.borrow_mut();
        if let Some((_, v)) = reqs.iter().find(|(s, _)| s.spec == *spec) {
            return Ok(*v);
        }
        let idx = reqs.len();
        let name = format!("host_tbl_{idx}");
        let v = self.recorder.add_input(
            &name,
            TensorDesc::contiguous(vec![self.seq_len, spec.cols], spec.dtype),
        );
        reqs.push((
            RecordedHostTableSpec {
                name,
                spec: spec.clone(),
            },
            v,
        ));
        Ok(v)
    }

    /// Optional DeepStack residual tensor targeting layer `i`.
    #[inline]
    pub fn deepstack(&self, i: usize) -> Option<Value<'g>> {
        self.deepstack.get(&i).copied()
    }

    pub(crate) fn window_requests(&self) -> Vec<(usize, u32)> {
        self.window_requests
            .borrow()
            .iter()
            .map(|&(k, mid, _)| (k, mid))
            .collect()
    }

    pub(crate) fn host_table_requests(&self) -> Vec<RecordedHostTableSpec> {
        self.host_table_requests
            .borrow()
            .iter()
            .map(|(spec, _)| spec.clone())
            .collect()
    }
}

/// Recording-scoped position, output-row, and sequence-layout bindings passed into [`ForwardFn`].
pub struct Pos<'g> {
    ids: Value<'g>,
    outputs: Value<'g>,
    ordinal: Value<'g>,
    needs_logits: bool,
    all_hidden: bool,
    causal_seq: Seq<'g>,
    blocks_seq: Seq<'g>,
    _brand: Brand<'g>,
}

impl<'g> Pos<'g> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ids: Value<'g>,
        outputs: Value<'g>,
        ordinal: Value<'g>,
        needs_logits: bool,
        all_hidden: bool,
        causal_seq: Seq<'g>,
        blocks_seq: Seq<'g>,
    ) -> Self {
        Self {
            ids,
            outputs,
            ordinal,
            needs_logits,
            all_hidden,
            causal_seq,
            blocks_seq,
            _brand: PhantomData,
        }
    }

    /// Bound `[n]` (or `[4, n]` for M-RoPE) `I32` positions.
    #[inline]
    pub fn ids(&self) -> Value<'g> {
        self.ids
    }

    /// Bound `[m]` `I32` local input row indices for which logits are requested.
    #[inline]
    pub fn outputs(&self) -> Value<'g> {
        self.outputs
    }

    /// Structural flag: `false` during headless encoding and nonterminal prefill chunks.
    #[inline]
    pub fn needs_logits(&self) -> bool {
        self.needs_logits
    }

    /// Bound `[n]` `I32` zero-based logical token ordinals per lane (`-1` on execution pads).
    #[inline]
    pub fn ordinal(&self) -> Value<'g> {
        self.ordinal
    }

    /// Layer-specific sequence layout (`Causal` or declared bidirectional media `Blocks`).
    #[inline]
    pub fn seq(&self, media: MediaAttention) -> Seq<'g> {
        match media {
            MediaAttention::Causal => self.causal_seq,
            MediaAttention::Blocks => self.blocks_seq,
        }
    }

    /// Structural flag: `true` when all input rows are required for taps or shift carry.
    #[inline]
    pub fn all_hidden(&self) -> bool {
        self.all_hidden
    }
}

/// How a kept value follows the tokens: what giving it room, saving it and taking tokens back mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Keep {
    /// A row for each group of `tokens`, mostly one, at its place. Taking tokens back only moves
    /// the end: rows past it are written again before they are read. So it's never a ring, which
    /// would write over rows still needed; a sliding window is a mask over all of them.
    Rows { axis: usize, tokens: usize },
    /// One value, left by the last token. Taking tokens back puts an earlier one back.
    Latest,
}

/// The layer and name a forward keeps a value under.
pub(crate) type StateKey = (usize, &'static str);
const KEYS: &str = "k";
const VALUES: &str = "v";

/// Everything a forward keeps from one step to the next. `T` is a tensor, or its handle or stored
/// copy while a prefix is saved.
#[derive(Debug, Clone)]
pub(crate) struct State<T> {
    /// How many tokens its rows have room for.
    cap: usize,
    kept: BTreeMap<StateKey, (Keep, T)>,
}

impl<T> Default for State<T> {
    fn default() -> Self {
        Self { cap: 0, kept: BTreeMap::new() }
    }
}

impl<T> State<T> {
    fn values(&self) -> impl Iterator<Item = &T> {
        self.kept.values().map(|(_, v)| v)
    }

    /// Whether it can be resumed only where it was taken, not at an earlier token.
    fn recurrent(&self) -> bool {
        self.kept.values().any(|(keep, _)| *keep == Keep::Latest)
    }

    /// What has to be put back when tokens are taken back.
    fn latest(&self) -> Self
    where
        T: Clone,
    {
        let latest = self.kept.iter().filter(|(_, (keep, _))| *keep == Keep::Latest);
        Self { cap: self.cap, kept: latest.map(|(k, v)| (*k, v.clone())).collect() }
    }

    fn map<U, E>(&self, f: &mut impl FnMut(&T) -> Result<U, E>) -> Result<State<U>, E> {
        let kept = self.kept.iter().map(|(k, (keep, v))| Ok((*k, (*keep, f(v)?))));
        Ok(State { cap: self.cap, kept: kept.collect::<Result<_, E>>()? })
    }
}

/// A draft head's state, always level with its target's.
#[derive(Debug, Clone)]
pub(crate) struct Head<T> {
    state: State<T>,
    /// The target's hidden row of the last token, which the head reads with the next one.
    carry: T,
}

/// What a session keeps of its text, and what a saved prefix holds of it.
#[derive(Debug, Clone)]
pub(crate) struct ModelState<T> {
    target: State<T>,
    head: Option<Head<T>>,
}

impl<T> Default for ModelState<T> {
    fn default() -> Self {
        Self { target: State::default(), head: None }
    }
}

impl<T> ModelState<T> {
    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        let head = self.head.iter().flat_map(|h| h.state.values().chain([&h.carry]));
        self.target.values().chain(head)
    }

    pub(crate) fn map<U, E>(
        &self,
        mut f: impl FnMut(&T) -> Result<U, E>,
    ) -> Result<ModelState<U>, E> {
        let target = self.target.map(&mut f)?;
        let head = match &self.head {
            Some(h) => Some(Head { state: h.state.map(&mut f)?, carry: f(&h.carry)? }),
            None => None,
        };
        Ok(ModelState { target, head })
    }
}

/// How a step leaves a value it read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Left {
    /// Its kernel wrote it in place.
    InPlace,
    /// The step returns new rows, which go in after those of earlier tokens along this axis.
    Rows(usize),
    /// The step returns all of it anew.
    Whole,
}

/// A value a forward keeps, as its recording declared it.
#[derive(Debug, Clone)]
pub(crate) struct Kept {
    key: StateKey,
    keep: Keep,
    desc: TensorDesc,
    left: Left,
    /// Room for a copy from before the step and after each of its tokens, and the bytes between two.
    copies: Option<(TensorDesc, usize)>,
}

impl Keep {
    /// `desc` with room for `cap` tokens.
    fn with_room(self, desc: &TensorDesc, cap: usize) -> TensorDesc {
        let mut desc = desc.clone();
        if let Keep::Rows { axis, tokens } = self {
            desc.shape[axis] = (cap / tokens).max(1);
        }
        desc
    }
}

impl Kept {
    /// Its shape with room for `cap` tokens.
    fn with_room(&self, cap: usize) -> TensorDesc {
        self.keep.with_room(&self.desc, cap)
    }
}

struct Declared<'g> {
    kept: Kept,
    /// What earlier tokens left.
    last: Value<'g>,
    /// What this step returns for it.
    next: Option<Value<'g>>,
}

/// Recording-scoped handle to everything a forward keeps from one step to the next.
///
/// [`attend`](Self::attend), [`history`](Self::history), [`delta_net`](Self::delta_net), and
/// [`declare_in_place_rows`](Self::declare_in_place_rows) keep what their kernels need. State of
/// your own goes through [`rows`](Self::rows) or [`recurrent`](Self::recurrent). All of it is
/// saved with a prompt, forked, and taken back when a draft is rejected, with nothing more to
/// declare.
pub struct Kv<'g> {
    stateless: bool,
    kv_cap: usize,
    prefix_len: Option<Value<'g>>,
    valid_q_len: Value<'g>,
    kv_len_i32: Option<Value<'g>>,
    scatter_pos: Option<Value<'g>>,
    scatter_into_prefix: bool,
    snapshot_steps: bool,
    recorder: crate::author::net::InputRecorder<'g>,
    declared: BTreeMap<StateKey, Declared<'g>>,
    /// Shared layer -> target owner layer (for cycle detection).
    shared_links: BTreeMap<usize, usize>,
    /// Whether the K/V kernels can write this model's rows in place.
    in_place: bool,
    _brand: Brand<'g>,
}

impl<'g> Kv<'g> {
    pub(crate) fn new(
        stateless: bool,
        kv_cap: usize,
        prefix_len: Option<Value<'g>>,
        valid_q_len: Value<'g>,
        recorder: crate::author::net::InputRecorder<'g>,
    ) -> Self {
        Self {
            stateless,
            kv_cap,
            prefix_len,
            valid_q_len,
            kv_len_i32: None,
            scatter_pos: None,
            scatter_into_prefix: false,
            snapshot_steps: false,
            recorder,
            declared: BTreeMap::new(),
            shared_links: BTreeMap::new(),
            in_place: false,
            _brand: PhantomData,
        }
    }

    pub(crate) fn new_direct_decode(
        kv_cap: usize,
        prefix_len: Value<'g>,
        valid_q_len: Value<'g>,
        kv_len_i32: Value<'g>,
        scatter_pos: Value<'g>,
        snapshot_steps: bool,
        recorder: crate::author::net::InputRecorder<'g>,
    ) -> Self {
        Self {
            kv_len_i32: Some(kv_len_i32),
            scatter_pos: Some(scatter_pos),
            scatter_into_prefix: true,
            snapshot_steps,
            in_place: true,
            ..Self::new(false, kv_cap, Some(prefix_len), valid_q_len, recorder)
        }
    }

    /// Declares a kept value and returns what earlier tokens left: zeros before the first.
    fn declare(
        &mut self,
        layer: usize,
        name: &'static str,
        keep: Keep,
        desc: TensorDesc,
    ) -> AuthorResult<Value<'g>> {
        let key = (layer, name);
        if self.declared.contains_key(&key) {
            return Err(AuthorError::InvalidOp {
                op: "Kv".into(),
                detail: format!("layer {layer} already keeps a value named {name:?}"),
            });
        }
        let last = self.recorder.add_input(&format!("{STATE_INPUT}{layer}.{name}"), desc.clone());
        let kept = Kept { key, keep, desc, left: Left::InPlace, copies: None };
        self.declared.insert(key, Declared { kept, last, next: None });
        Ok(last)
    }

    /// Declares a value under a name of the author's, which can't be one that `attend` looks up.
    fn declare_own(
        &mut self,
        layer: usize,
        name: &'static str,
        keep: Keep,
        desc: TensorDesc,
    ) -> AuthorResult<Value<'g>> {
        if [KEYS, VALUES].contains(&name) {
            return Err(AuthorError::InvalidOp {
                op: "Kv".into(),
                detail: format!("layer {layer}: {name:?} is the name of `attend`'s own rows"),
            });
        }
        self.declare(layer, name, keep, desc)
    }

    /// What the step returns for a value its kernel doesn't write in place.
    fn leave(&mut self, layer: usize, name: &'static str, left: Left, next: Value<'g>) {
        if let Some(d) = self.declared.get_mut(&(layer, name)) {
            d.kept.left = left;
            d.next = Some(next);
        }
    }

    /// Room for a copy of a value written in place, from before each of the step's tokens, for a
    /// step whose tokens may be taken back. `stride` is the bytes between two copies.
    fn copies(
        &mut self,
        layer: usize,
        name: &'static str,
        desc: TensorDesc,
        stride: usize,
    ) -> Option<Value<'g>> {
        let d = self.declared.get_mut(&(layer, name)).filter(|_| self.snapshot_steps)?;
        d.kept.copies = Some((desc.clone(), stride));
        Some(self.recorder.add_input(&format!("{COPIES_INPUT}{layer}.{name}"), desc))
    }

    fn last(&self, layer: usize, name: &'static str) -> Option<Value<'g>> {
        self.declared.get(&(layer, name)).map(|d| d.last)
    }

    fn earlier_tokens(&self, op: &str) -> AuthorResult<Value<'g>> {
        self.prefix_len.ok_or_else(|| AuthorError::InvalidOp {
            op: op.into(),
            detail: "stateful recording has no prefix_len scalar".into(),
        })
    }

    fn resolve_owner(&self, start: usize) -> AuthorResult<usize> {
        let mut cur = start;
        let mut hops = 0usize;
        while let Some(&next) = self.shared_links.get(&cur) {
            hops += 1;
            if hops > self.shared_links.len() + 1 {
                return Err(AuthorError::InvalidOp {
                    op: "Kv::attend".into(),
                    detail: format!("cyclic Cache::Shared chain involving layer {start}"),
                });
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Attend `q` over the layer's cached prefix plus optional new `(k, v)` rows (`f0fb08ccc` §4).
    ///
    /// - `kv` MUST be `None` iff `cache` is `Cache::Shared(owner)`.
    /// - In stateful generation mode, reads `k_prefix`/`v_prefix` directly without full-KV copies
    ///   and registers `(k, v)` for atomic in-place `write_slice` commit.
    pub fn attend(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        cache: Cache,
        q: Value<'g>,
        kv: Option<(Value<'g>, Value<'g>)>,
        p: &Attn<'g>,
    ) -> AuthorResult<Value<'g>> {
        self.attend_with_dense_threshold(ops, layer, cache, q, kv, p, 0, 0)
    }

    /// Attend `q` over cached prefix + optional new `(k, v)` with optional compact sparse block
    /// selection (`p.select = Some(block_indices)` of shape `[seq_q, top_k_blocks + 2]` `I32`,
    /// block granularity `select_block_size`) and dense-causal shortcut threshold
    /// `mask_dense_up_to` (for Qwen4 QSA, `(top_k_blocks + 1) * kpool - 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_with_dense_threshold(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        cache: Cache,
        q: Value<'g>,
        kv: Option<(Value<'g>, Value<'g>)>,
        p: &Attn<'g>,
        select_block_size: usize,
        mask_dense_up_to: usize,
    ) -> AuthorResult<Value<'g>> {
        if p.bias.is_some() {
            return Err(AuthorError::Unsupported {
                op: "Kv::attend".into(),
                detail: "additive Bias is not supported in Kv::attend; use Attn::select for sparse block attention".into(),
            });
        }
        if p.query_rows.is_some() {
            return Err(AuthorError::Unsupported {
                op: "Kv::attend".into(),
                detail: "query_rows subsetting not yet supported in Kv::attend".into(),
            });
        }
        let select_blocks = p.select;
        if select_blocks.is_some() && select_block_size == 0 {
            return Err(AuthorError::InvalidOp {
                op: "Kv::attend".into(),
                detail: "Attn::select requires select_block_size > 0".into(),
            });
        }
        if select_blocks.is_none() && select_block_size != 0 {
            return Err(AuthorError::InvalidOp {
                op: "Kv::attend".into(),
                detail: "select_block_size > 0 requires Attn::select = Some(blocks)".into(),
            });
        }
        let mask = match p.causal {
            Causal::None => AttentionMask::Dense,
            Causal::BottomRight => AttentionMask::Causal,
            Causal::Block(block_size) => AttentionMask::BlockSparse { block_size },
        };
        let prec_override = match p.approx {
            Approx::Exact => Some(PrecisionReq::exact_dense()),
            Approx::MayApproximate { .. } => None,
            Approx::Int8Dense | Approx::SolBlockSparse { .. } => {
                Some(PrecisionReq::exact_dense().with_operand_quant(crate::exec::OperandQuantMask::INT8))
            }
        };
        match (cache, kv) {
            (Cache::Shared(src), None) => {
                if src == layer {
                    return Err(AuthorError::InvalidOp {
                        op: "Kv::attend".into(),
                        detail: format!("layer {layer} cannot share KV cache with itself"),
                    });
                }
                self.shared_links.insert(layer, src);
                let owner = self.resolve_owner(src)?;
                let (k_pre, v_pre) = self
                    .last(owner, KEYS)
                    .zip(self.last(owner, VALUES))
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "Kv::attend".into(),
                        detail: format!(
                            "Cache::Shared({src}) -> owner {owner} has no bound KV cache"
                        ),
                    })?;
                let pl = self.prefix_len.ok_or_else(|| AuthorError::InvalidOp {
                    op: "Kv::attend".into(),
                    detail: "Cache::Shared requires stateful prefix_len binding".into(),
                })?;
                ops.kv_attention(
                    "kv_attn",
                    q,
                    None,
                    None,
                    Some(k_pre),
                    Some(v_pre),
                    Some(pl),
                    self.valid_q_len,
                    None,
                    None,
                    false,
                    p.heads,
                    p.kv_heads,
                    p.head_dim,
                    mask,
                    p.scale.map(CanonicalF32::new),
                    None,
                    select_blocks,
                    select_block_size,
                    mask_dense_up_to,
                    prec_override,
                )
            }
            (Cache::Shared(_), Some(_)) => Err(AuthorError::InvalidOp {
                op: "Kv::attend".into(),
                detail: format!("Cache::Shared on layer {layer} must pass kv = None"),
            }),
            (Cache::Full | Cache::Sliding(_), None) => Err(AuthorError::InvalidOp {
                op: "Kv::attend".into(),
                detail: format!("layer {layer} with {cache:?} requires kv = Some((k, v))"),
            }),
            (Cache::Full | Cache::Sliding(_), Some((k, v))) => {
                let sliding_window = match cache {
                    Cache::Sliding(w) => Some(w),
                    Cache::Full | Cache::Shared(_) => None,
                };
                if self.stateless {
                    ops.kv_attention(
                        "kv_attn",
                        q,
                        Some(k),
                        Some(v),
                        None,
                        None,
                        None,
                        self.valid_q_len,
                        None,
                        None,
                        false,
                        p.heads,
                        p.kv_heads,
                        p.head_dim,
                        mask,
                        p.scale.map(CanonicalF32::new),
                        sliding_window,
                        select_blocks,
                        select_block_size,
                        mask_dense_up_to,
                        prec_override,
                    )
                } else {
                    let k_desc = ops.desc(k)?;
                    if k_desc.shape.len() != 4 {
                        return Err(AuthorError::InvalidShape {
                            op: "Kv::attend".into(),
                            detail: format!("k must be 4D BSHD, got {:?}", k_desc.shape),
                        });
                    }
                    let batch = k_desc.shape[0];
                    let kv_heads = k_desc.shape[2];
                    let head_dim = k_desc.shape[3];
                    let dtype = k_desc.dtype;
                    let rows = TensorDesc::new(
                        vec![batch, self.kv_cap, kv_heads, head_dim],
                        dtype,
                        Layout::Bshd,
                    );
                    let keep = Keep::Rows { axis: 1, tokens: 1 };
                    let (k_pre, v_pre) = match (self.last(layer, KEYS), self.last(layer, VALUES)) {
                        (Some(kp), Some(vp)) => (kp, vp),
                        _ => (
                            self.declare(layer, KEYS, keep, rows.clone())?,
                            self.declare(layer, VALUES, keep, rows)?,
                        ),
                    };
                    if self.scatter_into_prefix {
                        self.in_place &= matches!(cache, Cache::Full)
                            && matches!(head_dim, 64 | 128 | 256)
                            && matches!(dtype, DType::Bf16 | DType::Fp16);
                    } else {
                        self.leave(layer, KEYS, Left::Rows(1), k);
                        self.leave(layer, VALUES, Left::Rows(1), v);
                    }
                    let pl = self.earlier_tokens("Kv::attend")?;
                    ops.kv_attention(
                        "kv_attn",
                        q,
                        Some(k),
                        Some(v),
                        Some(k_pre),
                        Some(v_pre),
                        Some(pl),
                        self.valid_q_len,
                        self.kv_len_i32,
                        self.scatter_pos,
                        self.scatter_into_prefix,
                        p.heads,
                        p.kv_heads,
                        p.head_dim,
                        mask,
                        p.scale.map(CanonicalF32::new),
                        sliding_window,
                        select_blocks,
                        select_block_size,
                        mask_dense_up_to,
                        prec_override,
                    )
                }
            }
        }
    }

    /// Prepend the last `keep` valid historical rows for `(layer, name)` ahead of `x`, returning
    /// `[keep + n, ...]` along the sequence axis (for causal convolutions & rolling windows).
    pub fn history(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        name: &'static str,
        x: Value<'g>,
        keep: usize,
    ) -> AuthorResult<Value<'g>> {
        if keep == 0 {
            return Ok(x);
        }
        let x_desc = ops.desc(x)?;
        if x_desc.shape.is_empty() {
            return Err(AuthorError::InvalidShape {
                op: "Kv::history".into(),
                detail: "history requires rank >= 1 tensor".into(),
            });
        }
        let seq_axis = if x_desc.shape.len() >= 3 { 1 } else { 0 };
        if self.stateless {
            let mut pads = vec![(0usize, 0usize); x_desc.shape.len()];
            pads[seq_axis] = (keep, 0);
            ops.pad(x, &pads)
        } else {
            let mut prev_shape = x_desc.shape.clone();
            prev_shape[seq_axis] = keep;
            let row_bytes = prev_shape[seq_axis + 1..].iter().product::<usize>() * x_desc.dtype.byte_size();
            let prev_desc = TensorDesc::new(prev_shape.clone(), x_desc.dtype, x_desc.layout);
            let prev_val = self.declare_own(layer, name, Keep::Latest, prev_desc)?;
            let total = keep + x_desc.shape[seq_axis];
            if self.scatter_into_prefix {
                prev_shape[seq_axis] = total;
                let copies = TensorDesc::new(prev_shape, x_desc.dtype, x_desc.layout);
                let copies = self.copies(layer, name, copies, row_bytes);
                ops.concat_update_in0_tail(prev_val, x, seq_axis, copies)
            } else {
                let cat = ops.concat(&[prev_val, x], seq_axis)?;
                let next = ops.slice(cat, seq_axis, total - keep, keep)?;
                self.leave(layer, name, Left::Whole, next);
                Ok(cat)
            }
        }
    }

    /// Gated DeltaNet recurrent attention update (`f0fb08ccc` §4 — Qwen3.5 / Qwen4).
    pub fn delta_net(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        i: &DeltaNet<'g>,
    ) -> AuthorResult<Value<'g>> {
        let qd = ops.desc(i.q)?;
        let kd = ops.desc(i.k)?;
        let vd = ops.desc(i.v)?;
        let gd = ops.desc(i.gate)?;
        let bd = ops.desc(i.beta)?;
        if qd.shape != kd.shape
            || vd.shape.len() != 4
            || qd.shape.len() != 4
            || gd.shape != bd.shape
        {
            return Err(AuthorError::InvalidShape {
                op: "Kv::delta_net".into(),
                detail: format!(
                    "layer {layer} incompatible GDN shapes q={:?}, k={:?}, v={:?}, gate={:?}, beta={:?}",
                    qd.shape, kd.shape, vd.shape, gd.shape, bd.shape
                ),
            });
        }
        let batch = vd.shape[0];
        let num_v_heads = vd.shape[2];
        let head_dim = vd.shape[3];
        if self.stateless {
            let (y, _st) = ops.delta_net_op(
                "gdn",
                i.q,
                i.k,
                i.v,
                i.gate,
                i.beta,
                None,
                self.valid_q_len,
                false,
                None,
            )?;
            Ok(y)
        } else {
            let state_desc =
                TensorDesc::contiguous(vec![batch, num_v_heads, head_dim, head_dim], DType::F32);
            let state_bytes = batch * num_v_heads * head_dim * head_dim * DType::F32.byte_size();
            let state_in = self.declare(layer, "gdn", Keep::Latest, state_desc)?;
            let copies = TensorDesc::contiguous(
                vec![vd.shape[1], num_v_heads, head_dim, head_dim],
                DType::F32,
            );
            let copies = self.copies(layer, "gdn", copies, state_bytes);
            let (y, state_out) = ops.delta_net_op(
                "gdn",
                i.q,
                i.k,
                i.v,
                i.gate,
                i.beta,
                Some(state_in),
                self.valid_q_len,
                self.scatter_into_prefix,
                copies,
            )?;
            if !self.scatter_into_prefix {
                self.leave(layer, "gdn", Left::Whole, state_out);
            }
            Ok(y)
        }
    }

    /// Inspect the current step's KV capacity, valid query length, prefix cursor, and in-place
    /// scatter state for custom stateful kernels backed by [`Self::declare_in_place_rows`].
    #[inline]
    pub fn step_cursor(&self) -> InPlaceCursor<'g> {
        InPlaceCursor {
            stateless: self.stateless,
            kv_cap: self.kv_cap,
            prefix_len: self.prefix_len,
            valid_q_len: self.valid_q_len,
            scatter_pos: self.scatter_pos,
            scatter_into_prefix: self.scatter_into_prefix,
        }
    }

    /// Declare a row-indexed stateful buffer (`Keep::Rows`, eligible for `DeviceDirect` in-place
    /// CUDA-graph replay when `step_cursor().scatter_into_prefix` is true and automatic rollback
    /// on speculative draft rejection). Each `tokens` tokens share a row of its first dimension, so
    /// `desc` has `step_cursor().kv_cap / tokens` of them.
    ///
    /// Callers using out-of-place kernels (`!step_cursor().scatter_into_prefix`) MUST pass the
    /// returned updated buffer to [`Self::commit_in_place_rows`].
    pub fn declare_in_place_rows(
        &mut self,
        layer: usize,
        name: &'static str,
        tokens: usize,
        desc: TensorDesc,
    ) -> AuthorResult<Value<'g>> {
        if self.stateless {
            return Err(AuthorError::InvalidOp {
                op: "Kv::declare_in_place_rows".into(),
                detail: format!(
                    "layer {layer} '{name}': cannot declare in-place rows during stateless recording"
                ),
            });
        }
        let rows = self.kv_cap.checked_div(tokens).map(|n| n.max(1));
        if rows.is_none() || desc.shape.first() != rows.as_ref() || desc.shape.contains(&0) {
            return Err(AuthorError::InvalidShape {
                op: "Kv::declare_in_place_rows".into(),
                detail: format!(
                    "layer {layer} '{name}': {:?} hasn't a row for each {tokens} of {} tokens",
                    desc.shape, self.kv_cap
                ),
            });
        }
        self.declare_own(layer, name, Keep::Rows { axis: 0, tokens }, desc)
    }

    /// Record the out-of-place updated tensor for a buffer declared via
    /// [`Self::declare_in_place_rows`] when `step_cursor().scatter_into_prefix` is `false`.
    pub fn commit_in_place_rows(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        name: &'static str,
        updated: Value<'g>,
    ) -> AuthorResult<()> {
        let Some(d) = self.declared.get(&(layer, name)) else {
            return Err(AuthorError::InvalidOp {
                op: "Kv::commit_in_place_rows".into(),
                detail: format!("layer {layer} has no declared rows buffer named {name:?}"),
            });
        };
        if !matches!(d.kept.keep, Keep::Rows { .. }) {
            return Err(AuthorError::InvalidOp {
                op: "Kv::commit_in_place_rows".into(),
                detail: format!("layer {layer} {name:?} was not declared with Keep::Rows"),
            });
        }
        let left = ops.desc(updated)?;
        if (&left.shape, left.dtype) != (&d.kept.desc.shape, d.kept.desc.dtype) {
            return Err(AuthorError::InvalidShape {
                op: "Kv::commit_in_place_rows".into(),
                detail: format!(
                    "layer {layer} {name:?} was {:?} and leaves {left:?}",
                    d.kept.desc
                ),
            });
        }
        if !self.scatter_into_prefix {
            self.leave(layer, name, Left::Whole, updated);
        }
        Ok(())
    }

    /// State of your own with a row for each token: `x` is `[n, ..]`, one row for each token of this
    /// step. Returns every row so far, `x`'s included, and where `x`'s start.
    ///
    /// ```ignore
    /// let seen = kv.rows(o, layer, "gate", gate)?; // [room, d]
    /// let now = o.slice_at(seen.all, 0, seen.start, n)?; // `gate` again
    /// ```
    ///
    /// Rows after `x`'s are left over from drafts that were rejected: mask them, never read them.
    pub fn rows(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        name: &'static str,
        x: Value<'g>,
    ) -> AuthorResult<KvRows<'g>> {
        if self.stateless {
            return Ok(KvRows { all: x, start: Index::Const(0) });
        }
        let mut desc = ops.desc(x)?;
        let Some(room) = desc.shape.first_mut() else {
            return Err(AuthorError::InvalidShape {
                op: "Kv::rows".into(),
                detail: format!("layer {layer} {name:?} needs a row for each token, got a scalar"),
            });
        };
        *room = self.kv_cap;
        let last = self.declare_own(layer, name, Keep::Rows { axis: 0, tokens: 1 }, desc)?;
        let start = Index::Bound(self.earlier_tokens("Kv::rows")?);
        let all = ops.write_slice(last, &[(0, start)], x)?;
        self.leave(layer, name, Left::Rows(0), x);
        Ok(KvRows { all, start })
    }

    /// State of your own that every token changes. `step` gets the value the last token left, zeros
    /// of `desc` before the first, and returns the one this step leaves along with its result.
    ///
    /// ```ignore
    /// let y = kv.recurrent(o, layer, "average", desc, |last| {
    ///     let next = o.add(o.scale(last, 0.9)?, o.scale(mean, 0.1)?)?;
    ///     Ok((next, o.add(x, next)?))
    /// })?;
    /// ```
    ///
    /// When some tokens of a step are rejected, the value from before it is put back and the kept
    /// tokens are read again. That's right for any `step`, but slower than `history` and
    /// `delta_net`, whose kernels leave a copy after each token.
    pub fn recurrent<T>(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        name: &'static str,
        desc: TensorDesc,
        step: impl FnOnce(Value<'g>) -> AuthorResult<(Value<'g>, T)>,
    ) -> AuthorResult<T> {
        let last = self.declare_own(layer, name, Keep::Latest, desc.clone())?;
        let (next, out) = step(last)?;
        let left = ops.desc(next)?;
        if (&left.shape, left.dtype) != (&desc.shape, desc.dtype) {
            return Err(AuthorError::InvalidShape {
                op: "Kv::recurrent".into(),
                detail: format!("layer {layer} {name:?} was {desc:?} and leaves {left:?}"),
            });
        }
        self.leave(layer, name, Left::Whole, next);
        Ok(out)
    }

    /// What was declared, what the step returns for it in the same order, and whether every kernel
    /// that writes in place can.
    pub(crate) fn into_recorded(self) -> AuthorResult<(Vec<Kept>, Vec<Value<'g>>, bool)> {
        if !self.scatter_into_prefix {
            for (&(layer, name), d) in &self.declared {
                if d.next.is_none() {
                    return Err(AuthorError::InvalidOp {
                        op: "Kv::into_recorded".into(),
                        detail: format!(
                            "layer {layer} {name:?} was declared for stateful recording without committing an out-of-place update"
                        ),
                    });
                }
            }
        }
        let next = self.declared.values().filter_map(|d| d.next).collect();
        Ok((self.declared.into_values().map(|d| d.kept).collect(), next, self.in_place))
    }
}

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
    ids: Vec<u32>,
    media_spans: Vec<MediaSpan>,
    media_layouts: Vec<MediaLayout>,
    kinds: Vec<TokenKind>,
    positions: Vec<i32>,
    /// Optional 4-axis M-RoPE positions `[4 * len]` (`[T..., H..., W..., 0...]`) when multimodal
    /// media spans are present (Qwen3-VL / Qwen3.5).
    mrope_positions: Option<Vec<i32>>,
    /// Next logical M-RoPE position coordinate after the current sequence (`max(T, H, W) + 1`).
    next_mrope_pos: i32,
    turn_boundaries: Vec<usize>,
    role: Option<String>,
    vocab_size: Option<usize>,
    template_id: Option<String>,
    generation_prefix: String,
    effective_prompt: String,
    system_prefix_len: usize,
    /// The functions it offers the model.
    calls: Option<Arc<Calls>>,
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
    fn positions_of(&self, start: usize, end: usize) -> (Vec<i32>, bool) {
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
        let pos_offset = self.positions.last().map_or(0, |&p| p + 1);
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
        self.next_mrope_pos = self.positions.last().map_or(0, |&p| p + 1);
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

/// Options for `req.detokenize(role, ids, opts)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DetokenizeOpts {
    pub skip_special_tokens: bool,
}

impl Default for DetokenizeOpts {
    fn default() -> Self {
        Self {
            skip_special_tokens: true,
        }
    }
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
    fn read(&self) -> AuthorResult<&JsonSchema> {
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

// ============================================================================
// Session<'r>, KvView<'r>, and Generating<'s>
// ============================================================================

/// Read-only immutable KV snapshot produced by [`Session::snapshot`].
#[derive(Debug, Clone)]
pub struct KvView<'r> {
    role: String,
    consumed: usize,
    positions: Vec<i32>,
    layers: Vec<(usize, Tensor<'r>, Tensor<'r>)>,
}

impl<'r> KvView<'r> {
    fn new(session: &Session<'r>, state: Option<&State<Tensor<'r>>>, consumed: usize) -> Self {
        let kept = state.map(|s| &s.kept);
        let layers = kept.into_iter().flat_map(|kept| {
            kept.iter().filter(|((_, name), _)| *name == KEYS).filter_map(|(&(layer, _), (_, k))| {
                Some((layer, k.clone(), kept.get(&(layer, VALUES))?.1.clone()))
            })
        });
        Self {
            role: session.role.clone(),
            consumed,
            positions: session.history.positions()[..consumed.min(session.history.len())].to_vec(),
            layers: layers.collect(),
        }
    }

    #[inline]
    pub fn role(&self) -> &str {
        &self.role
    }

    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn positions(&self) -> &[i32] {
        &self.positions
    }

    pub fn layer_kv(&self, layer: usize) -> Option<(&Tensor<'r>, &Tensor<'r>)> {
        self.layers
            .iter()
            .find(|(l, _, _)| *l == layer)
            .map(|(_, k, v)| (k, v))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct LmBucketKey {
    role: String,
    model_ptr: usize,
    config_digest: Option<[u8; 32]>,
    weights_revision: u64,
    adapter_digest: u64,
    seq_len: usize,
    kv_cap: usize,
    out_len: usize,
    logits: bool,
    argmax: bool,
    hidden: bool,
    direct: bool,
    copies: bool,
    mrope_4d: bool,
    is_draft: bool,
    expert_slots: Option<SlotLayers>,
}

/// A model as [`room_of`] works it out for: its config, its weights and adapters, the card's bytes, and the whole GiB of RAM that its
/// experts can have.
pub(crate) type LmRoomKey = (Option<[u8; 32]>, (u64, u64), u64, u64);

/// What an input after the fixed ones binds.
#[derive(Debug, Clone, Copy)]
enum Bound {
    Kept(usize),
    Copies(usize),
    HostTable(usize),
    Window(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedLmGraph {
    graph: OpGraph,
    kept: Vec<Kept>,
    /// One for each input after the fixed ones.
    bound: Vec<Bound>,
    host_table_specs: Vec<RecordedHostTableSpec>,
    /// Whether a run may have less room than it was recorded with.
    any_room: bool,
    /// Whether the kernels that write kept values in place can.
    in_place: bool,
    has_hidden: bool,
    logits_dtype: DType,
    vocab: usize,
}

/// Request-scoped, transactional LLM KV & recurrent session (`f0fb08ccc` §4).
///
/// Tracks two cursors:
/// - `consumed` (`C`): logical rows materialized into target KV/recurrent state.
/// - `history` (`H`): canonical committed tokens. A valid materialization has `H == C`
///   or `H == C + 1`. A failed in-place replay can leave committed history with
///   no materialization (`C == 0`), requiring a verified prefix restore or fresh prefill.
///
/// Intentionally NOT `Clone` — use [`Self::fork`] for copy-on-write branching or
/// [`Self::snapshot`] for an immutable read-only [`KvView<'r>`].
pub struct Session<'r> {
    pub(crate) role: String,
    pub(crate) request_id: u64,
    pub(crate) request_nonce: u64,
    pub(crate) reusable: bool,
    pub(crate) model_ptr: Option<usize>,
    pub(crate) config_digest: Option<[u8; 32]>,
    pub(crate) weights_revision: Option<u64>,
    pub(crate) adapter_digest: Option<u64>,
    pub(crate) consumed: usize,
    pub(crate) history: Tokens,
    pub(crate) pending_token: Option<u32>,
    pub(crate) state: ModelState<Tensor<'r>>,
    /// The target's values as they were before its last step and after each of its tokens.
    copies: BTreeMap<StateKey, Tensor<'r>>,
    pub(crate) diagnostic_draft_rounds: VecDeque<Vec<u32>>,
    /// [`PROMPT_PIECE`].
    piece: usize,
    pub(crate) recorded_buckets: HashMap<LmBucketKey, Arc<RecordedLmGraph>>,
    pub(crate) rng_branch: u64,
    _brand: Brand<'r>,
}

impl<'r> Session<'r> {
    pub(crate) fn new(
        role: impl Into<String>,
        request_id: u64,
        request_nonce: u64,
    ) -> Self {
        Self {
            role: role.into(),
            request_id,
            request_nonce,
            reusable: false,
            model_ptr: None,
            config_digest: None,
            weights_revision: None,
            adapter_digest: None,
            consumed: 0,
            history: Tokens::from_ids(&[]),
            pending_token: None,
            state: ModelState::default(),
            copies: BTreeMap::new(),
            diagnostic_draft_rounds: VecDeque::new(),
            piece: PROMPT_PIECE,
            recorded_buckets: HashMap::new(),
            rng_branch: 0,
            _brand: PhantomData,
        }
    }

    /// Diagnostic control supplying deterministic forced draft proposal rounds (0..=k match
    /// conformance testing without enabling `DraftPolicy::Auto`).
    pub fn with_diagnostic_draft_rounds(mut self, rounds: Vec<Vec<u32>>) -> Self {
        self.diagnostic_draft_rounds = VecDeque::from(rounds);
        self
    }

    /// Opt this session into reading and publishing materialized prefixes in the §6 memoization
    /// store (`f0fb08ccc` §4).
    pub fn reusable(mut self) -> Self {
        self.reusable = true;
        self
    }

    /// Committed token IDs, including any unconsumed pending terminal token (`H`).
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        self.history.ids()
    }

    /// Complete committed token history with positions, kinds, and checked media lineage (`H`).
    #[inline]
    pub fn history(&self) -> Tokens {
        self.history.clone()
    }

    /// Number of logical rows actually materialized into target KV state (`C`).
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// Number of logical rows the draft head has read: as many as the target, or none.
    #[inline]
    pub fn draft_consumed(&self) -> usize {
        if self.state.head.is_some() { self.consumed } else { 0 }
    }

    // A step that wrote in place and failed may have left some values a token ahead of others.
    // The history stays, so what is gone is only read again.
    fn forget_state(&mut self) {
        self.consumed = 0;
        self.pending_token = None;
        self.state = ModelState::default();
        self.copies.clear();
    }

    fn head_back_to(&mut self, before: Option<(State<Tensor<'r>>, Tensor<'r>)>) {
        if let (Some(head), Some((latest, carry))) = (&mut self.state.head, before) {
            head.state.kept.extend(latest.kept);
            head.carry = carry;
        }
    }

    fn state_read_by(&mut self, head: bool) -> AuthorResult<&mut State<Tensor<'r>>> {
        match (head, &mut self.state.head) {
            (false, _) => Ok(&mut self.state.target),
            (true, Some(head)) => Ok(&mut head.state),
            (true, None) => Err(AuthorError::InvalidOp {
                op: "Request::generate(draft)".into(),
                detail: "the draft head hasn't read the tokens before these".into(),
            }),
        }
    }

    /// Copy-on-write branch inheriting committed `C`, `H`, and any pending token without copying
    /// device buffers (`f0fb08ccc` §4). Writes on either parent or fork automatically detach
    /// shared buffers before mutating so sibling state is never affected.
    pub fn fork(&self) -> AuthorResult<Session<'r>> {
        let mut branch = self.shared_state();
        branch.rng_branch = NEXT_SESSION_BRANCH.fetch_add(1, Ordering::Relaxed);
        branch.recorded_buckets = self.recorded_buckets.clone();
        Ok(branch)
    }

    // The same buffers: the first step to write one copies it first (`ready_state`). No graph clones
    // or RNG branch allocation for internal transaction snapshots.
    fn shared_state(&self) -> Self {
        Self {
            role: self.role.clone(),
            request_id: self.request_id,
            request_nonce: self.request_nonce,
            reusable: self.reusable,
            model_ptr: self.model_ptr,
            config_digest: self.config_digest,
            weights_revision: self.weights_revision,
            adapter_digest: self.adapter_digest,
            consumed: self.consumed,
            history: self.history.clone(),
            pending_token: self.pending_token,
            state: self.state.clone(),
            copies: BTreeMap::new(),
            diagnostic_draft_rounds: VecDeque::new(),
            piece: self.piece,
            recorded_buckets: HashMap::new(),
            rng_branch: self.rng_branch,
            _brand: PhantomData,
        }
    }

    /// Take an immutable read-only per-layer K/V snapshot (`f0fb08ccc` §4).
    ///
    /// Refuses with a typed error if an unconsumed pending token exists (`H != C`) rather than
    /// exposing a shorter cache as complete.
    pub fn snapshot(&self) -> Pending<'r, KvView<'r>> {
        if self.pending_token.is_some() || self.history.len() != self.consumed {
            return Pending::ready(Err(AuthorError::InvalidOp {
                op: "Session::snapshot".into(),
                detail: format!(
                    "cannot snapshot session with unconsumed pending token (consumed={}, committed={})",
                    self.consumed,
                    self.history.len()
                ),
            }));
        }
        Pending::ready(Ok(KvView::new(self, Some(&self.state.target), self.consumed)))
    }

    /// Take an immutable read-only snapshot of the private `ShiftedOwnKv` draft KV layers
    /// (diagnostic/oracle conformance verification; returns empty layers when no draft KV exists).
    pub fn draft_snapshot(&self) -> Pending<'r, KvView<'r>> {
        let head = self.state.head.as_ref().map(|h| &h.state);
        Pending::ready(Ok(KvView::new(self, head, self.draft_consumed())))
    }
}

/// Incremental generation stream handle returned by `req.generate(&mut session, ...)` (`f0fb08ccc` §4).
///
/// Borrows the [`Session`] exclusively (`'s`) without borrowing `&mut Request`, yields committed
/// ordered [`TextDelta`] stream events incrementally BEFORE generation completes, and implements
/// `IntoFuture<Output = AuthorResult<Generated>>`.
#[must_use = "Generating handle must be awaited"]
pub struct Generating<'s, 'r> {
    runner: Option<Box<GenerateRunner<'s, 'r>>>,
    outcome: Option<AuthorResult<Generated>>,
    events: VecDeque<TextDelta>,
}

impl<'s, 'r> Generating<'s, 'r> {
    pub(crate) fn ready(outcome: AuthorResult<Generated>, events: Vec<TextDelta>) -> Self {
        Self {
            runner: None,
            outcome: Some(outcome),
            events: VecDeque::from(events),
        }
    }

    pub(crate) fn running(runner: GenerateRunner<'s, 'r>) -> Self {
        Self {
            runner: Some(Box::new(runner)),
            outcome: None,
            events: VecDeque::new(),
        }
    }

    /// Advance generation by AT MOST ONE incremental step (prefill or 1 decode / verification
    /// step). Returns `true` if more steps remain, or `false` once a terminal outcome is ready.
    pub fn step_one(&mut self) -> bool {
        self.advance_one_step()
    }

    fn advance_one_step(&mut self) -> bool {
        if self.outcome.is_some() {
            return false;
        }
        let Some(runner) = self.runner.as_mut() else {
            return false;
        };
        if let Some(done) = runner.step_once(&mut self.events) {
            self.outcome = Some(done);
            self.runner = None;
            return false;
        }
        true
    }

    /// Whether generation has reached a terminal outcome (completed, stopped, cancelled, or failed).
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.outcome.is_some()
    }

    /// Drive generation incrementally until the next committed stream delta is ready, returning it
    /// immediately while subsequent decode steps remain in flight.
    pub fn next_event(&mut self) -> Option<TextDelta> {
        loop {
            if let Some(ev) = self.events.pop_front() {
                return Some(ev);
            }
            if self.outcome.is_some() {
                return None;
            }
            if !self.advance_one_step() {
                return self.events.pop_front();
            }
        }
    }

    /// Drain all remaining committed stream deltas in exact sequence order (driving generation to
    /// completion if still in flight).
    pub fn drain_events(&mut self) -> Vec<TextDelta> {
        let mut out = Vec::new();
        while let Some(ev) = self.next_event() {
            out.push(ev);
        }
        out
    }

    /// Inspect currently buffered committed stream deltas without advancing or consuming them.
    pub fn events(&self) -> Vec<&TextDelta> {
        self.events.iter().collect()
    }
}

/// Future resolved when awaiting [`Generating<'s, 'r>`].
pub struct GeneratingFuture<'s, 'r> {
    inner: Generating<'s, 'r>,
}

impl<'s, 'r> IntoFuture for Generating<'s, 'r> {
    type Output = AuthorResult<Generated>;
    type IntoFuture = GeneratingFuture<'s, 'r>;

    fn into_future(self) -> Self::IntoFuture {
        GeneratingFuture { inner: self }
    }
}

impl Future for GeneratingFuture<'_, '_> {
    type Output = AuthorResult<Generated>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        // Cooperative worker-driven execution: advance AT MOST ONE step per poll so multiple
        // concurrent generations sharing one worker & memory budget interleave fairly (DESIGN.md).
        if this.inner.outcome.is_none() && this.inner.runner.is_some() {
            this.inner.advance_one_step();
        }
        if let Some(out) = this.inner.outcome.take() {
            Poll::Ready(out)
        } else if this.inner.runner.is_some() {
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(Err(AuthorError::InvalidOp {
                op: "Generating::poll".into(),
                detail: "Generating future polled after completion".into(),
            }))
        }
    }
}

// ============================================================================
// Host Telemetry & Reusable Prefix Memoization Cache (NOT exported in prelude)
// ============================================================================

/// Host-side telemetry counters for native LLM execution (`SessionRequestHost::llm_stats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmRuntimeStats {
    pub graph_recordings: u64,
    pub graph_reuses: u64,
    pub in_place_kv_writes: u64,
    pub cow_kv_writes: u64,
    pub kv_grows: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    /// Elapsed microseconds for the most recent prefill forward step.
    pub last_prefill_us: u64,
    /// Elapsed microseconds from generation start to first committed token (TTFT).
    pub last_ttft_us: u64,
    /// Elapsed microseconds from generation start to first non-empty visible text chunk.
    pub last_first_visible_text_us: u64,
    /// Cumulative elapsed microseconds spent inside 1-token decode forwards in the last call.
    pub last_decode_us: u64,
    /// Uncached prompt suffix tokens evaluated during the most recent prefill.
    pub last_prefill_tokens: u64,
    /// Number of 1-token decode forward steps executed during the most recent call.
    pub last_decode_steps: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum LlmStatEvent {
    GraphRecorded,
    GraphReused,
    InPlaceKvWrite,
    CowKvWrite,
    KvGrow,
    PrefixCacheHit,
    PrefixCacheMiss,
    Timing {
        prefill_us: u64,
        ttft_us: u64,
        first_visible_text_us: u64,
        decode_us: u64,
        prefill_tokens: u64,
        decode_steps: u64,
    },
}

/// Canonical ordered media span record used by BOTH active-session and `.reusable()` prefix
/// validation so identical placeholder layouts with different media payloads or layouts NEVER
/// alias (`cr-445` / Codex P2).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PrefixMediaSpan {
    pub(crate) start: usize,
    pub(crate) len: usize,
    pub(crate) digest: [u8; 32],
    pub(crate) layout: Option<MediaLayout>,
}

/// Borrowed prefix candidate validated uniformly across active `Session` and `.reusable()` cache.
pub(crate) struct PrefixCandidate<'a> {
    pub(crate) authority_scope: Option<&'a str>,
    pub(crate) role: &'a str,
    pub(crate) model_ptr: usize,
    pub(crate) config_digest: [u8; 32],
    pub(crate) weights_revision: u64,
    pub(crate) adapter_digest: u64,
    pub(crate) template_id: Option<&'a str>,
    pub(crate) consumed: usize,
    pub(crate) tokens: &'a [u32],
    pub(crate) positions: &'a [i32],
    pub(crate) mrope_positions: Option<&'a [i32]>,
    pub(crate) kinds: &'a [TokenKind],
    pub(crate) media_spans: &'a [PrefixMediaSpan],
    pub(crate) has_recurrent: bool,
}

/// Single authoritative prefix validator shared by BOTH active-session matching AND `.reusable()`
/// prefix-cache lookup (`cr-445` / Codex P2).
///
/// Validates:
/// 1. Explicit authority scope isolation (`authority_scope`) plus full binding identity (`role`,
///    `model_ptr`, `config_digest`, `weights_revision`, `adapter_digest`, `template_id`).
/// 2. Full ordered token IDs, 1D positions, 4D M-RoPE positions, and `TokenKind`s.
/// 3. Full ordered media spans (`start`, `len`, content `digest`, and resolved `MediaLayout`),
///    capping the match strictly BEFORE the first differing media span and never splitting a span.
/// 4. Recurrent/GDN exact-boundary discipline (never rewinding a recurrent matrix backwards).
pub(crate) fn validate_reusable_prefix(
    cached: &PrefixCandidate<'_>,
    query: &PrefixCandidate<'_>,
) -> usize {
    if cached.authority_scope != query.authority_scope
        || cached.role != query.role
        || cached.model_ptr != query.model_ptr
        || cached.config_digest != query.config_digest
        || cached.weights_revision != query.weights_revision
        || cached.adapter_digest != query.adapter_digest
        || cached.template_id != query.template_id
    {
        return 0;
    }

    let cached_total = cached.tokens.len();
    let query_total = query.tokens.len();
    let max_cmp = cached
        .consumed
        .min(cached_total)
        .min(query_total)
        .min(cached.positions.len())
        .min(query.positions.len())
        .min(cached.kinds.len())
        .min(query.kinds.len());

    let pos_4d =
        |positions: &[i32], mrope: Option<&[i32]>, total_len: usize, idx: usize| -> [i32; 4] {
            if let Some(mr) = mrope
                && mr.len() >= 4 * total_len
            {
                [
                    mr[idx],
                    mr[total_len + idx],
                    mr[2 * total_len + idx],
                    mr[3 * total_len + idx],
                ]
            } else {
                [
                    positions[idx],
                    positions[idx],
                    positions[idx],
                    positions[idx],
                ]
            }
        };

    let mut lcp = 0usize;
    while lcp < max_cmp
        && cached.tokens[lcp] == query.tokens[lcp]
        && cached.positions[lcp] == query.positions[lcp]
        && cached.kinds[lcp] == query.kinds[lcp]
        && pos_4d(cached.positions, cached.mrope_positions, cached_total, lcp)
            == pos_4d(query.positions, query.mrope_positions, query_total, lcp)
    {
        lcp += 1;
    }

    let c_spans: Vec<&PrefixMediaSpan> = cached
        .media_spans
        .iter()
        .filter(|s| s.start < lcp)
        .collect();
    let q_spans: Vec<&PrefixMediaSpan> = query
        .media_spans
        .iter()
        .filter(|s| s.start < lcp)
        .collect();
    for k in 0..c_spans.len().max(q_spans.len()) {
        match (c_spans.get(k), q_spans.get(k)) {
            (Some(cs), Some(qs)) => {
                if cs.start != qs.start
                    || cs.len != qs.len
                    || cs.digest != qs.digest
                    || cs.layout != qs.layout
                {
                    lcp = lcp.min(cs.start.min(qs.start));
                    break;
                }
                if cs.start + cs.len > lcp {
                    lcp = lcp.min(cs.start);
                    break;
                }
            }
            (Some(s), None) | (None, Some(s)) => {
                lcp = lcp.min(s.start);
                break;
            }
            (None, None) => break,
        }
    }

    if cached.has_recurrent {
        if lcp == cached.consumed && lcp < query_total {
            lcp
        } else {
            0
        }
    } else {
        lcp.min(query_total.saturating_sub(1))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LlmPrefixQuery {
    pub(crate) authority_scope: Option<String>,
    pub(crate) role: String,
    pub(crate) model_ptr: usize,
    pub(crate) config_digest: [u8; 32],
    pub(crate) weights_revision: u64,
    pub(crate) adapter_digest: u64,
    pub(crate) template_id: Option<String>,
    pub(crate) tokens: Vec<u32>,
    pub(crate) positions: Vec<i32>,
    pub(crate) mrope_positions: Option<Vec<i32>>,
    pub(crate) kinds: Vec<TokenKind>,
    pub(crate) media_spans: Vec<PrefixMediaSpan>,
    /// How this answer is to be drafted; `Off` if it can't be.
    pub(crate) drafts: DraftPolicy,
}

/// The tokens a prompt starts with, and what the model keeps of them.
#[derive(Debug, Clone, Default)]
pub(crate) struct CachedPrefixEntry {
    pub(crate) authority_scope: Option<String>,
    pub(crate) role: String,
    pub(crate) model_ptr: usize,
    pub(crate) config_digest: [u8; 32],
    pub(crate) weights_revision: u64,
    pub(crate) adapter_digest: u64,
    pub(crate) template_id: Option<String>,
    pub(crate) consumed: usize,
    /// Where its last turn starts: a later prompt of the same conversation matches up to here.
    pub(crate) next_turn_at: usize,
    /// It holds only the system turn, which other conversations share.
    pub(crate) is_system: bool,
    pub(crate) tokens: Vec<u32>,
    pub(crate) positions: Vec<i32>,
    pub(crate) mrope_positions: Option<Vec<i32>>,
    pub(crate) kinds: Vec<TokenKind>,
    pub(crate) media_spans: Vec<PrefixMediaSpan>,
    pub(crate) state: ModelState<DeviceTensorId>,
    pub(crate) last_used_seq: u64,
}

/// Bounded LRU prefix cache owned by [`crate::author::AuthorSession`] storing materialized
/// device-resident KV & coupled recurrent prefixes (NEVER logits!).
pub(crate) struct LlmPrefixCache {
    max_entries: usize,
    entries: Vec<CachedPrefixEntry>,
}

impl CachedPrefixEntry {
    fn candidate(&self) -> PrefixCandidate<'_> {
        PrefixCandidate {
            authority_scope: self.authority_scope.as_deref(),
            role: &self.role,
            model_ptr: self.model_ptr,
            config_digest: self.config_digest,
            weights_revision: self.weights_revision,
            adapter_digest: self.adapter_digest,
            template_id: self.template_id.as_deref(),
            consumed: self.consumed,
            tokens: &self.tokens,
            positions: &self.positions,
            mrope_positions: self.mrope_positions.as_deref(),
            kinds: &self.kinds,
            media_spans: &self.media_spans,
            has_recurrent: self.state.target.recurrent(),
        }
    }

    fn bytes(&self) -> u64 {
        bytes_of([self])
    }

    /// Up to which token nobody writes into its rows. Other conversations begin with the system turn too: they'd get the room of the
    /// one that wrote on behind it.
    pub(crate) fn saves(&self) -> usize {
        if self.is_system { usize::MAX } else { self.consumed }
    }
}

/// What `entries` take. Those of one conversation share their rows.
fn bytes_of<'a>(entries: impl IntoIterator<Item = &'a CachedPrefixEntry>) -> u64 {
    let values = entries.into_iter().flat_map(|entry| entry.state.values());
    values.map(|value| (value.id(), value.byte_len())).collect::<BTreeMap<_, _>>().into_values().sum()
}

#[test]
fn a_shorter_prefix_with_the_head_is_not_worth_reading_a_picture_again() {
    use DraftPolicy::{Auto, Force, Off};
    let mut store = crate::exec::DeviceTensorStore::new();
    let mut tensor = || store.insert_cpu_resident(TensorDesc::contiguous([1], DType::F32), vec![0; 4]).unwrap();
    // The head has read four tokens, the model ten.
    for (picture, drafts, best) in
        [(3, Auto, 4), (4, Auto, 10), (9, Auto, 10), (10, Auto, 4), (4, Force(2), 4), (3, Off, 10)]
    {
        let spans = |n: usize| {
            let span = PrefixMediaSpan { start: picture, len: 1, digest: [7; 32], layout: None };
            Vec::from_iter(Some(span).filter(|span| span.start < n))
        };
        let mut cache = LlmPrefixCache::new(4);
        for (n, has_head) in [(4, true), (10, false)] {
            let kept = BTreeMap::from([((0, "gdn"), (Keep::Latest, tensor()))]);
            let head = has_head.then(|| Head { state: State { cap: 0, kept: BTreeMap::new() }, carry: tensor() });
            let entry = CachedPrefixEntry {
                consumed: n,
                tokens: vec![2; n],
                positions: (0..n as i32).collect(),
                kinds: vec![TokenKind::Text; n],
                media_spans: spans(n),
                state: ModelState { target: State { cap: 0, kept }, head },
                ..Default::default()
            };
            assert!(cache.insert(entry, 1 << 20).is_empty());
        }
        let query = LlmPrefixQuery {
            authority_scope: None,
            role: String::new(),
            model_ptr: 0,
            config_digest: [0; 32],
            weights_revision: 0,
            adapter_digest: 0,
            template_id: None,
            tokens: vec![2; 12],
            positions: (0..12).collect(),
            mrope_positions: None,
            kinds: vec![TokenKind::Text; 12],
            media_spans: spans(12),
            drafts,
        };
        let found = cache.lookup_best(&query).map(|(n, _)| n);
        assert_eq!(found, Some(best), "a picture at {picture}, {drafts:?}");
    }
}

#[test]
fn oversized_prefix_does_not_displace_a_smaller_cached_turn() {
    let mut store = crate::exec::DeviceTensorStore::new();
    let mut cache = LlmPrefixCache::new(2);
    let mut make = |n| {
        let dev = store.insert_cpu_resident(TensorDesc::contiguous([n], DType::F32), vec![0; n * 4]).unwrap();
        let kept = BTreeMap::from([((0, "gdn"), (Keep::Latest, dev))]);
        let state = ModelState { target: State { cap: 0, kept }, head: None };
        CachedPrefixEntry { state, ..Default::default() }
    };
    let small = make(4);
    let large = make(5);
    let id = large.state.values().next().unwrap().id();
    assert!(cache.insert(small, 16).is_empty());
    let released = cache.insert(large, 16);
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].id(), id);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.entries[0].bytes(), 16);
}

#[test]
fn a_saved_chat_that_lost_a_tensor_is_not_read() {
    let mut store = crate::exec::DeviceTensorStore::new();
    let mut tensor = || store.insert_cpu_resident(TensorDesc::contiguous([1], DType::F32), vec![0; 4]).unwrap();
    let mut cache = LlmPrefixCache::new(4);
    let [whole, lost, other] = [(); 3].map(|()| tensor());
    for (tokens, state) in [(1, vec![&whole]), (2, vec![&lost, &other])] {
        let kept = state.into_iter().enumerate().map(|(layer, value)| ((layer, "gdn"), (Keep::Latest, value.clone()))).collect();
        let state = ModelState { target: State { cap: 0, kept }, head: None };
        cache.insert(CachedPrefixEntry { tokens: vec![tokens], state, ..Default::default() }, 1 << 20);
    }
    let released = cache.take_lost(|saved| saved.id() != lost.id());
    assert_eq!(released.iter().map(DeviceTensorId::id).collect::<Vec<_>>(), [lost.id(), other.id()]);
    assert_eq!((cache.entries.len(), cache.entries[0].tokens.clone()), (1, vec![1]));
}

impl LlmPrefixCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many tokens the best entry shares with `query`, and its state.
    pub(crate) fn lookup_best(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> Option<(usize, ModelState<DeviceTensorId>)> {
        let query_cand = PrefixCandidate {
            authority_scope: query.authority_scope.as_deref(),
            role: &query.role,
            model_ptr: query.model_ptr,
            config_digest: query.config_digest,
            weights_revision: query.weights_revision,
            adapter_digest: query.adapter_digest,
            template_id: query.template_id.as_deref(),
            consumed: query.tokens.len(),
            tokens: &query.tokens,
            positions: &query.positions,
            mrope_positions: query.mrope_positions.as_deref(),
            kinds: &query.kinds,
            media_spans: &query.media_spans,
            has_recurrent: false,
        };
        // The longest match, and the longest that can be drafted from.
        let (mut best, mut drafted) = ((0, 0), (0, 0));
        for (idx, entry) in self.entries.iter().enumerate() {
            let lcp = validate_reusable_prefix(&entry.candidate(), &query_cand);
            if lcp > best.0 {
                best = (lcp, idx);
            }
            if entry.state.head.is_some() && lcp == entry.consumed && lcp > drafted.0 {
                drafted = (lcp, idx);
            }
        }
        let mut media = query.media_spans.iter().map(|span| span.start);
        if query.drafts != DraftPolicy::Off
            && drafted.0 > 0
            && best.0 - drafted.0 <= DRAFT_PREFIX_MAX_REREAD_TOKENS
            && !(query.drafts == DraftPolicy::Auto && media.any(|start| (drafted.0..best.0).contains(&start)))
        {
            best = drafted;
        }
        let (best_lcp, idx) = best;
        if best_lcp == 0 {
            return None;
        }
        self.entries[idx].last_used_seq = saved_chats::now();
        let mut state = self.entries[idx].state.clone();
        // The head can't be cut back: what it reads next is the target's row of the last token.
        if best_lcp < self.entries[idx].consumed {
            state.head = None;
        }
        Some((best_lcp, state))
    }

    fn entry_release_ids(entry: CachedPrefixEntry, out: &mut Vec<DeviceTensorId>) {
        out.extend(entry.state.values().cloned());
    }

    /// The entries `entry` leaves with nothing to add. Without recurrent state it can be cut back to
    /// any earlier turn, so it replaces every older point of its conversation. Recurrent state only
    /// restores where it was taken, so the point before it stays, for editing the last message.
    fn superseded_by(&self, entry: &CachedPrefixEntry) -> Vec<usize> {
        let next = entry.candidate();
        let mut earlier: Vec<usize> = Vec::new();
        let mut gone = Vec::new();
        for (idx, old) in self.entries.iter().enumerate().filter(|(_, old)| !old.is_system) {
            let shared = validate_reusable_prefix(&old.candidate(), &next);
            if shared == 0 {
                continue;
            }
            if old.state.target.recurrent() {
                earlier.push(idx);
            } else if shared >= old.next_turn_at {
                gone.push(idx);
            }
        }
        if let Some(keep) = earlier.iter().copied().max_by_key(|&i| self.entries[i].consumed) {
            gone.extend(earlier.into_iter().filter(|&i| i != keep));
        }
        gone.sort_unstable();
        gone
    }

    /// Return the retained IDs for release if this prefix alone exceeds the budget.
    /// Otherwise, make space for it by removing least recently used entries.
    pub(crate) fn insert(
        &mut self,
        mut entry: CachedPrefixEntry,
        max_bytes: u64,
    ) -> Vec<DeviceTensorId> {
        let mut to_release = Vec::new();
        if self.max_entries == 0 || entry.bytes() > max_bytes {
            Self::entry_release_ids(entry, &mut to_release);
            return to_release;
        }
        entry.last_used_seq = saved_chats::now();

        if let Some(pos) = self.entries.iter().position(|e| {
            e.authority_scope == entry.authority_scope
                && e.role == entry.role
                && e.model_ptr == entry.model_ptr
                && e.config_digest == entry.config_digest
                && e.weights_revision == entry.weights_revision
                && e.adapter_digest == entry.adapter_digest
                && e.template_id == entry.template_id
                && e.consumed == entry.consumed
                && e.tokens == entry.tokens
                && e.positions == entry.positions
                && e.mrope_positions == entry.mrope_positions
                && e.media_spans == entry.media_spans
        }) {
            let old = self.entries.remove(pos);
            Self::entry_release_ids(old, &mut to_release);
        }

        for idx in self.superseded_by(&entry).into_iter().rev() {
            Self::entry_release_ids(self.entries.remove(idx), &mut to_release);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries || bytes_of(self.entries.iter().chain([&entry])) > max_bytes)
        {
            let oldest = (0..self.entries.len())
                .min_by_key(|&i| self.entries[i].last_used_seq)
                .unwrap_or(0);
            Self::entry_release_ids(self.entries.remove(oldest), &mut to_release);
        }
        self.entries.push(entry);
        to_release
    }

    /// The tensor `id` is `grown` now, with more rows behind those that entries have of it.
    pub(crate) fn grew(&mut self, id: u64, grown: &DeviceTensorId) {
        let states = self.entries.iter_mut().flat_map(|entry| {
            let state = &mut entry.state;
            [&mut state.target].into_iter().chain(state.head.as_mut().map(|head| &mut head.state))
        });
        for State { cap, kept } in states {
            for (keep, value) in kept.values_mut().filter(|(_, value)| value.id() == id) {
                if let Keep::Rows { axis, tokens } = *keep {
                    *cap = (*cap).max(grown.desc().shape[axis] * tokens);
                }
                *value = grown.clone();
            }
        }
    }

    /// Drops the entries of which something isn't kept any more, and returns their tensors for release.
    pub(crate) fn take_lost(&mut self, kept: impl Fn(&DeviceTensorId) -> bool) -> Vec<DeviceTensorId> {
        let mut to_release = Vec::new();
        for lost in self.entries.extract_if(.., |entry| !entry.state.values().all(&kept)) {
            Self::entry_release_ids(lost, &mut to_release);
        }
        to_release
    }

    /// Drops the entries that `which` says, and returns their tensors for release.
    pub(crate) fn drop_those(&mut self, which: impl Fn(&CachedPrefixEntry) -> bool) -> Vec<DeviceTensorId> {
        let mut to_release = Vec::new();
        self.entries.extract_if(.., |entry| which(entry)).for_each(|entry| Self::entry_release_ids(entry, &mut to_release));
        to_release
    }

    /// Takes entries, the longest unused first and with each those that share its rows, until they free `bytes`. `frees`: how many
    /// one of their tensors does; `None` if somebody else needs it, and then its entries stay. The longest unused is the first.
    pub(crate) fn take_until(&mut self, bytes: u64, frees: impl Fn(&DeviceTensorId) -> Option<u64>) -> Vec<CachedPrefixEntry> {
        self.entries.sort_by_key(|entry| entry.last_used_seq);
        let ids = |entry: &CachedPrefixEntry| entry.state.values().map(DeviceTensorId::id).collect::<BTreeSet<u64>>();
        let (mut rest, mut taken, mut freed) = (std::mem::take(&mut self.entries), Vec::new(), 0);
        while freed < bytes && !rest.is_empty() {
            let mut together = vec![rest.remove(0)];
            let mut shared = ids(&together[0]);
            loop {
                let more: Vec<_> = rest.extract_if(.., |entry| !ids(entry).is_disjoint(&shared)).collect();
                if more.is_empty() {
                    break;
                }
                shared.extend(more.iter().flat_map(ids));
                together.extend(more);
            }
            let each: BTreeMap<_, _> = together.iter().flat_map(|entry| entry.state.values()).map(|tensor| (tensor.id(), frees(tensor))).collect();
            match each.into_values().sum::<Option<u64>>() {
                Some(more) => {
                    freed += more;
                    taken.extend(together);
                }
                None => self.entries.extend(together),
            }
        }
        self.entries.extend(rest);
        taken.sort_by_key(|entry| entry.last_used_seq);
        taken
    }

    /// Drain all entries and return their retained `DeviceTensorId`s for release.
    pub(crate) fn drain_all(&mut self) -> Vec<DeviceTensorId> {
        let mut to_release = Vec::new();
        for entry in self.entries.drain(..) {
            Self::entry_release_ids(entry, &mut to_release);
        }
        to_release
    }

    /// Remove all entries scoped to `project` (exact scope match or `"project:<project>:..."`)
    /// and return `(removed_count, device_ids_to_release)`.
    pub(crate) fn forget_scope(&mut self, project: &str) -> (usize, Vec<DeviceTensorId>) {
        let trimmed = project.trim();
        if trimmed.is_empty() {
            return (0, Vec::new());
        }
        let mut to_release = Vec::new();
        let mut kept = Vec::with_capacity(self.entries.len());
        let mut removed = 0usize;
        for entry in self.entries.drain(..) {
            if super::session::matches_project(entry.authority_scope.as_deref(), trimmed) {
                removed += 1;
                Self::entry_release_ids(entry, &mut to_release);
            } else {
                kept.push(entry);
            }
        }
        self.entries = kept;
        (removed, to_release)
    }
}

// ============================================================================
// Chat Templating (`Request::template`)
// ============================================================================

/// Default forced early-termination string when a model provides no custom [`ChatDialectSpec`].
const DEFAULT_THOUGHT_CUT: &str = "\n</think>\n\n";

/// A prompt being rendered. Neighbouring words are joined before they are encoded, so their tokens
/// are those of the whole rendered string; only [`Self::control`] / [`Self::push_special`] can
/// emit control or special tokens.
pub struct PromptBuilder<'t> {
    tok: &'t Tokenizer,
    role: &'t str,
    media: Option<MediaModel>,
    slot_config: Option<&'t serde_json::Value>,
    ids: Vec<u32>,
    kinds: Vec<TokenKind>,
    positions: Vec<i32>,
    mrope_t: Vec<i32>,
    mrope_h: Vec<i32>,
    mrope_w: Vec<i32>,
    next_pos: i32,
    turn_boundaries: Vec<usize>,
    media_spans: Vec<MediaSpan>,
    media_layouts: Vec<MediaLayout>,
    unencoded: String,
    rendered: String,
    system_prefix_len: usize,
    generation_prefix: String,
    template_id: Option<String>,
}

impl<'t> PromptBuilder<'t> {
    /// Construct a standalone [`PromptBuilder`] over `tok` (without media resolution context).
    pub fn new(tok: &'t Tokenizer) -> Self {
        Self::new_for_role(tok, "", None, None)
    }

    pub(crate) fn new_for_role(
        tok: &'t Tokenizer,
        role: &'t str,
        media: Option<MediaModel>,
        slot_config: Option<&'t serde_json::Value>,
    ) -> Self {
        Self {
            tok,
            role,
            media,
            slot_config,
            ids: Vec::new(),
            kinds: Vec::new(),
            positions: Vec::new(),
            mrope_t: Vec::new(),
            mrope_h: Vec::new(),
            mrope_w: Vec::new(),
            next_pos: 0,
            turn_boundaries: Vec::new(),
            media_spans: Vec::new(),
            media_layouts: Vec::new(),
            unencoded: String::new(),
            rendered: String::new(),
            system_prefix_len: 0,
            generation_prefix: String::new(),
            template_id: None,
        }
    }

    /// Borrow the active tokenizer (e.g. to inspect `chat_template()` or look up token IDs).
    #[inline]
    pub fn tokenizer(&self) -> &'t Tokenizer {
        self.tok
    }

    /// Role name being rendered (e.g. `"llm"`).
    #[inline]
    pub fn role(&self) -> &'t str {
        self.role
    }

    /// Human-readable rendered prompt text accumulated so far.
    #[inline]
    pub fn rendered(&self) -> &str {
        &self.rendered
    }

    fn push(&mut self, id: u32, kind: TokenKind) {
        self.ids.push(id);
        self.kinds.push(kind);
        self.positions.push(self.next_pos);
        self.mrope_t.push(self.next_pos);
        self.mrope_h.push(self.next_pos);
        self.mrope_w.push(self.next_pos);
        self.next_pos += 1;
    }

    /// Words, which can never become a control token whatever they say.
    pub fn text(&mut self, s: &str) {
        self.unencoded.push_str(s);
        self.rendered.push_str(s);
    }

    /// The tokens written so far, every pending word encoded.
    pub fn len(&mut self) -> usize {
        if !self.unencoded.is_empty() {
            let words = std::mem::take(&mut self.unencoded);
            for id in self.tok.encode_with_special_parsing(&words, false) {
                self.push(id, TokenKind::Text);
            }
        }
        self.ids.len()
    }

    /// True if no tokens have been written yet (after flushing any pending words).
    pub fn is_empty(&mut self) -> bool {
        self.len() == 0
    }

    /// Emit a control token (or special-parsed token sequence) flushed cleanly against surrounding text.
    pub fn control(&mut self, s: &str) {
        self.len();
        self.rendered.push_str(s);
        if let Some(id) = self.tok.token_to_id(s) {
            self.push(id, TokenKind::Special);
            return;
        }
        for id in self.tok.encode_with_special_parsing(s, true) {
            self.push(id, TokenKind::Special);
        }
    }

    /// Emit one raw special token ID (e.g. a media delimiter token) without appending text.
    pub fn push_special(&mut self, id: u32) {
        self.len();
        self.push(id, TokenKind::Special);
    }

    /// Record the current token offset as a resumable conversation turn boundary.
    pub fn mark_turn_boundary(&mut self) {
        let at = self.len();
        self.turn_boundaries.push(at);
    }

    /// Open a ChatML turn (`<|im_start|>{role}\n`) at a resumable turn boundary.
    pub fn open(&mut self, role: &str) {
        self.open_bare(role);
        self.text("\n");
    }

    /// Open a ChatML turn without trailing newline (`<|im_start|>{role}`) at a turn boundary.
    pub fn open_bare(&mut self, role: &str) {
        self.mark_turn_boundary();
        self.control("<|im_start|>");
        self.text(role);
    }

    /// Close a ChatML turn (`<|im_end|>\n`).
    pub fn close(&mut self) {
        self.control("<|im_end|>");
        self.text("\n");
    }

    /// Record the token offset where the system prefix ends (used by headless text encoders).
    pub fn set_system_prefix_len(&mut self, len: usize) {
        self.system_prefix_len = len;
    }

    /// Record the trailing generation prefix (e.g. `"<think>\n"` or `"<think></think>"`).
    pub fn set_generation_prefix(&mut self, prefix: impl Into<String>) {
        self.generation_prefix = prefix.into();
    }

    /// Override the template identifier prefix hashed with `Tokenizer::chat_template()` on finish
    /// (e.g. `"chatml-qwen3/1"` -> `"chatml-qwen3/1:<8-hex>"`).
    pub fn set_template_id_prefix(&mut self, prefix: impl Into<String>) {
        self.template_id = Some(prefix.into());
    }

    /// Resolve a [`MediaLayout`] for `media` through the active model's [`MediaModel`].
    pub fn resolve_media_layout(&self, media: &Media) -> AuthorResult<MediaLayout> {
        let Some(mm) = self.media else {
            return Err(AuthorError::Unsupported {
                op: "Request::template".into(),
                detail: format!(
                    "role '{}' model has no MediaModel tower to accept multimodal input",
                    self.role
                ),
            });
        };
        let facts = SlotFacts::new(
            self.role,
            self.slot_config.cloned().unwrap_or(serde_json::Value::Null),
        );
        (mm.layout)(&facts, &media_to_info(media))
    }

    /// Emit `rows` vision placeholder tokens with 3D M-RoPE coordinates and advance `next_pos`.
    pub fn push_media_rows(&mut self, pad_token_id: u32, mp: &MediaPositions, rows: u32) {
        self.len();
        let rows = rows as usize;
        for r in 0..rows {
            let at = |axis: &[i32]| self.next_pos + axis.get(r).copied().unwrap_or(0);
            let (t, h, w) = (at(&mp.temporal), at(&mp.height), at(&mp.width));
            self.ids.push(pad_token_id);
            self.kinds.push(TokenKind::Vision);
            self.positions.push(t);
            self.mrope_t.push(t);
            self.mrope_h.push(h);
            self.mrope_w.push(w);
        }
        self.next_pos += mp.dims[0].max(mp.dims[1]).max(mp.dims[2]).max(1) as i32;
    }

    /// Record a completed media span and layout onto the prompt metadata.
    pub fn record_media(
        &mut self,
        media: &Media,
        layout: MediaLayout,
        span_start: usize,
        rows_total: usize,
    ) {
        self.media_spans.push(MediaSpan {
            media_index: self.media_spans.len(),
            media: media.clone(),
            start: span_start,
            len: self.ids.len() - span_start,
            digest: media.content_digest(),
        });
        self.media_layouts.push(layout);
        self.rendered.push_str(&format!("<|media:{rows_total}|>"));
    }

    /// Generic media emission helper: resolves layout via [`Self::resolve_media_layout`], emits
    /// special delimiters and media placeholder rows without dialect-specific text annotations.
    pub fn media(&mut self, media: &Media) -> AuthorResult<()> {
        let layout = self.resolve_media_layout(media)?;
        let span_start = self.len();
        let is_video = matches!(media, Media::Video { .. });
        let mut rows_total = 0usize;
        for piece in &layout.pieces {
            match piece {
                MediaPiece::Delimiter(delims) => {
                    self.len();
                    for &d in delims {
                        self.push_special(d);
                    }
                }
                MediaPiece::Span { positions: mp, rows, .. } => {
                    let names = if is_video {
                        ["<|video_pad|>", "<|image_pad|>"]
                    } else {
                        ["<|image_pad|>", "<|video_pad|>"]
                    };
                    let pad = names.iter().find_map(|n| self.tok.token_to_id(n)).unwrap_or(0);
                    self.push_media_rows(pad, mp, *rows);
                    rows_total += *rows as usize;
                }
            }
        }
        self.record_media(media, layout, span_start, rows_total);
        Ok(())
    }

    fn finish(mut self, role: &str, calls: Option<Calls>) -> AuthorResult<Tokens> {
        self.len();
        let prefix = self.template_id.as_deref().unwrap_or("chatml/1");
        let template_id = match self.tok.chat_template() {
            Some(tmpl) => {
                let mut h = Sha256::new();
                h.update(b"strassen.chat_template/1:");
                h.update(tmpl.as_bytes());
                let d = h.finish();
                format!("{prefix}:{:02x}{:02x}{:02x}{:02x}", d[0], d[1], d[2], d[3])
            }
            None => prefix.to_owned(),
        };
        let mrope_positions = (!self.media_spans.is_empty())
            .then(|| pack_mrope_planes(&self.mrope_t, &self.mrope_h, &self.mrope_w));
        let toks = Tokens::from_parts(
            self.ids,
            self.media_spans,
            self.kinds,
            self.positions,
            self.turn_boundaries,
            Some(role.to_owned()),
            Some(self.tok.vocab_size()),
            Some(template_id),
            self.generation_prefix,
            self.rendered,
            self.system_prefix_len,
        )
        .with_media_mrope(self.media_layouts, mrope_positions, self.next_pos);
        toks.validate_vocab(self.tok.vocab_size())?;
        Ok(Tokens { calls: calls.map(Arc::new), ..toks })
    }
}

/// Minimal architecture-neutral ChatML fallback used when `Lm::chat_dialect` is `None`.
fn render_generic_chatml(
    chat: &Chat<'_>,
    form: Option<CallForm>,
    out: &mut PromptBuilder<'_>,
) -> AuthorResult<()> {
    let form = form.unwrap_or(CallForm::Json);
    let functions = chat
        .tools
        .filter(|tools| !tools.functions.is_empty() && tools.choice != ToolChoice::None)
        .map(|tools| tools.functions.as_slice());
    let write_parts = |out: &mut PromptBuilder<'_>, parts: &[UserPart<'_>]| -> AuthorResult<()> {
        for part in parts {
            match part {
                UserPart::Text(txt) => out.text(txt),
                UserPart::Media(media) => out.media(media)?,
            }
        }
        Ok(())
    };

    if let Some(functions) = functions
        && !matches!(chat.turns.first(), Some(Turn::System(_)))
    {
        out.control("<|im_start|>");
        out.text("system\n");
        form.write_functions(functions, out);
        out.close();
        let len = out.len();
        out.set_system_prefix_len(len);
    }

    for (turn_idx, turn) in chat.turns.iter().enumerate() {
        match turn {
            Turn::System(sys) => {
                out.control("<|im_start|>");
                out.text("system\n");
                out.text(sys);
                if turn_idx == 0
                    && let Some(functions) = functions
                {
                    if !sys.is_empty() {
                        out.text("\n\n");
                    }
                    form.write_functions(functions, out);
                }
                out.close();
                if turn_idx == 0 {
                    let len = out.len();
                    out.set_system_prefix_len(len);
                }
            }
            Turn::User(parts) => {
                out.open("user");
                write_parts(out, parts)?;
                out.close();
            }
            Turn::Assistant(parts) => {
                out.open("assistant");
                let (mut words, mut made) = (false, 0);
                for part in *parts {
                    match part {
                        Part::Thinking(_) => {}
                        Part::Text(txt) => {
                            words |= !txt.is_empty();
                            out.text(txt);
                        }
                        Part::ToolCall { name, arguments, .. } => {
                            form.write_call(made, words, name, arguments, out)?;
                            made += 1;
                        }
                    }
                }
                out.close();
            }
            Turn::Tool { content, .. } => {
                let is_result = |at: usize| matches!(chat.turns.get(at), Some(Turn::Tool { .. }));
                form.open_result(turn_idx == 0 || !is_result(turn_idx - 1), out);
                write_parts(out, content)?;
                form.close_result(!is_result(turn_idx + 1), out);
            }
        }
    }

    if chat.generation_prompt {
        out.open("assistant");
    }
    Ok(())
}

/// Render `chat` through `model.chat_dialect` (or the minimal generic ChatML fallback when `None`),
/// recording turn boundaries and tool-call grammar metadata on the returned [`Tokens`].
pub fn render_chat_template(
    role: &str,
    model: &'static Lm,
    tok: &Tokenizer,
    slot_config: Option<&serde_json::Value>,
    chat: &Chat<'_>,
) -> AuthorResult<Tokens> {
    let tools = chat.tools.filter(|tools| !tools.functions.is_empty());
    let calls_used = chat.turns.iter().any(|turn| match turn {
        Turn::Tool { .. } => true,
        Turn::Assistant(parts) => parts.iter().any(|part| matches!(part, Part::ToolCall { .. })),
        _ => false,
    });
    let detected_form = match model.chat_dialect {
        Some(d) => (d.call_form)(tok.chat_template()),
        None => Some(CallForm::Json),
    };
    let form = match detected_form {
        None if tools.is_some() || calls_used => {
            return Err(AuthorError::Unsupported {
                op: "Request::template".into(),
                detail: format!("role '{role}': this checkpoint's chat template has no functions"),
            });
        }
        other => other,
    };
    let calls = tools
        .map(|tools| Calls::new(tools, form.unwrap_or(CallForm::Json)))
        .transpose()?;
    let mut out = PromptBuilder::new_for_role(tok, role, model.media, slot_config);
    match model.chat_dialect {
        Some(d) => (d.render)(chat, form, &mut out)?,
        None => render_generic_chatml(chat, form, &mut out)?,
    }
    out.finish(role, calls)
}

fn media_to_info(media: &Media) -> MediaInfo {
    match media {
        Media::Image(img) => MediaInfo {
            kind: MediaKind::Image,
            width: img.width(),
            height: img.height(),
            frames: 1,
            fps: 0.0,
            sample_fps: None,
            frame_times: vec![0.0],
            samples: 0,
            sample_rate: 0,
            channels: 3,
        },
        Media::Video {
            video,
            fps,
            frame_times,
        } => {
            let v_fps = video.fps();
            let source_fps_f64 = if v_fps.num > 0 && v_fps.den > 0 {
                f64::from(v_fps.num) / f64::from(v_fps.den)
            } else {
                0.0
            };
            let source_fps = source_fps_f64 as f32;
            let requested_sample_fps = (*fps > 0.0 && fps.is_finite()).then_some(*fps);
            let effective_times = if !frame_times.is_empty() {
                frame_times.clone()
            } else {
                video.frame_times_secs()
            };
            MediaInfo {
                kind: MediaKind::Video,
                width: video.width(),
                height: video.height(),
                frames: video.frame_count(),
                fps: if source_fps.is_finite() && source_fps > 0.0 {
                    source_fps
                } else {
                    *fps
                },
                sample_fps: requested_sample_fps,
                frame_times: effective_times,
                samples: 0,
                sample_rate: 0,
                channels: 3,
            }
        }
        Media::Audio(audio) => MediaInfo {
            kind: MediaKind::Audio,
            width: 0,
            height: 0,
            frames: 0,
            fps: 0.0,
            sample_fps: None,
            frame_times: Vec::new(),
            samples: audio
                .duration_ms()
                .saturating_mul(u64::from(audio.sample_rate()))
                / 1000,
            sample_rate: audio.sample_rate(),
            channels: u32::from(audio.channels()),
        },
    }
}

// ============================================================================
// Sampling, Penalties, Stop Strings, UTF-8 Holdback, Thinking Parser & Grammar
// ============================================================================

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const RNG_DOMAIN_DRAFT_SAMPLE: u64 = 0x6472_6166_745f_7361;
const RNG_DOMAIN_SPEC_ACCEPT: u64 = 0x7370_6563_5f61_6363;
const RNG_DOMAIN_SPEC_RESIDUAL: u64 = 0x7370_6563_5f72_6573;

fn deterministic_u01(seed: u64, branch: u64, ordinal: u64) -> f64 {
    let h = splitmix64(
        seed ^ splitmix64(branch.wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ splitmix64(ordinal.wrapping_add(1)),
    );
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn deterministic_u01_domain(seed: u64, branch: u64, ordinal: u64, domain: u64) -> f64 {
    let h = splitmix64(
        seed ^ splitmix64(branch.wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ splitmix64(ordinal.wrapping_add(1))
            ^ splitmix64(domain),
    );
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn apply_penalties(logits: &mut [f32], history: &[u32], prompt_len: usize, penalties: &Penalties) {
    let repeats = (penalties.repeat - 1.0).abs() > f32::EPSILON;
    if penalties.last_n == 0
        || (penalties.presence == 0.0 && penalties.frequency == 0.0 && !repeats)
    {
        return;
    }
    let window_start = history.len().saturating_sub(penalties.last_n as usize);
    if repeats {
        let seen: HashSet<u32> = history[window_start..].iter().copied().collect();
        for id in seen {
            if let Some(slot) = logits.get_mut(id as usize).filter(|v| v.is_finite()) {
                *slot = if *slot > 0.0 { *slot / penalties.repeat } else { *slot * penalties.repeat };
            }
        }
    }
    // As vLLM and the OpenAI API define them, these two cover only the reply being written:
    // counting the conversation would push a long chat away from its own common words.
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &id in &history[window_start.max(prompt_len).min(history.len())..] {
        *counts.entry(id).or_insert(0) += 1;
    }
    for (id, count) in counts {
        if let Some(slot) = logits.get_mut(id as usize).filter(|v| v.is_finite()) {
            *slot -= penalties.frequency * (count as f32) + penalties.presence;
        }
    }
}

/// What an answer is held to, read before the model runs.
#[derive(Clone, Copy)]
enum Rules<'s> {
    /// Every word of it is one of these tokens.
    Tokens(&'s [u32]),
    Schema(&'s JsonSchema),
    /// The calls the prompt lets the model make, in an answer that may have to fit a schema.
    Calls(&'s Calls, Option<&'s JsonSchema>),
}

impl<'s> Rules<'s> {
    /// `calls`: what the prompt offers. None: the answer is free.
    fn of(grammar: Option<&'s Grammar>, calls: Option<&'s Calls>, vocab_size: usize) -> AuthorResult<Option<Self>> {
        let unsupported = |kind: &str| AuthorError::Unsupported {
            op: format!("Request::generate(Grammar::{kind})"),
            detail: format!("Grammar::{kind} constrained decoding is not implemented in Strassen LLM; refusing before generation"),
        };
        Ok(match grammar {
            None => calls.filter(|calls| calls.held()).map(|calls| Self::Calls(calls, None)),
            Some(Grammar::JsonSchema(schema)) => {
                let schema = schema.read()?;
                Some(calls.map_or(Self::Schema(schema), |calls| Self::Calls(calls, Some(schema))))
            }
            Some(Grammar::Tokens(allowed)) if allowed.iter().any(|&id| (id as usize) < vocab_size) => Some(Self::Tokens(allowed)),
            Some(Grammar::Tokens(_)) => {
                return Err(AuthorError::InvalidOp {
                    op: "Grammar::Tokens".into(),
                    detail: "no allowed token id lies within vocabulary".into(),
                });
            }
            Some(Grammar::Regex(_)) => return Err(unsupported("Regex")),
            Some(Grammar::Lark(_)) => return Err(unsupported("Lark")),
        })
    }

    /// Before the first byte.
    fn begin(self) -> Reading<'s> {
        match self {
            Self::Tokens(allowed) => Reading::Tokens(allowed),
            Self::Schema(schema) => Reading::Schema(schema.begin()),
            Self::Calls(calls, answer) => Reading::Calls(calls.begin(answer)),
        }
    }

    /// Whether the finished answer `text` is whole. Calls aren't part of it, but one that was cut short is.
    /// `partway` says why an answer that is right as far as it goes ended there.
    fn check(&self, text: &str, partway: impl FnOnce() -> AuthorError) -> AuthorResult<()> {
        let said = text.trim();
        let schema = match self {
            Self::Schema(schema) => schema,
            Self::Calls(_, Some(schema)) if !said.is_empty() && !said.starts_with(CALL) => schema,
            _ => return Ok(()),
        };
        match schema.begin().with(said.as_bytes()) {
            Some(read) if read.complete() => Ok(()),
            Some(_) => Err(partway()),
            None => Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: "the answer doesn't fit its schema".into(),
            }),
        }
    }
}

/// The tokens that end an answer.
fn end_token_ids(tok: &Tokenizer) -> Vec<u32> {
    let named = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"];
    let mut ids: Vec<u32> = tok.special_tokens().eos.iter().map(|(_, id)| *id).collect();
    for id in named.into_iter().filter_map(|name| tok.token_to_id(name)) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Rules, as far as an answer got in them.
#[derive(Clone)]
enum Reading<'s> {
    Tokens(&'s [u32]),
    Schema(json_schema::Reading<'s>),
    Calls(tool_calls::Reading<'s>),
}

impl Reading<'_> {
    /// `tags`: `bytes` may spell the tags of a call.
    fn with(&self, bytes: &[u8], tags: bool) -> Option<Self> {
        Some(match self {
            Self::Tokens(allowed) => Self::Tokens(allowed),
            Self::Schema(read) => Self::Schema(read.with(bytes)?),
            Self::Calls(read) => Self::Calls(read.with(bytes, tags)?),
        })
    }

    fn complete(&self) -> bool {
        match self {
            Self::Tokens(_) => true,
            Self::Schema(read) => read.complete(),
            Self::Calls(read) => read.complete(),
        }
    }
}

/// The tokens that begin and end a call.
fn call_tokens(tok: &Tokenizer) -> Option<(u32, u32)> {
    tok.token_to_id(CALL).zip(tok.token_to_id(CALL_END))
}

/// Whether `bytes` go on with the character `begun`: any others are kept as U+FFFD, which isn't what was held to the rules.
fn spells(begun: &[u8], bytes: &[u8]) -> bool {
    (begun.is_empty() && bytes.is_ascii()) || std::str::from_utf8(&[begun, bytes].concat()).map_or_else(|e| e.error_len().is_none(), |_| true)
}

/// Leaves only the tokens `kept`, with their scores.
fn leave(logits: &mut [f32], kept: &[(usize, f32)]) {
    logits.fill(f32::NEG_INFINITY);
    for &(id, logit) in kept {
        logits[id] = logit;
    }
}

/// Holds the words picked for an answer to its rules. It reads on from the word before, so one that has picked a word can only
/// go on with that answer: a round of drafts takes a copy.
#[derive(Clone)]
struct Held<'s> {
    /// None: the answer is free.
    rules: Option<Rules<'s>>,
    /// As far as the first `read` bytes of the answer got in them.
    at: Option<Reading<'s>>,
    read: usize,
}

impl<'s> Held<'s> {
    fn new(rules: Option<Rules<'s>>) -> Self {
        Self { rules, at: rules.map(Rules::begin), read: 0 }
    }

    /// Leaves the `most` likeliest tokens (0: all) after which `stream`, the answer so far, can still end as its rules have it.
    fn mask(&mut self, tok: &Tokenizer, logits: &mut [f32], stream: &StreamAccumulator, most: usize) -> AuthorResult<()> {
        /// Past these, a token matters only if none of them is legal.
        const LIKELY: usize = 1024;
        /// Finding the likeliest few takes one pass over the vocabulary, and nearly always enough of them are legal.
        const FEW: usize = 64;
        let at = match &self.at {
            None => return Ok(()),
            Some(Reading::Tokens(allowed)) => {
                let kept: Vec<_> =
                    allowed.iter().filter_map(|&id| Some((id as usize, *logits.get(id as usize)?))).collect();
                leave(logits, &kept);
                return Ok(());
            }
            // A thought is free, but the answer comes after it. What the model spelled to begin it isn't part of that.
            Some(_) if stream.in_thinking => {
                *self = Self::new(self.rules);
                for id in end_token_ids(tok) {
                    if let Some(logit) = logits.get_mut(id as usize) {
                        *logit = f32::NEG_INFINITY;
                    }
                }
                return Ok(());
            }
            Some(at) => at,
        };
        let (op, tags) = match at {
            Reading::Calls(_) => ("Chat::tools", call_tokens(tok)),
            _ => ("Grammar::JsonSchema", None),
        };
        let refuse = |detail: &str| AuthorError::InvalidOp { op: op.into(), detail: detail.into() };
        let written = stream.written();
        let read = match (at, &stream.calls) {
            (Reading::Calls(read), Some(calls)) => calls.follow(read.clone(), &written, self.read).map(Reading::Calls),
            _ => written.get(self.read..).and_then(|more| at.with(more, true)),
        };
        let read = read.ok_or_else(|| refuse("the answer no longer fits its schema"))?;
        let ends = end_token_ids(tok);
        // The newlines after a thought aren't kept, so they make no room for more blanks.
        let skips = stream.skip_newlines && written.is_empty();
        let begun = std::str::from_utf8(&written).err().map_or(&[][..], |e| &written[e.valid_up_to()..]);
        let fits = |bytes: &[u8], tags: bool| {
            let skipped = if skips { bytes.iter().take_while(|&&byte| byte == b'\n').count() } else { 0 };
            spells(begun, bytes) && read.with(&bytes[skipped..], tags).is_some()
        };
        // Qwen3's template leaves it to the model to begin its thought.
        let thinks = tok.token_to_id("<think>").filter(|_| stream.allow_thinking_open && written.is_empty());
        let legal = |id: u32| {
            if thinks == Some(id) {
                return true;
            }
            if ends.contains(&id) {
                return read.complete();
            }
            if let (Some((open, close)), Reading::Calls(read)) = (tags, &read)
                && [open, close].contains(&id)
            {
                return if id == open { read.opens() } else { read.closes() };
            }
            !tok.is_special_token(id)
                && tok.decode_token_bytes(id).is_some_and(|b| !b.is_empty() && fits(&b, tags.is_none()))
        };
        let most = if most == 0 { usize::MAX } else { most };
        let mut kept = Vec::new();
        for likely in [if most <= FEW / 2 { FEW } else { LIKELY }, LIKELY, 0] {
            let likeliest = top_candidates(logits, likely).into_iter();
            kept = likeliest.filter(|&(id, _)| legal(id as u32)).take(most).collect();
            if kept.len() == most || (likely == LIKELY && !kept.is_empty()) {
                break;
            }
        }
        if kept.is_empty() {
            return Err(refuse("no token of this vocabulary goes on with an answer that fits the schema"));
        }
        leave(logits, &kept);
        self.at = Some(read);
        self.read = written.len();
        Ok(())
    }
}

/// Why an answer of `written` tokens, `said` with its prompt, ended before its schema let it. Its model reads `limit`.
fn ended_partway(
    stop: &StopReason,
    no_memory: Option<AuthorError>,
    written: usize,
    said: usize,
    limit: Option<usize>,
) -> AuthorError {
    if let Some(err) = no_memory {
        return err;
    }
    let why = match stop {
        StopReason::Capacity { .. } => return AuthorError::ContextLengthExceeded { prompt: said + 1, limit: said, on_card: false },
        StopReason::MaxTokens if written < MAX_ANSWER_TOKENS as usize && limit.is_none_or(|limit| said < limit) => {
            "it ended partway; more `max_tokens` may finish it".to_owned()
        }
        StopReason::MaxTokens => format!("it reached its `max_tokens` ({written})"),
        StopReason::StopString(words) => format!("it stopped at {words:?}"),
        StopReason::Eos | StopReason::StopToken(_) | StopReason::Cancelled => "it ended partway".to_owned(),
    };
    AuthorError::InvalidOp {
        op: "Grammar::JsonSchema".into(),
        detail: format!("generated output is not valid complete JSON: {why}"),
    }
}

/// The `k` highest finite logits (all of them for 0), best first, ties to the lower token.
fn top_candidates(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let finite = logits.iter().copied().enumerate().filter(|(_, v)| v.is_finite());
    if k == 0 || k >= logits.len() {
        let mut all: Vec<(usize, f32)> = finite.collect();
        all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return all;
    }
    // One pass over the vocabulary: sorting all of it would cost more than the model's own step.
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (id, v) in finite {
        if best.len() == k && v <= best[k - 1].1 {
            continue;
        }
        best.insert(best.partition_point(|b| b.1 >= v), (id, v));
        best.truncate(k);
    }
    best
}

fn active_sampling_params(opts: &GenerateOptions) -> AuthorResult<Option<(f32, u32, f32, f32, u64)>> {
    match opts.sampling {
        Sampling::Greedy => Ok(None),
        Sampling::Sample {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        } => {
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(AuthorError::InvalidOp {
                    op: "Request::generate".into(),
                    detail: format!("invalid temperature {temperature}"),
                });
            }
            if temperature == 0.0 {
                Ok(None)
            } else {
                Ok(Some((temperature, top_k, top_p, min_p, seed)))
            }
        }
    }
}

/// Normalized sparse probability distribution over legal sampled tokens (`sum(p) == 1.0`),
/// ordered descending by probability with deterministic ascending token-ID tie-breaks.
#[derive(Debug, Clone)]
struct SampleDistribution {
    entries: Vec<(u32, f64)>,
}

impl SampleDistribution {
    fn from_filtered_probs(probs: Vec<(usize, f64)>) -> AuthorResult<Self> {
        let total: f64 = probs.iter().map(|&(_, p)| p).sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "non-finite or zero probability total after filtering".into(),
            });
        }
        let inv_total = 1.0 / total;
        let entries: Vec<(u32, f64)> = probs
            .into_iter()
            .filter_map(|(id, p)| {
                let norm = p * inv_total;
                (norm > 0.0).then_some((id as u32, norm))
            })
            .collect();
        if entries.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "empty normalized sampling distribution".into(),
            });
        }
        Ok(Self { entries })
    }

    #[inline]
    fn prob(&self, token_id: u32) -> f64 {
        self.entries
            .iter()
            .find_map(|&(id, p)| (id == token_id).then_some(p))
            .unwrap_or(0.0)
    }

    /// Construct normalized residual distribution `r(v) = max(0, p(v) - q(v))` for exact
    /// Leviathan/Chen speculative rejection sampling (`O(|p| + |q|)`).
    fn residual_against(&self, draft: &Self) -> Self {
        let mut entries = Vec::new();
        if draft.entries.len() <= 32 {
            for &(id, p) in &self.entries {
                let diff = p - draft.prob(id);
                if diff > 0.0 {
                    entries.push((id, diff));
                }
            }
        } else {
            let draft_map: HashMap<u32, f64> = draft.entries.iter().copied().collect();
            for &(id, p) in &self.entries {
                let q = draft_map.get(&id).copied().unwrap_or(0.0);
                let diff = p - q;
                if diff > 0.0 {
                    entries.push((id, diff));
                }
            }
        }
        let total: f64 = entries.iter().map(|&(_, r)| r).sum();
        if total.is_finite() && total > 0.0 {
            let inv = 1.0 / total;
            for (_, r) in &mut entries {
                *r *= inv;
            }
            Self { entries }
        } else {
            Self {
                entries: Vec::new(),
            }
        }
    }

    fn sample_with_u01(&self, u01: f64) -> u32 {
        let total: f64 = self.entries.iter().map(|&(_, p)| p).sum();
        let u = u01 * total;
        let mut acc = 0.0_f64;
        for &(id, p) in &self.entries {
            acc += p;
            if u <= acc {
                return id;
            }
        }
        self.entries.last().map_or(0, |&(id, _)| id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeculativeAcceptOutcome {
    Accept(u32),
    Reject { correction: u32 },
}

/// Exact Leviathan/Chen lossless speculative rejection sampling step.
///
/// Given draft token `proposal ~ draft_dist` and independent uniform draws `u_accept, u_residual`
/// in `[0, 1)`, accepts `proposal` with probability `min(1, p(x) / q(x))` and otherwise draws a
/// correction token from the normalized residual `max(0, p - q)`. The marginal distribution of
/// the returned token equals `target_dist` identically.
fn speculative_verify_sampled_step(
    proposal: u32,
    draft_dist: &SampleDistribution,
    target_dist: &SampleDistribution,
    u_accept: f64,
    u_residual: f64,
) -> SpeculativeAcceptOutcome {
    let q_x = draft_dist.prob(proposal);
    let p_x = target_dist.prob(proposal);
    let accepted = q_x > 0.0 && (p_x >= q_x || u_accept * q_x < p_x);
    if accepted {
        return SpeculativeAcceptOutcome::Accept(proposal);
    }
    let residual = target_dist.residual_against(draft_dist);
    if !residual.entries.is_empty() {
        SpeculativeAcceptOutcome::Reject {
            correction: residual.sample_with_u01(u_residual),
        }
    } else {
        SpeculativeAcceptOutcome::Reject {
            correction: target_dist.sample_with_u01(u_residual),
        }
    }
}

fn validate_unmasked_logits(logits: &[f32]) -> AuthorResult<()> {
    if logits.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "empty logits vector".into(),
        });
    }
    refuse_nan_and_inf(logits, "unmasked")
}

/// One pass over the vocabulary without an early exit, so it vectorizes.
fn refuse_nan_and_inf(logits: &[f32], which: &str) -> AuthorResult<()> {
    let (nan, inf) = logits.iter().fold((false, false), |(nan, inf), &v| {
        (nan | v.is_nan(), inf | (v == f32::INFINITY))
    });
    if !nan && !inf {
        return Ok(());
    }
    Err(AuthorError::InvalidOp {
        op: "Request::generate".into(),
        detail: format!("{} detected in {which} logits", if nan { "NaN" } else { "+Inf" }),
    })
}

/// Apply penalties, the host's filter, the answer's rules (last, so nothing undoes them), temperature scaling, `top_k`, softmax, `min_p`, and
/// `top_p` in one shared pipeline used by both non-speculative `select_next_token` and
/// speculative rejection sampling.
#[allow(clippy::too_many_arguments)]
fn build_filtered_sample_probs(
    host: &mut (dyn RequestHost + '_),
    logits: &mut [f32],
    history: &[u32],
    prompt_len: usize,
    opts: &GenerateOptions,
    held: &mut Held<'_>,
    tok: &Tokenizer,
    stream: &StreamAccumulator,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> AuthorResult<Vec<(usize, f64)>> {
    validate_unmasked_logits(logits)?;
    apply_penalties(logits, history, prompt_len, &opts.penalties);
    host.apply_logit_filter(logits)?;
    held.mask(tok, logits, stream, top_k as usize)?;

    refuse_nan_and_inf(logits, "masked")?;

    let temp_f64 = f64::from(temperature);
    let candidates: Vec<(usize, f64)> = top_candidates(logits, top_k as usize)
        .into_iter()
        .map(|(i, l)| (i, f64::from(l) / temp_f64))
        .collect();
    if candidates.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "no finite legal token remains after masking".into(),
        });
    }
    if candidates.iter().any(|(_, l)| !l.is_finite()) {
        return Err(AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "non-finite logit after temperature scaling".into(),
        });
    }
    let max_l = candidates[0].1;
    let mut probs: Vec<(usize, f64)> = candidates
        .iter()
        .map(|&(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum_p: f64 = probs.iter().map(|&(_, p)| p).sum();
    if !sum_p.is_finite() || sum_p <= 0.0 {
        return Err(AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "non-finite or zero probability sum after softmax".into(),
        });
    }
    let inv_sum = 1.0 / sum_p;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }
    if min_p > 0.0 && min_p < 1.0 {
        let threshold = probs[0].1 * f64::from(min_p);
        let kept: Vec<(usize, f64)> = probs
            .iter()
            .copied()
            .filter(|&(_, p)| p >= threshold)
            .collect();
        if !kept.is_empty() {
            probs = kept;
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= f64::from(top_p) {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    Ok(probs)
}

#[allow(clippy::too_many_arguments)]
fn select_next_token(
    host: &mut (dyn RequestHost + '_),
    logits: &mut [f32],
    history: &[u32],
    prompt_len: usize,
    opts: &GenerateOptions,
    held: &mut Held<'_>,
    tok: &Tokenizer,
    stream: &StreamAccumulator,
    rng_branch: u64,
    ordinal: u64,
) -> AuthorResult<u32> {
    if let Some((temperature, top_k, top_p, min_p, seed)) = active_sampling_params(opts)? {
        let probs = build_filtered_sample_probs(
            host,
            logits,
            history,
            prompt_len,
            opts,
            held,
            tok,
            stream,
            temperature,
            top_k,
            top_p,
            min_p,
        )?;
        let total: f64 = probs.iter().map(|&(_, p)| p).sum();
        let u = deterministic_u01(seed, rng_branch, ordinal) * total;
        let mut acc = 0.0_f64;
        for &(id, p) in &probs {
            acc += p;
            if u <= acc {
                return Ok(id as u32);
            }
        }
        return Ok(probs.last().map_or(0, |&(id, _)| id as u32));
    }

    validate_unmasked_logits(logits)?;
    // Apply penalties BEFORE BOTH Greedy and Sample (Codex review / f0fb08ccc).
    apply_penalties(logits, history, prompt_len, &opts.penalties);
    host.apply_logit_filter(logits)?;
    held.mask(tok, logits, stream, 1)?;

    let mut best_id: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "NaN detected in masked logits".into(),
            });
        }
        if v == f32::INFINITY {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "+Inf detected in masked logits".into(),
            });
        }
        if v.is_finite() && (best_id.is_none() || v > best_val) {
            best_val = v;
            best_id = Some(i);
        }
    }
    best_id
        .map(|i| i as u32)
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "no finite legal token remains after masking".into(),
        })
}

/// Find the longest suffix length (in bytes) of `buf` that is a non-empty proper prefix of any
/// marker in `markers`.
fn longest_partial_suffix(buf: &str, markers: &[&str]) -> usize {
    let bytes = buf.as_bytes();
    let mut best = 0usize;
    for &marker in markers {
        let mb = marker.as_bytes();
        if mb.len() <= 1 {
            continue;
        }
        let max_k = (mb.len() - 1).min(bytes.len());
        for k in (1..=max_k).rev() {
            if k <= best {
                break;
            }
            if bytes[bytes.len() - k..] == mb[..k] && buf.is_char_boundary(bytes.len() - k) {
                best = k;
                break;
            }
        }
    }
    best
}

#[derive(Clone)]
struct StreamAccumulator {
    item: usize,
    in_thinking: bool,
    /// True ONLY at turn start (before any non-whitespace visible text has been emitted and when
    /// thinking was not already closed by `generation_prefix`, i.e. `Reasoning::Off`). Once any
    /// visible answer text starts or a thinking block closes, literal `<think>` later in text
    /// passes through verbatim as normal `Part::Text` (Claude review #3).
    allow_thinking_open: bool,
    /// The newlines right after a thinking tag belong to the template, not to what was said.
    skip_newlines: bool,
    utf8_pending: Vec<u8>,
    holdback: String,
    stop_strings: Vec<String>,
    emit_events: bool,
    events: Vec<TextDelta>,
    parts: Vec<Part>,
    visible_text: String,
    next_seq: u64,
    /// Reads calls out of the answer, where the prompt offers functions.
    calls: Option<CallReader>,
}

impl StreamAccumulator {
    fn new(item: usize, generation_prefix: &str, stop_strings: Vec<String>, emit_events: bool) -> Self {
        let already_closed = generation_prefix.contains("</think>");
        let in_thinking = generation_prefix.contains("<think>") && !already_closed;
        let allow_thinking_open = !in_thinking && !already_closed;
        Self {
            item,
            in_thinking,
            allow_thinking_open,
            skip_newlines: in_thinking,
            utf8_pending: Vec::new(),
            holdback: String::new(),
            stop_strings,
            emit_events,
            events: Vec::new(),
            parts: Vec::new(),
            visible_text: String::new(),
            next_seq: 0,
            calls: None,
        }
    }

    /// The answer's bytes so far, those held back and its calls included, as they'll be kept.
    fn written(&self) -> Vec<u8> {
        let said = self.calls.as_ref().map_or(&self.visible_text, |calls| &calls.written);
        let left = [self.holdback.as_bytes(), &self.utf8_pending].concat();
        let skipped = if self.skip_newlines { left.iter().take_while(|&&byte| byte == b'\n').count() } else { 0 };
        [said.as_bytes(), &left[skipped..]].concat()
    }

    fn drain_new_events(&mut self, dst: &mut VecDeque<TextDelta>) {
        dst.extend(self.events.drain(..));
    }

    fn emit_chunk(
        &mut self,
        chunk: &str,
        is_thinking: bool,
        host: Option<&mut (dyn RequestHost + '_)>,
    ) {
        let chunk = if self.skip_newlines { chunk.trim_start_matches('\n') } else { chunk };
        if chunk.is_empty() {
            return;
        }
        self.skip_newlines = false;
        if is_thinking {
            return self.emit_part(Part::Thinking(chunk.to_owned()), host);
        }
        if !chunk.trim().is_empty() {
            self.allow_thinking_open = false;
        }
        match self.calls.as_mut().map(|calls| calls.read(chunk)) {
            Some(heard) => self.emit_parts(heard, host),
            None => self.emit_part(Part::Text(chunk.to_owned()), host),
        }
    }

    fn emit_parts(&mut self, parts: Vec<Part>, mut host: Option<&mut (dyn RequestHost + '_)>) {
        for part in parts {
            self.emit_part(part, host.as_deref_mut());
        }
    }

    fn emit_part(&mut self, part: Part, host: Option<&mut (dyn RequestHost + '_)>) {
        if let Part::Text(words) = &part {
            self.visible_text.push_str(words);
        }
        let byte_offset = match (self.parts.last_mut(), &part) {
            (Some(Part::Thinking(all)), Part::Thinking(more)) | (Some(Part::Text(all)), Part::Text(more)) => {
                all.push_str(more);
                all.len() - more.len()
            }
            _ => {
                self.parts.push(part.clone());
                0
            }
        };
        if self.emit_events {
            let delta = TextDelta {
                item: self.item,
                part_index: self.parts.len() - 1,
                seq: self.next_seq,
                byte_offset,
                part,
            };
            if let Some(h) = host {
                h.emit_text_delta(&delta);
            }
            self.events.push(delta);
            self.next_seq += 1;
        }
    }

    fn emit_parsed(&mut self, text: &str, mut host: Option<&mut (dyn RequestHost + '_)>) {
        let mut rest = text;
        while !rest.is_empty() {
            if self.in_thinking {
                if let Some(pos) = rest.find("</think>") {
                    self.emit_chunk(&rest[..pos], true, host.as_deref_mut());
                    self.in_thinking = false;
                    self.allow_thinking_open = false;
                    self.skip_newlines = true;
                    rest = &rest[pos + "</think>".len()..];
                } else {
                    self.emit_chunk(rest, true, host.as_deref_mut());
                    break;
                }
            } else if self.allow_thinking_open
                && let Some(pos) = rest.find("<think>")
            {
                let before = &rest[..pos];
                if before.trim().is_empty() && self.visible_text.trim().is_empty() {
                    self.emit_chunk(before, false, host.as_deref_mut());
                    self.in_thinking = true;
                    self.allow_thinking_open = false;
                    self.skip_newlines = true;
                    rest = &rest[pos + "<think>".len()..];
                } else {
                    // Visible non-whitespace text preceded `<think>`, so treat `<think>` literally!
                    self.allow_thinking_open = false;
                    self.emit_chunk(rest, false, host.as_deref_mut());
                    break;
                }
            } else {
                self.emit_chunk(rest, false, host.as_deref_mut());
                break;
            }
        }
    }

    /// Feeds one committed token: [`Self::push_bytes`] with its words.
    fn push_token(&mut self, id: u32, tok: &Tokenizer, host: Option<&mut (dyn RequestHost + '_)>) -> Option<String> {
        let words = tok.decode_token_bytes(id).unwrap_or_else(|| tok.id_to_token(id).unwrap_or("").as_bytes().to_vec());
        if self.calls.is_some() && !self.in_thinking && [CALL.as_bytes(), CALL_END.as_bytes()].contains(&words.as_slice()) {
            self.holdback.push_str(&String::from_utf8_lossy(&std::mem::take(&mut self.utf8_pending)));
            let before = self.written().len();
            self.calls.iter_mut().for_each(|calls| calls.tag(before));
        }
        self.push_bytes(&words, host)
    }

    /// Feed raw decoded bytes for one committed token. Returns `Some(matched_stop)` if a stop
    /// string triggered; holds back partial UTF-8 bytes and partial stop/tag suffixes so neither
    /// invalid UTF-8 nor stop strings ever leak to `events` or `visible_text`.
    fn push_bytes(
        &mut self,
        raw: &[u8],
        host: Option<&mut (dyn RequestHost + '_)>,
    ) -> Option<String> {
        self.utf8_pending.extend_from_slice(raw);
        loop {
            let error = std::str::from_utf8(&self.utf8_pending).err();
            // What can't be a character is U+FFFD; the bytes of one that isn't whole yet stay.
            let end = error.map_or(self.utf8_pending.len(), |e| e.valid_up_to() + e.error_len().unwrap_or(0));
            self.holdback.push_str(&String::from_utf8_lossy(&self.utf8_pending[..end]));
            self.utf8_pending.drain(..end);
            if error.is_none_or(|e| e.error_len().is_none()) {
                break;
            }
        }

        // Check earliest stop string occurrence in `self.holdback`.
        let mut earliest: Option<(usize, String)> = None;
        for stop in &self.stop_strings {
            if stop.is_empty() {
                continue;
            }
            if let Some(pos) = self.holdback.find(stop.as_str())
                && earliest.as_ref().is_none_or(|(best, _)| pos < *best)
            {
                earliest = Some((pos, stop.clone()));
            }
        }
        if let Some((pos, matched)) = earliest {
            let safe = self.holdback[..pos].to_owned();
            self.holdback.clear();
            self.utf8_pending.clear();
            self.emit_parsed(&safe, host);
            return Some(matched);
        }

        // Compute safe commit boundary holding partial stop-string and active thinking tag tails.
        let mut markers: Vec<&str> = self.stop_strings.iter().map(String::as_str).collect();
        if self.allow_thinking_open {
            markers.push("<think>");
        }
        if self.in_thinking {
            markers.push("</think>");
        }
        let hold = longest_partial_suffix(&self.holdback, &markers);
        let commit_len = self.holdback.len().saturating_sub(hold);
        if commit_len > 0 {
            let safe: String = self.holdback.drain(..commit_len).collect();
            self.emit_parsed(&safe, host);
        }
        None
    }

    fn finish(
        mut self,
        host: &mut (dyn RequestHost + '_),
        out_events: &mut VecDeque<TextDelta>,
    ) -> (String, Vec<Part>) {
        if !self.utf8_pending.is_empty() {
            let lossy = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.holdback.push_str(&lossy);
        }
        if !self.holdback.is_empty() {
            let tail = std::mem::take(&mut self.holdback);
            self.emit_parsed(&tail, Some(&mut *host));
        }
        if let Some(mut calls) = self.calls.take() {
            self.emit_parts(calls.finish(), Some(host));
        }
        self.drain_new_events(out_events);
        (self.visible_text, self.parts)
    }
}

// ============================================================================
// Shared Helpers (config digest, bucket rounding, bound tensor upload)
// ============================================================================

pub(crate) fn config_json_digest(val: &serde_json::Value) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.llm.config/1:");
    let canonical = serde_json::to_string(val).unwrap_or_default();
    h.update(canonical.as_bytes());
    h.finish()
}

#[inline]
pub(crate) fn kv_bucket_capacity(needed: usize) -> usize {
    // Every room is a plan of its own, and growing copies all rows: a long text grows in larger steps.
    let step = if needed <= PROMPT_PIECE { 256 } else { 2048 };
    needed.max(1).next_multiple_of(step)
}

/// The room a short step is planned for while a state has `cap`: one plan and one captured graph
/// serve a chat that grows.
fn planned_room(cap: usize) -> usize {
    // More makes the arena larger for every chat (`QsaIndexBlocks` scores all live pools).
    const SHORT_CHAT: usize = 32_768;
    cap.next_power_of_two().max(SHORT_CHAT)
}

/// The room that the rows of a state with `cap` have addresses for, which take no memory. A chat grows where it is up to
/// [`LONGEST_CHAT`]. A longer one is copied at each power of two: then its rows are on the card twice, for as long as a saved
/// prompt has the old ones.
fn reserved_room(cap: usize) -> usize {
    planned_room(cap).max(LONGEST_CHAT)
}

/// From 32,768 tokens on a chat's rows didn't fit in the addresses reserved for them, and were copied (`qwen4-35b-a3b`, 865 MB). The
/// weights that left for it were loaded again before the first word.
#[test]
fn a_chat_grows_past_32768_tokens_in_its_buffers() {
    let rows = Keep::Rows { axis: 0, tokens: 1 };
    let bytes = |room| rows.with_room(&TensorDesc::contiguous([1, 512], DType::Bf16), room).byte_len().unwrap();
    let reserved = bytes(reserved_room(kv_bucket_capacity(6_800)));
    for tokens in [13_927, 28_515, 35_852, 65_537, LONGEST_CHAT] {
        assert!(bytes(kv_bucket_capacity(tokens)) <= reserved, "{tokens} tokens");
    }
}

fn import_i32_vec(
    host: &mut (dyn RequestHost + '_),
    shape: Vec<usize>,
    data: &[i32],
) -> AuthorResult<HandleRecord> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let ht = HostTensor::from_raw(TensorDesc::contiguous(shape, DType::I32), bytes)?;
    host.import_host_tensor(ht)
}

fn resolve_tap_value<'g>(
    tap: &Tap,
    recorded: &[(&'static str, Option<usize>, Value<'g>)],
) -> AuthorResult<Value<'g>> {
    let find_exact = |name: &str, layer: Option<usize>| -> Option<Value<'g>> {
        recorded
            .iter()
            .rev()
            .find(|&&(n, l, _)| n == name && l == layer)
            .map(|&(_, _, v)| v)
    };
    match tap {
        Tap::Embedding => find_exact("embedding", None),
        Tap::BlockOut(i) => find_exact("l_out", Some(*i as usize)),
        Tap::AfterMedia(i) => find_exact("deepstack_out", Some(*i as usize)),
        Tap::PreFinalNorm => find_exact("result_pre_norm", None).or_else(|| {
            recorded
                .iter()
                .filter(|&&(n, l, _)| n == "l_out" && l.is_some())
                .max_by_key(|&&(_, l, _)| l.unwrap_or(0))
                .map(|&(_, _, v)| v)
        }),
        Tap::FinalNorm => find_exact("result_norm", None),
        Tap::Named(name, layer) => find_exact(name, layer.map(|l| l as usize)),
    }
    .ok_or_else(|| AuthorError::InvalidOp {
        op: "Request::encode_text".into(),
        detail: format!("model did not emit requested tap {tap:?}"),
    })
}

fn f32_to_dtype_bytes(vals: &[f32], dtype: DType) -> AuthorResult<Vec<u8>> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Ok(out)
        }
        DType::Fp16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(AuthorError::Unsupported {
            op: "llm::f32_to_dtype_bytes".into(),
            detail: format!("unsupported float activation dtype {other}"),
        }),
    }
}

fn dtype_bytes_to_f32(bytes: &[u8], dtype: DType) -> AuthorResult<Vec<f32>> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(AuthorError::InvalidShape {
                    op: "llm::dtype_bytes_to_f32".into(),
                    detail: format!("F32 byte len {} not divisible by 4", bytes.len()),
                });
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
        DType::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(AuthorError::InvalidShape {
                    op: "llm::dtype_bytes_to_f32".into(),
                    detail: format!("BF16 byte len {} not divisible by 2", bytes.len()),
                });
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect())
        }
        DType::Fp16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(AuthorError::InvalidShape {
                    op: "llm::dtype_bytes_to_f32".into(),
                    detail: format!("FP16 byte len {} not divisible by 2", bytes.len()),
                });
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect())
        }
        other => Err(AuthorError::Unsupported {
            op: "llm::dtype_bytes_to_f32".into(),
            detail: format!("unsupported logits dtype {other}"),
        }),
    }
}

fn probe_slot_activation_dtype(host: &dyn RequestHost, role: &str) -> DType {
    let resolver = host.weight_resolver();
    for key in [
        "token_embd.weight",
        "v.patch_embd.weight",
        "v.patch_embd.0.weight",
    ] {
        if let Ok(meta) = resolver.resolve(role, key) {
            return match meta.encoding {
                WeightEncoding::F32 => DType::F32,
                WeightEncoding::F16 => DType::Fp16,
                WeightEncoding::Bf16 => DType::Bf16,
                _ => DType::Bf16,
            };
        }
    }
    DType::Bf16
}

/// Device-resident vision tower outputs ready to be spliced into a text backbone graph with 0 D2H!
struct EncodedMediaDevice {
    primary_handle: u64,
    primary_desc: TensorDesc,
    deepstack: BTreeMap<usize, (u64, TensorDesc)>,
    vis_gather_idx: Vec<i32>,
    text_mask_bytes: Vec<u8>,
    act_dtype: DType,
}

impl EncodedMediaDevice {
    fn release_all(self, host: &mut (dyn RequestHost + '_)) {
        host.release_handle(self.primary_handle);
        for (_, (hid, _)) in self.deepstack {
            host.release_handle(hid);
        }
    }
}

/// Concatenate a non-empty list of device-resident `[rows_i, hidden]` handles along axis 0 on device
/// (ZERO host round-trips!). Releases input handles when concatenating > 1 handle.
fn concat_device_rows_axis0(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    items: Vec<(u64, TensorDesc)>,
) -> AuthorResult<(u64, TensorDesc)> {
    if items.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "llm::concat_device_rows_axis0".into(),
            detail: "cannot concatenate 0 media tensors".into(),
        });
    }
    if items.len() == 1 {
        return Ok(items.into_iter().next().expect("len == 1"));
    }
    let names: Vec<String> = (0..items.len()).map(|i| format!("vis_{i}")).collect();
    let descs: Vec<(&str, TensorDesc)> = names
        .iter()
        .zip(items.iter())
        .map(|(n, (_, d))| (n.as_str(), d.clone()))
        .collect();
    let slot_configs_owned = host.slot_configs_map().map(std::borrow::Cow::into_owned);
    let graph = Ops::record_multi_with_context(
        role,
        host.ulysses_rank(),
        &descs,
        host.weight_resolver(),
        slot_configs_owned.as_ref(),
        |ops, vals| Ok(vec![ops.concat(vals, 0)?]),
    )?;
    let in_handles: Vec<u64> = items.iter().map(|&(h, _)| h).collect();
    let outs_res = host.run_graph_handles(&graph, &in_handles);
    for h in in_handles {
        host.release_handle(h);
    }
    let outs = outs_res?;
    let rec = outs.into_iter().next().ok_or_else(|| AuthorError::InvalidOp {
        op: "llm::concat_device_rows_axis0".into(),
        detail: "concat graph produced 0 outputs".into(),
    })?;
    let out_desc = graph
        .value_desc(graph.outputs[0])
        .cloned()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "llm::concat_device_rows_axis0".into(),
            detail: "missing concat output descriptor".into(),
        })?;
    Ok((rec.0, out_desc))
}

fn video_frame_to_rgb8(ht: &HostTensor) -> AuthorResult<(Vec<u8>, usize, usize)> {
    let shape = &ht.desc().shape;
    let (h, w, is_chw) = match shape.as_slice() {
        &[3, h, w] => (h, w, true),
        &[h, w, 3] => (h, w, false),
        &[1, 3, h, w] => (h, w, true),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "llm::video_frame_to_rgb8".into(),
                detail: format!("unexpected video frame shape {other:?}"),
            });
        }
    };
    let mut rgb8 = vec![0u8; h * w * 3];
    if ht.desc().dtype == DType::U8 {
        let raw = ht.bytes();
        if is_chw {
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        rgb8[(y * w + x) * 3 + c] = raw[c * h * w + y * w + x];
                    }
                }
            }
        } else {
            rgb8.copy_from_slice(&raw[..h * w * 3]);
        }
        return Ok((rgb8, w, h));
    }
    let vals = ht.to_f32()?;
    let max_v = vals.iter().copied().fold(0.0_f32, f32::max);
    let min_v = vals.iter().copied().fold(0.0_f32, f32::min);
    let to_u8 = |v: f32| -> u8 {
        let scaled = if min_v < -0.01 {
            (v * 0.5 + 0.5) * 255.0
        } else if max_v <= 1.5 {
            v * 255.0
        } else {
            v
        };
        scaled.clamp(0.0, 255.0).round() as u8
    };
    if is_chw {
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    rgb8[(y * w + x) * 3 + c] = to_u8(vals[c * h * w + y * w + x]);
                }
            }
        }
    } else {
        for i in 0..h * w * 3 {
            rgb8[i] = to_u8(vals[i]);
        }
    }
    Ok((rgb8, w, h))
}

/// Encode all multimodal spans in `tokens[start_tok..end_tok]` through `model.media` on device
/// with ZERO D2H transfers, returning device-resident `primary` & `deepstack` handles plus
/// row-scatter indices and text mask aligned to `start_tok..end_tok`.
fn encode_media_spans_on_device(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    model: &'static Lm,
    tokens: &Tokens,
    start_tok: usize,
    end_tok: usize,
) -> AuthorResult<Option<EncodedMediaDevice>> {
    let slice_kinds = &tokens.kinds()[start_tok..end_tok];
    let total_vis_rows = slice_kinds
        .iter()
        .filter(|&&k| k == TokenKind::Vision)
        .count();
    if total_vis_rows == 0 {
        return Ok(None);
    }
    let Some(mm) = model.media else {
        return Err(AuthorError::Unsupported {
            op: "llm::encode_media_spans_on_device".into(),
            detail: format!("role '{role}' has vision tokens but model.media is None"),
        });
    };
    let act_dtype = probe_slot_activation_dtype(host, role);
    let store_arc = host.artifact_store()?;
    let slot_configs_owned = host.slot_configs_map().map(std::borrow::Cow::into_owned);

    let mut primary_parts: Vec<(u64, TensorDesc)> = Vec::new();
    let mut ds_parts: BTreeMap<usize, Vec<(u64, TensorDesc)>> = BTreeMap::new();

    let release_parts = |host: &mut (dyn RequestHost + '_),
                         prim: &[(u64, TensorDesc)],
                         ds: &BTreeMap<usize, Vec<(u64, TensorDesc)>>| {
        for &(h, _) in prim {
            host.release_handle(h);
        }
        for list in ds.values() {
            for &(h, _) in list {
                host.release_handle(h);
            }
        }
    };

    for (span_idx, span) in tokens.media_spans().iter().enumerate() {
        if span.start + span.len <= start_tok || span.start >= end_tok {
            continue;
        }
        let layout = tokens.media_layouts().get(span_idx).ok_or_else(|| {
            AuthorError::InvalidOp {
                op: "llm::encode_media_spans_on_device".into(),
                detail: format!("missing resolved MediaLayout for media span {span_idx}"),
            }
        })?;

        // Collect all `MediaPiece::Span` descriptors in this media item.
        let mut piece_spans = Vec::new();
        for piece in &layout.pieces {
            if let MediaPiece::Span {
                source, transform, ..
            } = piece
            {
                piece_spans.push((source, transform));
            }
        }
        if piece_spans.is_empty() {
            continue;
        }
        let first_tf = piece_spans[0].1;
        let out_w = first_tf.width as usize;
        let out_h = first_tf.height as usize;
        let patch_sz = first_tf.patch_size as usize;
        let merge_sz = first_tf.merge_size;
        // Encode each temporal frame pair independently (`temporal = 1`) so vision self-attention
        // NEVER crosses between separate video frame pairs (exact Hugging Face Qwen3-VL parity).
        let grid = PatchGrid {
            temporal: 1,
            height: (out_h / patch_sz) as u32,
            width: (out_w / patch_sz) as u32,
        };
        let n_patches = (grid.height * grid.width) as usize;

        // Prepare lightweight frame source without retaining all expanded F32 pair buffers
        // simultaneously (`LLM-REVIEW.md` layout sizing) and report progress per pair so long
        // Ref2VA clips never trip the worker's 240s watchdog (`#5415` review).
        enum VisionPairSource {
            Still {
                shape: Vec<usize>,
                nchw: Option<Vec<f32>>,
            },
            Video {
                spool: Arc<crate::author::media::VideoSpool>,
                pairs: Vec<(usize, usize, [f32; 3], [f32; 3])>,
            },
        }
        let mut pair_source = match &span.media {
            Media::Image(img) => {
                let rgb8 = {
                    let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                    store.resolve_image(img)?.to_rgb8()?
                };
                let nchw = strassen_media::resize::resize_rgb8_bicubic_pillow_nchw_f32(
                    &rgb8,
                    img.width() as usize,
                    img.height() as usize,
                    out_w,
                    out_h,
                    first_tf.mean,
                    first_tf.std,
                )
                .map_err(|e| AuthorError::InvalidShape {
                    op: "llm::resize_rgb8_bicubic".into(),
                    detail: e.to_string(),
                })?;
                VisionPairSource::Still {
                    shape: vec![1, 3, out_h, out_w],
                    nchw: Some(nchw),
                }
            }
            Media::Video { video, .. } => {
                let spool = {
                    let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                    let (_info, spool, _audio, _hb) = store.resolve_video(video)?;
                    spool
                };
                let pairs = piece_spans
                    .iter()
                    .map(|(src, tf)| {
                        (
                            src.start as usize,
                            src.end.saturating_sub(1) as usize,
                            tf.mean,
                            tf.std,
                        )
                    })
                    .collect();
                VisionPairSource::Video { spool, pairs }
            }
            Media::Audio(_) => {
                release_parts(host, &primary_parts, &ds_parts);
                return Err(AuthorError::Unsupported {
                    op: "llm::encode_media_spans_on_device".into(),
                    detail: "Audio media encoding is not supported by this vision tower".into(),
                });
            }
        };

        let tower_pos = match mm.positions {
            Some(build_pos) => {
                let pos = build_pos(grid, merge_sz)?;
                if pos.len() != 4 * n_patches {
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(AuthorError::InvalidShape {
                        op: "MediaModel::positions".into(),
                        detail: format!(
                            "expected {} position entries for {grid:?}, got {}",
                            4 * n_patches,
                            pos.len()
                        ),
                    });
                }
                pos
            }
            None => vec![0i32; 4 * n_patches],
        };
        let (batch_frame_shape, total_pairs) = match &pair_source {
            VisionPairSource::Still { shape, .. } => (shape.clone(), 1usize),
            VisionPairSource::Video { pairs, .. } => (vec![2, 3, out_h, out_w], pairs.len()),
        };

        let mut ds_targets: Vec<usize> = Vec::new();
        let vis_descs = [
            (
                "vis_pixels",
                TensorDesc::new(batch_frame_shape.clone(), act_dtype, Layout::Nchw),
            ),
            (
                "vis_pos",
                TensorDesc::contiguous(vec![4, n_patches], DType::I32),
            ),
        ];
        let n_pairs = grid.temporal as usize;
        let vis_seq_layout = if n_pairs <= 1 {
            SeqLayout::new().seg("vision", n_patches, SegKind::Dense)
        } else {
            // Video temporal pairs attend strictly within each pair (block-diagonal cu_seqlens
            // isolation matching HF Qwen3-VL / Qwen3.5 `cu_seqlens = repeat_interleave(H*W, T)`).
            let patches_per_pair = (grid.height * grid.width) as usize;
            let mut layout = SeqLayout::new();
            for _ in 0..n_pairs {
                layout = layout.seg("vision_pair", patches_per_pair, SegKind::Isolated);
            }
            layout
        };
        let vis_graph = match Ops::record_multi_with_context(
            role,
            host.ulysses_rank(),
            &vis_descs,
            host.weight_resolver(),
            slot_configs_owned.as_ref(),
            |ops, vals| {
                let valid_seq = ops.seq(&vis_seq_layout);
                let patches = Patches {
                    data: vals[0],
                    positions: vals[1],
                    grid,
                    valid: valid_seq,
                };
                let rows = (mm.encode)(ops, &patches)?;
                let mut outs = Vec::with_capacity(1 + rows.deepstack.len());
                outs.push(rows.primary);
                for (dst_layer, ds_val) in rows.deepstack {
                    ds_targets.push(dst_layer);
                    outs.push(ds_val);
                }
                Ok(outs)
            },
        ) {
            Ok(g) => g,
            Err(e) => {
                release_parts(host, &primary_parts, &ds_parts);
                return Err(e);
            }
        };
        host.record_llm_stat(LlmStatEvent::GraphRecorded);

        let pos_rec = match import_i32_vec(host, vec![4, n_patches], &tower_pos) {
            Ok(r) => r,
            Err(e) => {
                release_parts(host, &primary_parts, &ds_parts);
                return Err(e);
            }
        };

        for pair_idx in 0..total_pairs {
            if host.is_cancelled() {
                host.release_handle(pos_rec.0);
                release_parts(host, &primary_parts, &ds_parts);
                return Err(AuthorError::Cancelled);
            }
            if total_pairs > 1 {
                let stage_msg = format!(
                    "encoding reference video ({}/{})",
                    pair_idx + 1,
                    total_pairs
                );
                host.on_stage(&stage_msg);
                host.on_progress(pair_idx + 1, total_pairs, "encoding reference video");
            }
            let (frame_shape, frame_f32) = match &mut pair_source {
                VisionPairSource::Still { shape, nchw } => (
                    shape.clone(),
                    nchw.take().unwrap_or_default(),
                ),
                VisionPairSource::Video { spool, pairs } => {
                    let (f0, f1, mean, std) = pairs[pair_idx];
                    let mut pair_frames = Vec::with_capacity(2 * 3 * out_h * out_w);
                    for fi in [f0, f1] {
                        let ht = match spool.read_frame(fi) {
                            Ok(h) => h,
                            Err(e) => {
                                host.release_handle(pos_rec.0);
                                release_parts(host, &primary_parts, &ds_parts);
                                return Err(e);
                            }
                        };
                        let (rgb8, fw, fh) = match video_frame_to_rgb8(&ht) {
                            Ok(v) => v,
                            Err(e) => {
                                host.release_handle(pos_rec.0);
                                release_parts(host, &primary_parts, &ds_parts);
                                return Err(e);
                            }
                        };
                        let nchw = match strassen_media::resize::resize_rgb8_bicubic_pillow_nchw_f32(
                            &rgb8, fw, fh, out_w, out_h, mean, std,
                        )
                        .map_err(|e| AuthorError::InvalidShape {
                            op: "llm::resize_rgb8_bicubic".into(),
                            detail: e.to_string(),
                        }) {
                            Ok(v) => v,
                            Err(e) => {
                                host.release_handle(pos_rec.0);
                                release_parts(host, &primary_parts, &ds_parts);
                                return Err(e);
                            }
                        };
                        pair_frames.extend_from_slice(&nchw);
                    }
                    (vec![2, 3, out_h, out_w], pair_frames)
                }
            };
            let frame_bytes = match f32_to_dtype_bytes(&frame_f32, act_dtype) {
                Ok(b) => b,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            drop(frame_f32);
            let pix_ht = match HostTensor::from_raw(
                TensorDesc::new(frame_shape, act_dtype, Layout::Nchw),
                frame_bytes,
            ) {
                Ok(h) => h,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            let pix_rec = match host.import_host_tensor(pix_ht) {
                Ok(r) => r,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            let vis_outs_res = host.run_graph_handles(&vis_graph, &[pix_rec.0, pos_rec.0]);
            host.release_handle(pix_rec.0);
            let mut vis_outs = match vis_outs_res {
                Ok(o) => o,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            if vis_outs.is_empty() {
                host.release_handle(pos_rec.0);
                release_parts(host, &primary_parts, &ds_parts);
                return Err(AuthorError::InvalidOp {
                    op: "llm::encode_media_spans_on_device".into(),
                    detail: "vision tower produced 0 outputs".into(),
                });
            }
            let p_rec = vis_outs.remove(0);
            let p_desc = match vis_graph.value_desc(vis_graph.outputs[0]).cloned() {
                Some(d) => d,
                None => {
                    host.release_handle(p_rec.0);
                    for r in vis_outs {
                        host.release_handle(r.0);
                    }
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(AuthorError::InvalidOp {
                        op: "llm::encode_media_spans_on_device".into(),
                        detail: "missing primary vision output descriptor".into(),
                    });
                }
            };
            primary_parts.push((p_rec.0, p_desc));
            for (idx, (&dst_layer, ds_rec)) in ds_targets.iter().zip(vis_outs.into_iter()).enumerate() {
                let ds_desc = match vis_graph.value_desc(vis_graph.outputs[1 + idx]).cloned() {
                    Some(d) => d,
                    None => {
                        host.release_handle(ds_rec.0);
                        host.release_handle(pos_rec.0);
                        release_parts(host, &primary_parts, &ds_parts);
                        return Err(AuthorError::InvalidOp {
                            op: "llm::encode_media_spans_on_device".into(),
                            detail: "missing deepstack vision output descriptor".into(),
                        });
                    }
                };
                ds_parts
                    .entry(dst_layer)
                    .or_default()
                    .push((ds_rec.0, ds_desc));
            }
        }
        host.release_handle(pos_rec.0);
    }

    let (primary_handle, primary_desc) = concat_device_rows_axis0(host, role, primary_parts)?;
    let mut deepstack = BTreeMap::new();
    for (dst_layer, parts) in ds_parts {
        match concat_device_rows_axis0(host, role, parts) {
            Ok(pair) => {
                deepstack.insert(dst_layer, pair);
            }
            Err(e) => {
                host.release_handle(primary_handle);
                for (_, (h, _)) in deepstack {
                    host.release_handle(h);
                }
                return Err(e);
            }
        }
    }

    // Build scatter indices (`0` for non-vision -> prepended zero row; `1 + vis_idx` for vision)
    // and `text_mask` (`1.0` for non-vision, `0.0` for vision).
    let seq_len = end_tok - start_tok;
    let mut vis_gather_idx = Vec::with_capacity(seq_len);
    let mut text_mask_f32 = Vec::with_capacity(seq_len);
    let mut vis_cursor = 0i32;
    for &k in slice_kinds {
        if k == TokenKind::Vision {
            vis_cursor += 1;
            vis_gather_idx.push(vis_cursor);
            text_mask_f32.push(0.0_f32);
        } else {
            vis_gather_idx.push(0);
            text_mask_f32.push(1.0_f32);
        }
    }
    let text_mask_bytes = f32_to_dtype_bytes(&text_mask_f32, act_dtype)?;

    Ok(Some(EncodedMediaDevice {
        primary_handle,
        primary_desc,
        deepstack,
        vis_gather_idx,
        text_mask_bytes,
        act_dtype,
    }))
}

fn build_raw_tokens_with_media(
    role: &str,
    model: &'static Lm,
    tok: &Tokenizer,
    slot_config: Option<&serde_json::Value>,
    spec: &TextEncode<'_>,
) -> AuthorResult<Tokens> {
    let Some(mm) = model.media else {
        return Err(AuthorError::Unsupported {
            op: "Request::encode_text".into(),
            detail: format!("role '{role}' model has no MediaModel tower to accept media"),
        });
    };
    let facts = SlotFacts::new(
        role,
        slot_config.cloned().unwrap_or(serde_json::Value::Null),
    );
    let image_pad_id = tok
        .token_to_id("<|image_pad|>")
        .or_else(|| tok.token_to_id("<|video_pad|>"))
        .unwrap_or(0);
    let video_pad_id = tok
        .token_to_id("<|video_pad|>")
        .unwrap_or(image_pad_id);

    let mut ids = Vec::new();
    let mut kinds = Vec::new();
    let mut positions = Vec::new();
    let mut mrope_t = Vec::new();
    let mut mrope_h = Vec::new();
    let mut mrope_w = Vec::new();
    let mut media_spans = Vec::new();
    let mut media_layouts = Vec::new();
    let mut next_pos = 0i32;

    let push_text_seg = |seg: &str,
                         ids: &mut Vec<u32>,
                         kinds: &mut Vec<TokenKind>,
                         positions: &mut Vec<i32>,
                         mt: &mut Vec<i32>,
                         mh: &mut Vec<i32>,
                         mw: &mut Vec<i32>,
                         next_pos: &mut i32| {
        if seg.is_empty() {
            return;
        }
        for id in tok.encode_with_special_parsing(seg, spec.special.parse_special) {
            ids.push(id);
            kinds.push(TokenKind::Text);
            positions.push(*next_pos);
            mt.push(*next_pos);
            mh.push(*next_pos);
            mw.push(*next_pos);
            *next_pos += 1;
        }
    };

    let push_media_item = |media: &Media,
                           media_index: usize,
                           ids: &mut Vec<u32>,
                           kinds: &mut Vec<TokenKind>,
                           positions: &mut Vec<i32>,
                           mt: &mut Vec<i32>,
                           mh: &mut Vec<i32>,
                           mw: &mut Vec<i32>,
                           media_spans: &mut Vec<MediaSpan>,
                           media_layouts: &mut Vec<MediaLayout>,
                           next_pos: &mut i32|
     -> AuthorResult<()> {
        let is_video = matches!(media, Media::Video { .. });
        let pad_id = if is_video { video_pad_id } else { image_pad_id };
        let info = media_to_info(media);
        let layout = (mm.layout)(&facts, &info)?;
        let span_start = ids.len();
        for (piece_idx, piece) in layout.pieces.iter().enumerate() {
            if is_video
                && matches!(piece, MediaPiece::Delimiter(_))
                && let Some(MediaPiece::Span { source, .. }) = layout.pieces.get(piece_idx + 1)
                && source.times.len() >= 2
            {
                let mid = (source.times[0] + source.times[1]) * 0.5;
                let norm_mid = if mid == 0.0 { 0.0 } else { mid };
                let ts_label = format!("<{norm_mid:.1} seconds>");
                push_text_seg(&ts_label, ids, kinds, positions, mt, mh, mw, next_pos);
            }
            match piece {
                MediaPiece::Delimiter(delims) => {
                    for &d in delims {
                        ids.push(d);
                        kinds.push(TokenKind::Special);
                        positions.push(*next_pos);
                        mt.push(*next_pos);
                        mh.push(*next_pos);
                        mw.push(*next_pos);
                        *next_pos += 1;
                    }
                }
                MediaPiece::Span {
                    positions: mp,
                    rows,
                    ..
                } => {
                    let r_count = *rows as usize;
                    for r in 0..r_count {
                        let dt = mp.temporal.get(r).copied().unwrap_or(0);
                        let dh = mp.height.get(r).copied().unwrap_or(0);
                        let dw = mp.width.get(r).copied().unwrap_or(0);
                        ids.push(pad_id);
                        kinds.push(TokenKind::Vision);
                        positions.push(*next_pos + dt);
                        mt.push(*next_pos + dt);
                        mh.push(*next_pos + dh);
                        mw.push(*next_pos + dw);
                    }
                    let adv = mp.dims[0].max(mp.dims[1]).max(mp.dims[2]).max(1) as i32;
                    *next_pos += adv;
                }
            }
        }
        media_spans.push(MediaSpan {
            media_index,
            media: media.clone(),
            start: span_start,
            len: ids.len() - span_start,
            digest: media.content_digest(),
        });
        media_layouts.push(layout);
        Ok(())
    };

    // If the raw prompt explicitly embeds `<__media__>`, `<|vision_start|><|image_pad|><|vision_end|>`,
    // or `<|image_pad|>` placeholders, replace them in order; otherwise prepend all media in order.
    let marker = if spec.text.contains("<__media__>") {
        Some("<__media__>")
    } else if spec.text.contains("<|vision_start|><|image_pad|><|vision_end|>") {
        Some("<|vision_start|><|image_pad|><|vision_end|>")
    } else if spec.text.contains("<|image_pad|>") {
        Some("<|image_pad|>")
    } else {
        None
    };

    if let Some(m) = marker {
        let mut rest = spec.text;
        let mut m_idx = 0usize;
        while let Some(pos) = rest.find(m) {
            push_text_seg(
                &rest[..pos],
                &mut ids,
                &mut kinds,
                &mut positions,
                &mut mrope_t,
                &mut mrope_h,
                &mut mrope_w,
                &mut next_pos,
            );
            if let Some(media) = spec.media.get(m_idx) {
                push_media_item(
                    media,
                    m_idx,
                    &mut ids,
                    &mut kinds,
                    &mut positions,
                    &mut mrope_t,
                    &mut mrope_h,
                    &mut mrope_w,
                    &mut media_spans,
                    &mut media_layouts,
                    &mut next_pos,
                )?;
                m_idx += 1;
            }
            rest = &rest[pos + m.len()..];
        }
        push_text_seg(
            rest,
            &mut ids,
            &mut kinds,
            &mut positions,
            &mut mrope_t,
            &mut mrope_h,
            &mut mrope_w,
            &mut next_pos,
        );
        while let Some(media) = spec.media.get(m_idx) {
            push_media_item(
                media,
                m_idx,
                &mut ids,
                &mut kinds,
                &mut positions,
                &mut mrope_t,
                &mut mrope_h,
                &mut mrope_w,
                &mut media_spans,
                &mut media_layouts,
                &mut next_pos,
            )?;
            m_idx += 1;
        }
    } else {
        for (idx, media) in spec.media.iter().enumerate() {
            push_media_item(
                media,
                idx,
                &mut ids,
                &mut kinds,
                &mut positions,
                &mut mrope_t,
                &mut mrope_h,
                &mut mrope_w,
                &mut media_spans,
                &mut media_layouts,
                &mut next_pos,
            )?;
        }
        push_text_seg(
            spec.text,
            &mut ids,
            &mut kinds,
            &mut positions,
            &mut mrope_t,
            &mut mrope_h,
            &mut mrope_w,
            &mut next_pos,
        );
    }

    if ids.is_empty() {
        ids.push(0);
        kinds.push(TokenKind::Text);
        positions.push(0);
        mrope_t.push(0);
        mrope_h.push(0);
        mrope_w.push(0);
        next_pos = 1;
    }
    let mrope_flat = pack_mrope_planes(&mrope_t, &mrope_h, &mrope_w);

    Ok(Tokens::from_parts(
        ids,
        media_spans,
        kinds,
        positions,
        Vec::new(),
        Some(role.to_owned()),
        Some(tok.vocab_size()),
        None,
        String::new(),
        spec.text.to_owned(),
        0,
    )
    .with_media_mrope(media_layouts, Some(mrope_flat), next_pos))
}

// ============================================================================
// Headless On-Device `execute_encode_text` (`f0fb08ccc` §4)
// ============================================================================

fn encode_text_cache_fingerprint(cond_digest: &[u8; 32]) -> GraphFingerprint {
    let mut h = Sha256::new();
    h.update(b"strassen.encode_text.cache/1:");
    h.update(cond_digest);
    let d = h.finish();
    GraphFingerprint([
        u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]),
        u64::from_le_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]),
        u64::from_le_bytes([d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23]]),
        u64::from_le_bytes([d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31]]),
    ])
}

/// Execute `spec.model.forward` headlessly (`Pos::needs_logits() == false`) under the active
/// request's `RequestHost`, returning device-resident `Tensor<'r>` handles for `Encoded.hidden`,
/// `Encoded.layers`, and `Encoded.mask` with ZERO host round-trips!
pub(crate) fn execute_encode_text<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    spec: &TextEncode<'_>,
    reusable: bool,
    wrap_tensor: FWrap,
) -> AuthorResult<(Encoded<'r>, Option<(ReusableResultKey, Vec<u64>)>)>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    if spec.taps.ordered.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: "TextEncode.taps.ordered must be non-empty".into(),
        });
    }
    let tok = host.slot_tokenizer(role)?;
    let cfg_json = host.slot_config_json(role).ok();

    // 1. Build checked `Tokens` via template or raw tokenization (with ordered multimodal layout).
    let mut tokens = match spec.template {
        Template::Raw if !spec.media.is_empty() => {
            build_raw_tokens_with_media(role, spec.model, &tok, cfg_json.as_ref(), spec)?
        }
        Template::Raw => {
            let mut raw_ids =
                tok.encode_with_special_parsing(spec.text, spec.special.parse_special);
            if spec.special.add_special {
                let sp = tok.special_tokens();
                if sp.add_bos_default
                    && let Some((_, bos)) = sp.bos
                    && raw_ids.first().copied() != Some(bos)
                {
                    raw_ids.insert(0, bos);
                }
                if sp.add_eos_default
                    && let Some((_, eos)) = sp.eos
                    && raw_ids.last().copied() != Some(eos)
                {
                    raw_ids.push(eos);
                }
            }
            if raw_ids.is_empty() {
                raw_ids.push(0);
            }
            let n = raw_ids.len();
            Tokens::from_parts(
                raw_ids,
                Vec::new(),
                vec![TokenKind::Text; n],
                (0..n as i32).collect(),
                Vec::new(),
                Some(role.to_owned()),
                Some(tok.vocab_size()),
                None,
                String::new(),
                spec.text.to_owned(),
                0,
            )
        }
        Template::Chat {
            system,
            drop_system,
        } => {
            let mut user_parts = Vec::with_capacity(1 + spec.media.len());
            for m in spec.media {
                user_parts.push(UserPart::Media(m));
            }
            user_parts.push(UserPart::Text(spec.text));
            let mut turns = Vec::with_capacity(2);
            if let Some(sys) = system {
                turns.push(Turn::System(sys));
            }
            turns.push(Turn::User(&user_parts));
            let chat = Chat {
                turns: &turns,
                generation_prompt: false,
                reasoning: Reasoning::Default,
                tools: None,
            };
            let mut t = render_chat_template(role, spec.model, &tok, cfg_json.as_ref(), &chat)?;
            if !drop_system {
                t.system_prefix_len = 0;
            }
            t
        }
    };
    tokens.validate_vocab(tok.vocab_size())?;

    // 2. Enforce `max_tokens` and `overflow` without splitting protected media spans.
    if let Some(max_tok) = spec.max_tokens {
        let max_len = max_tok as usize;
        if tokens.len() > max_len {
            match spec.overflow {
                Overflow::Fail => {
                    return Err(AuthorError::InvalidOp {
                        op: "Request::encode_text".into(),
                        detail: format!(
                            "token count {} exceeds max_tokens {max_len} (Overflow::Fail)",
                            tokens.len()
                        ),
                    });
                }
                Overflow::Truncate => {
                    tokens.truncate_preserving_media(max_len)?;
                }
            }
        }
    }

    let valid_len = tokens.len();
    if valid_len == 0 {
        return Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: "encoded token sequence is empty".into(),
        });
    }
    let effective_drop = (spec.drop_prefix as usize).saturating_add(tokens.system_prefix_len());
    if effective_drop >= valid_len {
        return Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: format!(
                "effective drop_prefix {effective_drop} >= valid token count {valid_len}"
            ),
        });
    }
    let kept_len = valid_len - effective_drop;
    let out_len = spec.pad_to.map_or(kept_len, |p| (p as usize).max(kept_len));

    let cond_digest = spec.conditioning_digest(role, "strassen-llm");
    let weight_ctx = host.reusable_weight_context();
    let cache_fp = encode_text_cache_fingerprint(&cond_digest);
    let cache_key = ReusableResultKey {
        authority_scope: host.authority_scope().map(str::to_owned),
        graph_fingerprint: cache_fp,
        input_lineage_digests: vec![cond_digest],
        weight_source_id: weight_ctx.0,
        weight_revision: weight_ctx.1,
        adapter_digest: weight_ctx.2,
    };
    let expected_outs = 1 + spec.taps.ordered.len();
    let cached = if reusable {
        host.lookup_reusable_handles(&cache_key)?
    } else {
        None
    };
    let hit_outs = match cached {
        Some(outs) if outs.len() == expected_outs => Some(outs),
        Some(stale) => {
            for rec in stale {
                host.release_handle(rec.0);
            }
            None
        }
        None => None,
    };
    let (mut outs, reusable_commit) = if let Some(hit_outs) = hit_outs {
        (hit_outs, None)
    } else {
        // 2b. Run multimodal vision tower on device when media spans are present (0 D2H!).
        let encoded_media =
            encode_media_spans_on_device(host, role, spec.model, &tokens, 0, valid_len)?;
        let use_mrope_4d = tokens.mrope_positions().is_some();

        // When `pad_to` is requested for a text-only causal encode (`effective_drop == 0`), run the
        // causal LM at fixed `graph_len = out_len` and zero padded rows (`valid_len..out_len`) via a
        // device mask input. Causal attention guarantees rows `0..valid_len` are bit-identical while
        // every prompt with `valid_len <= out_len` reuses ONE compiled plan and captured CUDA Graph!
        let pad_in_graph = spec.pad_to.is_some()
            && encoded_media.is_none()
            && effective_drop == 0
            && !use_mrope_4d
            && valid_len <= out_len;
        let graph_len = if pad_in_graph { out_len } else { valid_len };

    // 3. Record `spec.model.forward` with `needs_logits == false` (ZERO LM head weight lookup!).
    let pos_shape = if use_mrope_4d {
        vec![4, graph_len]
    } else {
        vec![graph_len]
    };
    let mut base_names: Vec<String> = vec![
        "tok_ids".into(),
        "pos_ids".into(),
        "out_rows".into(),
        "ordinal".into(),
        "valid_q_len".into(),
    ];
    let mut base_descs_owned: Vec<TensorDesc> = vec![
        TensorDesc::contiguous(vec![graph_len], DType::I32),
        TensorDesc::contiguous(pos_shape.clone(), DType::I32),
        TensorDesc::contiguous(vec![1], DType::I32),
        TensorDesc::contiguous(vec![graph_len], DType::I32),
        TensorDesc::contiguous(Vec::new(), DType::I64),
    ];
    if pad_in_graph {
        base_names.push("valid_row_mask".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![graph_len, 1], DType::F32));
    }
    let mut ds_layers_order: Vec<usize> = Vec::new();
    if let Some(ref em) = encoded_media {
        base_names.push("media_primary".into());
        base_descs_owned.push(em.primary_desc.clone());
        base_names.push("vis_gather_idx".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![graph_len], DType::I32));
        base_names.push("text_mask".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![graph_len, 1], em.act_dtype));
        for (&dst_layer, (_, desc)) in &em.deepstack {
            base_names.push(format!("media_ds_{dst_layer}"));
            base_descs_owned.push(desc.clone());
            ds_layers_order.push(dst_layer);
        }
    }
    let base_descs: Vec<(&str, TensorDesc)> = base_names
        .iter()
        .zip(base_descs_owned.iter())
        .map(|(n, d)| (n.as_str(), d.clone()))
        .collect();

    let mut window_reqs: Vec<(usize, u32)> = Vec::new();
    let mut host_table_reqs: Vec<RecordedHostTableSpec> = Vec::new();
    let seq_layout = SeqLayout::new().seg("text", graph_len, SegKind::Causal);
    let slot_configs_owned = host.slot_configs_map().map(std::borrow::Cow::into_owned);
    let graph_res = Ops::record_multi_with_context(
        role,
        host.ulysses_rank(),
        &base_descs,
        host.weight_resolver(),
        slot_configs_owned.as_ref(),
        |ops, vals| {
            let toks = if encoded_media.is_some() {
                let media_primary = vals[5];
                let vis_idx = vals[6];
                let text_mask = vals[7];
                let mut ds_map = BTreeMap::new();
                for (k, &dst_layer) in ds_layers_order.iter().enumerate() {
                    let raw_ds = vals[8 + k];
                    let padded_ds = ops.pad(raw_ds, &[(1, 0), (0, 0)])?;
                    let scattered_ds = ops.gather_rows(padded_ds, vis_idx, 0)?;
                    ds_map.insert(dst_layer, scattered_ds);
                }
                Toks::new_with_media(
                    vals[0],
                    graph_len,
                    Some(media_primary),
                    Some(vis_idx),
                    Some(text_mask),
                    ds_map,
                    ops.input_recorder(),
                )
            } else {
                Toks::new(
                    vals[0],
                    graph_len,
                    None,
                    BTreeMap::new(),
                    ops.input_recorder(),
                )
            };
            let causal_seq = ops.seq(&seq_layout);
            let pos = Pos::new(
                vals[1], vals[2], vals[3],
                false, // headless: NEVER request logits or touch LM head weights!
                true,  // all rows needed for selected taps!
                causal_seq, causal_seq,
            );
            let mut kv = Kv::new(true, 0, None, vals[4], ops.input_recorder());
            let lm_out = (spec.model.forward)(ops, &toks, &pos, &mut kv)?;
            if lm_out.logits.is_some() {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: "Lm::forward returned logits when Pos::needs_logits() == false".into(),
                });
            }
            window_reqs = toks.window_requests();
            host_table_reqs = toks.host_table_requests();
            let recorded = ops.recorded_taps();
            let mut selected_layers = Vec::with_capacity(spec.taps.ordered.len());
            let mut cached_row_mask: Option<(Vec<usize>, DType, Value<'_>)> = None;
            for tap in &spec.taps.ordered {
                let mut v = resolve_tap_value(tap, &recorded)?;
                let desc = ops.desc(v)?;
                let seq_axis = if desc.shape.len() >= 3 { 1 } else { 0 };
                if pad_in_graph {
                    let mask_val = match cached_row_mask.as_ref() {
                        Some((s, dt, mv)) if *s == desc.shape && *dt == desc.dtype => *mv,
                        _ => {
                            let cast_m = if desc.dtype == DType::F32 {
                                vals[5]
                            } else {
                                ops.cast(vals[5], desc.dtype)?
                            };
                            let reshaped_m = if desc.shape.len() >= 3 {
                                let mut m_shape = vec![1usize; desc.shape.len()];
                                m_shape[seq_axis] = graph_len;
                                ops.reshape(cast_m, m_shape)?
                            } else {
                                cast_m
                            };
                            let exp_m = ops.expand(reshaped_m, &desc.shape)?;
                            cached_row_mask = Some((desc.shape.clone(), desc.dtype, exp_m));
                            exp_m
                        }
                    };
                    v = ops.mul(v, mask_val)?;
                } else {
                    if effective_drop > 0 {
                        v = ops.slice(v, seq_axis, effective_drop, kept_len)?;
                    }
                    if out_len > kept_len {
                        let mut pads = vec![(0usize, 0usize); desc.shape.len()];
                        pads[seq_axis] = (0, out_len - kept_len);
                        v = ops.pad(v, &pads)?;
                    }
                }
                selected_layers.push(v);
            }
            let packed_hidden = if selected_layers.len() == 1 {
                selected_layers[0]
            } else {
                let first_desc = ops.desc(selected_layers[0])?;
                let rank = first_desc.shape.len();
                match spec.taps.pack {
                    LayerPack::Concat => ops.concat(&selected_layers, rank - 1)?,
                    LayerPack::Stack => {
                        let mut unsqueezed = Vec::with_capacity(selected_layers.len());
                        for &lv in &selected_layers {
                            let mut s = first_desc.shape.clone();
                            s.insert(1, 1);
                            unsqueezed.push(ops.reshape(lv, s)?);
                        }
                        ops.concat(&unsqueezed, 1)?
                    }
                    LayerPack::Interleaved => {
                        let seq_axis = if rank >= 3 { 1 } else { 0 };
                        ops.concat(&selected_layers, seq_axis)?
                    }
                }
            };
            let mut outs = Vec::with_capacity(1 + selected_layers.len());
            outs.push(packed_hidden);
            outs.extend(selected_layers);
            Ok(outs)
        },
    );
    let graph = match graph_res {
        Ok(g) => g,
        Err(e) => {
            if let Some(em) = encoded_media {
                em.release_all(host);
            }
            return Err(e);
        }
    };
    host.record_llm_stat(LlmStatEvent::GraphRecorded);

    // 4. Bind small input arrays + device-resident vision handles and execute ONCE on device (0 D2H!).
    let mut ids_i32: Vec<i32> = tokens.ids().iter().map(|&id| id as i32).collect();
    let mut pos_i32: Vec<i32> = match tokens.mrope_positions() {
        Some(mr) => mr.to_vec(),
        None => tokens.positions().to_vec(),
    };
    if pad_in_graph && graph_len > valid_len {
        let pad_tok = ids_i32.last().copied().unwrap_or(0);
        ids_i32.resize(graph_len, pad_tok);
        let next_pos_start = pos_i32.last().copied().map_or(0, |p| p + 1);
        for k in 0..(graph_len - valid_len) {
            pos_i32.push(next_pos_start + k as i32);
        }
    }
    let out_rows_i32 = vec![(valid_len - 1) as i32];
    let ord_i32: Vec<i32> = (0..graph_len as i32).collect();

    let mut ephemeral = Vec::new();
    let mut in_handles =
        Vec::with_capacity(base_descs.len() + window_reqs.len() + host_table_reqs.len());
    let prep_res: AuthorResult<()> = (|| {
        for (shape, data) in [
            (vec![graph_len], ids_i32.as_slice()),
            (pos_shape, pos_i32.as_slice()),
            (vec![1], out_rows_i32.as_slice()),
            (vec![graph_len], ord_i32.as_slice()),
        ] {
            let (hid, _, _) = import_i32_vec(host, shape, data)?;
            ephemeral.push(hid);
            in_handles.push(hid);
        }
        let (vql_hid, _, _) = host.create_scalar_i64(graph_len as i64)?;
        ephemeral.push(vql_hid);
        in_handles.push(vql_hid);
        if pad_in_graph {
            let mut mask_bytes = Vec::with_capacity(graph_len * 4);
            for r in 0..graph_len {
                let v: f32 = if r < valid_len { 1.0 } else { 0.0 };
                mask_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let m_ht = HostTensor::from_raw(
                TensorDesc::contiguous(vec![graph_len, 1], DType::F32),
                mask_bytes,
            )?;
            let (m_hid, _, _) = host.import_host_tensor(m_ht)?;
            ephemeral.push(m_hid);
            in_handles.push(m_hid);
        }
        if let Some(ref em) = encoded_media {
            in_handles.push(em.primary_handle);
            let (vg_hid, _, _) = import_i32_vec(host, vec![graph_len], &em.vis_gather_idx)?;
            ephemeral.push(vg_hid);
            in_handles.push(vg_hid);
            let tm_ht = HostTensor::from_raw(
                TensorDesc::contiguous(vec![graph_len, 1], em.act_dtype),
                em.text_mask_bytes.clone(),
            )?;
            let (tm_hid, _, _) = host.import_host_tensor(tm_ht)?;
            ephemeral.push(tm_hid);
            in_handles.push(tm_hid);
            for &dst_layer in &ds_layers_order {
                in_handles.push(em.deepstack[&dst_layer].0);
            }
        }
        for &vid in &graph.inputs[base_descs.len()..] {
            let name = graph
                .values
                .get(vid.index())
                .map(|v| v.name.as_str())
                .unwrap_or("");
            if let Some(rest) = name.strip_prefix("tok_window_") {
                let k: usize = rest
                    .split('_')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                let mut win = vec![-1i32; graph_len * k];
                for r in 0..graph_len {
                    for j in 0..k {
                        if r >= j {
                            win[r * k + j] = ids_i32[r - j];
                        }
                    }
                }
                let (whid, _, _) = import_i32_vec(host, vec![graph_len, k], &win)?;
                ephemeral.push(whid);
                in_handles.push(whid);
            } else if let Some(hs) = host_table_reqs.iter().find(|p| p.name == name) {
                let tok_u32: Vec<u32> = ids_i32.iter().map(|&x| x.max(0) as u32).collect();
                let raw = gather_host_table_bytes(
                    host.weight_resolver(),
                    role,
                    &hs.spec,
                    &[],
                    0,
                    &tok_u32,
                    valid_len,
                )?;
                let ht = HostTensor::from_raw(
                    TensorDesc::contiguous(vec![graph_len, hs.spec.cols], hs.spec.dtype),
                    raw,
                )?;
                let (phid, _, _) = host.import_host_tensor(ht)?;
                ephemeral.push(phid);
                in_handles.push(phid);
            } else if let Some(desc) =
                graph.value_desc(vid).filter(|_| name.starts_with(STATE_INPUT))
            {
                // It reads all of its text at once, so no token came before.
                let (zeros, _, _) = host.create_zeros(desc.clone())?;
                ephemeral.push(zeros);
                in_handles.push(zeros);
            } else {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: format!("unexpected dynamic encode_text input '{name}'"),
                });
            }
        }
        Ok(())
    })();
    if let Err(err) = prep_res {
        for eh in ephemeral {
            host.release_handle(eh);
        }
        if let Some(em) = encoded_media {
            em.release_all(host);
        }
        return Err(err);
    }

    let outs_res = host.run_graph_handles(&graph, &in_handles);
    for eh in ephemeral {
        host.release_handle(eh);
    }
    if let Some(em) = encoded_media {
        em.release_all(host);
    }
        let outs = outs_res?;
        if outs.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "Request::encode_text".into(),
                detail: "encoder graph produced zero outputs".into(),
            });
        }
        let hids: Vec<u64> = outs.iter().map(|r| r.0).collect();
        (outs, Some((cache_key, hids)))
    };
    let hidden_lin = lineage_for_llm_encoded(&cond_digest, cache_fp.0, weight_ctx, "hidden");
    let hidden = wrap_tensor(outs.remove(0), Some(hidden_lin));
    let layers: Vec<Tensor<'r>> = outs
        .into_iter()
        .enumerate()
        .map(|(idx, rec)| {
            let tag = format!("layer.{idx}");
            let lin = lineage_for_llm_encoded(&cond_digest, cache_fp.0, weight_ctx, &tag);
            wrap_tensor(rec, Some(lin))
        })
        .collect();

    // Build attention mask (`1` for valid kept rows, `0` for padded tail).
    let mut mask_bytes = vec![1u8; kept_len];
    mask_bytes.resize(out_len, 0u8);
    let mask_ht = HostTensor::from_raw(
        TensorDesc::contiguous(vec![1, out_len], DType::U8),
        mask_bytes,
    )?;
    let mask_lin = lineage_for_host_tensor("encoded.mask", &mask_ht, Some(cond_digest.as_slice()));
    let mask_rec = host.import_host_tensor(mask_ht)?;
    let mask = Some(wrap_tensor(mask_rec, Some(mask_lin)));

    // Align metadata (`kinds`, `image_spans`, `image_pad_mask`) to `effective_drop` & `out_len`.
    let mut out_kinds: Vec<TokenKind> = tokens.kinds()[effective_drop..].to_vec();
    out_kinds.resize(out_len, TokenKind::Pad);
    let image_pad_mask: Vec<bool> = out_kinds.iter().map(|&k| k == TokenKind::Vision).collect();
    let has_vision = image_pad_mask.iter().any(|&b| b);
    let image_spans: Vec<ImageSpan> = if has_vision {
        TextMeta::spans_from_image_pad_mask(&image_pad_mask)
    } else {
        Vec::new()
    };

    let meta = TextMeta {
        token_count: out_len,
        effective_prompt: tokens.effective_prompt().to_owned(),
        image_spans,
        kinds: out_kinds,
        image_pad_mask: has_vision.then_some(image_pad_mask),
        reference_digests: spec.reference_digests(),
        conditioning_digest: spec.conditioning_digest(role, "strassen-llm"),
        backend_id: "strassen-llm".to_owned(),
    };

    Ok((
        Encoded {
            hidden,
            layers,
            mask,
            pooled: None,
            meta,
        },
        reusable_commit,
    ))
}

/// Invoke a model-supplied [`HostTableSpec::gather`] function and validate its output byte length
/// (`[token_ids.len(), spec.cols]` of `spec.dtype`).
#[allow(clippy::too_many_arguments)]
fn gather_host_table_bytes(
    resolver: &dyn crate::author::net::WeightResolver,
    role: &str,
    spec: &HostTableSpec,
    history_ids: &[u32],
    cursor: usize,
    token_ids: &[u32],
    valid_rows: usize,
) -> AuthorResult<Vec<u8>> {
    let raw = (spec.gather)(&HostTableCtx {
        resolver,
        role,
        payload: spec.payload.as_deref(),
        tag: &spec.tag,
        cols: spec.cols,
        dtype: spec.dtype,
        history_ids,
        cursor,
        token_ids,
        valid_rows,
    })?;
    let expected = token_ids
        .len()
        .saturating_mul(spec.cols)
        .saturating_mul(spec.dtype.byte_size());
    if raw.len() != expected {
        return Err(AuthorError::InvalidShape {
            op: "Toks::host_table".into(),
            detail: format!(
                "host table '{}' returned {} bytes, expected {} ({}x{} {:?})",
                spec.tag,
                raw.len(),
                expected,
                token_ids.len(),
                spec.cols,
                spec.dtype
            ),
        });
    }
    Ok(raw)
}

#[inline]
fn can_use_device_argmax(opts: &GenerateOptions, rules: Option<Rules<'_>>, host: &dyn RequestHost) -> bool {
    let greedy = match opts.sampling {
        Sampling::Greedy => true,
        Sampling::Sample { temperature, .. } => temperature == 0.0,
    };
    greedy
        && host.supports_device_argmax()
        && rules.is_none()
        && !host.has_logit_filter()
        && (opts.penalties.last_n == 0
            || (opts.penalties.presence == 0.0
                && opts.penalties.frequency == 0.0
                && (opts.penalties.repeat - 1.0).abs() <= f32::EPSILON))
}

fn decode_fast_argmax_vec(
    bytes: &[u8],
    expected_rows: usize,
    vocab_len: usize,
) -> AuthorResult<Vec<u32>> {
    let expected_bytes = expected_rows.saturating_mul(4);
    if bytes.len() != expected_bytes {
        return Err(AuthorError::InvalidOp {
            op: "decode_fast_argmax_vec".into(),
            detail: format!(
                "device argmax expected {expected_bytes} bytes ({expected_rows} rows), got {}",
                bytes.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_rows);
    for chunk in bytes.chunks_exact(4) {
        let id = i32::from_le_bytes(chunk.try_into().unwrap());
        if id == -2 {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "NaN detected in unmasked logits".into(),
            });
        }
        if id == -1 {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "no finite legal token remains after masking".into(),
            });
        }
        if id < 0 || (id as usize) >= vocab_len {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: format!(
                    "device argmax returned invalid token id {id} for vocab={vocab_len}"
                ),
            });
        }
        out.push(id as u32);
    }
    Ok(out)
}

fn pack_i32_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ============================================================================
// One step of a language model, or of its draft head
// ============================================================================

type Wrap<'w, 'r> = dyn Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r> + 'w;

/// The longest step that is captured as a CUDA graph, and that may leave copies of its state.
const SHORT_STEP: usize = 8;

/// How many tokens of a prompt a step reads at most, but for a longer picture or video. What a step
/// computes has a row for each of them, so any prompt takes the memory of one piece beside its state.
/// A multiple of what a sparse attention pools, and of the steps its room grows in.
const PROMPT_PIECE: usize = 4096;

/// Tokens to read, and what to return for them.
#[derive(Clone, Copy, Default)]
struct Step<'a, 'r> {
    ids: &'a [u32],
    /// One for each token, or four rows of them.
    positions: &'a [i32],
    mrope_4d: bool,
    /// How many tokens were read before these.
    cursor: usize,
    /// How many tokens to make room for, where more follow.
    room: usize,
    /// How many tokens the next step reads, where that is known.
    next: Option<usize>,
    /// Whether it reads a prompt, so that nobody has seen a word of the answer yet.
    prompt: bool,
    /// The rows to return logits for: the last one if empty.
    out_rows: &'a [i32],
    logits: bool,
    /// The best token of each row for its logits, where the device can pick it.
    argmax: bool,
    hidden: bool,
    /// Whether some of the tokens may be taken back.
    undo: bool,
    media: Option<&'a EncodedMediaDevice>,
    /// The target's hidden row of the token before each of these: the draft head reads them.
    carry: Option<&'a Tensor<'r>>,
    /// The most a round of drafts may cost in undrafted steps for the draft head to get its room beside this step of the
    /// target's. `None` if the answer isn't drafted.
    round_cost: Option<f64>,
}

impl Step<'_, '_> {
    /// Its positions for some of its tokens, on every axis there is.
    fn positions_of(&self, tokens: std::ops::Range<usize>) -> Vec<i32> {
        let axes = self.positions.chunks(self.ids.len());
        axes.flat_map(|axis| &axis[tokens.clone()]).copied().collect()
    }
}

#[derive(Default)]
struct StepOut<'r> {
    logits: Option<Vec<f32>>,
    argmax: Option<Vec<u32>>,
    hidden: Option<Tensor<'r>>,
    undo: Option<Undo<'r>>,
}

/// How values of [`Keep::Latest`] get back to an earlier token of a step.
enum Undo<'r> {
    /// Their kernels left copies, this many bytes apart, from before each of the step's tokens.
    Copies(Vec<(StateKey, usize)>),
    /// As they were before the step: the tokens that stay are read again.
    Before(State<Tensor<'r>>),
}

/// `src` and zeros after it in a buffer of its own, with addresses to grow to `reserve` bytes.
fn private_copy<'r>(
    host: &mut (dyn RequestHost + '_),
    desc: &TensorDesc,
    reserve: u64,
    src: Option<&Tensor<'r>>,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<Tensor<'r>> {
    let fresh = wrap(host.create_zeros_to_grow(desc.clone(), reserve)?, None);
    if let Some(src) = src {
        let start = vec![0; desc.shape.len()];
        host.write_slice_unpublished(fresh.handle_id(), src.handle_id(), &start, 1)?;
    }
    Ok(fresh)
}

/// Gives every kept value room for `cap` tokens, and those the step writes to a buffer no fork or
/// saved prefix shares. Says whether that took memory.
fn ready_state<'r>(
    host: &mut (dyn RequestHost + '_),
    state: &mut State<Tensor<'r>>,
    kept: &[Kept],
    cap: usize,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<bool> {
    let (mut grew, mut copied, mut fresh) = (false, false, false);
    // First, so that a value left larger by a failure here is never copied into a smaller one.
    state.cap = cap;
    for k in kept {
        let desc = k.with_room(cap);
        let now = state.kept.get(&k.key).map(|(_, now)| now);
        if let Some(now) = now {
            let own = is_own(host, now);
            if *now.desc() != desc {
                if !grew {
                    host.maybe_inject_speculative_repair_fault("kv_growth_oom")?;
                }
                (grew, fresh) = (true, true);
                if let Keep::Rows { axis, .. } = k.keep
                    && own
                    && let Some(longer) = host.grow_handle(now.handle_id(), &desc, axis)?
                {
                    state.kept.insert(k.key, (k.keep, wrap(longer, None)));
                    continue;
                }
            } else if own || k.left == Left::Whole {
                continue;
            } else {
                copied = true;
            }
        }
        fresh = true;
        let reserve = k.with_room(reserved_room(cap)).byte_len()?;
        let own = private_copy(host, &desc, reserve, now, wrap)?;
        state.kept.insert(k.key, (k.keep, own));
    }
    if grew {
        host.record_llm_stat(LlmStatEvent::KvGrow);
    }
    host.record_llm_stat(if copied { LlmStatEvent::CowKvWrite } else { LlmStatEvent::InPlaceKvWrite });
    Ok(fresh)
}

/// State of the session's own that had to leave the card comes back once it fits there, instead of being copied for every
/// token. The step copies what it shares anyway.
fn bring_back<'r>(host: &mut (dyn RequestHost + '_), session: &mut Session<'r>, head: bool) -> AuthorResult<()> {
    let away = |t: &Tensor<'r>| is_own(host, t) && host.is_handle_host_spilled(t.handle_id());
    if !session.copies.values().any(away) && !session.state_read_by(head)?.values().any(away) {
        return Ok(());
    }
    let mut kept = session.copies.values().map(|copy| (copy.handle_id(), 0)).collect::<Vec<_>>();
    let state = session.state_read_by(head)?;
    for (keep, value) in state.kept.values().filter(|(_, value)| is_own(host, value)) {
        kept.push((value.handle_id(), keep.with_room(value.desc(), reserved_room(state.cap)).byte_len()?));
    }
    host.bring_back(&kept)
}

/// Gets ready all that a step keeps, its copies too. Says whether that took memory. If it fails it can be asked again.
fn ready_kept<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    head: bool,
    kept: &[Kept],
    cap: usize,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<bool> {
    let mut fresh = false;
    for (key, desc) in kept.iter().filter_map(|k| Some((k.key, &k.copies.as_ref()?.0))) {
        if session.copies.get(&key).is_none_or(|t| t.desc() != desc) {
            session.copies.insert(key, private_copy(host, desc, 0, None, wrap)?);
            fresh = true;
        }
    }
    Ok(ready_state(host, session.state_read_by(head)?, kept, cap, wrap)? || fresh)
}

/// The graph of a step that reads `rows` tokens of a prompt with room for `room` tokens, as a card runs it.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(private_interfaces)]
pub fn recorded_step(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    model: &'static Lm,
    rows: usize,
    room: usize,
) -> AuthorResult<OpGraph> {
    let step = Step {
        ids: &vec![0; rows],
        positions: &vec![0; rows],
        out_rows: &[(rows - 1) as i32],
        logits: true,
        ..Step::default()
    };
    Ok(record_step(host, &mut Session::new(role, 0, 0), model, &step, room, true, false)?.graph.clone())
}

/// The graph of a step of this shape for a state with room for `cap` tokens, recorded once. `direct`
/// is for kernels that write kept values in place, `copies` for those to leave copies of them.
fn record_step<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    cap: usize,
    direct: bool,
    copies: bool,
) -> AuthorResult<Arc<RecordedLmGraph>> {
    if direct && step.ids.len() <= SHORT_STEP {
        let room = planned_room(cap);
        let recorded = record_step_with(host, session, model, step, room, direct, copies)?;
        if recorded.any_room || room == cap {
            return Ok(recorded);
        }
    }
    record_step_with(host, session, model, step, cap, direct, copies)
}

fn record_step_with<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    cap: usize,
    direct: bool,
    copies: bool,
) -> AuthorResult<Arc<RecordedLmGraph>> {
    let n = step.ids.len();
    let argmax = direct && step.logits && step.argmax;
    let (weights_revision, adapter_digest) = host.weights_revision();
    // A draft head keeps all its experts on the card.
    let expert_slots = host.expert_slots(&session.role).filter(|_| step.carry.is_none());
    let key = LmBucketKey {
        role: session.role.clone(),
        model_ptr: model.semantic_id(),
        config_digest: session.config_digest,
        weights_revision,
        adapter_digest,
        seq_len: n,
        kv_cap: cap,
        out_len: step.out_rows.len(),
        logits: step.logits,
        argmax,
        hidden: step.hidden,
        direct,
        copies,
        mrope_4d: step.mrope_4d,
        is_draft: step.carry.is_some(),
        expert_slots,
    };
    let cacheable = step.media.is_none();
    if cacheable {
        let local = session.recorded_buckets.get(&key).cloned();
        if let Some(cached) = local.or_else(|| host.lookup_recorded_lm_graph(&key)) {
            session.recorded_buckets.insert(key, Arc::clone(&cached));
            host.record_llm_stat(LlmStatEvent::GraphReused);
            return Ok(cached);
        }
    }

    // In the order `run_step` binds them.
    let i32s = |shape: Vec<usize>| TensorDesc::contiguous(shape, DType::I32);
    let count = || TensorDesc::contiguous(Vec::new(), DType::I64);
    let mut inputs: Vec<(String, TensorDesc)> = vec![
        ("tok_ids".into(), i32s(vec![n])),
        ("pos_ids".into(), i32s(if step.mrope_4d { vec![4, n] } else { vec![n] })),
        ("out_rows".into(), i32s(vec![step.out_rows.len()])),
        ("ordinal".into(), i32s(vec![n])),
        ("prefix_len".into(), count()),
        ("valid_q_len".into(), count()),
    ];
    if direct {
        inputs.push(("kv_total_len".into(), i32s(vec![1])));
    }
    let carry_at = inputs.len();
    if let Some(carry) = step.carry {
        inputs.push(("h_prev".into(), carry.desc().clone()));
    }
    let media_at = inputs.len();
    if let Some(em) = step.media {
        inputs.push(("media_primary".into(), em.primary_desc.clone()));
        inputs.push(("vis_gather_idx".into(), i32s(vec![n])));
        inputs.push(("text_mask".into(), TensorDesc::contiguous(vec![n, 1], em.act_dtype)));
        for (layer, (_, desc)) in &em.deepstack {
            inputs.push((format!("media_ds_{layer}"), desc.clone()));
        }
    }
    let descs: Vec<(&str, TensorDesc)> =
        inputs.iter().map(|(name, desc)| (name.as_str(), desc.clone())).collect();

    let seq_layout = SeqLayout::new().seg("text", n, SegKind::Causal);
    let slot_configs = host.slot_configs_map().map(std::borrow::Cow::into_owned);
    let (mut kept, mut host_table_specs, mut windows) = (Vec::new(), Vec::new(), Vec::new());
    let (mut in_place, mut has_hidden) = (false, false);
    let (mut logits_dtype, mut vocab) = (DType::I32, 0);
    let graph = Ops::record_multi_with_context(
        &session.role,
        host.ulysses_rank(),
        &descs,
        host.weight_resolver(),
        slot_configs.as_ref(),
        |ops, vals| {
            let toks = if let Some(em) = step.media {
                let vis_idx = vals[media_at + 1];
                let mut deepstack = BTreeMap::new();
                for (&layer, &rows) in em.deepstack.keys().zip(&vals[media_at + 3..]) {
                    let padded = ops.pad(rows, &[(1, 0), (0, 0)])?;
                    deepstack.insert(layer, ops.gather_rows(padded, vis_idx, 0)?);
                }
                Toks::new_with_media(
                    vals[0],
                    n,
                    Some(vals[media_at]),
                    Some(vis_idx),
                    Some(vals[media_at + 2]),
                    deepstack,
                    ops.input_recorder(),
                )
            } else {
                Toks::new(vals[0], n, None, BTreeMap::new(), ops.input_recorder())
            };
            let seq = ops.seq(&seq_layout);
            let all_hidden = step.hidden && step.carry.is_none();
            let pos = Pos::new(vals[1], vals[2], vals[3], step.logits, all_hidden, seq, seq);
            let recorder = ops.input_recorder();
            let mut kv = if direct {
                Kv::new_direct_decode(cap, vals[4], vals[5], vals[6], vals[3], copies, recorder)
            } else {
                Kv::new(false, cap, Some(vals[4]), vals[5], recorder)
            };
            let out = match (step.carry, model.draft) {
                (None, _) => (model.forward)(ops, &toks, &pos, &mut kv)?,
                (Some(_), Some(head)) => (head.run)(ops, &toks, vals[carry_at], &pos, &mut kv)?,
                (Some(_), None) => {
                    return Err(AuthorError::Unsupported {
                        op: "Request::generate(draft)".into(),
                        detail: "the model has no draft head".into(),
                    });
                }
            };
            host_table_specs = toks.host_table_requests();
            windows = toks.window_requests();
            let mut outs = Vec::new();
            if step.logits {
                let logits = out.logits.ok_or_else(|| AuthorError::InvalidOp {
                    op: "Request::generate".into(),
                    detail: "the model returned no logits when Pos::needs_logits() was true".into(),
                })?;
                vocab = ops.desc(logits)?.shape.last().copied().unwrap_or(0);
                logits_dtype = ops.dtype(logits)?;
                outs.push(if argmax { ops.argmax(logits)? } else { logits });
            }
            if let Some(hidden) = out.hidden.filter(|_| step.hidden) {
                has_hidden = true;
                outs.push(hidden);
            }
            let next;
            (kept, next, in_place) = kv.into_recorded()?;
            outs.extend(next);
            Ok(outs)
        },
    )?;

    let named = |prefix: &str, k: &Kept| format!("{prefix}{}.{}", k.key.0, k.key.1);
    let bound = graph.inputs[descs.len()..].iter().map(|&input| {
        let name = graph.values.get(input.index()).map_or("", |v| v.name.as_str());
        let of = |prefix| kept.iter().position(|k: &Kept| named(prefix, k) == name);
        (of(STATE_INPUT).map(Bound::Kept))
            .or_else(|| of(COPIES_INPUT).map(Bound::Copies))
            .or_else(|| {
                host_table_specs
                    .iter()
                    .position(|p| p.name == name)
                    .map(Bound::HostTable)
            })
            .or_else(|| {
                let window = windows.iter().find(|(k, id)| name == format!("tok_window_{k}_{id}"));
                window.map(|&(k, _)| Bound::Window(k))
            })
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: format!("nothing to bind input {name:?} to"),
            })
    });
    let bound = bound.collect::<AuthorResult<Vec<_>>>()?;
    let stays = |bound: &Bound| match *bound {
        // A value that is replaced at every step has no place of its own to be read from.
        Bound::Kept(i) => direct && kept[i].left != Left::Whole,
        Bound::Copies(_) => true,
        Bound::HostTable(_) | Bound::Window(_) => false,
    };
    let named = graph.inputs[descs.len()..].iter().zip(&bound);
    let stay = named.clone().filter(|(_, bound)| stays(bound)).map(|(&input, _)| input).collect();
    let rows = named.filter_map(|(&input, bound)| match *bound {
        Bound::Kept(i) => match kept[i].keep {
            Keep::Rows { axis, .. } => Some((input, axis)),
            Keep::Latest => None,
        },
        _ => None,
    });
    let rows: BTreeMap<_, _> = rows.collect();
    let mut any_room = direct && n <= SHORT_STEP;
    let mut graph = graph.with_in_place(stay);
    if any_room && !rows.is_empty() {
        graph = graph.with_growing(rows);
        any_room = !graph.growing.is_empty();
    }
    let graph = match expert_slots {
        Some(slots) => graph.with_expert_slots(slots)?,
        None => graph,
    };
    let recorded = Arc::new(RecordedLmGraph {
        graph,
        kept,
        bound,
        host_table_specs,
        any_room,
        in_place,
        has_hidden,
        logits_dtype,
        vocab,
    });
    if cacheable {
        host.insert_recorded_lm_graph(key.clone(), Arc::clone(&recorded));
        session.recorded_buckets.insert(key, Arc::clone(&recorded));
    }
    host.record_llm_stat(LlmStatEvent::GraphRecorded);
    Ok(recorded)
}

/// Whether the session may write `value` where it is: no fork shares it, and a saved prefix at most the rows before.
fn is_own(host: &(dyn RequestHost + '_), value: &Tensor<'_>) -> bool {
    value.interest_count() == 1 && host.is_handle_own(value.handle_id())
}

/// Asks for the rows of the tokens from `from` on, for each value that saved prefixes have too. The session then writes on
/// behind theirs.
fn write_behind(host: &mut (dyn RequestHost + '_), state: &State<Tensor<'_>>, from: usize) {
    for (keep, value) in state.kept.values() {
        if let Keep::Rows { tokens, .. } = *keep
            && value.interest_count() == 1
        {
            // A saved prefix can end within the tokens of a row.
            host.write_behind(value.handle_id(), from / tokens * tokens);
        }
    }
}

/// The most that `run_step` takes at a time, beside what is there, to get ready what a step keeps with room for `cap`
/// tokens. Rows of the session's own grow where they are. Anything else gets a buffer of its own, one after another, and
/// frees the one it replaces unless another session reads that: a saved prefix can leave the card.
fn missing_state<'r>(
    host: &(dyn RequestHost + '_),
    state: Option<&State<Tensor<'r>>>,
    copies: &BTreeMap<StateKey, Tensor<'r>>,
    kept: &[Kept],
    cap: usize,
) -> AuthorResult<u64> {
    let copies = kept.iter().filter_map(|k| Some((k.copies.as_ref()?.0.clone(), copies.get(&k.key), true, false)));
    let values = kept.iter().map(|k| {
        let now = state.and_then(|s| Some(&s.kept.get(&k.key)?.1));
        (k.with_room(cap), now, k.left == Left::Whole, matches!(k.keep, Keep::Rows { .. }))
    });
    let (mut taken, mut most) = (0, 0);
    for (desc, now, shared_too, grows) in copies.chain(values) {
        let own = now.is_some_and(|now| is_own(host, now));
        if now.is_some_and(|now| *now.desc() == desc) && (own || shared_too) {
            continue;
        }
        let replaces = |now: &&Tensor<'_>| own || now.interest_count() == 1 && host.is_only_handle(now.handle_id());
        let replaced = match now.filter(replaces) {
            Some(now) => now.desc().byte_len()? as i64,
            None => 0,
        };
        taken += desc.byte_len()? as i64;
        most = most.max(if grows && own { taken - replaced } else { taken });
        taken -= replaced;
    }
    Ok(most as u64)
}

/// Lets experts leave the card if they are in the way of `recorded` or the state it needs, and other chats' state before the
/// session's own. Before the first answer that is drafted they make way for a whole round, the draft head too. True if other
/// ones stay now: the step has to be recorded for that.
fn fit_experts<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    recorded: &RecordedLmGraph,
    cap: usize,
    direct: bool,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<bool> {
    let head = step.carry.is_some();
    let state = match (head, &session.state.head) {
        (true, of) => of.as_ref().map(|h| &h.state),
        (false, _) => Some(&session.state.target),
    };
    let mut more = missing_state(host, state, &session.copies, &recorded.kept, cap)?;
    if more > 0 {
        let state = session.state.values().chain(session.copies.values());
        host.leave_last(&state.map(Tensor::handle_id).collect::<Vec<_>>());
    }
    let counted = host.expert_fit(recorded.graph.fingerprint);
    if more == 0 && counted.step && !(counted.due && !step.prompt) {
        return Ok(false);
    }
    let first_drafted = step.hidden && !counted.draft_head && model.draft.is_some();
    if head || !first_drafted || recorded.graph.expert_layers().is_empty() {
        return host.fit_experts(&[(&recorded.graph, head)], more);
    }
    let (verify, reads) = drafted_round(host, session, model, step.mrope_4d, cap, direct, wrap)?;
    more = more.max(missing_state(host, Some(&session.state.target), &session.copies, &verify.kept, cap)?);
    let Some(reads) = reads else {
        return host.fit_experts(&[(&recorded.graph, false)], more);
    };
    more += missing_state(host, None, &BTreeMap::new(), &reads.kept, cap)?;
    host.fit_experts(&[(&recorded.graph, false), (&verify.graph, false), (&reads.graph, true)], more)
}

/// The steps of a drafted round, recorded: `model` checks the drafted tokens, and its draft head reads one, if it's handed anything.
fn drafted_round<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    mrope_4d: bool,
    cap: usize,
    direct: bool,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<(Arc<RecordedLmGraph>, Option<Arc<RecordedLmGraph>>)> {
    const ROUND: usize = 1 + AUTO_DRAFT_K;
    let out_rows: [i32; ROUND] = std::array::from_fn(|i| i as i32);
    let round = Step {
        ids: &[0; ROUND],
        mrope_4d,
        out_rows: &out_rows,
        logits: true,
        argmax: true,
        hidden: true,
        undo: true,
        ..Step::default()
    };
    let verify = record_step(host, session, model, &round, cap, direct, direct)?;
    let mut row = verify.graph.outputs.get(1).and_then(|&v| verify.graph.value_desc(v)).cloned();
    if let Some(row) = &mut row {
        let axis = usize::from(row.shape.len() >= 3);
        row.shape[axis] = 1;
    }
    let Some(row) = row.filter(|_| verify.has_hidden) else { return Ok((verify, None)) };
    let carry = wrap(host.create_zeros(row)?, None);
    let read = Step { ids: &[0], out_rows: &[0], undo: false, carry: Some(&carry), ..round };
    let reads = record_step(host, session, model, &read, cap, direct, false)?;
    Ok((verify, Some(reads)))
}

/// Runs `step` and keeps what it leaves; moving the session's end past it is the caller's. A step
/// that fails or is cancelled leaves the state as it was, or none of it (`Session::forget_state`).
fn run_step<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<StepOut<'r>> {
    let (n, head) = (step.ids.len(), step.carry.is_some());
    if n == 0 {
        return Err(AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "cannot evaluate 0 tokens".into(),
        });
    }
    let last = [(n - 1) as i32];
    let out_rows = if step.out_rows.is_empty() { &last } else { step.out_rows };
    let step = &Step { out_rows, ..*step };
    let room = kv_bucket_capacity(step.room.max(step.cursor + n));
    // First, as making room for anything else could take these off the card.
    write_behind(host, session.state_read_by(head)?, step.cursor);
    if let Some(next) = session.state.head.as_ref().filter(|_| !head) {
        write_behind(host, &next.state, step.cursor);
    }
    bring_back(host, session, head)?;
    let cap = session.state_read_by(head)?.cap.max(room);

    // Kernels write in place only what is on the card. What a saved chat shares, which may have left it, is copied there
    // or only read.
    let on_card = |host: &mut (dyn RequestHost + '_), t: &Tensor<'r>| {
        host.is_handle_cuda_resident(t.handle_id())
    };
    let mut direct = host.is_cuda_host()
        && step.media.is_none()
        && session.state_read_by(head)?.values().all(|t| !is_own(host, t) || on_card(host, t));
    let (ran, undo) = loop {
        let copies = direct && step.undo && n <= SHORT_STEP;
        let recorded = record_step(host, session, model, step, cap, direct, copies)?;
        if direct && !recorded.in_place {
            direct = false;
            continue;
        }
        if fit_experts(host, session, model, step, &recorded, cap, direct, wrap)? {
            continue;
        }
        let latest = recorded.kept.iter().filter(|k| k.keep == Keep::Latest);
        let strides = latest.map(|k| Some((k.key, k.copies.as_ref()?.1))).collect();
        let undo = match strides {
            _ if !step.undo => None,
            Some(strides) if copies => Some(Undo::Copies(strides)),
            _ => Some(Undo::Before(session.state_read_by(head)?.latest())),
        };
        let mut fresh = match ready_kept(host, session, head, &recorded.kept, cap, wrap) {
            Err(err) if host.fewer_expert_slots(&err) => continue,
            ready => ready?,
        };
        // What fails here fails in the head's own step too, which an answer can do without.
        let next_head = step.round_cost.and_then(|round_cost| {
            let head = head_step(host, session, model, step, &recorded, cap, direct, wrap).ok().flatten()?;
            Some((head, round_cost))
        });
        fresh |= next_head.is_some();
        // Making room may have moved some off the card.
        let state = &session.state_read_by(head)?.kept;
        let mut written = recorded.kept.iter().filter(|k| k.left != Left::Whole).filter_map(|k| state.get(&k.key));
        if !direct
            || (!fresh || written.all(|(_, t)| on_card(host, t)))
                && (!copies || session.copies.values().all(|t| on_card(host, t)))
        {
            let drafted = match &next_head {
                _ if step.carry.is_some() => Drafted::Head,
                Some(((head, state), round_cost)) => {
                    Drafted::Target { head: &head.graph, state: *state, round_cost: *round_cost }
                }
                None => Drafted::No,
            };
            let ran = keep_step(host, session, step, &recorded, direct, drafted, wrap);
            // Memory is only asked for before a step runs.
            if ran.as_ref().is_err_and(|err| host.fewer_expert_slots(err)) {
                continue;
            }
            break (ran, undo);
        }
        direct = false;
    };

    if ran.is_err() {
        // Written in place, some values may be a token ahead of the others.
        match (undo, head) {
            (Some(Undo::Before(latest)), _) => {
                session.state_read_by(head)?.kept.extend(latest.kept);
            }
            _ if !(direct && session.state_read_by(head)?.recurrent()) => {}
            (_, true) => session.state.head = None,
            (_, false) => session.forget_state(),
        }
        host.reclaim_dropped_handles();
        return ran;
    }
    host.reclaim_dropped_handles();
    ran.map(|out| StepOut { undo, ..out })
}

/// The step in which the draft head proposes a token after `recorded` of the target's, and what more it keeps with room
/// for `cap` tokens.
fn head_step<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    recorded: &RecordedLmGraph,
    cap: usize,
    direct: bool,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<Option<(Arc<RecordedLmGraph>, u64)>> {
    let carry = match &session.state.head {
        Some(head) => head.carry.clone(),
        None => {
            let hidden = recorded.graph.outputs.get(usize::from(step.logits)).filter(|_| recorded.has_hidden);
            let Some(mut row) = hidden.and_then(|&v| recorded.graph.value_desc(v)).cloned() else { return Ok(None) };
            let axis = usize::from(row.shape.len() >= 3);
            row.shape[axis] = 1;
            wrap(host.create_zeros(row)?, None)
        }
    };
    let proposes = Step {
        ids: &[0],
        mrope_4d: step.mrope_4d,
        out_rows: &[0],
        logits: true,
        argmax: true,
        hidden: true,
        carry: Some(&carry),
        ..Step::default()
    };
    let proposes = record_step(host, session, model, &proposes, cap, direct, false)?;
    let state = session.state.head.as_ref().map(|head| &head.state);
    let state = missing_state(host, state, &BTreeMap::new(), &proposes.kept, cap)?;
    Ok(Some((proposes, state)))
}

/// Runs a recorded step, and puts what it returns for kept values in their place.
fn keep_step<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    step: &Step<'_, 'r>,
    recorded: &RecordedLmGraph,
    direct: bool,
    drafted: Drafted<'_>,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<StepOut<'r>> {
    let (n, cursor, graph) = (step.ids.len(), step.cursor, &recorded.graph);
    let ids: Vec<i32> = step.ids.iter().map(|&id| id as i32).collect();
    let ordinal: Vec<i32> = (cursor..cursor + n).map(|i| i as i32).collect();
    let mut fixed = vec![
        pack_i32_le_bytes(&ids),
        pack_i32_le_bytes(step.positions),
        pack_i32_le_bytes(step.out_rows),
        pack_i32_le_bytes(&ordinal),
        (cursor as i64).to_le_bytes().to_vec(),
        (n as i64).to_le_bytes().to_vec(),
    ];
    if direct {
        fixed.push(((cursor + n) as i32).to_le_bytes().to_vec());
    }
    let mut looked_up = Vec::new();
    for bound in &recorded.bound {
        let text = session.history.ids();
        match *bound {
            Bound::HostTable(i) => looked_up.push(gather_host_table_bytes(
                host.weight_resolver(),
                &session.role,
                &recorded.host_table_specs[i].spec,
                text,
                cursor,
                step.ids,
                n,
            )?),
            Bound::Window(k) => {
                let token = |at: usize| match at.checked_sub(cursor) {
                    Some(r) => ids[r],
                    None => text.get(at).map_or(-1, |&id| id as i32),
                };
                let window = (cursor..cursor + n)
                    .flat_map(|at| (0..k).map(move |back| at.checked_sub(back)))
                    .map(|at| at.map_or(-1, token));
                looked_up.push(pack_i32_le_bytes(&window.collect::<Vec<_>>()));
            }
            Bound::Kept(_) | Bound::Copies(_) => {}
        }
    }
    let vis_idx = step.media.map(|em| pack_i32_le_bytes(&em.vis_gather_idx));

    let copies = &session.copies;
    let state = match (step.carry, &mut session.state.head) {
        (Some(_), Some(head)) => &mut head.state,
        _ => &mut session.state.target,
    };
    let mut inputs: Vec<FastGraphInput<'_>> = fixed.iter().map(|b| FastGraphInput::Host(b)).collect();
    inputs.extend(step.carry.map(|c| FastGraphInput::Device(c.handle_id())));
    if let (Some(em), Some(vis_idx)) = (step.media, &vis_idx) {
        inputs.push(FastGraphInput::Device(em.primary_handle));
        inputs.push(FastGraphInput::Host(vis_idx));
        inputs.push(FastGraphInput::Host(&em.text_mask_bytes));
        inputs.extend(em.deepstack.values().map(|(h, _)| FastGraphInput::Device(*h)));
    }
    let mut looked_up = looked_up.iter();
    let named = &graph.inputs[inputs.len()..];
    for (bound, input) in recorded.bound.iter().zip(named) {
        inputs.push(match *bound {
            Bound::Kept(i) => {
                let handle = state.kept[&recorded.kept[i].key].1.handle_id();
                match graph.in_place.contains(input) {
                    true => FastGraphInput::DeviceDirect(handle),
                    false => FastGraphInput::Device(handle),
                }
            }
            Bound::Copies(i) => {
                FastGraphInput::DeviceDirect(copies[&recorded.kept[i].key].handle_id())
            }
            Bound::HostTable(_) | Bound::Window(_) => {
                FastGraphInput::Host(looked_up.next().map_or(&[], Vec::as_slice))
            }
        });
    }

    let mut replayed = None;
    if direct && n == 1 && step.logits && graph.outputs.len() == 1 && step.carry.is_none() {
        let (mut host_inputs, mut places) = (Vec::new(), Vec::new());
        for input in &inputs {
            match input {
                FastGraphInput::Host(bytes) => host_inputs.push(*bytes),
                FastGraphInput::DeviceDirect(handle) => places.push(*handle),
                FastGraphInput::Device(_) => {}
            }
        }
        if host_inputs.len() + places.len() == inputs.len() {
            replayed =
                host.try_replay_warm_decode_graph(graph.fingerprint, &host_inputs, &places)?;
        }
    }
    let (bytes, outs) = match replayed {
        Some(bytes) => (bytes, Vec::new()),
        None => {
            let capture = n <= SHORT_STEP;
            host.run_lm_graph(graph, &inputs, step.logits, capture, step.next, drafted)?
        }
    };
    let mut outs = outs.into_iter().map(|rec| wrap(rec, None)).collect::<VecDeque<_>>();
    let hidden = if recorded.has_hidden { outs.pop_front() } else { None };

    let rows = step.out_rows.len();
    let (mut logits, mut argmax) = (None, None);
    if step.logits && step.argmax && direct {
        argmax = Some(decode_fast_argmax_vec(&bytes, rows, recorded.vocab)?);
    } else if step.logits {
        let said = dtype_bytes_to_f32(&bytes, recorded.logits_dtype)?;
        if said.len() != rows * recorded.vocab {
            return Err(AuthorError::InvalidShape {
                op: "Request::generate".into(),
                detail: format!("expected {rows} x {} logits, got {}", recorded.vocab, said.len()),
            });
        }
        logits = Some(said);
    }

    // Rows first, for they may fail: past the end they change nothing until the end moves.
    let mut whole = Vec::new();
    for (k, next) in recorded.kept.iter().filter(|k| k.left != Left::InPlace).zip(outs) {
        if let Left::Rows(axis) = k.left {
            let mut start = vec![0; k.desc.shape.len()];
            start[axis] = cursor;
            let all = state.kept[&k.key].1.handle_id();
            let holders = if host.is_handle_own(all) { usize::MAX } else { 1 };
            host.write_slice_unpublished(all, next.handle_id(), &start, holders)?;
        } else {
            whole.push((k.key, (k.keep, next)));
        }
    }
    host.maybe_inject_speculative_repair_fault("step_halfway")?;
    state.kept.extend(whole);
    Ok(StepOut { logits, argmax, hidden, undo: None })
}

/// Where the step that reads a prompt from `start` on ends, on the way to `end`: at the next multiple
/// of `piece`, so that prompts of any length share their steps' shapes, and never inside a picture.
fn piece_end(prompt: &Tokens, start: usize, end: usize, piece: usize) -> usize {
    if end - start <= piece {
        return end;
    }
    let cut = (start / piece + 1) * piece;
    match prompt.media_spans().iter().find(|s| s.start < cut && cut < s.start + s.len) {
        Some(picture) if picture.start > start => picture.start,
        Some(picture) => picture.start + picture.len,
        None => cut,
    }
}

/// Reads the session's own text up to `end`, pictures included, and returns what `want` asks for.
/// `then` gets the step that was read, while its pictures are still there.
fn read_text<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    end: usize,
    want: Step<'_, 'r>,
    wrap: &Wrap<'_, 'r>,
    then: impl FnOnce(
        &mut (dyn RequestHost + '_),
        &mut Session<'r>,
        &Step<'_, 'r>,
        &StepOut<'r>,
    ) -> AuthorResult<()>,
) -> AuthorResult<StepOut<'r>> {
    let start = session.consumed;
    let ids = session.history.ids()[start..end].to_vec();
    let (positions, mrope_4d) = session.history.positions_of(start, end);
    let media =
        encode_media_spans_on_device(host, &session.role, model, &session.history, start, end)?;
    let step = Step {
        ids: &ids,
        positions: &positions,
        mrope_4d,
        cursor: start,
        media: media.as_ref(),
        ..want
    };
    let read = run_step(host, session, model, &step, wrap).and_then(|out| {
        session.consumed = end;
        then(host, session, &step, &out)?;
        Ok(out)
    });
    if let Some(em) = media {
        em.release_all(host);
    }
    read
}

/// Rows `start..start + count` of a `[rows, d]` or `[1, rows, d]` tensor, after `first` if given.
fn rows_of<'r>(
    host: &mut (dyn RequestHost + '_),
    first: Option<&Tensor<'r>>,
    rows: &Tensor<'r>,
    start: usize,
    count: usize,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<Tensor<'r>> {
    let mut desc = rows.desc().clone();
    let axis = usize::from(desc.shape.len() >= 3);
    let bytes = desc.shape[axis + 1..].iter().product::<usize>() * desc.dtype.byte_size();
    let before = usize::from(first.is_some());
    if let (Some(first), 0) = (first, count) {
        return Ok(first.clone());
    }
    if before == 0 && start == 0 && desc.shape[axis] == count {
        return Ok(rows.clone());
    }
    desc.shape[axis] = before + count;
    let out = wrap(host.create_zeros(desc)?, None);
    if let Some(first) = first {
        host.copy_device_bytes(out.handle_id(), 0, first.handle_id(), 0, bytes)?;
    }
    host.copy_device_bytes(
        out.handle_id(),
        before * bytes,
        rows.handle_id(),
        start * bytes,
        count * bytes,
    )?;
    Ok(out)
}

/// The draft head reads the first `stay` tokens of `step`, for which the target returned `hidden`,
/// but for the first `skip` that it has read already. That leaves it level with the target.
#[allow(clippy::too_many_arguments)]
fn head_reads<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    stay: usize,
    skip: usize,
    hidden: &Tensor<'r>,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<()> {
    if session.state.head.is_none() && step.cursor == 0 {
        // Nothing comes before the first token.
        let mut row = hidden.desc().clone();
        let axis = usize::from(row.shape.len() >= 3);
        row.shape[axis] = 1;
        let carry = wrap(host.create_zeros(row)?, None);
        session.state.head = Some(Head { state: State::default(), carry });
    }
    if skip < stay {
        let first = session.state.head.as_ref().map(|h| h.carry.clone()).filter(|_| skip == 0);
        let carry = rows_of(
            host,
            first.as_ref(),
            hidden,
            skip.saturating_sub(1),
            stay - skip.max(1),
            wrap,
        )?;
        let read = Step {
            ids: &step.ids[skip..stay],
            positions: &step.positions_of(skip..stay),
            mrope_4d: step.mrope_4d,
            cursor: step.cursor + skip,
            room: step.room,
            next: step.next,
            prompt: step.prompt,
            media: step.media,
            carry: Some(&carry),
            ..Step::default()
        };
        run_step(host, session, model, &read, wrap)?;
    }
    let last = rows_of(host, None, hidden, stay - 1, 1, wrap)?;
    if let Some(head) = &mut session.state.head {
        head.carry = last;
    }
    Ok(())
}

/// Takes back all but the first `stay` tokens of the target's last step, `step`, that left `undo`.
/// Rows need nothing: the session's end just doesn't move past them.
fn take_back<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    step: &Step<'_, 'r>,
    undo: &Undo<'r>,
    stay: usize,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<()> {
    let target = &mut session.state.target.kept;
    match undo {
        Undo::Copies(strides) => {
            for (key, stride) in strides {
                let (now, copies) = (&target[key].1, &session.copies[key]);
                let bytes = now.desc().byte_len()? as usize;
                host.copy_device_bytes(now.handle_id(), 0, copies.handle_id(), stay * stride, bytes)?;
            }
        }
        Undo::Before(latest) => {
            target.extend(latest.clone().kept);
            if stay > 0 && !latest.kept.is_empty() {
                let again = Step {
                    ids: &step.ids[..stay],
                    positions: &step.positions_of(0..stay),
                    mrope_4d: step.mrope_4d,
                    cursor: step.cursor,
                    round_cost: step.round_cost,
                    undo: true,
                    ..Step::default()
                };
                run_step(host, session, model, &again, wrap)?;
            }
        }
    }
    Ok(())
}

/// Whether the model keeps values that can be resumed only where they were taken.
fn keeps_latest<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    argmax: bool,
) -> AuthorResult<bool> {
    if !session.state.target.kept.is_empty() {
        return Ok(session.state.target.recurrent());
    }
    // The answer's own steps: recorded here, they are ready when it starts.
    let (positions, mrope_4d) = session.history.positions_of(0, 1);
    let step = Step {
        ids: &session.history.ids()[..1].to_vec(),
        positions: &positions,
        mrope_4d,
        out_rows: &[0],
        logits: true,
        argmax,
        ..Step::default()
    };
    let cap = kv_bucket_capacity(session.history.len() + 1);
    let direct = host.is_cuda_host();
    let recorded = record_step(host, session, model, &step, cap, direct, false)?;
    Ok(recorded.kept.iter().any(|k| k.keep == Keep::Latest))
}

fn publish_prefix(
    host: &mut (dyn RequestHost + '_),
    session: &Session<'_>,
    model: &'static Lm,
    config_digest: [u8; 32],
) -> AuthorResult<()> {
    if !session.reusable || session.consumed == 0 {
        return Ok(());
    }
    let authority_scope = host.authority_scope().map(str::to_owned);
    let prefix = prefix_input(session, authority_scope, model, config_digest, host.weights_revision());
    let state = session.state.map(|t| Ok::<_, AuthorError>(t.handle_id()))?;
    host.llm_prefix_store(vec![(prefix, state)])
}

fn prefix_input(
    session: &Session<'_>,
    authority_scope: Option<String>,
    model: &'static Lm,
    config_digest: [u8; 32],
    (weights_revision, adapter_digest): (u64, u64),
) -> CachedPrefixEntry {
    let c = session.consumed.min(session.history.len());
    CachedPrefixEntry {
        authority_scope,
        role: session.role.clone(),
        model_ptr: model.semantic_id(),
        config_digest,
        weights_revision,
        adapter_digest,
        template_id: session.history.template_id().map(str::to_owned),
        consumed: c,
        next_turn_at: session
            .history
            .turn_boundaries()
            .iter()
            .copied()
            .rfind(|&b| b > 0 && b <= c)
            .unwrap_or(c),
        is_system: c == session.history.system_prefix_len(),
        tokens: session.history.ids()[..c].to_vec(),
        positions: session.history.positions()[..c].to_vec(),
        mrope_positions: session.history.slice_mrope_positions(c),
        kinds: session.history.kinds()[..c].to_vec(),
        media_spans: session.history.prefix_media_spans_up_to(c),
        ..Default::default()
    }
}

const AUTO_DRAFT_K: usize = 2;
/// What experts leave free for a draft head and its rounds, or could.
pub(crate) const AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB
/// How many tokens an answer may fall behind an undrafted one before `Auto` stops drafting it. What it gained before
/// counts for up to four times as many.
const MOST_TOKENS_BEHIND: f64 = 4.0;
const AUTO_DRAFT_MAX_REPREFILL_TOKENS: usize = 512;
/// How many tokens to read again for a saved prefix that has the draft head's state, when a longer
/// one hasn't: a turn or two, so one undrafted answer doesn't end drafting for the whole chat. `Auto`
/// doesn't read media again for it.
const DRAFT_PREFIX_MAX_REREAD_TOKENS: usize = 1024;

/// Whether `DraftPolicy::Auto` goes on drafting: while the tokens its rounds gave are worth what the rounds cost.
/// `DraftPolicy::Force(k)` never changes.
///
/// Two tokens a round are the fastest: over eight kinds of answer on `qwen3.5-9b` and an RTX 4090 (cr-454), and on
/// `qwen4-35b-a3b` and an RTX 5090 (cr-503). Three gain 2 to 10% in code and nothing elsewhere, and changing over costs
/// about 0.4 s, so there is no other step.
#[derive(Debug, Clone)]
struct AutoDraftController {
    current_k: usize,
    /// Tokens an undrafted answer would be behind by now.
    ahead: f64,
}

impl AutoDraftController {
    fn new(initial_k: usize) -> Self {
        Self { current_k: initial_k, ahead: 0.0 }
    }

    #[inline]
    fn current_k(&self) -> usize {
        self.current_k
    }

    #[inline]
    fn disable(&mut self) {
        self.current_k = 0;
    }

    /// A round that cost as much as `cost` undrafted steps.
    fn record_round(&mut self, accepted: usize, cost: f64) {
        self.ahead = (self.ahead + 1.0 + accepted as f64 - cost).min(4.0 * MOST_TOKENS_BEHIND);
        if self.ahead < -MOST_TOKENS_BEHIND {
            self.disable();
        }
    }
}

/// Drafting is only a speed-up: `Auto` goes on without it after any error of the head's, and `Force`
/// if memory is short.
fn goes_on_undrafted(is_auto: bool, err: &AuthorError) -> bool {
    !matches!(err, AuthorError::Cancelled) && (is_auto || err.is_oom())
}

/// For the run's record: a forced answer isn't drafted, or not to its end.
fn undrafted_warning(policy: DraftPolicy) -> serde_json::Value {
    let DraftPolicy::Force(k) = policy else { return serde_json::Value::Null };
    serde_json::json!({
        "field": "draft_policy",
        "kind": "ignored",
        "requested": format!("force:{k}"),
        "applied": "off",
        "reason": "too little GPU memory is free to draft",
        "source": "handler",
    })
}

/// What a round costs in undrafted steps after the last one, or why `Auto` doesn't draft, or not on. What a saved chat shares may
/// have left the card: a step copies it there first.
fn auto_draft_cost(host: &dyn RequestHost, session: &Session<'_>, on_card: f64) -> Result<f64, &'static str> {
    let cost = host.drafting_cost(on_card).ok_or("the GPU memory for it does more for the weights")?;
    if !host.may_have_room_now() {
        return Err("a step was just refused GPU memory");
    }
    let left = |t: &Tensor<'_>| is_own(host, t) && host.is_handle_host_spilled(t.handle_id());
    match session.state.values().any(left) {
        true => Err("some of its state isn't on the GPU"),
        false => Ok(cost),
    }
}

/// How long a conversation can get, in tokens ([`crate::Request::room`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// The longest that fits the card beside its model, with a second state for a question while it's summed up. A longer one
    /// is read too, with the weights streamed if it must be, and refused only if not even its one state finds room.
    pub fits: usize,
    /// A chat is best summed up before it's longer than this.
    pub target: usize,
}

/// The longest [`Room::target`], whatever the card has room for. A person shouldn't wait much more than half a minute until a chat
/// is read again, as after a restart or another model's run. On an RTX 5090 that takes `qwen4-35b-a3b` 16 to 19 s with 101,000 tokens
/// and 86 to 88 s with 194,000, and `qwen3.5-9b` 2.6 s with 18,000 and 52 to 55 s with 200,000. Worked out between those, this many
/// take about 30 to 40 s.
pub(crate) const LONGEST_CHAT: usize = 1 << 17;

/// [`Room::fits`] of `session`'s conversation, `tokens` long, which `model` reads.
pub(crate) fn room_of<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    tokens: usize,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<Option<usize>> {
    let config = host.slot_config_json(&session.role)?;
    let own = configured_max_context_len(&config);
    let (Some(limit), Some(card)) = (own, host.model_ceiling_bytes()) else { return Ok(own) };
    // One piece fits wherever the model runs.
    if tokens <= PROMPT_PIECE || limit <= PROMPT_PIECE {
        return Ok(own);
    }
    let ram = host.most_ram_for_experts() >> 30;
    let key = (session.config_digest, host.weights_revision(), card, ram);
    if let Some(&room) = host.lm_rooms().and_then(|rooms| rooms.get(&key)) {
        return Ok(Some(room));
    }
    let began = Instant::now();
    let drafts = model.draft.is_some() && config["has_mtp_draft"] == true;
    let room = match room_on_card(host, session, model, limit, card, ram << 30, drafts, wrap) {
        Ok(room) => room,
        Err(why) => {
            tracing::warn!("how long a conversation fits this card isn't known: {why}");
            return Ok(own);
        }
    };
    tracing::info!(room, limit, ram_gib = ram, ms = began.elapsed().as_millis() as u64, "a conversation can get this long on this card");
    if let Some(rooms) = host.lm_rooms() {
        rooms.insert(key, room);
    }
    Ok(Some(room))
}

/// Up to `limit` tokens. Plans a step at one to three lengths.
fn room_on_card<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    limit: usize,
    card: u64,
    ram: u64,
    drafts: bool,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<usize> {
    let mut takes = |room: usize| -> AuthorResult<(usize, [f64; 2])> {
        let (ids, positions) = ([0; PROMPT_PIECE], [0; PROMPT_PIECE]);
        let step = Step {
            ids: &ids,
            positions: &positions,
            cursor: room - PROMPT_PIECE,
            out_rows: &[PROMPT_PIECE as i32 - 1],
            logits: true,
            ..Step::default()
        };
        let mut recorded = record_step(host, session, model, &step, room, true, false)?;
        if !recorded.in_place {
            recorded = record_step(host, session, model, &step, room, false, false)?;
        }
        // Experts make way for the draft head and its state as well.
        let head = match drafts && !recorded.graph.expert_layers().is_empty() {
            true => drafted_round(host, session, model, false, room, recorded.in_place, wrap)?.1,
            false => None,
        };
        let (whole, least) = host.step_bytes(&recorded.graph, head.as_ref().map(|head| &head.graph), ram)?;
        // Twice: a question during a summary needs a state of its own beside the summary's.
        let kept = recorded.kept.iter().chain(head.iter().flat_map(|head| &head.kept));
        let states = 2.0 * kept.map(|kept| kept.with_room(room).byte_len().unwrap_or(0)).sum::<u64>() as f64;
        Ok((room, [whole as f64 + states, least as f64 + states]))
    };
    let far = kv_bucket_capacity(limit.min(LONGEST_CHAT));
    let mut points = vec![takes(far)?];
    if points[0].1[0] > card as f64 || far < limit {
        if far / 2 > PROMPT_PIECE {
            points.insert(0, takes(kv_bucket_capacity(far / 2))?);
        }
        if points[0].1[0] > card as f64 {
            points.insert(0, takes(PROMPT_PIECE)?);
        }
    }
    Ok(most_tokens(&points, card, limit))
}

/// How many tokens fit in `card` bytes, up to `limit`, by what each of `points` takes with all of the
/// model's weights on the card that stay there and with as few as it runs with. The second counts only if the weights
/// don't fit beside the shortest. What a step takes grows with the tokens, never slower than before.
fn most_tokens(points: &[(usize, [f64; 2])], card: u64, limit: usize) -> usize {
    let card = card as f64;
    let by = usize::from(points[0].1[0] > card);
    if points.last().is_some_and(|(tokens, takes)| *tokens >= limit && takes[by] <= card) {
        return limit;
    }
    let shortest = points[0].0;
    let segment = points.windows(2).rev().find(|ends| ends[0].1[by] <= card);
    let room = segment.map_or(shortest as f64, |ends| {
        let ((from, low), (to, high)) = ((ends[0].0 as f64, ends[0].1[by]), (ends[1].0 as f64, ends[1].1[by]));
        if high <= low { limit as f64 } else { from + (to - from) * (card - low) / (high - low) }
    });
    (room as usize / 2048 * 2048).max(shortest).min(limit)
}

enum DecodeModeState {
    Lockstep {
        next_logits: Option<Vec<f32>>,
        pending_fast_tok: Option<u32>,
        /// The last token hasn't been read yet.
        read_on: bool,
        use_device_argmax: bool,
        step_idx: u32,
    },
    Speculative {
        prefill_logits: Option<Vec<f32>>,
        pending_anchor: Option<u32>,
        round_idx: usize,
        draft_k: usize,
        auto_controller: Option<AutoDraftController>,
    },
}

/// Extract declared maximum sequence/context length from a slot config JSON (`cr-445`).
pub fn configured_max_context_len(cfg_json: &serde_json::Value) -> Option<usize> {
    let lookup = |obj: &serde_json::Map<String, serde_json::Value>| -> Option<usize> {
        for key in ["max_position_embeddings", "context_length", "max_seq_len"] {
            if let Some(v) = obj.get(key).and_then(serde_json::Value::as_u64)
                && let Ok(n) = usize::try_from(v)
                && n > 0
            {
                return Some(n);
            }
        }
        None
    };
    let root = cfg_json.as_object()?;
    lookup(root).or_else(|| {
        root.get("text_config")
            .and_then(serde_json::Value::as_object)
            .and_then(lookup)
    })
}

/// Returns `true` when an error represents physical KV-cache / VRAM exhaustion during decode
/// growth (convertible into `StopReason::Capacity` preserving already-committed tokens!).
#[inline]
fn is_kv_capacity_err(err: &AuthorError) -> bool {
    matches!(
        err,
        AuthorError::ResourceExhausted { .. } | AuthorError::Exec(ExecError::OutOfMemory { .. })
    )
}

fn binding_config_tokenizer_digest(cfg_json: &serde_json::Value, tok: &Tokenizer) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.llm.binding/2:");
    h.update(&config_json_digest(cfg_json));
    h.update(&(tok.vocab_size() as u64).to_le_bytes());
    let sp = tok.special_tokens();
    if let Some((ref s, id)) = sp.bos {
        h.update(b"bos:");
        h.update(s.as_bytes());
        h.update(&id.to_le_bytes());
    }
    if let Some((ref s, id)) = sp.eos {
        h.update(b"eos:");
        h.update(s.as_bytes());
        h.update(&id.to_le_bytes());
    }
    if let Some(ct) = tok.chat_template() {
        h.update(b"tpl:");
        h.update(ct.as_bytes());
    }
    h.finish()
}

struct ActiveDecodeState<'s> {
    tok: Tokenizer,
    config_digest: [u8; 32],
    eos_ids: Vec<u32>,
    prompt_count: u32,
    max_ctx: Option<usize>,
    cached_len: usize,
    prefill_tokens: u64,
    prefill_us: u64,
    gen_t0: Instant,
    ttft_us: Option<u64>,
    first_visible_text_us: Option<u64>,
    decode_us: u64,
    decode_steps: u64,
    generated_tokens: Vec<u32>,
    drafted_total: u32,
    accepted_total: u32,
    stream_acc: StreamAccumulator,
    held: Held<'s>,
    thinking_limit: Option<usize>,
    /// Tokens said next whatever the model picks.
    forced: VecDeque<u32>,
    /// The error that left no room for more of the answer.
    no_memory: Option<AuthorError>,
    mode: DecodeModeState,
}

impl ActiveDecodeState<'_> {
    /// How many tokens the thought may still take. It opens the answer, so all said so far is its own.
    fn thought_left(&self) -> usize {
        match self.thinking_limit {
            Some(limit) if self.stream_acc.in_thinking => {
                limit.saturating_sub(self.generated_tokens.len())
            }
            _ => usize::MAX,
        }
    }

    /// The end of a line, or an eighth past the limit: cut within a number, a thought leaves a
    /// wrong one behind, and the model answers with it. Never between the tokens of one character.
    fn at_a_place_to_cut(&self) -> bool {
        let last = self.generated_tokens.last().and_then(|&id| self.tok.decode_token_bytes(id));
        let limit = self.thinking_limit.unwrap_or(0);
        self.stream_acc.utf8_pending.is_empty()
            && (last.is_some_and(|said| said.ends_with(b"\n"))
                || self.generated_tokens.len() >= limit + limit / 8)
    }
}

enum GeneratePhase<'s> {
    Init {
        tok: Tokenizer,
        config_digest: [u8; 32],
        max_ctx: Option<usize>,
        gen_t0: Instant,
    },
    Decoding(Box<ActiveDecodeState<'s>>),
    Done,
}

/// Incremental step-driven generation state machine backing [`Generating<'s, 'r>`] (`f0fb08ccc` §4,
/// `cr-445` / Codex P2 + P4.1–P4.4).
pub(crate) struct GenerateRunner<'s, 'r> {
    host: SharedHost<'r>,
    request_id: u64,
    request_nonce: u64,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    session: &'s mut Session<'r>,
    prompt: Tokens,
    model: &'static Lm,
    opts: &'s GenerateOptions,
    /// As `opts` has it, until the prompt has to be read again without the draft head. `Auto` only if the model has a
    /// draft head and states what a round costs.
    draft: DraftPolicy,
    /// That cost, and any for `Force`.
    round_cost: f64,
    /// What `opts` and the prompt's functions hold the answer to.
    rules: Option<Rules<'s>>,
    phase: GeneratePhase<'s>,
}

/// Construct an incremental [`Generating<'s, 'r>`] handle after running upfront zero-GPU
/// validation (cancellation, prompt vocab, model/config consistency, and explicit refusal of
/// unsupported grammars before prefill).
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_generate<'s, 'r>(
    host: SharedHost<'r>,
    request_id: u64,
    request_nonce: u64,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    session: &'s mut Session<'r>,
    prompt: &'s Tokens,
    model: &'static Lm,
    opts: &'s GenerateOptions,
) -> Generating<'s, 'r> {
    let gen_t0 = Instant::now();
    let upfront: AuthorResult<(Tokenizer, Option<Rules<'s>>, [u8; 32], Option<usize>, Option<f64>)> = (|| {
        let mut h_ref = host.borrow_mut();
        let h: &mut (dyn RequestHost + '_) = &mut **h_ref;
        h.reclaim_dropped_handles();
        if h.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if prompt.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "prompt Tokens cannot be empty".into(),
            });
        }
        let tok = h.slot_tokenizer(&session.role)?;
        prompt.validate_vocab(tok.vocab_size())?;
        // Refuse unsupported grammars (`Regex`, `Lark`) and invalid schemas/token lists BEFORE
        // any KV lookup, prefill, or GPU work (`cr-445` / Codex P4.1)!
        let rules = Rules::of(opts.grammar.as_ref(), prompt.calls.as_deref(), tok.vocab_size())?;

        let cfg_json = h.slot_config_json(&session.role)?;
        let max_ctx = configured_max_context_len(&cfg_json);
        let has_head = cfg_json.get("has_mtp_draft").and_then(serde_json::Value::as_bool) == Some(true);
        let round_cost = match (opts.draft, model.draft) {
            (DraftPolicy::Auto, Some(Draft { mode: DraftMode::ShiftedOwnKv, round_cost, .. })) if has_head => {
                let encoding = h.weight_resolver().encoding(&session.role);
                round_cost(&SlotFacts::new(&session.role, cfg_json.clone()).with_encoding(encoding))
            }
            _ => None,
        };
        // A reply stops at the context limit; only a prompt that leaves it no room is refused.
        if let Some(limit) = max_ctx
            && prompt.len() + usize::from(opts.max_tokens > 0) > limit
        {
            return Err(AuthorError::ContextLengthExceeded { prompt: prompt.len(), limit, on_card: false });
        }
        // Upfront speculative draft capability validation BEFORE mutating `session` (Codex P4.3/P4.4):
        // refuse missing draft heads cleanly without touching any prior session state!
        if !h.has_logit_filter()
            && let DraftPolicy::Force(k) = opts.draft
            && k > 0
        {
            let Some(Draft {
                mode: DraftMode::ShiftedOwnKv,
                ..
            }) = model.draft
            else {
                return Err(AuthorError::Unsupported {
                    op: "Request::generate(DraftPolicy::Force)".into(),
                    detail: "model does not declare a ShiftedOwnKv draft head".into(),
                });
            };
            if cfg_json
                .get("has_mtp_draft")
                .and_then(serde_json::Value::as_bool)
                == Some(false)
            {
                return Err(AuthorError::Unsupported {
                    op: "Request::generate(DraftPolicy::Force)".into(),
                    detail: "checkpoint config declares has_mtp_draft=false; no draft head available".into(),
                });
            }
        }
        let config_digest = binding_config_tokenizer_digest(&cfg_json, &tok);
        let model_ptr = model.semantic_id();

        if let Some(prev_ptr) = session.model_ptr
            && prev_ptr != model_ptr
        {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "cannot change Lm model on an active Session; start a new Session".into(),
            });
        }
        if let Some(prev_cd) = session.config_digest
            && prev_cd != config_digest
        {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "slot config changed on an active Session; start a new Session".into(),
            });
        }
        Ok((tok, rules, config_digest, max_ctx, round_cost))
    })();

    match upfront {
        Ok((tok, rules, config_digest, max_ctx, round_cost)) => {
            Generating::running(GenerateRunner {
                host,
                request_id,
                request_nonce,
                drop_queue,
                session,
                prompt: prompt.clone(),
                model,
                opts,
                draft: match opts.draft {
                    DraftPolicy::Auto if round_cost.is_none() => DraftPolicy::Off,
                    draft => draft,
                },
                round_cost: round_cost.unwrap_or(f64::INFINITY),
                rules,
                phase: GeneratePhase::Init {
                    tok,
                    config_digest,
                    max_ctx,
                    gen_t0,
                },
            })
        }
        Err(err) => Generating::ready(Err(err), Vec::new()),
    }
}

impl<'s, 'r> GenerateRunner<'s, 'r> {
    #[allow(clippy::too_many_arguments)]
    fn finalize_state(
        host: &mut (dyn RequestHost + '_),
        session: &Session<'r>,
        model: &'static Lm,
        rules: Option<Rules<'_>>,
        st: ActiveDecodeState<'_>,
        stop_reason: StopReason,
        out_events: &mut VecDeque<TextDelta>,
    ) -> AuthorResult<Generated> {
        let (text, parts) = st.stream_acc.finish(host, out_events);
        let end_us = st.gen_t0.elapsed().as_micros() as u64;
        let final_ttft = st.ttft_us.unwrap_or(end_us);
        let final_first_visible = st.first_visible_text_us.unwrap_or(if !text.is_empty() {
            end_us
        } else {
            final_ttft
        });
        host.record_llm_stat(LlmStatEvent::Timing {
            prefill_us: st.prefill_us,
            ttft_us: final_ttft,
            first_visible_text_us: final_first_visible,
            decode_us: st.decode_us,
            prefill_tokens: st.prefill_tokens,
            decode_steps: st.decode_steps,
        });

        // An answer that its grammar refuses leaves nothing of what it said in the cache.
        if let Some(rules) = rules.filter(|_| stop_reason != StopReason::Cancelled) {
            rules.check(&text, || {
                let (written, said) = (st.generated_tokens.len(), session.history.len());
                ended_partway(&stop_reason, st.no_memory, written, said, st.max_ctx)
            })?;
        }
        // The template writes a finished answer differently from how it was generated, so recurrent
        // state taken after one can never be resumed: the point before the answer is the one to keep.
        let resumable =
            !session.state.target.recurrent() || session.history.turn_boundaries().is_empty();
        if resumable {
            publish_prefix(host, session, model, st.config_digest)?;
        }

        Ok(Generated {
            usage: Usage {
                prompt: st.prompt_count,
                cached: st.cached_len as u32,
                generated: st.generated_tokens.len() as u32,
                drafted: st.drafted_total,
                accepted: st.accepted_total,
            },
            tokens: st.generated_tokens,
            text,
            parts,
            stop: stop_reason,
        })
    }

    /// Execute one incremental step of generation (prefill, 1 lockstep decode token, or 1
    /// speculative verify/repair round). Pushes newly committed [`TextDelta`]s to `out_events`
    /// immediately so streaming consumers observe deltas while generation is still in flight.
    /// Returns `Some(AuthorResult<Generated>)` when generation finishes, or `None` to continue.
    fn step_once(
        &mut self,
        out_events: &mut VecDeque<TextDelta>,
    ) -> Option<AuthorResult<Generated>> {
        let phase = std::mem::replace(&mut self.phase, GeneratePhase::Done);
        let req_id = self.request_id;
        let req_nonce = self.request_nonce;
        let drop_queue = Arc::clone(&self.drop_queue);
        let wrap_tensor = move |rec: HandleRecord, lineage_digest: Option<[u8; 32]>| {
            Request::wrap_tensor_raw(req_id, req_nonce, &drop_queue, rec, lineage_digest)
        };

        let mut host_ref = self.host.borrow_mut();
        let host: &mut (dyn RequestHost + '_) = &mut **host_ref;

        match phase {
            GeneratePhase::Done => Some(Err(AuthorError::InvalidOp {
                op: "Generating::step_once".into(),
                detail: "generation already finished".into(),
            })),

            GeneratePhase::Init {
                tok,
                config_digest,
                max_ctx,
                gen_t0,
            } => {
                let undrafted = GeneratePhase::Init {
                    tok: tok.clone(),
                    config_digest,
                    max_ctx,
                    gen_t0,
                };
                let mut tried_drafting = false;
                let init_res = (|| -> AuthorResult<Option<Generated>> {
                    if host.is_cancelled() {
                        return Err(AuthorError::Cancelled);
                    }
                    let (model, round_cost) = (self.model, self.round_cost);
                    let model_ptr = model.semantic_id();
                    let (weights_revision, adapter_digest) = host.weights_revision();

                    let eos_ids = end_token_ids(&tok);

                    // `DraftPolicy::Auto` drafts (`AutoDraftController`) without a logit filter, with
                    // `max_tokens > 2` and room for the head that pays. Otherwise it answers without.
                    // The host's logit filter may keep state of its own that a refused draft
                    // couldn't take back, so it stays strictly lockstep.
                    let has_filter = host.has_logit_filter();
                    let has_diagnostic_rounds = !self.session.diagnostic_draft_rounds.is_empty();
                    let is_auto_draft = matches!(self.draft, DraftPolicy::Auto);
                    let auto_eligible = is_auto_draft
                        && !has_filter
                        && self.opts.max_tokens > 2
                        && auto_draft_cost(host, self.session, round_cost).is_ok();
                    tried_drafting = auto_eligible;
                    let initial_draft_k: usize = if has_filter {
                        0
                    } else {
                        match self.draft {
                            // Refused before, and nothing has made room since: the prompt isn't read again for it.
                            DraftPolicy::Force(k) if k > 0 && !host.may_have_room_now() => {
                                host.push_warning(undrafted_warning(self.draft));
                                0
                            }
                            DraftPolicy::Force(k) => k as usize,
                            DraftPolicy::Auto => {
                                if auto_eligible {
                                    AUTO_DRAFT_K
                                } else {
                                    0
                                }
                            }
                            DraftPolicy::Off => 0,
                        }
                    };

                    // Keep the original physical versions and slot owners alive until every
                    // fallible prefill step succeeds. Only immutable recordings can be reused
                    // across an abort. The next proposal stays queued until decode begins.
                    let mut candidate = self.session.shared_state();
                    candidate.recorded_buckets = std::mem::take(&mut self.session.recorded_buckets);
                    let mut previous = std::mem::replace(self.session, candidate);

                    let run_init_tx = || -> AuthorResult<Option<Generated>> {
                    let active_scope = host.authority_scope().map(str::to_owned);
                    let mut active_draft_k = initial_draft_k;
                    let mut auto_controller: Option<AutoDraftController> =
                        (is_auto_draft && active_draft_k > 0)
                            .then(|| AutoDraftController::new(active_draft_k));
                    let mut drafting = active_draft_k > 0
                        && matches!(
                            model.draft,
                            Some(Draft { mode: DraftMode::ShiftedOwnKv, .. })
                        );

                    // 1. Resolve longest valid reusable prefix via the ONE unified validator
                    //    (`validate_reusable_prefix`) checking authority scope, binding identity,
                    //    ordered tokens, 1D + 4D M-RoPE positions, kinds, and full ordered media
                    //    spans & layouts!
                    let query_media_spans = self.prompt.prefix_media_spans();
                    let query_cand = PrefixCandidate {
                        authority_scope: active_scope.as_deref(),
                        role: &self.session.role,
                        model_ptr,
                        config_digest,
                        weights_revision,
                        adapter_digest,
                        template_id: self.prompt.template_id(),
                        consumed: self.prompt.len(),
                        tokens: self.prompt.ids(),
                        positions: self.prompt.positions(),
                        mrope_positions: self.prompt.mrope_positions(),
                        kinds: self.prompt.kinds(),
                        media_spans: &query_media_spans,
                        has_recurrent: false,
                    };

                    // What is already read of this prompt: by this session, or by an earlier one.
                    let live = self.session.consumed > 0;
                    let mut read = 0;
                    let mut state = std::mem::take(&mut self.session.state);
                    if live {
                        let cached_media_spans = self.session.history.prefix_media_spans();
                        let cached_cand = PrefixCandidate {
                            authority_scope: active_scope.as_deref(),
                            role: &self.session.role,
                            model_ptr: self.session.model_ptr.unwrap_or(usize::MAX),
                            config_digest: self.session.config_digest.unwrap_or([0u8; 32]),
                            weights_revision: self.session.weights_revision.unwrap_or(u64::MAX),
                            adapter_digest: self.session.adapter_digest.unwrap_or(u64::MAX),
                            template_id: self.session.history.template_id(),
                            consumed: self.session.consumed,
                            tokens: self.session.history.ids(),
                            positions: self.session.history.positions(),
                            mrope_positions: self.session.history.mrope_positions(),
                            kinds: self.session.history.kinds(),
                            media_spans: &cached_media_spans,
                            has_recurrent: state.target.recurrent(),
                        };
                        read = validate_reusable_prefix(&cached_cand, &query_cand);
                        if read < self.session.consumed {
                            state.head = None;
                        }
                    } else if self.session.reusable {
                        let query = LlmPrefixQuery {
                            authority_scope: active_scope.clone(),
                            role: self.session.role.clone(),
                            model_ptr,
                            config_digest,
                            weights_revision,
                            adapter_digest,
                            template_id: self.prompt.template_id().map(str::to_owned),
                            tokens: self.prompt.ids().to_vec(),
                            positions: self.prompt.positions().to_vec(),
                            mrope_positions: self.prompt.mrope_positions().map(ToOwned::to_owned),
                            kinds: self.prompt.kinds().to_vec(),
                            media_spans: query_media_spans,
                            drafts: if drafting { self.draft } else { DraftPolicy::Off },
                        };
                        if let Some((matched, saved)) = host.llm_prefix_lookup(&query)? {
                            read = matched;
                            state = saved.map(|rec| Ok::<_, AuthorError>(wrap_tensor(rec.clone(), None)))?;
                        }
                    }
                    // The head reads on only from where the target is. Without that, `Auto` keeps a
                    // prefix that is long or has media, whose encoder may push out the weights, and
                    // doesn't draft; else the prompt is read again from its start.
                    if drafting && read > 0 && state.head.is_none() {
                        let costly = read > AUTO_DRAFT_MAX_REPREFILL_TOKENS
                            || self.prompt.media_spans().iter().any(|span| span.start < read);
                        if auto_controller.is_some() && costly {
                            active_draft_k = 0;
                            auto_controller = None;
                            drafting = false;
                        } else {
                            read = 0;
                        }
                    }
                    if !drafting {
                        state.head = None;
                    }
                    if !live && self.session.reusable {
                        host.record_llm_stat(match read {
                            0 => LlmStatEvent::PrefixCacheMiss,
                            _ => LlmStatEvent::PrefixCacheHit,
                        });
                    }
                    // A replacement needs none of the old buffers, so it starts without them.
                    self.session.state = if read > 0 { state } else { ModelState::default() };
                    self.session.consumed = read;
                    let cached_len = read;

                    self.session.model_ptr = Some(model_ptr);
                    self.session.config_digest = Some(config_digest);
                    self.session.weights_revision = Some(weights_revision);
                    self.session.adapter_digest = Some(adapter_digest);
                    self.session.history = self.prompt.clone();
                    self.session.pending_token = None;

                    // 2. Read the rest of the prompt. State that can be resumed only where it was
                    //    taken is saved on the way, where a later turn of this chat starts.
                    let full_n = self.prompt.len();
                    let mut checkpoint_ends: Vec<usize> = Vec::new();
                    if self.session.reusable {
                        let spans = self.prompt.media_spans();
                        let turn = self.prompt.turn_boundaries().last().copied();
                        let system = Some(self.prompt.system_prefix_len()).filter(|&len| len >= 64);
                        checkpoint_ends = system.into_iter().chain(turn).collect();
                        checkpoint_ends.retain(|&b| {
                            b > cached_len
                                && b < full_n
                                && !spans.iter().any(|s| s.start < b && b < s.start + s.len)
                        });
                        checkpoint_ends.sort_unstable();
                        checkpoint_ends.dedup();
                    }
                    let use_argmax = can_use_device_argmax(self.opts, self.rules, host);
                    if !checkpoint_ends.is_empty()
                        && !keeps_latest(host, self.session, model, use_argmax)?
                    {
                        checkpoint_ends.clear();
                    }

                    let prefill_tokens = (full_n - cached_len) as u64;
                    let prefill_t0 = Instant::now();
                    if drafting {
                        host.maybe_inject_speculative_repair_fault("draft_rows_oom")?;
                    }
                    // Where each step ends, and how far its state needs room.
                    let (mut steps, mut at) = (Vec::new(), cached_len);
                    for room in checkpoint_ends.iter().copied().chain([full_n]) {
                        while at < room {
                            at = piece_end(&self.prompt, at, room, self.session.piece);
                            steps.push((at, room));
                        }
                    }
                    let mut next_logits = None;
                    let mut steps = steps.into_iter().peekable();
                    while let Some((end, room)) = steps.next() {
                        let next = steps.peek().map(|&(next, _)| next - end);
                        if host.is_cancelled() {
                            return Err(AuthorError::Cancelled);
                        }
                        // Without logits a model returns a text encoder's output, not the head's rows.
                        let want = Step {
                            room,
                            next,
                            prompt: true,
                            logits: drafting || end == full_n,
                            hidden: drafting,
                            round_cost: drafting.then_some(round_cost),
                            ..Step::default()
                        };
                        let mut undrafted = None;
                        let read = read_text(
                            host,
                            self.session,
                            model,
                            end,
                            want,
                            &wrap_tensor,
                            |host, session, step, out| {
                                if !drafting {
                                    return Ok(());
                                }
                                // The weights and the target's state are there by now.
                                let refused = auto_draft_cost(host, session, round_cost).err();
                                if let Some(why) = refused.filter(|_| is_auto_draft) {
                                    undrafted = Some(why.to_owned());
                                    return Ok(());
                                }
                                let hidden = out.hidden.as_ref().ok_or_else(|| AuthorError::InvalidOp {
                                    op: "Request::generate(draft)".into(),
                                    detail: "the target returned no hidden rows to draft from".into(),
                                });
                                let read = hidden.and_then(|hidden| {
                                    host.maybe_inject_speculative_repair_fault("draft_prefill")?;
                                    let n = step.ids.len();
                                    head_reads(host, session, model, step, n, 0, hidden, &wrap_tensor)
                                });
                                match read {
                                    Err(err) if goes_on_undrafted(is_auto_draft, &err) => {
                                        undrafted = Some(err.to_string());
                                        Ok(())
                                    }
                                    read => read,
                                }
                            },
                        )?;
                        if let Some(why) = undrafted {
                            tracing::warn!("this answer isn't drafted: {why}");
                            if !is_auto_draft {
                                host.push_warning(undrafted_warning(self.draft));
                            }
                            drafting = false;
                            active_draft_k = 0;
                            auto_controller = None;
                            self.session.state.head = None;
                        }
                        next_logits = read.logits;
                        if end == room && end < full_n {
                            // Saved before the rest is read, whose rows go behind these. These are the prompt's own, and right
                            // whatever fails after them.
                            publish_prefix(host, self.session, model, config_digest)?;
                        }
                    }
                    let next_logits = next_logits.ok_or_else(|| AuthorError::InvalidOp {
                        op: "Request::generate".into(),
                        detail: "prefill produced no logits".into(),
                    })?;
                    let prefill_us = prefill_t0.elapsed().as_micros() as u64;
                    if host.should_capture_prefill_logits() {
                        host.record_prefill_logits(next_logits.clone());
                    }

                    let prompt_count = self.prompt.len() as u32;

                    let stream_acc = StreamAccumulator::new(
                        host.active_stream_item(),
                        self.prompt.generation_prefix(),
                        self.opts.stop.as_slice().to_vec(),
                        matches!(self.opts.stream, Stream::Parts),
                    );
                    let stream_acc = StreamAccumulator {
                        calls: self.prompt.calls.clone().map(|calls| CallReader::new(calls, matches!(self.rules, Some(Rules::Calls(_, Some(_)))), call_tokens(&tok).is_some())),
                        ..stream_acc
                    };
                    // About half of the tokens there is room for are kept for ending the thought and the answer.
                    let room = max_ctx
                        .map_or(usize::MAX, |limit| limit.saturating_sub(self.prompt.len()))
                        .min(self.opts.max_tokens as usize);
                    let thinking_limit =
                        self.opts.thinking_limit.map(|limit| (limit as usize).min(room / 2).max(1));
                    let use_speculative =
                        !has_filter && (active_draft_k > 0 || has_diagnostic_rounds);
                    let mode = if use_speculative {
                        DecodeModeState::Speculative {
                            prefill_logits: Some(next_logits),
                            pending_anchor: None,
                            round_idx: 0,
                            draft_k: active_draft_k,
                            auto_controller,
                        }
                    } else {
                        DecodeModeState::Lockstep {
                            next_logits: Some(next_logits),
                            pending_fast_tok: None,
                            read_on: false,
                            use_device_argmax: use_argmax,
                            step_idx: 0,
                        }
                    };
                    let st = ActiveDecodeState {
                        tok,
                        config_digest,
                        eos_ids,
                        prompt_count,
                        max_ctx,
                        cached_len,
                        prefill_tokens,
                        prefill_us,
                        gen_t0,
                        ttft_us: None,
                        first_visible_text_us: None,
                        decode_us: 0,
                        decode_steps: 0,
                        generated_tokens: Vec::new(),
                        drafted_total: 0,
                        accepted_total: 0,
                        stream_acc,
                        held: Held::new(self.rules),
                        thinking_limit,
                        forced: VecDeque::new(),
                        no_memory: None,
                        mode,
                    };
                    if self.opts.max_tokens == 0 {
                        let out = Self::finalize_state(
                            host,
                            self.session,
                            model,
                            self.rules,
                            st,
                            StopReason::MaxTokens,
                            out_events,
                        )?;
                        return Ok(Some(out));
                    }
                    self.phase = GeneratePhase::Decoding(Box::new(st));
                    Ok(None)
                    };
                    match run_init_tx() {
                        Ok(res) => {
                            self.session.diagnostic_draft_rounds = previous.diagnostic_draft_rounds;
                            Ok(res)
                        }
                        Err(err) => {
                            // Not even one state of it had room. Whoever can shorten it hears how long one fits.
                            let prompt = self.prompt.len();
                            let outgrown = !tried_drafting && err.outgrew_memory();
                            let fits = outgrown.then(|| room_of(host, self.session, model, prompt, &wrap_tensor).ok()).flatten().flatten();
                            let err = match fits.filter(|&fits| fits < prompt) {
                                Some(limit) => {
                                    tracing::warn!("a conversation of {prompt} tokens, where {limit} fit, has no room: {err}");
                                    AuthorError::ContextLengthExceeded { prompt, limit, on_card: true }
                                }
                                None => err,
                            };
                            previous.recorded_buckets = std::mem::take(&mut self.session.recorded_buckets);
                            *self.session = previous;
                            Err(err)
                        }
                    }
                })();

                match init_res {
                    Ok(Some(done)) => Some(Ok(done)),
                    Ok(None) => None,
                    // A draft head also needs every prompt row the target read. The session is as it
                    // was, so the prompt can be read again with the memory of an undrafted answer.
                    Err(e) if tried_drafting && e.lacks_room_on_card() => {
                        tracing::warn!("this answer isn't drafted: {e}");
                        self.draft = DraftPolicy::Off;
                        self.phase = undrafted;
                        None
                    }
                    Err(e) => Some(Err(e)),
                }
            }

            GeneratePhase::Decoding(mut st) => {
                let model = self.model;
                let max_tok = self.opts.max_tokens as usize;
                let mut switch_to_lockstep = false;
                let thought_left = st.thought_left();
                if thought_left == 0 && st.forced.is_empty() && st.at_a_place_to_cut() {
                    let cut = match model.chat_dialect {
                        Some(d) => (d.thinking_cutoff)(self.prompt.generation_prefix()),
                        None => match self.prompt.generation_prefix() {
                            "<think>" => "</think>".to_owned(),
                            _ => DEFAULT_THOUGHT_CUT.to_owned(),
                        },
                    };
                    st.forced = st.tok.encode_with_special_parsing(&cut, true).into();
                }
                let forced = st.forced.front().copied();
                // A round says one token more than it drafts, and none past the limit.
                let draft_room =
                    if forced.is_some() { 0 } else { thought_left.saturating_sub(1) };

                let step_res: AuthorResult<Option<StopReason>> = match &mut st.mode {
                    DecodeModeState::Lockstep {
                        next_logits,
                        pending_fast_tok,
                        read_on,
                        use_device_argmax,
                        step_idx,
                    } => (|| {
                        if host.is_cancelled() {
                            return Ok(Some(StopReason::Cancelled));
                        }
                        // If a prior token was committed, run its single-token forward pass NOW
                        // (ONLY when the consumer advances past the previous delta!).
                        if std::mem::take(read_on) {
                            let decode_t0 = Instant::now();
                            let want = Step {
                                logits: true,
                                argmax: *use_device_argmax,
                                ..Step::default()
                            };
                            let end = self.session.history.len();
                            match read_text(
                                host,
                                self.session,
                                model,
                                end,
                                want,
                                &wrap_tensor,
                                |_, _, _, _| Ok(()),
                            ) {
                                Ok(out) => {
                                    *pending_fast_tok = out.argmax.map(|best| best[0]);
                                    *next_logits = out.logits;
                                }
                                Err(e)
                                    if is_kv_capacity_err(&e)
                                        && !st.generated_tokens.is_empty() =>
                                {
                                    st.no_memory = Some(e);
                                    return Ok(Some(StopReason::Capacity {
                                        resource: "kv_cache".into(),
                                        retryable: true,
                                    }));
                                }
                                Err(e) => return Err(e),
                            }
                            st.decode_us =
                                st.decode_us.saturating_add(decode_t0.elapsed().as_micros() as u64);
                            st.decode_steps = st.decode_steps.saturating_add(1);
                            self.session.pending_token = None;
                        }

                        if host.is_cancelled() {
                            return Ok(Some(StopReason::Cancelled));
                        }

                        let picked = pending_fast_tok.take();
                        let next_tok = if let Some(t) = forced.or(picked) {
                            *next_logits = None;
                            t
                        } else {
                            let mut logits =
                                next_logits.take().ok_or_else(|| AuthorError::InvalidOp {
                                    op: "Request::generate".into(),
                                    detail: "missing logits for lockstep decode step".into(),
                                })?;
                            select_next_token(
                                host,
                                &mut logits,
                                self.session.history.ids(),
                                st.prompt_count as usize,
                                self.opts,
                                &mut st.held,
                                &st.tok,
                                &st.stream_acc,
                                self.session.rng_branch,
                                u64::from(*step_idx),
                            )?
                        };

                        if self.opts.stop_tokens.as_slice().contains(&next_tok) {
                            return Ok(Some(StopReason::StopToken(next_tok)));
                        }
                        if st.eos_ids.contains(&next_tok) {
                            return Ok(Some(StopReason::Eos));
                        }
                        // Final commit-or-cancel decision BEFORE visible publication (Codex P4.3):
                        // if cancelled during mask/selection, discard uncommitted token cleanly.
                        if host.is_cancelled() {
                            return Ok(Some(StopReason::Cancelled));
                        }

                        // Run fallible filter commit BEFORE mutating history or emitting deltas!
                        host.on_token_committed(next_tok)?;
                        st.forced.pop_front();
                        st.generated_tokens.push(next_tok);
                        self.session.history.push_generated_id(next_tok, TokenKind::Text);
                        self.session.pending_token = Some(next_tok);
                        if st.ttft_us.is_none() {
                            st.ttft_us = Some(st.gen_t0.elapsed().as_micros() as u64);
                        }

                        let matched_stop = st.stream_acc.push_token(next_tok, &st.tok, Some(host));
                        st.stream_acc.drain_new_events(out_events);
                        if st.first_visible_text_us.is_none()
                            && !st.stream_acc.visible_text.is_empty()
                        {
                            st.first_visible_text_us =
                                Some(st.gen_t0.elapsed().as_micros() as u64);
                        }
                        if let Some(matched) = matched_stop {
                            return Ok(Some(StopReason::StopString(matched)));
                        }
                        // If cancellation fired INSIDE the visible callback AFTER publication,
                        // preserve the just-delivered token and stop cleanly now!
                        if host.is_cancelled() {
                            return Ok(Some(StopReason::Cancelled));
                        }
                        *step_idx += 1;
                        if *step_idx >= self.opts.max_tokens {
                            return Ok(Some(StopReason::MaxTokens));
                        }
                        if let Some(limit) = st.max_ctx
                            && self.session.history.len() >= limit
                        {
                            return Ok(Some(StopReason::Capacity {
                                resource: format!("context_length:{limit}"),
                                retryable: false,
                            }));
                        }
                        *read_on = true;
                        Ok(None)
                    })(),

                    DecodeModeState::Speculative {
                        prefill_logits,
                        pending_anchor,
                        round_idx,
                        draft_k,
                        auto_controller,
                    } => (|| {
                        // Step A: commit initial prediction `a` from prefill (`H == C + 1`, `a`
                        // pending) and immediately yield its delta before verify round 0!
                        if let Some(mut logits) = prefill_logits.take() {
                            if host.is_cancelled() {
                                return Ok(Some(StopReason::Cancelled));
                            }
                            let first_tok = select_next_token(
                                host,
                                &mut logits,
                                self.session.history.ids(),
                                st.prompt_count as usize,
                                self.opts,
                                &mut st.held,
                                &st.tok,
                                &st.stream_acc,
                                self.session.rng_branch,
                                0,
                            )?;
                            if self.opts.stop_tokens.as_slice().contains(&first_tok) {
                                return Ok(Some(StopReason::StopToken(first_tok)));
                            }
                            if st.eos_ids.contains(&first_tok) {
                                return Ok(Some(StopReason::Eos));
                            }
                            // Final commit-or-cancel decision before publishing first anchor!
                            if host.is_cancelled() {
                                return Ok(Some(StopReason::Cancelled));
                            }
                            host.on_token_committed(first_tok)?;
                            st.generated_tokens.push(first_tok);
                            self.session
                                .history
                                .push_generated_id(first_tok, TokenKind::Text);
                            self.session.pending_token = Some(first_tok);
                            st.ttft_us = Some(st.gen_t0.elapsed().as_micros() as u64);
                            let matched_stop = st.stream_acc.push_token(first_tok, &st.tok, Some(host));
                            st.stream_acc.drain_new_events(out_events);
                            if st.first_visible_text_us.is_none()
                                && !st.stream_acc.visible_text.is_empty()
                            {
                                st.first_visible_text_us =
                                    Some(st.gen_t0.elapsed().as_micros() as u64);
                            }
                            if let Some(s) = matched_stop {
                                return Ok(Some(StopReason::StopString(s)));
                            }
                            if host.is_cancelled() {
                                return Ok(Some(StopReason::Cancelled));
                            }
                            if st.generated_tokens.len() >= max_tok {
                                return Ok(Some(StopReason::MaxTokens));
                            }
                            if let Some(limit) = st.max_ctx
                                && self.session.history.len() >= limit
                            {
                                return Ok(Some(StopReason::Capacity {
                                    resource: format!("context_length:{limit}"),
                                    retryable: false,
                                }));
                            }
                            *pending_anchor = Some(first_tok);
                            return Ok(None);
                        }

                        // Step B: ONE atomic speculative verify / repair / commit round (`cr-445` /
                        // Codex P4.3 & P4.4).
                        let Some(anchor) = pending_anchor.take() else {
                            return Ok(Some(StopReason::MaxTokens));
                        };
                        if host.is_cancelled() {
                            return Ok(Some(StopReason::Cancelled));
                        }
                        let ctx_rem = st
                            .max_ctx
                            .map_or(usize::MAX, |limit| limit.saturating_sub(self.session.history.len()));
                        if ctx_rem == 0 {
                            return Ok(Some(StopReason::Capacity {
                                resource: format!("context_length:{}", st.max_ctx.unwrap_or(0)),
                                retryable: false,
                            }));
                        }
                        let remaining_budget = max_tok
                            .saturating_sub(st.generated_tokens.len())
                            .min(ctx_rem);
                        if remaining_budget == 0 {
                            return Ok(Some(StopReason::MaxTokens));
                        }
                        let draft_room = draft_room.min(remaining_budget - 1);

                        // 1. Obtain `k` draft proposals (diagnostic forced OR real `ShiftedOwnKv`
                        //    draft starting from exact caught-up `session.draft_consumed`).
                        let round_t0 = Instant::now();
                        let sampling_params = active_sampling_params(self.opts)?;
                        let cur_draft_k = auto_controller
                            .as_ref()
                            .map_or(*draft_k, AutoDraftController::current_k);
                        let mut used_diagnostic_draft = false;
                        let mut first_proposal_logits: Option<Vec<f32>> = None;
                        let mut draft_dists: Vec<SampleDistribution> = Vec::new();
                        let use_argmax = can_use_device_argmax(self.opts, self.rules, host);
                        // The head proposes what it likes; only what the target picks is held.
                        let draft_use_argmax = can_use_device_argmax(self.opts, None, host)
                            && !host.should_capture_draft_proposals();
                        let base_pos = *self
                            .session
                            .history
                            .positions()
                            .last()
                            .unwrap_or(&(self.session.consumed as i32));
                        let mrope_4d = self.session.history.mrope_positions().is_some();
                        let positions =
                            |all: Vec<i32>| if mrope_4d { pack_mrope_1d_slice(&all) } else { all };
                        // The head runs ahead of the target while it proposes: what brings it back
                        // to where both are now, and to just after the last token said.
                        let head_before =
                            self.session.state.head.as_ref().map(|h| (h.state.latest(), h.carry.clone()));
                        let mut head_after_first: Option<State<Tensor<'r>>> = None;
                        let proposals: Vec<u32> = if let Some(rows) =
                            self.session.diagnostic_draft_rounds.pop_front()
                        {
                            used_diagnostic_draft = true;
                            rows.into_iter().take(draft_room).collect()
                        } else if let Some((_, carry)) = &head_before {
                            let k = cur_draft_k.min(draft_room);
                            let proposed = (|| -> AuthorResult<Vec<u32>> {
                            host.maybe_inject_speculative_repair_fault("draft_propose")?;
                            let mut props = Vec::with_capacity(k);
                            let mut cur_carry = carry.clone();
                            let mut cur_tok = anchor;
                            let mut draft_probe_hist = if draft_use_argmax {
                                Vec::new()
                            } else {
                                self.session.history.ids().to_vec()
                            };
                            for j in 0..k {
                                let step = Step {
                                    ids: &[cur_tok],
                                    positions: &positions(vec![base_pos + j as i32]),
                                    mrope_4d,
                                    cursor: self.session.consumed + j,
                                    logits: true,
                                    argmax: draft_use_argmax,
                                    hidden: true,
                                    carry: Some(&cur_carry),
                                    ..Step::default()
                                };
                                let d_out = run_step(host, self.session, model, &step, &wrap_tensor)?;
                                if j == 0 {
                                    head_after_first =
                                        self.session.state.head.as_ref().map(|h| h.state.latest());
                                }
                                let d_tok = if let Some(toks) = d_out.argmax {
                                    toks[0]
                                } else {
                                    let mut d_logits = d_out.logits.unwrap_or_default();
                                    if j == 0 && host.should_capture_draft_proposals() {
                                        first_proposal_logits = Some(d_logits.clone());
                                    }
                                    let t = if let Some((
                                        temperature,
                                        top_k,
                                        top_p,
                                        min_p,
                                        seed,
                                    )) = sampling_params
                                    {
                                        let probs = build_filtered_sample_probs(
                                            host,
                                            &mut d_logits,
                                            &draft_probe_hist,
                                            st.prompt_count as usize,
                                            self.opts,
                                            &mut Held::new(None),
                                            &st.tok,
                                            &st.stream_acc,
                                            temperature,
                                            top_k,
                                            top_p,
                                            min_p,
                                        )?;
                                        let q_j =
                                            SampleDistribution::from_filtered_probs(probs)?;
                                        let step_ord = (st.generated_tokens.len() + j) as u64;
                                        let u_draft = deterministic_u01_domain(
                                            seed,
                                            self.session.rng_branch,
                                            step_ord,
                                            RNG_DOMAIN_DRAFT_SAMPLE,
                                        );
                                        let sampled = q_j.sample_with_u01(u_draft);
                                        draft_dists.push(q_j);
                                        sampled
                                    } else {
                                        select_next_token(
                                            host,
                                            &mut d_logits,
                                            &draft_probe_hist,
                                            st.prompt_count as usize,
                                            self.opts,
                                            &mut Held::new(None),
                                            &st.tok,
                                            &st.stream_acc,
                                            self.session.rng_branch,
                                            (st.generated_tokens.len() + j) as u64,
                                        )?
                                    };
                                    draft_probe_hist.push(t);
                                    t
                                };
                                props.push(d_tok);
                                cur_tok = d_tok;
                                let Some(next) = d_out.hidden else { break };
                                cur_carry = next;
                            }
                            Ok(props)
                            })();
                            match proposed {
                                Ok(proposed) => proposed,
                                Err(err) if goes_on_undrafted(auto_controller.is_some(), &err) => {
                                    tracing::warn!("the rest of this answer isn't drafted: {err}");
                                    if auto_controller.is_none() {
                                        host.push_warning(undrafted_warning(self.draft));
                                    }
                                    switch_to_lockstep = true;
                                    self.session.state.head = None;
                                    draft_dists.clear();
                                    Vec::new()
                                }
                                Err(err) => {
                                    self.session.head_back_to(head_before);
                                    return Err(err);
                                }
                            }
                        } else {
                            Vec::new()
                        };

                        host.record_draft_proposal(*round_idx, &proposals, first_proposal_logits);

                        let k = proposals.len();
                        st.drafted_total = st.drafted_total.saturating_add(k as u32);

                        // 2. The target reads them all at once. Any error in verify, masking,
                        //    selection, rollback, or draft repair takes the whole round back, so
                        //    ZERO partial state or callbacks escape!
                        let pre_c = self.session.consumed;
                        let mut verify_ids = Vec::with_capacity(1 + k);
                        verify_ids.push(anchor);
                        verify_ids.extend_from_slice(&proposals);
                        let verify_pos = positions((0..=k).map(|j| base_pos + j as i32).collect());
                        let out_rows: Vec<i32> = (0..=k as i32).collect();
                        let verify = Step {
                            ids: &verify_ids,
                            positions: &verify_pos,
                            mrope_4d,
                            cursor: pre_c,
                            out_rows: &out_rows,
                            logits: true,
                            argmax: use_argmax,
                            hidden: self.session.state.head.is_some(),
                            round_cost: self.session.state.head.as_ref().map(|_| self.round_cost),
                            undo: true,
                            ..Step::default()
                        };
                        let mut undo: Option<Undo<'r>> = None;
                        let mut held = st.held.clone();

                        let round_tx: AuthorResult<(
                            Vec<u32>,
                            usize,
                            Option<u32>,
                            Option<StopReason>,
                        )> = (|| {
                            let verify_out =
                                run_step(host, self.session, model, &verify, &wrap_tensor)?;
                            undo = verify_out.undo;
                            host.maybe_inject_speculative_repair_fault("target_verify_oom")?;

                            let verify_argmax = verify_out.argmax;
                            let all_logits = if verify_argmax.is_some() {
                                Vec::new()
                            } else {
                                verify_out.logits.ok_or_else(|| AuthorError::InvalidOp {
                                    op: "Request::generate(speculative)".into(),
                                    detail: "verify forward produced no logits".into(),
                                })?
                            };
                            let vocab = if verify_argmax.is_some() {
                                0
                            } else {
                                all_logits.len() / (1 + k)
                            };

                            // 3. Pure decision pass on scratch state: ZERO mutations to
                            //    `session.history`, ZERO `host.on_token_committed`, and ZERO
                            //    `host.emit_text_delta` until ALL fallible repairs succeed (`P4.3`)!
                            let mut probe_history_ids = if verify_argmax.is_some() {
                                Vec::new()
                            } else {
                                self.session.history.ids().to_vec()
                            };
                            let mut probe_stream = st.stream_acc.clone();
                            let mut tentative_accepted: Vec<u32> = Vec::with_capacity(k);
                            let mut matched = 0usize;
                            let mut correction_or_bonus: Option<u32> = None;
                            let mut terminated_on_match: Option<StopReason> = None;

                            for j in 0..k {
                                let outcome = if let Some(ref toks) = verify_argmax {
                                    let target_tok = toks[j];
                                    if target_tok == proposals[j] {
                                        SpeculativeAcceptOutcome::Accept(target_tok)
                                    } else {
                                        SpeculativeAcceptOutcome::Reject {
                                            correction: target_tok,
                                        }
                                    }
                                } else if let (
                                    Some((temperature, top_k, top_p, min_p, seed)),
                                    Some(q_j),
                                ) = (sampling_params, draft_dists.get(j))
                                {
                                    let mut row_logits =
                                        all_logits[j * vocab..(j + 1) * vocab].to_vec();
                                    let probs = build_filtered_sample_probs(
                                        host,
                                        &mut row_logits,
                                        &probe_history_ids,
                                        st.prompt_count as usize,
                                        self.opts,
                                        &mut held,
                                        &st.tok,
                                        &probe_stream,
                                        temperature,
                                        top_k,
                                        top_p,
                                        min_p,
                                    )?;
                                    let p_j = SampleDistribution::from_filtered_probs(probs)?;
                                    let step_ord =
                                        (st.generated_tokens.len() + tentative_accepted.len())
                                            as u64;
                                    let u_acc = deterministic_u01_domain(
                                        seed,
                                        self.session.rng_branch,
                                        step_ord,
                                        RNG_DOMAIN_SPEC_ACCEPT,
                                    );
                                    let u_res = deterministic_u01_domain(
                                        seed,
                                        self.session.rng_branch,
                                        step_ord,
                                        RNG_DOMAIN_SPEC_RESIDUAL,
                                    );
                                    speculative_verify_sampled_step(
                                        proposals[j],
                                        q_j,
                                        &p_j,
                                        u_acc,
                                        u_res,
                                    )
                                } else {
                                    let mut row_logits =
                                        all_logits[j * vocab..(j + 1) * vocab].to_vec();
                                    let target_tok = select_next_token(
                                        host,
                                        &mut row_logits,
                                        &probe_history_ids,
                                        st.prompt_count as usize,
                                        self.opts,
                                        &mut held,
                                        &st.tok,
                                        &probe_stream,
                                        self.session.rng_branch,
                                        (st.generated_tokens.len() + tentative_accepted.len()) as u64,
                                    )?;
                                    if target_tok == proposals[j] {
                                        SpeculativeAcceptOutcome::Accept(target_tok)
                                    } else {
                                        SpeculativeAcceptOutcome::Reject {
                                            correction: target_tok,
                                        }
                                    }
                                };
                                match outcome {
                                    SpeculativeAcceptOutcome::Accept(target_tok) => {
                                        if self.opts.stop_tokens.as_slice().contains(&target_tok) {
                                            terminated_on_match =
                                                Some(StopReason::StopToken(target_tok));
                                            break;
                                        }
                                        if st.eos_ids.contains(&target_tok) {
                                            terminated_on_match = Some(StopReason::Eos);
                                            break;
                                        }
                                        matched += 1;
                                        tentative_accepted.push(target_tok);
                                        if verify_argmax.is_none() {
                                            probe_history_ids.push(target_tok);
                                        }
                                        if let Some(s) = probe_stream.push_token(target_tok, &st.tok, None)
                                        {
                                            terminated_on_match = Some(StopReason::StopString(s));
                                            break;
                                        }
                                        if st.generated_tokens.len() + tentative_accepted.len()
                                            >= max_tok
                                        {
                                            terminated_on_match = Some(StopReason::MaxTokens);
                                            break;
                                        }
                                    }
                                    SpeculativeAcceptOutcome::Reject { correction } => {
                                        correction_or_bonus = Some(correction);
                                        break;
                                    }
                                }
                            }

                            if terminated_on_match.is_none() && matched == k {
                                let bonus_tok = if let Some(t) = forced {
                                    t
                                } else if let Some(ref toks) = verify_argmax {
                                    toks[k]
                                } else {
                                    let mut bonus_logits =
                                        all_logits[k * vocab..(k + 1) * vocab].to_vec();
                                    select_next_token(
                                        host,
                                        &mut bonus_logits,
                                        &probe_history_ids,
                                        st.prompt_count as usize,
                                        self.opts,
                                        &mut held,
                                        &st.tok,
                                        &probe_stream,
                                        self.session.rng_branch,
                                        (st.generated_tokens.len() + tentative_accepted.len()) as u64,
                                    )?
                                };
                                correction_or_bonus = Some(bonus_tok);
                            }

                            // 4. Execute ALL fallible state repairs BEFORE any publication,
                            //    callback, history mutation, or grammar advance (`P4.3`)!
                            let consumed_in_round = 1 + matched;
                            if consumed_in_round < 1 + k
                                && let Some(undo) = &undo
                            {
                                if self.session.state.target.recurrent() {
                                    host.maybe_inject_speculative_repair_fault(
                                        "recurrent_rollback",
                                    )?;
                                }
                                take_back(
                                    host,
                                    self.session,
                                    model,
                                    &verify,
                                    undo,
                                    consumed_in_round,
                                    &wrap_tensor,
                                )?;
                            }

                            if let (Some(hidden), Some(head)) =
                                (verify_out.hidden, &mut self.session.state.head)
                            {
                                // Its first proposal read the last token said just as the target
                                // did; those after it read rows of its own, not the target's.
                                let read = !used_diagnostic_draft && k > 0;
                                head.state.kept.extend(head_after_first.take().unwrap_or_default().kept);
                                let repaired = host
                                    .maybe_inject_speculative_repair_fault("draft_repair")
                                    .and_then(|()| {
                                        head_reads(
                                            host,
                                            self.session,
                                            model,
                                            &verify,
                                            consumed_in_round,
                                            usize::from(read),
                                            &hidden,
                                            &wrap_tensor,
                                        )
                                    });
                                match repaired {
                                    Err(err) if goes_on_undrafted(auto_controller.is_some(), &err) => {
                                        tracing::warn!("the rest of this answer isn't drafted: {err}");
                                        if auto_controller.is_none() {
                                            host.push_warning(undrafted_warning(self.draft));
                                        }
                                        switch_to_lockstep = true;
                                        self.session.state.head = None;
                                    }
                                    repaired => repaired?,
                                }
                            }
                            Ok((
                                tentative_accepted,
                                consumed_in_round,
                                correction_or_bonus,
                                terminated_on_match,
                            ))
                        })();

                        // Leaves the session as it was before the round, or with no state at all.
                        let give_up = |host: &mut (dyn RequestHost + '_), session: &mut Session<'r>| {
                            if let Some(undo) = &undo
                                && take_back(host, session, model, &verify, undo, 0, &wrap_tensor).is_err()
                            {
                                session.forget_state();
                            }
                            session.head_back_to(head_before);
                        };
                        let (
                            tentative_accepted,
                            consumed_in_round,
                            correction_or_bonus,
                            terminated_on_match,
                        ) = match round_tx {
                            Ok(v) => v,
                            Err(err) => {
                                give_up(host, self.session);
                                // One token needs less memory than several and the draft head.
                                if auto_controller.is_some() && err.is_oom() {
                                    tracing::warn!("the rest of this answer isn't drafted: {err}");
                                    switch_to_lockstep = true;
                                    return Ok(None);
                                }
                                if is_kv_capacity_err(&err) && !st.generated_tokens.is_empty() {
                                    st.no_memory = Some(err);
                                    return Ok(Some(StopReason::Capacity {
                                        resource: "kv_cache".into(),
                                        retryable: true,
                                    }));
                                }
                                return Err(err);
                            }
                        };

                        // Record full end-to-end speculative round time (draft + verify + repair).
                        st.decode_us =
                            st.decode_us.saturating_add(round_t0.elapsed().as_micros() as u64);
                        st.decode_steps =
                            st.decode_steps.saturating_add(consumed_in_round as u64);

                        // Final commit-or-cancel decision RIGHT BEFORE visible publication (Codex P4.3):
                        // if cancelled during verification/mask/repair, discard the entire uncommitted
                        // group and restore prior session cursors/recurrent state!
                        if host.is_cancelled() {
                            give_up(host, self.session);
                            return Ok(Some(StopReason::Cancelled));
                        }

                        // Pre-commit ALL fallible host filter callbacks BEFORE any visible text
                        // publication so a commit failure on token C in A->B->C leaks ZERO deltas!
                        let mut commit_toks: Vec<u32> =
                            Vec::with_capacity(tentative_accepted.len() + 1);
                        commit_toks.extend_from_slice(&tentative_accepted);
                        if terminated_on_match.is_none()
                            && let Some(next_tok) = correction_or_bonus
                            && !self.opts.stop_tokens.as_slice().contains(&next_tok)
                            && !st.eos_ids.contains(&next_tok)
                        {
                            commit_toks.push(next_tok);
                        }
                        for &ct in &commit_toks {
                            if let Err(err) = host.on_token_committed(ct) {
                                give_up(host, self.session);
                                return Err(err);
                            }
                        }

                        // 5. ATOMIC COMMIT & PUBLICATION: all repairs & filter commits succeeded!
                        self.session.consumed = pre_c + consumed_in_round;
                        st.held = held;

                        for &acc_tok in &tentative_accepted {
                            st.accepted_total = st.accepted_total.saturating_add(1);
                            st.generated_tokens.push(acc_tok);
                            self.session
                                .history
                                .push_generated_id(acc_tok, TokenKind::Text);
                            let _ = st.stream_acc.push_token(acc_tok, &st.tok, Some(host));
                            if st.first_visible_text_us.is_none()
                                && !st.stream_acc.visible_text.is_empty()
                            {
                                st.first_visible_text_us =
                                    Some(st.gen_t0.elapsed().as_micros() as u64);
                            }
                        }
                        st.stream_acc.drain_new_events(out_events);

                        if let Some(reason) = terminated_on_match {
                            self.session.pending_token = None;
                            return Ok(Some(reason));
                        }

                        if let Some(next_tok) = correction_or_bonus {
                            if self.opts.stop_tokens.as_slice().contains(&next_tok) {
                                self.session.pending_token = None;
                                return Ok(Some(StopReason::StopToken(next_tok)));
                            }
                            if st.eos_ids.contains(&next_tok) {
                                self.session.pending_token = None;
                                return Ok(Some(StopReason::Eos));
                            }
                            st.forced.pop_front();
                            st.generated_tokens.push(next_tok);
                            self.session
                                .history
                                .push_generated_id(next_tok, TokenKind::Text);
                            self.session.pending_token = Some(next_tok);
                            let matched_stop = st.stream_acc.push_token(next_tok, &st.tok, Some(host));
                            st.stream_acc.drain_new_events(out_events);
                            if st.first_visible_text_us.is_none()
                                && !st.stream_acc.visible_text.is_empty()
                            {
                                st.first_visible_text_us =
                                    Some(st.gen_t0.elapsed().as_micros() as u64);
                            }
                            if let Some(s) = matched_stop {
                                return Ok(Some(StopReason::StopString(s)));
                            }
                            if host.is_cancelled() {
                                return Ok(Some(StopReason::Cancelled));
                            }
                            if st.generated_tokens.len() >= max_tok {
                                return Ok(Some(StopReason::MaxTokens));
                            }
                            if let Some(limit) = st.max_ctx
                                && self.session.history.len() >= limit
                            {
                                return Ok(Some(StopReason::Capacity {
                                    resource: format!("context_length:{limit}"),
                                    retryable: false,
                                }));
                            }
                            if !used_diagnostic_draft
                                && let Some(ctrl) = auto_controller.as_mut()
                            {
                                match auto_draft_cost(host, self.session, self.round_cost) {
                                    Ok(_) if k == 0 => {}
                                    Ok(cost) => ctrl.record_round(tentative_accepted.len(), cost),
                                    Err(_) => ctrl.disable(),
                                }
                                *draft_k = ctrl.current_k();
                            }
                            if auto_controller
                                .as_ref()
                                .is_some_and(|c| c.current_k() == 0)
                            {
                                switch_to_lockstep = true;
                            } else {
                                *pending_anchor = Some(next_tok);
                                *round_idx = round_idx.saturating_add(1);
                            }
                            return Ok(None);
                        }
                        self.session.pending_token = None;
                        Ok(Some(StopReason::MaxTokens))
                    })(),
                };

                match step_res {
                    Ok(Some(stop_reason)) => Some(Self::finalize_state(
                        host,
                        self.session,
                        model,
                        self.rules,
                        *st,
                        stop_reason,
                        out_events,
                    )),
                    Ok(None) => {
                        if switch_to_lockstep {
                            self.session.state.head = None;
                            self.session.copies.clear();
                            st.mode = DecodeModeState::Lockstep {
                                next_logits: None,
                                pending_fast_tok: None,
                                read_on: true,
                                use_device_argmax: can_use_device_argmax(self.opts, self.rules, host),
                                step_idx: st.generated_tokens.len() as u32,
                            };
                        }
                        self.phase = GeneratePhase::Decoding(st);
                        None
                    }
                    Err(e) => Some(Err(e)),
                }
            }
        }
    }
}

#[cfg(test)]
mod kept_state_tests;

#[cfg(test)]
mod video_encoding_tests {
    use super::*;
    use crate::author::media::{ArtifactStore, RationalFps, VideoSpec};
    use crate::author::net::MemoryWeightResolver;
    use crate::exec::graph::TensorDesc;

    #[test]
    fn media_to_info_preserves_video_source_fps_timestamps_and_separate_sample_fps() {
        let mut store = ArtifactStore::new();
        let spec = VideoSpec::mp4(32, 32, RationalFps::new(24_000, 1000));
        let frames: Vec<HostTensor> = (0..25)
            .map(|i| {
                HostTensor::from_raw(
                    TensorDesc::contiguous(vec![32, 32, 3], DType::U8),
                    vec![(i as u8).saturating_mul(10); 32 * 32 * 3],
                )
                .unwrap()
            })
            .collect();
        let video = store.register_video(&spec, frames, None).unwrap();
        let explicit_ts: Vec<f64> = (0..25).map(|i| f64::from(i) / 24.0).collect();
        let media = Media::Video {
            video,
            fps: 2.0,
            frame_times: explicit_ts.clone(),
        };
        let info = media_to_info(&media);
        assert_eq!(info.kind, MediaKind::Video);
        assert_eq!(info.frames, 25);
        assert!((info.fps - 24.0).abs() < 1e-4, "source fps must be 24.0, got {}", info.fps);
        assert_eq!(info.sample_fps, Some(2.0), "target sample_fps must stay separate");
        assert_eq!(info.frame_times, explicit_ts);
    }

    #[test]
    fn video_vision_encoding_isolates_frame_pairs_with_zero_cross_pair_attention() {
        use std::sync::{Arc, Mutex};

        use crate::author::facade::SessionRequestHost;
        use crate::author::ops::Attn;
        use crate::author::pipeline::RequestSpec;
        use crate::author::session::AuthorSession;
        use crate::{Engine, SmArch};

        fn dummy_forward<'g>(
            _o: &Ops<'g>,
            _t: &Toks<'g>,
            _p: &Pos<'g>,
            _kv: &mut Kv<'g>,
        ) -> AuthorResult<LmOut<'g>> {
            Err(AuthorError::Unsupported {
                op: "dummy_forward".into(),
                detail: "not invoked by vision-only isolation test".into(),
            })
        }

        // Mock MediaFn that runs real dense self-attention across ALL patches in one `Patches`
        // invocation (`grid.temporal` pairs). If multiple video pairs were encoded in a single
        // sequence, changing pair 1's pixels would contaminate pair 0's output via attention;
        // with per-pair isolation (`grid.temporal == 1`), pair 0's output is bit-exact invariant
        // to pair 1!
        fn cross_patch_attn_pair<'g>(o: &Ops<'g>, a: &Patches<'g>) -> AuthorResult<MediaRows<'g>> {
            assert_eq!(
                a.grid.temporal, 1,
                "each video frame pair must be encoded independently with grid.temporal == 1"
            );
            // `[2, 3, 16, 16]` -> `[1, 4, 1, 384]` dense self-attention across all patches in call -> `[1, 4]`
            let flat = o.reshape(a.data, [1, 4, 1, 384])?;
            let attn = o.attention(flat, &[(flat, flat)], &Attn::new(1, 1, 384))?;
            let attn_flat = o.reshape(attn, [1536])?;
            let first4 = o.slice(attn_flat, 0, 0, 4)?;
            let row = o.reshape(first4, [1, 4])?;
            Ok(MediaRows {
                primary: row,
                deepstack: Vec::new(),
            })
        }

        fn two_pair_layout(_f: &SlotFacts, _m: &MediaInfo) -> AuthorResult<MediaLayout> {
            let tf = MediaTransform {
                width: 16,
                height: 16,
                mean: [0.0; 3],
                std: [1.0; 3],
                patch_size: 8,
                temporal_patch_size: 2,
                merge_size: 2,
            };
            let pos = MediaPositions {
                dims: [1, 1, 1],
                temporal: vec![0],
                height: vec![0],
                width: vec![0],
            };
            Ok(MediaLayout {
                pieces: vec![
                    MediaPiece::Delimiter(vec![1]),
                    MediaPiece::Span {
                        source: SourceRange {
                            start: 0,
                            end: 13,
                            times: vec![0.0, 0.5],
                        },
                        transform: tf.clone(),
                        positions: pos.clone(),
                        rows: 1,
                    },
                    MediaPiece::Delimiter(vec![2]),
                    MediaPiece::Delimiter(vec![1]),
                    MediaPiece::Span {
                        source: SourceRange {
                            start: 24,
                            end: 25,
                            times: vec![1.0, 1.0],
                        },
                        transform: tf,
                        positions: pos,
                        rows: 1,
                    },
                    MediaPiece::Delimiter(vec![2]),
                ],
            })
        }

        static TEST_LM: Lm = Lm {
            forward: dummy_forward,
            media: Some(MediaModel {
                layout: two_pair_layout,
                encode: cross_patch_attn_pair,
                positions: None,
            }),
            draft: None,
            chat_dialect: None,
        };

        let encode_with_pair1 = |pair1_val: u8| -> Vec<f32> {
            let mut store = ArtifactStore::new();
            let spec = VideoSpec::mp4(16, 16, RationalFps::new(24_000, 1000));
            let mut frames = Vec::with_capacity(25);
            for i in 0..25 {
                let v = if i < 16 { 64u8 } else { pair1_val };
                frames.push(
                    HostTensor::from_raw(
                        TensorDesc::contiguous(vec![16, 16, 3], DType::U8),
                        vec![v; 16 * 16 * 3],
                    )
                    .unwrap(),
                );
            }
            let video = store.register_video(&spec, frames, None).unwrap();
            let media = Media::Video {
                video,
                fps: 2.0,
                frame_times: (0..25).map(|i| f64::from(i) / 24.0).collect(),
            };
            let layout = two_pair_layout(
                &SlotFacts::new("v", serde_json::json!({})),
                &media_to_info(&media),
            )
            .unwrap();
            let span = MediaSpan {
                media_index: 0,
                media,
                start: 0,
                len: 6,
                digest: [0u8; 32],
            };
            let tokens = Tokens::from_parts(
                vec![1, 10, 2, 1, 10, 2],
                vec![span],
                vec![
                    TokenKind::Special,
                    TokenKind::Vision,
                    TokenKind::Special,
                    TokenKind::Special,
                    TokenKind::Vision,
                    TokenKind::Special,
                ],
                vec![0, 1, 2, 3, 4, 5],
                Vec::new(),
                Some("v".to_owned()),
                None,
                None,
                String::new(),
                String::new(),
                0,
            )
            .with_media_mrope(vec![layout], None, 6);

            let engine = Engine::cpu(SmArch::Sm89);
            let spec_req = RequestSpec::new(
                1,
                crate::author::pipeline::OperationId::new("test", "vision_isolation"),
                crate::exec::HardwareBudget {
                    usable_vram_bytes: 1 << 30,
                    vram_cap_bytes: None,
                    pcie_h2d_gbps: 25.0,
                    steps: 1,
                    block_compute_ms_hint: 1.0,
                },
            );
            let mut session = AuthorSession::new(engine, spec_req);
            let resolver = MemoryWeightResolver::new();
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_artifact_store(Arc::new(Mutex::new(store)));
            let encoded = encode_media_spans_on_device(&mut host, "v", &TEST_LM, &tokens, 0, 6)
                .unwrap()
                .expect("expected encoded media");
            let out = host
                .readback_handle(encoded.primary_handle)
                .unwrap()
                .to_f32()
                .unwrap();
            encoded.release_all(&mut host);
            out
        };

        let out_dark = encode_with_pair1(0);
        let out_bright = encode_with_pair1(255);
        // Primary tensor has 3 rows: [zero_pad_row, pair0_row, pair1_row] x 4 cols = 12 floats
        // OR 2 rows [pair0_row, pair1_row] x 4 cols = 8 floats; check pair 0 invariant & pair 1 differs!
        assert_eq!(out_dark.len(), out_bright.len());
        assert_eq!(out_dark.len(), 8, "expected 2 pairs x 4 features");
        assert_eq!(
            &out_dark[0..4],
            &out_bright[0..4],
            "pair 0 vision encoding must be 100% isolated from pair 1 pixels"
        );
        assert_ne!(
            &out_dark[4..8],
            &out_bright[4..8],
            "pair 1 vision encoding must reflect pair 1's own pixels"
        );
    }
}

#[cfg(test)]
mod mtp_auto_tests {
    use super::*;
    use crate::author::facade::{SessionRequestHost, with_request};
    use crate::author::ops::{Attn, Causal};
    use crate::author::pending::block_on;
    use crate::author::pipeline::{OperationId, RequestSpec};
    use crate::author::session::AuthorSession;
    use crate::author::weights::CheckpointWeightStore;
    use crate::exec::HardwareBudget;
    use crate::{Engine, SmArch};

    const VOCAB: usize = 16;
    const HIDDEN: usize = 4;

    fn tiny_tokenizer() -> Tokenizer {
        let mut vocab = vec![
            "<unk>".to_owned(),
            "<|endoftext|>".to_owned(),
            "alpha".to_owned(),
            "beta".to_owned(),
            "gamma".to_owned(),
            "delta".to_owned(),
        ];
        while vocab.len() < VOCAB {
            vocab.push(format!("t{}", vocab.len()));
        }
        let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
        Tokenizer::from_whitespace_vocab(&refs)
    }

    fn tiny_forward<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        tiny_from(o, t.embed(o, "emb", 1.0)?, p, kv)
    }

    fn tiny_off_card<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        tiny_from(o, t.embed_off_card(o, "emb", 1.0)?, p, kv)
    }

    fn tiny_from<'g>(o: &Ops<'g>, e_raw: Value<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        let e_shape = o.shape(e_raw)?;
        let seq_len = match e_shape.as_slice() {
            &[s, HIDDEN] | &[1, s, HIDDEN] => s,
            other => {
                return Err(AuthorError::InvalidShape {
                    op: "tiny_forward".into(),
                    detail: format!("unexpected emb shape {other:?}"),
                });
            }
        };
        let q = o.reshape(e_raw, [1, seq_len, 1, HIDDEN])?;
        let attn_cfg = Attn {
            causal: Causal::BottomRight,
            ..Attn::new(1, 1, HIDDEN)
        };
        let y = kv.attend(o, 0, Cache::Full, q, Some((q, q)), &attn_cfg)?;
        let h = o.reshape(y, [1, seq_len, HIDDEN])?;
        let logits = if p.needs_logits() {
            let sel = o.gather_rows(h, p.outputs(), 1)?;
            Some(o.linear("lm_head", sel, VOCAB)?)
        } else {
            None
        };
        let hidden = Some(if p.all_hidden() || !p.needs_logits() {
            h
        } else {
            o.gather_rows(h, p.outputs(), 1)?
        });
        Ok(LmOut { logits, hidden })
    }

    fn tiny_draft_forward<'g>(
        o: &Ops<'g>,
        t: &Toks<'g>,
        h_prev: Value<'g>,
        p: &Pos<'g>,
        kv: &mut Kv<'g>,
    ) -> AuthorResult<LmOut<'g>> {
        let e_raw = t.embed(o, "emb", 1.0)?;
        let e_shape = o.shape(e_raw)?;
        let seq_len = match e_shape.as_slice() {
            &[s, HIDDEN] | &[1, s, HIDDEN] => s,
            other => {
                return Err(AuthorError::InvalidShape {
                    op: "tiny_draft_forward".into(),
                    detail: format!("unexpected emb shape {other:?}"),
                });
            }
        };
        let e = o.reshape(e_raw, [1, seq_len, HIDDEN])?;
        let hp = o.reshape(h_prev, [1, seq_len, HIDDEN])?;
        let x = o.add(e, hp)?;
        let q = o.reshape(x, [1, seq_len, 1, HIDDEN])?;
        let attn_cfg = Attn {
            causal: Causal::BottomRight,
            ..Attn::new(1, 1, HIDDEN)
        };
        let y = kv.attend(o, 0, Cache::Full, q, Some((q, q)), &attn_cfg)?;
        let h = o.reshape(y, [1, seq_len, HIDDEN])?;
        let logits = if p.needs_logits() {
            let sel = o.gather_rows(h, p.outputs(), 1)?;
            Some(o.linear("draft_head", sel, VOCAB)?)
        } else {
            None
        };
        let hidden = Some(if p.all_hidden() || !p.needs_logits() {
            h
        } else {
            o.gather_rows(h, p.outputs(), 1)?
        });
        Ok(LmOut { logits, hidden })
    }

    static TINY_MTP_LM: Lm = Lm {
        forward: tiny_forward,
        media: None,
        draft: Some(Draft {
            run: tiny_draft_forward,
            mode: DraftMode::ShiftedOwnKv,
            round_cost: |facts| (facts.encoding() == Some(WeightEncoding::F32)).then_some(1.86),
        }),
        chat_dialect: None,
    };

    fn make_weights(lm_head: Vec<f32>, draft_head: Vec<f32>) -> Arc<CheckpointWeightStore> {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut emb = vec![0.0f32; VOCAB * HIDDEN];
        for tok in 0..VOCAB {
            for d in 0..HIDDEN {
                let angle = ((tok * 7 + d * 3 + 1) as f32) * 0.37;
                emb[tok * HIDDEN + d] = 0.5 + 0.4 * angle.sin();
            }
        }
        store.insert_f32("m", "emb.weight", [VOCAB, HIDDEN], &emb).unwrap();
        store
            .insert_f32("m", "lm_head.weight", [VOCAB, HIDDEN], &lm_head)
            .unwrap();
        store
            .insert_f32("m", "draft_head.weight", [VOCAB, HIDDEN], &draft_head)
            .unwrap();
        store
    }

    fn peaked_head(target_tok: usize, strength: f32) -> Vec<f32> {
        let mut w = vec![0.0f32; VOCAB * HIDDEN];
        for d in 0..HIDDEN {
            w[target_tok * HIDDEN + d] = strength;
        }
        w
    }

    fn make_session(
        store: Arc<CheckpointWeightStore>,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    ) -> AuthorSession {
        let engine = Engine::cpu(SmArch::Sm120);
        let budget = HardwareBudget {
            usable_vram_bytes,
            vram_cap_bytes,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let spec = RequestSpec::new(1, OperationId::new("test", "mtp_auto"), budget);
        let mut s = AuthorSession::new(engine, spec);
        s.rebind_weights(store);
        s
    }

    #[test]
    fn rejection_sampling_matches_target_distribution_analytically_and_empirically() {
        let cases: &[(&str, Vec<(u32, f64)>, Vec<(u32, f64)>)] = &[
            (
                "mixed_over_under_and_zero_q",
                vec![(0, 0.50), (1, 0.20), (2, 0.25), (3, 0.05)],
                vec![(0, 0.25), (1, 0.50), (2, 0.25)],
            ),
            (
                "identical_distributions_100pct_accept",
                vec![(0, 0.4), (1, 0.35), (2, 0.25)],
                vec![(0, 0.4), (1, 0.35), (2, 0.25)],
            ),
            (
                "disjoint_supports",
                vec![(4, 0.6), (5, 0.4)],
                vec![(0, 0.7), (1, 0.3)],
            ),
            (
                "draft_has_zero_target_mass_token",
                vec![(1, 0.7), (2, 0.3)],
                vec![(0, 0.4), (1, 0.4), (2, 0.2)],
            ),
        ];

        for (label, p_raw, q_raw) in cases {
            let p = SampleDistribution {
                entries: p_raw.clone(),
            };
            let q = SampleDistribution {
                entries: q_raw.clone(),
            };
            let r = p.residual_against(&q);

            // 1. Exact analytical marginal check: P(out == v) == p(v) for all v in 0..8.
            let mut accept_total = 0.0_f64;
            for &(v, qv) in &q.entries {
                accept_total += qv.min(p.prob(v));
            }
            let reject_total = 1.0 - accept_total;
            for v in 0..8u32 {
                let exact_marginal = q.prob(v).min(p.prob(v)) + reject_total * r.prob(v);
                assert!(
                    (exact_marginal - p.prob(v)).abs() < 1e-12,
                    "{label}: analytical marginal mismatch at tok {v}: got {exact_marginal}, want {}",
                    p.prob(v)
                );
            }

            // 2. Monte Carlo empirical parity across 25,000 deterministic trials.
            let trials = 25_000u64;
            let mut counts = [0u64; 8];
            let mut accepted_n = 0u64;
            for t in 0..trials {
                let u_draft = deterministic_u01_domain(12345, 7, t, RNG_DOMAIN_DRAFT_SAMPLE);
                let u_acc = deterministic_u01_domain(12345, 7, t, RNG_DOMAIN_SPEC_ACCEPT);
                let u_res = deterministic_u01_domain(12345, 7, t, RNG_DOMAIN_SPEC_RESIDUAL);
                let proposal = q.sample_with_u01(u_draft);
                let tok = match speculative_verify_sampled_step(proposal, &q, &p, u_acc, u_res) {
                    SpeculativeAcceptOutcome::Accept(x) => {
                        accepted_n += 1;
                        x
                    }
                    SpeculativeAcceptOutcome::Reject { correction } => correction,
                };
                counts[tok as usize] += 1;
            }
            if *label == "identical_distributions_100pct_accept" {
                assert_eq!(accepted_n, trials, "p == q must accept 100% of proposals");
            }
            if *label == "disjoint_supports" {
                assert_eq!(accepted_n, 0, "disjoint supports must accept 0% of proposals");
            }
            for v in 0..8u32 {
                let emp = (counts[v as usize] as f64) / (trials as f64);
                let expected = p.prob(v);
                if expected == 0.0 {
                    assert_eq!(counts[v as usize], 0, "{label}: zero-mass token {v} was emitted");
                } else {
                    assert!(
                        (emp - expected).abs() < 0.015,
                        "{label}: tok {v} empirical={emp:.4} vs target={expected:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn non_finite_draft_and_target_logits_are_explicitly_refused() {
        let valid_w = peaked_head(5, 4.0);
        for bad_val in [f32::NAN, f32::INFINITY] {
            for corrupt_draft in [true, false] {
                let mut bad_w = valid_w.clone();
                bad_w[0] = bad_val;
                let store = if corrupt_draft {
                    make_weights(valid_w.clone(), bad_w)
                } else {
                    make_weights(bad_w, valid_w.clone())
                };
                let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
                let mut host = SessionRequestHost::new(&mut sess)
                    .with_resolver(store.as_ref())
                    .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                    .unwrap()
                    .with_tokenizer("m", tiny_tokenizer());
                for sampling in [
                    Sampling::Greedy,
                    Sampling::Sample {
                        temperature: 0.7,
                        top_k: 8,
                        top_p: 0.9,
                        min_p: 0.0,
                        seed: 7,
                    },
                ] {
                    let mut run = |draft| with_request(&mut host, |req| {
                        let toks = Tokens::from_ids(&[2, 3]);
                        let mut s = req.session("m");
                        block_on(req.generate(
                            &mut s,
                            &toks,
                            &TINY_MTP_LM,
                            &GenerateOptions {
                                sampling,
                                max_tokens: 4,
                                draft,
                                ..GenerateOptions::default()
                            },
                        ))
                    });
                    // A broken draft head costs only the speed-up; a broken target has no answer.
                    if corrupt_draft {
                        assert_eq!(run(DraftPolicy::Auto).unwrap().tokens, [5; 4]);
                    }
                    let policy = if corrupt_draft { DraftPolicy::Force(2) } else { DraftPolicy::Auto };
                    let err = run(policy).unwrap_err();
                    assert!(
                        matches!(err, AuthorError::InvalidOp { .. }),
                        "bad_val={bad_val} corrupt_draft={corrupt_draft} must fail with InvalidOp, got {err:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn auto_draft_controller_stops_a_few_tokens_behind() {
        let rounds = |cost: f64, shares: &[(usize, usize)]| {
            let mut ctrl = AutoDraftController::new(AUTO_DRAFT_K);
            let mut n = 0;
            for &(accepted, times) in shares {
                for _ in 0..times {
                    if ctrl.current_k() == 0 {
                        return n;
                    }
                    ctrl.record_round(accepted, cost);
                    n += 1;
                }
            }
            n
        };
        let on_card = 1.85;
        assert_eq!(rounds(on_card, &[(0, 200)]), 5, "a useless draft head stops early");
        assert_eq!(rounds(on_card, &[(1, 200)]), 200, "half kept pays");
        assert_eq!(rounds(on_card, &[(2, 20), (0, 20), (1, 100)]), 140, "a hard stretch");
        assert_eq!(rounds(on_card, &[(2, 200), (0, 200)]), 224, "what was gained long ago doesn't count");
        let a_third: Vec<_> = (0..60).flat_map(|_| [(1, 1), (0, 2)]).collect();
        assert_eq!(rounds(1.2, &a_third), 180, "where weights are copied, less has to be kept");
        assert!(rounds(on_card, &a_third) < 12);
    }

    #[test]
    fn a_token_table_off_the_card_gives_the_same_words() {
        static OFF_CARD: Lm = Lm { forward: tiny_off_card, media: None, draft: None, chat_dialect: None };
        static ON_CARD: Lm = Lm { forward: tiny_forward, media: None, draft: None, chat_dialect: None };
        let head: Vec<f32> = (0..VOCAB * HIDDEN).map(|i| ((i * 5 + 2) as f32 * 0.71).cos()).collect();
        let store = make_weights(head.clone(), head);
        let answer = |model: &'static Lm| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                let opts = GenerateOptions { max_tokens: 6, ..GenerateOptions::default() };
                let out = block_on(req.generate(&mut s, &Tokens::from_ids(&[2, 3, 4]), model, &opts)).unwrap();
                let mut graphs = s.recorded_buckets.values().map(|step| &step.graph);
                (out.tokens, graphs.any(|g| g.pinned_weights.iter().any(|w| w.key == "emb.weight")))
            })
        };
        let ((words, on_card), off_card) = (answer(&ON_CARD), answer(&OFF_CARD));
        assert!(on_card && words.len() == 6);
        assert_eq!(off_card, (words, false));
    }

    #[test]
    fn draft_policy_auto_gating_vram_spill_and_force_errors() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let prompt = Tokens::from_ids(&[2, 3, 4]);

        let run_case = |cfg: serde_json::Value,
                        spilled: bool,
                        toks: &Tokens,
                        opts: &GenerateOptions| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &cfg)
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer())
                .with_simulated_kv_host_spill(spilled)
                .with_capture_draft_proposals();
            let res = with_request(&mut host, |req| {
                let mut s = req.session("m");
                block_on(req.generate(&mut s, toks, &TINY_MTP_LM, opts))
            });
            let log: Vec<usize> = host
                .draft_proposals_log()
                .iter()
                .map(|(_, p, _)| p.len())
                .collect();
            (res, log)
        };

        let opts_off = GenerateOptions {
            max_tokens: 6,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let opts_auto = GenerateOptions {
            max_tokens: 6,
            draft: DraftPolicy::Auto,
            ..GenerateOptions::default()
        };
        let cfg_true = serde_json::json!({"has_mtp_draft": true});
        let cfg_false = serde_json::json!({"has_mtp_draft": false});

        let (base, _) = run_case(cfg_true.clone(), false, &prompt, &opts_off);
        let base = base.unwrap();

        // 1. Eligible Auto drafts, and matches baseline bit-exact!
        let (auto_ok, auto_log) =
            run_case(cfg_true.clone(), false, &prompt, &opts_auto);
        let auto_ok = auto_ok.unwrap();
        assert_eq!(auto_ok.tokens, base.tokens);
        assert!(auto_ok.usage.drafted > 0, "eligible Auto must draft tokens");
        assert_eq!(auto_log.first().copied(), Some(AUTO_DRAFT_K));

        // 2. Silently falls back to Off on: has_mtp_draft=false, missing key, host-spilled KV and max_tokens <= 2.
        let fallback_cases: Vec<(&str, serde_json::Value, bool, Tokens, GenerateOptions)> = vec![
            ("has_mtp_draft=false", cfg_false.clone(), false, prompt.clone(), opts_auto.clone()),
            ("has_mtp_draft_absent", serde_json::json!({}), false, prompt.clone(), opts_auto.clone()),
            ("host_spilled_kv", cfg_true.clone(), true, prompt.clone(), opts_auto.clone()),
            (
                "max_tokens_le_2",
                cfg_true.clone(),
                false,
                prompt.clone(),
                GenerateOptions {
                    max_tokens: 2,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ),
        ];
        for (name, cfg, spilled, toks, opts) in fallback_cases {
            let (res, log) = run_case(cfg, spilled, &toks, &opts);
            let out = res.unwrap_or_else(|e| panic!("Auto fallback {name} must not error: {e}"));
            assert_eq!(out.usage.drafted, 0, "Auto fallback {name} must disable drafting");
            assert!(log.is_empty(), "Auto fallback {name} must record 0 draft rounds");
            assert_eq!(out.tokens, base.tokens[..opts.max_tokens as usize]);
        }

        // 3. Explicit Force(2) STILL returns an explicit Unsupported error on has_mtp_draft=false!
        let opts_force = GenerateOptions {
            max_tokens: 4,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let (err_no_mtp, _) = run_case(cfg_false, false, &prompt, &opts_force);
        assert!(matches!(err_no_mtp, Err(AuthorError::Unsupported { .. })));
    }

    #[test]
    fn draft_policy_auto_drafts_from_the_saved_prefix_of_a_chat() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let chat = |draft: DraftPolicy, saved_in_ram: bool| -> Vec<Generated> {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer())
                .with_saved_in_ram(saved_in_ram);
            let opts = GenerateOptions {
                max_tokens: 6,
                draft,
                ..GenerateOptions::default()
            };
            let mut ids = vec![2, 3, 4];
            (0..3)
                .map(|_| {
                    let prompt = Tokens::from_ids(&ids);
                    let out = with_request(&mut host, |req| {
                        let mut s = req.session("m").reusable();
                        block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))
                    })
                    .unwrap();
                    ids.extend(&out.tokens);
                    ids.push(3);
                    out
                })
                .collect()
        };
        for saved_in_ram in [false, true] {
            let chats = [DraftPolicy::Auto, DraftPolicy::Off].map(|draft| chat(draft, saved_in_ram));
            for (turn, (drafted, plain)) in chats[0].iter().zip(&chats[1]).enumerate() {
                assert_eq!(drafted.tokens, plain.tokens, "turn {turn}");
                assert!(drafted.usage.cached >= plain.usage.cached, "turn {turn}");
                assert_eq!(plain.usage.cached > 0, turn > 0, "turn {turn}");
                assert!(drafted.usage.accepted > 0, "turn {turn}, saved in RAM: {saved_in_ram}");
            }
        }
    }

    #[test]
    fn draft_policy_auto_answers_when_drafting_fails() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let prompt = Tokens::from_ids(&[2, 3, 4]);
        let run = |draft: DraftPolicy, fault: Option<&'static str>| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
            if let Some(stage) = fault {
                host = host.with_speculative_repair_fault(stage);
            }
            let opts = GenerateOptions {
                max_tokens: 6,
                draft,
                ..GenerateOptions::default()
            };
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))
            })
        };
        let plain = run(DraftPolicy::Off, None).unwrap();
        for stage in ["draft_prefill", "draft_propose", "draft_repair"] {
            assert_eq!(run(DraftPolicy::Auto, Some(stage)).unwrap().tokens, plain.tokens, "{stage}");
            assert!(run(DraftPolicy::Force(2), Some(stage)).is_err(), "{stage}");
        }
        for stage in ["draft_prefill_oom", "draft_propose_oom", "draft_repair_oom"] {
            assert_eq!(run(DraftPolicy::Force(2), Some(stage)).unwrap().tokens, plain.tokens, "{stage}");
        }
        // Too little memory for several tokens at once is enough for one at a time.
        let stage = "target_verify_oom";
        let auto = run(DraftPolicy::Auto, Some(stage)).unwrap();
        assert_eq!((&auto.tokens, &auto.stop), (&plain.tokens, &plain.stop));
        assert_eq!((auto.usage.drafted, auto.usage.accepted), (AUTO_DRAFT_K as u32, 0));
        let forced = run(DraftPolicy::Force(2), Some(stage)).unwrap();
        assert!(matches!(forced.stop, StopReason::Capacity { .. }), "{:?}", forced.stop);
    }

    /// The state grows with every token, what a step computes only from some length on.
    #[test]
    fn a_conversation_can_be_as_long_as_its_card_has_room_for() {
        let takes = |tokens: usize| {
            let step = 700e6_f64.max(170e6 + 17e3 * tokens as f64);
            let all = 2e9 + 40e3 * tokens as f64 + step;
            (tokens, [20e9 + all, 1e9 + all])
        };
        for (card, points, expected) in [
            (60e9, &[65_536, 131_072][..], 262_144),
            (26e9, &[65_536, 131_072], 65_536),
            (24e9, &[4096, 65_536, 131_072], 26_624),
            // The weights don't fit here whatever its length, so they're streamed.
            (8e9, &[4096, 65_536, 131_072], 83_968),
            (3e9, &[4096, 65_536, 131_072], 4096),
        ] {
            let points: Vec<_> = points.iter().map(|&tokens| takes(tokens)).collect();
            assert_eq!(most_tokens(&points, card as u64, 262_144), expected, "{card}");
        }
        assert_eq!(most_tokens(&[takes(40_960)], 30e9 as u64, 40_960), 40_960);
    }

    /// A conversation longer than fits its card is read all the same, and says what does fit. Once there's no memory for it,
    /// it's refused with that number, and a shorter one with what happened.
    #[test]
    fn a_conversation_longer_than_fits_its_card_is_read() {
        let store = make_weights(peaked_head(5, 4.0), peaked_head(5, 4.0));
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let config = serde_json::json!({"max_position_embeddings": 32_768});
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &config)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_card_bytes(1);
        let opts = GenerateOptions { max_tokens: 1, draft: DraftPolicy::Off, ..GenerateOptions::default() };
        let mut ask = |tokens: usize, no_memory: bool| {
            host.session_mut().backend_mut().inject_oom_above = no_memory.then_some((0, u32::MAX, crate::Memory::Gpu));
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                let prompt = Tokens { turn_boundaries: vec![tokens - 4], ..Tokens::from_ids(&vec![2; tokens]) };
                let said = block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))?;
                assert_eq!(said.tokens.len(), 1);
                req.room(&mut s, &TINY_MTP_LM)
            })
        };
        let (short, long) = (PROMPT_PIECE, PROMPT_PIECE + 404);
        ask(short, false).unwrap();
        assert_eq!(ask(long, false).unwrap(), Some(Room { fits: PROMPT_PIECE, target: PROMPT_PIECE }));
        let refused = ask(long, true).unwrap_err();
        assert!(matches!(refused, AuthorError::ContextLengthExceeded { prompt: 4500, limit: PROMPT_PIECE, on_card: true }), "{refused}");
        let lacked = ask(short, true).unwrap_err();
        assert!(lacked.is_oom(), "{lacked}");
        ask(long, false).unwrap();
    }

    /// A card that can't hold a step of it by its plan, with a draft head or without: refused with what fits. Not what others left too
    /// little for, as that can come back.
    #[test]
    fn a_conversation_without_a_plan_for_its_card_is_refused_with_what_fits() {
        let store = make_weights(peaked_head(5, 4.0), peaked_head(5, 4.0));
        let mut sess = make_session(Arc::clone(&store), 4096, None);
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &serde_json::json!({"max_position_embeddings": 32_768, "has_mtp_draft": true}))
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_speculative_vram_headroom_bytes(Some(4 << 30))
            .with_card_bytes(1);
        for draft in [DraftPolicy::Off, DraftPolicy::Auto] {
            let opts = GenerateOptions { max_tokens: 4, draft, ..GenerateOptions::default() };
            let mut ask = |tokens: usize| {
                with_request(&mut host, |req| {
                    let mut s = req.session("m");
                    block_on(req.generate(&mut s, &Tokens::from_ids(&vec![2; tokens]), &TINY_MTP_LM, &opts))
                })
                .unwrap_err()
            };
            let lacked = ask(PROMPT_PIECE);
            assert!(lacked.outgrew_memory() && !lacked.is_oom(), "{draft:?}: {lacked}");
            let refused = ask(PROMPT_PIECE + 404);
            assert!(matches!(refused, AuthorError::ContextLengthExceeded { prompt: 4500, limit: PROMPT_PIECE, on_card: true }), "{draft:?}: {refused}");
        }
        let others = crate::Error::ForeignMemoryPressure { requested_bytes: 2, available_driver_bytes: 1, cap_remaining_bytes: 2, foreign_used_bytes: 1 };
        assert!(!AuthorError::from(others).outgrew_memory());
    }

    #[test]
    fn an_answer_cut_short_under_a_schema_says_what_ended_it() {
        struct CancelAt(usize, crate::author::CancelToken);
        impl crate::author::facade::LlmLogitFilter for CancelAt {
            fn mask_logits(&mut self, _: &mut [f32]) -> AuthorResult<()> {
                Ok(())
            }
            fn commit_token(&mut self, _: u32) -> AuthorResult<()> {
                self.0 -= 1;
                if self.0 == 0 {
                    self.1.cancel();
                }
                Ok(())
            }
        }
        // It says `[ 1 , 1 , 1` and so on: it never closes the list.
        let mut names = vec!["<unk>", "<|endoftext|>", "[", "1", ",", "]"];
        names.resize(VOCAB, "x");
        let mut says = vec![0.0; VOCAB * HIDDEN];
        for (id, strength) in [(2, 1.0), (3, 2.0), (4, 3.0)] {
            says[id * HIDDEN..][..HIDDEN].fill(strength);
        }
        let store = make_weights(says.clone(), says);
        // Three more tokens fill the room the first step makes, for 256.
        let prompt = Tokens::from_ids(&[2; 253]);
        let run = |fault: Option<&'static str>, limit: usize, cancel_at: usize, opts: GenerateOptions| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"max_position_embeddings": limit}))
                .unwrap()
                .with_tokenizer("m", Tokenizer::from_whitespace_vocab(&names));
            let cancel = CancelAt(cancel_at, host.cancel_token());
            let mut host = host.with_logit_filter(cancel);
            if let Some(stage) = fault {
                host = host.with_speculative_repair_fault(stage);
            }
            let opts = GenerateOptions {
                grammar: Some(Grammar::json_schema(r#"{"type":"array","items":{"type":"integer"}}"#)),
                ..opts
            };
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))
            })
        };
        let most = |max_tokens| GenerateOptions { max_tokens, ..GenerateOptions::default() };
        let never = usize::MAX;

        let no_memory = run(Some("kv_growth_oom"), 4096, never, most(16)).unwrap_err();
        assert!(
            matches!(&no_memory, AuthorError::ResourceExhausted(why) if why.contains("kv_growth_oom")),
            "{no_memory}"
        );
        let longest = run(None, 4096, never, most(16)).unwrap_err().to_string();
        assert!(longest.contains("more `max_tokens` may finish it"), "{longest}");
        // Where the model reads no more, or nobody may ask for more, the number is all there is to say.
        let both = run(None, 260, never, most(7)).unwrap_err().to_string();
        assert!(both.ends_with("it reached its `max_tokens` (7)"), "{both}");
        let of_all = ended_partway(&StopReason::MaxTokens, None, MAX_ANSWER_TOKENS as usize, 40_000, Some(1 << 18));
        assert!(of_all.to_string().ends_with("it reached its `max_tokens` (32768)"), "{of_all}");
        let no_room = run(None, 260, never, most(16)).unwrap_err();
        assert!(
            matches!(no_room, AuthorError::ContextLengthExceeded { prompt: 261, limit: 260, on_card: false }),
            "{no_room}"
        );
        let stop = Bounded::new(vec![",".to_owned()]).unwrap();
        let at_word = run(None, 4096, never, GenerateOptions { stop, ..most(16) }).unwrap_err().to_string();
        assert!(at_word.contains("it stopped at \",\"") && !at_word.contains("max_tokens"), "{at_word}");
        let canceled = run(None, 4096, 3, most(16)).unwrap();
        assert_eq!((canceled.stop, canceled.tokens.len()), (StopReason::Cancelled, 3));
    }

    #[test]
    fn a_thought_ends_at_its_limit_with_room_left_for_the_answer() {
        const SAID: u32 = 5;
        const CLOSE: u32 = 6;
        const CUSTOM_CUT: &str = "\n\nw\n</think>\n\n";
        fn custom_cutoff(prefix: &str) -> String {
            match prefix {
                "<think>" => CUSTOM_CUT.replace("\n</think>\n\n", "</think>"),
                _ => CUSTOM_CUT.to_owned(),
            }
        }
        fn noop_render(_: &Chat<'_>, _: Option<CallForm>, _: &mut PromptBuilder<'_>) -> AuthorResult<()> {
            Ok(())
        }
        fn default_call_form(_: Option<&str>) -> Option<CallForm> {
            Some(CallForm::Json)
        }
        static CUT_MTP_LM: Lm = Lm {
            forward: tiny_forward,
            media: None,
            draft: Some(Draft {
                run: tiny_draft_forward,
                mode: DraftMode::ShiftedOwnKv,
                round_cost: |_| Some(1.86),
            }),
            chat_dialect: Some(ChatDialectSpec {
                render: noop_render,
                thinking_cutoff: custom_cutoff,
                call_form: default_call_form,
            }),
        };
        // Byte level: newlines follow `</think>`. Letters it doesn't know are left out.
        let tok = Tokenizer::from_json_value(&serde_json::json!({
            "added_tokens": [
                {"id": 1, "content": "<|endoftext|>", "special": true},
                {"id": CLOSE, "content": "</think>", "special": false},
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE", "merges": [],
                "vocab": {
                    "Q": 0, "<|endoftext|>": 1, "X": 2, "Y": 3, "Z": 4, "w": SAID,
                    "</think>": CLOSE, "Ċ": 7,
                },
            },
        }))
        .unwrap();
        let cut = tok.encode_with_special_parsing(CUSTOM_CUT, true);
        assert_eq!(cut, [7, 7, SAID, 7, CLOSE, 7, 7]);
        let all = 2 * cut.len() + 24;
        // The answer to a prompt that opens the thought, from a model that only ever says `says`;
        // then the next turn's.
        let ask_twice = |opens: &str, says: u32, context: usize, opts: &GenerateOptions| {
            let head = peaked_head(says as usize, 4.0);
            let store = make_weights(head.clone(), head);
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config(
                    "m",
                    &serde_json::json!({"has_mtp_draft": true, "max_position_embeddings": context}),
                )
                .unwrap()
                .with_tokenizer("m", tok.clone());
            let mut ask = |ids: Vec<u32>| {
                let (kinds, positions) =
                    (vec![TokenKind::Text; ids.len()], (0..ids.len() as i32).collect());
                let prompt = Tokens::from_parts(
                    ids, vec![], kinds, positions, vec![], None, None, None, opens.into(),
                    String::new(), 0,
                );
                with_request(&mut host, |req| {
                    let mut s = req.session("m").reusable();
                    block_on(req.generate(&mut s, &prompt, &CUT_MTP_LM, opts))
                })
            };
            let first = ask(vec![2, 3, 4]).unwrap();
            let next = ask([&[2, 3, 4], &first.tokens[..], &[3]].concat());
            (first, next)
        };
        let run = |says, context, opts: &GenerateOptions| ask_twice("<think>\n", says, context, opts);
        let sampled =
            Sampling::Sample { temperature: 0.7, top_k: 8, top_p: 0.9, min_p: 0.0, seed: 7 };
        for (draft, sampling) in [
            (DraftPolicy::Off, Sampling::Greedy),
            (DraftPolicy::Off, sampled),
            (DraftPolicy::Auto, Sampling::Greedy),
            (DraftPolicy::Auto, sampled),
            (DraftPolicy::Force(3), Sampling::Greedy),
        ] {
            let opts = |limit: usize, max_tokens: usize| GenerateOptions {
                sampling,
                max_tokens: max_tokens as u32,
                thinking_limit: Some(limit as u32),
                draft,
                ..GenerateOptions::default()
            };
            let expected = |thought: usize, all: usize| {
                let mut said = [vec![SAID; thought], cut.clone()].concat();
                said.resize(all, SAID);
                said
            };
            // Wherever in a round of drafts the limit falls.
            for limit in 1..=5 {
                let label = format!("{draft:?} {sampling:?} limit {limit}");
                let (first, next) = run(SAID, 4096, &opts(limit, all));
                assert_eq!(first.tokens, expected(limit, all), "{label}");
                assert_eq!(first.text, "w".repeat(all - limit - cut.len()), "{label}");
                assert_eq!(first.usage.drafted > 0, draft != DraftPolicy::Off, "{label}");
                let cached = next.unwrap().usage.cached as usize;
                assert!(cached >= 3 + all - 1, "{label}: {cached}");
                // A thought that ends by itself is left alone, at the limit too.
                let (first, _) = run(CLOSE, 4096, &opts(limit, 12));
                assert_eq!(first.tokens, [CLOSE; 12], "{label}");
            }
            // Half of the room is the answer's, whether `max_tokens` or the context sets it, and
            // wherever in a round of drafts it runs out.
            for room in all..all + 3 {
                for (context, max_tokens) in [(4096, room), (3 + room, 4096)] {
                    let (first, _) = run(SAID, context, &opts(4096, max_tokens));
                    let label = format!("{draft:?} {sampling:?} {context} {max_tokens}");
                    assert_eq!(first.tokens, expected(room / 2 + 2, room), "{label}");
                }
            }
            // It may finish its line, for an eighth more.
            for (says, thought) in [(SAID, 36), (7, 32)] {
                let (first, _) = run(says, 4096, &opts(32, 80));
                let said = [vec![says; thought], cut.clone()].concat();
                assert_eq!(first.tokens[..said.len()], said, "{draft:?} {sampling:?}");
            }
            // Qwen4 opens a thought with the bare tag, and closes it so.
            let (first, _) = ask_twice("<think>", SAID, 4096, &opts(3, all));
            assert_eq!(first.tokens[..9], [SAID, SAID, SAID, 7, 7, SAID, CLOSE, SAID, SAID]);
        }
    }

    #[test]
    fn a_prefix_restore_that_fails_late_releases_each_tensor_once() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let ask = |sess: &mut AuthorSession, ids: &[u32]| {
            let mut host = SessionRequestHost::new(sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
            let opts = GenerateOptions {
                max_tokens: 6,
                draft: DraftPolicy::Auto,
                ..GenerateOptions::default()
            };
            with_request(&mut host, |req| {
                let mut s = req.session("m").reusable();
                block_on(req.generate(&mut s, &Tokens::from_ids(ids), &TINY_MTP_LM, &opts))
            })
        };
        // Every saved tensor's references and bytes.
        let saved = |sess: &mut AuthorSession| -> Vec<(usize, Vec<u8>)> {
            let mut devs = Vec::new();
            for entry in sess.llm_prefix_cache.entries.clone() {
                LlmPrefixCache::entry_release_ids(entry, &mut devs);
            }
            devs.iter()
                .map(|dev| {
                    sess.retain_tensor(dev).unwrap();
                    (sess.release_tensor(dev).unwrap(), sess.readback_tensor(dev).unwrap())
                })
                .collect()
        };
        let mut ids = vec![2, 3, 4];
        ids.extend(ask(&mut sess, &ids).unwrap().tokens);
        ids.push(3);
        let before = saved(&mut sess);

        // The carry is the last to be retained: a released one fails after all of the K/V.
        let gone = sess.import_tensor(TensorDesc::contiguous([1], DType::F32), &[0; 4]).unwrap();
        sess.release_tensor(&gone).unwrap();
        let swap_carries = |sess: &mut AuthorSession, with: Vec<DeviceTensorId>| -> Vec<DeviceTensorId> {
            let entries = sess.llm_prefix_cache.entries.iter_mut();
            let heads = entries.filter_map(|e| e.state.head.as_mut());
            heads.zip(with).map(|(h, dev)| std::mem::replace(&mut h.carry, dev)).collect()
        };
        let entries = sess.llm_prefix_cache.entries.len();
        let carries = swap_carries(&mut sess, vec![gone; entries]);
        assert!(!carries.is_empty(), "a drafted answer saves its carry");
        ask(&mut sess, &ids).unwrap_err();
        swap_carries(&mut sess, carries);

        assert!(saved(&mut sess) == before, "the entry is as it was");
        let again = ask(&mut sess, &ids).unwrap();
        assert!(again.usage.cached > 0 && again.usage.accepted > 0, "{:?}", again.usage);
    }

    #[test]
    fn draft_policy_auto_adaptive_backoff_sampled_accept_and_force_stays_fixed() {
        let prompt = Tokens::from_ids(&[2, 3, 4]);
        let cfg = serde_json::json!({"has_mtp_draft": true});

        // 1. 0%-acceptance draft head: Auto stops drafting and transitions cleanly to lockstep!
        let store_bad = make_weights(peaked_head(5, 5.0), peaked_head(9, 5.0));
        let mut sess_bad = make_session(Arc::clone(&store_bad), 4 << 30, None);
        let mut host_bad = SessionRequestHost::new(&mut sess_bad)
            .with_resolver(store_bad.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_capture_draft_proposals();
        let (off_out, auto_bad_out) = with_request(&mut host_bad, |req| {
            let mut s0 = req.session("m");
            let off = block_on(req.generate(
                &mut s0,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 24,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut s1 = req.session("m");
            let auto = block_on(req.generate(
                &mut s1,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 24,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((off, auto))
        })
        .unwrap();
        assert_eq!(auto_bad_out.tokens, off_out.tokens);
        let bad_ks: Vec<usize> = host_bad
            .draft_proposals_log()
            .iter()
            .map(|(_, p, _)| p.len())
            .collect();
        assert_eq!(
            bad_ks,
            vec![AUTO_DRAFT_K; 5],
            "0% acceptance Auto must stop a few tokens behind, then run lockstep (got {bad_ks:?})"
        );
        assert_eq!(auto_bad_out.usage.accepted, 0);

        // Explicit Force(3) on the SAME 0%-acceptance draft head stays strictly fixed at k = 3!
        host_bad.clear_draft_proposals_log();
        let force_bad_out = with_request(&mut host_bad, |req| {
            let mut s = req.session("m");
            block_on(req.generate(
                &mut s,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 24,
                    draft: DraftPolicy::Force(3),
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(force_bad_out.tokens, off_out.tokens);
        let force_ks: Vec<usize> = host_bad
            .draft_proposals_log()
            .iter()
            .map(|(_, p, _)| p.len())
            .collect();
        assert!(
            force_ks.len() >= 8 && force_ks.iter().take(8).all(|&k| k == 3),
            "Force(3) must never adapt k down (got {force_ks:?})"
        );

        // 2. 100%-acceptance draft head: greedy Auto keeps drafting, AND sampled Auto
        //    (temperature = 0.8) achieves 100% rejection-sampling acceptance when p == q!
        //    Keep special/EOS rows (0, 1) strongly negative so sampling stays over tokens 2..16.
        let mut flat_head = vec![0.1f32; VOCAB * HIDDEN];
        for tok in 0..2 {
            for d in 0..HIDDEN {
                flat_head[tok * HIDDEN + d] = -50.0;
            }
        }
        let store_good = make_weights(flat_head.clone(), flat_head);
        let mut sess_good = make_session(Arc::clone(&store_good), 4 << 30, None);
        let mut host_good = SessionRequestHost::new(&mut sess_good)
            .with_resolver(store_good.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_capture_draft_proposals();
        let sampled_out = with_request(&mut host_good, |req| {
            let mut s = req.session("m");
            block_on(req.generate(
                &mut s,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    sampling: Sampling::Sample {
                        temperature: 0.8,
                        top_k: 0,
                        top_p: 0.95,
                        min_p: 0.0,
                        seed: 42,
                    },
                    max_tokens: 13,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(sampled_out.tokens.len(), 13);
        assert!(sampled_out.usage.drafted >= 8);
        assert_eq!(
            sampled_out.usage.accepted, sampled_out.usage.drafted,
            "lossless rejection sampling with identical p == q must accept 100% even at temp=0.8"
        );
        let good_ks: Vec<usize> = host_good
            .draft_proposals_log()
            .iter()
            .map(|(_, p, _)| p.len())
            .collect();
        assert!(
            good_ks.len() >= 3 && good_ks.iter().all(|&k| k == AUTO_DRAFT_K),
            "high acceptance Auto must keep drafting (got {good_ks:?})"
        );
    }

    #[test]
    fn multi_turn_mixed_auto_on_off_on_and_large_prefix_preservation() {
        let mut lm_head = vec![-10.0f32; VOCAB * HIDDEN];
        for tok in 2..VOCAB {
            for d in 0..HIDDEN {
                lm_head[tok * HIDDEN + d] = (((tok * 5 + d * 11) % 13) as f32) * 0.2;
            }
        }
        let store = make_weights(lm_head.clone(), lm_head);
        let cfg = serde_json::json!({"has_mtp_draft": true});
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer());

        let (t1, t2, t3, t3_oracle, t1_dc, t2_dc, t3_dc, t3_c) = with_request(&mut host, |req| {
            let mut s = req.session("m");
            let p1 = Tokens::from_ids(&[2, 3, 4]);
            let t1 = block_on(req.generate(
                &mut s,
                &p1,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 5,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            let t1_dc = s.draft_consumed();

            // Turn 2: undrafted, on extending conversation.
            let mut p2 = p1.clone();
            p2.extend(&Tokens::from_ids(&t1.tokens))?;
            p2.extend(&Tokens::from_ids(&[5, 6]))?;
            let t2 = block_on(req.generate(
                &mut s,
                &p2,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 4,
                    grammar: Some(Grammar::Tokens(vec![7, 8])),
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let t2_dc = s.draft_consumed();

            // Turn 3: back to Auto ON on extending conversation -> must catch up cleanly & match oracle!
            let mut p3 = p2.clone();
            p3.extend(&Tokens::from_ids(&t2.tokens))?;
            p3.extend(&Tokens::from_ids(&[9, 10]))?;
            let t3 = block_on(req.generate(
                &mut s,
                &p3,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 6,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            let t3_dc = s.draft_consumed();
            let t3_c = s.consumed();

            let mut fresh = req.session("m");
            let t3_oracle = block_on(req.generate(
                &mut fresh,
                &p3,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 6,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((t1, t2, t3, t3_oracle, t1_dc, t2_dc, t3_dc, t3_c))
        })
        .unwrap();

        assert!(t1.usage.drafted > 0, "Turn 1 Auto must be active");
        assert!(t1_dc > 0);
        assert_eq!(t2.usage.drafted, 0, "Turn 2 is undrafted");
        assert_eq!(t2_dc, 0, "Turn 2 non-MTP turn must clear stale draft_consumed");
        assert!(t3.usage.drafted > 0, "Turn 3 short-prefix Auto must re-enable MTP");
        assert_eq!(t3_dc, t3_c, "Turn 3 draft_consumed must stay aligned with consumed");
        assert_eq!(t3.tokens, t3_oracle.tokens, "Turn 3 must match fresh oracle bit-exact");

        // Large-prefix preservation (> 512 tokens): Turn 1 Off (520 tokens) -> Turn 2 Auto
        // preserves the 520-token KV cache hit and stays safely Lockstep instead of re-prefilling!
        let (big_t2, big_oracle) = with_request(&mut host, |req| {
            let mut s = req.session("m");
            let long_ids: Vec<u32> = (0..520).map(|i| 2 + (i % 12) as u32).collect();
            let p_long = Tokens::from_ids(&long_ids);
            let _ = block_on(req.generate(
                &mut s,
                &p_long,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 1,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut p_ext = p_long.clone();
            p_ext.extend(&Tokens::from_ids(&[3, 4]))?;
            let t2 = block_on(req.generate(
                &mut s,
                &p_ext,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 4,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut fresh = req.session("m");
            let oracle = block_on(req.generate(
                &mut fresh,
                &p_ext,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 4,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((t2, oracle))
        })
        .unwrap();
        assert_eq!(big_t2.usage.cached, 520, "Auto must preserve >512-token target KV cache");
        assert_eq!(big_t2.usage.drafted, 0);
        assert_eq!(big_t2.tokens, big_oracle.tokens);
    }
}

#[cfg(test)]
mod template_dialect_tests {
    use super::*;
    use crate::author::tool_calls::Function;

    fn dummy_forward<'g>(_o: &Ops<'g>, _t: &Toks<'g>, _p: &Pos<'g>, _kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        Err(AuthorError::Unsupported { op: "dummy".into(), detail: "template test".into() })
    }

    static DUMMY_LM: Lm = Lm { forward: dummy_forward, media: None, draft: None, chat_dialect: None };

    fn test_tokenizer() -> Tokenizer {
        Tokenizer::from_whitespace_vocab(&[
            "<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "system", "user", "assistant", "guide", "hello", "reply", "followup",
        ])
    }

    #[test]
    fn generic_chatml_fallback_renders_clean_turns_and_hashes_dialect_and_positions_in_semantic_id() {
        let tok = test_tokenizer();
        let u1 = [UserPart::Text("hello")];
        let a1 = [Part::Text("reply".to_owned())];
        let u2 = [UserPart::Text("followup")];
        let turns = [Turn::System("guide"), Turn::User(&u1), Turn::Assistant(&a1), Turn::User(&u2)];
        let chat = Chat { turns: &turns, generation_prompt: true, reasoning: Reasoning::Off, tools: None };
        let rendered = render_chat_template("llm", &DUMMY_LM, &tok, None, &chat).unwrap();
        assert_eq!(
            rendered.effective_prompt(),
            "<|im_start|>system\nguide<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\nreply<|im_end|>\n\
             <|im_start|>user\nfollowup<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        assert_eq!(rendered.generation_prefix(), "");

        // StreamAccumulator sees a closed compact think prefix so it will not open a thinking block.
        let acc = StreamAccumulator::new(0, "<think></think>", Vec::new(), false);
        assert!(!acc.in_thinking && !acc.allow_thinking_open);

        fn alt_render(_: &Chat<'_>, _: Option<CallForm>, out: &mut PromptBuilder<'_>) -> AuthorResult<()> {
            out.text("custom");
            Ok(())
        }
        fn alt_cut(_: &str) -> String {
            "</think>".into()
        }
        fn alt_call(_: Option<&str>) -> Option<CallForm> {
            None
        }
        fn dummy_layout(_: &SlotFacts, _: &MediaInfo) -> AuthorResult<MediaLayout> {
            Ok(MediaLayout { pieces: Vec::new() })
        }
        fn dummy_encode<'g>(_: &Ops<'g>, _: &Patches<'g>) -> AuthorResult<MediaRows<'g>> {
            Err(AuthorError::Unsupported { op: "dummy".into(), detail: "test".into() })
        }
        fn dummy_pos(_: PatchGrid, _: u32) -> AuthorResult<Vec<i32>> {
            Ok(Vec::new())
        }

        let with_dialect = Lm {
            chat_dialect: Some(ChatDialectSpec {
                render: alt_render,
                thinking_cutoff: alt_cut,
                call_form: alt_call,
            }),
            ..DUMMY_LM
        };
        assert_ne!(DUMMY_LM.semantic_id(), with_dialect.semantic_id());
        assert_ne!(DUMMY_LM, with_dialect);

        let with_media_none = Lm {
            media: Some(MediaModel { layout: dummy_layout, encode: dummy_encode, positions: None }),
            ..DUMMY_LM
        };
        let with_media_pos = Lm {
            media: Some(MediaModel { layout: dummy_layout, encode: dummy_encode, positions: Some(dummy_pos) }),
            ..DUMMY_LM
        };
        assert_ne!(with_media_none.semantic_id(), with_media_pos.semantic_id());
        assert_ne!(with_media_none, with_media_pos);
    }

    /// Whatever a schema lets through right after a thought, the answer can still go on from.
    #[test]
    fn a_schema_holds_an_answer_as_it_is_kept_after_a_thought() {
        let words = ["<think>", "</think>", "\n", "\n\n", " ", "  ", "\n {", "\n  {", "\n\n{", "  {", "{", "}"];
        let tok = Tokenizer::from_whitespace_vocab(&words);
        let schema = JsonSchema::parse(r#"{"type": "object"}"#).unwrap();
        let rules = Rules::Schema(&schema);
        let kept = |stream: &StreamAccumulator| {
            let mut logits = vec![1.0; words.len()];
            Held::new(Some(rules)).mask(&tok, &mut logits, stream, 0).unwrap();
            words.into_iter().enumerate().filter(|(id, _)| logits[*id].is_finite()).map(|(_, word)| word).collect::<Vec<_>>()
        };
        // A stop string that begins with a newline has the stream hold newlines back.
        for stops in [vec![], vec!["\n\nUser:".to_owned()]] {
            let mut stream = StreamAccumulator::new(0, "<think>\n", stops, false);
            stream.push_bytes(b"a thought</think>", None);
            for before in ["", "\n", "\n\n"] {
                let mut stream = stream.clone();
                stream.push_bytes(before.as_bytes(), None);
                let first = kept(&stream);
                assert!(["\n {", "\n\n{", "{"].iter().all(|word| first.contains(word)), "{before:?}: {first:?}");
                assert!(!first.contains(&"\n  {") && !first.contains(&"  {"), "{before:?}: {first:?}");
                for word in first {
                    let mut stream = stream.clone();
                    stream.push_bytes(word.as_bytes(), None);
                    assert!(!kept(&stream).is_empty());
                }
            }
        }
    }

    #[test]
    fn a_call_is_told_by_its_tokens_wherever_they_come() {
        let call = "\n{\"name\": \"f\"}\n";
        let words = ["<unk>", "</think>", CALL, CALL_END, "\n", "<tool", "_call>", call, "</tool", "Well.", "<tool_call>?"];
        let tok = Tokenizer::from_whitespace_vocab(&words);
        let function = Function { name: "f".into(), description: String::new(), parameters: serde_json::Value::Null, strict: Some(false) };
        let tools = Tools { functions: vec![function], choice: ToolChoice::Auto, allowed: Vec::new(), parallel: true };
        // A stop string that begins with a newline has the stream hold newlines back.
        for stops in [vec![], vec!["\n\nUser:".to_owned()]] {
            let made = |ids: &[u32]| {
                let mut stream = StreamAccumulator::new(0, "<think>\n", stops.clone(), false);
                stream.calls = Some(CallReader::new(Arc::new(Calls::new(&tools, CallForm::Json).unwrap()), false, call_tokens(&tok).is_some()));
                ids.iter().for_each(|&id| assert_eq!(stream.push_token(id, &tok, None), None));
                (0..words.len()).for_each(|_| assert_eq!(stream.push_bytes(b"", None), None));
                stream.parts.iter().filter(|part| matches!(part, Part::ToolCall { .. })).count()
            };
            assert_eq!(made(&[2, 7, 3, 1, 4, 4, 2, 7, 3]), 1, "one in the thought is none");
            assert_eq!(made(&[1, 9, 4, 2, 7, 3, 4, 2, 7, 3]), 2);
            assert_eq!(made(&[1, 9, 5, 6, 7, 8, 6]), 0, "spelled by other tokens");
            assert_eq!(made(&[1, 10, 5, 6, 4, 2, 7, 3]), 1);
        }
        // A thought the model began itself, after a new line, and one that ends within a character.
        for thought in [&[&b"\n"[..], b"<think>", b"a", b"</think>"][..], &[b"<think>", b"a\xc3", b"</think>"], &[b"<think>", b"\xc3\xff\xc3", b"</think>", b"\n\n"]] {
            let mut stream = StreamAccumulator::new(0, "", Vec::new(), false);
            stream.calls = Some(CallReader::new(Arc::new(Calls::new(&tools, CallForm::Json).unwrap()), false, true));
            thought.iter().for_each(|bytes| assert_eq!(stream.push_bytes(bytes, None), None));
            [2, 7, 3].iter().for_each(|&id| assert_eq!(stream.push_token(id, &tok, None), None));
            assert_eq!(stream.parts.iter().filter(|part| matches!(part, Part::ToolCall { .. })).count(), 1, "{thought:?}");
        }
    }

    #[test]
    fn a_held_answer_goes_on_only_with_whole_characters() {
        let e = "é".as_bytes();
        assert!(spells(&[], b"a") && spells(&[], &e[..1]) && spells(&e[..1], &e[1..]) && spells(&e[..1], &[e[1], b'"']));
        assert!(!spells(&[], &e[1..]) && !spells(&[], &[b'a', e[1]]) && !spells(&e[..1], b"\""));
    }

    #[test]
    fn the_likeliest_word_that_fits_is_found_wherever_it_ranks() {
        let schema = JsonSchema::parse(r#"{"type": "integer"}"#).unwrap();
        let rules = Rules::Schema(&schema);
        for (ranks, most, expected) in
            [(&[10, 12][..], 1, &[10][..]), (&[70, 90], 1, &[70]), (&[1500], 1, &[1500]), (&[3, 500, 1500], 3, &[3, 500]), (&[3, 1500], 0, &[3])]
        {
            let words: Vec<String> = (0..2000).map(|i| if ranks.contains(&i) { "7".into() } else { format!("w{i}") }).collect();
            let tok = Tokenizer::from_whitespace_vocab(&words.iter().map(String::as_str).collect::<Vec<_>>());
            let mut logits: Vec<f32> = (0..2000).map(|i| -(i as f32)).collect();
            let stream = StreamAccumulator::new(0, "", Vec::new(), false);
            Held::new(Some(rules)).mask(&tok, &mut logits, &stream, most).unwrap();
            let kept: Vec<usize> = (0..2000).filter(|&i| logits[i].is_finite()).collect();
            assert_eq!(kept, expected, "{ranks:?} {most}");
        }
    }

    /// Qwen3 begins its thought itself, in one token or in several.
    #[test]
    fn a_thought_spelled_in_pieces_is_no_part_of_the_answer() {
        let words = ["<unk>", "</s>", CALL, CALL_END, "<th", "ink>", "So.", "</think>", "\n\n", "It's", " clear."];
        let tok = Tokenizer::from_whitespace_vocab(&words);
        let function = Function { name: "f".into(), description: String::new(), parameters: serde_json::json!({"type": "object"}), strict: None };
        let tools = Tools { functions: vec![function], choice: ToolChoice::Auto, allowed: Vec::new(), parallel: true };
        let calls = Calls::new(&tools, CallForm::Json).unwrap();
        let mut stream = StreamAccumulator::new(0, "", Vec::new(), false);
        let mut held = Held::new(Some(Rules::Calls(&calls, None)));
        for id in 4..words.len() {
            let mut logits = vec![0.0; words.len()];
            held.mask(&tok, &mut logits, &stream, 0).unwrap();
            assert!(logits[id].is_finite(), "{:?}", words[id]);
            stream.push_token(id as u32, &tok, None);
        }
        assert_eq!(stream.visible_text, "It's clear.");
    }

    /// Each has a token of its own, which is a tag only there; words that look like one are spelled with others.
    #[test]
    fn a_calls_tags_may_come_only_where_it_begins_and_ends() {
        let tok = Tokenizer::from_whitespace_vocab(&["<unk>", "</s>", CALL, CALL_END, "a", "\n", "<"]);
        let parameters = serde_json::json!({"type": "object", "properties": {"s": {"type": "string"}}});
        // After `written`, whose tags are their tokens, and `spelled`, which other tokens wrote.
        let after = |thought: &str, choice, form, answer: Option<&serde_json::Value>, written: &str, spelled: &str| {
            let function = Function { name: "f".into(), description: String::new(), parameters: parameters.clone(), strict: None };
            let tools = Tools { functions: vec![function], choice, allowed: Vec::new(), parallel: true };
            let mut stream = StreamAccumulator::new(0, "<think>\n", Vec::new(), false);
            let calls = Arc::new(Calls::new(&tools, form).unwrap());
            stream.calls = Some(CallReader::new(calls.clone(), answer.is_some(), true));
            stream.push_bytes(thought.as_bytes(), None);
            let mut rest = written;
            while let Some((at, tag)) = [CALL, CALL_END].into_iter().filter_map(|tag| Some((rest.find(tag)?, tag))).min() {
                stream.push_bytes(rest[..at].as_bytes(), None);
                stream.push_token(tok.token_to_id(tag).unwrap(), &tok, None);
                rest = &rest[at + tag.len()..];
            }
            stream.push_bytes(rest.as_bytes(), None);
            stream.push_bytes(spelled.as_bytes(), None);
            let mut logits = vec![0.0; tok.vocab_size()];
            let answer = answer.map(|answer| JsonSchema::parse(&answer.to_string()).unwrap());
            Held::new(Some(Rules::Calls(&calls, answer.as_ref()))).mask(&tok, &mut logits, &stream, 0).unwrap();
            [CALL, CALL_END, "a"].map(|tag| logits[tok.token_to_id(tag).unwrap() as usize].is_finite())
        };
        let (nowhere, begins, ends) = ([false; 2], [true, false], [false, true]);
        let page = format!("\n</parameter>\n</function>\n{CALL_END}");
        for (spelled, expected) in [(page.clone(), [false, false, true]), (format!("{page}a\n</parameter>\n</function>\n"), [false, true, true])] {
            assert_eq!(after("So</think>", ToolChoice::Auto, CallForm::XmlCompact, None, &format!("{CALL}\n<function=f>\n<parameter=s>\na"), &spelled), expected);
        }
        for (form, value, whole) in [
            (CallForm::Json, "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"s\": \"a", "\"}}\n"),
            (CallForm::XmlCompact, "<tool_call>\n<function=f>\n<parameter=s>\na", "\n</parameter>\n</function>\n"),
        ] {
            for (choice, answer, written, expected) in [
                (ToolChoice::Auto, None, "a", begins),
                (ToolChoice::None, None, "a", nowhere),
                (ToolChoice::Required, None, "", begins),
                (ToolChoice::Auto, None, value, nowhere),
                (ToolChoice::Auto, None, &format!("{value}{whole}"), ends),
                (ToolChoice::Auto, None, &format!("{value}{whole}{CALL_END}"), begins),
                (ToolChoice::Auto, Some(&parameters), "", begins),
                (ToolChoice::Auto, Some(&parameters), "{\"s\": \"a", nowhere),
            ] {
                // The thought ended by itself, or at its limit.
                for thought in ["So.\n</think>\n\n", &format!("So{DEFAULT_THOUGHT_CUT}"), "So</think>"] {
                    let [opens, closes, _] = after(thought, choice, form, answer, written, "");
                    assert_eq!([opens, closes], expected, "{form:?} {choice:?} {thought:?} {written:?}");
                }
            }
        }
    }

    #[test]
    fn repeat_penalty_covers_conversation_past_64_while_presence_and_frequency_cover_reply_only() {
        // Token 0 appears at pos 0, followed by 100 filler tokens (distance 100 > 64).
        let mut history = Vec::with_capacity(103);
        history.push(0u32);
        history.extend(std::iter::repeat_n(2u32, 100));
        let prompt_len = history.len();

        // Neutral penalties leave logits untouched.
        let mut neutral = [10.0_f32, 8.5, -2.0];
        apply_penalties(&mut neutral, &history, prompt_len, &Penalties::default());
        assert_eq!(neutral, [10.0, 8.5, -2.0]);

        // Presence & frequency ignore prompt-only occurrences (before any reply token is written).
        let mut reply_only = [10.0_f32, 8.5, -2.0];
        let pf = Penalties { presence: 3.0, frequency: 2.0, ..Penalties::default() };
        apply_penalties(&mut reply_only, &history, prompt_len, &pf);
        assert_eq!(reply_only, [10.0, 8.5, -2.0]);

        // Repeat penalty covers the entire conversation past 64 tokens (positive divided, negative multiplied).
        let mut rep = [10.0_f32, 8.5, -2.0];
        let rp = Penalties { repeat: 1.5, ..Penalties::default() };
        apply_penalties(&mut rep, &history, prompt_len, &rp);
        assert!((rep[0] - 10.0 / 1.5).abs() < 1e-5 && rep[0] < rep[1]);
        assert_eq!(rep[1], 8.5);
        assert!((rep[2] - (-3.0)).abs() < 1e-5);

        // Once the reply itself repeats token 0 twice, presence + frequency penalize only token 0.
        history.extend([0u32, 0u32]);
        let mut after_reply = [10.0_f32, 8.5, -2.0];
        apply_penalties(&mut after_reply, &history, prompt_len, &pf);
        assert!((after_reply[0] - 3.0).abs() < 1e-5 && after_reply[0] < after_reply[1]);
        assert_eq!(after_reply[1], 8.5);
        assert_eq!(after_reply[2], -2.0, "prompt-only filler token must stay unpenalized");
    }

    #[test]
    fn multi_token_stop_holdback_and_mid_answer_literal_think_preserve_clean_stream() {
        // Multi-token stop string "END" split across "E", "N", "D" must hold back partial prefixes
        // with zero TextDelta or visible_text leakage.
        let tok = Tokenizer::from_whitespace_vocab(&[
            "<unk>", "alpha", "E", "N", "D", "Here", "tag:", "<think>", "hello", "</think>",
        ]);
        let mut acc = StreamAccumulator::new(0, "", vec!["END".to_owned()], true);
        let mut out_events = VecDeque::new();
        assert_eq!(acc.push_token(1, &tok, None), None);
        acc.drain_new_events(&mut out_events);
        assert_eq!(out_events.len(), 1);
        assert_eq!(acc.push_token(2, &tok, None), None);
        acc.drain_new_events(&mut out_events);
        assert_eq!(out_events.len(), 1, "partial prefix 'E' must be held back");
        assert_eq!(acc.push_token(3, &tok, None), None);
        acc.drain_new_events(&mut out_events);
        assert_eq!(out_events.len(), 1, "partial prefix 'EN' must be held back");
        assert_eq!(acc.push_token(4, &tok, None), Some("END".to_owned()));
        acc.drain_new_events(&mut out_events);
        assert!(acc.holdback.is_empty());
        assert_eq!(acc.visible_text, "alpha");
        let joined: String = out_events
            .iter()
            .filter_map(|d| match &d.part {
                Part::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(joined, "alpha");

        // Mid-answer literal `<think>` (both after visible text and under closed Reasoning::Off
        // prefix) stays verbatim Part::Text and never opens Part::Thinking.
        for gen_prefix in ["", "<think>\n\n</think>\n\n"] {
            let mut acc = StreamAccumulator::new(0, gen_prefix, Vec::new(), true);
            for id in [5u32, 6, 7, 8, 9] {
                assert_eq!(acc.push_token(id, &tok, None), None);
            }
            assert!(acc.holdback.is_empty());
            assert!(
                acc.visible_text.contains("<think>")
                    && acc.visible_text.contains("hello")
                    && acc.visible_text.contains("</think>"),
                "gen_prefix={gen_prefix:?}: got {:?}",
                acc.visible_text
            );
            assert!(
                acc.parts.iter().all(|p| !matches!(p, Part::Thinking(_))),
                "gen_prefix={gen_prefix:?}: literal mid-answer <think> must stay Part::Text, got {:?}",
                acc.parts
            );
        }
    }
}
