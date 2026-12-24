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

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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
use crate::author::media::{Artifact, Audio, Bounded, Image, Video};
use crate::author::needs::SlotConfig;
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::{Approx, Attn, Causal, Ops, SegKind, Seq, SeqLayout};
use crate::author::pending::Pending;
use crate::author::session::ReusableResultKey;
use crate::author::text::{
    Encoded, ImageSpan, LayerPack, Overflow, Tap, Template, TextEncode, TextMeta, TokenKind,
};
use crate::exec::graph::{
    AttentionMask, CanonicalF32, DType, GraphFingerprint, Layout, OpGraph, PrecisionReq,
    TensorDesc, WeightEncoding,
};
use crate::exec::tensor_store::DeviceTensorId;
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::tokenizer::Tokenizer;
use crate::adapter::{f16_bits_to_f32, f32_to_f16_bits};

/// Mixed host/device/direct-VA graph input passed to `RequestHost::run_graph_fast_host_outputs`.
#[allow(dead_code)]
pub(crate) enum FastGraphInput<'a> {
    Host(&'a [u8]),
    Device(u64),
    DeviceDirect(u64),
}

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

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

/// Optional speculative draft head exported on [`Lm`].
#[derive(Clone, Copy)]
pub struct Draft {
    pub run: DraftFn,
    pub mode: DraftMode,
    /// Whether [`DraftPolicy::Auto`] drafts with it: only when a saved prefix holds all of the
    /// head's state, and its answers were compared with undrafted ones on a GPU.
    pub auto: bool,
}

impl std::fmt::Debug for Draft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Draft")
            .field("mode", &self.mode)
            .field("auto", &self.auto)
            .field("run", &(self.run as usize))
            .finish()
    }
}

/// Optional multimodal layout + encoder tower exported on [`Lm`].
#[derive(Clone, Copy)]
pub struct MediaModel {
    pub layout: MediaLayoutFn,
    pub encode: MediaFn,
}

impl std::fmt::Debug for MediaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaModel")
            .field("layout", &(self.layout as usize))
            .field("encode", &(self.encode as usize))
            .finish()
    }
}

/// Linked native language model exported by an LLM crate (`pub const MODEL: Lm = ...`).
///
/// Carries pure math function pointers only — no request, allocator, or backend capability.
#[derive(Clone, Copy)]
pub struct Lm {
    pub forward: ForwardFn,
    pub media: Option<MediaModel>,
    pub draft: Option<Draft>,
}

impl std::fmt::Debug for Lm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lm")
            .field("forward", &(self.forward as usize))
            .field("media", &self.media)
            .field("draft", &self.draft)
            .finish()
    }
}

impl PartialEq for Lm {
    fn eq(&self, other: &Self) -> bool {
        (self.forward as usize) == (other.forward as usize)
            && self.media.map(|m| (m.layout as usize, m.encode as usize))
                == other.media.map(|m| (m.layout as usize, m.encode as usize))
            && self.draft.map(|d| (d.run as usize, d.mode))
                == other.draft.map(|d| (d.run as usize, d.mode))
    }
}

impl Eq for Lm {}

impl Lm {
    /// Full implementation identity hashing `forward`, `media` (`layout` + `encode`), and `draft`
    /// (`run` + `mode`) so two declarations sharing text forward math with different vision towers
    /// or draft heads never collide (`cr-445` / Codex P2).
    #[inline]
    pub(crate) fn semantic_id(&self) -> usize {
        let mut h = Sha256::new();
        h.update(b"strassen.llm.semantic_id/2:");
        h.update(&(self.forward as usize as u64).to_le_bytes());
        match self.media {
            Some(m) => {
                h.update(&[1]);
                h.update(&(m.layout as usize as u64).to_le_bytes());
                h.update(&(m.encode as usize as u64).to_le_bytes());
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

#[inline]
fn pack_mrope_1tok_bytes(pos: i32) -> [u8; 16] {
    let p = pos.to_le_bytes();
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&p);
    out[4..8].copy_from_slice(&p);
    out[8..12].copy_from_slice(&p);
    out[12..16].copy_from_slice(&p);
    out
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

/// Output of [`Kv::rows`] for strided named row histories (e.g. Qwen4 sparse index pools).
#[derive(Debug, Clone, Copy)]
pub struct KvRows<'g> {
    pub all: Value<'g>,
    pub len: Value<'g>,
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

/// Host-resident n-gram Per-Layer Embedding specification for [`Toks::ple_embed`] (`Qwen4Exp`).
///
/// Row lookups run via random-access host `pread` (`WeightResolver::load_weight_rows_f32`),
/// keeping multi-GB n-gram tables (e.g. Qwen4-35B-A3B's 14.08 GB `Q5_0` table) completely out of
/// GPU VRAM while streaming only `[seq_len, n_heads * embd_dim]` activations (`~4 KB/token`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleEmbedSpec {
    pub table: String,
    pub scale_key: Option<String>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub embd_dim: usize,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub dtype: DType,
}

impl PleEmbedSpec {
    #[inline]
    pub fn num_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    #[inline]
    pub fn concat_dim(&self) -> usize {
        self.num_heads() * self.embd_dim
    }
}

/// Exact 64-bit unsigned prime-multiplier n-gram hash matching upstream `llama.cpp`
/// `qwen4exp.cpp:1465-1492`: current EOS does NOT erase own context, while any earlier EOS
/// or missing predecessor cuts all older slots to `eos_token_id`.
pub fn ple_ngram_hash_exact_u64(
    window: &[u32],
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    layer_multipliers: &[u64],
    head_offsets: &[u64],
    head_vocab_sizes: &[u64],
) -> Vec<usize> {
    let n_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    if n_heads == 0
        || window.is_empty()
        || layer_multipliers.len() < ngram_size
        || head_offsets.len() < n_heads
        || head_vocab_sizes.len() < n_heads
    {
        return vec![0; n_heads];
    }
    let mut ctx = vec![eos_token_id; ngram_size];
    ctx[0] = *window.last().expect("window non-empty");
    let mut cut = false;
    for s in 1..ngram_size {
        if !cut {
            if s >= window.len() {
                cut = true;
            } else {
                let t = window[window.len() - 1 - s];
                if t == eos_token_id {
                    cut = true;
                } else {
                    ctx[s] = t;
                }
            }
        }
        if cut {
            ctx[s] = eos_token_id;
        }
    }
    let mut out = vec![0usize; n_heads];
    for n in 2..=ngram_size {
        let mut mixed = u64::from(ctx[0]).wrapping_mul(layer_multipliers[0]);
        for j in 1..n {
            mixed ^= u64::from(ctx[j]).wrapping_mul(layer_multipliers[j]);
        }
        let base = (n - 2) * heads_per_ngram;
        for g in 0..heads_per_ngram {
            let h_i = base + g;
            let vocab = head_vocab_sizes[h_i].max(1);
            out[h_i] = (mixed % vocab + head_offsets[h_i]) as usize;
        }
    }
    out
}

/// Input operands and geometry for [`Kv::qsa_mask`] (Qwen4Exp QSA sparse lightning indexer).
#[derive(Debug, Clone, Copy)]
pub struct QsaSpec<'g> {
    pub idx_q: Value<'g>,
    pub idx_k_raw: Value<'g>,
    pub pos_ids: Value<'g>,
    pub k_norm_weight: &'g str,
    pub n_idx_heads: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub top_k_blocks: usize,
    pub rope_dim: usize,
    pub rope_interleaved: bool,
    pub rope_theta: f32,
    pub mrope_sections: [i32; 4],
    pub eps: f32,
    pub zero_centered_k_norm: bool,
    pub mask_dtype: DType,
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedPleEmbedSpec {
    pub(crate) name: String,
    pub(crate) spec: PleEmbedSpec,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordedQsaSpec {
    pub(crate) layer: usize,
    pub(crate) idx_dim: usize,
    pub(crate) kpool: usize,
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
}

impl SlotFacts {
    pub(crate) fn new(role: impl Into<String>, config_json: serde_json::Value) -> Self {
        Self {
            role: role.into(),
            config_json,
        }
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
    ple_requests: std::cell::RefCell<Vec<(RecordedPleEmbedSpec, Value<'g>)>>,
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
            ple_requests: std::cell::RefCell::new(Vec::new()),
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
            ple_requests: std::cell::RefCell::new(Vec::new()),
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
        let mut emb = ops.embedding(table, self.ids)?;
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

    /// Host-resident multi-head n-gram Per-Layer Embedding lookup (`[n, num_heads * embd_dim]`).
    ///
    /// Keeps the backing table on host storage (0 B GPU VRAM) and streams only the gathered rows
    /// for the current step as a dynamic graph input.
    pub fn ple_embed(&self, spec: &PleEmbedSpec) -> AuthorResult<Value<'g>> {
        let concat_dim = spec.concat_dim();
        if concat_dim == 0 {
            return Err(AuthorError::InvalidShape {
                op: "Toks::ple_embed".into(),
                detail: "PLE concat_dim must be > 0".into(),
            });
        }
        let mut reqs = self.ple_requests.borrow_mut();
        if let Some((_, v)) = reqs.iter().find(|(s, _)| s.spec == *spec) {
            return Ok(*v);
        }
        let idx = reqs.len();
        let name = format!("ple_emb_{idx}");
        let v = self.recorder.add_input(
            &name,
            TensorDesc::contiguous(vec![self.seq_len, concat_dim], spec.dtype),
        );
        reqs.push((
            RecordedPleEmbedSpec {
                name,
                spec: spec.clone(),
            },
            v,
        ));
        Ok(v)
    }

    /// Optional DeepStack residual tensor targeting layer `i` (Qwen3-VL).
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

    pub(crate) fn ple_requests(&self) -> Vec<RecordedPleEmbedSpec> {
        self.ple_requests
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordedKvLayerSpec {
    pub(crate) layer: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dtype: DType,
    pub(crate) cache: Cache,
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedHistorySpec {
    pub(crate) layer: usize,
    pub(crate) name: &'static str,
    #[allow(dead_code)]
    pub(crate) keep: usize,
    pub(crate) row_shape: Vec<usize>,
    pub(crate) dtype: DType,
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedGdnSpec {
    pub(crate) layer: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) head_dim: usize,
}

/// Recording-scoped transactional KV & recurrent state handle passed into [`ForwardFn`].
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
    /// Owner layer -> `(k_prefix_val, v_prefix_val)` already bound into this recording.
    bound_prefix: BTreeMap<usize, (Value<'g>, Value<'g>, RecordedKvLayerSpec)>,
    /// Shared layer -> target owner layer (for cycle detection).
    shared_links: BTreeMap<usize, usize>,
    /// Ordered list of newly produced `(layer, k_new, v_new, spec)` to persist on commit.
    new_kv_outputs: Vec<(usize, Value<'g>, Value<'g>, RecordedKvLayerSpec)>,
    /// Ordered rolling history state declarations (`kv.history`).
    history_outputs: Vec<(RecordedHistorySpec, Value<'g>)>,
    /// Ordered Gated DeltaNet recurrent state outputs (`kv.delta_net`).
    gdn_outputs: Vec<(RecordedGdnSpec, Value<'g>)>,
    /// Ordered QSA sparse indexer cache specs + optional updated outputs (`kv.qsa_mask`).
    qsa_outputs: Vec<(RecordedQsaSpec, Option<(Value<'g>, Value<'g>)>)>,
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
            bound_prefix: BTreeMap::new(),
            shared_links: BTreeMap::new(),
            new_kv_outputs: Vec::new(),
            history_outputs: Vec::new(),
            gdn_outputs: Vec::new(),
            qsa_outputs: Vec::new(),
            _brand: PhantomData,
        }
    }

    pub(crate) fn new_direct_decode(
        kv_cap: usize,
        prefix_len: Value<'g>,
        valid_q_len: Value<'g>,
        kv_len_i32: Value<'g>,
        scatter_pos: Option<Value<'g>>,
        snapshot_steps: bool,
        recorder: crate::author::net::InputRecorder<'g>,
    ) -> Self {
        Self {
            stateless: false,
            kv_cap,
            prefix_len: Some(prefix_len),
            valid_q_len,
            kv_len_i32: Some(kv_len_i32),
            scatter_pos,
            scatter_into_prefix: true,
            snapshot_steps,
            recorder,
            bound_prefix: BTreeMap::new(),
            shared_links: BTreeMap::new(),
            new_kv_outputs: Vec::new(),
            history_outputs: Vec::new(),
            gdn_outputs: Vec::new(),
            qsa_outputs: Vec::new(),
            _brand: PhantomData,
        }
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
        self.attend_with_dense_threshold(ops, layer, cache, q, kv, p, 0)
    }

    /// Attend `q` over cached prefix + optional new `(k, v)` with an optional additive mask bias
    /// (`p.bias = Some(Bias::Key(mask))`) and dense-causal shortcut threshold `mask_dense_up_to`
    /// (for Qwen4 QSA, `(top_k_blocks + 1) * kpool - 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_with_dense_threshold(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        cache: Cache,
        q: Value<'g>,
        kv: Option<(Value<'g>, Value<'g>)>,
        p: &Attn<'g>,
        mask_dense_up_to: usize,
    ) -> AuthorResult<Value<'g>> {
        let mask_bias = match p.bias {
            None => None,
            Some(crate::author::ops::Bias::Key(v)) => Some(v),
            Some(crate::author::ops::Bias::Segment(_)) => {
                return Err(AuthorError::Unsupported {
                    op: "Kv::attend".into(),
                    detail: "Bias::Segment is not supported in Kv::attend".into(),
                });
            }
        };
        if p.query_rows.is_some() {
            return Err(AuthorError::Unsupported {
                op: "Kv::attend".into(),
                detail: "query_rows subsetting not yet supported in Kv::attend".into(),
            });
        }
        if p.select.is_some() {
            return Err(AuthorError::Unsupported {
                op: "Kv::attend".into(),
                detail: "sparse select indices not yet supported in Kv::attend".into(),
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
                    .bound_prefix
                    .get(&owner)
                    .map(|(kp, vp, _)| (*kp, *vp))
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
                    mask_bias,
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
                        mask_bias,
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
                    let cache_desc = TensorDesc::new(
                        vec![batch, self.kv_cap, kv_heads, head_dim],
                        dtype,
                        Layout::Bshd,
                    );
                    let spec = RecordedKvLayerSpec {
                        layer,
                        kv_heads,
                        head_dim,
                        dtype,
                        cache,
                    };
                    let (k_pre, v_pre) = if let Some(&(kp, vp, _)) = self.bound_prefix.get(&layer) {
                        (kp, vp)
                    } else {
                        let kp = self
                            .recorder
                            .add_input(&format!("kv_k_{layer}"), cache_desc.clone());
                        let vp = self
                            .recorder
                            .add_input(&format!("kv_v_{layer}"), cache_desc);
                        self.bound_prefix.insert(layer, (kp, vp, spec.clone()));
                        (kp, vp)
                    };
                    if !self.scatter_into_prefix {
                        self.new_kv_outputs.push((layer, k, v, spec));
                    }
                    let pl = self.prefix_len.ok_or_else(|| AuthorError::InvalidOp {
                        op: "Kv::attend".into(),
                        detail: "stateful Kv::attend missing prefix_len scalar".into(),
                    })?;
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
                        mask_bias,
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
            let prev_desc = TensorDesc::new(prev_shape.clone(), x_desc.dtype, x_desc.layout);
            let prev_val = self
                .recorder
                .add_input(&format!("hist_{layer}_{name}"), prev_desc);
            let total = keep + x_desc.shape[seq_axis];
            let cat = if self.scatter_into_prefix {
                let snap_val = if self.snapshot_steps {
                    let mut snap_shape = x_desc.shape.clone();
                    snap_shape[seq_axis] = total;
                    let snap_desc = TensorDesc::new(snap_shape, x_desc.dtype, x_desc.layout);
                    Some(
                        self.recorder
                            .add_input(&format!("conv_snap_{layer}_{name}"), snap_desc),
                    )
                } else {
                    None
                };
                ops.concat_update_in0_tail(prev_val, x, seq_axis, snap_val)?
            } else {
                ops.concat(&[prev_val, x], seq_axis)?
            };
            let next_keep = if self.scatter_into_prefix {
                prev_val
            } else {
                ops.slice(cat, seq_axis, total - keep, keep)?
            };
            self.history_outputs.push((
                RecordedHistorySpec {
                    layer,
                    name,
                    keep,
                    row_shape: prev_shape,
                    dtype: x_desc.dtype,
                },
                next_keep,
            ));
            Ok(cat)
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
            let state_in = self
                .recorder
                .add_input(&format!("gdn_state_{layer}"), state_desc);
            let state_snap = if self.scatter_into_prefix && self.snapshot_steps {
                let seq = vd.shape[1];
                let snap_desc = TensorDesc::contiguous(
                    vec![seq + 1, num_v_heads, head_dim, head_dim],
                    DType::F32,
                );
                Some(
                    self.recorder
                        .add_input(&format!("gdn_snap_{layer}"), snap_desc),
                )
            } else {
                None
            };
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
                state_snap,
            )?;
            self.gdn_outputs.push((
                RecordedGdnSpec {
                    layer,
                    num_v_heads,
                    head_dim,
                },
                state_out,
            ));
            Ok(y)
        }
    }

    /// Qwen4Exp QSA sparse lightning-indexer cache update + additive top-k attention mask builder.
    pub fn qsa_mask(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        spec: &QsaSpec<'g>,
    ) -> AuthorResult<Value<'g>> {
        if spec.kpool == 0 || spec.idx_dim == 0 || spec.n_idx_heads == 0 || spec.top_k_blocks == 0
        {
            return Err(AuthorError::InvalidShape {
                op: "Kv::qsa_mask".into(),
                detail: format!(
                    "layer {layer} invalid QSA dims heads={}, idx_dim={}, kpool={}, top_k_blocks={}",
                    spec.n_idx_heads, spec.idx_dim, spec.kpool, spec.top_k_blocks
                ),
            });
        }
        if self.stateless {
            let (mask, _) = ops.qsa_index_mask(
                "qsa_mask",
                spec.idx_q,
                spec.idx_k_raw,
                spec.pos_ids,
                None,
                self.valid_q_len,
                None,
                None,
                None,
                spec.k_norm_weight,
                spec.n_idx_heads,
                spec.idx_dim,
                spec.kpool,
                spec.top_k_blocks,
                spec.rope_dim,
                spec.rope_interleaved,
                spec.rope_theta,
                spec.mrope_sections,
                spec.eps,
                spec.zero_centered_k_norm,
                false,
                spec.mask_dtype,
            )?;
            Ok(mask)
        } else {
            let max_pools = (self.kv_cap / spec.kpool).max(1);
            let kc_in = self.recorder.add_input(
                &format!("qsa_kc_{layer}"),
                TensorDesc::contiguous(vec![self.kv_cap, spec.idx_dim], DType::F32),
            );
            let pk_in = self.recorder.add_input(
                &format!("qsa_pk_{layer}"),
                TensorDesc::contiguous(vec![max_pools, spec.idx_dim], DType::F32),
            );
            let pl = self.prefix_len.ok_or_else(|| AuthorError::InvalidOp {
                op: "Kv::qsa_mask".into(),
                detail: "stateful Kv::qsa_mask missing prefix_len scalar".into(),
            })?;
            let (mask, updated) = ops.qsa_index_mask(
                "qsa_mask",
                spec.idx_q,
                spec.idx_k_raw,
                spec.pos_ids,
                Some(pl),
                self.valid_q_len,
                Some(kc_in),
                Some(pk_in),
                self.scatter_pos,
                spec.k_norm_weight,
                spec.n_idx_heads,
                spec.idx_dim,
                spec.kpool,
                spec.top_k_blocks,
                spec.rope_dim,
                spec.rope_interleaved,
                spec.rope_theta,
                spec.mrope_sections,
                spec.eps,
                spec.zero_centered_k_norm,
                self.scatter_into_prefix,
                spec.mask_dtype,
            )?;
            self.qsa_outputs.push((
                RecordedQsaSpec {
                    layer,
                    idx_dim: spec.idx_dim,
                    kpool: spec.kpool,
                },
                updated,
            ));
            Ok(mask)
        }
    }

    /// Strided named row append returning `[cap, d]` rows and bound valid count (Qwen4 QSA).
    pub fn rows(
        &mut self,
        ops: &Ops<'g>,
        layer: usize,
        name: &'static str,
        x: Value<'g>,
        stride: NonZeroU32,
    ) -> AuthorResult<KvRows<'g>> {
        let _ = (ops.desc(x)?, layer, name, stride);
        Err(AuthorError::Unsupported {
            op: "Kv::rows".into(),
            detail: format!(
                "strided Kv::rows(layer={layer}, name={name:?}, stride={stride}) — use Kv::qsa_mask for Qwen4 QSA"
            ),
        })
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn into_recorded(
        self,
    ) -> (
        Vec<RecordedKvLayerSpec>,
        Vec<(usize, Value<'g>, Value<'g>, RecordedKvLayerSpec)>,
        Vec<(RecordedHistorySpec, Value<'g>)>,
        Vec<(RecordedGdnSpec, Value<'g>)>,
        Vec<(RecordedQsaSpec, Option<(Value<'g>, Value<'g>)>)>,
    ) {
        let prefix_specs = self
            .bound_prefix
            .into_values()
            .map(|(_, _, spec)| spec)
            .collect();
        (
            prefix_specs,
            self.new_kv_outputs,
            self.history_outputs,
            self.gdn_outputs,
            self.qsa_outputs,
        )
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
    pub(crate) fn generation_prefix(&self) -> &str {
        &self.generation_prefix
    }

    #[inline]
    pub(crate) fn effective_prompt(&self) -> &str {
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
    Tool { id: &'a str, content: &'a str },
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
    pub tools: Option<&'a str>,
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
    JsonSchema(String),
    Lark(String),
    Regex(String),
    Tokens(Vec<u32>),
}

/// Speculative drafting policy (`Off` default on raw [`GenerateOptions`]; `Auto` enables adaptive
/// `ShiftedOwnKv` MTP speculation when eligible — text-only, `has_mtp_draft=true`, no grammar or
/// logit filter, ample VRAM headroom, `max_tokens > 2` — with lossless rejection sampling and
/// adaptive `k` backoff; `Force(k)` forces fixed `k` proposals per round for diagnostics).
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

pub(crate) struct KvLayerState<'r> {
    pub(crate) layer: usize,
    pub(crate) k: Tensor<'r>,
    pub(crate) v: Tensor<'r>,
    pub(crate) cap: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dtype: DType,
    pub(crate) cache: Cache,
    pub(crate) k_slot_id: Option<u64>,
    pub(crate) v_slot_id: Option<u64>,
    pub(crate) version: u64,
    pub(crate) state_drop_queue: Arc<Mutex<Vec<u64>>>,
}

impl Drop for KvLayerState<'_> {
    fn drop(&mut self) {
        if let Ok(mut q) = self.state_drop_queue.lock() {
            if let Some(sid) = self.k_slot_id.take() {
                q.push(sid);
            }
            if let Some(sid) = self.v_slot_id.take() {
                q.push(sid);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct LmBucketKey {
    pub(crate) role: String,
    pub(crate) model_ptr: usize,
    pub(crate) config_digest: [u8; 32],
    pub(crate) weights_revision: u64,
    pub(crate) adapter_digest: u64,
    pub(crate) seq_len: usize,
    pub(crate) kv_cap: usize,
    pub(crate) out_len: usize,
    pub(crate) needs_logits: bool,
    pub(crate) all_hidden: bool,
    pub(crate) stateless: bool,
    pub(crate) direct_decode: bool,
    pub(crate) direct_decode_argmax: bool,
    pub(crate) snapshot_steps: bool,
    pub(crate) mrope_4d: bool,
    pub(crate) is_draft: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct QsaLayerState<'r> {
    pub(crate) key_cache: Tensor<'r>,
    pub(crate) pooled_keys: Tensor<'r>,
    pub(crate) cap: usize,
    pub(crate) idx_dim: usize,
    pub(crate) kpool: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedLmGraph {
    pub(crate) graph: OpGraph,
    pub(crate) prefix_specs: Vec<RecordedKvLayerSpec>,
    pub(crate) new_kv_specs: Vec<RecordedKvLayerSpec>,
    pub(crate) history_specs: Vec<RecordedHistorySpec>,
    pub(crate) gdn_specs: Vec<RecordedGdnSpec>,
    pub(crate) qsa_specs: Vec<RecordedQsaSpec>,
    pub(crate) ple_specs: Vec<RecordedPleEmbedSpec>,
    pub(crate) has_logits: bool,
    pub(crate) has_hidden: bool,
    pub(crate) logits_dtype: Option<DType>,
    pub(crate) logits_vocab_len: usize,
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
    pub(crate) kv_layers: Vec<KvLayerState<'r>>,
    pub(crate) conv_histories: BTreeMap<(usize, &'static str), Tensor<'r>>,
    pub(crate) gdn_states: BTreeMap<usize, Tensor<'r>>,
    pub(crate) qsa_states: BTreeMap<usize, QsaLayerState<'r>>,
    pub(crate) spec_conv_snaps: BTreeMap<(usize, &'static str), Tensor<'r>>,
    pub(crate) spec_gdn_snaps: BTreeMap<usize, Tensor<'r>>,
    pub(crate) draft_kv_layers: Vec<KvLayerState<'r>>,
    pub(crate) draft_qsa_states: BTreeMap<usize, QsaLayerState<'r>>,
    pub(crate) draft_consumed: usize,
    pub(crate) last_target_carry: Option<Tensor<'r>>,
    pub(crate) diagnostic_draft_rounds: VecDeque<Vec<u32>>,
    pub(crate) recorded_buckets: HashMap<LmBucketKey, Arc<RecordedLmGraph>>,
    pub(crate) rng_branch: u64,
    pub(crate) state_drop_queue: Arc<Mutex<Vec<u64>>>,
    _brand: Brand<'r>,
}

impl<'r> Session<'r> {
    pub(crate) fn new(
        role: impl Into<String>,
        request_id: u64,
        request_nonce: u64,
        state_drop_queue: Arc<Mutex<Vec<u64>>>,
    ) -> Self {
        let role = role.into();
        Self {
            role,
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
            kv_layers: Vec::new(),
            conv_histories: BTreeMap::new(),
            gdn_states: BTreeMap::new(),
            qsa_states: BTreeMap::new(),
            spec_conv_snaps: BTreeMap::new(),
            spec_gdn_snaps: BTreeMap::new(),
            draft_kv_layers: Vec::new(),
            draft_qsa_states: BTreeMap::new(),
            draft_consumed: 0,
            last_target_carry: None,
            diagnostic_draft_rounds: VecDeque::new(),
            recorded_buckets: HashMap::new(),
            rng_branch: 0,
            state_drop_queue,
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

    /// Number of logical rows materialized into private `ShiftedOwnKv` draft KV state.
    #[inline]
    pub fn draft_consumed(&self) -> usize {
        self.draft_consumed
    }

    // Warm CUDA replay writes recurrent state in place. On launch, copy or
    // output failure we cannot know which layers advanced. Preserve the logical
    // history for retry but expose no local prefix or snapshot until prefill.
    fn invalidate_materialization(&mut self) {
        self.consumed = 0;
        self.pending_token = None;
        self.kv_layers.clear();
        self.conv_histories.clear();
        self.gdn_states.clear();
        self.qsa_states.clear();
        self.spec_conv_snaps.clear();
        self.spec_gdn_snaps.clear();
        self.draft_consumed = 0;
        self.draft_kv_layers.clear();
        self.draft_qsa_states.clear();
        self.last_target_carry = None;
    }

    /// Copy-on-write branch inheriting committed `C`, `H`, and any pending token without copying
    /// device KV buffers (`f0fb08ccc` §4). Writes on either parent or fork automatically detach
    /// aliased KV buffers before mutating so sibling state is never affected.
    pub fn fork(&self) -> AuthorResult<Session<'r>> {
        let mut branch = self.shared_state();
        branch.rng_branch = NEXT_SESSION_BRANCH.fetch_add(1, Ordering::Relaxed);
        branch.recorded_buckets = self.recorded_buckets.clone();
        Ok(branch)
    }

    // Share immutable tensor interests, never writable slots. The first write to a shared
    // layer takes the existing copy-on-write path. No graph clones or RNG branch allocation
    // for internal transaction snapshots.
    fn shared_state(&self) -> Self {
        let forked_layers = self
            .kv_layers
            .iter()
            .map(|l| KvLayerState {
                layer: l.layer,
                k: l.k.clone(),
                v: l.v.clone(),
                cap: l.cap,
                kv_heads: l.kv_heads,
                head_dim: l.head_dim,
                dtype: l.dtype,
                cache: l.cache,
                k_slot_id: None,
                v_slot_id: None,
                version: 0,
                state_drop_queue: Arc::clone(&self.state_drop_queue),
            })
            .collect();
        let forked_draft = self
            .draft_kv_layers
            .iter()
            .map(|l| KvLayerState {
                layer: l.layer,
                k: l.k.clone(),
                v: l.v.clone(),
                cap: l.cap,
                kv_heads: l.kv_heads,
                head_dim: l.head_dim,
                dtype: l.dtype,
                cache: l.cache,
                k_slot_id: None,
                v_slot_id: None,
                version: 0,
                state_drop_queue: Arc::clone(&self.state_drop_queue),
            })
            .collect();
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
            kv_layers: forked_layers,
            conv_histories: self.conv_histories.clone(),
            gdn_states: self.gdn_states.clone(),
            qsa_states: self.qsa_states.clone(),
            spec_conv_snaps: BTreeMap::new(),
            spec_gdn_snaps: BTreeMap::new(),
            draft_kv_layers: forked_draft,
            draft_qsa_states: self.draft_qsa_states.clone(),
            draft_consumed: self.draft_consumed,
            last_target_carry: self.last_target_carry.clone(),
            diagnostic_draft_rounds: VecDeque::new(),
            recorded_buckets: HashMap::new(),
            rng_branch: self.rng_branch,
            state_drop_queue: Arc::clone(&self.state_drop_queue),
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
        let layers = self
            .kv_layers
            .iter()
            .map(|l| (l.layer, l.k.clone(), l.v.clone()))
            .collect();
        Pending::ready(Ok(KvView {
            role: self.role.clone(),
            consumed: self.consumed,
            positions: self.history.positions().to_vec(),
            layers,
        }))
    }

    /// Take an immutable read-only snapshot of the private `ShiftedOwnKv` draft KV layers
    /// (diagnostic/oracle conformance verification; returns empty layers when no draft KV exists).
    pub fn draft_snapshot(&self) -> Pending<'r, KvView<'r>> {
        let layers = self
            .draft_kv_layers
            .iter()
            .map(|l| (l.layer, l.k.clone(), l.v.clone()))
            .collect();
        let pos_len = self.draft_consumed.min(self.history.len());
        Pending::ready(Ok(KvView {
            role: self.role.clone(),
            consumed: self.draft_consumed,
            positions: self.history.positions()[..pos_len].to_vec(),
            layers,
        }))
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
    /// Whether this answer is to be drafted.
    pub(crate) drafts: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RestoredKvLayer {
    pub(crate) layer: usize,
    pub(crate) k_rec: HandleRecord,
    pub(crate) v_rec: HandleRecord,
    pub(crate) cap: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dtype: DType,
    pub(crate) cache: Cache,
}

#[derive(Debug, Clone)]
pub(crate) struct RestoredConvHistory {
    pub(crate) layer: usize,
    pub(crate) name: &'static str,
    pub(crate) rec: HandleRecord,
}

#[derive(Debug, Clone)]
pub(crate) struct RestoredGdnState {
    pub(crate) layer: usize,
    pub(crate) rec: HandleRecord,
}

#[derive(Debug, Clone)]
pub(crate) struct RestoredDraft {
    pub(crate) layers: Vec<RestoredKvLayer>,
    pub(crate) carry: HandleRecord,
}

#[derive(Debug, Clone)]
pub(crate) struct LlmPrefixRestored {
    pub(crate) matched_len: usize,
    pub(crate) layers: Vec<RestoredKvLayer>,
    pub(crate) conv_histories: Vec<RestoredConvHistory>,
    pub(crate) gdn_states: Vec<RestoredGdnState>,
    pub(crate) draft: Option<RestoredDraft>,
}

#[derive(Debug, Clone)]
pub(crate) struct StoreKvLayerInput {
    pub(crate) layer: usize,
    pub(crate) k_handle: u64,
    pub(crate) v_handle: u64,
    pub(crate) cap: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dtype: DType,
    pub(crate) cache: Cache,
}

#[derive(Debug, Clone)]
pub(crate) struct StoreConvHistoryInput {
    pub(crate) layer: usize,
    pub(crate) name: &'static str,
    pub(crate) handle: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct StoreGdnStateInput {
    pub(crate) layer: usize,
    pub(crate) handle: u64,
}

/// The draft head's own K/V, and the target's last hidden row that its next token starts from.
#[derive(Debug, Clone)]
pub(crate) struct StoreDraftInput {
    pub(crate) layers: Vec<StoreKvLayerInput>,
    pub(crate) carry: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct LlmPrefixStoreInput {
    pub(crate) authority_scope: Option<String>,
    pub(crate) role: String,
    pub(crate) model_ptr: usize,
    pub(crate) config_digest: [u8; 32],
    pub(crate) weights_revision: u64,
    pub(crate) adapter_digest: u64,
    pub(crate) template_id: Option<String>,
    pub(crate) consumed: usize,
    pub(crate) next_turn_at: usize,
    pub(crate) is_system: bool,
    pub(crate) tokens: Vec<u32>,
    pub(crate) positions: Vec<i32>,
    pub(crate) mrope_positions: Option<Vec<i32>>,
    pub(crate) kinds: Vec<TokenKind>,
    pub(crate) media_spans: Vec<PrefixMediaSpan>,
    pub(crate) layers: Vec<StoreKvLayerInput>,
    pub(crate) conv_histories: Vec<StoreConvHistoryInput>,
    pub(crate) gdn_states: Vec<StoreGdnStateInput>,
    pub(crate) draft: Option<StoreDraftInput>,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedKvLayer {
    pub(crate) layer: usize,
    pub(crate) k_dev: DeviceTensorId,
    pub(crate) v_dev: DeviceTensorId,
    pub(crate) cap: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dtype: DType,
    pub(crate) cache: Cache,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedConvHistory {
    pub(crate) layer: usize,
    pub(crate) name: &'static str,
    pub(crate) dev: DeviceTensorId,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedGdnState {
    pub(crate) layer: usize,
    pub(crate) dev: DeviceTensorId,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedDraft {
    pub(crate) layers: Vec<CachedKvLayer>,
    pub(crate) carry: DeviceTensorId,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedPrefixHit {
    pub(crate) matched_len: usize,
    pub(crate) layers: Vec<CachedKvLayer>,
    pub(crate) conv_histories: Vec<CachedConvHistory>,
    pub(crate) gdn_states: Vec<CachedGdnState>,
    pub(crate) draft: Option<CachedDraft>,
}

#[derive(Debug, Clone)]
#[cfg_attr(test, derive(Default))]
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
    pub(crate) layers: Vec<CachedKvLayer>,
    pub(crate) conv_histories: Vec<CachedConvHistory>,
    pub(crate) gdn_states: Vec<CachedGdnState>,
    pub(crate) draft: Option<CachedDraft>,
    pub(crate) last_used_seq: u64,
}

/// Bounded LRU prefix cache owned by [`crate::author::AuthorSession`] storing materialized
/// device-resident KV & coupled recurrent prefixes (NEVER logits!).
pub(crate) struct LlmPrefixCache {
    max_entries: usize,
    access_seq: u64,
    entries: Vec<CachedPrefixEntry>,
}

impl CachedPrefixEntry {
    fn is_recurrent(&self) -> bool {
        !self.conv_histories.is_empty() || !self.gdn_states.is_empty()
    }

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
            has_recurrent: self.is_recurrent(),
        }
    }

    fn bytes(&self) -> u64 {
        let drafted = self.draft.iter().flat_map(|d| &d.layers);
        let kv = self.layers.iter().chain(drafted).map(|l| l.k_dev.byte_len() + l.v_dev.byte_len()).sum::<u64>();
        let conv = self.conv_histories.iter().map(|c| c.dev.byte_len()).sum::<u64>();
        let carry = self.draft.as_ref().map_or(0, |d| d.carry.byte_len());
        kv + conv + carry + self.gdn_states.iter().map(|g| g.dev.byte_len()).sum::<u64>()
    }
}

#[test]
fn oversized_prefix_does_not_displace_a_smaller_cached_turn() {
    let mut store = crate::exec::DeviceTensorStore::new();
    let mut cache = LlmPrefixCache::new(2);
    let mut make = |n| {
        let dev = store.insert_cpu_resident(TensorDesc::contiguous([n], DType::F32), vec![0; n * 4]).unwrap();
        CachedPrefixEntry {
            gdn_states: vec![CachedGdnState { layer: 0, dev }],
            ..Default::default()
        }
    };
    let small = make(4);
    let large = make(5);
    let id = large.gdn_states[0].dev.id();
    assert!(cache.insert(small, 16).is_empty());
    let released = cache.insert(large, 16);
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].id(), id);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.entries[0].bytes(), 16);
}

impl LlmPrefixCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            access_seq: 0,
            entries: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn lookup_best(&mut self, query: &LlmPrefixQuery) -> Option<CachedPrefixHit> {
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
            if entry.draft.is_some() && lcp == entry.consumed && lcp > drafted.0 {
                drafted = (lcp, idx);
            }
        }
        if query.drafts
            && drafted.0 > 0
            && best.0 - drafted.0 <= DRAFT_PREFIX_MAX_REREAD_TOKENS
        {
            best = drafted;
        }
        let (best_lcp, idx) = best;
        if best_lcp == 0 {
            return None;
        }
        self.access_seq = self.access_seq.wrapping_add(1);
        self.entries[idx].last_used_seq = self.access_seq;
        Some(CachedPrefixHit {
            matched_len: best_lcp,
            layers: self.entries[idx].layers.clone(),
            conv_histories: self.entries[idx].conv_histories.clone(),
            gdn_states: self.entries[idx].gdn_states.clone(),
            // The carry is its last token's, so it fits only where the entry ends.
            draft: self.entries[idx].draft.clone().filter(|_| best_lcp == self.entries[idx].consumed),
        })
    }

    fn entry_release_ids(entry: CachedPrefixEntry, out: &mut Vec<DeviceTensorId>) {
        let (drafted, carry) = entry.draft.map(|d| (d.layers, d.carry)).unzip();
        for l in entry.layers.into_iter().chain(drafted.into_iter().flatten()) {
            out.push(l.k_dev);
            out.push(l.v_dev);
        }
        out.extend(carry);
        for ch in entry.conv_histories {
            out.push(ch.dev);
        }
        for gs in entry.gdn_states {
            out.push(gs.dev);
        }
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
            if old.is_recurrent() {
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
        self.access_seq = self.access_seq.wrapping_add(1);
        entry.last_used_seq = self.access_seq;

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
        let mut bytes = entry.bytes() + self.entries.iter().map(CachedPrefixEntry::bytes).sum::<u64>();
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries || bytes > max_bytes)
        {
            let oldest = (0..self.entries.len())
                .min_by_key(|&i| self.entries[i].last_used_seq)
                .unwrap_or(0);
            let old = self.entries.remove(oldest);
            bytes -= old.bytes();
            Self::entry_release_ids(old, &mut to_release);
        }
        self.entries.push(entry);
        to_release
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

/// Qwen3.8 states the reasoning effort in the system turn (its `chat_template.jinja`, verbatim).
const EFFORT_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const EFFORT_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// How a checkpoint's chat template announces reasoning effort in the system turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffortStyle {
    None,
    /// Qwen3.8: verbose effort guidance merged into the first system turn when thinking is enabled.
    Verbose,
    /// Qwen4: dedicated first system turn `Reasoning effort is set to {xhigh|high|low|off}.`.
    CompactTurn,
}

/// How Qwen ends a thought early (<https://qwen.readthedocs.io/en/latest/getting_started/thinking_budget.html>, verbatim).
pub(crate) const THOUGHT_CUT: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n";

/// Where the Qwen chat templates differ, read from the checkpoint's own template.
#[derive(Debug, Clone, Copy)]
struct TemplateDialect {
    /// Qwen3.5 and Qwen3.8 strip the outer whitespace of every turn (`render_content(...)|trim`).
    trims: bool,
    /// Qwen3.8 and Qwen4 keep the thinking of earlier turns, and write an empty block where there was none.
    keeps_thinking: bool,
    /// How the template announces reasoning effort in the system turn.
    effort_style: EffortStyle,
    /// Qwen3.5 and later open the thinking block themselves; Qwen3 leaves that to the model.
    opens_thinking: bool,
    /// Models that can think are told not to by an empty block; the others never see one.
    closes_thinking: bool,
    /// Qwen4 uses compact `<think>...</think>` with no surrounding newlines; Qwen3/3.5/3.8 use
    /// `<think>\n...\n</think>\n\n`.
    compact_thinking: bool,
}

impl TemplateDialect {
    fn of(template: Option<&str>) -> Self {
        let has = |needle: &str| template.is_some_and(|t| t.contains(needle));
        let has_think_pair = has("<think>") && has("</think>");
        let has_spaced_think = has(r"<think>\n") || has("<think>\n");
        let compact_thinking = has_think_pair
            && !has_spaced_think
            && (has("'<think>'") || has("\"<think>\"") || has("<think></think>"));
        let effort_style = if has("Please think carefully through the task") {
            EffortStyle::Verbose
        } else if has("Reasoning effort is set to") {
            if has("effort == 'off'") || has("Supported efforts are") || compact_thinking {
                EffortStyle::CompactTurn
            } else {
                EffortStyle::Verbose
            }
        } else {
            EffortStyle::None
        };
        let opens_thinking = template.is_none()
            || has(r"{{- '<think>\n' }}")
            || has(r"<|im_start|>assistant\n<think>\n")
            || has("{{- '<think>' -}}")
            || has("{{- '<think>' }}")
            || (compact_thinking && has("add_generation_prompt"));
        let closes_thinking = template.is_none() || has_think_pair;
        Self {
            trims: has("render_content(") && effort_style != EffortStyle::CompactTurn,
            keeps_thinking: has("preserve_thinking is undefined")
                || has("preserve_thinking | default(true)"),
            effort_style,
            opens_thinking,
            closes_thinking,
            compact_thinking,
        }
    }

    fn effort(self, reasoning: Reasoning) -> &'static str {
        match self.effort_style {
            EffortStyle::None => "",
            EffortStyle::Verbose => match reasoning {
                Reasoning::On | Reasoning::High | Reasoning::XHigh => EFFORT_XHIGH,
                Reasoning::Low | Reasoning::Minimal => EFFORT_LOW,
                _ => "",
            },
            EffortStyle::CompactTurn => match reasoning {
                Reasoning::Off => "Reasoning effort is set to off.",
                Reasoning::Low | Reasoning::Minimal => "Reasoning effort is set to low.",
                Reasoning::XHigh => "Reasoning effort is set to xhigh.",
                Reasoning::On | Reasoning::Medium | Reasoning::High | Reasoning::Default => {
                    "Reasoning effort is set to high."
                }
            },
        }
    }
}

/// A prompt being rendered. Neighbouring words are joined before they are encoded, so their tokens
/// are those of the whole rendered string; only [`Self::control`] can write a control token.
struct PromptBuilder<'t> {
    tok: &'t Tokenizer,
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
}

impl<'t> PromptBuilder<'t> {
    fn new(tok: &'t Tokenizer) -> Self {
        Self {
            tok,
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
        }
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
    fn text(&mut self, s: &str) {
        self.unencoded.push_str(s);
        self.rendered.push_str(s);
    }

    /// The tokens written so far, every pending word encoded.
    fn len(&mut self) -> usize {
        if !self.unencoded.is_empty() {
            let words = std::mem::take(&mut self.unencoded);
            for id in self.tok.encode_with_special_parsing(&words, false) {
                self.push(id, TokenKind::Text);
            }
        }
        self.ids.len()
    }

    fn control(&mut self, s: &str) {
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

    /// Open a turn, at a place a later prompt can be resumed from.
    fn open(&mut self, role: &str) {
        let at = self.len();
        self.turn_boundaries.push(at);
        self.control("<|im_start|>");
        self.text(role);
        self.text("\n");
    }

    fn close(&mut self) {
        self.control("<|im_end|>");
        self.text("\n");
    }

    fn thinking(&mut self, thought: &str, compact: bool) {
        self.control("<think>");
        if compact {
            self.text(thought);
            self.control("</think>");
        } else {
            self.text("\n");
            self.text(thought);
            self.text("\n");
            self.control("</think>");
            self.text("\n\n");
        }
    }

    fn media(&mut self, media: &Media, layout: MediaLayout) {
        let span_start = self.len();
        let is_video = matches!(media, Media::Video { .. });
        let mut rows_total = 0usize;
        for (piece_idx, piece) in layout.pieces.iter().enumerate() {
            if is_video
                && matches!(piece, MediaPiece::Delimiter(_))
                && let Some(MediaPiece::Span { source, .. }) = layout.pieces.get(piece_idx + 1)
                && source.times.len() >= 2
            {
                let mid = (source.times[0] + source.times[1]) * 0.5;
                let mid = if mid == 0.0 { 0.0 } else { mid };
                self.text(&format!("<{mid:.1} seconds>"));
            }
            match piece {
                MediaPiece::Delimiter(delims) => {
                    self.len();
                    for &d in delims {
                        self.push(d, TokenKind::Special);
                    }
                }
                MediaPiece::Span { positions: mp, rows, .. } => {
                    let names = if is_video {
                        ["<|video_pad|>", "<|image_pad|>"]
                    } else {
                        ["<|image_pad|>", "<|video_pad|>"]
                    };
                    let pad = names.iter().find_map(|n| self.tok.token_to_id(n)).unwrap_or(0);
                    let rows = *rows as usize;
                    for r in 0..rows {
                        let at = |axis: &[i32]| self.next_pos + axis.get(r).copied().unwrap_or(0);
                        let (t, h, w) = (at(&mp.temporal), at(&mp.height), at(&mp.width));
                        self.ids.push(pad);
                        self.kinds.push(TokenKind::Vision);
                        self.positions.push(t);
                        self.mrope_t.push(t);
                        self.mrope_h.push(h);
                        self.mrope_w.push(w);
                    }
                    self.next_pos += mp.dims[0].max(mp.dims[1]).max(mp.dims[2]).max(1) as i32;
                    rows_total += rows;
                }
            }
        }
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
}

/// Render `chat` as the checkpoint's own ChatML template does (Qwen3 through Qwen4), recording
/// where each turn starts so the next prompt of the conversation can resume there.
pub(crate) fn render_chat_template(
    role: &str,
    model: &'static Lm,
    tok: &Tokenizer,
    slot_config: Option<&serde_json::Value>,
    chat: &Chat<'_>,
) -> AuthorResult<Tokens> {
    let tools = chat.tools.map(str::trim).filter(|t| !t.is_empty());
    if let Some(tools) = tools {
        let _: serde_json::Value =
            serde_json::from_str(tools).map_err(|e| AuthorError::InvalidOp {
                op: "Request::template".into(),
                detail: format!("invalid tools JSON: {e}"),
            })?;
    }
    let dialect = TemplateDialect::of(tok.chat_template());
    let trimmed = |s: &'_ str| -> String {
        if dialect.trims { s.trim().to_owned() } else { s.to_owned() }
    };
    let effort = dialect.effort(chat.reasoning);
    let last_user_idx = chat.turns.iter().rposition(|t| matches!(t, Turn::User(_)));
    let mut out = PromptBuilder::new(tok);
    let mut system_prefix_len = 0usize;

    if dialect.effort_style == EffortStyle::CompactTurn {
        // Qwen4 emits a dedicated effort system turn first (`Reasoning effort is set to ...`),
        // followed by any caller system turn as its own `<|im_start|>system` block.
        out.control("<|im_start|>");
        out.text("system\n");
        out.text(effort);
        if let Some(tools) = tools {
            out.text(&format!("\n<tools>\n{tools}\n</tools>"));
        }
        out.close();
        system_prefix_len = out.len();
    } else if !effort.is_empty() && !matches!(chat.turns.first(), Some(Turn::System(_))) {
        out.control("<|im_start|>");
        out.text("system\n");
        out.text(effort);
        out.close();
        system_prefix_len = out.len();
    }
    for (turn_idx, turn) in chat.turns.iter().enumerate() {
        match turn {
            Turn::System(sys) => {
                out.control("<|im_start|>");
                out.text("system\n");
                let sys = trimmed(sys);
                if dialect.effort_style == EffortStyle::Verbose
                    && turn_idx == 0
                    && !effort.is_empty()
                {
                    out.text(effort);
                    if !sys.is_empty() {
                        out.text("\n\n");
                    }
                }
                out.text(&sys);
                if dialect.effort_style != EffortStyle::CompactTurn
                    && let Some(tools) = tools
                {
                    out.text(&format!("\n<tools>\n{tools}\n</tools>"));
                }
                out.close();
                if turn_idx == 0 {
                    system_prefix_len = out.len();
                }
            }
            Turn::User(parts) => {
                out.open("user");
                for (i, part) in parts.iter().enumerate() {
                    match part {
                        UserPart::Text(txt) => {
                            let mut txt: &str = txt;
                            if dialect.trims && i == 0 {
                                txt = txt.trim_start();
                            }
                            if dialect.trims && i + 1 == parts.len() {
                                txt = txt.trim_end();
                            }
                            out.text(txt);
                        }
                        UserPart::Media(media) => {
                            let Some(mm) = model.media else {
                                return Err(AuthorError::Unsupported {
                                    op: "Request::template".into(),
                                    detail: format!(
                                        "role '{role}' model has no MediaModel tower to accept multimodal input"
                                    ),
                                });
                            };
                            let facts = SlotFacts::new(
                                role,
                                slot_config.cloned().unwrap_or(serde_json::Value::Null),
                            );
                            let layout = (mm.layout)(&facts, &media_to_info(media))?;
                            out.media(media, layout);
                        }
                    }
                }
                out.close();
            }
            Turn::Assistant(parts) => {
                out.open("assistant");
                let thought: String = parts
                    .iter()
                    .filter_map(|p| match p {
                        Part::Thinking(t) => Some(t.as_str()),
                        _ => None,
                    })
                    .collect();
                let thought = thought.trim();
                let after_question = last_user_idx.is_none_or(|lu| turn_idx > lu);
                if dialect.keeps_thinking
                    || (after_question && (dialect.trims || !thought.is_empty()))
                {
                    out.thinking(thought, dialect.compact_thinking);
                }
                for part in *parts {
                    match part {
                        Part::Thinking(_) => {}
                        Part::Text(txt) => {
                            if dialect.trims || dialect.compact_thinking {
                                out.text(txt.trim());
                            } else {
                                out.text(txt);
                            }
                        }
                        Part::ToolCall { id, name, arguments } => out.text(&format!(
                            "<tool_call>\n{{\"id\":{},\"name\":{},\"arguments\":{}}}\n</tool_call>\n",
                            serde_json::to_string(id).unwrap_or_else(|_| "\"\"".into()),
                            serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into()),
                            arguments
                        )),
                    }
                }
                out.close();
            }
            Turn::Tool { id, content } => {
                out.open("user");
                out.text(&format!("<tool_response id=\"{id}\">\n{content}\n</tool_response>"));
                out.close();
            }
        }
    }

    let mut generation_prefix = String::new();
    if chat.generation_prompt {
        out.open("assistant");
        match chat.reasoning {
            Reasoning::Off if dialect.closes_thinking => {
                out.thinking("", dialect.compact_thinking);
                if dialect.compact_thinking {
                    generation_prefix.push_str("<think></think>");
                } else {
                    generation_prefix.push_str("<think>\n\n</think>\n\n");
                }
            }
            Reasoning::Off | Reasoning::Default => {}
            _ if dialect.opens_thinking => {
                out.control("<think>");
                if dialect.compact_thinking {
                    generation_prefix.push_str("<think>");
                } else {
                    out.text("\n");
                    generation_prefix.push_str("<think>\n");
                }
            }
            _ => {}
        }
    }
    out.len();

    let template_id = match tok.chat_template() {
        Some(tmpl) => {
            let mut h = Sha256::new();
            h.update(b"strassen.chat_template/1:");
            h.update(tmpl.as_bytes());
            let d = h.finish();
            format!(
                "chatml-qwen3/1:{:02x}{:02x}{:02x}{:02x}",
                d[0], d[1], d[2], d[3]
            )
        }
        None => "chatml-qwen3/1".to_owned(),
    };
    let mrope_positions = (!out.media_spans.is_empty())
        .then(|| pack_mrope_planes(&out.mrope_t, &out.mrope_h, &out.mrope_w));
    let toks = Tokens::from_parts(
        out.ids,
        out.media_spans,
        out.kinds,
        out.positions,
        out.turn_boundaries,
        Some(role.to_owned()),
        Some(tok.vocab_size()),
        Some(template_id),
        generation_prefix,
        out.rendered,
        system_prefix_len,
    )
    .with_media_mrope(out.media_layouts, mrope_positions, out.next_pos);
    toks.validate_vocab(tok.vocab_size())?;
    Ok(toks)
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

/// Upfront grammar validation executed BEFORE prefill/GPU work (`cr-445` / Codex P4.1):
/// refuses unsupported grammar variants (`Regex`, `Lark`) loudly with `AuthorError::Unsupported`
/// instead of silently ignoring them!
fn validate_grammar_request(grammar: Option<&Grammar>, vocab_size: usize) -> AuthorResult<()> {
    let Some(g) = grammar else {
        return Ok(());
    };
    match g {
        Grammar::Tokens(allowed) => {
            if allowed.is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Grammar::Tokens".into(),
                    detail: "allowed token list cannot be empty".into(),
                });
            }
            if !allowed.iter().any(|&id| (id as usize) < vocab_size) {
                return Err(AuthorError::InvalidOp {
                    op: "Grammar::Tokens".into(),
                    detail: "no allowed token id lies within vocabulary".into(),
                });
            }
            Ok(())
        }
        Grammar::JsonSchema(schema_str) => {
            let schema: serde_json::Value =
                serde_json::from_str(schema_str).map_err(|e| AuthorError::InvalidOp {
                    op: "Grammar::JsonSchema".into(),
                    detail: format!("invalid JSON schema: {e}"),
                })?;
            validate_json_schema_supported(&schema, "$")?;
            Ok(())
        }
        Grammar::Regex(_) => Err(AuthorError::Unsupported {
            op: "Request::generate(Grammar::Regex)".into(),
            detail: "Grammar::Regex constrained decoding is not implemented in Strassen LLM; refusing before generation".into(),
        }),
        Grammar::Lark(_) => Err(AuthorError::Unsupported {
            op: "Request::generate(Grammar::Lark)".into(),
            detail: "Grammar::Lark constrained decoding is not implemented in Strassen LLM; refusing before generation".into(),
        }),
    }
}

fn apply_grammar_mask(
    logits: &mut [f32],
    grammar: Option<&Grammar>,
    tok: &Tokenizer,
    generated_so_far: &str,
    in_thinking: bool,
) -> AuthorResult<()> {
    let Some(g) = grammar else {
        return Ok(());
    };
    match g {
        Grammar::Tokens(allowed) => {
            if allowed.is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Grammar::Tokens".into(),
                    detail: "allowed token list cannot be empty".into(),
                });
            }
            let mut mask = vec![false; logits.len()];
            let mut any_valid = false;
            for &id in allowed {
                if let Some(slot) = mask.get_mut(id as usize) {
                    *slot = true;
                    any_valid = true;
                }
            }
            if !any_valid {
                return Err(AuthorError::InvalidOp {
                    op: "Grammar::Tokens".into(),
                    detail: "no allowed token id lies within vocabulary".into(),
                });
            }
            for (i, slot) in logits.iter_mut().enumerate() {
                if !mask[i] {
                    *slot = f32::NEG_INFINITY;
                }
            }
            Ok(())
        }
        Grammar::JsonSchema(schema_str) => {
            if !in_thinking {
                let trimmed_so_far = generated_so_far.trim();
                if trimmed_so_far.is_empty() {
                    // Restrict the first visible non-whitespace token to valid JSON openers
                    // matching the schema's declared root `"type"` (when present).
                    let schema_val = serde_json::from_str::<serde_json::Value>(schema_str).ok();
                    let allowed_opener = |b: u8| -> bool {
                        let Some(ty) = schema_val.as_ref().and_then(|s| s.get("type")) else {
                            return matches!(
                                b,
                                b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
                            );
                        };
                        let matches_ty = |t: &str| match t {
                            "object" => b == b'{',
                            "array" => b == b'[',
                            "string" => b == b'"',
                            "boolean" => b == b't' || b == b'f',
                            "null" => b == b'n',
                            "integer" | "number" => b == b'-' || b.is_ascii_digit(),
                            _ => false,
                        };
                        match ty {
                            serde_json::Value::String(s) => matches_ty(s),
                            serde_json::Value::Array(arr) => {
                                arr.iter().filter_map(serde_json::Value::as_str).any(matches_ty)
                            }
                            _ => true,
                        }
                    };
                    let mut any_allowed = false;
                    let mut mask = vec![false; logits.len()];
                    for (id, slot) in mask.iter_mut().enumerate() {
                        if let Some(bytes) = tok.decode_token_bytes(id as u32)
                            && let Ok(piece) = std::str::from_utf8(&bytes)
                        {
                            let trimmed = piece.trim_start();
                            if trimmed.is_empty()
                                || trimmed.as_bytes().first().copied().is_some_and(allowed_opener)
                            {
                                *slot = true;
                                any_allowed = true;
                            }
                        }
                    }
                    if any_allowed {
                        for (i, slot) in logits.iter_mut().enumerate() {
                            if !mask[i] {
                                *slot = f32::NEG_INFINITY;
                            }
                        }
                    }
                } else if matches!(trimmed_so_far.as_bytes().first(), Some(b'{' | b'[' | b'"'))
                    && serde_json::from_str::<serde_json::Value>(trimmed_so_far).is_ok()
                {
                    // Root JSON container/string is already syntactically complete: allow ONLY
                    // EOS/control stop tokens or trailing whitespace so the model stops cleanly
                    // without emitting trailing prose after `}` / `]` / `"`.
                    let mut any_allowed = false;
                    let mut mask = vec![false; logits.len()];
                    if let Some((_, id)) = tok.special_tokens().eos
                        && let Some(slot) = mask.get_mut(id as usize)
                    {
                        *slot = true;
                        any_allowed = true;
                    }
                    for stop_tok in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"] {
                        if let Some(id) = tok.token_to_id(stop_tok)
                            && let Some(slot) = mask.get_mut(id as usize)
                        {
                            *slot = true;
                            any_allowed = true;
                        }
                    }
                    if any_allowed {
                        for (i, slot) in logits.iter_mut().enumerate() {
                            if !mask[i] {
                                *slot = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        Grammar::Regex(_) => Err(AuthorError::Unsupported {
            op: "Grammar::Regex".into(),
            detail: "Grammar::Regex constrained decoding is not implemented in Strassen LLM".into(),
        }),
        Grammar::Lark(_) => Err(AuthorError::Unsupported {
            op: "Grammar::Lark".into(),
            detail: "Grammar::Lark constrained decoding is not implemented in Strassen LLM".into(),
        }),
    }
}

/// Validate upfront BEFORE prefill that a JSON schema uses ONLY the exact constraint subset
/// enforced consistently by `validate_json_schema_value` (Codex review #3). Any unsupported
/// keyword (`$ref`, `$defs`, `oneOf`, `anyOf`, `allOf`, `not`, `pattern`, `format`, `multipleOf`,
/// `uniqueItems`, etc.) is refused loudly with `AuthorError::Unsupported` before any GPU work.
fn validate_json_schema_supported(schema: &serde_json::Value, path: &str) -> AuthorResult<()> {
    let obj = schema.as_object().ok_or_else(|| AuthorError::InvalidOp {
        op: "Grammar::JsonSchema".into(),
        detail: format!("JSON schema at '{path}' must be an object"),
    })?;
    const SUPPORTED_KEYS: &[&str] = &[
        "type",
        "enum",
        "const",
        "properties",
        "required",
        "additionalProperties",
        "minProperties",
        "maxProperties",
        "items",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        // Inert documentation/annotation metadata keys:
        "$schema",
        "$id",
        "title",
        "description",
        "default",
        "examples",
    ];
    for (k, v) in obj {
        if !SUPPORTED_KEYS.contains(&k.as_str()) {
            return Err(AuthorError::Unsupported {
                op: "Grammar::JsonSchema".into(),
                detail: format!(
                    "unsupported JSON schema keyword '{k}' at '{path}'; refusing before generation"
                ),
            });
        }
        match k.as_str() {
            "type" => {
                let valid_ty = |s: &str| {
                    matches!(
                        s,
                        "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
                    )
                };
                let ok = match v {
                    serde_json::Value::String(s) => valid_ty(s),
                    serde_json::Value::Array(arr) if !arr.is_empty() => {
                        arr.iter().all(|x| x.as_str().is_some_and(valid_ty))
                    }
                    _ => false,
                };
                if !ok {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("invalid 'type' constraint at '{path}'"),
                    });
                }
            }
            "properties" => {
                let props = v.as_object().ok_or_else(|| AuthorError::InvalidOp {
                    op: "Grammar::JsonSchema".into(),
                    detail: format!("'properties' at '{path}' must be an object"),
                })?;
                for (pk, pv) in props {
                    validate_json_schema_supported(pv, &format!("{path}.properties.{pk}"))?;
                }
            }
            "additionalProperties" => {
                if !v.is_boolean() {
                    validate_json_schema_supported(v, &format!("{path}.additionalProperties"))?;
                }
            }
            "items" => {
                validate_json_schema_supported(v, &format!("{path}.items"))?;
            }
            "required" => {
                let req = v.as_array().ok_or_else(|| AuthorError::InvalidOp {
                    op: "Grammar::JsonSchema".into(),
                    detail: format!("'required' at '{path}' must be an array of strings"),
                })?;
                if !req.iter().all(serde_json::Value::is_string) {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("'required' at '{path}' entries must be strings"),
                    });
                }
            }
            "enum" => {
                if v.as_array().is_none_or(Vec::is_empty) {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("'enum' at '{path}' must be a non-empty array"),
                    });
                }
            }
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                if v.as_f64().is_none_or(|f| !f.is_finite()) {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("'{k}' at '{path}' must be a finite number"),
                    });
                }
            }
            "minItems" | "maxItems" | "minLength" | "maxLength" | "minProperties"
            | "maxProperties" => {
                if v.as_u64().is_none() {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("'{k}' at '{path}' must be a non-negative integer"),
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn json_value_matches_type(value: &serde_json::Value, expected_type: &str) -> bool {
    match expected_type {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

fn validate_json_schema_value(
    value: &serde_json::Value,
    schema: &serde_json::Value,
    path: &str,
) -> AuthorResult<()> {
    let Some(obj) = schema.as_object() else {
        return Ok(());
    };
    if let Some(ty_val) = obj.get("type") {
        let ok = match ty_val {
            serde_json::Value::String(expected) => json_value_matches_type(value, expected),
            serde_json::Value::Array(arr) => arr
                .iter()
                .filter_map(serde_json::Value::as_str)
                .any(|expected| json_value_matches_type(value, expected)),
            _ => false,
        };
        if !ok {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON value at '{path}' does not match schema type {ty_val}"),
            });
        }
    }
    if let Some(const_val) = obj.get("const")
        && value != const_val
    {
        return Err(AuthorError::InvalidOp {
            op: "Grammar::JsonSchema".into(),
            detail: format!("JSON value at '{path}' does not equal schema const"),
        });
    }
    if let Some(enum_vals) = obj.get("enum").and_then(serde_json::Value::as_array)
        && !enum_vals.iter().any(|e| e == value)
    {
        return Err(AuthorError::InvalidOp {
            op: "Grammar::JsonSchema".into(),
            detail: format!("JSON value at '{path}' not in schema enum"),
        });
    }
    if let Some(s) = value.as_str() {
        let char_len = s.chars().count() as u64;
        if let Some(min_l) = obj.get("minLength").and_then(serde_json::Value::as_u64)
            && char_len < min_l
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON string at '{path}' length {char_len} < minLength {min_l}"),
            });
        }
        if let Some(max_l) = obj.get("maxLength").and_then(serde_json::Value::as_u64)
            && char_len > max_l
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON string at '{path}' length {char_len} > maxLength {max_l}"),
            });
        }
    }
    if let Some(num) = value.as_f64() {
        if let Some(min_v) = obj.get("minimum").and_then(serde_json::Value::as_f64)
            && num < min_v
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON number at '{path}' ({num}) < minimum {min_v}"),
            });
        }
        if let Some(max_v) = obj.get("maximum").and_then(serde_json::Value::as_f64)
            && num > max_v
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON number at '{path}' ({num}) > maximum {max_v}"),
            });
        }
        if let Some(emin) = obj
            .get("exclusiveMinimum")
            .and_then(serde_json::Value::as_f64)
            && num <= emin
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON number at '{path}' ({num}) <= exclusiveMinimum {emin}"),
            });
        }
        if let Some(emax) = obj
            .get("exclusiveMaximum")
            .and_then(serde_json::Value::as_f64)
            && num >= emax
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON number at '{path}' ({num}) >= exclusiveMaximum {emax}"),
            });
        }
    }
    if let Some(arr) = value.as_array() {
        let len = arr.len() as u64;
        if let Some(min_i) = obj.get("minItems").and_then(serde_json::Value::as_u64)
            && len < min_i
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON array at '{path}' length {len} < minItems {min_i}"),
            });
        }
        if let Some(max_i) = obj.get("maxItems").and_then(serde_json::Value::as_u64)
            && len > max_i
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON array at '{path}' length {len} > maxItems {max_i}"),
            });
        }
        if let Some(item_schema) = obj.get("items") {
            for (idx, elem) in arr.iter().enumerate() {
                validate_json_schema_value(elem, item_schema, &format!("{path}[{idx}]"))?;
            }
        }
    }
    if let Some(val_obj) = value.as_object() {
        let len = val_obj.len() as u64;
        if let Some(min_p) = obj.get("minProperties").and_then(serde_json::Value::as_u64)
            && len < min_p
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON object at '{path}' has {len} keys < minProperties {min_p}"),
            });
        }
        if let Some(max_p) = obj.get("maxProperties").and_then(serde_json::Value::as_u64)
            && len > max_p
        {
            return Err(AuthorError::InvalidOp {
                op: "Grammar::JsonSchema".into(),
                detail: format!("JSON object at '{path}' has {len} keys > maxProperties {max_p}"),
            });
        }
        if let Some(req) = obj.get("required").and_then(serde_json::Value::as_array) {
            for r in req {
                if let Some(k) = r.as_str()
                    && !val_obj.contains_key(k)
                {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("JSON object at '{path}' missing required property '{k}'"),
                    });
                }
            }
        }
        let props = obj.get("properties").and_then(serde_json::Value::as_object);
        let addl = obj.get("additionalProperties");
        for (k, v) in val_obj {
            if let Some(sub) = props.and_then(|p| p.get(k)) {
                validate_json_schema_value(v, sub, &format!("{path}.{k}"))?;
            } else if let Some(addl_v) = addl {
                if addl_v.as_bool() == Some(false) {
                    return Err(AuthorError::InvalidOp {
                        op: "Grammar::JsonSchema".into(),
                        detail: format!("JSON object at '{path}' has disallowed property '{k}'"),
                    });
                } else if addl_v.is_object() {
                    validate_json_schema_value(v, addl_v, &format!("{path}.{k}"))?;
                }
            }
        }
    }
    Ok(())
}

fn validate_final_grammar(grammar: Option<&Grammar>, visible_text: &str) -> AuthorResult<()> {
    let Some(g) = grammar else {
        return Ok(());
    };
    match g {
        Grammar::JsonSchema(schema_str) => {
            let schema: serde_json::Value =
                serde_json::from_str(schema_str).map_err(|e| AuthorError::InvalidOp {
                    op: "Grammar::JsonSchema".into(),
                    detail: format!("invalid JSON schema: {e}"),
                })?;
            let parsed: serde_json::Value =
                serde_json::from_str(visible_text.trim()).map_err(|e| AuthorError::InvalidOp {
                    op: "Grammar::JsonSchema".into(),
                    detail: format!("generated output is not valid complete JSON: {e}"),
                })?;
            validate_json_schema_value(&parsed, &schema, "$")
        }
        Grammar::Tokens(_) => Ok(()),
        Grammar::Regex(_) => Err(AuthorError::Unsupported {
            op: "Grammar::Regex".into(),
            detail: "Grammar::Regex constrained decoding is not implemented in Strassen LLM".into(),
        }),
        Grammar::Lark(_) => Err(AuthorError::Unsupported {
            op: "Grammar::Lark".into(),
            detail: "Grammar::Lark constrained decoding is not implemented in Strassen LLM".into(),
        }),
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

/// Apply penalties, grammar/host masks, temperature scaling, `top_k`, softmax, `min_p`, and
/// `top_p` in one shared pipeline used by both non-speculative `select_next_token` and
/// speculative rejection sampling.
#[allow(clippy::too_many_arguments)]
fn build_filtered_sample_probs(
    host: &mut (dyn RequestHost + '_),
    logits: &mut [f32],
    history: &[u32],
    prompt_len: usize,
    opts: &GenerateOptions,
    tok: &Tokenizer,
    generated_so_far: &str,
    in_thinking: bool,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> AuthorResult<Vec<(usize, f64)>> {
    validate_unmasked_logits(logits)?;
    apply_penalties(logits, history, prompt_len, &opts.penalties);
    apply_grammar_mask(logits, opts.grammar.as_ref(), tok, generated_so_far, in_thinking)?;
    host.apply_logit_filter(logits)?;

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
    tok: &Tokenizer,
    generated_so_far: &str,
    in_thinking: bool,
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
            tok,
            generated_so_far,
            in_thinking,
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
    apply_grammar_mask(logits, opts.grammar.as_ref(), tok, generated_so_far, in_thinking)?;
    host.apply_logit_filter(logits)?;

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
        }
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
        if !is_thinking {
            if !chunk.trim().is_empty() {
                self.allow_thinking_open = false;
            }
            self.visible_text.push_str(chunk);
        }
        let (part_index, byte_offset) = match self.parts.last_mut() {
            Some(Part::Thinking(s)) if is_thinking => {
                let off = s.len();
                s.push_str(chunk);
                (self.parts.len() - 1, off)
            }
            Some(Part::Text(s)) if !is_thinking => {
                let off = s.len();
                s.push_str(chunk);
                (self.parts.len() - 1, off)
            }
            _ => {
                let idx = self.parts.len();
                if is_thinking {
                    self.parts.push(Part::Thinking(chunk.to_owned()));
                } else {
                    self.parts.push(Part::Text(chunk.to_owned()));
                }
                (idx, 0)
            }
        };
        if self.emit_events {
            let delta_part = if is_thinking {
                Part::Thinking(chunk.to_owned())
            } else {
                Part::Text(chunk.to_owned())
            };
            let delta = TextDelta {
                item: self.item,
                part_index,
                seq: self.next_seq,
                byte_offset,
                part: delta_part,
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

    /// Feed raw decoded bytes for one committed token. Returns `Some(matched_stop)` if a stop
    /// string triggered; holds back partial UTF-8 bytes and partial stop/tag suffixes so neither
    /// invalid UTF-8 nor stop strings ever leak to `events` or `visible_text`.
    fn push_bytes(
        &mut self,
        raw: &[u8],
        host: Option<&mut (dyn RequestHost + '_)>,
    ) -> Option<String> {
        self.utf8_pending.extend_from_slice(raw);
        let valid_prefix_len = match std::str::from_utf8(&self.utf8_pending) {
            Ok(_) => self.utf8_pending.len(),
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_some() {
                    // Truly invalid byte sequence: flush lossily up through the bad sequence.
                    let bad_end = valid + e.error_len().unwrap_or(1);
                    let chunk = String::from_utf8_lossy(&self.utf8_pending[..bad_end]).into_owned();
                    self.utf8_pending.drain(..bad_end);
                    self.holdback.push_str(&chunk);
                    0
                } else {
                    // Incomplete multi-byte UTF-8 sequence at tail: hold trailing 1..3 bytes.
                    valid
                }
            }
        };
        if valid_prefix_len > 0 {
            let valid_str =
                std::str::from_utf8(&self.utf8_pending[..valid_prefix_len]).unwrap_or("");
            self.holdback.push_str(valid_str);
            self.utf8_pending.drain(..valid_prefix_len);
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
            self.emit_parsed(&tail, Some(host));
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
    const CELL_BUCKET: usize = 256;
    needed.max(1).next_multiple_of(CELL_BUCKET)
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

/// Catmull-Rom cubic kernel (`a = -0.5`, matching `PIL.Image.BICUBIC` / PyTorch bicubic).
#[inline]
fn cubic_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// Separable bicubic RGB8 resize + `(px / 255.0 - mean) / std` normalization into `[3, out_h, out_w]` F32.
fn resize_rgb8_bicubic_nchw_f32(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> AuthorResult<Vec<f32>> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || rgb8.len() < src_w * src_h * 3 {
        return Err(AuthorError::InvalidShape {
            op: "llm::resize_rgb8_bicubic".into(),
            detail: format!(
                "invalid image dims src={}x{} dst={}x{} bytes={}",
                src_w,
                src_h,
                dst_w,
                dst_h,
                rgb8.len()
            ),
        });
    }
    if src_w == dst_w && src_h == dst_h {
        let plane = dst_h * dst_w;
        let mut out = vec![0.0_f32; 3 * plane];
        for idx in 0..plane {
            let p = idx * 3;
            for c in 0..3 {
                let px = f32::from(rgb8[p + c]) / 255.0;
                out[c * plane + idx] = (px - mean[c]) / std[c];
            }
        }
        return Ok(out);
    }
    // Match PIL `Image.BICUBIC` (`ImagingResample`): truncate filter support to `[0, src_len)`
    // and renormalize over in-bounds taps, clamping the intermediate horizontal pass to [0, 255].
    let sample_1d = |src_len: usize, dst_len: usize| -> Vec<Vec<(usize, f64)>> {
        let scale = (src_len as f64) / (dst_len as f64);
        let support = if scale > 1.0 { 2.0 * scale } else { 2.0 };
        let inv_scale = if scale > 1.0 { 1.0 / scale } else { 1.0 };
        let mut table = Vec::with_capacity(dst_len);
        for d in 0..dst_len {
            let center = (d as f64 + 0.5) * scale - 0.5;
            let lo = ((center - support).floor() as isize).max(0);
            let hi = ((center + support).ceil() as isize).min((src_len as isize) - 1);
            let mut taps = Vec::new();
            let mut sum = 0.0_f64;
            for i in lo..=hi {
                let w = cubic_weight((i as f64 - center) * inv_scale);
                if w != 0.0 {
                    taps.push((i as usize, w));
                    sum += w;
                }
            }
            if sum != 0.0 {
                for (_, w) in &mut taps {
                    *w /= sum;
                }
            }
            table.push(taps);
        }
        table
    };

    let x_taps = sample_1d(src_w, dst_w);
    let y_taps = sample_1d(src_h, dst_h);

    // Horizontal pass: [src_h, dst_w, 3]
    let mut tmp = vec![0.0_f64; src_h * dst_w * 3];
    for sy in 0..src_h {
        let row_base = sy * src_w * 3;
        for (dx, taps) in x_taps.iter().enumerate() {
            let mut acc = [0.0_f64; 3];
            for &(sx, w) in taps {
                let p = row_base + sx * 3;
                acc[0] += f64::from(rgb8[p]) * w;
                acc[1] += f64::from(rgb8[p + 1]) * w;
                acc[2] += f64::from(rgb8[p + 2]) * w;
            }
            let out_p = (sy * dst_w + dx) * 3;
            tmp[out_p] = acc[0].clamp(0.0, 255.0);
            tmp[out_p + 1] = acc[1].clamp(0.0, 255.0);
            tmp[out_p + 2] = acc[2].clamp(0.0, 255.0);
        }
    }

    // Vertical pass + rescale/normalize into NCHW [3, dst_h, dst_w]
    let plane = dst_h * dst_w;
    let mut out = vec![0.0_f32; 3 * plane];
    for (dy, taps) in y_taps.iter().enumerate() {
        for dx in 0..dst_w {
            let mut acc = [0.0_f64; 3];
            for &(sy, w) in taps {
                let p = (sy * dst_w + dx) * 3;
                acc[0] += tmp[p] * w;
                acc[1] += tmp[p + 1] * w;
                acc[2] += tmp[p + 2] * w;
            }
            let dst_idx = dy * dst_w + dx;
            for c in 0..3 {
                let px = (acc[c] / 255.0).clamp(0.0, 1.0) as f32;
                out[c * plane + dst_idx] = (px - mean[c]) / std[c];
            }
        }
    }
    Ok(out)
}

fn build_vision_tower_positions_4d(grid: PatchGrid, merge_size: u32) -> AuthorResult<Vec<i32>> {
    if grid.temporal == 0
        || grid.height == 0
        || grid.width == 0
        || merge_size == 0
        || !grid.height.is_multiple_of(merge_size)
        || !grid.width.is_multiple_of(merge_size)
    {
        return Err(AuthorError::InvalidShape {
            op: "llm::build_vision_tower_positions_4d".into(),
            detail: format!("invalid PatchGrid {grid:?} for merge_size={merge_size}"),
        });
    }
    let hm = grid.height / merge_size;
    let wm = grid.width / merge_size;
    let n_patches = (grid.temporal * grid.height * grid.width) as usize;
    let mut ys = Vec::with_capacity(n_patches);
    let mut xs = Vec::with_capacity(n_patches);
    for _t in 0..grid.temporal {
        for bh in 0..hm {
            for bw in 0..wm {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        ys.push((bh * merge_size + mh) as i32);
                        xs.push((bw * merge_size + mw) as i32);
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(4 * n_patches);
    out.extend_from_slice(&ys);
    out.extend_from_slice(&xs);
    out.extend_from_slice(&ys);
    out.extend_from_slice(&xs);
    Ok(out)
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
    let slot_configs_owned = host.slot_configs_map().cloned();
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
    let slot_configs_owned = host.slot_configs_map().cloned();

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
                let nchw = resize_rgb8_bicubic_nchw_f32(
                    &rgb8,
                    img.width() as usize,
                    img.height() as usize,
                    out_w,
                    out_h,
                    first_tf.mean,
                    first_tf.std,
                )?;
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
                    detail: "Audio media encoding is not supported by Qwen3-VL vision tower".into(),
                });
            }
        };

        let tower_pos = build_vision_tower_positions_4d(grid, merge_sz)?;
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
                        let nchw = match resize_rgb8_bicubic_nchw_f32(
                            &rgb8, fw, fh, out_w, out_h, mean, std,
                        ) {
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
    let mut ple_reqs: Vec<RecordedPleEmbedSpec> = Vec::new();
    let seq_layout = SeqLayout::new().seg("text", graph_len, SegKind::Causal);
    let slot_configs_owned = host.slot_configs_map().cloned();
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
            ple_reqs = toks.ple_requests();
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
    let mut in_handles = Vec::with_capacity(base_descs.len() + window_reqs.len() + ple_reqs.len());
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
            } else if let Some(ps) = ple_reqs.iter().find(|p| p.name == name) {
                let tok_u32: Vec<u32> = ids_i32.iter().map(|&x| x.max(0) as u32).collect();
                let raw = gather_ple_embed_bytes(
                    host.weight_resolver(),
                    role,
                    &ps.spec,
                    &[],
                    0,
                    &tok_u32,
                    valid_len,
                )?;
                let ht = HostTensor::from_raw(
                    TensorDesc::contiguous(vec![graph_len, ps.spec.concat_dim()], ps.spec.dtype),
                    raw,
                )?;
                let (phid, _, _) = host.import_host_tensor(ht)?;
                ephemeral.push(phid);
                in_handles.push(phid);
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

// ============================================================================
// Lockstep Zero-Re-Recording `execute_generate` (`f0fb08ccc` §4)
// ============================================================================

// Own fresh slots before copying any bytes. If a copy, later layer allocation or group
// commit fails, KvLayerState::drop reclaims the entire unpublished candidate.
fn private_kv_copy<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    src: &KvLayerState<'r>,
    cap: usize,
    append: Option<(usize, u64, u64)>,
    wrap_tensor: &FWrap,
) -> AuthorResult<KvLayerState<'r>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let desc = TensorDesc::new(
        vec![1, cap, src.kv_heads, src.head_dim],
        src.dtype,
        Layout::Bshd,
    );
    let mut dst = KvLayerState {
        layer: src.layer,
        k: wrap_tensor(host.create_zeros(desc.clone())?, None),
        v: wrap_tensor(host.create_zeros(desc)?, None),
        cap,
        kv_heads: src.kv_heads,
        head_dim: src.head_dim,
        dtype: src.dtype,
        cache: src.cache,
        k_slot_id: None,
        v_slot_id: None,
        version: 0,
        state_drop_queue: Arc::clone(&src.state_drop_queue),
    };
    let (ks, _, _) = host.create_state(dst.k.handle_id())?;
    dst.k_slot_id = Some(ks);
    let (vs, _, _) = host.create_state(dst.v.handle_id())?;
    dst.v_slot_id = Some(vs);
    // `dst` is an unpublished fresh candidate (refcount == 2: `handles` + its new `StateSlot`).
    // Initialize it with validated source/destination ranges across both CUDA and HostRamTier
    // backings without allocating transactional undo scratch; on any error `KvLayerState::drop`
    // reclaims the unpublished candidate cleanly while published state remains untouched.
    let mut copy = |dst_handle, src_handle, row| -> AuthorResult<()> {
        host.write_slice_unpublished(dst_handle, src_handle, &[0, row, 0, 0], 2)
    };
    copy(dst.k.handle_id(), src.k.handle_id(), 0)?;
    copy(dst.v.handle_id(), src.v.handle_id(), 0)?;
    if let Some((row, k, v)) = append {
        copy(dst.k.handle_id(), k, row)?;
        copy(dst.v.handle_id(), v, row)?;
    }
    dst.version = host.commit_state_group(
        &[(ks, 0, dst.k.handle_id()), (vs, 0, dst.v.handle_id())],
        None,
    )?[0];
    Ok(dst)
}

/// Ensure each `KvLayerState` in `session` has a live `DeviceTensorStore` state slot and
/// capacity `>= needed_cap`, growing on-device via `in_place_write_slice` with zero host copies.
fn ensure_kv_layers_ready<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    specs: &[RecordedKvLayerSpec],
    needed_cap: usize,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    if session.kv_layers.is_empty() {
        for spec in specs {
            let desc = TensorDesc::new(
                vec![1, needed_cap, spec.kv_heads, spec.head_dim],
                spec.dtype,
                Layout::Bshd,
            );
            let k_rec = host.create_zeros(desc.clone())?;
            let v_rec = match host.create_zeros(desc) {
                Ok(r) => r,
                Err(e) => {
                    host.release_handle(k_rec.0);
                    return Err(e);
                }
            };
            let k_t = wrap_tensor(k_rec, None);
            let v_t = wrap_tensor(v_rec, None);
            let (k_sid, _, _) = host.create_state(k_t.handle_id())?;
            let (v_sid, _, _) = match host.create_state(v_t.handle_id()) {
                Ok(r) => r,
                Err(e) => {
                    host.drop_state(k_sid);
                    return Err(e);
                }
            };
            session.kv_layers.push(KvLayerState {
                layer: spec.layer,
                k: k_t,
                v: v_t,
                cap: needed_cap,
                kv_heads: spec.kv_heads,
                head_dim: spec.head_dim,
                dtype: spec.dtype,
                cache: spec.cache,
                k_slot_id: Some(k_sid),
                v_slot_id: Some(v_sid),
                version: 0,
                state_drop_queue: Arc::clone(&session.state_drop_queue),
            });
        }
        return Ok(());
    }

    // Ensure every existing layer has attached state slots (e.g. after `fork()` or prefix restore)
    // and grow capacity cleanly when crossing a 256-cell boundary.
    let mut grew_any = false;
    for l in &mut session.kv_layers {
        if l.cap < needed_cap {
            host.maybe_inject_speculative_repair_fault("kv_growth_oom")?;
            grew_any = true;
            *l = private_kv_copy(host, l, needed_cap, None, wrap_tensor)?;
        } else if l.k_slot_id.is_none() || l.v_slot_id.is_none() {
            let (k_sid, _, _) = host.create_state(l.k.handle_id())?;
            let (v_sid, _, _) = match host.create_state(l.v.handle_id()) {
                Ok(r) => r,
                Err(e) => {
                    host.drop_state(k_sid);
                    return Err(e);
                }
            };
            l.k_slot_id = Some(k_sid);
            l.v_slot_id = Some(v_sid);
            l.version = 0;
        }
    }
    if grew_any {
        host.record_llm_stat(LlmStatEvent::KvGrow);
    }
    Ok(())
}

/// Write `new_kv_handles` (`(layer, k_new_handle, v_new_handle)`) into `session.kv_layers` at
/// `[0, cursor, 0, 0]` atomically!
///
/// - When unaliased (`interest_count() == 1` and `DeviceTensorStore` refcount == 2), updates IN
///   PLACE with minimal undo backup (`0` full-KV copies!).
/// - When aliased (e.g. after `Session::fork()`, `Session::snapshot()`, or `.reusable()` prefix
///   cache publication), transparently detaches into a fresh unaliased device KV buffer via
///   device-to-device copy-on-write so sibling forks and cache entries remain 100% immutable!
fn commit_kv_append<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    cursor: usize,
    new_kv_handles: &[(usize, u64, u64)],
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    if new_kv_handles.is_empty() {
        return Ok(());
    }

    // Check if EVERY layer is unaliased on this session (`interest_count() == 1`).
    let all_handle_unique = new_kv_handles.iter().all(|&(layer_idx, _, _)| {
        session
            .kv_layers
            .iter()
            .find(|l| l.layer == layer_idx)
            .is_some_and(|l| l.k.interest_count() == 1 && l.v.interest_count() == 1)
    });

    if all_handle_unique {
        let mut undos = Vec::with_capacity(new_kv_handles.len() * 2);
        let mut updates = Vec::with_capacity(new_kv_handles.len() * 2);
        let mut all_in_place = true;
        for &(layer_idx, k_new_hid, v_new_hid) in new_kv_handles {
            let l = session
                .kv_layers
                .iter()
                .find(|l| l.layer == layer_idx)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "commit_kv_append".into(),
                    detail: format!("missing KV layer state for layer {layer_idx}"),
                })?;
            let (Some(k_sid), Some(v_sid)) = (l.k_slot_id, l.v_slot_id) else {
                all_in_place = false;
                break;
            };
            match host.in_place_write_slice(k_sid, l.version, k_new_hid, &[0, cursor, 0, 0])? {
                Some(u) => undos.push(u),
                None => {
                    all_in_place = false;
                    break;
                }
            }
            match host.in_place_write_slice(v_sid, l.version, v_new_hid, &[0, cursor, 0, 0])? {
                Some(u) => undos.push(u),
                None => {
                    all_in_place = false;
                    break;
                }
            }
            updates.push((k_sid, l.version, l.k.handle_id()));
            updates.push((v_sid, l.version, l.v.handle_id()));
        }

        if all_in_place {
            match host.commit_state_group(&updates, None) {
                Ok(versions) => {
                    for (idx, &(layer_idx, _, _)) in new_kv_handles.iter().enumerate() {
                        if let Some(l) = session.kv_layers.iter_mut().find(|l| l.layer == layer_idx)
                        {
                            l.version = versions[idx * 2];
                        }
                    }
                    host.record_llm_stat(LlmStatEvent::InPlaceKvWrite);
                    return Ok(());
                }
                Err(err) => {
                    for u in undos.into_iter().rev() {
                        let _ = host.restore_undo_region(u);
                    }
                    return Err(err);
                }
            }
        } else {
            // At least one layer is aliased in DeviceTensorStore (e.g. prefix cache); undo any
            // partial in-place writes and fall through to clean COW detach!
            for u in undos.into_iter().rev() {
                let _ = host.restore_undo_region(u);
            }
        }
    }

    // Copy-on-write detach: allocate fresh unaliased `[1, cap, H_kv, D]` buffers, copy old prefix
    // + write new rows on device, and atomically replace this session's state slots!
    let mut staged = Vec::with_capacity(new_kv_handles.len());
    for &(layer_idx, k_new_hid, v_new_hid) in new_kv_handles {
        let l = session
            .kv_layers
            .iter()
            .find(|l| l.layer == layer_idx)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "commit_kv_append(cow)".into(),
                detail: format!("missing KV layer state for layer {layer_idx}"),
            })?;
        staged.push(private_kv_copy(
            host,
            l,
            l.cap,
            Some((cursor, k_new_hid, v_new_hid)),
            wrap_tensor,
        )?);
    }
    for next in staged {
        if let Some(l) = session.kv_layers.iter_mut().find(|l| l.layer == next.layer) {
            *l = next;
        }
    }
    host.record_llm_stat(LlmStatEvent::CowKvWrite);
    Ok(())
}

/// Host-resident PLE n-gram table lookup (0 B GPU VRAM): computes exact 64-bit prime n-gram
/// row indices over `history_ids[..cursor] ++ token_ids`, gathers only the needed rows via
/// `WeightResolver::load_weight_rows_f32`, applies optional scalar scale, and packs into
/// `[seq_len, n_heads * embd_dim]` bytes of `spec.dtype`.
fn gather_ple_embed_bytes(
    resolver: &dyn crate::author::net::WeightResolver,
    role: &str,
    spec: &PleEmbedSpec,
    history_ids: &[u32],
    cursor: usize,
    token_ids: &[u32],
    valid_rows: usize,
) -> AuthorResult<Vec<u8>> {
    let seq_len = token_ids.len();
    let n_heads = spec.num_heads();
    let concat_dim = spec.concat_dim();
    let tail_keep = spec.ngram_size.saturating_sub(1);
    let prefix_len = cursor.min(history_ids.len());
    let tail_start = prefix_len.saturating_sub(tail_keep);
    let mut scratch = history_ids[tail_start..prefix_len].to_vec();
    let mut flat_rows: Vec<usize> = Vec::with_capacity(seq_len * n_heads);
    for (idx, &tok) in token_ids.iter().enumerate() {
        let eff_tok = if idx < valid_rows {
            tok
        } else {
            spec.eos_token_id
        };
        scratch.push(eff_tok);
        let rows = ple_ngram_hash_exact_u64(
            &scratch,
            spec.ngram_size,
            spec.heads_per_ngram,
            spec.eos_token_id,
            &spec.layer_multipliers,
            &spec.head_offsets,
            &spec.head_vocab_sizes,
        );
        flat_rows.extend_from_slice(&rows);
    }
    let mut vals = resolver.load_weight_rows_f32(role, &spec.table, &flat_rows, spec.embd_dim)?;
    if vals.len() != seq_len * concat_dim {
        return Err(AuthorError::InvalidShape {
            op: "Toks::ple_embed".into(),
            detail: format!(
                "PLE table '{}' returned {} elems for seq_len={seq_len}, concat_dim={concat_dim}",
                spec.table,
                vals.len()
            ),
        });
    }
    if let Some(scale_key) = spec.scale_key.as_deref()
        && let Some(scale) = resolver.load_weight_scalar_f32(role, scale_key)?
        && (scale - 1.0_f32).abs() > 1e-7
    {
        for v in &mut vals {
            *v *= scale;
        }
    }
    if valid_rows < seq_len {
        vals[valid_rows * concat_dim..].fill(0.0);
    }
    f32_to_dtype_bytes(&vals, spec.dtype)
}

/// Ensure all QSA indexer key caches & pooled-key caches exist on `session` with `cap >= needed_cap`.
fn ensure_qsa_states_ready<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    qsa_specs: &[RecordedQsaSpec],
    needed_cap: usize,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    for qs in qsa_specs {
        let max_pools = (needed_cap / qs.kpool.max(1)).max(1);
        match session.qsa_states.get_mut(&qs.layer) {
            None => {
                let kc_rec = host
                    .create_zeros(TensorDesc::contiguous(vec![needed_cap, qs.idx_dim], DType::F32))?;
                let pk_rec = match host
                    .create_zeros(TensorDesc::contiguous(vec![max_pools, qs.idx_dim], DType::F32))
                {
                    Ok(r) => r,
                    Err(e) => {
                        host.release_handle(kc_rec.0);
                        return Err(e);
                    }
                };
                session.qsa_states.insert(
                    qs.layer,
                    QsaLayerState {
                        key_cache: wrap_tensor(kc_rec, None),
                        pooled_keys: wrap_tensor(pk_rec, None),
                        cap: needed_cap,
                        idx_dim: qs.idx_dim,
                        kpool: qs.kpool,
                    },
                );
            }
            Some(st) if st.cap < needed_cap => {
                let new_kc = wrap_tensor(
                    host.create_zeros(TensorDesc::contiguous(
                        vec![needed_cap, qs.idx_dim],
                        DType::F32,
                    ))?,
                    None,
                );
                let new_pk = wrap_tensor(
                    host.create_zeros(TensorDesc::contiguous(
                        vec![max_pools, qs.idx_dim],
                        DType::F32,
                    ))?,
                    None,
                );
                let old_kc_bytes = st.cap * qs.idx_dim * 4;
                let old_pk_bytes = (st.cap / qs.kpool.max(1)).max(1) * qs.idx_dim * 4;
                host.copy_device_bytes(
                    new_kc.handle_id(),
                    0,
                    st.key_cache.handle_id(),
                    0,
                    old_kc_bytes,
                )?;
                host.copy_device_bytes(
                    new_pk.handle_id(),
                    0,
                    st.pooled_keys.handle_id(),
                    0,
                    old_pk_bytes,
                )?;
                st.key_cache = new_kc;
                st.pooled_keys = new_pk;
                st.cap = needed_cap;
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Detach any aliased QSA indexer buffers via copy-on-write ONCE before in-place `DeviceDirect`
/// decode or prefill writes.
fn detach_qsa_states_cow<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let mut detach_one = |t: &mut Tensor<'r>| -> AuthorResult<()> {
        if t.interest_count() == 1 && host.is_handle_unaliased(t.handle_id(), 1) {
            return Ok(());
        }
        let desc = t.desc().clone();
        let bytes = usize::try_from(desc.byte_len()?).map_err(|_| AuthorError::InvalidShape {
            op: "detach_qsa_states_cow".into(),
            detail: "QSA cache byte length overflows usize".into(),
        })?;
        let fresh = wrap_tensor(host.create_zeros(desc)?, None);
        host.copy_device_bytes(fresh.handle_id(), 0, t.handle_id(), 0, bytes)?;
        *t = fresh;
        Ok(())
    };
    for st in session.qsa_states.values_mut() {
        detach_one(&mut st.key_cache)?;
        detach_one(&mut st.pooled_keys)?;
    }
    Ok(())
}

/// Ensure all recurrent conv histories & Gated DeltaNet state buffers exist on `session`.
fn ensure_recurrent_states_ready<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    history_specs: &[RecordedHistorySpec],
    gdn_specs: &[RecordedGdnSpec],
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    for hs in history_specs {
        let key = (hs.layer, hs.name);
        if !session.conv_histories.contains_key(&key) {
            let desc = TensorDesc::contiguous(hs.row_shape.clone(), hs.dtype);
            let rec = host.create_zeros(desc)?;
            session.conv_histories.insert(key, wrap_tensor(rec, None));
        }
    }
    for gs in gdn_specs {
        if !session.gdn_states.contains_key(&gs.layer) {
            let desc = TensorDesc::contiguous(vec![1, gs.num_v_heads, gs.head_dim, gs.head_dim], DType::F32);
            let rec = host.create_zeros(desc)?;
            session.gdn_states.insert(gs.layer, wrap_tensor(rec, None));
        }
    }
    Ok(())
}

/// Detach any aliased recurrent conv-history or GDN state buffers on `session` via copy-on-write
/// ONCE so capture-safe single-token decode can update them in-place via `DeviceDirect` with zero
/// per-token external `cuMemcpyDtoDAsync` copies and zero aliasing of sibling forks / prefix cache!
fn detach_recurrent_states_cow<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let mut detach_one = |t: &mut Tensor<'r>| -> AuthorResult<()> {
        if t.interest_count() == 1 && host.is_handle_unaliased(t.handle_id(), 1) {
            return Ok(());
        }
        let desc = t.desc().clone();
        let rank = desc.shape.len();
        let fresh = wrap_tensor(host.create_zeros(desc)?, None);
        let zero_starts = vec![0usize; rank];
        host.write_slice_unpublished(fresh.handle_id(), t.handle_id(), &zero_starts, 1)?;
        *t = fresh;
        Ok(())
    };
    for t in session.conv_histories.values_mut() {
        detach_one(t)?;
    }
    for t in session.gdn_states.values_mut() {
        detach_one(t)?;
    }
    Ok(())
}

/// Detach any aliased KV layer buffers on `session` via copy-on-write ONCE so subsequent
/// capture-safe direct single-token decode steps can scatter directly into `session.kv_layers`
/// with zero full-KV copies and zero aliasing of sibling forks or prefix-cache entries!
fn detach_kv_layers_cow<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let mut detached_any = false;
    for l in &mut session.kv_layers {
        let k_unique = l.k.interest_count() == 1 && host.is_handle_unaliased(l.k.handle_id(), 2);
        let v_unique = l.v.interest_count() == 1 && host.is_handle_unaliased(l.v.handle_id(), 2);
        if k_unique && v_unique {
            continue;
        }
        detached_any = true;
        *l = private_kv_copy(host, l, l.cap, None, wrap_tensor)?;
    }
    if detached_any {
        host.record_llm_stat(LlmStatEvent::CowKvWrite);
    }
    Ok(())
}

/// Record or retrieve the cached `OpGraph` for `(role, model, seq_len, kv_cap, out_len, ...)`.
#[allow(clippy::too_many_arguments)]
fn get_or_record_lm_step(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'_>,
    model: &'static Lm,
    config_digest: [u8; 32],
    seq_len: usize,
    kv_cap: usize,
    out_len: usize,
    needs_logits: bool,
    all_hidden: bool,
    direct_decode: bool,
    direct_decode_argmax: bool,
    snapshot_steps: bool,
    mrope_4d: bool,
    media: Option<&EncodedMediaDevice>,
) -> AuthorResult<Arc<RecordedLmGraph>> {
    let (weights_revision, adapter_digest) = host.weights_revision();
    let cacheable = media.is_none();
    let key = LmBucketKey {
        role: session.role.clone(),
        model_ptr: model.semantic_id(),
        config_digest,
        weights_revision,
        adapter_digest,
        seq_len,
        kv_cap,
        out_len,
        needs_logits,
        all_hidden,
        stateless: false,
        direct_decode,
        direct_decode_argmax,
        snapshot_steps,
        mrope_4d,
        is_draft: false,
    };
    if cacheable {
        if let Some(cached) = session.recorded_buckets.get(&key) {
            host.record_llm_stat(LlmStatEvent::GraphReused);
            return Ok(Arc::clone(cached));
        }
        if let Some(cached) = host.lookup_recorded_lm_graph(&key) {
            session.recorded_buckets.insert(key, Arc::clone(&cached));
            host.record_llm_stat(LlmStatEvent::GraphReused);
            return Ok(cached);
        }
    }

    let pos_shape = if mrope_4d {
        vec![4, seq_len]
    } else {
        vec![seq_len]
    };
    let mut base_names: Vec<String> = vec![
        "tok_ids".into(),
        "pos_ids".into(),
        "out_rows".into(),
        "ordinal".into(),
        "prefix_len".into(),
        "valid_q_len".into(),
    ];
    let mut base_descs_owned: Vec<TensorDesc> = vec![
        TensorDesc::contiguous(vec![seq_len], DType::I32),
        TensorDesc::contiguous(pos_shape, DType::I32),
        TensorDesc::contiguous(vec![out_len], DType::I32),
        TensorDesc::contiguous(vec![seq_len], DType::I32),
        TensorDesc::contiguous(Vec::new(), DType::I64),
        TensorDesc::contiguous(Vec::new(), DType::I64),
    ];
    let kv_len_idx = if direct_decode {
        let idx = base_names.len();
        base_names.push("kv_total_len".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![1], DType::I32));
        Some(idx)
    } else {
        None
    };
    let media_base_idx = base_names.len();
    let mut ds_layers_order: Vec<usize> = Vec::new();
    if let Some(em) = media {
        base_names.push("media_primary".into());
        base_descs_owned.push(em.primary_desc.clone());
        base_names.push("vis_gather_idx".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![seq_len], DType::I32));
        base_names.push("text_mask".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![seq_len, 1], em.act_dtype));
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

    let seq_layout = SeqLayout::new().seg("text", seq_len, SegKind::Causal);
    let slot_configs_owned = host.slot_configs_map().cloned();
    let mut prefix_specs = Vec::new();
    let mut new_kv_specs = Vec::new();
    let mut history_specs = Vec::new();
    let mut gdn_specs = Vec::new();
    let mut qsa_specs = Vec::new();
    let mut ple_specs = Vec::new();
    let mut has_logits = false;
    let mut has_hidden = false;
    let mut logits_dtype = None;
    let mut logits_vocab_len = 0usize;

    let graph = Ops::record_multi_with_context(
        &session.role,
        host.ulysses_rank(),
        &base_descs,
        host.weight_resolver(),
        slot_configs_owned.as_ref(),
        |ops, vals| {
            let toks = if media.is_some() {
                let media_primary = vals[media_base_idx];
                let vis_idx = vals[media_base_idx + 1];
                let text_mask = vals[media_base_idx + 2];
                let mut ds_map = BTreeMap::new();
                for (k, &dst_layer) in ds_layers_order.iter().enumerate() {
                    let raw_ds = vals[media_base_idx + 3 + k];
                    let padded_ds = ops.pad(raw_ds, &[(1, 0), (0, 0)])?;
                    let scattered_ds = ops.gather_rows(padded_ds, vis_idx, 0)?;
                    ds_map.insert(dst_layer, scattered_ds);
                }
                Toks::new_with_media(
                    vals[0],
                    seq_len,
                    Some(media_primary),
                    Some(vis_idx),
                    Some(text_mask),
                    ds_map,
                    ops.input_recorder(),
                )
            } else {
                Toks::new(
                    vals[0],
                    seq_len,
                    None,
                    BTreeMap::new(),
                    ops.input_recorder(),
                )
            };
            let causal_seq = ops.seq(&seq_layout);
            let pos = Pos::new(
                vals[1],
                vals[2],
                vals[3],
                needs_logits,
                all_hidden,
                causal_seq,
                causal_seq,
            );
            let mut kv = if let Some(kvl_i) = kv_len_idx {
                Kv::new_direct_decode(
                    kv_cap,
                    vals[4],
                    vals[5],
                    vals[kvl_i],
                    Some(vals[3]),
                    snapshot_steps,
                    ops.input_recorder(),
                )
            } else {
                Kv::new(false, kv_cap, Some(vals[4]), vals[5], ops.input_recorder())
            };
            let lm_out = (model.forward)(ops, &toks, &pos, &mut kv)?;
            ple_specs = toks.ple_requests();
            let (ps, nkv, hists, gdns, qsas) = kv.into_recorded();
            prefix_specs = ps;
            let mut outs = Vec::new();
            if needs_logits {
                let l = lm_out.logits.ok_or_else(|| AuthorError::InvalidOp {
                    op: "Request::generate".into(),
                    detail: "Lm::forward returned logits = None when Pos::needs_logits() == true"
                        .into(),
                })?;
                logits_vocab_len = ops.desc(l)?.shape.last().copied().unwrap_or(0);
                has_logits = true;
                if direct_decode_argmax {
                    let tok_val = ops.argmax(l)?;
                    logits_dtype = Some(DType::I32);
                    outs.push(tok_val);
                } else {
                    logits_dtype = Some(ops.dtype(l)?);
                    outs.push(l);
                }
            }
            if (!direct_decode || all_hidden) && let Some(h) = lm_out.hidden {
                has_hidden = true;
                outs.push(h);
            }
            for (_layer, k_val, v_val, spec) in nkv {
                new_kv_specs.push(spec);
                outs.push(k_val);
                outs.push(v_val);
            }
            for (hspec, hval) in hists {
                history_specs.push(hspec);
                if !direct_decode {
                    outs.push(hval);
                }
            }
            for (gspec, gval) in gdns {
                gdn_specs.push(gspec);
                if !direct_decode {
                    outs.push(gval);
                }
            }
            for (qspec, qpair) in qsas {
                qsa_specs.push(qspec);
                if !direct_decode
                    && let Some((kc_out, pk_out)) = qpair
                {
                    outs.push(kc_out);
                    outs.push(pk_out);
                }
            }
            Ok(outs)
        },
    )?;

    let recorded = Arc::new(RecordedLmGraph {
        graph,
        prefix_specs,
        new_kv_specs,
        history_specs,
        gdn_specs,
        qsa_specs,
        ple_specs,
        has_logits,
        has_hidden,
        logits_dtype,
        logits_vocab_len,
    });
    if cacheable {
        host.insert_recorded_lm_graph(key.clone(), Arc::clone(&recorded));
        session.recorded_buckets.insert(key, Arc::clone(&recorded));
    }
    host.record_llm_stat(LlmStatEvent::GraphRecorded);
    Ok(recorded)
}

#[inline]
fn can_use_device_argmax(opts: &GenerateOptions, host: &dyn RequestHost) -> bool {
    let greedy = match opts.sampling {
        Sampling::Greedy => true,
        Sampling::Sample { temperature, .. } => temperature == 0.0,
    };
    greedy
        && host.supports_device_argmax()
        && opts.grammar.is_none()
        && !host.has_logit_filter()
        && (opts.penalties.last_n == 0
            || (opts.penalties.presence == 0.0
                && opts.penalties.frequency == 0.0
                && (opts.penalties.repeat - 1.0).abs() <= f32::EPSILON))
}

struct WarmDecodeBindCache {
    fingerprint: GraphFingerprint,
    kv_cap: usize,
    kv_handles: Vec<u64>,
    recurrent_out_handles: Vec<u64>,
    ple_specs: Vec<RecordedPleEmbedSpec>,
    logits_dtype: DType,
    logits_vocab_len: usize,
    argmax: bool,
}

enum FastDecodeResult {
    ArgmaxToken(u32),
    Logits(Vec<f32>),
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

fn decode_fast_argmax_bytes(bytes: &[u8], vocab_len: usize) -> AuthorResult<u32> {
    Ok(decode_fast_argmax_vec(bytes, 1, vocab_len)?[0])
}

fn pack_i32_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn ensure_spec_snaps_ready<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    history_specs: &[RecordedHistorySpec],
    gdn_specs: &[RecordedGdnSpec],
    seq_len: usize,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    for hspec in history_specs {
        let seq_axis = if hspec.row_shape.len() >= 3 { 1 } else { 0 };
        let mut snap_shape = hspec.row_shape.clone();
        snap_shape[seq_axis] = hspec.keep + seq_len;
        let key = (hspec.layer, hspec.name);
        let need_alloc = session
            .spec_conv_snaps
            .get(&key)
            .is_none_or(|t| t.desc().shape != snap_shape || t.desc().dtype != hspec.dtype);
        if need_alloc {
            let desc = TensorDesc::contiguous(snap_shape, hspec.dtype);
            let rec = host.create_zeros(desc)?;
            session.spec_conv_snaps.insert(key, wrap_tensor(rec, None));
        }
    }
    for gspec in gdn_specs {
        let snap_shape = vec![seq_len + 1, gspec.num_v_heads, gspec.head_dim, gspec.head_dim];
        let need_alloc = session
            .spec_gdn_snaps
            .get(&gspec.layer)
            .is_none_or(|t| t.desc().shape != snap_shape || t.desc().dtype != DType::F32);
        if need_alloc {
            let desc = TensorDesc::contiguous(snap_shape, DType::F32);
            let rec = host.create_zeros(desc)?;
            session
                .spec_gdn_snaps
                .insert(gspec.layer, wrap_tensor(rec, None));
        }
    }
    Ok(())
}

/// Restore per-layer conv histories & GDN states from persistent on-device speculative snapshots
/// (`step = 0` restores pre-round state on error/cancel; `step = c` restores post-step-`c` state
/// on rejection rollback in ~0.04 ms without re-running the target trunk!).
fn restore_spec_snaps(
    host: &mut (dyn RequestHost + '_),
    session: &Session<'_>,
    step: usize,
) -> AuthorResult<()> {
    for (&key, hist) in &session.conv_histories {
        let Some(snap) = session.spec_conv_snaps.get(&key) else {
            continue;
        };
        let h_desc = hist.desc();
        let seq_axis = if h_desc.shape.len() >= 3 { 1 } else { 0 };
        let row_elems: usize = h_desc.shape[seq_axis + 1..].iter().product();
        let row_bytes = row_elems * h_desc.dtype.byte_size();
        let keep_bytes = h_desc.shape[seq_axis] * row_bytes;
        host.copy_device_bytes(
            hist.handle_id(),
            0,
            snap.handle_id(),
            step * row_bytes,
            keep_bytes,
        )?;
    }
    for (&layer, gdn) in &session.gdn_states {
        let Some(snap) = session.spec_gdn_snaps.get(&layer) else {
            continue;
        };
        let state_bytes = usize::try_from(gdn.desc().byte_len()?).map_err(|_| {
            AuthorError::InvalidShape {
                op: "restore_spec_snaps".into(),
                detail: "GDN state byte length overflows usize".into(),
            }
        })?;
        host.copy_device_bytes(
            gdn.handle_id(),
            0,
            snap.handle_id(),
            step * state_bytes,
            state_bytes,
        )?;
    }
    Ok(())
}

fn decode_fast_result(
    bytes: &[u8],
    argmax: bool,
    dtype: DType,
    vocab_len: usize,
) -> AuthorResult<FastDecodeResult> {
    if argmax {
        decode_fast_argmax_bytes(bytes, vocab_len).map(FastDecodeResult::ArgmaxToken)
    } else {
        let logits = dtype_bytes_to_f32(bytes, dtype)?;
        if logits.len() != vocab_len {
            return Err(AuthorError::InvalidShape {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("expected {vocab_len} logits, got {}", logits.len()),
            });
        }
        Ok(FastDecodeResult::Logits(logits))
    }
}

/// Capture-safe, zero-per-token-alloc, zero-full-KV-copy single-token CUDA Graph decode step!
///
/// Eligible on CUDA for both pure-KV (`Qwen3`, `Qwen3-VL`) and hybrid KV + GDN/conv-history
/// (`Qwen3.5`) models when every KV layer has `Cache::Full`, `kv_cap % 128 == 0`,
/// `head_dim in {64, 128, 256}`, `BF16/FP16` KV, and unaliased KV buffers.
/// When `use_argmax` is true, appends in-graph `OpKind::Argmax` (`strassen_argmax_f32`) so
/// per-token D2H shrinks from full vocab logits (`~304–496 KB`) to `4 bytes` (`i32` token ID).
#[allow(clippy::too_many_arguments)]
fn try_run_lm_decode_fast<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    config_digest: [u8; 32],
    token_id: u32,
    pos_val: i32,
    mrope_4d: bool,
    cursor: usize,
    use_argmax: bool,
    warm_cache: &mut Option<WarmDecodeBindCache>,
    wrap_tensor: &FWrap,
) -> AuthorResult<Option<FastDecodeResult>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let tok_bytes = (token_id as i32).to_le_bytes();
    let pos_1d = pos_val.to_le_bytes();
    let pos_4d = pack_mrope_1tok_bytes(pos_val);
    let out_row_bytes = 0i32.to_le_bytes();
    let ord_bytes = (cursor as i32).to_le_bytes();
    let pl_bytes = (cursor as i64).to_le_bytes();
    let vq_bytes = 1i64.to_le_bytes();
    let kv_len_bytes = ((cursor + 1) as i32).to_le_bytes();
    let pos_slice: &[u8] = if mrope_4d { &pos_4d } else { &pos_1d };

    // Ultra-fast warm replay for pure-KV and unaliased hybrid recurrent/QSA/PLE models: zero
    // HashMap/BTreeMap/OpGraph/String rebuilds and zero per-token recurrent DeviceBuf churn!
    let recurrent_unaliased = session
        .conv_histories
        .values()
        .all(|t| t.interest_count() == 1 && host.is_handle_unaliased(t.handle_id(), 1))
        && session
            .gdn_states
            .values()
            .all(|t| t.interest_count() == 1 && host.is_handle_unaliased(t.handle_id(), 1))
        && session.qsa_states.values().all(|q| {
            q.key_cache.interest_count() == 1
                && host.is_handle_unaliased(q.key_cache.handle_id(), 1)
                && q.pooled_keys.interest_count() == 1
                && host.is_handle_unaliased(q.pooled_keys.handle_id(), 1)
        });
    if recurrent_unaliased
        && let Some(cache) = warm_cache.as_ref()
        && cache.argmax == use_argmax
        && cursor + 1 <= cache.kv_cap
        && cache.recurrent_out_handles.is_empty()
        && cache.kv_handles.len()
            == session.kv_layers.len() * 2
                + session.conv_histories.len()
                + session.gdn_states.len()
                + session.qsa_states.len() * 2
    {
        let mut ple_bufs: Vec<Vec<u8>> = Vec::with_capacity(cache.ple_specs.len());
        for ps in &cache.ple_specs {
            ple_bufs.push(gather_ple_embed_bytes(
                host.weight_resolver(),
                &session.role,
                &ps.spec,
                session.history.ids(),
                cursor,
                &[token_id],
                1,
            )?);
        }
        let mut host_inputs: Vec<&[u8]> = Vec::with_capacity(7 + ple_bufs.len());
        host_inputs.push(&tok_bytes);
        host_inputs.push(pos_slice);
        host_inputs.push(&out_row_bytes);
        host_inputs.push(&ord_bytes);
        host_inputs.push(&pl_bytes);
        host_inputs.push(&vq_bytes);
        host_inputs.push(&kv_len_bytes);
        for b in &ple_bufs {
            host_inputs.push(b.as_slice());
        }
        let replay = host
            .try_replay_warm_decode_graph(
                cache.fingerprint,
                &host_inputs,
                &cache.kv_handles,
                &[],
                &[],
            )
            .and_then(|bytes| {
                bytes
                    .map(|raw| {
                        decode_fast_result(
                            &raw,
                            cache.argmax,
                            cache.logits_dtype,
                            cache.logits_vocab_len,
                        )
                    })
                    .transpose()
            });
        match replay {
            Ok(Some(result)) => {
                host.record_llm_stat(LlmStatEvent::GraphReused);
                host.record_llm_stat(LlmStatEvent::InPlaceKvWrite);
                return Ok(Some(result));
            }
            Ok(None) => {} // No launch; use normal graph dispatch below.
            Err(err) => {
                *warm_cache = None;
                session.invalidate_materialization();
                host.reclaim_dropped_handles();
                return Err(err);
            }
        }
    }

    if !host.is_cuda_host() || session.kv_layers.is_empty() {
        *warm_cache = None;
        return Ok(None);
    }
    let all_eligible = session.kv_layers.iter().all(|l| {
        matches!(l.cache, Cache::Full)
            && matches!(l.head_dim, 64 | 128 | 256)
            && matches!(l.dtype, DType::Bf16 | DType::Fp16)
    });
    if !all_eligible {
        *warm_cache = None;
        return Ok(None);
    }

    let needed_cap = kv_bucket_capacity(cursor + 1);
    let current_cap = session.kv_layers.first().map_or(needed_cap, |l| l.cap);
    let target_cap = current_cap.max(needed_cap);
    if !target_cap.is_multiple_of(128) {
        *warm_cache = None;
        return Ok(None);
    }

    let recorded = get_or_record_lm_step(
        host,
        session,
        model,
        config_digest,
        1,
        target_cap,
        1,
        true,
        false,
        true,
        use_argmax,
        false,
        mrope_4d,
        None,
    )?;

    if !recorded.new_kv_specs.is_empty() || !recorded.has_logits {
        *warm_cache = None;
        return Ok(None);
    }

    ensure_kv_layers_ready(
        host,
        session,
        &recorded.prefix_specs,
        target_cap,
        wrap_tensor,
    )?;
    ensure_recurrent_states_ready(
        host,
        session,
        &recorded.history_specs,
        &recorded.gdn_specs,
        wrap_tensor,
    )?;
    ensure_qsa_states_ready(
        host,
        session,
        &recorded.qsa_specs,
        target_cap,
        wrap_tensor,
    )?;
    // Guarantee every KV, recurrent, & QSA buffer is unaliased (detaching COW once after fork or
    // prefix-restore) so in-place `DeviceDirect` writes never mutate sibling/cached prefixes!
    detach_kv_layers_cow(host, session, wrap_tensor)?;
    detach_recurrent_states_cow(host, session, wrap_tensor)?;
    detach_qsa_states_cow(host, session, wrap_tensor)?;

    // In-place `DeviceDirect` decode mutates KV, recurrent, & QSA state buffers directly on GPU;
    // if any buffer was placed on `HostRamTier` under a tight VRAM cap, fall back cleanly to the
    // non-direct path so updates are committed explicitly into host-RAM tier rather than dropped.
    let all_direct_cuda_resident = session.kv_layers.iter().all(|l| {
        host.is_handle_cuda_resident(l.k.handle_id())
            && host.is_handle_cuda_resident(l.v.handle_id())
    }) && session
        .conv_histories
        .values()
        .all(|t| host.is_handle_cuda_resident(t.handle_id()))
        && session
            .gdn_states
            .values()
            .all(|t| host.is_handle_cuda_resident(t.handle_id()))
        && session.qsa_states.values().all(|q| {
            host.is_handle_cuda_resident(q.key_cache.handle_id())
                && host.is_handle_cuda_resident(q.pooled_keys.handle_id())
        });
    if !all_direct_cuda_resident {
        *warm_cache = None;
        return Ok(None);
    }

    let mut ple_bufs: Vec<Vec<u8>> = Vec::with_capacity(recorded.ple_specs.len());
    for ps in &recorded.ple_specs {
        ple_bufs.push(gather_ple_embed_bytes(
            host.weight_resolver(),
            &session.role,
            &ps.spec,
            session.history.ids(),
            cursor,
            &[token_id],
            1,
        )?);
    }

    let mut fast_inputs = Vec::with_capacity(recorded.graph.inputs.len());
    fast_inputs.push(FastGraphInput::Host(&tok_bytes));
    fast_inputs.push(FastGraphInput::Host(pos_slice));
    fast_inputs.push(FastGraphInput::Host(&out_row_bytes));
    fast_inputs.push(FastGraphInput::Host(&ord_bytes));
    fast_inputs.push(FastGraphInput::Host(&pl_bytes));
    fast_inputs.push(FastGraphInput::Host(&vq_bytes));
    fast_inputs.push(FastGraphInput::Host(&kv_len_bytes));

    let mut direct_handles = Vec::with_capacity(recorded.graph.inputs.len().saturating_sub(7));
    let mut ple_ordered_specs = Vec::with_capacity(recorded.ple_specs.len());
    for &vid in &recorded.graph.inputs[7..] {
        let name = recorded
            .graph
            .values
            .get(vid.index())
            .map(|v| v.name.as_str())
            .unwrap_or("");
        if let Some(rest) = name.strip_prefix("kv_k_") {
            let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("malformed KV input name '{name}'"),
            })?;
            let l = session
                .kv_layers
                .iter()
                .find(|l| l.layer == layer_idx)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("missing KV layer {layer_idx}"),
                })?;
            let hid = l.k.handle_id();
            direct_handles.push(hid);
            fast_inputs.push(FastGraphInput::DeviceDirect(hid));
        } else if let Some(rest) = name.strip_prefix("kv_v_") {
            let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("malformed KV input name '{name}'"),
            })?;
            let l = session
                .kv_layers
                .iter()
                .find(|l| l.layer == layer_idx)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("missing KV layer {layer_idx}"),
                })?;
            let hid = l.v.handle_id();
            direct_handles.push(hid);
            fast_inputs.push(FastGraphInput::DeviceDirect(hid));
        } else if let Some(rest) = name.strip_prefix("hist_") {
            let (layer_str, hist_name) =
                rest.split_once('_').ok_or_else(|| AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("malformed conv history input name '{name}'"),
                })?;
            let layer_idx: usize = layer_str.parse().map_err(|_| AuthorError::InvalidOp {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("malformed conv history layer '{name}'"),
            })?;
            let (_, t) = session
                .conv_histories
                .iter()
                .find(|&(&(l, n), _)| l == layer_idx && n == hist_name)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("missing conv history state ({layer_idx}, '{hist_name}')"),
                })?;
            let hid = t.handle_id();
            direct_handles.push(hid);
            fast_inputs.push(FastGraphInput::DeviceDirect(hid));
        } else if let Some(rest) = name.strip_prefix("gdn_state_") {
            let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("malformed GDN state input name '{name}'"),
            })?;
            let t = session.gdn_states.get(&layer_idx).ok_or_else(|| {
                AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("missing GDN state for layer {layer_idx}"),
                }
            })?;
            let hid = t.handle_id();
            direct_handles.push(hid);
            fast_inputs.push(FastGraphInput::DeviceDirect(hid));
        } else if let Some(rest) = name.strip_prefix("qsa_kc_") {
            let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("malformed QSA key_cache input name '{name}'"),
            })?;
            let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("missing QSA state for layer {layer_idx}"),
                }
            })?;
            let hid = q.key_cache.handle_id();
            direct_handles.push(hid);
            fast_inputs.push(FastGraphInput::DeviceDirect(hid));
        } else if let Some(rest) = name.strip_prefix("qsa_pk_") {
            let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                op: "try_run_lm_decode_fast".into(),
                detail: format!("malformed QSA pooled_keys input name '{name}'"),
            })?;
            let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                AuthorError::InvalidOp {
                    op: "try_run_lm_decode_fast".into(),
                    detail: format!("missing QSA state for layer {layer_idx}"),
                }
            })?;
            let hid = q.pooled_keys.handle_id();
            direct_handles.push(hid);
            fast_inputs.push(FastGraphInput::DeviceDirect(hid));
        } else if let Some(pidx) = recorded.ple_specs.iter().position(|p| p.name == name) {
            ple_ordered_specs.push(recorded.ple_specs[pidx].clone());
            fast_inputs.push(FastGraphInput::Host(ple_bufs[pidx].as_slice()));
        } else {
            *warm_cache = None;
            return Ok(None);
        }
    }

    let has_recurrent_direct = !session.conv_histories.is_empty()
        || !session.gdn_states.is_empty()
        || !session.qsa_states.is_empty();
    let (out_bytes, dev_outs) =
        match host.run_graph_fast_mixed_outputs(&recorded.graph, &fast_inputs) {
            Ok(res) => res,
            Err(err) => {
                *warm_cache = None;
                if has_recurrent_direct {
                    session.invalidate_materialization();
                    host.reclaim_dropped_handles();
                }
                return Err(err);
            }
        };
    if !dev_outs.is_empty() {
        let actual_len = dev_outs.len();
        for rec in dev_outs {
            host.release_handle(rec.0);
        }
        *warm_cache = None;
        if has_recurrent_direct {
            session.invalidate_materialization();
            host.reclaim_dropped_handles();
        }
        return Err(AuthorError::InvalidOp {
            op: "try_run_lm_decode_fast".into(),
            detail: format!(
                "direct in-place fast decode produced {actual_len} unexpected device outputs"
            ),
        });
    }
    // Direct in-place dispatch wrote recurrent state in place on hybrid models,
    // while pure-KV scatter wrote only the uncommitted tail of unaliased KV.
    // Validate the host result before caching the warm binding; on error, retire
    // any mutated recurrent materialization while preserving committed history.
    let logits_dt = recorded.logits_dtype.unwrap_or(DType::Bf16);
    let result = match decode_fast_result(
        &out_bytes,
        use_argmax,
        logits_dt,
        recorded.logits_vocab_len,
    ) {
        Ok(result) => result,
        Err(err) => {
            *warm_cache = None;
            if has_recurrent_direct {
                session.invalidate_materialization();
                host.reclaim_dropped_handles();
            }
            return Err(err);
        }
    };
    *warm_cache = Some(WarmDecodeBindCache {
        fingerprint: recorded.graph.fingerprint,
        kv_cap: target_cap,
        kv_handles: direct_handles,
        recurrent_out_handles: Vec::new(),
        ple_specs: ple_ordered_specs,
        logits_dtype: logits_dt,
        logits_vocab_len: recorded.logits_vocab_len,
        argmax: use_argmax,
    });
    host.record_llm_stat(LlmStatEvent::InPlaceKvWrite);
    Ok(Some(result))
}

struct LmStepOutput<'r> {
    logits: Option<Vec<f32>>,
    argmax_tokens: Option<Vec<u32>>,
    hidden: Option<Tensor<'r>>,
    used_direct: bool,
}

type PreRecurrentBackup<'r> = (
    BTreeMap<(usize, &'static str), Tensor<'r>>,
    BTreeMap<usize, Tensor<'r>>,
);

/// Run one recorded prefill, decode, or speculative verification forward step (`seq_len` input
/// tokens starting at `cursor`), committing KV + recurrent conv/GDN states cleanly and returning
/// F32 logits (or in-graph argmax tokens for `out_rows`) plus optional device-resident hidden carry!
#[allow(clippy::too_many_arguments)]
fn run_lm_forward_step<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    config_digest: [u8; 32],
    token_ids: &[u32],
    positions: &[i32],
    mrope_4d: bool,
    cursor: usize,
    out_rows: &[i32],
    valid_rows_override: Option<usize>,
    needs_logits: bool,
    all_hidden: bool,
    keep_hidden: bool,
    snapshot_steps: bool,
    use_argmax: bool,
    media: Option<&EncodedMediaDevice>,
    pre_recurrent_backup: Option<&mut Option<PreRecurrentBackup<'r>>>,
    wrap_tensor: &FWrap,
) -> AuthorResult<LmStepOutput<'r>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let seq_len = token_ids.len();
    if seq_len == 0 {
        return Err(AuthorError::InvalidOp {
            op: "run_lm_forward_step".into(),
            detail: "cannot evaluate 0 tokens".into(),
        });
    }
    let valid_rows = valid_rows_override.unwrap_or(seq_len).min(seq_len);
    let needed_cap = kv_bucket_capacity(cursor + seq_len);
    let current_cap = session.kv_layers.first().map_or(needed_cap, |l| l.cap);
    let target_cap = current_cap.max(needed_cap);

    let eff_out_rows: Vec<i32> = if out_rows.is_empty() {
        vec![(valid_rows.saturating_sub(1)) as i32]
    } else {
        out_rows.to_vec()
    };

    // Zero-VMM-alloc direct in-place CUDA path for prefill (`pp512`/`pp2048`), headless chunk
    // prefill, AND capture-safe `M <= 8` speculative verification (`cr-445`)!
    let kv_layers_eligible = session.kv_layers.iter().all(|l| {
        matches!(l.cache, Cache::Full)
            && matches!(l.head_dim, 64 | 128 | 256)
            && matches!(l.dtype, DType::Bf16 | DType::Fp16)
    });
    let try_direct = host.is_cuda_host()
        && media.is_none()
        && valid_rows == seq_len
        && target_cap.is_multiple_of(128)
        && kv_layers_eligible
        && (all_hidden || !keep_hidden)
        && (!keep_hidden || needs_logits);
    if try_direct {
        let eff_argmax = use_argmax && needs_logits;
        let recorded = get_or_record_lm_step(
            host,
            session,
            model,
            config_digest,
            seq_len,
            target_cap,
            eff_out_rows.len(),
            needs_logits,
            all_hidden,
            true,
            eff_argmax,
            snapshot_steps,
            mrope_4d,
            None,
        )?;
        let specs_eligible = recorded.new_kv_specs.is_empty()
            && recorded.prefix_specs.iter().all(|s| {
                matches!(s.cache, Cache::Full)
                    && matches!(s.head_dim, 64 | 128 | 256)
                    && matches!(s.dtype, DType::Bf16 | DType::Fp16)
            })
            && recorded.graph.inputs[7..].iter().all(|&vid| {
                let name = recorded
                    .graph
                    .values
                    .get(vid.index())
                    .map(|v| v.name.as_str())
                    .unwrap_or("");
                name.starts_with("kv_k_")
                    || name.starts_with("kv_v_")
                    || name.starts_with("hist_")
                    || name.starts_with("gdn_state_")
                    || name.starts_with("qsa_kc_")
                    || name.starts_with("qsa_pk_")
                    || name.starts_with("ple_emb_")
                    || name.starts_with("conv_snap_")
                    || name.starts_with("gdn_snap_")
            });
        if specs_eligible {
            ensure_kv_layers_ready(
                host,
                session,
                &recorded.prefix_specs,
                target_cap,
                wrap_tensor,
            )?;
            ensure_recurrent_states_ready(
                host,
                session,
                &recorded.history_specs,
                &recorded.gdn_specs,
                wrap_tensor,
            )?;
            ensure_qsa_states_ready(
                host,
                session,
                &recorded.qsa_specs,
                target_cap,
                wrap_tensor,
            )?;
            if snapshot_steps {
                ensure_spec_snaps_ready(
                    host,
                    session,
                    &recorded.history_specs,
                    &recorded.gdn_specs,
                    seq_len,
                    wrap_tensor,
                )?;
            }
            detach_kv_layers_cow(host, session, wrap_tensor)?;
            detach_recurrent_states_cow(host, session, wrap_tensor)?;
            detach_qsa_states_cow(host, session, wrap_tensor)?;

            let all_direct_cuda_resident = session.kv_layers.iter().all(|l| {
                host.is_handle_cuda_resident(l.k.handle_id())
                    && host.is_handle_cuda_resident(l.v.handle_id())
            }) && session
                .conv_histories
                .values()
                .all(|t| host.is_handle_cuda_resident(t.handle_id()))
                && session
                    .gdn_states
                    .values()
                    .all(|t| host.is_handle_cuda_resident(t.handle_id()))
                && session.qsa_states.values().all(|q| {
                    host.is_handle_cuda_resident(q.key_cache.handle_id())
                        && host.is_handle_cuda_resident(q.pooled_keys.handle_id())
                })
                && (!snapshot_steps
                    || (session
                        .spec_conv_snaps
                        .values()
                        .all(|t| host.is_handle_cuda_resident(t.handle_id()))
                        && session
                            .spec_gdn_snaps
                            .values()
                            .all(|t| host.is_handle_cuda_resident(t.handle_id()))));

            if all_direct_cuda_resident {
            let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
            let ord_i32: Vec<i32> = (0..seq_len).map(|i| (cursor + i) as i32).collect();
            let ids_bytes = pack_i32_le_bytes(&ids_i32);
            let pos_bytes = pack_i32_le_bytes(positions);
            let out_row_bytes = pack_i32_le_bytes(&eff_out_rows);
            let ord_bytes = pack_i32_le_bytes(&ord_i32);
            let pl_bytes = (cursor as i64).to_le_bytes();
            let vq_bytes = (valid_rows as i64).to_le_bytes();
            let kv_len_bytes = ((cursor + valid_rows) as i32).to_le_bytes();
            let mut ple_bufs: Vec<Vec<u8>> = Vec::with_capacity(recorded.ple_specs.len());
            for ps in &recorded.ple_specs {
                ple_bufs.push(gather_ple_embed_bytes(
                    host.weight_resolver(),
                    &session.role,
                    &ps.spec,
                    session.history.ids(),
                    cursor,
                    token_ids,
                    valid_rows,
                )?);
            }

            let mut fast_inputs = Vec::with_capacity(recorded.graph.inputs.len());
            fast_inputs.push(FastGraphInput::Host(&ids_bytes));
            fast_inputs.push(FastGraphInput::Host(&pos_bytes));
            fast_inputs.push(FastGraphInput::Host(&out_row_bytes));
            fast_inputs.push(FastGraphInput::Host(&ord_bytes));
            fast_inputs.push(FastGraphInput::Host(&pl_bytes));
            fast_inputs.push(FastGraphInput::Host(&vq_bytes));
            fast_inputs.push(FastGraphInput::Host(&kv_len_bytes));

            for &vid in &recorded.graph.inputs[7..] {
                let name = recorded
                    .graph
                    .values
                    .get(vid.index())
                    .map(|v| v.name.as_str())
                    .unwrap_or("");
                if let Some(rest) = name.strip_prefix("kv_k_") {
                    let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed KV input name '{name}'"),
                    })?;
                    let l = session
                        .kv_layers
                        .iter()
                        .find(|l| l.layer == layer_idx)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing KV layer {layer_idx}"),
                        })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(l.k.handle_id()));
                } else if let Some(rest) = name.strip_prefix("kv_v_") {
                    let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed KV input name '{name}'"),
                    })?;
                    let l = session
                        .kv_layers
                        .iter()
                        .find(|l| l.layer == layer_idx)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing KV layer {layer_idx}"),
                        })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(l.v.handle_id()));
                } else if let Some(rest) = name.strip_prefix("hist_") {
                    let (layer_str, hist_name) =
                        rest.split_once('_').ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("malformed conv history input name '{name}'"),
                        })?;
                    let layer_idx: usize = layer_str.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed conv history layer '{name}'"),
                    })?;
                    let (_, t) = session
                        .conv_histories
                        .iter()
                        .find(|&(&(l, n), _)| l == layer_idx && n == hist_name)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!(
                                "missing conv history state ({layer_idx}, '{hist_name}')"
                            ),
                        })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(t.handle_id()));
                } else if let Some(rest) = name.strip_prefix("gdn_state_") {
                    let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed GDN state input name '{name}'"),
                    })?;
                    let t = session.gdn_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing GDN state for layer {layer_idx}"),
                        }
                    })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(t.handle_id()));
                } else if let Some(rest) = name.strip_prefix("qsa_kc_") {
                    let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed QSA key_cache input name '{name}'"),
                    })?;
                    let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing QSA state for layer {layer_idx}"),
                        }
                    })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(q.key_cache.handle_id()));
                } else if let Some(rest) = name.strip_prefix("qsa_pk_") {
                    let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed QSA pooled_keys input name '{name}'"),
                    })?;
                    let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing QSA state for layer {layer_idx}"),
                        }
                    })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(q.pooled_keys.handle_id()));
                } else if let Some(pidx) = recorded.ple_specs.iter().position(|p| p.name == name) {
                    fast_inputs.push(FastGraphInput::Host(ple_bufs[pidx].as_slice()));
                } else if let Some(rest) = name.strip_prefix("conv_snap_") {
                    let (layer_str, hist_name) =
                        rest.split_once('_').ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("malformed conv snap input name '{name}'"),
                        })?;
                    let layer_idx: usize = layer_str.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed conv snap layer '{name}'"),
                    })?;
                    let (_, t) = session
                        .spec_conv_snaps
                        .iter()
                        .find(|&(&(l, n), _)| l == layer_idx && n == hist_name)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing conv snap ({layer_idx}, '{hist_name}')"),
                        })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(t.handle_id()));
                } else if let Some(rest) = name.strip_prefix("gdn_snap_") {
                    let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed GDN snap input name '{name}'"),
                    })?;
                    let t = session.spec_gdn_snaps.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_lm_forward_step".into(),
                            detail: format!("missing GDN snap for layer {layer_idx}"),
                        }
                    })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(t.handle_id()));
                }
            }

            let (out_bytes, mut dev_outs) = host.run_graph_fast_mixed_outputs_with_capture(
                &recorded.graph,
                &fast_inputs,
                seq_len <= 8,
            )?;
            let hidden_out = if recorded.has_hidden {
                let rec = dev_outs.drain(..1).next();
                match rec {
                    Some(r) if keep_hidden => Some(wrap_tensor(r, None)),
                    Some(r) => {
                        host.release_handle(r.0);
                        None
                    }
                    None => None,
                }
            } else {
                None
            };
            for extra in dev_outs {
                host.release_handle(extra.0);
            }
            host.record_llm_stat(LlmStatEvent::InPlaceKvWrite);
            let (logits, argmax_tokens) = if recorded.has_logits {
                if eff_argmax {
                    let toks = decode_fast_argmax_vec(
                        &out_bytes,
                        eff_out_rows.len(),
                        recorded.logits_vocab_len,
                    )?;
                    (None, Some(toks))
                } else {
                    let dt = recorded.logits_dtype.unwrap_or(DType::Bf16);
                    (Some(dtype_bytes_to_f32(&out_bytes, dt)?), None)
                }
            } else {
                (None, None)
            };
            host.reclaim_dropped_handles();
            return Ok(LmStepOutput {
                logits,
                argmax_tokens,
                hidden: hidden_out,
                used_direct: true,
            });
            }
        }
    }

    // Entering the non-direct fallback path (either `!try_direct`, `!specs_eligible`, or
    // `!all_direct_cuda_resident` under host-RAM spill): capture pre-step conv/GDN handles BEFORE
    // executing the forward graph so speculative rejection/cancel/error repair can ALWAYS restore
    // exact pre-round recurrent state (`cr-454`).
    if let Some(slot) = pre_recurrent_backup
        && slot.is_none()
        && (!session.conv_histories.is_empty() || !session.gdn_states.is_empty())
    {
        *slot = Some((
            session.conv_histories.clone(),
            session.gdn_states.clone(),
        ));
    }

    let recorded = get_or_record_lm_step(
        host,
        session,
        model,
        config_digest,
        seq_len,
        target_cap,
        eff_out_rows.len(),
        needs_logits,
        all_hidden,
        false,
        false,
        false,
        mrope_4d,
        media,
    )?;

    ensure_kv_layers_ready(
        host,
        session,
        &recorded.prefix_specs,
        target_cap,
        wrap_tensor,
    )?;
    ensure_recurrent_states_ready(
        host,
        session,
        &recorded.history_specs,
        &recorded.gdn_specs,
        wrap_tensor,
    )?;
    ensure_qsa_states_ready(
        host,
        session,
        &recorded.qsa_specs,
        target_cap,
        wrap_tensor,
    )?;

    let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let pos_shape = if mrope_4d {
        vec![4, seq_len]
    } else {
        vec![seq_len]
    };
    let ord_i32: Vec<i32> = (0..seq_len)
        .map(|i| {
            if i < valid_rows {
                (cursor + i) as i32
            } else {
                -1
            }
        })
        .collect();

    let mut ephemeral = Vec::new();
    let mut in_handles = Vec::with_capacity(recorded.graph.inputs.len());
    let bind_res: AuthorResult<()> = (|| {
        for (shape, data) in [
            (vec![seq_len], ids_i32.as_slice()),
            (pos_shape, positions),
            (vec![eff_out_rows.len()], eff_out_rows.as_slice()),
            (vec![seq_len], ord_i32.as_slice()),
        ] {
            let (hid, _, _) = import_i32_vec(host, shape, data)?;
            ephemeral.push(hid);
            in_handles.push(hid);
        }
        let (pl_hid, _, _) = host.create_scalar_i64(cursor as i64)?;
        ephemeral.push(pl_hid);
        in_handles.push(pl_hid);
        let (vq_hid, _, _) = host.create_scalar_i64(valid_rows as i64)?;
        ephemeral.push(vq_hid);
        in_handles.push(vq_hid);

        let mut dyn_start = 6usize;
        if let Some(em) = media {
            in_handles.push(em.primary_handle);
            let (vg_hid, _, _) = import_i32_vec(host, vec![seq_len], &em.vis_gather_idx)?;
            ephemeral.push(vg_hid);
            in_handles.push(vg_hid);
            let tm_ht = HostTensor::from_raw(
                TensorDesc::contiguous(vec![seq_len, 1], em.act_dtype),
                em.text_mask_bytes.clone(),
            )?;
            let (tm_hid, _, _) = host.import_host_tensor(tm_ht)?;
            ephemeral.push(tm_hid);
            in_handles.push(tm_hid);
            for (_, &(ds_hid, _)) in &em.deepstack {
                in_handles.push(ds_hid);
            }
            dyn_start += 3 + em.deepstack.len();
        }

        // Bind any dynamically appended inputs in exact order of `recorded.graph.inputs[dyn_start..]`.
        for &vid in &recorded.graph.inputs[dyn_start..] {
            let name = recorded
                .graph
                .values
                .get(vid.index())
                .map(|v| v.name.as_str())
                .unwrap_or("");
            if let Some(rest) = name.strip_prefix("kv_k_") {
                let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("malformed KV input name '{name}'"),
                })?;
                let l = session
                    .kv_layers
                    .iter()
                    .find(|l| l.layer == layer_idx)
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("missing KV layer {layer_idx}"),
                    })?;
                in_handles.push(l.k.handle_id());
            } else if let Some(rest) = name.strip_prefix("kv_v_") {
                let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("malformed KV input name '{name}'"),
                })?;
                let l = session
                    .kv_layers
                    .iter()
                    .find(|l| l.layer == layer_idx)
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("missing KV layer {layer_idx}"),
                    })?;
                in_handles.push(l.v.handle_id());
            } else if let Some(rest) = name.strip_prefix("hist_") {
                let (layer_str, hist_name) =
                    rest.split_once('_').ok_or_else(|| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("malformed conv history input name '{name}'"),
                    })?;
                let layer_idx: usize = layer_str.parse().map_err(|_| AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("malformed conv history layer '{name}'"),
                })?;
                let t = session
                    .conv_histories
                    .iter()
                    .find(|&(&(l, n), _)| l == layer_idx && n == hist_name)
                    .map(|(_, t)| t)
                    .ok_or_else(|| AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("missing conv history state ({layer_idx}, '{hist_name}')"),
                    })?;
                in_handles.push(t.handle_id());
            } else if let Some(rest) = name.strip_prefix("gdn_state_") {
                let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("malformed GDN state input name '{name}'"),
                })?;
                let t = session.gdn_states.get(&layer_idx).ok_or_else(|| {
                    AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("missing GDN state for layer {layer_idx}"),
                    }
                })?;
                in_handles.push(t.handle_id());
            } else if let Some(rest) = name.strip_prefix("qsa_kc_") {
                let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("malformed QSA key_cache input name '{name}'"),
                })?;
                let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                    AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("missing QSA state for layer {layer_idx}"),
                    }
                })?;
                in_handles.push(q.key_cache.handle_id());
            } else if let Some(rest) = name.strip_prefix("qsa_pk_") {
                let layer_idx: usize = rest.parse().map_err(|_| AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("malformed QSA pooled_keys input name '{name}'"),
                })?;
                let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                    AuthorError::InvalidOp {
                        op: "run_lm_forward_step".into(),
                        detail: format!("missing QSA state for layer {layer_idx}"),
                    }
                })?;
                in_handles.push(q.pooled_keys.handle_id());
            } else if let Some(ps) = recorded.ple_specs.iter().find(|p| p.name == name) {
                let raw = gather_ple_embed_bytes(
                    host.weight_resolver(),
                    &session.role,
                    &ps.spec,
                    session.history.ids(),
                    cursor,
                    token_ids,
                    valid_rows,
                )?;
                let ht = HostTensor::from_raw(
                    TensorDesc::contiguous(vec![seq_len, ps.spec.concat_dim()], ps.spec.dtype),
                    raw,
                )?;
                let (phid, _, _) = host.import_host_tensor(ht)?;
                ephemeral.push(phid);
                in_handles.push(phid);
            } else if let Some(rest) = name.strip_prefix("tok_window_") {
                let k: usize = rest
                    .split('_')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                let mut win = vec![-1i32; seq_len * k];
                let hist_ids = session.history.ids();
                for r in 0..seq_len {
                    for j in 0..k {
                        if r >= j {
                            win[r * k + j] = ids_i32[r - j];
                        } else if cursor + r >= j {
                            let hidx = cursor + r - j;
                            if let Some(&prev) = hist_ids.get(hidx) {
                                win[r * k + j] = prev as i32;
                            }
                        }
                    }
                }
                let (whid, _, _) = import_i32_vec(host, vec![seq_len, k], &win)?;
                ephemeral.push(whid);
                in_handles.push(whid);
            } else {
                return Err(AuthorError::InvalidOp {
                    op: "run_lm_forward_step".into(),
                    detail: format!("unexpected dynamic LM input '{name}'"),
                });
            }
        }
        Ok(())
    })();
    if let Err(err) = bind_res {
        for eh in ephemeral {
            host.release_handle(eh);
        }
        return Err(err);
    }

    let outs_res = host.run_graph_handles(&recorded.graph, &in_handles);
    for eh in ephemeral {
        host.release_handle(eh);
    }
    let outs = outs_res?;

    // Unpack outputs: [logits?, hidden?, new_k_0, new_v_0, ..., hist_0, ..., gdn_0, ...].
    let mut out_cursor = 0usize;
    let logits_hid = if recorded.has_logits {
        let h = outs[out_cursor].0;
        out_cursor += 1;
        Some(h)
    } else {
        None
    };
    let hidden_rec = if recorded.has_hidden {
        let rec = outs[out_cursor].clone();
        out_cursor += 1;
        Some(rec)
    } else {
        None
    };

    let mut new_kv = Vec::with_capacity(recorded.new_kv_specs.len());
    for spec in &recorded.new_kv_specs {
        let k_hid = outs[out_cursor].0;
        let v_hid = outs[out_cursor + 1].0;
        out_cursor += 2;
        new_kv.push((spec.layer, k_hid, v_hid));
    }

    let mut new_hists = Vec::with_capacity(recorded.history_specs.len());
    for hspec in &recorded.history_specs {
        let rec = outs[out_cursor].clone();
        out_cursor += 1;
        new_hists.push(((hspec.layer, hspec.name), rec));
    }

    let mut new_gdns = Vec::with_capacity(recorded.gdn_specs.len());
    for gspec in &recorded.gdn_specs {
        let rec = outs[out_cursor].clone();
        out_cursor += 1;
        new_gdns.push((gspec.layer, rec));
    }

    let mut new_qsas = Vec::with_capacity(recorded.qsa_specs.len());
    for qspec in &recorded.qsa_specs {
        let kc_rec = outs[out_cursor].clone();
        let pk_rec = outs[out_cursor + 1].clone();
        out_cursor += 2;
        new_qsas.push((qspec.clone(), kc_rec, pk_rec));
    }

    // Readback logits BEFORE releasing handles, and commit KV + recurrent states atomically!
    let logits_f32 = match logits_hid {
        Some(lhid) => {
            let ht = host.readback_handle(lhid)?;
            Some(ht.to_f32()?)
        }
        None => None,
    };

    let commit_res = commit_kv_append(host, session, cursor, &new_kv, wrap_tensor);

    // Release temporary step outputs (logits, unused hidden, new_k/new_v slices).
    if let Some(h) = logits_hid {
        host.release_handle(h);
    }
    let hidden_out = match hidden_rec {
        Some(rec) if keep_hidden => Some(wrap_tensor(rec, None)),
        Some(rec) => {
            host.release_handle(rec.0);
            None
        }
        None => None,
    };
    for &(_, kh, vh) in &new_kv {
        host.release_handle(kh);
        host.release_handle(vh);
    }

    if let Err(e) = commit_res {
        for (_, rec) in new_hists {
            host.release_handle(rec.0);
        }
        for (_, rec) in new_gdns {
            host.release_handle(rec.0);
        }
        for (_, kc_rec, pk_rec) in new_qsas {
            host.release_handle(kc_rec.0);
            host.release_handle(pk_rec.0);
        }
        host.reclaim_dropped_handles();
        return Err(e);
    }

    // Commit updated conv histories, GDN matrices, & QSA caches (immutable device handles, zero copy!).
    for (key, rec) in new_hists {
        session.conv_histories.insert(key, wrap_tensor(rec, None));
    }
    for (layer, rec) in new_gdns {
        session.gdn_states.insert(layer, wrap_tensor(rec, None));
    }
    for (qspec, kc_rec, pk_rec) in new_qsas {
        session.qsa_states.insert(
            qspec.layer,
            QsaLayerState {
                key_cache: wrap_tensor(kc_rec, None),
                pooled_keys: wrap_tensor(pk_rec, None),
                cap: target_cap,
                idx_dim: qspec.idx_dim,
                kpool: qspec.kpool,
            },
        );
    }
    host.reclaim_dropped_handles();

    Ok(LmStepOutput {
        logits: logits_f32,
        argmax_tokens: None,
        hidden: hidden_out,
        used_direct: false,
    })
}

/// Run one private `ShiftedOwnKv` NextN MTP draft forward step (`draft.run`), using
/// `session.draft_kv_layers` (isolated from target KV!) and `h_prev` carry tensor.
///
/// On CUDA with `target_cap % 128 == 0`, uses `direct_decode = true` (`DeviceDirect` draft KV,
/// `ExecInput::Device` `h_prev`, optional 4-byte in-graph `Argmax`, and 0-output headless catch-up
/// / repair) so single-token MTP draft steps execute as captured CUDA Graphs!
#[allow(clippy::too_many_arguments)]
fn run_draft_forward_step<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    draft_fn: DraftFn,
    config_digest: [u8; 32],
    token_ids: &[u32],
    positions: &[i32],
    h_prev: &Tensor<'r>,
    draft_cursor: usize,
    needs_logits: bool,
    use_argmax: bool,
    wrap_tensor: &FWrap,
) -> AuthorResult<LmStepOutput<'r>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let seq_len = token_ids.len();
    let needed_cap = kv_bucket_capacity(draft_cursor + seq_len);
    let current_cap = session.draft_kv_layers.first().map_or(needed_cap, |l| l.cap);
    let target_cap = current_cap.max(needed_cap);
    let (weights_revision, adapter_digest) = host.weights_revision();
    let h_desc = h_prev.desc().clone();

    let draft_kv_ok = session.draft_kv_layers.iter().all(|l| {
        matches!(l.cache, Cache::Full)
            && matches!(l.head_dim, 64 | 128 | 256)
            && matches!(l.dtype, DType::Bf16 | DType::Fp16)
            && host.is_handle_cuda_resident(l.k.handle_id())
            && host.is_handle_cuda_resident(l.v.handle_id())
    }) && session.draft_qsa_states.values().all(|q| {
        host.is_handle_cuda_resident(q.key_cache.handle_id())
            && host.is_handle_cuda_resident(q.pooled_keys.handle_id())
    });
    let direct_draft = host.is_cuda_host() && target_cap.is_multiple_of(128) && draft_kv_ok;
    let eff_argmax = direct_draft && needs_logits && use_argmax;

    let key = LmBucketKey {
        role: session.role.clone(),
        model_ptr: model.semantic_id(),
        config_digest,
        weights_revision,
        adapter_digest,
        seq_len,
        kv_cap: target_cap,
        out_len: 1,
        needs_logits,
        all_hidden: false,
        stateless: false,
        direct_decode: direct_draft,
        direct_decode_argmax: eff_argmax,
        snapshot_steps: false,
        mrope_4d: false,
        is_draft: true,
    };

    let recorded = if let Some(cached) = session.recorded_buckets.get(&key) {
        host.record_llm_stat(LlmStatEvent::GraphReused);
        Arc::clone(cached)
    } else if let Some(cached) = host.lookup_recorded_lm_graph(&key) {
        session.recorded_buckets.insert(key, Arc::clone(&cached));
        host.record_llm_stat(LlmStatEvent::GraphReused);
        cached
    } else {
        let mut base_descs = vec![
            ("tok_ids", TensorDesc::contiguous(vec![seq_len], DType::I32)),
            ("pos_ids", TensorDesc::contiguous(vec![seq_len], DType::I32)),
            ("out_rows", TensorDesc::contiguous(vec![1], DType::I32)),
            ("ordinal", TensorDesc::contiguous(vec![seq_len], DType::I32)),
            ("prefix_len", TensorDesc::contiguous(Vec::new(), DType::I64)),
            (
                "valid_q_len",
                TensorDesc::contiguous(Vec::new(), DType::I64),
            ),
        ];
        if direct_draft {
            base_descs.push((
                "kv_total_len",
                TensorDesc::contiguous(vec![1], DType::I32),
            ));
        }
        let h_prev_idx = base_descs.len();
        base_descs.push(("h_prev", h_desc));

        let seq_layout = SeqLayout::new().seg("draft", seq_len, SegKind::Causal);
        let slot_configs_owned = host.slot_configs_map().cloned();
        let mut prefix_specs = Vec::new();
        let mut new_kv_specs = Vec::new();
        let mut qsa_specs = Vec::new();
        let mut has_logits = false;
        let mut has_hidden = false;
        let mut logits_dtype = None;
        let mut logits_vocab_len = 0usize;
        let graph = Ops::record_multi_with_context(
            &session.role,
            host.ulysses_rank(),
            &base_descs,
            host.weight_resolver(),
            slot_configs_owned.as_ref(),
            |ops, vals| {
                let toks = Toks::new(
                    vals[0],
                    seq_len,
                    None,
                    BTreeMap::new(),
                    ops.input_recorder(),
                );
                let causal_seq = ops.seq(&seq_layout);
                let pos = Pos::new(
                    vals[1],
                    vals[2],
                    vals[3],
                    needs_logits,
                    false,
                    causal_seq,
                    causal_seq,
                );
                let mut kv = if direct_draft {
                    Kv::new_direct_decode(
                        target_cap,
                        vals[4],
                        vals[5],
                        vals[6],
                        Some(vals[3]),
                        false,
                        ops.input_recorder(),
                    )
                } else {
                    Kv::new(false, target_cap, Some(vals[4]), vals[5], ops.input_recorder())
                };
                let out = draft_fn(ops, &toks, vals[h_prev_idx], &pos, &mut kv)?;
                let (ps, nkv, _, _, qsas) = kv.into_recorded();
                prefix_specs = ps;
                let mut outs = Vec::new();
                if needs_logits {
                    let l = out.logits.ok_or_else(|| AuthorError::InvalidOp {
                        op: "run_draft_forward_step".into(),
                        detail: "DraftFn returned logits = None when needs_logits == true".into(),
                    })?;
                    logits_vocab_len = ops.desc(l)?.shape.last().copied().unwrap_or(0);
                    has_logits = true;
                    if eff_argmax {
                        let tok_val = ops.argmax(l)?;
                        logits_dtype = Some(DType::I32);
                        outs.push(tok_val);
                    } else {
                        logits_dtype = Some(ops.dtype(l)?);
                        outs.push(l);
                    }
                }
                if (!direct_draft || needs_logits) && let Some(h) = out.hidden {
                    has_hidden = true;
                    outs.push(h);
                }
                for (_layer, k_val, v_val, spec) in nkv {
                    new_kv_specs.push(spec);
                    outs.push(k_val);
                    outs.push(v_val);
                }
                for (qspec, qpair) in qsas {
                    qsa_specs.push(qspec);
                    if !direct_draft
                        && let Some((kc_out, pk_out)) = qpair
                    {
                        outs.push(kc_out);
                        outs.push(pk_out);
                    }
                }
                Ok(outs)
            },
        )?;
        let rec = Arc::new(RecordedLmGraph {
            graph,
            prefix_specs,
            new_kv_specs,
            history_specs: Vec::new(),
            gdn_specs: Vec::new(),
            qsa_specs,
            ple_specs: Vec::new(),
            has_logits,
            has_hidden,
            logits_dtype,
            logits_vocab_len,
        });
        host.insert_recorded_lm_graph(key.clone(), Arc::clone(&rec));
        session.recorded_buckets.insert(key, Arc::clone(&rec));
        host.record_llm_stat(LlmStatEvent::GraphRecorded);
        rec
    };

    // Temporarily swap `draft_kv_layers` & `draft_qsa_states` into `kv_layers` / `qsa_states`
    // to reuse `ensure_*_ready`, `detach_*_cow`, and `commit_kv_append` with zero duplication!
    std::mem::swap(&mut session.kv_layers, &mut session.draft_kv_layers);
    std::mem::swap(&mut session.qsa_states, &mut session.draft_qsa_states);
    let step_res = (|| -> AuthorResult<LmStepOutput<'r>> {
        ensure_kv_layers_ready(
            host,
            session,
            &recorded.prefix_specs,
            target_cap,
            wrap_tensor,
        )?;
        ensure_qsa_states_ready(
            host,
            session,
            &recorded.qsa_specs,
            target_cap,
            wrap_tensor,
        )?;
        let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let out_rows_i32 = vec![(seq_len - 1) as i32];
        let ord_i32: Vec<i32> = (draft_cursor as i32..(draft_cursor + seq_len) as i32).collect();

        if direct_draft && recorded.new_kv_specs.is_empty() {
            detach_kv_layers_cow(host, session, wrap_tensor)?;
            detach_qsa_states_cow(host, session, wrap_tensor)?;
            let ids_bytes = pack_i32_le_bytes(&ids_i32);
            let pos_bytes = pack_i32_le_bytes(positions);
            let out_row_bytes = pack_i32_le_bytes(&out_rows_i32);
            let ord_bytes = pack_i32_le_bytes(&ord_i32);
            let pl_bytes = (draft_cursor as i64).to_le_bytes();
            let vq_bytes = (seq_len as i64).to_le_bytes();
            let kv_len_bytes = ((draft_cursor + seq_len) as i32).to_le_bytes();

            let mut fast_inputs = Vec::with_capacity(recorded.graph.inputs.len());
            fast_inputs.push(FastGraphInput::Host(&ids_bytes));
            fast_inputs.push(FastGraphInput::Host(&pos_bytes));
            fast_inputs.push(FastGraphInput::Host(&out_row_bytes));
            fast_inputs.push(FastGraphInput::Host(&ord_bytes));
            fast_inputs.push(FastGraphInput::Host(&pl_bytes));
            fast_inputs.push(FastGraphInput::Host(&vq_bytes));
            fast_inputs.push(FastGraphInput::Host(&kv_len_bytes));
            fast_inputs.push(FastGraphInput::Device(h_prev.handle_id()));
            for &vid in &recorded.graph.inputs[8..] {
                let name = recorded
                    .graph
                    .values
                    .get(vid.index())
                    .map(|v| v.name.as_str())
                    .unwrap_or("");
                if let Some(rest) = name.strip_prefix("kv_k_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let l = session
                        .kv_layers
                        .iter()
                        .find(|l| l.layer == layer_idx)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft KV layer {layer_idx}"),
                        })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(l.k.handle_id()));
                } else if let Some(rest) = name.strip_prefix("kv_v_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let l = session
                        .kv_layers
                        .iter()
                        .find(|l| l.layer == layer_idx)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft KV layer {layer_idx}"),
                        })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(l.v.handle_id()));
                } else if let Some(rest) = name.strip_prefix("qsa_kc_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft QSA state {layer_idx}"),
                        }
                    })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(q.key_cache.handle_id()));
                } else if let Some(rest) = name.strip_prefix("qsa_pk_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft QSA state {layer_idx}"),
                        }
                    })?;
                    fast_inputs.push(FastGraphInput::DeviceDirect(q.pooled_keys.handle_id()));
                }
            }
            let (out_bytes, mut dev_outs) = host.run_graph_fast_mixed_outputs_with_capture(
                &recorded.graph,
                &fast_inputs,
                seq_len <= 8,
            )?;
            let hidden = if recorded.has_hidden {
                dev_outs.drain(..1).next().map(|r| wrap_tensor(r, None))
            } else {
                None
            };
            for extra in dev_outs {
                host.release_handle(extra.0);
            }
            let (logits, argmax_tokens) = if recorded.has_logits {
                if eff_argmax {
                    let tok = decode_fast_argmax_vec(&out_bytes, 1, recorded.logits_vocab_len)?;
                    (None, Some(tok))
                } else {
                    let dt = recorded.logits_dtype.unwrap_or(DType::Bf16);
                    (Some(dtype_bytes_to_f32(&out_bytes, dt)?), None)
                }
            } else {
                (None, None)
            };
            host.reclaim_dropped_handles();
            return Ok(LmStepOutput {
                logits,
                argmax_tokens,
                hidden,
                used_direct: true,
            });
        }
        let mut ephemeral = Vec::new();
        let mut in_handles = Vec::with_capacity(recorded.graph.inputs.len());
        let bind_res: AuthorResult<()> = (|| {
            for (shape, data) in [
                (vec![seq_len], ids_i32.as_slice()),
                (vec![seq_len], positions),
                (vec![1], out_rows_i32.as_slice()),
                (vec![seq_len], ord_i32.as_slice()),
            ] {
                let (hid, _, _) = import_i32_vec(host, shape, data)?;
                ephemeral.push(hid);
                in_handles.push(hid);
            }
            let (pl_hid, _, _) = host.create_scalar_i64(draft_cursor as i64)?;
            ephemeral.push(pl_hid);
            in_handles.push(pl_hid);
            let (vq_hid, _, _) = host.create_scalar_i64(seq_len as i64)?;
            ephemeral.push(vq_hid);
            in_handles.push(vq_hid);
            in_handles.push(h_prev.handle_id());
            for &vid in &recorded.graph.inputs[7..] {
                let name = recorded
                    .graph
                    .values
                    .get(vid.index())
                    .map(|v| v.name.as_str())
                    .unwrap_or("");
                if let Some(rest) = name.strip_prefix("kv_k_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let l = session
                        .kv_layers
                        .iter()
                        .find(|l| l.layer == layer_idx)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft KV layer {layer_idx}"),
                        })?;
                    in_handles.push(l.k.handle_id());
                } else if let Some(rest) = name.strip_prefix("kv_v_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let l = session
                        .kv_layers
                        .iter()
                        .find(|l| l.layer == layer_idx)
                        .ok_or_else(|| AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft KV layer {layer_idx}"),
                        })?;
                    in_handles.push(l.v.handle_id());
                } else if let Some(rest) = name.strip_prefix("qsa_kc_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft QSA state {layer_idx}"),
                        }
                    })?;
                    in_handles.push(q.key_cache.handle_id());
                } else if let Some(rest) = name.strip_prefix("qsa_pk_") {
                    let layer_idx: usize = rest.parse().unwrap_or(0);
                    let q = session.qsa_states.get(&layer_idx).ok_or_else(|| {
                        AuthorError::InvalidOp {
                            op: "run_draft_forward_step".into(),
                            detail: format!("missing draft QSA state {layer_idx}"),
                        }
                    })?;
                    in_handles.push(q.pooled_keys.handle_id());
                }
            }
            Ok(())
        })();
        if let Err(err) = bind_res {
            for eh in ephemeral {
                host.release_handle(eh);
            }
            return Err(err);
        }
        let outs_res = host.run_graph_handles(&recorded.graph, &in_handles);
        for eh in ephemeral {
            host.release_handle(eh);
        }
        let outs = outs_res?;
        let mut oc = 0usize;
        let logits_hid = if recorded.has_logits {
            let h = outs[oc].0;
            oc += 1;
            Some(h)
        } else {
            None
        };
        let hidden_rec = if recorded.has_hidden {
            let r = outs[oc].clone();
            oc += 1;
            Some(r)
        } else {
            None
        };
        let mut new_kv = Vec::with_capacity(recorded.new_kv_specs.len());
        for spec in &recorded.new_kv_specs {
            new_kv.push((spec.layer, outs[oc].0, outs[oc + 1].0));
            oc += 2;
        }
        let mut new_qsas = Vec::with_capacity(recorded.qsa_specs.len());
        for qspec in &recorded.qsa_specs {
            new_qsas.push((qspec.clone(), outs[oc].clone(), outs[oc + 1].clone()));
            oc += 2;
        }
        let logits_f32 = match logits_hid {
            Some(h) => Some(host.readback_handle(h)?.to_f32()?),
            None => None,
        };
        let commit_res = commit_kv_append(host, session, draft_cursor, &new_kv, wrap_tensor);
        if let Some(h) = logits_hid {
            host.release_handle(h);
        }
        for &(_, kh, vh) in &new_kv {
            host.release_handle(kh);
            host.release_handle(vh);
        }
        let hidden = hidden_rec.map(|r| wrap_tensor(r, None));
        if let Err(e) = commit_res {
            for (_, kc_rec, pk_rec) in new_qsas {
                host.release_handle(kc_rec.0);
                host.release_handle(pk_rec.0);
            }
            host.reclaim_dropped_handles();
            return Err(e);
        }
        for (qspec, kc_rec, pk_rec) in new_qsas {
            session.qsa_states.insert(
                qspec.layer,
                QsaLayerState {
                    key_cache: wrap_tensor(kc_rec, None),
                    pooled_keys: wrap_tensor(pk_rec, None),
                    cap: target_cap,
                    idx_dim: qspec.idx_dim,
                    kpool: qspec.kpool,
                },
            );
        }
        host.reclaim_dropped_handles();
        Ok(LmStepOutput {
            logits: logits_f32,
            argmax_tokens: None,
            hidden,
            used_direct: false,
        })
    })();
    std::mem::swap(&mut session.kv_layers, &mut session.draft_kv_layers);
    std::mem::swap(&mut session.qsa_states, &mut session.draft_qsa_states);
    step_res
}

/// Slice rows `[start_row..start_row+count]` along the sequence axis of a `[1, seq, hidden]`
/// device carry tensor directly on device via `copy_device_bytes` (ZERO graph compilation!).
fn slice_hidden_rows_on_device<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    hidden: &Tensor<'r>,
    start_row: usize,
    count: usize,
    wrap_tensor: &FWrap,
) -> AuthorResult<Tensor<'r>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let desc = hidden.desc().clone();
    let seq_axis = if desc.shape.len() >= 3 { 1 } else { 0 };
    if desc.shape[seq_axis] == count && start_row == 0 {
        return Ok(hidden.clone());
    }
    let row_elems: usize = desc.shape[seq_axis + 1..].iter().product();
    let row_bytes = row_elems * desc.dtype.byte_size();
    let mut out_shape = desc.shape.clone();
    out_shape[seq_axis] = count;
    let out_desc = TensorDesc::new(out_shape, desc.dtype, desc.layout);
    let out_rec = host.create_zeros(out_desc)?;
    host.copy_device_bytes(
        out_rec.0,
        0,
        hidden.handle_id(),
        start_row * row_bytes,
        count * row_bytes,
    )?;
    Ok(wrap_tensor(out_rec, None))
}

/// Slice row `[row_idx..row_idx+1]` along axis 1 of a `[1, seq, hidden]` device carry tensor on device.
fn slice_hidden_row_on_device<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    _role: &str,
    hidden: &Tensor<'r>,
    row_idx: usize,
    wrap_tensor: &FWrap,
) -> AuthorResult<Tensor<'r>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    slice_hidden_rows_on_device(host, hidden, row_idx, 1, wrap_tensor)
}

/// Construct device-resident shifted carries `[initial_carry (or zeros), h_all[0..seq_len - 1]]`
/// along the sequence axis with ZERO D2H transfers and ZERO graph compilations (`cr-445` / Codex P4.4).
fn build_shifted_prefill_carries_on_device<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    _role: &str,
    h_all: &Tensor<'r>,
    initial_carry: Option<&Tensor<'r>>,
    wrap_tensor: &FWrap,
) -> AuthorResult<Tensor<'r>>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let desc = h_all.desc().clone();
    let seq_axis = if desc.shape.len() >= 3 { 1 } else { 0 };
    let seq_len = desc.shape[seq_axis];
    if seq_len <= 1 {
        return if let Some(prev) = initial_carry {
            Ok(prev.clone())
        } else {
            let mut row0_shape = desc.shape.clone();
            row0_shape[seq_axis] = 1;
            let row0_desc = TensorDesc::new(row0_shape, desc.dtype, desc.layout);
            let rec = host.create_zeros(row0_desc)?;
            Ok(wrap_tensor(rec, None))
        };
    }
    let row_elems: usize = desc.shape[seq_axis + 1..].iter().product();
    let row_bytes = row_elems * desc.dtype.byte_size();
    let out_rec = host.create_zeros(desc)?;
    if let Some(prev) = initial_carry {
        host.copy_device_bytes(out_rec.0, 0, prev.handle_id(), 0, row_bytes)?;
    }
    host.copy_device_bytes(
        out_rec.0,
        row_bytes,
        h_all.handle_id(),
        0,
        (seq_len - 1) * row_bytes,
    )?;
    Ok(wrap_tensor(out_rec, None))
}

/// The draft head reads prompt rows `start..start + ids.len()` with the target's hidden rows of
/// the tokens before them, which leaves it level with the target.
#[allow(clippy::too_many_arguments)]
fn draft_reads_prompt<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    draft_fn: DraftFn,
    config_digest: [u8; 32],
    ids: &[u32],
    positions: &[i32],
    h_all: &Tensor<'r>,
    start: usize,
    wrap_tensor: &FWrap,
) -> AuthorResult<()>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    let carry = session
        .last_target_carry
        .clone()
        .filter(|_| start > 0 && session.draft_consumed == start);
    let h_prev =
        build_shifted_prefill_carries_on_device(host, &session.role, h_all, carry.as_ref(), wrap_tensor)?;
    let _ = run_draft_forward_step(
        host, session, model, draft_fn, config_digest, ids, positions, &h_prev, start, false, false,
        wrap_tensor,
    )?;
    let last = slice_hidden_row_on_device(host, &session.role, h_all, ids.len() - 1, wrap_tensor)?;
    session.draft_consumed = start + ids.len();
    session.last_target_carry = Some(last);
    Ok(())
}

fn publish_prefixes<'s, 'r: 's>(
    host: &mut (dyn RequestHost + '_),
    sessions: impl Iterator<Item = &'s Session<'r>>,
    model: &'static Lm,
    config_digest: [u8; 32],
) -> AuthorResult<()> {
    let authority_scope = host.authority_scope().map(str::to_owned);
    let weights_rev = host.weights_revision();
    let entries: Vec<_> = sessions
        .filter(|s| {
            s.reusable && s.consumed > 0 && !(s.kv_layers.is_empty() && s.gdn_states.is_empty())
        })
        .map(|s| prefix_input(s, authority_scope.clone(), model, config_digest, weights_rev))
        .collect();
    if !entries.is_empty() {
        host.llm_prefix_store(entries)?;
    }
    Ok(())
}

fn prefix_input(
    session: &Session<'_>,
    authority_scope: Option<String>,
    model: &'static Lm,
    config_digest: [u8; 32],
    (weights_revision, adapter_digest): (u64, u64),
) -> LlmPrefixStoreInput {
    let c = session.consumed.min(session.history.len());
    let stored = |layers: &[KvLayerState<'_>]| -> Vec<StoreKvLayerInput> {
        layers
            .iter()
            .map(|l| StoreKvLayerInput {
                layer: l.layer,
                k_handle: l.k.handle_id(),
                v_handle: l.v.handle_id(),
                cap: l.cap,
                kv_heads: l.kv_heads,
                head_dim: l.head_dim,
                dtype: l.dtype,
                cache: l.cache,
            })
            .collect()
    };
    let layers = stored(&session.kv_layers);
    let draft = session
        .last_target_carry
        .as_ref()
        .filter(|_| {
            session.draft_consumed == c
                && !session.draft_kv_layers.is_empty()
                && session.draft_qsa_states.is_empty()
        })
        .map(|carry| StoreDraftInput {
            layers: stored(&session.draft_kv_layers),
            carry: carry.handle_id(),
        });
    let mut conv_histories: Vec<StoreConvHistoryInput> = session
        .conv_histories
        .iter()
        .map(|(&(layer, name), t)| StoreConvHistoryInput {
            layer,
            name,
            handle: t.handle_id(),
        })
        .collect();
    for (&layer, qsa) in &session.qsa_states {
        conv_histories.push(StoreConvHistoryInput {
            layer,
            name: "__qsa_kc",
            handle: qsa.key_cache.handle_id(),
        });
        conv_histories.push(StoreConvHistoryInput {
            layer,
            name: "__qsa_pk",
            handle: qsa.pooled_keys.handle_id(),
        });
    }
    let gdn_states = session
        .gdn_states
        .iter()
        .map(|(&layer, t)| StoreGdnStateInput {
            layer,
            handle: t.handle_id(),
        })
        .collect();
    LlmPrefixStoreInput {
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
        layers,
        conv_histories,
        gdn_states,
        draft,
    }
}

const AUTO_DRAFT_K: usize = 2;
const AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB
const AUTO_DRAFT_WINDOW_ROUNDS: usize = 32;
const AUTO_DRAFT_MAX_REPREFILL_TOKENS: usize = 512;
/// How many tokens to read again for a saved prefix that has the draft head's state, when a longer
/// one hasn't: a turn or two, so one undrafted answer doesn't end drafting for the whole chat.
const DRAFT_PREFIX_MAX_REREAD_TOKENS: usize = 1024;

/// Whether `DraftPolicy::Auto` goes on drafting, from the share of its last tokens that were kept.
/// `DraftPolicy::Force(k)` never changes.
///
/// Measured on `qwen3.5-9b` and an RTX 4090 (cr-454): two tokens a round are fastest over eight kinds
/// of answer, and pay from about 0.35 kept. Three gain 2% in sampled code and lose elsewhere, and
/// changing over costs about 0.4 s, so there is no other step.
#[derive(Debug, Clone)]
struct AutoDraftController {
    current_k: usize,
    window: VecDeque<(u32, u32)>,
}

impl AutoDraftController {
    fn new(initial_k: usize) -> Self {
        Self {
            current_k: initial_k,
            window: VecDeque::with_capacity(AUTO_DRAFT_WINDOW_ROUNDS),
        }
    }

    #[inline]
    fn current_k(&self) -> usize {
        self.current_k
    }

    #[inline]
    fn disable(&mut self) {
        self.current_k = 0;
        self.window.clear();
    }

    fn record_round(&mut self, proposed: usize, accepted: usize) {
        if self.current_k == 0 || proposed == 0 {
            return;
        }
        if self.window.len() == AUTO_DRAFT_WINDOW_ROUNDS {
            self.window.pop_front();
        }
        self.window.push_back((proposed as u32, accepted as u32));
        let (proposed, accepted) =
            self.window.iter().fold((0, 0), |(p, a), &(rp, ra)| (p + rp, a + ra));
        let kept = f64::from(accepted) / f64::from(proposed);
        // A stretch of hard words is no reason to stop for the rest of the answer.
        let too_few = match self.window.len() {
            AUTO_DRAFT_WINDOW_ROUNDS => 0.30,
            n if 2 * n >= AUTO_DRAFT_WINDOW_ROUNDS => 0.10,
            _ => return,
        };
        if kept < too_few {
            self.disable();
        }
    }
}

fn session_has_spilled_handles(host: &dyn RequestHost, session: &Session<'_>) -> bool {
    session.kv_layers.iter().any(|l| {
        host.is_handle_host_spilled(l.k.handle_id())
            || host.is_handle_host_spilled(l.v.handle_id())
    }) || session
        .conv_histories
        .values()
        .any(|t| host.is_handle_host_spilled(t.handle_id()))
        || session
            .gdn_states
            .values()
            .any(|t| host.is_handle_host_spilled(t.handle_id()))
        || session.qsa_states.values().any(|q| {
            host.is_handle_host_spilled(q.key_cache.handle_id())
                || host.is_handle_host_spilled(q.pooled_keys.handle_id())
        })
        || session.draft_kv_layers.iter().any(|l| {
            host.is_handle_host_spilled(l.k.handle_id())
                || host.is_handle_host_spilled(l.v.handle_id())
        })
        || session.draft_qsa_states.values().any(|q| {
            host.is_handle_host_spilled(q.key_cache.handle_id())
                || host.is_handle_host_spilled(q.pooled_keys.handle_id())
        })
}

fn auto_draft_vram_ok(host: &dyn RequestHost, session: &Session<'_>) -> bool {
    let Some(headroom) = host.speculative_vram_headroom_bytes() else {
        return false;
    };
    headroom >= AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES && !session_has_spilled_handles(host, session)
}

enum DecodeModeState {
    Lockstep {
        next_logits: Option<Vec<f32>>,
        pending_fast_tok: Option<u32>,
        pending_forward_tok: Option<u32>,
        use_device_argmax: bool,
        warm_decode_cache: Option<WarmDecodeBindCache>,
        step_idx: u32,
    },
    Speculative {
        prefill_logits: Option<Vec<f32>>,
        pending_anchor: Option<u32>,
        round_idx: usize,
        draft_k: usize,
        auto_controller: Option<AutoDraftController>,
        real_shifted_draft: Option<DraftFn>,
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

fn config_has_recurrent_layers(cfg_json: &serde_json::Value) -> bool {
    let check = |obj: &serde_json::Map<String, serde_json::Value>| -> bool {
        obj.contains_key("delta_net_k_heads")
            || obj.contains_key("linear_num_key_heads")
            || obj.contains_key("conv_kernel")
            || obj.contains_key("ple_layer_ids")
            || obj.contains_key("ple")
            || obj.contains_key("hc_count")
            || obj.contains_key("qsa_kpool")
            || obj
                .get("layer_is_recurrent")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|arr| arr.iter().any(|v| v.as_bool() == Some(true)))
    };
    cfg_json.as_object().is_some_and(|root| {
        check(root)
            || root
                .get("text_config")
                .and_then(serde_json::Value::as_object)
                .is_some_and(check)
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

struct ActiveDecodeState {
    tok: Tokenizer,
    config_digest: [u8; 32],
    eos_ids: Vec<u32>,
    prompt_has_mrope: bool,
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
    thinking_limit: Option<usize>,
    /// Tokens said next whatever the model picks.
    forced: VecDeque<u32>,
    mode: DecodeModeState,
}

impl ActiveDecodeState {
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

enum GeneratePhase {
    Init {
        tok: Tokenizer,
        config_digest: [u8; 32],
        max_ctx: Option<usize>,
        has_recurrent_cfg: bool,
        has_mtp_draft: bool,
        gen_t0: Instant,
    },
    Decoding(Box<ActiveDecodeState>),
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
    opts: GenerateOptions,
    phase: GeneratePhase,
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
    prompt: &Tokens,
    model: &'static Lm,
    opts: &GenerateOptions,
) -> Generating<'s, 'r> {
    let gen_t0 = Instant::now();
    let upfront: AuthorResult<(Tokenizer, [u8; 32], Option<usize>, bool, bool)> = (|| {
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
        validate_grammar_request(opts.grammar.as_ref(), tok.vocab_size())?;

        let cfg_json = h.slot_config_json(&session.role)?;
        let max_ctx = configured_max_context_len(&cfg_json);
        let has_recurrent_cfg = config_has_recurrent_layers(&cfg_json);
        let has_mtp_draft = cfg_json
            .get("has_mtp_draft")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        // A reply stops at the context limit; only a prompt that leaves it no room is refused.
        if let Some(limit) = max_ctx
            && prompt.len() + usize::from(opts.max_tokens > 0) > limit
        {
            return Err(AuthorError::ContextLengthExceeded { prompt: prompt.len(), limit });
        }
        // Upfront speculative draft capability validation BEFORE mutating `session` (Codex P4.3/P4.4):
        // refuse missing draft heads or unsupported multimodal speculation cleanly without touching
        // any prior session state!
        let has_active_filter = opts.grammar.is_some() || h.has_logit_filter();
        if !has_active_filter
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
            if !prompt.media_spans().is_empty() {
                return Err(AuthorError::Unsupported {
                    op: "Request::generate(DraftPolicy::Force)".into(),
                    detail: "speculative ShiftedOwnKv drafting on multimodal prompts is not yet qualified; use DraftPolicy::Off".into(),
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
        Ok((tok, config_digest, max_ctx, has_recurrent_cfg, has_mtp_draft))
    })();

    match upfront {
        Ok((tok, config_digest, max_ctx, has_recurrent_cfg, has_mtp_draft)) => {
            Generating::running(GenerateRunner {
                host,
                request_id,
                request_nonce,
                drop_queue,
                session,
                prompt: prompt.clone(),
                model,
                opts: opts.clone(),
                phase: GeneratePhase::Init {
                    tok,
                    config_digest,
                    max_ctx,
                    has_recurrent_cfg,
                    has_mtp_draft,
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
        opts: &GenerateOptions,
        st: ActiveDecodeState,
        stop_reason: StopReason,
        out_events: &mut VecDeque<TextDelta>,
        staged_prefixes: &[Session<'r>],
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

        // Validate required final grammar BEFORE publishing to the reusable prefix cache so a
        // failed request NEVER leaks cached rows into `LlmPrefixCache` (Codex review #1)!
        if !matches!(stop_reason, StopReason::Cancelled) {
            validate_final_grammar(opts.grammar.as_ref(), &text)?;
        }
        // The template writes a finished answer differently from how it was generated, so recurrent
        // state taken after one can never be resumed: the point before the answer is the one to keep.
        let resumable = session.gdn_states.is_empty() && session.conv_histories.is_empty()
            || session.history.turn_boundaries().is_empty();
        publish_prefixes(
            host,
            staged_prefixes.iter().chain(resumable.then_some(session)),
            model,
            st.config_digest,
        )?;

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
                has_recurrent_cfg,
                has_mtp_draft,
                gen_t0,
            } => {
                let undrafted = GeneratePhase::Init {
                    tok: tok.clone(),
                    config_digest,
                    max_ctx,
                    has_recurrent_cfg,
                    has_mtp_draft,
                    gen_t0,
                };
                let mut tried_drafting = false;
                let init_res = (|| -> AuthorResult<Option<Generated>> {
                    if host.is_cancelled() {
                        return Err(AuthorError::Cancelled);
                    }
                    let model = self.model;
                    let model_ptr = model.semantic_id();
                    let (weights_revision, adapter_digest) = host.weights_revision();

                    let mut eos_ids: Vec<u32> = Vec::new();
                    if let Some((_, id)) = tok.special_tokens().eos {
                        eos_ids.push(id);
                    }
                    for special_end in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"] {
                        if let Some(id) = tok.token_to_id(special_end)
                            && !eos_ids.contains(&id)
                        {
                            eos_ids.push(id);
                        }
                    }

                    // Owner decision (2026-12-22): `DraftPolicy::Auto` enables adaptive MTP
                    // speculation (`AutoDraftController`) when ALL safety gates pass:
                    // `auto` ShiftedOwnKv draft head + `has_mtp_draft == true` + no grammar/logit filter
                    // + text-only prompt + ample VRAM headroom (`>= 1.5 GiB`, zero host-spilled
                    // KV/recurrent handles) + `max_tokens > 2`. Otherwise `Auto` silently falls
                    // back to lockstep (`k = 0`) without failing the request.
                    // Whenever ANY grammar or stateful host logit filter is active, stay strictly
                    // lockstep so uncommitted speculative groups can never mutate filter cursors!
                    let has_any_filter = self.opts.grammar.is_some() || host.has_logit_filter();
                    let has_diagnostic_rounds = !self.session.diagnostic_draft_rounds.is_empty();
                    let is_auto_draft = matches!(self.opts.draft, DraftPolicy::Auto);
                    let auto_eligible = is_auto_draft
                        && !has_any_filter
                        && has_mtp_draft
                        && matches!(
                            model.draft,
                            Some(Draft {
                                mode: DraftMode::ShiftedOwnKv,
                                auto: true,
                                ..
                            })
                        )
                        && self.prompt.media_spans().is_empty()
                        && self.opts.max_tokens > 2
                        && auto_draft_vram_ok(host, self.session);
                    tried_drafting = auto_eligible;
                    let initial_draft_k: usize = if has_any_filter {
                        0
                    } else {
                        match self.opts.draft {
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
                    let mut real_shifted_draft: Option<DraftFn> = if active_draft_k > 0
                        && let Some(Draft {
                            run,
                            mode: DraftMode::ShiftedOwnKv,
                            ..
                        }) = model.draft
                    {
                        Some(run)
                    } else {
                        None
                    };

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

                    let mut cached_len = 0usize;
                    if self.session.consumed > 0 {
                        let prev_consumed = self.session.consumed;
                        let has_recurrent = !self.session.conv_histories.is_empty()
                            || !self.session.gdn_states.is_empty();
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
                            has_recurrent,
                        };
                        cached_len = validate_reusable_prefix(&cached_cand, &query_cand);
                        // If shifted MTP draft is active, draft KV + carry MUST align to
                        // `cached_len`. Under `Force(k)`, always re-prefill from 0 when unaligned;
                        // under `Auto`, re-prefill short unaligned prefixes (`<= 512` tokens) to
                        // restore exact shifted carries after a non-MTP turn, while preserving
                        // large cached prefixes (`> 512` tokens) by falling back to Lockstep!
                        if real_shifted_draft.is_some()
                            && (self.session.draft_consumed != cached_len
                                || (cached_len > 0 && self.session.last_target_carry.is_none()))
                        {
                            if auto_controller.is_some()
                                && cached_len > AUTO_DRAFT_MAX_REPREFILL_TOKENS
                            {
                                active_draft_k = 0;
                                auto_controller = None;
                                real_shifted_draft = None;
                            } else {
                                cached_len = 0;
                            }
                        }
                        if cached_len == 0 {
                            // A replacement needs none of the old buffers. Rebuild in fresh
                            // storage rather than copying invalidated rows into the candidate.
                            self.session.kv_layers.clear();
                            self.session.conv_histories.clear();
                            self.session.gdn_states.clear();
                            self.session.qsa_states.clear();
                        }
                        if real_shifted_draft.is_none()
                            || cached_len == 0
                            || (cached_len < prev_consumed
                                && self.session.draft_consumed != cached_len)
                        {
                            self.session.draft_kv_layers.clear();
                            self.session.draft_qsa_states.clear();
                            self.session.draft_consumed = 0;
                            self.session.last_target_carry = None;
                        }
                        self.session.consumed = cached_len;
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
                            drafts: real_shifted_draft.is_some(),
                        };
                        let state_drops = Arc::clone(&self.session.state_drop_queue);
                        let layers = |saved: Vec<RestoredKvLayer>| -> Vec<KvLayerState<'r>> {
                            saved
                                .into_iter()
                                .map(|rl| KvLayerState {
                                    layer: rl.layer,
                                    k: wrap_tensor(rl.k_rec, None),
                                    v: wrap_tensor(rl.v_rec, None),
                                    cap: rl.cap,
                                    kv_heads: rl.kv_heads,
                                    head_dim: rl.head_dim,
                                    dtype: rl.dtype,
                                    cache: rl.cache,
                                    k_slot_id: None,
                                    v_slot_id: None,
                                    version: 0,
                                    state_drop_queue: Arc::clone(&state_drops),
                                })
                                .collect()
                        };
                        let mut hit = false;
                        if let Some(restored) = host.llm_prefix_lookup(&query)? {
                            // Every handle is owned from here on, so what isn't used is let go of.
                            let kv_layers = layers(restored.layers);
                            let mut conv_histories = BTreeMap::new();
                            let (mut qsa_kc, mut qsa_pk) = (BTreeMap::new(), BTreeMap::new());
                            for ch in restored.conv_histories {
                                let t = wrap_tensor(ch.rec, None);
                                match ch.name {
                                    "__qsa_kc" => drop(qsa_kc.insert(ch.layer, t)),
                                    "__qsa_pk" => drop(qsa_pk.insert(ch.layer, t)),
                                    name => drop(conv_histories.insert((ch.layer, name), t)),
                                }
                            }
                            let mut qsa_states = BTreeMap::new();
                            for (layer, kc) in qsa_kc {
                                let Some(pk) = qsa_pk.remove(&layer) else {
                                    continue;
                                };
                                if let (&[cap, idx_dim], &[pools, _]) =
                                    (&kc.desc().shape[..], &pk.desc().shape[..])
                                    && pools > 0
                                {
                                    let state = QsaLayerState {
                                        cap,
                                        idx_dim,
                                        kpool: (cap / pools).max(1),
                                        key_cache: kc,
                                        pooled_keys: pk,
                                    };
                                    qsa_states.insert(layer, state);
                                }
                            }
                            let gdn_states = restored
                                .gdn_states
                                .into_iter()
                                .map(|gs| (gs.layer, wrap_tensor(gs.rec, None)))
                                .collect();
                            let mut draft = restored
                                .draft
                                .map(|d| (layers(d.layers), wrap_tensor(d.carry, None)));
                            let restore_len =
                                restored.matched_len.min(self.prompt.len().saturating_sub(1));
                            if restore_len != restored.matched_len {
                                draft = None;
                            }
                            // As for a live session: without the draft head's own state, `Auto`
                            // keeps a long prefix and doesn't draft; else the prefix is read again.
                            let mut usable = restore_len > 0;
                            if usable && real_shifted_draft.is_some() && draft.is_none() {
                                if auto_controller.is_some()
                                    && restore_len > AUTO_DRAFT_MAX_REPREFILL_TOKENS
                                {
                                    active_draft_k = 0;
                                    auto_controller = None;
                                    real_shifted_draft = None;
                                } else {
                                    usable = false;
                                }
                            }
                            if usable {
                                self.session.kv_layers = kv_layers;
                                self.session.conv_histories = conv_histories;
                                self.session.qsa_states = qsa_states;
                                self.session.gdn_states = gdn_states;
                                if let Some((layers, carry)) =
                                    draft.filter(|_| real_shifted_draft.is_some())
                                {
                                    self.session.draft_kv_layers = layers;
                                    self.session.last_target_carry = Some(carry);
                                    self.session.draft_consumed = restore_len;
                                }
                                self.session.consumed = restore_len;
                                cached_len = restore_len;
                                hit = true;
                            }
                        }
                        host.record_llm_stat(if hit {
                            LlmStatEvent::PrefixCacheHit
                        } else {
                            LlmStatEvent::PrefixCacheMiss
                        });
                    }

                    self.session.model_ptr = Some(model_ptr);
                    self.session.config_digest = Some(config_digest);
                    self.session.weights_revision = Some(weights_revision);
                    self.session.adapter_digest = Some(adapter_digest);
                    self.session.history = self.prompt.clone();
                    self.session.pending_token = None;

                    // 2. Prefill suffix `prompt[cached_len..]` (with reusable boundary checkpoints
                    //    for hybrid recurrent/GDN sessions so multi-turn chats and shared long
                    //    system prompts achieve exact GDN+KV prefix hits across turns even when
                    //    `<think>\n\n</think>\n\n` or user turns differ!).
                    let full_n = self.prompt.len();
                    let prompt_has_mrope = self.prompt.mrope_positions().is_some();
                    let slice_pos = |start: usize, end: usize| -> Vec<i32> {
                        let len = end - start;
                        if let Some(mr) = self.prompt.mrope_positions() {
                            let mut sub = Vec::with_capacity(4 * len);
                            for ax in 0..4 {
                                sub.extend_from_slice(&mr[ax * full_n + start..ax * full_n + end]);
                            }
                            sub
                        } else {
                            self.prompt.positions()[start..end].to_vec()
                        }
                    };

                    let mut checkpoint_ends: Vec<usize> = Vec::new();
                    if self.session.reusable && has_recurrent_cfg {
                        let safe_boundary = |b: usize| -> bool {
                            b > cached_len
                                && b < full_n
                                && !self
                                    .prompt
                                    .media_spans()
                                    .iter()
                                    .any(|s| s.start < b && b < s.start + s.len)
                        };
                        let sys_len = self.prompt.system_prefix_len();
                        if sys_len >= 64 && safe_boundary(sys_len) {
                            checkpoint_ends.push(sys_len);
                        }
                        if let Some(&last_tb) = self.prompt.turn_boundaries().last()
                            && safe_boundary(last_tb)
                            && !checkpoint_ends.contains(&last_tb)
                        {
                            checkpoint_ends.push(last_tb);
                        }
                        checkpoint_ends.sort_unstable();
                    }

                    let prefill_tokens = (full_n - cached_len) as u64;
                    let pinned_evicted_before = host.backend_residency_counters().1;
                    let prefill_t0 = Instant::now();
                    let mut staged_prefixes = Vec::with_capacity(checkpoint_ends.len());
                    // Where each read piece starts, and its hidden rows: what the draft head reads.
                    let mut read_rows: Vec<(usize, Tensor<'r>)> = Vec::new();
                    let drafting = real_shifted_draft.is_some();
                    if drafting {
                        host.maybe_inject_speculative_repair_fault("draft_rows_oom")?;
                    }
                    let mut cur = cached_len;
                    for &boundary in &checkpoint_ends {
                        let chunk_ids = &self.prompt.ids()[cur..boundary];
                        let chunk_pos = slice_pos(cur, boundary);
                        let encoded_media = encode_media_spans_on_device(
                            host,
                            &self.session.role,
                            model,
                            &self.prompt,
                            cur,
                            boundary,
                        )?;
                        let chunk_res = run_lm_forward_step(
                            host,
                            self.session,
                            model,
                            config_digest,
                            chunk_ids,
                            &chunk_pos,
                            prompt_has_mrope,
                            cur,
                            &[(chunk_ids.len() - 1) as i32],
                            None,
                            // The direct path returns hidden rows only along with logits.
                            drafting,
                            drafting,
                            drafting,
                            false,
                            false,
                            encoded_media.as_ref(),
                            None,
                            &wrap_tensor,
                        );
                        if let Some(em) = encoded_media {
                            em.release_all(host);
                        }
                        read_rows.extend(chunk_res?.hidden.filter(|_| drafting).map(|h| (cur, h)));
                        self.session.consumed = boundary;
                        // Hold the boundary privately through suffix execution and validation.
                        staged_prefixes.push(self.session.shared_state());
                        cur = boundary;
                    }

                    let suffix_ids = &self.prompt.ids()[cur..full_n];
                    let suffix_len = suffix_ids.len();
                    let suffix_pos = slice_pos(cur, full_n);
                    let encoded_media = encode_media_spans_on_device(
                        host,
                        &self.session.role,
                        model,
                        &self.prompt,
                        cur,
                        full_n,
                    )?;

                    // Incremental 1-token continuation on an already-prefilled session (e.g.
                    // teacher-forced logit parity evaluation with `max_tokens: 0`) routes through
                    // `try_run_lm_decode_fast(use_argmax = false)` so graphed and eager sessions
                    // execute the exact single-token decode graph path!
                    let mut fast_inc_logits: Option<Vec<f32>> = None;
                    if suffix_len == 1
                        && cur > 0
                        && real_shifted_draft.is_none()
                        && encoded_media.is_none()
                    {
                        let mut one_warm = None;
                        let pos0 = self.prompt.positions()[cur];
                        if let Some(FastDecodeResult::Logits(l)) = try_run_lm_decode_fast(
                            host,
                            self.session,
                            model,
                            config_digest,
                            suffix_ids[0],
                            pos0,
                            prompt_has_mrope,
                            cur,
                            false,
                            &mut one_warm,
                            &wrap_tensor,
                        )? {
                            fast_inc_logits = Some(l);
                        }
                    }

                    let (next_logits, prefill_hidden) = if let Some(fl) = fast_inc_logits {
                        (fl, None)
                    } else {
                        let prefill_out_res = run_lm_forward_step(
                            host,
                            self.session,
                            model,
                            config_digest,
                            suffix_ids,
                            &suffix_pos,
                            prompt_has_mrope,
                            cur,
                            &[(suffix_len - 1) as i32],
                            None,
                            true,
                            real_shifted_draft.is_some(),
                            real_shifted_draft.is_some(),
                            false,
                            false,
                            encoded_media.as_ref(),
                            None,
                            &wrap_tensor,
                        );
                        if let Some(em) = encoded_media {
                            em.release_all(host);
                        }
                        let prefill_out = prefill_out_res?;
                        let nl = prefill_out.logits.ok_or_else(|| AuthorError::InvalidOp {
                            op: "Request::generate".into(),
                            detail: "prefill produced no logits".into(),
                        })?;
                        (nl, prefill_out.hidden)
                    };
                    let prefill_us = prefill_t0.elapsed().as_micros() as u64;
                    if host.should_capture_prefill_logits() {
                        host.record_prefill_logits(next_logits.clone());
                    }

                    // Post-prefill VRAM headroom / host-spill / weight-eviction re-check for
                    // `DraftPolicy::Auto`: catches cold-start tight-VRAM caps (e.g. 8 GiB cap on
                    // Qwen3.5-9B) once trunk weights and KV/GDN buffers are materialized, BEFORE
                    // allocating any draft KV or uploading MTP draft weights!
                    if auto_controller.is_some() {
                        let pinned_evicted_after = host.backend_residency_counters().1;
                        let evicted_during_prefill =
                            host.is_cuda_host() && pinned_evicted_after > pinned_evicted_before;
                        if evicted_during_prefill || !auto_draft_vram_ok(host, self.session) {
                            active_draft_k = 0;
                            auto_controller = None;
                            real_shifted_draft = None;
                            self.session.draft_kv_layers.clear();
                            self.session.draft_qsa_states.clear();
                            self.session.draft_consumed = 0;
                            self.session.last_target_carry = None;
                        }
                    }

                    // 2b. Shifted MTP prompt catch-up BEFORE any draft proposal (`cr-445` / Codex
                    //     P4.4): populate private `ShiftedOwnKv` draft KV across ALL suffix rows
                    //     `cached_len..prompt.len()` using true shifted target carries
                    //     `[prev_carry (or zeros), h_prefill[0..suffix_len - 1]]`!
                    read_rows.extend(prefill_hidden.filter(|_| drafting).map(|h| (cur, h)));
                    if let Some(draft_fn) = real_shifted_draft {
                        let ends = checkpoint_ends.iter().copied().chain([full_n]);
                        let caught_up = (|| -> AuthorResult<()> {
                            if read_rows.len() != checkpoint_ends.len() + 1 {
                                return Err(AuthorError::InvalidOp {
                                    op: "Request::generate(draft)".into(),
                                    detail: "the target returned no hidden rows to draft from".into(),
                                });
                            }
                            host.maybe_inject_speculative_repair_fault("draft_prefill")?;
                            for (n, ((start, h_all), end)) in read_rows.iter().zip(ends).enumerate() {
                                draft_reads_prompt(
                                    host,
                                    self.session,
                                    model,
                                    draft_fn,
                                    config_digest,
                                    &self.prompt.ids()[*start..end],
                                    &self.prompt.positions()[*start..end],
                                    h_all,
                                    *start,
                                    &wrap_tensor,
                                )?;
                                if let Some(saved) = staged_prefixes.get_mut(n) {
                                    let now = self.session.shared_state();
                                    saved.draft_kv_layers = now.draft_kv_layers;
                                    saved.draft_qsa_states = now.draft_qsa_states;
                                    saved.draft_consumed = now.draft_consumed;
                                    saved.last_target_carry = now.last_target_carry;
                                }
                            }
                            Ok(())
                        })();
                        if let Err(err) = caught_up {
                            // Drafting is only a speed-up: `Auto` answers without it.
                            if auto_controller.is_none() || matches!(err, AuthorError::Cancelled) {
                                return Err(err);
                            }
                            tracing::warn!("this answer isn't drafted: {err}");
                            active_draft_k = 0;
                            auto_controller = None;
                            real_shifted_draft = None;
                            self.session.draft_kv_layers.clear();
                            self.session.draft_qsa_states.clear();
                            self.session.draft_consumed = 0;
                            self.session.last_target_carry = None;
                        }
                    }
                    drop(read_rows);
                    self.session.consumed = self.prompt.len();
                    let prompt_count = self.prompt.len() as u32;

                    let stream_acc = StreamAccumulator::new(
                        host.active_stream_item(),
                        self.prompt.generation_prefix(),
                        self.opts.stop.as_slice().to_vec(),
                        matches!(self.opts.stream, Stream::Parts),
                    );
                    // About half of the tokens there is room for are kept for ending the thought and the answer.
                    let room = max_ctx
                        .map_or(usize::MAX, |limit| limit.saturating_sub(self.prompt.len()))
                        .min(self.opts.max_tokens as usize);
                    let thinking_limit =
                        self.opts.thinking_limit.map(|limit| (limit as usize).min(room / 2).max(1));
                    let use_speculative =
                        !has_any_filter && (active_draft_k > 0 || has_diagnostic_rounds);
                    let mode = if use_speculative {
                        DecodeModeState::Speculative {
                            prefill_logits: Some(next_logits),
                            pending_anchor: None,
                            round_idx: 0,
                            draft_k: active_draft_k,
                            auto_controller,
                            real_shifted_draft,
                        }
                    } else {
                        DecodeModeState::Lockstep {
                            next_logits: Some(next_logits),
                            pending_fast_tok: None,
                            pending_forward_tok: None,
                            use_device_argmax: can_use_device_argmax(&self.opts, host),
                            warm_decode_cache: None,
                            step_idx: 0,
                        }
                    };
                    let st = ActiveDecodeState {
                        tok,
                        config_digest,
                        eos_ids,
                        prompt_has_mrope,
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
                        thinking_limit,
                        forced: VecDeque::new(),
                        mode,
                    };
                    if self.opts.max_tokens == 0 {
                        let out = Self::finalize_state(
                            host,
                            self.session,
                            model,
                            &self.opts,
                            st,
                            StopReason::MaxTokens,
                            out_events,
                            &staged_prefixes,
                        )?;
                        return Ok(Some(out));
                    }
                    publish_prefixes(host, staged_prefixes.iter(), model, config_digest)?;
                    self.phase = GeneratePhase::Decoding(Box::new(st));
                    Ok(None)
                    };
                    match run_init_tx() {
                        Ok(res) => {
                            self.session.diagnostic_draft_rounds = previous.diagnostic_draft_rounds;
                            Ok(res)
                        }
                        Err(err) => {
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
                    Err(e) if tried_drafting && e.is_oom() => {
                        tracing::warn!("this answer isn't drafted: {e}");
                        self.opts.draft = DraftPolicy::Off;
                        self.phase = undrafted;
                        None
                    }
                    Err(e) => Some(Err(e)),
                }
            }

            GeneratePhase::Decoding(mut st) => {
                let model = self.model;
                let max_tok = self.opts.max_tokens as usize;
                let mut switch_to_lockstep: Option<u32> = None;
                let thought_left = st.thought_left();
                if thought_left == 0 && st.forced.is_empty() && st.at_a_place_to_cut() {
                    // Qwen4 writes no newlines around its tags.
                    let cut = match self.prompt.generation_prefix() {
                        "<think>" => THOUGHT_CUT.replace("\n</think>\n\n", "</think>"),
                        _ => THOUGHT_CUT.to_owned(),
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
                        pending_forward_tok,
                        use_device_argmax,
                        warm_decode_cache,
                        step_idx,
                    } => (|| {
                        if host.is_cancelled() {
                            return Ok(Some(StopReason::Cancelled));
                        }
                        // If a prior token was committed, run its single-token forward pass NOW
                        // (ONLY when the consumer advances past the previous delta!).
                        if let Some(prev_tok) = pending_forward_tok.take() {
                            let decode_cursor = self.session.consumed;
                            let decode_pos = *self
                                .session
                                .history
                                .positions()
                                .last()
                                .unwrap_or(&(decode_cursor as i32));
                            let decode_t0 = Instant::now();
                            let fast_res = try_run_lm_decode_fast(
                                host,
                                self.session,
                                model,
                                st.config_digest,
                                prev_tok,
                                decode_pos,
                                st.prompt_has_mrope,
                                decode_cursor,
                                *use_device_argmax,
                                warm_decode_cache,
                                &wrap_tensor,
                            );
                            match fast_res {
                                Ok(Some(FastDecodeResult::ArgmaxToken(tok_id))) => {
                                    *pending_fast_tok = Some(tok_id);
                                }
                                Ok(Some(FastDecodeResult::Logits(fl))) => {
                                    *next_logits = Some(fl);
                                }
                                Ok(None) => {
                                    let dec_pos_slice: Vec<i32> = if st.prompt_has_mrope {
                                        pack_mrope_1d_slice(&[decode_pos])
                                    } else {
                                        vec![decode_pos]
                                    };
                                    let logits = match run_lm_forward_step(
                                        host,
                                        self.session,
                                        model,
                                        st.config_digest,
                                        &[prev_tok],
                                        &dec_pos_slice,
                                        st.prompt_has_mrope,
                                        decode_cursor,
                                        &[0],
                                        None,
                                        true,
                                        false,
                                        false,
                                        false,
                                        false,
                                        None,
                                        None,
                                        &wrap_tensor,
                                    ) {
                                        Ok(step_out) => step_out.logits.ok_or_else(|| {
                                            AuthorError::InvalidOp {
                                                op: "Request::generate".into(),
                                                detail: "decode step produced no logits".into(),
                                            }
                                        })?,
                                        Err(e)
                                            if is_kv_capacity_err(&e)
                                                && !st.generated_tokens.is_empty() =>
                                        {
                                            return Ok(Some(StopReason::Capacity {
                                                resource: "kv_cache".into(),
                                                retryable: true,
                                            }));
                                        }
                                        Err(e) => return Err(e),
                                    };
                                    *next_logits = Some(logits);
                                }
                                Err(e)
                                    if is_kv_capacity_err(&e)
                                        && !st.generated_tokens.is_empty() =>
                                {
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
                            self.session.consumed = decode_cursor + 1;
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
                                &self.opts,
                                &st.tok,
                                &st.stream_acc.visible_text,
                                st.stream_acc.in_thinking,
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

                        let piece_bytes = st.tok.decode_token_bytes(next_tok).unwrap_or_else(|| {
                            st.tok
                                .id_to_token(next_tok)
                                .unwrap_or("")
                                .as_bytes()
                                .to_vec()
                        });
                        let matched_stop = st.stream_acc.push_bytes(&piece_bytes, Some(host));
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
                        *pending_forward_tok = Some(next_tok);
                        Ok(None)
                    })(),

                    DecodeModeState::Speculative {
                        prefill_logits,
                        pending_anchor,
                        round_idx,
                        draft_k,
                        auto_controller,
                        real_shifted_draft,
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
                                &self.opts,
                                &st.tok,
                                &st.stream_acc.visible_text,
                                st.stream_acc.in_thinking,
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
                            let piece_bytes =
                                st.tok.decode_token_bytes(first_tok).unwrap_or_else(|| {
                                    st.tok
                                        .id_to_token(first_tok)
                                        .unwrap_or("")
                                        .as_bytes()
                                        .to_vec()
                                });
                            let matched_stop = st.stream_acc.push_bytes(&piece_bytes, Some(host));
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
                        let sampling_params = active_sampling_params(&self.opts)?;
                        let cur_draft_k = auto_controller
                            .as_ref()
                            .map_or(*draft_k, AutoDraftController::current_k);
                        let mut used_diagnostic_draft = false;
                        let mut first_proposal_logits: Option<Vec<f32>> = None;
                        let mut draft_dists: Vec<SampleDistribution> = Vec::new();
                        let draft_use_argmax = can_use_device_argmax(&self.opts, host)
                            && !host.should_capture_draft_proposals();
                        let proposals: Vec<u32> = if let Some(rows) =
                            self.session.diagnostic_draft_rounds.pop_front()
                        {
                            used_diagnostic_draft = true;
                            rows.into_iter().take(draft_room).collect()
                        } else if let Some(draft_fn) = *real_shifted_draft {
                            let k = cur_draft_k.min(draft_room);
                            let proposed = (|| -> AuthorResult<Vec<u32>> {
                            host.maybe_inject_speculative_repair_fault("draft_propose")?;
                            let mut props = Vec::with_capacity(k);
                            if let Some(mut cur_carry) = self.session.last_target_carry.clone() {
                                let mut cur_tok = anchor;
                                let mut d_pos = *self
                                    .session
                                    .history
                                    .positions()
                                    .last()
                                    .unwrap_or(&(self.session.consumed as i32));
                                let mut d_cur = self.session.draft_consumed;
                                let mut draft_probe_hist = if draft_use_argmax {
                                    Vec::new()
                                } else {
                                    self.session.history.ids().to_vec()
                                };
                                for j in 0..k {
                                    let d_out = run_draft_forward_step(
                                        host,
                                        self.session,
                                        model,
                                        draft_fn,
                                        st.config_digest,
                                        &[cur_tok],
                                        &[d_pos],
                                        &cur_carry,
                                        d_cur,
                                        true,
                                        draft_use_argmax,
                                        &wrap_tensor,
                                    )?;
                                    d_cur += 1;
                                    d_pos += 1;
                                    let d_tok = if let Some(toks) = d_out.argmax_tokens {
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
                                                &self.opts,
                                                &st.tok,
                                                &st.stream_acc.visible_text,
                                                st.stream_acc.in_thinking,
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
                                                &self.opts,
                                                &st.tok,
                                                &st.stream_acc.visible_text,
                                                st.stream_acc.in_thinking,
                                                self.session.rng_branch,
                                                (st.generated_tokens.len() + j) as u64,
                                            )?
                                        };
                                        draft_probe_hist.push(t);
                                        t
                                    };
                                    props.push(d_tok);
                                    cur_tok = d_tok;
                                    if let Some(h_next) = d_out.hidden {
                                        cur_carry = h_next;
                                    } else {
                                        break;
                                    }
                                }
                            }
                            Ok(props)
                            })();
                            match (proposed, auto_controller.as_mut()) {
                                (Err(err), Some(ctrl)) if !matches!(err, AuthorError::Cancelled) => {
                                    // Drafting is only a speed-up: `Auto` goes on without it.
                                    tracing::warn!("the rest of this answer isn't drafted: {err}");
                                    ctrl.disable();
                                    *real_shifted_draft = None;
                                    draft_dists.clear();
                                    Vec::new()
                                }
                                (proposed, _) => proposed?,
                            }
                        } else {
                            Vec::new()
                        };

                        host.record_draft_proposal(*round_idx, &proposals, first_proposal_logits);

                        let k = proposals.len();
                        st.drafted_total = st.drafted_total.saturating_add(k as u32);

                        // 2. Snapshot ALL pre-round session state for ONE atomic verify /
                        //    selection / repair transaction (Codex P4.3): any error in verify,
                        //    masking, selection, recurrent rollback, or draft repair rolls back
                        //    cleanly so ZERO partial state or callbacks escape!
                        //    On CUDA direct capture-safe verify (`M <= 8`), pre-round conv/GDN
                        //    snapshots live in `spec_conv_snaps[0..keep]` & `spec_gdn_snaps[0]`
                        //    so `interest_count()` stays `1` (ZERO COW churn, 100% graph replay!).
                        let pre_c = self.session.consumed;
                        let pre_draft_c = self.session.draft_consumed;
                        let pre_last_carry = self.session.last_target_carry.clone();
                        let has_recurrent = !self.session.conv_histories.is_empty()
                            || !self.session.gdn_states.is_empty();
                        let want_direct_verify = host.is_cuda_host()
                            && (1..=8).contains(&(1 + k))
                            && kv_bucket_capacity(pre_c + 1 + k).is_multiple_of(128)
                            && self.session.kv_layers.iter().all(|l| {
                                matches!(l.cache, Cache::Full)
                                    && matches!(l.head_dim, 64 | 128 | 256)
                                    && matches!(l.dtype, DType::Bf16 | DType::Fp16)
                                    && host.is_handle_cuda_resident(l.k.handle_id())
                                    && host.is_handle_cuda_resident(l.v.handle_id())
                            })
                            && self
                                .session
                                .conv_histories
                                .values()
                                .all(|t| host.is_handle_cuda_resident(t.handle_id()))
                            && self
                                .session
                                .gdn_states
                                .values()
                                .all(|t| host.is_handle_cuda_resident(t.handle_id()));
                        let mut saved_recurrent: Option<PreRecurrentBackup<'r>> =
                            if has_recurrent && !want_direct_verify {
                                Some((
                                    self.session.conv_histories.clone(),
                                    self.session.gdn_states.clone(),
                                ))
                            } else {
                                None
                            };
                        let verify_use_argmax =
                            want_direct_verify && can_use_device_argmax(&self.opts, host);

                        let mut verify_ids = Vec::with_capacity(1 + k);
                        verify_ids.push(anchor);
                        verify_ids.extend_from_slice(&proposals);
                        let base_pos = *self
                            .session
                            .history
                            .positions()
                            .last()
                            .unwrap_or(&(pre_c as i32));
                        let verify_pos_1d: Vec<i32> = (0..=k).map(|j| base_pos + j as i32).collect();
                        let verify_pos: Vec<i32> = if st.prompt_has_mrope {
                            pack_mrope_1d_slice(&verify_pos_1d)
                        } else {
                            verify_pos_1d.clone()
                        };
                        let out_rows: Vec<i32> = (0..=k as i32).collect();
                        let mut verify_ran_direct = false;

                        let round_tx: AuthorResult<(
                            Vec<u32>,
                            usize,
                            Option<u32>,
                            Option<StopReason>,
                            Option<(usize, Option<Tensor<'r>>)>,
                        )> = (|| {
                            let verify_out = run_lm_forward_step(
                                host,
                                self.session,
                                model,
                                st.config_digest,
                                &verify_ids,
                                &verify_pos,
                                st.prompt_has_mrope,
                                pre_c,
                                &out_rows,
                                None,
                                true,
                                real_shifted_draft.is_some(),
                                real_shifted_draft.is_some(),
                                want_direct_verify && has_recurrent,
                                verify_use_argmax,
                                None,
                                if has_recurrent {
                                    Some(&mut saved_recurrent)
                                } else {
                                    None
                                },
                                &wrap_tensor,
                            )?;
                            verify_ran_direct = verify_out.used_direct;
                            host.maybe_inject_speculative_repair_fault("target_verify_oom")?;

                            let verify_argmax = verify_out.argmax_tokens;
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
                                        &self.opts,
                                        &st.tok,
                                        &probe_stream.visible_text,
                                        probe_stream.in_thinking,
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
                                        &self.opts,
                                        &st.tok,
                                        &probe_stream.visible_text,
                                        probe_stream.in_thinking,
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
                                        let piece_bytes = st
                                            .tok
                                            .decode_token_bytes(target_tok)
                                            .unwrap_or_else(|| {
                                                st.tok
                                                    .id_to_token(target_tok)
                                                    .unwrap_or("")
                                                    .as_bytes()
                                                    .to_vec()
                                            });
                                        if let Some(s) = probe_stream.push_bytes(&piece_bytes, None)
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
                                        &self.opts,
                                        &st.tok,
                                        &probe_stream.visible_text,
                                        probe_stream.in_thinking,
                                        self.session.rng_branch,
                                        (st.generated_tokens.len() + tentative_accepted.len()) as u64,
                                    )?
                                };
                                correction_or_bonus = Some(bonus_tok);
                            }

                            // 4. Execute ALL fallible state repairs BEFORE any publication,
                            //    callback, history mutation, or grammar advance (`P4.3`)!
                            let consumed_in_round = 1 + matched;
                            if consumed_in_round < 1 + k && has_recurrent {
                                if verify_ran_direct {
                                    host.maybe_inject_speculative_repair_fault(
                                        "recurrent_rollback",
                                    )?;
                                    restore_spec_snaps(host, self.session, consumed_in_round)?;
                                } else {
                                    let Some((conv_pre, gdn_pre)) = saved_recurrent.as_ref() else {
                                        return Err(AuthorError::InvalidOp {
                                            op: "Request::generate(speculative)".into(),
                                            detail: "speculative recurrent repair requires a pre-verify conv/GDN backup when direct snapshot verify did not run".into(),
                                        });
                                    };
                                    self.session.conv_histories = conv_pre.clone();
                                    self.session.gdn_states = gdn_pre.clone();
                                    host.maybe_inject_speculative_repair_fault(
                                        "recurrent_rollback",
                                    )?;
                                    let accepted_ids = &verify_ids[..consumed_in_round];
                                    let accepted_pos: Vec<i32> = if st.prompt_has_mrope {
                                        pack_mrope_1d_slice(&verify_pos_1d[..consumed_in_round])
                                    } else {
                                        verify_pos_1d[..consumed_in_round].to_vec()
                                    };
                                    let _ = run_lm_forward_step(
                                        host,
                                        self.session,
                                        model,
                                        st.config_digest,
                                        accepted_ids,
                                        &accepted_pos,
                                        st.prompt_has_mrope,
                                        pre_c,
                                        &[(consumed_in_round - 1) as i32],
                                        Some(consumed_in_round),
                                        false,
                                        false,
                                        false,
                                        false,
                                        false,
                                        None,
                                        None,
                                        &wrap_tensor,
                                    )?;
                                }
                            }

                            let repaired = (|| -> AuthorResult<Option<(usize, Option<Tensor<'r>>)>> {
                            let mut next_draft_state = None;
                            if let (Some(draft_fn), Some(h_verify)) =
                                (*real_shifted_draft, verify_out.hidden)
                            {
                                host.maybe_inject_speculative_repair_fault("draft_repair")?;
                                let mut repair_cur = self.session.draft_consumed;
                                let skip_r0 = !used_diagnostic_draft
                                    && k > 0
                                    && self.session.last_target_carry.is_some();
                                if skip_r0 {
                                    // Proposal step `j = 0` already ran `(anchor, last_target_carry)`
                                    // at `pre_draft_c` with identical inputs & draft KV prefix!
                                    repair_cur += 1;
                                    if consumed_in_round > 1 {
                                        let h_repair = slice_hidden_rows_on_device(
                                            host,
                                            &h_verify,
                                            0,
                                            consumed_in_round - 1,
                                            &wrap_tensor,
                                        )?;
                                        let _ = run_draft_forward_step(
                                            host,
                                            self.session,
                                            model,
                                            draft_fn,
                                            st.config_digest,
                                            &verify_ids[1..consumed_in_round],
                                            &verify_pos_1d[1..consumed_in_round],
                                            &h_repair,
                                            repair_cur,
                                            false,
                                            false,
                                            &wrap_tensor,
                                        )?;
                                        repair_cur += consumed_in_round - 1;
                                    }
                                    let new_carry = slice_hidden_row_on_device(
                                        host,
                                        &self.session.role,
                                        &h_verify,
                                        consumed_in_round - 1,
                                        &wrap_tensor,
                                    )?;
                                    next_draft_state = Some((repair_cur, Some(new_carry)));
                                } else {
                                    let mut prev_carry = self.session.last_target_carry.clone();
                                    for r in 0..consumed_in_round {
                                        if let Some(ref pc) = prev_carry {
                                            let _ = run_draft_forward_step(
                                                host,
                                                self.session,
                                                model,
                                                draft_fn,
                                                st.config_digest,
                                                &[verify_ids[r]],
                                                &[verify_pos_1d[r]],
                                                pc,
                                                repair_cur,
                                                false,
                                                false,
                                                &wrap_tensor,
                                            )?;
                                            repair_cur += 1;
                                        }
                                        prev_carry = Some(slice_hidden_row_on_device(
                                            host,
                                            &self.session.role,
                                            &h_verify,
                                            r,
                                            &wrap_tensor,
                                        )?);
                                    }
                                    next_draft_state = Some((repair_cur, prev_carry));
                                }
                            }
                            Ok(next_draft_state)
                            })();
                            let next_draft_state = match (repaired, auto_controller.as_mut()) {
                                (Err(err), Some(ctrl)) if !matches!(err, AuthorError::Cancelled) => {
                                    tracing::warn!("the rest of this answer isn't drafted: {err}");
                                    ctrl.disable();
                                    None
                                }
                                (repaired, _) => repaired?,
                            };
                            Ok((
                                tentative_accepted,
                                consumed_in_round,
                                correction_or_bonus,
                                terminated_on_match,
                                next_draft_state,
                            ))
                        })();

                        let (
                            tentative_accepted,
                            consumed_in_round,
                            correction_or_bonus,
                            terminated_on_match,
                            next_draft_state,
                        ) = match round_tx {
                            Ok(v) => v,
                            Err(err) => {
                                // Roll back ALL round state atomically so ZERO speculative state,
                                // text deltas, history, or grammar advances escape!
                                // (A graph refused for memory launched nothing, so it left none.)
                                let mut restored = Ok(());
                                if verify_ran_direct && has_recurrent {
                                    restored = restore_spec_snaps(host, self.session, 0);
                                } else if let Some((conv_pre, gdn_pre)) = saved_recurrent {
                                    self.session.conv_histories = conv_pre;
                                    self.session.gdn_states = gdn_pre;
                                }
                                self.session.consumed = pre_c;
                                self.session.draft_consumed = pre_draft_c;
                                self.session.last_target_carry = pre_last_carry;
                                // One token needs less memory than several and the draft head.
                                if auto_controller.is_some() && err.is_oom() && restored.is_ok() {
                                    tracing::warn!("the rest of this answer isn't drafted: {err}");
                                    switch_to_lockstep = Some(anchor);
                                    return Ok(None);
                                }
                                if is_kv_capacity_err(&err) && !st.generated_tokens.is_empty() {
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
                            if verify_ran_direct && has_recurrent {
                                restore_spec_snaps(host, self.session, 0)?;
                            } else if has_recurrent {
                                let Some((conv_pre, gdn_pre)) = saved_recurrent else {
                                    return Err(AuthorError::InvalidOp {
                                        op: "Request::generate(speculative)".into(),
                                        detail: "speculative cancel rollback requires a pre-verify conv/GDN backup when direct snapshot verify did not run".into(),
                                    });
                                };
                                self.session.conv_histories = conv_pre;
                                self.session.gdn_states = gdn_pre;
                            }
                            self.session.consumed = pre_c;
                            self.session.draft_consumed = pre_draft_c;
                            self.session.last_target_carry = pre_last_carry;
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
                                if verify_ran_direct && has_recurrent {
                                    let _ = restore_spec_snaps(host, self.session, 0);
                                } else if let Some((conv_pre, gdn_pre)) = saved_recurrent {
                                    self.session.conv_histories = conv_pre;
                                    self.session.gdn_states = gdn_pre;
                                }
                                self.session.consumed = pre_c;
                                self.session.draft_consumed = pre_draft_c;
                                self.session.last_target_carry = pre_last_carry;
                                return Err(err);
                            }
                        }

                        // 5. ATOMIC COMMIT & PUBLICATION: all repairs & filter commits succeeded!
                        self.session.consumed = pre_c + consumed_in_round;
                        if let Some((new_draft_cur, new_carry)) = next_draft_state {
                            self.session.draft_consumed = new_draft_cur;
                            self.session.last_target_carry = new_carry;
                        }

                        for &acc_tok in &tentative_accepted {
                            st.accepted_total = st.accepted_total.saturating_add(1);
                            st.generated_tokens.push(acc_tok);
                            self.session
                                .history
                                .push_generated_id(acc_tok, TokenKind::Text);
                            let piece_bytes =
                                st.tok.decode_token_bytes(acc_tok).unwrap_or_else(|| {
                                    st.tok
                                        .id_to_token(acc_tok)
                                        .unwrap_or("")
                                        .as_bytes()
                                        .to_vec()
                                });
                            let _ = st.stream_acc.push_bytes(&piece_bytes, Some(host));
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
                            let piece_bytes =
                                st.tok.decode_token_bytes(next_tok).unwrap_or_else(|| {
                                    st.tok
                                        .id_to_token(next_tok)
                                        .unwrap_or("")
                                        .as_bytes()
                                        .to_vec()
                                });
                            let matched_stop = st.stream_acc.push_bytes(&piece_bytes, Some(host));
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
                                ctrl.record_round(k, tentative_accepted.len());
                                *draft_k = ctrl.current_k();
                                if *draft_k > 0 && !auto_draft_vram_ok(host, self.session) {
                                    *draft_k = 0;
                                    ctrl.disable();
                                }
                            }
                            if auto_controller
                                .as_ref()
                                .is_some_and(|c| c.current_k() == 0)
                            {
                                switch_to_lockstep = Some(next_tok);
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
                        &self.opts,
                        *st,
                        stop_reason,
                        out_events,
                        &[],
                    )),
                    Ok(None) => {
                        if let Some(pending_tok) = switch_to_lockstep {
                            self.session.draft_kv_layers.clear();
                            self.session.draft_qsa_states.clear();
                            self.session.draft_consumed = 0;
                            self.session.last_target_carry = None;
                            self.session.spec_conv_snaps.clear();
                            self.session.spec_gdn_snaps.clear();
                            st.mode = DecodeModeState::Lockstep {
                                next_logits: None,
                                pending_fast_tok: None,
                                pending_forward_tok: Some(pending_tok),
                                use_device_argmax: can_use_device_argmax(&self.opts, host),
                                warm_decode_cache: None,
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
            }),
            draft: None,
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
    use crate::author::media::ArtifactStore;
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

    fn tiny_forward<'g>(
        o: &Ops<'g>,
        t: &Toks<'g>,
        p: &Pos<'g>,
        kv: &mut Kv<'g>,
    ) -> AuthorResult<LmOut<'g>> {
        let e_raw = t.embed(o, "emb", 1.0)?;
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
            auto: true,
        }),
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
    fn auto_draft_controller_stops_only_when_drafting_clearly_loses() {
        let rounds = |shares: &[(usize, usize)]| {
            let mut ctrl = AutoDraftController::new(AUTO_DRAFT_K);
            let mut n = 0;
            for &(accepted, times) in shares {
                for _ in 0..times {
                    if ctrl.current_k() == 0 {
                        return n;
                    }
                    ctrl.record_round(AUTO_DRAFT_K, accepted);
                    n += 1;
                }
            }
            n
        };
        let w = AUTO_DRAFT_WINDOW_ROUNDS;
        assert_eq!(rounds(&[(0, 200)]), w / 2, "a useless draft head stops early");
        assert_eq!(rounds(&[(1, 200)]), 200, "half kept pays");
        assert_eq!(rounds(&[(1, w), (0, w / 4), (1, 100)]), w + w / 4 + 100, "a hard stretch");
        assert!(rounds(&[(2, w), (0, 200)]) < 2 * w, "it stops once most are refused");
    }

    #[test]
    fn draft_policy_auto_gating_vram_spill_multimodal_and_force_errors() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let prompt = Tokens::from_ids(&[2, 3, 4]);

        let run_case = |cfg: serde_json::Value,
                        usable: u64,
                        cap: Option<u64>,
                        spilled: bool,
                        toks: &Tokens,
                        opts: &GenerateOptions| {
            let mut sess = make_session(Arc::clone(&store), usable, cap);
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

        let (base, _) = run_case(cfg_true.clone(), 4 << 30, None, false, &prompt, &opts_off);
        let base = base.unwrap();

        // 1. Eligible Auto drafts, and matches baseline bit-exact!
        let (auto_ok, auto_log) =
            run_case(cfg_true.clone(), 4 << 30, None, false, &prompt, &opts_auto);
        let auto_ok = auto_ok.unwrap();
        assert_eq!(auto_ok.tokens, base.tokens);
        assert!(auto_ok.usage.drafted > 0, "eligible Auto must draft tokens");
        assert_eq!(auto_log.first().copied(), Some(AUTO_DRAFT_K));

        // 2. Silently falls back to Off on: has_mtp_draft=false, missing key, tight VRAM cap,
        //    host-spilled KV, grammar active, max_tokens <= 2, and multimodal prompt.
        let mut art_store = ArtifactStore::new();
        let img = art_store.register_image_rgb8(2, 2, vec![128u8; 12]).unwrap();
        let mm_toks = Tokens::from_parts(
            vec![2, 3, 4],
            vec![MediaSpan {
                media_index: 0,
                media: Media::Image(img),
                start: 1,
                len: 1,
                digest: [0u8; 32],
            }],
            vec![TokenKind::Text, TokenKind::Special, TokenKind::Text],
            vec![0, 1, 2],
            Vec::new(),
            Some("m".to_owned()),
            None,
            None,
            String::new(),
            String::new(),
            0,
        );

        let fallback_cases: Vec<(&str, serde_json::Value, u64, Option<u64>, bool, Tokens, GenerateOptions)> = vec![
            ("has_mtp_draft=false", cfg_false.clone(), 4 << 30, None, false, prompt.clone(), opts_auto.clone()),
            ("has_mtp_draft_absent", serde_json::json!({}), 4 << 30, None, false, prompt.clone(), opts_auto.clone()),
            ("tight_vram_cap", cfg_true.clone(), 4 << 30, Some(512 << 20), false, prompt.clone(), opts_auto.clone()),
            ("host_spilled_kv", cfg_true.clone(), 4 << 30, None, true, prompt.clone(), opts_auto.clone()),
            ("multimodal_prompt", cfg_true.clone(), 4 << 30, None, false, mm_toks.clone(), opts_auto.clone()),
            (
                "grammar_active",
                cfg_true.clone(),
                4 << 30,
                None,
                false,
                prompt.clone(),
                GenerateOptions {
                    max_tokens: 6,
                    grammar: Some(Grammar::Tokens(vec![5])),
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ),
            (
                "max_tokens_le_2",
                cfg_true.clone(),
                4 << 30,
                None,
                false,
                prompt.clone(),
                GenerateOptions {
                    max_tokens: 2,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ),
        ];
        for (name, cfg, usable, cap, spilled, toks, opts) in fallback_cases {
            let (res, log) = run_case(cfg, usable, cap, spilled, &toks, &opts);
            let out = res.unwrap_or_else(|e| panic!("Auto fallback {name} must not error: {e}"));
            assert_eq!(out.usage.drafted, 0, "Auto fallback {name} must disable drafting");
            assert!(log.is_empty(), "Auto fallback {name} must record 0 draft rounds");
            assert_eq!(out.tokens, base.tokens[..opts.max_tokens as usize]);
        }

        // 3. Explicit Force(2) STILL returns explicit Unsupported errors on has_mtp_draft=false
        //    and multimodal prompts!
        let opts_force = GenerateOptions {
            max_tokens: 4,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let (err_no_mtp, _) = run_case(cfg_false, 4 << 30, None, false, &prompt, &opts_force);
        assert!(matches!(err_no_mtp, Err(AuthorError::Unsupported { .. })));
        let (err_mm, _) = run_case(cfg_true, 4 << 30, None, false, &mm_toks, &opts_force);
        assert!(matches!(err_mm, Err(AuthorError::Unsupported { .. })));
    }

    #[test]
    fn draft_policy_auto_drafts_from_the_saved_prefix_of_a_chat() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let chat = |draft: DraftPolicy| -> Vec<Generated> {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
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
        for (turn, (drafted, plain)) in
            chat(DraftPolicy::Auto).iter().zip(chat(DraftPolicy::Off)).enumerate()
        {
            assert_eq!(drafted.tokens, plain.tokens, "turn {turn}");
            assert!(drafted.usage.cached >= plain.usage.cached, "turn {turn}");
            assert_eq!(plain.usage.cached > 0, turn > 0, "turn {turn}");
            assert!(drafted.usage.accepted > 0, "turn {turn}");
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
        // Too little memory for several tokens at once is enough for one at a time.
        let stage = "target_verify_oom";
        let auto = run(DraftPolicy::Auto, Some(stage)).unwrap();
        assert_eq!((&auto.tokens, &auto.stop), (&plain.tokens, &plain.stop));
        assert_eq!((auto.usage.drafted, auto.usage.accepted), (AUTO_DRAFT_K as u32, 0));
        let forced = run(DraftPolicy::Force(2), Some(stage)).unwrap();
        assert!(matches!(forced.stop, StopReason::Capacity { .. }), "{:?}", forced.stop);
    }

    #[test]
    fn a_thought_ends_at_its_limit_with_room_left_for_the_answer() {
        const SAID: u32 = 5;
        const CLOSE: u32 = 6;
        // Byte level, as Qwen's: newlines follow `</think>`. Letters it doesn't know are left out.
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
        let cut = tok.encode_with_special_parsing(THOUGHT_CUT, true);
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
                    block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, opts))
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
            let drafts = sess.llm_prefix_cache.entries.iter_mut().filter_map(|e| e.draft.as_mut());
            drafts.zip(with).map(|(d, dev)| std::mem::replace(&mut d.carry, dev)).collect()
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
    fn draft_policy_auto_leaves_a_head_it_may_not_use_alone() {
        static NOT_AUTO: Lm = Lm {
            draft: Some(Draft {
                run: tiny_draft_forward,
                mode: DraftMode::ShiftedOwnKv,
                auto: false,
            }),
            ..TINY_MTP_LM
        };
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer());
        let mut ask = |ids: &[u32], draft| {
            let opts = GenerateOptions { max_tokens: 6, draft, ..GenerateOptions::default() };
            with_request(&mut host, |req| {
                let mut s = req.session("m").reusable();
                block_on(req.generate(&mut s, &Tokens::from_ids(ids), &NOT_AUTO, &opts))
            })
            .unwrap()
        };
        let mut ids = vec![2, 3, 4];
        let cold = ask(&ids, DraftPolicy::Auto);
        ids.extend(&cold.tokens);
        ids.push(3);
        let short_prefix = ask(&ids, DraftPolicy::Auto);
        assert_eq!((cold.usage.drafted, short_prefix.usage.drafted), (0, 0));
        assert!(short_prefix.usage.cached > 0, "it keeps its saved prefix");
        assert!(ask(&ids, DraftPolicy::Force(2)).usage.drafted > 0);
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
            vec![AUTO_DRAFT_K; AUTO_DRAFT_WINDOW_ROUNDS / 2],
            "0% acceptance Auto must stop after half a window, then run lockstep (got {bad_ks:?})"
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

            // Turn 2: grammar forces lockstep (Auto Off) on extending conversation.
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
                    draft: DraftPolicy::Auto,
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
        assert_eq!(t2.usage.drafted, 0, "Turn 2 grammar must disable Auto");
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

    fn dummy_forward<'g>(_o: &Ops<'g>, _t: &Toks<'g>, _p: &Pos<'g>, _kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        Err(AuthorError::Unsupported { op: "dummy".into(), detail: "template test".into() })
    }

    static DUMMY_LM: Lm = Lm { forward: dummy_forward, media: None, draft: None };

    fn test_tokenizer(template: Option<&str>) -> Tokenizer {
        let tok = Tokenizer::from_whitespace_vocab(&[
            "<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "system", "user", "assistant", "guide", "hello", "plan", "reply", "followup",
            "Reasoning", "effort", "is", "set", "to", "off.", "high.", "low.", "xhigh.",
        ]);
        match template {
            Some(t) => tok.with_chat_template(t),
            None => tok,
        }
    }

    fn render(tok: &Tokenizer, turns: &[Turn<'_>], reasoning: Reasoning) -> Tokens {
        let chat = Chat { turns, generation_prompt: true, reasoning, tools: None };
        render_chat_template("llm", &DUMMY_LM, tok, None, &chat).expect("render chat template")
    }

    /// Excerpt of `Qwen4-35B-A3B.jinja`: compact `<think>...</think>`, `preserve_thinking | default(true)`,
    /// and dedicated `Reasoning effort is set to` system turn with `effort == 'off'`.
    const QWEN4_TEMPLATE: &str = r#"{%- macro render_content(content) -%}{{- content -}}{%- endmacro -%}
{%- set effort = 'off' if enable_thinking is false else 'high' -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}{{- '<|im_end|>\n' -}}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{{- '<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}"#;

    const QWEN35_TEMPLATE: &str = r#"{%- macro render_content(c, v) -%}{{- c -}}{%- endmacro -%}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"#;

    const QWEN3_TEMPLATE: &str = r#"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}"#;

    const QWEN38_TEMPLATE: &str = r#"{%- macro render_content(c) -%}{{- c -}}{%- endmacro -%}
{%- if preserve_thinking is undefined %}{%- endif -%}
Reasoning effort is set to xhigh. Please think carefully through the task
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"#;

    const QWEN25_NON_THINKING_TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    #[test]
    fn qwen4_reasoning_off_emits_effort_off_and_closed_compact_think_block() {
        let dialect = TemplateDialect::of(Some(QWEN4_TEMPLATE));
        assert!(dialect.closes_thinking && dialect.opens_thinking && dialect.compact_thinking && dialect.keeps_thinking);
        assert_eq!(dialect.effort_style, EffortStyle::CompactTurn);

        let tok = test_tokenizer(Some(QWEN4_TEMPLATE));
        let u1 = [UserPart::Text("hello")];
        let turns = [Turn::System("guide"), Turn::User(&u1)];

        let off = render(&tok, &turns, Reasoning::Off);
        assert_eq!(
            off.effective_prompt(),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>system\nguide<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        assert_eq!(off.generation_prefix(), "<think></think>");

        // StreamAccumulator sees thinking already closed so it will not open a thinking block.
        let acc = StreamAccumulator::new(0, off.generation_prefix(), Vec::new(), false);
        assert!(!acc.in_thinking && !acc.allow_thinking_open);

        let on = render(&tok, &turns, Reasoning::On);
        assert_eq!(
            on.effective_prompt(),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nguide<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        assert_eq!(on.generation_prefix(), "<think>");

        // Multi-turn history keeps compact `<think>plan</think>reply` across user turns.
        let a1 = [Part::Thinking("plan".to_owned()), Part::Text("reply".to_owned())];
        let u2 = [UserPart::Text("followup")];
        let multi = render(&tok, &[Turn::User(&u1), Turn::Assistant(&a1), Turn::User(&u2)], Reasoning::Off);
        assert!(multi.effective_prompt().contains("<|im_start|>assistant\n<think>plan</think>reply<|im_end|>\n"));
        assert!(multi.effective_prompt().ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn template_dialect_handles_qwen3_qwen35_qwen38_multiline_and_non_thinking_models() {
        let u1 = [UserPart::Text("hello")];
        let turns = [Turn::User(&u1)];

        // Qwen3.5: opens `<think>\n` when On, closes `<think>\n\n</think>\n\n` when Off.
        let off35 = render(&test_tokenizer(Some(QWEN35_TEMPLATE)), &turns, Reasoning::Off);
        assert!(off35.effective_prompt().ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert_eq!(off35.generation_prefix(), "<think>\n\n</think>\n\n");

        // Qwen3: leaves `<think>` to model when On, closes `<think>\n\n</think>\n\n` when Off.
        let tok3 = test_tokenizer(Some(QWEN3_TEMPLATE));
        assert!(render(&tok3, &turns, Reasoning::On).effective_prompt().ends_with("<|im_start|>assistant\n"));
        assert!(render(&tok3, &turns, Reasoning::Off).effective_prompt().ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Community template using real newlines inside `<think>\n\n</think>` (no `\n` escape).
        let d_nl = TemplateDialect::of(Some("{% if enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}"));
        assert!(d_nl.closes_thinking && !d_nl.compact_thinking);

        // Qwen3.8 verbose effort stays Verbose and merges EFFORT_XHIGH on Reasoning::On.
        let d38 = TemplateDialect::of(Some(QWEN38_TEMPLATE));
        assert_eq!(d38.effort_style, EffortStyle::Verbose);
        assert!(d38.keeps_thinking && d38.closes_thinking);
        assert_eq!((d38.effort(Reasoning::Off), d38.effort(Reasoning::On)), ("", EFFORT_XHIGH));

        // Non-thinking Qwen2.5-Instruct template emits bare `<|im_start|>assistant\n`.
        let off25 = render(&test_tokenizer(Some(QWEN25_NON_THINKING_TEMPLATE)), &turns, Reasoning::Off);
        assert!(off25.effective_prompt().ends_with("<|im_start|>assistant\n"));
        assert_eq!(off25.generation_prefix(), "");
    }
}
