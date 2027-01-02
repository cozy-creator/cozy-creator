//! Authoritative 2026-12-22 paper-port math recording facade (`Ops<'g>`) exported in
//! `strassen::prelude` (`A13` Attention & `SeqLayout`, `A14` Multi-GPU `shard_sequence` /
//! `gather_sequence`, `A15` `Moe`, `A16` F32-param `Mod<'g>` / `Rows<'g>` / `Norm` / `expand`).
//!
//! Wraps [`crate::author::net::Net`] (sharing one `GraphBuilder` underneath with zero duplication)
//! while exposing strictly the clean paper-port authoring surface without legacy `all_to_all`,
//! ops-level state, or cyclic-broadcast baggage.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::author::needs::SlotConfig;
use crate::author::net::{
    AuthorError, AuthorResult, BiasMode, CausalConv3d, Index, InputRecorder, Net, RecordedSeq, RecordedSeqSeg,
    Value, WeightResolver, WeightSlot,
};
use crate::exec::graph::{
    AttentionMask, AttentionParams, AttnBiasKind, AttnExtraMeta, AttnSegKind, CanonicalF32, DType,
    GateMode, Layout, Moe, NormKind, OpGraph, OperandQuantMask, PrecisionReq, TensorDesc,
    WeightEncoding,
};
use crate::exec::ulysses::UlyssesRankConfig;

// ============================================================================
// A13 · Attention & Sequence Layout
// ============================================================================

/// Attention visibility semantics of one sequence segment (`A13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SegKind {
    Causal,
    Block,
    Dense,
    Isolated,
}

impl SegKind {
    #[inline]
    pub(crate) const fn to_attn_seg_kind(self) -> AttnSegKind {
        match self {
            Self::Causal => AttnSegKind::Causal,
            Self::Block => AttnSegKind::Block,
            Self::Dense => AttnSegKind::Dense,
            Self::Isolated => AttnSegKind::Isolated,
        }
    }
}

/// Sequence length bucketing rule for reusable compiled executables (`A13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Buckets {
    pub align: usize,
    pub min: usize,
    pub max: Option<usize>,
}

impl Buckets {
    #[inline]
    pub const fn multiple_of(align: usize) -> Self {
        Self {
            align: if align == 0 { 1 } else { align },
            min: 0,
            max: None,
        }
    }

    #[inline]
    pub const fn with_min(mut self, min: usize) -> Self {
        self.min = min;
        self
    }

    #[inline]
    pub const fn with_max(mut self, max: usize) -> Self {
        self.max = Some(max);
        self
    }

    #[inline]
    pub fn round_up(&self, len: usize) -> usize {
        let align = self.align.max(1);
        let floored = len.max(self.min);
        let rounded = floored.next_multiple_of(align);
        match self.max {
            Some(hi) => rounded.min(hi),
            None => rounded,
        }
    }
}

/// One declared modality/attention segment inside a [`SeqLayout`] (`A13`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SeqSegSpec {
    pub name: Cow<'static, str>,
    pub len: usize,
    pub kind: SegKind,
}

/// Request-side sequence layout descriptor bound into a recording as [`Seq<'g>`] via [`crate::author::facade::Bindings`] (`A13`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SeqLayout {
    segments: Vec<SeqSegSpec>,
    buckets: Option<Buckets>,
}

impl SeqLayout {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn seg(mut self, name: impl Into<Cow<'static, str>>, len: usize, kind: SegKind) -> Self {
        self.segments.push(SeqSegSpec {
            name: name.into(),
            len,
            kind,
        });
        self
    }

    pub fn bucket(mut self, b: Buckets) -> Self {
        self.buckets = Some(b);
        self
    }

    pub fn total_len(&self) -> usize {
        self.segments.iter().map(|s| s.len).sum()
    }

    pub fn capacity(&self) -> usize {
        let total = self.total_len();
        match self.buckets {
            Some(b) => b.round_up(total),
            None => total,
        }
    }

    #[inline]
    pub fn segments(&self) -> &[SeqSegSpec] {
        &self.segments
    }
}

/// Recording-scoped sequence layout handle produced by binding [`SeqLayout`] (`A13`).
///
/// Lengths are exposed strictly as bound runtime [`Value<'g>`] handles
/// ([`Self::total_len_value`], [`Self::seg_len_value`]) rather than raw host `usize` accessors so
/// model code cannot accidentally bake variable prompt lengths into compiled graph cache keys
/// (`review-5400-delta` §4 #8).
#[derive(Clone, Copy)]
pub struct Seq<'g> {
    id: u32,
    recorder: InputRecorder<'g>,
    _invariant: PhantomData<fn(&'g ()) -> &'g ()>,
}

impl fmt::Debug for Seq<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Seq").field("id", &self.id).finish()
    }
}

impl PartialEq for Seq<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Seq<'_> {}

impl Hash for Seq<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<'g> Seq<'g> {
    pub(crate) fn from_bound_layout(
        recorder: InputRecorder<'g>,
        layout: &SeqLayout,
        total_val: Value<'g>,
        seg_vals: &[Value<'g>],
    ) -> Self {
        let segments = layout
            .segments()
            .iter()
            .enumerate()
            .map(|(i, s)| RecordedSeqSeg {
                name: s.name.to_string(),
                kind: s.kind.to_attn_seg_kind(),
                len: s.len,
                len_val: seg_vals.get(i).map(|v| v.id()),
            })
            .collect();
        let id = recorder.register_seq(RecordedSeq {
            total_len: layout.total_len(),
            capacity: layout.capacity(),
            total_len_val: Some(total_val.id()),
            segments,
        });
        Self {
            id,
            recorder,
            _invariant: PhantomData,
        }
    }

    pub(crate) fn from_layout_in_recorder(recorder: InputRecorder<'g>, layout: &SeqLayout) -> Self {
        let segments = layout
            .segments()
            .iter()
            .map(|s| RecordedSeqSeg {
                name: s.name.to_string(),
                kind: s.kind.to_attn_seg_kind(),
                len: s.len,
                len_val: None,
            })
            .collect();
        let id = recorder.register_seq(RecordedSeq {
            total_len: layout.total_len(),
            capacity: layout.capacity(),
            total_len_val: None,
            segments,
        });
        Self {
            id,
            recorder,
            _invariant: PhantomData,
        }
    }

    /// Bound runtime `[1] I64` value carrying the total logical sequence length (can be passed
    /// directly to [`Attn::key_len`] or [`Ops::slice_at`] without baking prompt length into the
    /// compiled graph key).
    #[inline]
    pub fn total_len_value(&self) -> Value<'g> {
        self.recorder.seq_total_len_val(self.id)
    }

    /// Bound runtime `[1] I64` value carrying the logical length of segment `name`.
    #[inline]
    pub fn seg_len_value(&self, name: &str) -> AuthorResult<Value<'g>> {
        self.recorder.seq_seg_len_val(self.id, name)
    }

    #[inline]
    pub(crate) fn host_total_len(self) -> usize {
        self.recorder.seq_host_meta(self.id).0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn host_capacity(self) -> usize {
        self.recorder.seq_host_meta(self.id).1
    }

    #[inline]
    pub(crate) fn host_segments(self) -> Vec<(AttnSegKind, usize)> {
        self.recorder.seq_host_meta(self.id).2
    }

    #[inline]
    pub(crate) fn host_segment_count(self) -> usize {
        self.recorder.seq_host_meta(self.id).2.len()
    }
}

/// Sinusoidal half ordering convention for [`TimeEmbed`] (`review-5400-delta` §4 #10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimeEmbedOrder {
    /// `[cos(t * freqs), sin(t * freqs)]` (Diffusers `flip_sin_to_cos = true`, FLUX, SDXL, LTX).
    CosSin,
    /// `[sin(t * freqs), cos(t * freqs)]` (Transformer / ADM / DiT `flip_sin_to_cos = false`).
    SinCos,
}

/// Sinusoidal timestep embedding convention for [`Ops::timestep_embedding`]
/// (`API-REVISION.md` §3 / `review-5400-delta` §4 #10).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TimeEmbed {
    pub scale: f32,
    pub order: TimeEmbedOrder,
    pub shift: f32,
    pub max_period: f32,
    pub round_input: Option<DType>,
}

impl TimeEmbed {
    /// FLUX / Diffusers `Timesteps(flip_sin_to_cos = true, downscale_freq_shift = 0, scale = 1000.0)`.
    pub const FLUX: Self = Self {
        scale: 1000.0,
        order: TimeEmbedOrder::CosSin,
        shift: 0.0,
        max_period: 10_000.0,
        round_input: None,
    };

    /// Diffusers `Timesteps(flip_sin_to_cos = true, downscale_freq_shift = 0, scale = 1000.0)`.
    pub const DIFFUSERS_X1000: Self = Self::FLUX;

    /// Unscaled cos-first (`[cos; sin]`, `scale = 1.0`, `shift = 0.0`, `max_period = 10_000.0`).
    pub const COS_FIRST: Self = Self {
        scale: 1.0,
        order: TimeEmbedOrder::CosSin,
        shift: 0.0,
        max_period: 10_000.0,
        round_input: None,
    };

    /// Unscaled sin-first (`[sin; cos]`, `scale = 1.0`, `shift = 0.0`, `max_period = 10_000.0`).
    pub const SIN_FIRST: Self = Self {
        scale: 1.0,
        order: TimeEmbedOrder::SinCos,
        shift: 0.0,
        max_period: 10_000.0,
        round_input: None,
    };

    /// Sin-first scaled by `10_000.0`.
    pub const SIN_FIRST_X1E4: Self = Self {
        scale: 10_000.0,
        order: TimeEmbedOrder::SinCos,
        shift: 0.0,
        max_period: 10_000.0,
        round_input: None,
    };

    /// Diffusers `downscale_freq_shift = 1.0` (`[cos; sin]`, `scale = 1.0`).
    pub const DIFFUSERS_SHIFT1: Self = Self {
        scale: 1.0,
        order: TimeEmbedOrder::CosSin,
        shift: 1.0,
        max_period: 10_000.0,
        round_input: None,
    };

    /// Qwen / BF16-rounded input convention (`bf16(bf16(t) * 1000.0)`, `[cos; sin]`).
    pub const QWEN: Self = Self {
        scale: 1000.0,
        order: TimeEmbedOrder::CosSin,
        shift: 0.0,
        max_period: 10_000.0,
        round_input: Some(DType::Bf16),
    };

    #[inline]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    #[inline]
    pub const fn with_order(mut self, order: TimeEmbedOrder) -> Self {
        self.order = order;
        self
    }

    #[inline]
    pub const fn with_shift(mut self, shift: f32) -> Self {
        self.shift = shift;
        self
    }

    #[inline]
    pub const fn with_max_period(mut self, max_period: f32) -> Self {
        self.max_period = max_period;
        self
    }

    #[inline]
    pub const fn round_input(mut self, dtype: DType) -> Self {
        self.round_input = Some(dtype);
        self
    }
}

/// Causal masking convention for [`Attn`] (`A13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Causal {
    None,
    BottomRight,
    Block(usize),
}

/// Attention score bias form (`A13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bias<'g> {
    Key(Value<'g>),
    Segment(Value<'g>),
}

/// Caller-policy approximation permission at one attention site (`A13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Approx {
    Exact,
    MayApproximate {
        protect_layers: bool,
        protect_steps: bool,
    },
    /// Dense INT8 MMA attention (`attention_int8_mma`, BF16 activations/output).
    Int8Dense,
    /// NVIDIA Sol 64×64 dynamic block-sparse INT8 attention (`block_sparse_attention_int8_mma`).
    SolBlockSparse {
        sink_tokens: usize,
        sink_q_tokens: Option<usize>,
        tau_bits: u32,
        extra_tokens: usize,
        exact_at_end: bool,
    },
}

impl Approx {
    /// Construct [`Approx::SolBlockSparse`] with `sink_tokens` exact prefix tokens and threshold `tau`.
    #[inline]
    pub const fn sol_block_sparse(sink_tokens: usize, tau: f32) -> Self {
        Self::SolBlockSparse {
            sink_tokens,
            sink_q_tokens: None,
            tau_bits: tau.to_bits(),
            extra_tokens: 0,
            exact_at_end: false,
        }
    }

    /// Construct [`Approx::SolBlockSparse`] with explicit separate exact sink counts for queries
    /// (`sink_q_tokens`) and keys (`sink_k_tokens`), used when cached unprotected KV tokens are
    /// spliced between protected and target tokens (`[P | U_cached | TV]`).
    #[inline]
    pub const fn sol_block_sparse_asymmetric(
        sink_q_tokens: usize,
        sink_k_tokens: usize,
        tau: f32,
    ) -> Self {
        Self::SolBlockSparse {
            sink_tokens: sink_k_tokens,
            sink_q_tokens: Some(sink_q_tokens),
            tau_bits: tau.to_bits(),
            extra_tokens: 0,
            exact_at_end: false,
        }
    }

    /// With up to `extra` single keys outside the chosen blocks exact as well, a multiple of 64 up to 256. Two neighbouring blocks of
    /// queries share them: those that score highest for the mean of both.
    #[must_use]
    pub const fn with_extra_tokens(self, extra: usize) -> Self {
        match self {
            Self::SolBlockSparse { sink_tokens, sink_q_tokens, tau_bits, exact_at_end, .. } => {
                Self::SolBlockSparse { sink_tokens, sink_q_tokens, tau_bits, extra_tokens: extra, exact_at_end }
            }
            other => other,
        }
    }

    /// With the exact rows at the end instead of in front, for a model whose picture comes before its sound and words.
    #[must_use]
    pub const fn exact_at_end(self) -> Self {
        match self {
            Self::SolBlockSparse { sink_tokens, sink_q_tokens, tau_bits, extra_tokens, .. } => {
                Self::SolBlockSparse { sink_tokens, sink_q_tokens, tau_bits, extra_tokens, exact_at_end: true }
            }
            other => other,
        }
    }
}

/// The request's dense self-attention selection. Pass this to each block so the
/// host policy sees the actual sequence length and the block's local index.
#[derive(Clone, Debug, Default)]
pub struct DenseAttention(crate::adapter::AttentionPolicy);

impl DenseAttention {
    #[doc(hidden)]
    pub fn from_policy(policy: crate::adapter::AttentionPolicy) -> Self {
        Self(policy)
    }

    /// Return a copy of this attention selection with additional layer indices protected at
    /// lossless 16-bit precision whenever attention was resolved automatically (i.e. not
    /// explicitly pinned by the caller via `--attention-backend`).
    pub fn with_outlier_layers(mut self, layers: impl IntoIterator<Item = usize>) -> Self {
        if !self.0.explicit_backend {
            for layer in layers {
                if !self.0.outlier_layers.contains(&layer) {
                    self.0.outlier_layers.push(layer);
                }
            }
        }
        self
    }

    /// Returns `true` if `layer` is currently protected as a 16-bit lossless outlier layer.
    #[inline]
    pub fn is_outlier_layer(&self, layer: usize) -> bool {
        self.0.outlier_layers.contains(&layer)
    }

    fn resolve_params<'g>(
        &self,
        ops: &Ops<'g>,
        layer: usize,
        q: Value<'g>,
    ) -> AuthorResult<(Attn<'g>, bool)> {
        use crate::adapter::AttentionBackend;
        let shape = ops.shape(q)?;
        let &[_, seq, heads, dim] = shape.as_slice() else {
            return Err(AuthorError::InvalidShape {
                op: "dense_attention".into(),
                detail: format!("expected [batch, sequence, heads, head_dim], got {shape:?}"),
            });
        };
        let mut params = Attn::new(heads, heads, dim);
        let policy = &self.0;
        if policy.explicit_backend
            && policy.backend == AttentionBackend::FlashAttention
            && (dim != 128 || ops.dtype(q)? != DType::Bf16)
        {
            return Err(AuthorError::Unsupported {
                op: "dense_attention".into(),
                detail: "flash-attention requires BF16 and head_dim=128".into(),
            });
        }
        let int8 = policy.backend == AttentionBackend::Int8Mma
            && !policy.outlier_layers.contains(&layer)
            && seq >= policy.min_seq_len.max(128);
        if int8 {
            params.approx = Approx::MayApproximate {
                protect_layers: false,
                protect_steps: false,
            };
        }
        Ok((params, int8))
    }

    /// Record dense attention over BSHD inputs with matching query and KV head counts.
    /// A precomputed reference prefix can precede the latent KV in the same operation.
    pub fn apply<'g>(
        &self,
        ops: &Ops<'g>,
        layer: usize,
        q: Value<'g>,
        kv: &[(Value<'g>, Value<'g>)],
    ) -> AuthorResult<Value<'g>> {
        let (params, int8) = self.resolve_params(ops, layer, q)?;
        if int8 {
            ops.with_precision(
                PrecisionReq::exact_dense().with_operand_quant(crate::exec::OperandQuantMask::INT8),
            )
            .attention(q, kv, &params)
        } else {
            ops.attention(q, kv, &params)
        }
    }

    /// Record dense attention over live `(q, k_live, v_live)` optionally prepended with a cached
    /// `(k_prefix, v_prefix)` pair from [`crate::author::KvCache`], enforcing the request's
    /// [`crate::adapter::AttentionPolicy`].
    pub fn apply_with_kv_prefix<'g>(
        &self,
        ops: &Ops<'g>,
        layer: usize,
        q: Value<'g>,
        kv_prefix: Option<(Value<'g>, Value<'g>)>,
        kv_live: (Value<'g>, Value<'g>),
    ) -> AuthorResult<Value<'g>> {
        let (params, int8) = self.resolve_params(ops, layer, q)?;
        if int8 {
            ops.with_precision(
                PrecisionReq::exact_dense().with_operand_quant(crate::exec::OperandQuantMask::INT8),
            )
            .sdpa_with_kv_prefix(q, kv_prefix, kv_live, &params)
        } else {
            ops.sdpa_with_kv_prefix(q, kv_prefix, kv_live, &params)
        }
    }
}

/// Unified paper-port attention specification (`A13`, `f0fb08ccc` §5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attn<'g> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: Option<f32>,
    pub causal: Causal,
    pub segments: Option<(Seq<'g>, Seq<'g>)>,
    pub key_len: Option<Value<'g>>,
    pub bias: Option<Bias<'g>>,
    pub query_rows: Option<Value<'g>>,
    pub select: Option<Value<'g>>,
    pub approx: Approx,
    /// Explicit global unpadded query sequence length for pre-sharded Ulysses Sequence Parallelism
    /// (`None` on single-GPU or when inputs are partitioned in-graph via `shard_sequence`).
    pub sequence_parallel_global_seq: Option<usize>,
    /// Optional explicit global unpadded K/V sequence length when `sequence_parallel_global_seq`
    /// is set and `seq_q != seq_k` (e.g., cached KV prefix attention via `sdpa_with_kv_prefix`).
    pub sequence_parallel_global_kv_seq: Option<usize>,
}

impl<'g> Attn<'g> {
    pub const fn new(heads: usize, kv_heads: usize, head_dim: usize) -> Self {
        Self {
            heads,
            kv_heads,
            head_dim,
            scale: None,
            causal: Causal::None,
            segments: None,
            key_len: None,
            bias: None,
            query_rows: None,
            select: None,
            approx: Approx::Exact,
            sequence_parallel_global_seq: None,
            sequence_parallel_global_kv_seq: None,
        }
    }

    /// Configure explicit pre-sharded Ulysses global sequence lengths for asymmetric `seq_q != seq_k`.
    #[inline]
    pub const fn with_sequence_parallel_kv(
        mut self,
        global_seq_q: usize,
        global_seq_kv: usize,
    ) -> Self {
        self.sequence_parallel_global_seq = Some(global_seq_q);
        self.sequence_parallel_global_kv_seq = Some(global_seq_kv);
        self
    }

    #[inline]
    pub const fn with_approx(mut self, approx: Approx) -> Self {
        self.approx = approx;
        self
    }

    #[inline]
    pub const fn with_sequence_parallel(mut self, global_seq: usize) -> Self {
        self.sequence_parallel_global_seq = Some(global_seq);
        self
    }
}

// ============================================================================
// A16 · Compound-Op Parameter Forms (`Mod`, `Rows`, `NormWeight`, `Norm`)
// ============================================================================

/// Broadcast row-mapping rule for [`Mod`] and [`Ops::gate_residual`] (`A16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rows<'g> {
    PerBatch,
    Full,
    Segments(Seq<'g>),
}

/// Normalization affine weight convention for [`Ops::modulate`] / [`Ops::modulate_linear`] (`A16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormWeight {
    None,
    Plain(&'static str),
    ZeroCentered(&'static str),
}

/// Normalization kind + affine weight binding for [`Ops::modulate`] / [`Ops::modulate_linear`] (`A16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Norm {
    pub kind: NormKind,
    pub weight: NormWeight,
}

impl Norm {
    pub const RMS: Self = Self {
        kind: NormKind::RmsNorm,
        weight: NormWeight::None,
    };
    pub const LAYER: Self = Self {
        kind: NormKind::LayerNorm,
        weight: NormWeight::None,
    };

    #[inline]
    pub const fn rms(weight: NormWeight) -> Self {
        Self {
            kind: NormKind::RmsNorm,
            weight,
        }
    }

    #[inline]
    pub const fn layer(weight: NormWeight) -> Self {
        Self {
            kind: NormKind::LayerNorm,
            weight,
        }
    }
}

/// AdaLN modulation parameter bundle (`A16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mod<'g> {
    pub shift: Option<Value<'g>>,
    pub scale: Value<'g>,
    pub rows: Rows<'g>,
}

// ============================================================================
// Clean Paper-Port `Ops<'g>` Recorder
// ============================================================================

/// Scoped paper-port network math recorder (`strassen::prelude::Ops<'g>`).
pub struct Ops<'g> {
    net: Net<'g>,
}

impl<'g> Ops<'g> {
    #[inline]
    fn from_net(net: Net<'g>) -> Self {
        Self { net }
    }

    /// Record a single-output `forward(ops, inputs)` using the default weight slot (`"model"`).
    ///
    /// Low-level harness entry; model operations should use `req.compute` / `req.sample`.
    #[doc(hidden)]
    pub fn record<F>(
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Ops<'a>, &[Value<'a>]) -> AuthorResult<Value<'a>>,
    {
        Self::record_with_slot(WeightSlot::DEFAULT, input_descs, resolver, f)
    }

    /// Record a single-output `forward(ops, inputs)` with an explicit default weight slot name.
    #[doc(hidden)]
    pub fn record_with_slot<F>(
        default_slot: impl Into<String>,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Ops<'a>, &[Value<'a>]) -> AuthorResult<Value<'a>>,
    {
        Self::record_multi_with_slot(default_slot, input_descs, resolver, move |ops, inputs| {
            Ok(vec![f(ops, inputs)?])
        })
    }

    /// Record a multi-output `forward(ops, inputs)` using the default weight slot (`"model"`).
    #[doc(hidden)]
    pub fn record_multi<F>(
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Ops<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Self::record_multi_with_slot(WeightSlot::DEFAULT, input_descs, resolver, f)
    }

    /// Record a multi-output `forward(ops, inputs)` with an explicit default weight slot name.
    #[doc(hidden)]
    pub fn record_multi_with_slot<F>(
        default_slot: impl Into<String>,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Ops<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Self::record_multi_with_slot_and_rank(
            default_slot,
            UlyssesRankConfig::single(),
            input_descs,
            resolver,
            f,
        )
    }

    /// Record a multi-output `forward(ops, inputs)` with explicit slot and Ulysses rank topology.
    #[doc(hidden)]
    pub fn record_multi_with_slot_and_rank<F>(
        default_slot: impl Into<String>,
        ulysses_rank: UlyssesRankConfig,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Ops<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Self::record_multi_with_context(default_slot, ulysses_rank, input_descs, resolver, None, f)
    }

    /// Record a multi-output `forward(ops, inputs)` with explicit slot, Ulysses rank topology,
    /// and validated per-slot JSON configurations (`Ops::config::<C>()`).
    pub(crate) fn record_multi_with_context<F>(
        default_slot: impl Into<String>,
        ulysses_rank: UlyssesRankConfig,
        input_descs: &[(&str, TensorDesc)],
        resolver: &dyn WeightResolver,
        slot_configs: Option<&BTreeMap<String, serde_json::Value>>,
        f: F,
    ) -> AuthorResult<OpGraph>
    where
        F: for<'a> FnOnce(&Ops<'a>, &[Value<'a>]) -> AuthorResult<Vec<Value<'a>>>,
    {
        Net::record_multi_with_context(
            default_slot,
            ulysses_rank,
            input_descs,
            resolver,
            slot_configs,
            |net, vals| {
                // Borrow `net` via zero-cost sub("") copy referencing the same interior-mutable sink.
                let ops = Ops::from_net(net.sub(""));
                f(&ops, vals)
            },
        )
    }

    /// Scoped view bound to a named checkpoint weight slot with a fresh empty prefix.
    pub fn slot(&self, role: impl AsRef<str>) -> AuthorResult<Ops<'g>> {
        self.net.slot(role).map(Self::from_net)
    }

    /// Return a scoped [`Ops`] bound to `role` with an explicit per-calculation adapter subset
    /// built via `req.adapter_set(role, names)?` (`API-REVISION.md` A9).
    pub fn slot_with(
        &self,
        role: impl AsRef<str>,
        set: &crate::author::needs::AdapterSet,
    ) -> AuthorResult<Ops<'g>> {
        self.net.slot_with(role, set).map(Self::from_net)
    }

    /// Active per-calculation adapter subset bound via [`Self::slot_with`], if any.
    #[inline]
    pub fn active_adapter_subset(&self) -> Option<&[String]> {
        self.net.active_adapter_subset()
    }

    /// Read the scoped role's validated typed configuration (`SlotConfig`) (`f0fb08ccc` §4).
    pub fn config<C: SlotConfig>(&self) -> AuthorResult<C> {
        self.net.config::<C>()
    }

    /// Mark an upstream named tap site (live ONLY when selected in requested `Taps`) (`f0fb08ccc` §4).
    pub fn tap_layer(&self, name: &'static str, layer: Option<usize>, v: Value<'g>) -> Value<'g> {
        self.net.tap_layer(name, layer, v)
    }

    pub(crate) fn recorded_taps(&self) -> Vec<(&'static str, Option<usize>, Value<'g>)> {
        self.net.recorded_taps()
    }

    /// Return a child [`Ops`] with `name` appended to the dot-separated key prefix.
    pub fn sub(&self, name: impl AsRef<str>) -> Ops<'g> {
        Self::from_net(self.net.sub(name))
    }

    /// Return a scoped [`Ops`] overriding the default D5 [`PrecisionReq`] for sensitive layers.
    pub fn with_precision(&self, req: PrecisionReq) -> Ops<'g> {
        Self::from_net(self.net.with_precision(req))
    }

    /// Record an indexed transformer/residual block region under `"{collection}.{idx}"`.
    pub fn block<T>(
        &self,
        idx: usize,
        collection: &str,
        f: impl FnOnce(&Ops<'g>) -> AuthorResult<T>,
    ) -> AuthorResult<T> {
        self.net
            .block(idx, collection, |child| f(&Ops::from_net(child.sub(""))))
    }

    /// Record a named block region under prefix `name`.
    pub fn block_named<T>(
        &self,
        name: &str,
        f: impl FnOnce(&Ops<'g>) -> AuthorResult<T>,
    ) -> AuthorResult<T> {
        self.net
            .block_named(name, |child| f(&Ops::from_net(child.sub(""))))
    }

    #[inline]
    pub(crate) fn input_recorder(&self) -> InputRecorder<'g> {
        self.net.input_recorder()
    }

    #[inline]
    pub fn current_slot(&self) -> &str {
        self.net.current_slot()
    }
    #[inline]
    pub fn current_prefix(&self) -> &str {
        self.net.current_prefix()
    }
    pub fn desc(&self, val: Value<'g>) -> AuthorResult<TensorDesc> {
        self.net.desc(val)
    }
    pub fn shape(&self, val: Value<'g>) -> AuthorResult<Vec<usize>> {
        self.net.shape(val)
    }
    pub fn dtype(&self, val: Value<'g>) -> AuthorResult<DType> {
        self.net.dtype(val)
    }
    pub fn layout(&self, val: Value<'g>) -> AuthorResult<Layout> {
        self.net.layout(val)
    }
    pub fn has_weight(&self, local_key: &str) -> bool {
        self.net.has_weight(local_key)
    }
    pub fn weight_desc(&self, key: &str) -> Option<TensorDesc> {
        self.net.weight_desc(key)
    }
    pub fn weight_encoding(&self, local_key: &str) -> AuthorResult<WeightEncoding> {
        self.net.weight_encoding(local_key)
    }
    pub fn weight_tensor_cast(
        &self,
        local_key: &str,
        shape: &[usize],
        target_dtype: DType,
    ) -> AuthorResult<Value<'g>> {
        self.net.weight_tensor_cast(local_key, shape, target_dtype)
    }

    // ------------------------------------------------------------------------
    // A13 · Unified Attention (multi-source K/V, automatic SP + true Seq lengths)
    // ------------------------------------------------------------------------

    /// Scaled dot-product attention over `q` and one or more logical `(k, v)` sources (`A13`).
    ///
    /// - Multi-source `kv` concatenates logically along the key sequence axis (single source = zero
    ///   copy) and computes the exact summed valid key length across every source.
    /// - If `q` and `kv` are partitioned via [`Self::shard_sequence`], sequence-parallel Ulysses
    ///   execution is enabled automatically with TRUE unpadded lengths from each operand (never
    ///   inheriting only source 0's length or clamping unpartitioned K/V to `q`'s length).
    /// - Enforces segment masks (`Causal`, `Block`, `Dense`, `Isolated`), `Causal::Block(n)`,
    ///   dynamic runtime `key_len`, and additive `Bias::Key` / `Bias::Segment` on both CPU and CUDA.
    /// - Refuses `Bias::Key` with [`Approx::SolBlockSparse`]: a key in a block that isn't exact would lose its bias.
    ///   [`Self::attention_with_sinks`] is the way to have both.
    pub fn attention(
        &self,
        q: Value<'g>,
        kv: &[(Value<'g>, Value<'g>)],
        p: &Attn<'g>,
    ) -> AuthorResult<Value<'g>> {
        if let (Some(Bias::Key(_)), Approx::SolBlockSparse { .. }) = (p.bias, p.approx) {
            return Err(AuthorError::Unsupported {
                op: "attention".into(),
                detail: "sparse attention drops a key's bias where the key isn't exact; attention_with_sinks keeps its biases on exact keys".into(),
            });
        }
        self.attend(q, kv, p)
    }

    /// [`Self::attention`] for callers who know that every key with a bias is exact.
    fn attend(&self, q: Value<'g>, kv: &[(Value<'g>, Value<'g>)], p: &Attn<'g>) -> AuthorResult<Value<'g>> {
        if kv.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "attention".into(),
                detail: "attention requires at least one (k, v) source".into(),
            });
        }
        let q_desc = self.net.desc(q)?;
        if q_desc.shape.len() != 4 {
            return Err(AuthorError::InvalidShape {
                op: "attention".into(),
                detail: format!(
                    "attention q expects 4D [B, S, H, D], got {:?}",
                    q_desc.shape
                ),
            });
        }
        if p.query_rows.is_some() {
            return Err(AuthorError::Unsupported {
                op: "attention".into(),
                detail: "attention query_rows subsetting not yet supported on current backend"
                    .into(),
            });
        }
        if p.select.is_some() {
            return Err(AuthorError::Unsupported {
                op: "attention".into(),
                detail: "sparse attention select indices not yet supported on current backend"
                    .into(),
            });
        }
        let batch = q_desc.shape[0];
        let world_size = self.net.ulysses_rank().world_size;

        // Compute the true logical valid length of every K/V source and trim any single-rank
        // trailing pad before concatenating multiple K/V sources so padding never lands between
        // concatenated sources (`review-5400-delta` A3).
        let mut sum_kv_valid = 0usize;
        let mut any_kv_part = false;
        let mut trimmed_ks = Vec::with_capacity(kv.len());
        let mut trimmed_vs = Vec::with_capacity(kv.len());
        let structural = self.net.with_precision(PrecisionReq::exact_dense());
        for &(ki, vi) in kv {
            let kd = self.net.desc(ki)?;
            let vd = self.net.desc(vi)?;
            if kd.shape.len() != 4 || vd.shape != kd.shape {
                return Err(AuthorError::InvalidShape {
                    op: "attention".into(),
                    detail: format!(
                        "attention k/v source expects matching 4D [B, S, H_kv, D], got k={:?}, v={:?}",
                        kd.shape, vd.shape
                    ),
                });
            }
            let kp = self.net.value_partition(ki).filter(|pt| pt.axis == 1);
            if kp.is_some() {
                any_kv_part = true;
            }
            let valid_i = kp.map_or(kd.shape[1], |pt| pt.global_len);
            sum_kv_valid =
                sum_kv_valid
                    .checked_add(valid_i)
                    .ok_or_else(|| AuthorError::InvalidShape {
                        op: "attention".into(),
                        detail: "joint K/V valid length overflow".into(),
                    })?;
            if kv.len() > 1 && world_size <= 1 && valid_i < kd.shape[1] {
                trimmed_ks.push(structural.slice(ki, 1, 0, valid_i)?);
                trimmed_vs.push(structural.slice(vi, 1, 0, valid_i)?);
            } else {
                trimmed_ks.push(ki);
                trimmed_vs.push(vi);
            }
        }

        let (k, v) = if kv.len() == 1 {
            (trimmed_ks[0], trimmed_vs[0])
        } else {
            (
                structural.concat(&trimmed_ks, 1)?,
                structural.concat(&trimmed_vs, 1)?,
            )
        };
        let k_desc = self.net.desc(k)?;
        let q_part = self.net.value_partition(q).filter(|pt| pt.axis == 1);
        let q_valid = q_part.map_or(q_desc.shape[1], |pt| pt.global_len);
        // Only enable cross-rank Ulysses All-to-All when both Q and K/V participate in sequence
        // sharding (either via in-graph `shard_sequence` or explicit pre-sharded Ulysses mode).
        let sp = (q_part.is_some() && any_kv_part) || p.sequence_parallel_global_seq.is_some();

        let (global_seq_q, global_seq_kv, q_segments, k_segments) = match p.segments {
            Some((q_seq, kv_seq)) => (
                Some(q_seq.host_total_len()),
                Some(kv_seq.host_total_len()),
                q_seq.host_segments(),
                kv_seq.host_segments(),
            ),
            None => {
                if let Some(gseq_q) = p.sequence_parallel_global_seq {
                    let gseq_kv = if let Some(explicit_kv) = p.sequence_parallel_global_kv_seq {
                        explicit_kv
                    } else if k_desc.shape[1] == q_desc.shape[1] {
                        gseq_q
                    } else if kv.len() > 1 {
                        let last_k = self.net.desc(trimmed_ks[trimmed_ks.len() - 1])?;
                        if last_k.shape[1] == q_desc.shape[1] {
                            let last_valid = self
                                .net
                                .value_partition(trimmed_ks[trimmed_ks.len() - 1])
                                .filter(|pt| pt.axis == 1)
                                .map_or(last_k.shape[1], |pt| pt.global_len);
                            let prefix_valid = sum_kv_valid.saturating_sub(last_valid);
                            prefix_valid.checked_add(gseq_q).ok_or_else(|| {
                                AuthorError::InvalidShape {
                                    op: "attention".into(),
                                    detail: "sequence-parallel global KV length overflow".into(),
                                }
                            })?
                        } else {
                            return Err(AuthorError::InvalidOp {
                                op: "attention".into(),
                                detail: format!(
                                    "Attn.sequence_parallel_global_seq={gseq_q} with asymmetric q_len={} != k_len={} requires Attn.sequence_parallel_global_kv_seq",
                                    q_desc.shape[1], k_desc.shape[1]
                                ),
                            });
                        }
                    } else {
                        return Err(AuthorError::InvalidOp {
                            op: "attention".into(),
                            detail: format!(
                                "Attn.sequence_parallel_global_seq={gseq_q} with asymmetric q_len={} != k_len={} requires Attn.sequence_parallel_global_kv_seq",
                                q_desc.shape[1], k_desc.shape[1]
                            ),
                        });
                    };
                    (Some(gseq_q), Some(gseq_kv), Vec::new(), Vec::new())
                } else if q_part.is_some() || any_kv_part || sum_kv_valid != k_desc.shape[1] {
                    (Some(q_valid), Some(sum_kv_valid), Vec::new(), Vec::new())
                } else {
                    (None, None, Vec::new(), Vec::new())
                }
            }
        };

        let mut extra_inputs = Vec::new();
        let key_len_input = if let Some(kl_val) = p.key_len {
            let kl_desc = self.net.desc(kl_val)?;
            if !matches!(kl_desc.dtype, DType::I64 | DType::I32) {
                return Err(AuthorError::InvalidOp {
                    op: "attention".into(),
                    detail: format!(
                        "attention key_len requires I64 or I32 dtype, got {}",
                        kl_desc.dtype
                    ),
                });
            }
            let n = kl_desc.numel()?;
            if n != 1 && n != batch {
                return Err(AuthorError::InvalidShape {
                    op: "attention".into(),
                    detail: format!(
                        "attention key_len shape {:?} must have 1 or batch ({batch}) elements",
                        kl_desc.shape
                    ),
                });
            }
            let idx = 3 + extra_inputs.len();
            extra_inputs.push(kl_val);
            Some(idx)
        } else {
            None
        };

        let bias_input = if let Some(bias) = p.bias {
            match bias {
                Bias::Key(b_val) => {
                    let bd = self.net.desc(b_val)?;
                    if !matches!(bd.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
                        return Err(AuthorError::InvalidOp {
                            op: "attention".into(),
                            detail: format!(
                                "attention Bias::Key requires float dtype, got {}",
                                bd.dtype
                            ),
                        });
                    }
                    if bd.shape.is_empty() || bd.shape.len() > 4 {
                        return Err(AuthorError::InvalidShape {
                            op: "attention".into(),
                            detail: format!(
                                "attention Bias::Key expects rank 1..=4, got {:?}",
                                bd.shape
                            ),
                        });
                    }
                    let idx = 3 + extra_inputs.len();
                    extra_inputs.push(b_val);
                    Some((idx, AttnBiasKind::Key))
                }
                Bias::Segment(b_val) => {
                    if q_segments.is_empty() || k_segments.is_empty() {
                        return Err(AuthorError::InvalidOp {
                            op: "attention".into(),
                            detail: "attention Bias::Segment requires non-empty Attn.segments"
                                .into(),
                        });
                    }
                    let bd = self.net.desc(b_val)?;
                    if !matches!(bd.dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
                        return Err(AuthorError::InvalidOp {
                            op: "attention".into(),
                            detail: format!(
                                "attention Bias::Segment requires float dtype, got {}",
                                bd.dtype
                            ),
                        });
                    }
                    let (nq, nk) = (q_segments.len(), k_segments.len());
                    if bd.shape.len() < 2
                        || bd.shape.len() > 4
                        || bd.shape[bd.shape.len() - 2] != nq
                        || bd.shape[bd.shape.len() - 1] != nk
                    {
                        return Err(AuthorError::InvalidShape {
                            op: "attention".into(),
                            detail: format!(
                                "attention Bias::Segment expects trailing [{nq}, {nk}], got {:?}",
                                bd.shape
                            ),
                        });
                    }
                    let idx = 3 + extra_inputs.len();
                    extra_inputs.push(b_val);
                    Some((idx, AttnBiasKind::Segment))
                }
            }
        } else {
            None
        };

        let attn_extra = AttnExtraMeta {
            q_segments,
            k_segments,
            key_len_input,
            bias_input,
        };
        let mask = match (p.causal, p.approx) {
            (Causal::None, Approx::SolBlockSparse { sink_tokens, sink_q_tokens, tau_bits, extra_tokens, exact_at_end }) => {
                AttentionMask::SolBlockSparse { block_size: 64, sink_tokens, sink_q_tokens, tau: CanonicalF32::from_bits(tau_bits), extra_tokens, exact_at_end }
            }
            (Causal::None, _) => AttentionMask::Dense,
            (Causal::BottomRight, _) => AttentionMask::Causal,
            (Causal::Block(block_size), _) => AttentionMask::BlockSparse { block_size },
        };
        let params = AttentionParams {
            heads: p.heads,
            kv_heads: p.kv_heads,
            head_dim: p.head_dim,
            mask,
            scale: p.scale.map(CanonicalF32::new),
        };
        let prec_override = match p.approx {
            Approx::Exact => Some(PrecisionReq::exact_dense()),
            Approx::MayApproximate { .. } => None,
            Approx::Int8Dense | Approx::SolBlockSparse { .. } => {
                Some(PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8))
            }
        };
        self.net.attention_ext(
            "attn",
            q,
            k,
            v,
            params,
            sp,
            global_seq_q,
            global_seq_kv,
            prec_override,
            &extra_inputs,
            Some(attn_extra),
        )
    }

    /// Attention in which each query head may also look at nothing: `sinks` `[heads]` are learned scores that take their part of the
    /// weights and bring no value (MAGI-2).
    ///
    /// A sink becomes 128 empty keys in front, each with an equal share of it. One would do by the formula, but the kernels in 8 bits
    /// round the weights of 128 keys together, and a strong sink would take the precision from its neighbours.
    ///
    /// With [`Approx::SolBlockSparse`] the empty keys are exact for every query and stand beside the exact rows that `p` names, outside.
    pub fn attention_with_sinks(&self, q: Value<'g>, (k, v): (Value<'g>, Value<'g>), sinks: Value<'g>, p: &Attn<'g>) -> AuthorResult<Value<'g>> {
        const PLACES: usize = 128;
        let rows = self.net.desc(k)?.shape.get(1).copied().unwrap_or(0);
        let share = -(PLACES as f32).ln();
        let each = self.add(sinks, self.clamp(sinks, share, share)?)?;
        let each = self.cast_if_needed(self.reshape(each, &[1, p.heads, 1, 1])?, DType::F32)?;
        let behind = matches!(p.approx, Approx::SolBlockSparse { exact_at_end: true, .. });
        let (beside, of_places) = if behind { ((rows, 0), (0, PLACES)) } else { ((0, rows), (PLACES, 0)) };
        let bias = self.pad(self.expand(each, &[1, p.heads, 1, PLACES])?, &[(0, 0), (0, 0), (0, 0), beside])?;
        let empty = [(0, 0), of_places, (0, 0), (0, 0)];
        let kv = (self.pad(k, &empty)?, self.pad(v, &empty)?);
        let approx = match p.approx {
            Approx::SolBlockSparse { sink_tokens, sink_q_tokens, tau_bits, extra_tokens, exact_at_end } => {
                // In front, the count for the queries follows from the keys before them, the empty ones and cached ones alike.
                let sink_q_tokens = sink_q_tokens.or(exact_at_end.then_some(sink_tokens));
                Approx::SolBlockSparse { sink_tokens: PLACES + sink_tokens, sink_q_tokens, tau_bits, extra_tokens, exact_at_end }
            }
            other => other,
        };
        self.attend(q, &[kv], &Attn { bias: Some(Bias::Key(bias)), approx, ..*p })
    }

    /// Scaled dot-product attention over live `(q, k_live, v_live)` optionally prepended with a
    /// cached `(k_prefix, v_prefix)` pair from [`crate::author::KvCache`] (`cr-577`).
    ///
    /// - When `kv_prefix` is `Some((k_cached, v_cached))` with `k_cached.shape[1] > 0`, attends
    ///   `q` over `concat([k_cached, k_live], axis=1)` and `concat([v_cached, v_live], axis=1)`
    ///   while preserving exact valid sequence lengths, head counts, causal/Sol-sparse masks, and
    ///   precision contracts in `p`.
    /// - **Positional encoding contract:** `k_cached` MUST already be **post-RoPE with absolute
    ///   token positions** consistent with the RoPE positions applied to `q` and `kv_live.0` (this
    ///   helper performs pure KV concatenation + SDPA and does not re-apply RoPE).
    /// - When `kv_prefix` is `None` (e.g. step-0 clean-condition pass or empty LLM cache) or has
    ///   zero cached tokens, attends directly over `(k_live, v_live)` with zero extra concat ops.
    pub fn sdpa_with_kv_prefix(
        &self,
        q: Value<'g>,
        kv_prefix: Option<(Value<'g>, Value<'g>)>,
        kv_live: (Value<'g>, Value<'g>),
        p: &Attn<'g>,
    ) -> AuthorResult<Value<'g>> {
        let Some((k_pref, v_pref)) = kv_prefix else {
            return self.attention(q, &[kv_live], p);
        };
        let kp_desc = self.net.desc(k_pref)?;
        let vp_desc = self.net.desc(v_pref)?;
        let kl_desc = self.net.desc(kv_live.0)?;
        let vl_desc = self.net.desc(kv_live.1)?;
        if kp_desc.shape.len() != 4 || vp_desc.shape != kp_desc.shape {
            return Err(AuthorError::InvalidShape {
                op: "sdpa_with_kv_prefix".into(),
                detail: format!(
                    "cached KV prefix expects matching 4D [B, S_prefix, H_kv, D], got k={:?}, v={:?}",
                    kp_desc.shape, vp_desc.shape
                ),
            });
        }
        if kl_desc.shape.len() != 4 || vl_desc.shape != kl_desc.shape {
            return Err(AuthorError::InvalidShape {
                op: "sdpa_with_kv_prefix".into(),
                detail: format!(
                    "live KV expects matching 4D [B, S_live, H_kv, D], got k={:?}, v={:?}",
                    kl_desc.shape, vl_desc.shape
                ),
            });
        }
        if kp_desc.shape[0] != kl_desc.shape[0]
            || kp_desc.shape[2] != kl_desc.shape[2]
            || kp_desc.shape[3] != kl_desc.shape[3]
        {
            return Err(AuthorError::InvalidShape {
                op: "sdpa_with_kv_prefix".into(),
                detail: format!(
                    "cached KV prefix {:?} and live KV {:?} must match on [B, H_kv, D]",
                    kp_desc.shape, kl_desc.shape
                ),
            });
        }
        if kp_desc.dtype != kl_desc.dtype || vp_desc.dtype != vl_desc.dtype {
            return Err(AuthorError::InvalidOp {
                op: "sdpa_with_kv_prefix".into(),
                detail: format!(
                    "cached KV prefix dtypes ({}, {}) must match live KV dtypes ({}, {})",
                    kp_desc.dtype, vp_desc.dtype, kl_desc.dtype, vl_desc.dtype
                ),
            });
        }
        if kp_desc.shape[1] == 0 {
            return self.attention(q, &[kv_live], p);
        }
        self.attention(q, &[(k_pref, v_pref), kv_live], p)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kv_attention(
        &self,
        name: &str,
        q: Value<'g>,
        k_new: Option<Value<'g>>,
        v_new: Option<Value<'g>>,
        k_prefix: Option<Value<'g>>,
        v_prefix: Option<Value<'g>>,
        prefix_len: Option<Value<'g>>,
        valid_q_len: Value<'g>,
        kv_len_i32: Option<Value<'g>>,
        scatter_pos: Option<Value<'g>>,
        scatter_into_prefix: bool,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        mask: AttentionMask,
        scale: Option<CanonicalF32>,
        sliding_window: Option<u32>,
        select_blocks: Option<Value<'g>>,
        select_block_size: usize,
        mask_dense_up_to: usize,
        precision_override: Option<PrecisionReq>,
    ) -> AuthorResult<Value<'g>> {
        self.net.kv_attention(
            name,
            q,
            k_new,
            v_new,
            k_prefix,
            v_prefix,
            prefix_len,
            valid_q_len,
            kv_len_i32,
            scatter_pos,
            scatter_into_prefix,
            heads,
            kv_heads,
            head_dim,
            mask,
            scale,
            sliding_window,
            select_blocks,
            select_block_size,
            mask_dense_up_to,
            precision_override,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn concat_update_in0_tail(
        &self,
        prev_hist: Value<'g>,
        x: Value<'g>,
        axis: usize,
        snap_out: Option<Value<'g>>,
    ) -> AuthorResult<Value<'g>> {
        self.net.concat_update_in0_tail(prev_hist, x, axis, snap_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_net_op(
        &self,
        name: &str,
        q: Value<'g>,
        k: Value<'g>,
        v: Value<'g>,
        gate: Value<'g>,
        beta: Value<'g>,
        state_in: Option<Value<'g>>,
        valid_rows: Value<'g>,
        in_place_state: bool,
        state_snap: Option<Value<'g>>,
    ) -> AuthorResult<(Value<'g>, Value<'g>)> {
        self.net.delta_net_op(
            name,
            q,
            k,
            v,
            gate,
            beta,
            state_in,
            valid_rows,
            in_place_state,
            state_snap,
        )
    }

    /// Qwen4Exp PLE signed-sqrt dot gate applied to broadcast value (`out = value * sigmoid(sign(s)*sqrt(max(|s|, 1e-6)))`).
    pub fn ple_gate_value(
        &self,
        key: Value<'g>,
        query: Value<'g>,
        value: Value<'g>,
    ) -> AuthorResult<Value<'g>> {
        self.net.ple_gate_value(key, query, value)
    }

    /// `scale * sum_s(x[t, s] * sigmoid(gate[t, s]))`: `S` parallel streams `[T, S, D]` into `[T, D]`,
    /// under a gate per element (`[T, S, D]`, its values before the sigmoid) or per stream (`[T, S]` in F32). The read side of gated
    /// hyper-connections.
    pub fn gated_stream_sum(
        &self,
        x: Value<'g>,
        gate: Value<'g>,
        scale: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net.gated_stream_sum(x, gate, scale)
    }

    /// `x[t, s] + scale * sigmoid(gate[t, s]) * y[t]`: `y: [T, D]` into each stream of `x: [T, S, D]`,
    /// under a gate per stream (`[T, S]`, its values before the sigmoid). The write side of gated hyper-connections.
    pub fn gated_stream_add(
        &self,
        x: Value<'g>,
        y: Value<'g>,
        gate: Value<'g>,
        scale: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net.gated_stream_add(x, y, gate, scale)
    }

    /// As [`Self::gated_stream_add`], with the streams mixed first: `sum_j(M[t, s, j] * x[t, j]) + scale * sigmoid(gate[t, s]) * y[t]`.
    /// `M[t]` is doubly stochastic, by `iterations` of Sinkhorn-Knopp from `mix: [T, S, S]`, its logits. Gate and logits are F32.
    pub fn mixed_stream_add(&self, x: Value<'g>, y: Value<'g>, gate: Value<'g>, mix: Value<'g>, scale: f32, iterations: u32) -> AuthorResult<Value<'g>> {
        self.net.mixed_stream_add(x, y, gate, mix, scale, iterations)
    }

    /// QSA sparse lightning-indexer cache update + compact `[seq_q, top_k_blocks + 2]` `I32`
    /// block-index builder (sorted ascending pool IDs + `[n_valid, query_pos]`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_index_blocks(
        &self,
        name: &str,
        idx_q: Value<'g>,
        idx_k_raw: Value<'g>,
        pos_ids: Value<'g>,
        prefix_len: Option<Value<'g>>,
        valid_q_len: Value<'g>,
        key_cache: Option<Value<'g>>,
        pooled_keys: Option<Value<'g>>,
        scatter_pos: Option<Value<'g>>,
        k_norm_key: &str,
        n_idx_heads: usize,
        idx_dim: usize,
        kpool: usize,
        top_k_blocks: usize,
        rope_dim: usize,
        rope_interleaved: bool,
        rope_theta: f32,
        mrope_sections: [i32; 4],
        eps: f32,
        zero_centered_k_norm: bool,
        in_place_cache: bool,
    ) -> AuthorResult<(Value<'g>, Option<(Value<'g>, Value<'g>)>)> {
        self.net.qsa_index_blocks(
            name,
            idx_q,
            idx_k_raw,
            pos_ids,
            prefix_len,
            valid_q_len,
            key_cache,
            pooled_keys,
            scatter_pos,
            k_norm_key,
            n_idx_heads,
            idx_dim,
            kpool,
            top_k_blocks,
            rope_dim,
            rope_interleaved,
            rope_theta,
            mrope_sections,
            eps,
            zero_centered_k_norm,
            in_place_cache,
        )
    }

    // ------------------------------------------------------------------------
    // A14 · Multi-GPU by Declaration (`shard_sequence` / `gather_sequence`)
    // ------------------------------------------------------------------------

    /// Bind a [`SeqLayout`] into a recording-local [`Seq<'g>`] handle (`A13`/`A14`).
    #[inline]
    pub fn seq(&self, layout: &SeqLayout) -> Seq<'g> {
        Seq::from_layout_in_recorder(self.input_recorder(), layout)
    }

    /// Declare sequence partitioning along `axis` with true unpadded sequence layout `seq` (`A14`).
    pub fn shard_sequence(
        &self,
        x: Value<'g>,
        axis: usize,
        seq: Seq<'g>,
    ) -> AuthorResult<Value<'g>> {
        self.net.shard_sequence_raw(x, axis, seq.host_total_len())
    }

    /// Re-assemble a sequence-partitioned tensor back to its full unpadded sequence length (`A14`).
    pub fn gather_sequence(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.gather_sequence(x)
    }

    /// Sinusoidal timestep embedding (`review-5400-delta` §4 #10, e.g. `TimeEmbed::FLUX`).
    pub fn timestep_embedding(
        &self,
        t: Value<'g>,
        dim: usize,
        cfg: TimeEmbed,
    ) -> AuthorResult<Value<'g>> {
        let round_bf16 = match cfg.round_input {
            None => false,
            Some(DType::Bf16) => true,
            Some(other) => {
                return Err(AuthorError::Unsupported {
                    op: "timestep_embedding".into(),
                    detail: format!(
                        "timestep_embedding round_input only supports DType::Bf16, got {other}"
                    ),
                });
            }
        };
        self.net.timestep_embedding(
            t,
            dim,
            cfg.scale,
            matches!(cfg.order, TimeEmbedOrder::CosSin),
            cfg.shift,
            cfg.max_period,
            round_bf16,
        )
    }

    /// Opt-in named activation probe for `cozy-eval` parity (`review-5400-delta` §4 #10).
    ///
    /// Performs zero host readback when tapping is disabled.
    pub fn tap(&self, name: &str, v: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.tap(name, v)
    }

    // ------------------------------------------------------------------------
    // A15 · MoE
    // ------------------------------------------------------------------------

    /// Record a Mixture-of-Experts FFN layer (`A15`) with router, routed experts, and shared experts.
    pub fn moe(&self, scope: &str, x: Value<'g>, m: &Moe) -> AuthorResult<Value<'g>> {
        self.net.moe(scope, x, m)
    }

    // ------------------------------------------------------------------------
    // A16 · Compound-Op Parameter Forms (`Mod`, `Rows`, `Norm`, `expand`)
    // ------------------------------------------------------------------------

    fn validate_rows_rule(
        &self,
        op: &str,
        x: Value<'g>,
        param: Value<'g>,
        rows: Rows<'g>,
        allow_scalar: bool,
    ) -> AuthorResult<()> {
        let x_desc = self.net.desc(x)?;
        let p_desc = self.net.desc(param)?;
        let dim = *x_desc
            .shape
            .last()
            .ok_or_else(|| AuthorError::InvalidShape {
                op: op.to_owned(),
                detail: "activation must have rank >= 1".to_owned(),
            })?;
        if allow_scalar && p_desc.numel()? == 1 {
            return Ok(());
        }
        let x_rows = x_desc.numel()? / dim.max(1);
        let p_rows = p_desc.numel()? / dim.max(1);
        let batch = x_desc.shape[0];
        match rows {
            Rows::PerBatch => {
                let ok = p_rows == 1
                    || (p_rows == batch
                        && ((p_desc.shape.len() == 2 && p_desc.shape[0] == batch)
                            || (p_desc.shape.len() == x_desc.shape.len()
                                && p_desc.shape[0] == batch
                                && p_desc.shape[1..p_desc.shape.len() - 1]
                                    .iter()
                                    .all(|&d| d == 1))));
                if !ok {
                    return Err(AuthorError::InvalidShape {
                        op: op.to_owned(),
                        detail: format!(
                            "Rows::PerBatch expects [B, D] or [B, 1, ..., D] (B={batch}), got {:?} for x={:?}",
                            p_desc.shape, x_desc.shape
                        ),
                    });
                }
            }
            Rows::Full => {
                if p_rows != x_rows {
                    return Err(AuthorError::InvalidShape {
                        op: op.to_owned(),
                        detail: format!(
                            "Rows::Full expects {x_rows} rows matching x={:?}, got {:?} ({p_rows} rows)",
                            x_desc.shape, p_desc.shape
                        ),
                    });
                }
            }
            Rows::Segments(seq) => {
                if p_rows != x_rows && p_rows != seq.host_segment_count() {
                    return Err(AuthorError::InvalidShape {
                        op: op.to_owned(),
                        detail: format!(
                            "Rows::Segments expects {} segment rows or full {x_rows} rows, got {:?}",
                            seq.host_segment_count(),
                            p_desc.shape
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// AdaLN modulation `(1 + scale) * norm(x, eps) + shift` accepting F32 `shift`/`scale`
    /// alongside BF16/FP16 activations and refusing cyclic row broadcast (`A16`).
    pub fn modulate(
        &self,
        x: Value<'g>,
        m: &Mod<'g>,
        norm: Norm,
        eps: f32,
    ) -> AuthorResult<Value<'g>> {
        self.validate_rows_rule("modulate", x, m.scale, m.rows, false)?;
        if let Some(sh) = m.shift {
            self.validate_rows_rule("modulate", x, sh, m.rows, false)?;
        }
        let (weight_key, zero_centered) = match norm.weight {
            NormWeight::None => (None, false),
            NormWeight::Plain(k) => (Some(k), false),
            NormWeight::ZeroCentered(k) => (Some(k), true),
        };
        self.net.modulate_ext(
            weight_key,
            x,
            m.shift,
            m.scale,
            eps,
            norm.kind,
            zero_centered,
        )
    }

    /// Fused AdaLN modulation + Linear projection (`A16`, optional bias).
    pub fn modulate_linear(
        &self,
        key: &str,
        x: Value<'g>,
        m: &Mod<'g>,
        norm: Norm,
        eps: f32,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        self.modulate_linear_with_bias(key, x, m, norm, eps, out_features, BiasMode::Optional)
    }

    /// Fused AdaLN modulation + bias-free Linear projection (`A16`, `BiasMode::None`).
    /// Prevents `ProbeWeightResolver` from emitting phantom `.bias` tensors during manifest derivation.
    pub fn modulate_linear_no_bias(
        &self,
        key: &str,
        x: Value<'g>,
        m: &Mod<'g>,
        norm: Norm,
        eps: f32,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        self.modulate_linear_with_bias(key, x, m, norm, eps, out_features, BiasMode::None)
    }

    #[allow(clippy::too_many_arguments)]
    fn modulate_linear_with_bias(
        &self,
        key: &str,
        x: Value<'g>,
        m: &Mod<'g>,
        norm: Norm,
        eps: f32,
        out_features: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.validate_rows_rule("modulate_linear", x, m.scale, m.rows, false)?;
        if let Some(sh) = m.shift {
            self.validate_rows_rule("modulate_linear", x, sh, m.rows, false)?;
        }
        let (norm_weight_key, zero_centered) = match norm.weight {
            NormWeight::None => (None, false),
            NormWeight::Plain(k) => (Some(k), false),
            NormWeight::ZeroCentered(k) => (Some(k), true),
        };
        self.net.modulate_linear_ext(
            x,
            m.shift,
            m.scale,
            key,
            out_features,
            eps,
            norm.kind,
            norm_weight_key,
            zero_centered,
            bias_mode,
        )
    }

    /// F32-safe gated residual `x + mode(gate) * y` accepting F32 `gate` and `[1]` scalar gates
    /// while refusing cyclic row broadcast (`A16`).
    pub fn gate_residual(
        &self,
        x: Value<'g>,
        y: Value<'g>,
        gate: Value<'g>,
        rows: Rows<'g>,
        mode: GateMode,
    ) -> AuthorResult<Value<'g>> {
        self.validate_rows_rule("gate_residual", x, gate, rows, true)?;
        self.net.gate_residual(x, y, gate, mode)
    }

    /// Explicit singleton-axis broadcast expansion (`A16`).
    pub fn expand(&self, x: Value<'g>, shape: &[usize]) -> AuthorResult<Value<'g>> {
        self.net.expand(x, shape)
    }

    // ------------------------------------------------------------------------
    // Standard Neural Network & Tensor Ops (forwarded cleanly to `Net<'g>`)
    // ------------------------------------------------------------------------

    pub fn linear(&self, name: &str, x: Value<'g>, out_features: usize) -> AuthorResult<Value<'g>> {
        self.net.linear(name, x, out_features)
    }
    pub fn linear_bias(
        &self,
        name: &str,
        x: Value<'g>,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net.linear_bias(name, x, out_features)
    }
    pub fn linear_opt_bias(
        &self,
        name: &str,
        x: Value<'g>,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net.linear_opt_bias(name, x, out_features)
    }
    fn cast_for_linear_weight(&self, name: &str, x: Value<'g>) -> AuthorResult<Value<'g>> {
        let x_dt = self.dtype(x)?;
        let w_dt = match self.weight_encoding(&format!("{name}.weight"))? {
            WeightEncoding::F32 => DType::F32,
            WeightEncoding::Bf16 => DType::Bf16,
            WeightEncoding::F16 => DType::Fp16,
            _ => x_dt,
        };
        if x_dt != w_dt {
            self.cast(x, w_dt)
        } else {
            Ok(x)
        }
    }
    /// Linear projection `y = x @ W^T` casting `x` to match the stored dense weight dtype
    /// (`F32`, `Bf16`, or `Fp16`; quantized weights keep `x`'s dtype).
    pub fn linear_auto_cast(
        &self,
        name: &str,
        x: Value<'g>,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        let x_in = self.cast_for_linear_weight(name, x)?;
        self.net.linear(name, x_in, out_features)
    }
    /// Linear projection with required bias `y = x @ W^T + b` casting `x` to match the stored
    /// dense weight dtype (`F32`, `Bf16`, or `Fp16`; quantized weights keep `x`'s dtype).
    pub fn linear_bias_auto_cast(
        &self,
        name: &str,
        x: Value<'g>,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        let x_in = self.cast_for_linear_weight(name, x)?;
        self.net.linear_bias(name, x_in, out_features)
    }
    /// Linear projection with optional bias casting `x` to match the stored dense weight dtype.
    pub fn linear_opt_bias_auto_cast(
        &self,
        name: &str,
        x: Value<'g>,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        let x_in = self.cast_for_linear_weight(name, x)?;
        self.net.linear_opt_bias(name, x_in, out_features)
    }
    pub fn linear_with_keys(
        &self,
        name: &str,
        weight_key: &str,
        bias_key: Option<&str>,
        x: Value<'g>,
        out_features: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .linear_with_keys(name, weight_key, bias_key, x, out_features)
    }
    pub fn rms_norm(&self, name: &str, x: Value<'g>, eps: f32) -> AuthorResult<Value<'g>> {
        self.net.rms_norm(name, x, eps)
    }
    pub fn rms_norm_weighted(&self, name: &str, x: Value<'g>, eps: f32) -> AuthorResult<Value<'g>> {
        self.net.rms_norm_weighted(name, x, eps)
    }
    pub fn rms_norm_zero_centered(
        &self,
        name: &str,
        x: Value<'g>,
        eps: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net.rms_norm_zero_centered(name, x, eps)
    }
    pub fn rms_norm_with_weight(
        &self,
        name: &str,
        weight_key: &str,
        weight_shape: &[usize],
        x: Value<'g>,
        eps: f32,
        zero_centered: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .rms_norm_with_weight(name, weight_key, weight_shape, x, eps, zero_centered)
    }
    pub fn layer_norm(
        &self,
        name: &str,
        x: Value<'g>,
        eps: f32,
        affine: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net.layer_norm(name, x, eps, affine)
    }
    pub fn group_norm(
        &self,
        name: &str,
        x: Value<'g>,
        groups: usize,
        eps: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net.group_norm(name, x, groups, eps)
    }
    pub fn conv2d(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> AuthorResult<Value<'g>> {
        self.net
            .conv2d(name, x, out_channels, kernel, stride, padding)
    }
    #[allow(clippy::too_many_arguments)]
    /// Active weight slot name for this recording scope.
    pub fn slot_name(&self) -> &str {
        self.net.slot_name()
    }

    pub fn conv2d_grouped(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net.conv2d_grouped(
            name,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            groups,
            bias_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_grouped_with_weight_key(
        &self,
        name: &str,
        weight_key: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net.conv2d_grouped_with_weight_key(
            name,
            weight_key,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            groups,
            bias_mode,
        )
    }
    pub fn conv3d(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
    ) -> AuthorResult<Value<'g>> {
        self.net
            .conv3d(name, x, out_channels, kernel, stride, padding)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_grouped(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net.conv3d_grouped(
            name,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            groups,
            bias_mode,
        )
    }
    /// 3D convolution with channels last (`[N, T, H, W, C]`) whose temporal kernel sees only the past, in one op with what
    /// surrounds it in a residual block: GroupNorm over each frame, SiLU and padding before it, and a sum after it. The
    /// second value is there if [`CausalConv3d::keep`] asks for frames. On a card, norm and padding take a number of
    /// channels that 8 divides.
    pub fn causal_conv3d(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: [usize; 3],
        with: CausalConv3d<'g, '_>,
    ) -> AuthorResult<(Value<'g>, Option<Value<'g>>)> {
        self.net.causal_conv3d(name, x, out_channels, kernel, with)
    }
    pub fn qk_norm_rope(
        &self,
        q: Value<'g>,
        k: Value<'g>,
        cos: Value<'g>,
        sin: Value<'g>,
        eps: f32,
    ) -> AuthorResult<(Value<'g>, Value<'g>)> {
        self.net.qk_norm_rope(q, k, cos, sin, eps)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_named(
        &self,
        q: Value<'g>,
        k: Value<'g>,
        cos: Value<'g>,
        sin: Value<'g>,
        q_norm_name: &str,
        k_norm_name: &str,
        eps: f32,
        interleaved: bool,
    ) -> AuthorResult<(Value<'g>, Value<'g>)> {
        self.net
            .qk_norm_rope_named(q, k, cos, sin, q_norm_name, k_norm_name, eps, interleaved)
    }
    pub fn silu_mul(&self, gate: Value<'g>, up: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.silu_mul(gate, up)
    }
    pub fn swiglu_packed(&self, proj: Value<'g>, gate_first: bool) -> AuthorResult<Value<'g>> {
        self.net.swiglu_packed(proj, gate_first)
    }
    /// As [`Self::swiglu_packed`] with GPT-OSS's clamps: `min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1)`.
    pub fn clamped_swiglu_packed(&self, proj: Value<'g>, gate_first: bool) -> AuthorResult<Value<'g>> {
        self.net.clamped_swiglu_packed(proj, gate_first)
    }
    pub fn swiglu_linear(
        &self,
        name: &str,
        proj: Value<'g>,
        gate_first: bool,
        out_features: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .swiglu_linear(name, proj, gate_first, out_features, bias_mode)
    }
    pub fn rope(
        &self,
        x: Value<'g>,
        cos: Value<'g>,
        sin: Value<'g>,
        interleaved: bool,
        theta: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net.rope(x, cos, sin, interleaved, theta)
    }
    /// Logical token embedding gather `table[ids]` (`f0fb08ccc` §4/§5).
    pub fn embedding(&self, table: &str, ids: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.embedding(table, ids)
    }
    pub(crate) fn rows_off_card(&self, table: &str) -> AuthorResult<Option<(String, usize, DType)>> {
        self.net.rows_off_card(table)
    }
    /// Indexed row gather along `axis` (`inputs = [x, indices]`, `f0fb08ccc` §4/§5).
    pub fn gather_rows(
        &self,
        x: Value<'g>,
        indices: Value<'g>,
        axis: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net.gather_rows(x, indices, axis)
    }
    /// Device-side greedy argmax over 1-row float logits -> `[1]` `I32` token ID (`cr-445`).
    pub(crate) fn argmax(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.argmax(x)
    }
    /// Position-indexed RoPE / NeoX (`inputs = [x, pos]`, `f0fb08ccc` §4/§5).
    pub fn rope_pos(
        &self,
        x: Value<'g>,
        pos: Value<'g>,
        rot_dim: usize,
        interleaved: bool,
        theta: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .rope_pos_sections(x, pos, rot_dim, interleaved, theta, [0, 0, 0, 0])
    }
    /// Position-indexed M-RoPE / IM-RoPE with explicit axis sections (`f0fb08ccc` §4/§5).
    pub fn rope_pos_sections(
        &self,
        x: Value<'g>,
        pos: Value<'g>,
        rot_dim: usize,
        interleaved: bool,
        theta: f32,
        sections: [i32; 4],
    ) -> AuthorResult<Value<'g>> {
        self.net
            .rope_pos_sections(x, pos, rot_dim, interleaved, theta, sections)
    }
    /// Position-indexed 2D Vision RoPE (`GGML_ROPE_TYPE_VISION`, `rot_dim == head_dim / 2`, `cr-445` M2).
    pub fn rope_vision_pos(
        &self,
        x: Value<'g>,
        pos: Value<'g>,
        rot_dim: usize,
        theta: f32,
        sections: [i32; 4],
    ) -> AuthorResult<Value<'g>> {
        self.net
            .rope_vision_pos(x, pos, rot_dim, theta, sections)
    }
    pub fn add(&self, a: Value<'g>, b: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.add(a, b)
    }
    pub fn subtract(&self, a: Value<'g>, b: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.subtract(a, b)
    }
    pub fn mul(&self, a: Value<'g>, b: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.mul(a, b)
    }
    pub fn silu(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.silu(x)
    }
    pub fn gelu(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.gelu(x)
    }
    pub fn gelu_erf(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.gelu_erf(x)
    }
    pub fn quick_gelu(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.quick_gelu(x)
    }
    pub fn scale(&self, x: Value<'g>, factor: f32) -> AuthorResult<Value<'g>> {
        self.net.scale(x, factor)
    }
    pub fn scale_by(&self, x: Value<'g>, scalar: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.scale_by(x, scalar)
    }
    pub fn clamp(&self, x: Value<'g>, min: f32, max: f32) -> AuthorResult<Value<'g>> {
        self.net.clamp(x, min, max)
    }
    pub fn relu(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.relu(x)
    }
    pub fn leaky_relu(&self, x: Value<'g>, negative_slope: f32) -> AuthorResult<Value<'g>> {
        self.net.leaky_relu(x, negative_slope)
    }
    pub fn sigmoid(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.sigmoid(x)
    }
    pub fn softplus(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.softplus(x)
    }
    /// Fused HF Qwen3.5 GDN log-decay gate `-exp(clamp(a_log, -20, 20)) * softplus(alpha + dt_bias)`.
    pub fn gdn_decay_gate(
        &self,
        alpha: Value<'g>,
        a_log_key: &str,
        dt_bias_key: &str,
    ) -> AuthorResult<Value<'g>> {
        self.net.gdn_decay_gate(alpha, a_log_key, dt_bias_key)
    }
    pub fn two_sigmoid(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.two_sigmoid(x)
    }
    pub fn weight_tensor(
        &self,
        local_key: &str,
        shape: &[usize],
        dtype: DType,
    ) -> AuthorResult<Value<'g>> {
        self.net.weight_tensor(local_key, shape, dtype)
    }
    pub fn permute(&self, x: Value<'g>, dims: &[usize]) -> AuthorResult<Value<'g>> {
        if let Some(p) = self.net.value_partition(x)
            && dims.get(p.axis).copied() != Some(p.axis)
        {
            return Err(AuthorError::InvalidOp {
                op: "permute".into(),
                detail: format!(
                    "cannot permute sequence-partitioned axis {} before gather_sequence",
                    p.axis
                ),
            });
        }
        self.net.permute(x, dims)
    }
    pub fn pixel_shuffle_2d(&self, x: Value<'g>, factor: usize) -> AuthorResult<Value<'g>> {
        self.net.pixel_shuffle_2d(x, factor)
    }
    pub fn pad(&self, x: Value<'g>, pads: &[(usize, usize)]) -> AuthorResult<Value<'g>> {
        if let Some(p) = self.net.value_partition(x)
            && pads.get(p.axis).is_some_and(|&(b, a)| b != 0 || a != 0)
        {
            return Err(AuthorError::InvalidOp {
                op: "pad".into(),
                detail: format!(
                    "cannot pad along sequence-partitioned axis {} before gather_sequence",
                    p.axis
                ),
            });
        }
        self.net.pad(x, pads)
    }
    pub fn upsample_nearest_2x(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.upsample_nearest_2x(x)
    }
    pub fn pad_2d(
        &self,
        x: Value<'g>,
        pad_bottom: usize,
        pad_right: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net.pad_2d(x, pad_bottom, pad_right)
    }
    pub fn batch_norm_2d(
        &self,
        name: &str,
        x: Value<'g>,
        eps: f32,
        abs_var: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net.batch_norm_2d(name, x, eps, abs_var)
    }
    pub fn adaptive_avg_pool2d_1x1(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.adaptive_avg_pool2d_1x1(x)
    }
    pub fn interpolate_2d_bilinear(
        &self,
        x: Value<'g>,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .interpolate_2d_bilinear(x, out_h, out_w, align_corners)
    }
    pub fn interpolate_2d_bicubic(
        &self,
        x: Value<'g>,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .interpolate_2d_bicubic(x, out_h, out_w, align_corners)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn window_partition_shift(
        &self,
        x: Value<'g>,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .window_partition_shift(x, h, w, hp, wp, h_sp, w_sp, shift_h, shift_w)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn window_attention(
        &self,
        qkv: Value<'g>,
        rpb: Option<Value<'g>>,
        num_heads: usize,
        h_sp: usize,
        w_sp: usize,
        hp: usize,
        wp: usize,
        shift_h: usize,
        shift_w: usize,
        scale: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net.window_attention(
            qkv, rpb, num_heads, h_sp, w_sp, hp, wp, shift_h, shift_w, scale,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn window_attention_3d(
        &self,
        q: Value<'g>,
        k: Value<'g>,
        v: Value<'g>,
        tq: usize,
        tk: usize,
        height: usize,
        width: usize,
        windows: &[[usize; 2]],
        temporal_window: usize,
        clamp: bool,
        scale: Option<f32>,
    ) -> AuthorResult<Value<'g>> {
        self.net.window_attention_3d(
            q,
            k,
            v,
            tq,
            tk,
            height,
            width,
            windows,
            temporal_window,
            clamp,
            scale,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn window_unpartition_unshift(
        &self,
        x: Value<'g>,
        batch: usize,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .window_unpartition_unshift(x, batch, h, w, hp, wp, h_sp, w_sp, shift_h, shift_w)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d(
        &self,
        name: &str,
        x: Value<'g>,
        offset: Value<'g>,
        mask: Option<Value<'g>>,
        out_channels: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net.deform_conv2d(
            name,
            x,
            offset,
            mask,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            groups,
            bias_mode,
        )
    }
    pub fn mul_spatial_gate(&self, x: Value<'g>, gate: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.mul_spatial_gate(x, gate)
    }
    pub fn l2_normalize_rows(&self, x: Value<'g>, eps: f32) -> AuthorResult<Value<'g>> {
        self.net.l2_normalize_rows(x, eps)
    }
    pub fn bmm_nt(&self, a: Value<'g>, b: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.bmm_nt(a, b)
    }
    pub fn scale_softmax_rows(
        &self,
        x: Value<'g>,
        scales_key: Option<&str>,
    ) -> AuthorResult<Value<'g>> {
        self.net.scale_softmax_rows(x, scales_key)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        groups: usize,
        pad_mode: u8,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net.conv1d(
            name,
            x,
            out_channels,
            kernel,
            stride,
            pad_left,
            pad_right,
            dilation,
            groups,
            pad_mode,
            bias_mode,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        name: &str,
        x: Value<'g>,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
        bias_mode: BiasMode,
    ) -> AuthorResult<Value<'g>> {
        self.net.conv_transpose1d(
            name,
            x,
            out_channels,
            kernel,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
            bias_mode,
        )
    }
    pub fn snake1d(
        &self,
        name: &str,
        x: Value<'g>,
        alpha_key: &str,
        alpha_shape: &[usize],
        alpha_logscale: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .snake1d(name, x, alpha_key, alpha_shape, alpha_logscale)
    }
    pub fn snake_beta(
        &self,
        name: &str,
        x: Value<'g>,
        alpha_key: &str,
        beta_key: &str,
        param_shape: &[usize],
        alpha_logscale: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .snake_beta(name, x, alpha_key, beta_key, param_shape, alpha_logscale)
    }
    pub fn kaiser_sinc_resample1d(
        &self,
        name: &str,
        x: Value<'g>,
        filter_key: &str,
        filter_len: usize,
        ratio: usize,
        upsample: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .kaiser_sinc_resample1d(name, x, filter_key, filter_len, ratio, upsample)
    }
    pub fn cast(&self, x: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
        self.net.cast(x, target)
    }
    /// Cast `x` to `target` only when `self.dtype(x)? != target` (zero-op when dtypes already match).
    #[inline]
    pub fn cast_if_needed(&self, x: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
        if self.dtype(x)? != target {
            self.net.cast(x, target)
        } else {
            Ok(x)
        }
    }
    pub fn reshape(
        &self,
        x: Value<'g>,
        target_shape: impl Into<Vec<usize>>,
    ) -> AuthorResult<Value<'g>> {
        self.net.reshape(x, target_shape)
    }
    pub fn slice(
        &self,
        x: Value<'g>,
        axis: usize,
        start: usize,
        len: usize,
    ) -> AuthorResult<Value<'g>> {
        if let Some(p) = self.net.value_partition(x)
            && p.axis == axis
        {
            return Err(AuthorError::InvalidOp {
                op: "slice".into(),
                detail: format!(
                    "cannot slice along sequence-partitioned axis {axis} before gather_sequence"
                ),
            });
        }
        self.net.slice(x, axis, start, len)
    }
    /// Slice `x` along `axis` starting at a static or runtime-bound `i64` [`Index`] for `len`
    /// elements (`API-REVISION` A5).
    pub fn slice_at(
        &self,
        x: Value<'g>,
        axis: usize,
        start: Index<'g>,
        len: usize,
    ) -> AuthorResult<Value<'g>> {
        if let Some(p) = self.net.value_partition(x)
            && p.axis == axis
        {
            return Err(AuthorError::InvalidOp {
                op: "slice_at".into(),
                detail: format!(
                    "cannot slice_at along sequence-partitioned axis {axis} before gather_sequence"
                ),
            });
        }
        self.net.slice_at(x, axis, start, len)
    }
    /// Functional sub-region update writing `update` into `base` at static or runtime-bound
    /// `(axis, Index)` offsets (`API-REVISION` A5).
    pub fn write_slice(
        &self,
        base: Value<'g>,
        at: &[(usize, Index<'g>)],
        update: Value<'g>,
    ) -> AuthorResult<Value<'g>> {
        if let Some(p) = self.net.value_partition(base)
            && at.iter().any(|&(ax, _)| ax == p.axis)
        {
            return Err(AuthorError::InvalidOp {
                op: "write_slice".into(),
                detail: format!(
                    "cannot write_slice along sequence-partitioned axis {} before gather_sequence",
                    p.axis
                ),
            });
        }
        self.net.write_slice(base, at, update)
    }
    pub fn concat(&self, inputs: &[Value<'g>], axis: usize) -> AuthorResult<Value<'g>> {
        if inputs
            .iter()
            .any(|&v| self.net.value_partition(v).is_some_and(|p| p.axis == axis))
        {
            return Err(AuthorError::InvalidOp {
                op: "concat".into(),
                detail: format!(
                    "cannot concat along sequence-partitioned axis {axis} before gather_sequence"
                ),
            });
        }
        self.net.concat(inputs, axis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::net::MemoryWeightResolver;
    use crate::exec::graph::OpKind;

    /// Wanted are the numbers of MAGI-2's own formulas (`_apply_hpre`, `_sinkhorn_knopp`, `_hyper_connect`) in 64 bits, for the second row.
    #[test]
    fn streams_are_read_and_mixed_as_in_magi_2() {
        use crate::exec::kernels::ExecTarget;
        use crate::exec::planner::compile_plan_ladder;
        use crate::exec::{LiveExecBackend, execute_plan};
        const ROWS: usize = 3;
        const DIM: usize = 2;
        let desc = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
        let inputs = [("x", desc(&[ROWS, 4, DIM])), ("y", desc(&[ROWS, DIM])), ("gate", desc(&[ROWS, 4])), ("mix", desc(&[ROWS, 4, 4]))];
        let graph = Ops::record_multi(&inputs, &MemoryWeightResolver::new(), |ops, v| {
            Ok(vec![ops.gated_stream_sum(v[0], v[2], 1.0)?, ops.mixed_stream_add(v[0], v[1], v[2], v[3], 2.0, 20)?])
        })
        .unwrap();
        let some = |n: usize, step: usize, size: f32| -> Vec<u8> { (0..n).flat_map(|i| ((((i * step + 3) % 17) as f32 / 8.0 - 1.0) * size).to_le_bytes()).collect() };
        let feed = [some(ROWS * 4 * DIM, 5, 1.0), some(ROWS * DIM, 7, 1.0), some(ROWS * 4, 11, 1.0), some(ROWS * 16, 13, 2.0)];
        let feed = graph.inputs.iter().copied().zip(feed).collect();
        let plan = compile_plan_ladder(&graph, ExecTarget::CpuRef, &crate::exec::expert_slots::tests::budget()).unwrap().primary().unwrap().clone();
        let out = execute_plan(&graph, &plan, &mut LiveExecBackend::new(crate::Engine::cpu(crate::SmArch::Sm120)), &feed).unwrap();
        let row = |at: usize, n: usize| -> Vec<f32> { out.outputs[&graph.outputs[at]][n * 4..2 * n * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() };

        let want = [vec![-0.356_488_38, 0.291_317_18], vec![-0.953_891, -0.928_508, -1.220_523, 0.096_362, -0.871_371, 0.140_006, -1.527_86, 0.057_944]];
        for (at, want) in want.iter().enumerate() {
            let got = row(at, want.len());
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{got:?} for {want:?}");
        }
    }

    #[test]
    fn linear_auto_cast_and_cast_if_needed_match_dense_weight_encoding() {
        let mut weights = MemoryWeightResolver::new();
        weights.insert(WeightSlot::DEFAULT, "w_f32.weight", 4 * 4 * 4, WeightEncoding::F32);
        weights.insert(WeightSlot::DEFAULT, "w_f32.bias", 4 * 4, WeightEncoding::F32);
        weights.insert(WeightSlot::DEFAULT, "w_bf16.weight", 4 * 4 * 2, WeightEncoding::Bf16);
        weights.insert(WeightSlot::DEFAULT, "w_f16.weight", 4 * 4 * 2, WeightEncoding::F16);
        weights.insert(WeightSlot::DEFAULT, "w_i8.weight", 4 * 4, WeightEncoding::Int8);

        let g = Ops::record(
            &[("x", TensorDesc::contiguous(vec![2, 4], DType::Bf16))],
            &weights,
            |ops, xs| {
                let x_same = ops.cast_if_needed(xs[0], DType::Bf16)?;
                assert_eq!(x_same, xs[0], "cast_if_needed must be a no-op when dtype matches");
                let y_f32 = ops.linear_bias_auto_cast("w_f32", x_same, 4)?;
                assert_eq!(ops.dtype(y_f32)?, DType::F32);
                let y_bf16 = ops.linear_auto_cast("w_bf16", y_f32, 4)?;
                assert_eq!(ops.dtype(y_bf16)?, DType::Bf16);
                let y_f16 = ops.linear_opt_bias_auto_cast("w_f16", y_bf16, 4)?;
                assert_eq!(ops.dtype(y_f16)?, DType::Fp16);
                let y_i8 = ops.linear_auto_cast("w_i8", ops.cast_if_needed(y_f16, DType::Bf16)?, 4)?;
                assert_eq!(ops.dtype(y_i8)?, DType::Bf16);
                Ok(y_i8)
            },
        )
        .unwrap();

        let cast_targets: Vec<DType> = g
            .nodes
            .iter()
            .filter_map(|op| match op.op {
                OpKind::Cast { target } => Some(target),
                _ => None,
            })
            .collect();
        assert_eq!(cast_targets, vec![DType::F32, DType::Bf16, DType::Fp16, DType::Bf16]);
    }

    #[test]
    fn attention_with_sinks_in_8_bits_gets_the_kernel_that_takes_them() {
        use crate::exec::kernels::{ExecTarget, select_kernels_for_graph};
        let half = |heads: usize| TensorDesc::contiguous(vec![1, 1000, heads, 128], DType::Bf16);
        let inputs = [("q", half(8)), ("k", half(2)), ("v", half(2)), ("sinks", TensorDesc::contiguous(vec![8], DType::F32))];
        let graph = Ops::record(&inputs, &MemoryWeightResolver::new(), |ops, x| {
            ops.attention_with_sinks(x[0], (x[1], x[2]), x[3], &Attn { approx: Approx::Int8Dense, ..Attn::new(8, 2, 128) })
        })
        .unwrap();
        let chosen = select_kernels_for_graph(&graph, ExecTarget::Sm120).unwrap();
        assert!(chosen.iter().any(|k| k.kernel_id == "cuda_backend::int8_attention_key_bias"), "{chosen:?}");

        // Sparse: the 128 empty keys are exact beside the 300 exact rows, and the queries have none of them.
        let sparse = Approx::sol_block_sparse(300, 1.0).with_extra_tokens(256);
        for (approx, exact_at_end) in [(sparse, false), (sparse.exact_at_end(), true)] {
            let graph = Ops::record(&inputs, &MemoryWeightResolver::new(), |ops, x| {
                ops.attention_with_sinks(x[0], (x[1], x[2]), x[3], &Attn { approx, ..Attn::new(8, 2, 128) })
            })
            .unwrap();
            let chosen = select_kernels_for_graph(&graph, ExecTarget::Sm120).unwrap();
            assert!(chosen.iter().any(|k| k.kernel_id == "cuda_backend::int8_block_sparse_attention_key_bias"), "{chosen:?}");
            let mask = graph.nodes.iter().find_map(|node| if let OpKind::MaskedAttention { params, .. } = &node.op { Some(params.mask) } else { None });
            let want = AttentionMask::SolBlockSparse { block_size: 64, sink_tokens: 428, sink_q_tokens: exact_at_end.then_some(300), tau: CanonicalF32::new(1.0), extra_tokens: 256, exact_at_end };
            assert_eq!(mask, Some(want));
        }
        // A bias of the author's own would be lost for keys that aren't exact.
        let own_bias = Ops::record(&inputs, &MemoryWeightResolver::new(), |ops, x| {
            let bias = ops.expand(ops.reshape(x[3], &[1, 8, 1, 1])?, &[1, 8, 1, 1000])?;
            ops.attention(x[0], &[(x[1], x[2])], &Attn { approx: sparse, bias: Some(Bias::Key(bias)), ..Attn::new(8, 2, 128) })
        });
        let why = own_bias.err().expect("a bias beside sparse attention is refused").to_string();
        assert!(why.contains("attention_with_sinks"), "{why}");

        // A mask without single keys, and with its exact rows in front, is written down as before there was a choice.
        let plain = serde_json::to_string(&AttentionMask::sol_block_sparse(300, 1.0)).unwrap();
        assert!(!plain.contains("extra") && !plain.contains("end"), "{plain}");
    }

    /// Against the formula as MAGI-2's own code has it: the softmax's result, times the part of the weights that the sink leaves.
    #[test]
    fn a_sink_takes_its_part_of_the_weights_and_brings_nothing() {
        use crate::exec::kernels::ExecTarget;
        use crate::exec::planner::compile_plan_ladder;
        use crate::exec::{LiveExecBackend, execute_plan};
        const ROWS: usize = 5;
        const DIM: usize = 4;
        let sinks = [0.3_f32, 2.5];
        let desc = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
        let inputs = [("q", desc(&[1, ROWS, 2, DIM])), ("k", desc(&[1, ROWS, 1, DIM])), ("v", desc(&[1, ROWS, 1, DIM])), ("sinks", desc(&[2]))];
        let graph = Ops::record(&inputs, &MemoryWeightResolver::new(), |ops, x| ops.attention_with_sinks(x[0], (x[1], x[2]), x[3], &Attn::new(2, 1, DIM))).unwrap();
        let some = |n: usize, step: usize| -> Vec<f32> { (0..n).map(|i| ((i * step + 3) % 17) as f32 / 8.0 - 1.0).collect() };
        let (q, k, v) = (some(ROWS * 2 * DIM, 5), some(ROWS * DIM, 7), some(ROWS * DIM, 11));

        let budget = crate::exec::expert_slots::tests::budget();
        let plan = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap().primary().unwrap().clone();
        let bytes = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let feed = graph.inputs.iter().copied().zip([bytes(&q), bytes(&k), bytes(&v), bytes(&sinks)]).collect();
        let out = execute_plan(&graph, &plan, &mut LiveExecBackend::new(crate::Engine::cpu(crate::SmArch::Sm120)), &feed).unwrap();
        let out: Vec<f32> = out.outputs[&graph.outputs[0]].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();

        for row in 0..ROWS {
            for head in 0..2 {
                let q = &q[(row * 2 + head) * DIM..][..DIM];
                let weights: Vec<f32> = k.chunks_exact(DIM).map(|k| (q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (DIM as f32).sqrt()).exp()).collect();
                let all = weights.iter().sum::<f32>() + sinks[head].exp();
                for d in 0..DIM {
                    let want = weights.iter().zip(v.chunks_exact(DIM)).map(|(w, v)| w * v[d]).sum::<f32>() / all;
                    let got = out[(row * 2 + head) * DIM + d];
                    assert!((got - want).abs() < 1e-4, "row {row}, head {head}: {got} for {want}");
                }
            }
        }
    }
}
