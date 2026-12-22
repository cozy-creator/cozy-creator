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
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::author::needs::SlotConfig;
use crate::author::net::{
    AuthorError, AuthorResult, BiasMode, Index, InputRecorder, Net, Value, WeightResolver,
    WeightSlot,
};
use crate::exec::graph::{
    AttentionMask, AttentionParams, CanonicalF32, DType, GateMode, Layout, Moe, NormKind, OpGraph,
    PrecisionReq, TensorDesc,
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

    pub fn seg(mut self, name: &'static str, len: usize, kind: SegKind) -> Self {
        self.segments.push(SeqSegSpec {
            name: Cow::Borrowed(name),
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Seq<'g> {
    total_len: usize,
    capacity: usize,
    seg_count: usize,
    _invariant: PhantomData<fn(&'g ()) -> &'g ()>,
}

impl<'g> Seq<'g> {
    #[inline]
    pub(crate) fn from_layout(layout: &SeqLayout) -> Self {
        Self {
            total_len: layout.total_len(),
            capacity: layout.capacity(),
            seg_count: layout.segments().len(),
            _invariant: PhantomData,
        }
    }

    #[inline]
    pub const fn len(self) -> usize {
        self.total_len
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.total_len == 0
    }

    #[inline]
    pub const fn capacity(self) -> usize {
        self.capacity
    }

    #[inline]
    pub const fn segment_count(self) -> usize {
        self.seg_count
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
        }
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
    pub fn tap(&self, name: &'static str, layer: Option<usize>, v: Value<'g>) -> Value<'g> {
        self.net.tap(name, layer, v)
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

    // ------------------------------------------------------------------------
    // A13 · Unified Attention (multi-source K/V, automatic SP + true Seq lengths)
    // ------------------------------------------------------------------------

    /// Scaled dot-product attention over `q` and one or more logical `(k, v)` sources (`A13`).
    ///
    /// - Multi-source `kv` concatenates logically along the key sequence axis (single source = zero copy).
    /// - If `q` was partitioned via [`Self::shard_sequence`], sequence-parallel Ulysses execution
    ///   is enabled automatically with TRUE unpadded lengths from `Seq<'g>` (never `local_len * world_size`).
    pub fn attention(
        &self,
        q: Value<'g>,
        kv: &[(Value<'g>, Value<'g>)],
        p: &Attn<'g>,
    ) -> AuthorResult<Value<'g>> {
        if kv.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "attention".into(),
                detail: "attention requires at least one (k, v) source".into(),
            });
        }
        if p.bias.is_some() {
            return Err(AuthorError::Unsupported {
                op: "attention".into(),
                detail: "attention score bias tensor not yet supported on current backend".into(),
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
        let (k, v) = if kv.len() == 1 {
            kv[0]
        } else {
            let ks: Vec<Value<'g>> = kv.iter().map(|&(k, _)| k).collect();
            let vs: Vec<Value<'g>> = kv.iter().map(|&(_, v)| v).collect();
            (self.net.concat(&ks, 1)?, self.net.concat(&vs, 1)?)
        };
        let q_part = self.net.value_partition(q);
        let k_part = self.net.value_partition(k);
        let sp = q_part.is_some();
        let (global_seq_q, global_seq_kv) = match p.segments {
            Some((q_seq, kv_seq)) => (Some(q_seq.len()), Some(kv_seq.len())),
            None => (
                q_part.map(|pt| pt.global_len),
                k_part
                    .map(|pt| pt.global_len)
                    .or_else(|| q_part.map(|pt| pt.global_len)),
            ),
        };
        let mask = match p.causal {
            Causal::None => AttentionMask::Dense,
            Causal::BottomRight => AttentionMask::Causal,
            Causal::Block(block_size) => AttentionMask::BlockSparse { block_size },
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
        };
        self.net.attention_ext(
            "attn",
            q,
            k,
            v,
            p.key_len,
            params,
            sp,
            global_seq_q,
            global_seq_kv,
            prec_override,
        )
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
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        mask: AttentionMask,
        scale: Option<CanonicalF32>,
        sliding_window: Option<u32>,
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
            heads,
            kv_heads,
            head_dim,
            mask,
            scale,
            sliding_window,
            precision_override,
        )
    }

    // ------------------------------------------------------------------------
    // A14 · Multi-GPU by Declaration (`shard_sequence` / `gather_sequence`)
    // ------------------------------------------------------------------------

    /// Bind a [`SeqLayout`] into a recording-local [`Seq<'g>`] handle (`A13`/`A14`).
    #[inline]
    pub fn seq(&self, layout: &SeqLayout) -> Seq<'g> {
        Seq::from_layout(layout)
    }

    /// Declare sequence partitioning along `axis` with true unpadded sequence layout `seq` (`A14`).
    pub fn shard_sequence(
        &self,
        x: Value<'g>,
        axis: usize,
        seq: Seq<'g>,
    ) -> AuthorResult<Value<'g>> {
        self.net.shard_sequence_raw(x, axis, seq.len())
    }

    /// Re-assemble a sequence-partitioned tensor back to its full unpadded sequence length (`A14`).
    pub fn gather_sequence(&self, x: Value<'g>) -> AuthorResult<Value<'g>> {
        self.net.gather_sequence(x)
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
                if p_rows != x_rows && p_rows != seq.segment_count() {
                    return Err(AuthorError::InvalidShape {
                        op: op.to_owned(),
                        detail: format!(
                            "Rows::Segments expects {} segment rows or full {x_rows} rows, got {:?}",
                            seq.segment_count(),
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

    /// Fused AdaLN modulation + Linear projection (`A16`).
    pub fn modulate_linear(
        &self,
        key: &str,
        x: Value<'g>,
        m: &Mod<'g>,
        norm: Norm,
        eps: f32,
        out_features: usize,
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
    pub fn rms_norm_with_weight(
        &self,
        name: &str,
        weight_key: &str,
        weight_shape: &[usize],
        x: Value<'g>,
        eps: f32,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .rms_norm_with_weight(name, weight_key, weight_shape, x, eps)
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
    /// Indexed row gather along `axis` (`inputs = [x, indices]`, `f0fb08ccc` §4/§5).
    pub fn gather_rows(
        &self,
        x: Value<'g>,
        indices: Value<'g>,
        axis: usize,
    ) -> AuthorResult<Value<'g>> {
        self.net.gather_rows(x, indices, axis)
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
    pub fn aim_gate_fuse(
        &self,
        attened_blc: Value<'g>,
        conv_nchw: Value<'g>,
        c_map: Value<'g>,
        s_map: Value<'g>,
        swapped: bool,
    ) -> AuthorResult<Value<'g>> {
        self.net
            .aim_gate_fuse(attened_blc, conv_nchw, c_map, s_map, swapped)
    }
    pub fn cast(&self, x: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
        self.net.cast(x, target)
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
