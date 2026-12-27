use std::collections::BTreeMap;
use std::marker::PhantomData;

use crate::author::net::{AuthorError, AuthorResult, Index, Value};
use crate::author::ops::{Approx, Attn, Causal, Ops, Seq};
use crate::exec::graph::{AttentionMask, CanonicalF32, DType, Layout, PrecisionReq, TensorDesc};

use super::contract::{Brand, COPIES_INPUT, STATE_INPUT, token_rows};
use super::{
    Cache, DeltaNet, HostTableSpec, InPlaceCursor, KvRows, MediaAttention, RecordedHostTableSpec,
};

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
pub(super) const KEYS: &str = "k";
pub(super) const VALUES: &str = "v";

/// Everything a forward keeps from one step to the next. `T` is a tensor, or its handle or stored
/// copy while a prefix is saved.
#[derive(Debug, Clone)]
pub(crate) struct State<T> {
    /// How many tokens its rows have room for.
    pub(super) cap: usize,
    pub(super) kept: BTreeMap<StateKey, (Keep, T)>,
}

impl<T> Default for State<T> {
    fn default() -> Self {
        Self { cap: 0, kept: BTreeMap::new() }
    }
}

impl<T> State<T> {
    pub(super) fn values(&self) -> impl Iterator<Item = &T> {
        self.kept.values().map(|(_, v)| v)
    }

    /// Whether it can be resumed only where it was taken, not at an earlier token.
    pub(super) fn recurrent(&self) -> bool {
        self.kept.values().any(|(keep, _)| *keep == Keep::Latest)
    }

    /// What has to be put back when tokens are taken back.
    pub(super) fn latest(&self) -> Self
    where
        T: Clone,
    {
        let latest = self.kept.iter().filter(|(_, (keep, _))| *keep == Keep::Latest);
        Self { cap: self.cap, kept: latest.map(|(k, v)| (*k, v.clone())).collect() }
    }

    pub(super) fn map<U, E>(&self, f: &mut impl FnMut(&T) -> Result<U, E>) -> Result<State<U>, E> {
        let kept = self.kept.iter().map(|(k, (keep, v))| Ok((*k, (*keep, f(v)?))));
        Ok(State { cap: self.cap, kept: kept.collect::<Result<_, E>>()? })
    }
}

/// A draft head's state, always level with its target's.
#[derive(Debug, Clone)]
pub(crate) struct Head<T> {
    pub(super) state: State<T>,
    /// The target's hidden row of the last token, which the head reads with the next one.
    pub(super) carry: T,
}

/// What a session keeps of its text, and what a saved prefix holds of it.
#[derive(Debug, Clone)]
pub(crate) struct ModelState<T> {
    pub(super) target: State<T>,
    pub(super) head: Option<Head<T>>,
}

impl<T> Default for ModelState<T> {
    fn default() -> Self {
        Self { target: State::default(), head: None }
    }
}

impl<T> ModelState<T> {
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn of_one(value: T) -> Self {
        Self { target: State { cap: 0, kept: BTreeMap::from([((0, KEYS), (Keep::Latest, value))]) }, head: None }
    }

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
pub(super) enum Left {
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
    pub(super) key: StateKey,
    pub(super) keep: Keep,
    pub(super) desc: TensorDesc,
    pub(super) left: Left,
    /// Room for a copy from before the step and after each of its tokens, and the bytes between two.
    pub(super) copies: Option<(TensorDesc, usize)>,
}

impl Keep {
    /// `desc` with room for `cap` tokens.
    pub(super) fn with_room(self, desc: &TensorDesc, cap: usize) -> TensorDesc {
        let mut desc = desc.clone();
        if let Keep::Rows { axis, tokens } = self {
            desc.shape[axis] = (cap / tokens).max(1);
        }
        desc
    }
}

impl Kept {
    /// Its shape with room for `cap` tokens.
    pub(super) fn with_room(&self, cap: usize) -> TensorDesc {
        self.keep.with_room(&self.desc, cap)
    }
}

pub(super) struct Declared<'g> {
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
    /// When `true` on stateless encoding (`pad_in_graph`), right-padded queries `valid_len..graph_len`
    /// attend densely over valid keys `0..valid_len` instead of being zeroed.
    right_pad_queries: bool,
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
            right_pad_queries: false,
            _brand: PhantomData,
        }
    }

    pub(crate) fn with_right_pad_queries(mut self, enabled: bool) -> Self {
        self.right_pad_queries = enabled;
        self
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
                    false,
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
                        self.right_pad_queries && select_blocks.is_none(),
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
                        false,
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
