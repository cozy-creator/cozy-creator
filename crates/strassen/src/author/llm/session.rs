use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};

use crate::author::facade::Tensor;
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::pending::Pending;
use crate::exec::expert_slots::SlotLayers;
use crate::exec::graph::{DType, OpGraph};

use super::contract::Brand;
use super::record::{KEYS, VALUES};
use super::step_exec::PROMPT_PIECE;
use super::{
    GenerateRunner, Generated, Kept, ModelState, RecordedHostTableSpec, State, StateKey, TextDelta,
    Tokens,
};

/// Monotonic branch counter so `Session::fork()` yields independent deterministic RNG branches.
static NEXT_SESSION_BRANCH: AtomicU64 = AtomicU64::new(1);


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
    pub(super) role: String,
    pub(super) model_ptr: usize,
    pub(super) config_digest: Option<[u8; 32]>,
    pub(super) weights_revision: u64,
    pub(super) adapter_digest: u64,
    pub(super) seq_len: usize,
    pub(super) kv_cap: usize,
    pub(super) out_len: usize,
    pub(super) logits: bool,
    pub(super) argmax: bool,
    pub(super) hidden: bool,
    pub(super) direct: bool,
    pub(super) copies: bool,
    pub(super) mrope_4d: bool,
    pub(super) is_draft: bool,
    pub(super) expert_slots: Option<SlotLayers>,
}

/// A model as [`room_of`] works it out for: its config, its weights and adapters, the card's bytes, and the whole GiB of RAM that its
/// experts can have.
pub(crate) type LmRoomKey = (Option<[u8; 32]>, (u64, u64), u64, u64);

/// What an input after the fixed ones binds.
#[derive(Debug, Clone, Copy)]
pub(super) enum Bound {
    Kept(usize),
    Copies(usize),
    HostTable(usize),
    Window(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct RecordedLmGraph {
    pub(super) graph: OpGraph,
    pub(super) kept: Vec<Kept>,
    /// One for each input after the fixed ones.
    pub(super) bound: Vec<Bound>,
    pub(super) host_table_specs: Vec<RecordedHostTableSpec>,
    /// Whether a run may have less room than it was recorded with.
    pub(super) any_room: bool,
    /// Whether the kernels that write kept values in place can.
    pub(super) in_place: bool,
    pub(super) has_hidden: bool,
    pub(super) logits_dtype: DType,
    pub(super) vocab: usize,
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
    pub(super) copies: BTreeMap<StateKey, Tensor<'r>>,
    pub(crate) diagnostic_draft_rounds: VecDeque<Vec<u32>>,
    /// [`PROMPT_PIECE`].
    pub(super) piece: usize,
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
    pub(super) fn forget_state(&mut self) {
        self.consumed = 0;
        self.pending_token = None;
        self.state = ModelState::default();
        self.copies.clear();
    }

    pub(super) fn head_back_to(&mut self, before: Option<(State<Tensor<'r>>, Tensor<'r>)>) {
        if let (Some(head), Some((latest, carry))) = (&mut self.state.head, before) {
            head.state.kept.extend(latest.kept);
            head.carry = carry;
        }
    }

    pub(super) fn state_read_by(&mut self, head: bool) -> AuthorResult<&mut State<Tensor<'r>>> {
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
    pub(super) fn shared_state(&self) -> Self {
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
    pub(super) runner: Option<Box<GenerateRunner<'s, 'r>>>,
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
