use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crate::author::facade::{HandleRecord, RequestHost, Tensor};
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::ops::{Ops, SegKind, SeqLayout};
use crate::author::pipeline::decode_f32_slice;
use crate::exec::expert_slots::Reads;
#[cfg(any(test, feature = "test-hooks"))]
use crate::exec::graph::OpGraph;
use crate::exec::graph::{DType, TensorDesc};

use super::contract::{COPIES_INPUT, STATE_INPUT};
use super::encode_text::{decode_fast_argmax_vec, gather_host_table_bytes, pack_i32_le_bytes};
use super::generate::configured_max_context_len;
use super::media_encode::{
    EncodedMediaDevice, encode_media_spans_on_device, kv_bucket_capacity, planned_room,
    reserved_room,
};
use super::record::Left;
use super::session::Bound;
use super::{
    CachedPrefixEntry, DraftPolicy, Drafted, FastGraphInput, Head, Keep, Kept, Kv, Lm, LmBucketKey,
    LlmStatEvent, Pos, RecordedLmGraph, Session, State, StateKey, Tokens, Toks,
};

// ============================================================================
// One step of a language model, or of its draft head
// ============================================================================

pub(super) type Wrap<'w, 'r> = dyn Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r> + 'w;

/// The longest step that is captured as a CUDA graph, and that may leave copies of its state.
pub(super) const SHORT_STEP: usize = 8;

/// How many tokens of a prompt a step reads at most, but for a longer picture or video. What a step
/// computes has a row for each of them, so any prompt takes the memory of one piece beside its state.
/// A multiple of what a sparse attention pools, and of the steps its room grows in.
pub(super) const PROMPT_PIECE: usize = 4096;

/// Tokens to read, and what to return for them.
#[derive(Clone, Copy, Default)]
pub(super) struct Step<'a, 'r> {
    pub(super) ids: &'a [u32],
    /// One for each token, or four rows of them.
    pub(super) positions: &'a [i32],
    pub(super) mrope_4d: bool,
    /// How many tokens were read before these.
    pub(super) cursor: usize,
    /// How many tokens to make room for, where more follow.
    pub(super) room: usize,
    /// How many tokens the next step reads, where that is known.
    pub(super) next: Option<usize>,
    /// A prompt, so that nobody has seen a word of the answer yet, or the answer's words.
    pub(super) reads: Reads,
    /// Whether that prompt ends with it or with the next step, which reads what the answer's steps do. Not after a new
    /// picture, as they don't read what encoded it.
    pub(super) ends_prompt: bool,
    /// The rows to return logits for: the last one if empty.
    pub(super) out_rows: &'a [i32],
    pub(super) logits: bool,
    /// The best token of each row for its logits, where the device can pick it.
    pub(super) argmax: bool,
    pub(super) hidden: bool,
    /// Whether some of the tokens may be taken back.
    pub(super) undo: bool,
    pub(super) media: Option<&'a EncodedMediaDevice>,
    /// The target's hidden row of the token before each of these: the draft head reads them.
    pub(super) carry: Option<&'a Tensor<'r>>,
    /// The most a round of drafts may cost in undrafted steps for the draft head to get its room beside this step of the
    /// target's. `None` if the answer isn't drafted.
    pub(super) round_cost: Option<f64>,
}

impl Step<'_, '_> {
    /// Its positions for some of its tokens, on every axis there is.
    fn positions_of(&self, tokens: std::ops::Range<usize>) -> Vec<i32> {
        let axes = self.positions.chunks(self.ids.len());
        axes.flat_map(|axis| &axis[tokens.clone()]).copied().collect()
    }
}

#[derive(Default)]
pub(super) struct StepOut<'r> {
    pub(super) logits: Option<Vec<f32>>,
    pub(super) argmax: Option<Vec<u32>>,
    pub(super) hidden: Option<Tensor<'r>>,
    pub(super) undo: Option<Undo<'r>>,
}

/// How values of [`Keep::Latest`] get back to an earlier token of a step.
pub(super) enum Undo<'r> {
    /// Their kernels left copies, this many bytes apart, from before each of the step's tokens.
    Copies(Vec<(StateKey, usize)>),
    /// As they were before the step: the tokens that stay are read again.
    Before(State<Tensor<'r>>),
}

/// `src` and zeros after it in a buffer of its own, with addresses to grow to `reserve` bytes.
pub(super) fn private_copy<'r>(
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
pub(super) fn ready_state<'r>(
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
pub(super) fn bring_back<'r>(host: &mut (dyn RequestHost + '_), session: &mut Session<'r>, head: bool) -> AuthorResult<()> {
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
pub(super) fn ready_kept<'r>(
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
pub fn recorded_step(
    host: &mut crate::author::facade::SessionRequestHost<'_>,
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
pub(super) fn record_step<'r>(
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

pub(super) fn record_step_with<'r>(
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
pub(super) fn is_own(host: &(dyn RequestHost + '_), value: &Tensor<'_>) -> bool {
    value.interest_count() == 1 && host.is_handle_own(value.handle_id())
}

/// Asks for the rows of the tokens from `from` on, for each value that saved prefixes have too. The session then writes on
/// behind theirs.
pub(super) fn write_behind(host: &mut (dyn RequestHost + '_), state: &State<Tensor<'_>>, from: usize) {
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
pub(super) fn missing_state<'r>(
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
            Some(now) => varena::held_bytes(now.desc().byte_len()?) as i64,
            None => 0,
        };
        taken += varena::held_bytes(desc.byte_len()?) as i64;
        most = most.max(if grows && own { taken - replaced } else { taken });
        taken -= replaced;
    }
    Ok(most as u64)
}

/// Lets experts leave the card if they are in the way of `recorded` or the state it needs, and other chats' state before the
/// session's own. Before the first answer that is drafted they make way for a whole round, the draft head too. True if other
/// ones stay now: the step has to be recorded for that.
pub(super) fn fit_experts<'r>(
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
        host.leave_last(&state.map(Tensor::handle_id).collect::<Vec<_>>(), more);
    }
    let counted = host.expert_fit(recorded.graph.fingerprint, step.reads);
    if more == 0 && counted.step && !(counted.due && step.reads == Reads::Words) {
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
pub(super) fn drafted_round<'r>(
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
pub(super) fn run_step<'r>(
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
pub(super) fn head_step<'r>(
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
pub(super) fn keep_step<'r>(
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
            Bound::HostTable(i) => {
                looked_up.push(gather_host_table_bytes(
                    host.weight_resolver(),
                    &session.role,
                    &recorded.host_table_specs[i].spec,
                    text,
                    cursor,
                    step.ids,
                    n,
                )?)
            }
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
            host.run_lm_graph(graph, &inputs, step.logits, step.ends_prompt, capture, step.next, drafted)?
        }
    };
    let mut outs = outs.into_iter().map(|rec| wrap(rec, None)).collect::<VecDeque<_>>();
    let hidden = if recorded.has_hidden { outs.pop_front() } else { None };

    let rows = step.out_rows.len();
    let (mut logits, mut argmax) = (None, None);
    if step.logits && step.argmax && direct {
        argmax = Some(decode_fast_argmax_vec(&bytes, rows, recorded.vocab)?);
    } else if step.logits {
        let said = decode_f32_slice(&bytes, recorded.logits_dtype)?;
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
pub(super) fn piece_end(prompt: &Tokens, start: usize, end: usize, piece: usize) -> usize {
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
pub(super) fn read_text<'r>(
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
pub(super) fn rows_of<'r>(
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
pub(super) fn head_reads<'r>(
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
            reads: step.reads,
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
pub(super) fn take_back<'r>(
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
pub(super) fn keeps_latest<'r>(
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

pub(super) fn publish_prefix(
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

pub(super) fn prefix_input(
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

pub(super) const AUTO_DRAFT_K: usize = 2;
/// What experts leave free for a draft head and its rounds, or could.
pub(crate) const AUTO_DRAFT_MIN_VRAM_HEADROOM_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB
/// How many tokens an answer may fall behind an undrafted one before `Auto` stops drafting it. What it gained before
/// counts for up to four times as many.
pub(super) const MOST_TOKENS_BEHIND: f64 = 4.0;
pub(super) const AUTO_DRAFT_MAX_REPREFILL_TOKENS: usize = 512;
/// How many tokens to read again for a saved prefix that has the draft head's state, when a longer
/// one hasn't: a turn or two, so one undrafted answer doesn't end drafting for the whole chat. `Auto`
/// doesn't read media again for it.
pub(super) const DRAFT_PREFIX_MAX_REREAD_TOKENS: usize = 1024;

/// Whether `DraftPolicy::Auto` goes on drafting: while the tokens its rounds gave are worth what the rounds cost.
/// `DraftPolicy::Force(k)` never changes.
///
/// Two tokens a round are the fastest: over eight kinds of answer on `qwen3.5-9b` and an RTX 4090 (cr-454), and on
/// `qwen4-35b-a3b` and an RTX 5090 (cr-503). Three gain 2 to 10% in code and nothing elsewhere, and changing over costs
/// about 0.4 s, so there is no other step.
#[derive(Debug, Clone)]
pub(super) struct AutoDraftController {
    current_k: usize,
    /// Tokens an undrafted answer would be behind by now.
    ahead: f64,
}

impl AutoDraftController {
    pub(super) fn new(initial_k: usize) -> Self {
        Self { current_k: initial_k, ahead: 0.0 }
    }

    #[inline]
    pub(super) fn current_k(&self) -> usize {
        self.current_k
    }

    #[inline]
    pub(super) fn disable(&mut self) {
        self.current_k = 0;
    }

    /// A round that cost as much as `cost` undrafted steps.
    pub(super) fn record_round(&mut self, accepted: usize, cost: f64) {
        self.ahead = (self.ahead + 1.0 + accepted as f64 - cost).min(4.0 * MOST_TOKENS_BEHIND);
        if self.ahead < -MOST_TOKENS_BEHIND {
            self.disable();
        }
    }
}

/// Drafting is only a speed-up: `Auto` goes on without it after any error of the head's, and `Force`
/// if memory is short.
pub(super) fn goes_on_undrafted(is_auto: bool, err: &AuthorError) -> bool {
    !matches!(err, AuthorError::Cancelled) && (is_auto || err.is_oom())
}

/// For the run's record: a forced answer isn't drafted, or not to its end.
pub(super) fn undrafted_warning(policy: DraftPolicy) -> serde_json::Value {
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
pub(super) fn auto_draft_cost(host: &dyn RequestHost, session: &Session<'_>, on_card: f64) -> Result<f64, &'static str> {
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
    /// With more RAM it would be longer: experts of its model stay on the card that would make room for it there.
    pub short_of_ram: bool,
}

/// The longest [`Room::target`], whatever the card has room for. A person shouldn't wait much more than half a minute until a chat
/// is read again, as after a restart or another model's run. On an RTX 5090 that takes `qwen4-35b-a3b` 16 to 19 s with 101,000 tokens
/// and 86 to 88 s with 194,000, and `qwen3.5-9b` 2.6 s with 18,000 and 52 to 55 s with 200,000. Worked out between those, this many
/// take about 30 to 40 s.
pub(crate) const LONGEST_CHAT: usize = 1 << 17;

/// [`Room::fits`] and [`Room::short_of_ram`] of `session`'s conversation, `tokens` long, which `model` reads.
pub(crate) fn room_of<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    tokens: usize,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<Option<(usize, bool)>> {
    let config = host.slot_config_json(&session.role)?;
    let own = configured_max_context_len(&config);
    let (Some(limit), Some(card)) = (own, host.model_ceiling_bytes()) else { return Ok(own.map(|own| (own, false))) };
    // One piece fits wherever the model runs.
    if tokens <= PROMPT_PIECE || limit <= PROMPT_PIECE {
        return Ok(Some((limit, false)));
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
            return Ok(Some((limit, false)));
        }
    };
    tracing::info!(room = room.0, limit, ram_gib = ram, short_of_ram = room.1, ms = began.elapsed().as_millis() as u64, "a conversation can get this long on this card");
    if let Some(rooms) = host.lm_rooms() {
        rooms.insert(key, room);
    }
    Ok(Some(room))
}

/// Up to `limit` tokens. Plans a step at one to three lengths.
pub(super) fn room_on_card<'r>(
    host: &mut (dyn RequestHost + '_),
    session: &mut Session<'r>,
    model: &'static Lm,
    limit: usize,
    card: u64,
    ram: u64,
    drafts: bool,
    wrap: &Wrap<'_, 'r>,
) -> AuthorResult<(usize, bool)> {
    let mut takes = |room: usize| -> AuthorResult<(usize, [f64; 3])> {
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
        let bytes = host.step_bytes(&recorded.graph, head.as_ref().map(|head| &head.graph), ram)?;
        // Twice: a question during a summary needs a state of its own beside the summary's.
        let kept = recorded.kept.iter().chain(head.iter().flat_map(|head| &head.kept));
        let states = 2.0 * kept.map(|kept| kept.with_room(room).byte_len().unwrap_or(0)).sum::<u64>() as f64;
        Ok((room, bytes.map(|bytes| bytes as f64 + states)))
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
    Ok(most_tokens_now(&points, card, limit))
}

/// [`most_tokens`] by the first two of what each of `points` takes, and whether a chat would be let grow longer by the last in place of
/// the first: with RAM for all experts that can leave the card.
pub(super) fn most_tokens_now(points: &[(usize, [f64; 3])], card: u64, limit: usize) -> (usize, bool) {
    let [now, with_ram] = [0, 2].map(|whole| {
        let points: Vec<_> = points.iter().map(|&(tokens, takes)| (tokens, [takes[whole], takes[1]])).collect();
        most_tokens(&points, card, limit)
    });
    (now, now < with_ram.min(LONGEST_CHAT))
}

/// How many tokens fit in `card` bytes, up to `limit`, by what each of `points` takes with all of the
/// model's weights on the card that stay there and with as few as it runs with. The second counts only if the weights
/// don't fit beside the shortest. What a step takes grows with the tokens, never slower than before.
pub(super) fn most_tokens(points: &[(usize, [f64; 2])], card: u64, limit: usize) -> usize {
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
