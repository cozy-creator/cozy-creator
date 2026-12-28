use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cozytensors::sha256::Sha256;

use crate::author::facade::{HandleRecord, Request, RequestHost, SharedHost, Tensor};
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::text::TokenKind;
use crate::author::tool_calls::CallReader;
use crate::exec::ExecError;
use crate::exec::expert_slots::Reads;
use crate::tokenizer::Tokenizer;

use super::contract::pack_mrope_1d_slice;
use super::encode_text::can_use_device_argmax;
use super::media_encode::config_json_digest;
use super::sampling::{
    Held, RNG_DOMAIN_DRAFT_SAMPLE, RNG_DOMAIN_SPEC_ACCEPT, RNG_DOMAIN_SPEC_RESIDUAL, Rules,
    SampleDistribution, SpeculativeAcceptOutcome, StreamAccumulator, active_sampling_params,
    build_filtered_sample_probs, call_tokens, deterministic_u01_domain, end_token_ids,
    ended_partway, select_next_token, speculative_verify_sampled_step,
};
use super::step_exec::{
    AUTO_DRAFT_K, AUTO_DRAFT_MAX_REPREFILL_TOKENS, AutoDraftController, Step, Undo,
    auto_draft_cost, goes_on_undrafted, head_reads, keeps_latest, piece_end, publish_prefix,
    read_text, room_of, run_step, take_back, undrafted_warning,
};
use super::template::DEFAULT_THOUGHT_CUT;
use super::{
    Draft, DraftMode, DraftPolicy, GenerateOptions, Generated, Generating, Lm, LlmPrefixQuery,
    LlmStatEvent, ModelState, PrefixCandidate, Session, SlotFacts, State, StopReason, Stream,
    TextDelta, Tokens, Usage, validate_reusable_prefix,
};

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
pub(super) fn configured_max_context_len(cfg_json: &serde_json::Value) -> Option<usize> {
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

pub(super) struct ActiveDecodeState<'s> {
    pub(super) tok: Tokenizer,
    config_digest: [u8; 32],
    eos_ids: Vec<u32>,
    prompt_count: u32,
    max_ctx: Option<usize>,
    cached_len: usize,
    /// See [`RequestHost::llm_prefix_saved_at`].
    _saved_later: Option<Arc<()>>,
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
    pub(super) stream_acc: StreamAccumulator,
    pub(super) held: Held<'s>,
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

pub(super) enum GeneratePhase<'s> {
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
    pub(super) phase: GeneratePhase<'s>,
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
    pub(super) fn step_once(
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
                    let (mut read, mut went_on) = (0, None);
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
                        let query = &*went_on.insert(LlmPrefixQuery {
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
                        });
                        if let Some((matched, saved)) = host.llm_prefix_lookup(query)? {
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
                    // The answer to a question that was asked before may leave it saved where it is.
                    let resumable = !self.session.state.target.recurrent() || self.prompt.turn_boundaries().is_empty();
                    let saved_at = if resumable { Some(full_n) } else { checkpoint_ends.last().copied() };
                    let saved_later = went_on.filter(|_| cached_len > 0).zip(saved_at);
                    let saved_later = saved_later.map(|(message, end)| host.llm_prefix_saved_at(message, end));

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
                    let new_picture = self.prompt.media_spans().iter().any(|span| span.start + span.len > cached_len);
                    let mut next_logits = None;
                    let (longer, mut first) = (full_n - cached_len > self.session.piece, true);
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
                            reads: if longer { Reads::Piece { first: std::mem::take(&mut first) } } else { Reads::Prompt },
                            ends_prompt: !new_picture && steps.len() < 2,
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
                        _saved_later: saved_later,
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
                            let err = match fits.map(|(fits, _)| fits).filter(|&fits| fits < prompt) {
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
