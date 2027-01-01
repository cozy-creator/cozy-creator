use std::collections::{HashMap, HashSet, VecDeque};

use crate::author::facade::RequestHost;
use crate::author::json_schema::{self, JsonSchema};
use crate::author::net::{AuthorError, AuthorResult};
use crate::author::tool_calls::{self, CALL, CALL_END, CallReader, Calls};
use crate::tokenizer::Tokenizer;

use super::{
    GenerateOptions, Grammar, MAX_ANSWER_TOKENS, Part, Penalties, Sampling, StopReason, TextDelta,
};

// ============================================================================
// Sampling, Penalties, Stop Strings, UTF-8 Holdback, Thinking Parser & Grammar
// ============================================================================

pub(super) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(super) const RNG_DOMAIN_DRAFT_SAMPLE: u64 = 0x6472_6166_745f_7361;
pub(super) const RNG_DOMAIN_SPEC_ACCEPT: u64 = 0x7370_6563_5f61_6363;
pub(super) const RNG_DOMAIN_SPEC_RESIDUAL: u64 = 0x7370_6563_5f72_6573;

pub(super) fn deterministic_u01(seed: u64, branch: u64, ordinal: u64) -> f64 {
    let h = splitmix64(
        seed ^ splitmix64(branch.wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ splitmix64(ordinal.wrapping_add(1)),
    );
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub(super) fn deterministic_u01_domain(seed: u64, branch: u64, ordinal: u64, domain: u64) -> f64 {
    let h = splitmix64(
        seed ^ splitmix64(branch.wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ splitmix64(ordinal.wrapping_add(1))
            ^ splitmix64(domain),
    );
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub(super) fn apply_penalties(logits: &mut [f32], history: &[u32], prompt_len: usize, penalties: &Penalties) {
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
pub(super) enum Rules<'s> {
    /// Every word of it is one of these tokens.
    Tokens(&'s [u32]),
    Schema(&'s JsonSchema),
    /// The calls the prompt lets the model make, in an answer that may have to fit a schema.
    Calls(&'s Calls, Option<&'s JsonSchema>),
}

impl<'s> Rules<'s> {
    /// `calls`: what the prompt offers. None: the answer is free.
    pub(super) fn of(grammar: Option<&'s Grammar>, calls: Option<&'s Calls>, vocab_size: usize) -> AuthorResult<Option<Self>> {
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
    pub(super) fn check(&self, text: &str, partway: impl FnOnce() -> AuthorError) -> AuthorResult<()> {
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
pub(super) fn end_token_ids(tok: &Tokenizer) -> Vec<u32> {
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
pub(super) enum Reading<'s> {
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
pub(super) fn call_tokens(tok: &Tokenizer) -> Option<(u32, u32)> {
    tok.token_to_id(CALL).zip(tok.token_to_id(CALL_END))
}

/// Whether `bytes` go on with the character `begun`: any others are kept as U+FFFD, which isn't what was held to the rules.
pub(super) fn spells(begun: &[u8], bytes: &[u8]) -> bool {
    (begun.is_empty() && bytes.is_ascii()) || std::str::from_utf8(&[begun, bytes].concat()).map_or_else(|e| e.error_len().is_none(), |_| true)
}

/// Leaves only the tokens `kept`, with their scores.
pub(super) fn leave(logits: &mut [f32], kept: &[(usize, f32)]) {
    logits.fill(f32::NEG_INFINITY);
    for &(id, logit) in kept {
        logits[id] = logit;
    }
}

/// Holds the words picked for an answer to its rules. It reads on from the word before, so one that has picked a word can only
/// go on with that answer: a round of drafts takes a copy.
#[derive(Clone)]
pub(super) struct Held<'s> {
    /// None: the answer is free.
    pub(super) rules: Option<Rules<'s>>,
    /// As far as the first `read` bytes of the answer got in them.
    at: Option<Reading<'s>>,
    pub(super) read: usize,
}

impl<'s> Held<'s> {
    pub(super) fn new(rules: Option<Rules<'s>>) -> Self {
        Self { rules, at: rules.map(Rules::begin), read: 0 }
    }

    /// Leaves the `most` likeliest tokens (0: all) after which `stream`, the answer so far, can still end as its rules have it.
    pub(super) fn mask(&mut self, tok: &Tokenizer, logits: &mut [f32], stream: &StreamAccumulator, most: usize) -> AuthorResult<()> {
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
pub(super) fn ended_partway(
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
pub(super) fn top_candidates(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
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

pub(super) fn active_sampling_params(opts: &GenerateOptions) -> AuthorResult<Option<(f32, u32, f32, f32, u64)>> {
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
pub(super) struct SampleDistribution {
    pub(super) entries: Vec<(u32, f64)>,
}

impl SampleDistribution {
    pub(super) fn from_filtered_probs(probs: Vec<(usize, f64)>) -> AuthorResult<Self> {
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
    pub(super) fn prob(&self, token_id: u32) -> f64 {
        self.entries
            .iter()
            .find_map(|&(id, p)| (id == token_id).then_some(p))
            .unwrap_or(0.0)
    }

    /// Construct normalized residual distribution `r(v) = max(0, p(v) - q(v))` for exact
    /// Leviathan/Chen speculative rejection sampling (`O(|p| + |q|)`).
    pub(super) fn residual_against(&self, draft: &Self) -> Self {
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

    pub(super) fn sample_with_u01(&self, u01: f64) -> u32 {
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
pub(super) enum SpeculativeAcceptOutcome {
    Accept(u32),
    Reject { correction: u32 },
}

/// Exact Leviathan/Chen lossless speculative rejection sampling step.
///
/// Given draft token `proposal ~ draft_dist` and independent uniform draws `u_accept, u_residual`
/// in `[0, 1)`, accepts `proposal` with probability `min(1, p(x) / q(x))` and otherwise draws a
/// correction token from the normalized residual `max(0, p - q)`. The marginal distribution of
/// the returned token equals `target_dist` identically.
pub(super) fn speculative_verify_sampled_step(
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

pub(super) fn validate_unmasked_logits(logits: &[f32]) -> AuthorResult<()> {
    if logits.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "Request::generate".into(),
            detail: "empty logits vector".into(),
        });
    }
    refuse_nan_and_inf(logits, "unmasked")
}

/// One pass over the vocabulary without an early exit, so it vectorizes.
pub(super) fn refuse_nan_and_inf(logits: &[f32], which: &str) -> AuthorResult<()> {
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
pub(super) fn build_filtered_sample_probs(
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
pub(super) fn select_next_token(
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
pub(super) fn longest_partial_suffix(buf: &str, markers: &[&str]) -> usize {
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
pub(super) struct StreamAccumulator {
    pub(super) item: usize,
    pub(super) in_thinking: bool,
    /// True ONLY at turn start (before any non-whitespace visible text has been emitted and when
    /// thinking was not already closed by `generation_prefix`, i.e. `Reasoning::Off`). Once any
    /// visible answer text starts or a thinking block closes, literal `<think>` later in text
    /// passes through verbatim as normal `Part::Text` (Claude review #3).
    pub(super) allow_thinking_open: bool,
    /// The newlines right after a thinking tag belong to the template, not to what was said.
    pub(super) skip_newlines: bool,
    pub(super) utf8_pending: Vec<u8>,
    pub(super) holdback: String,
    pub(super) stop_strings: Vec<String>,
    pub(super) emit_events: bool,
    pub(super) events: Vec<TextDelta>,
    pub(super) parts: Vec<Part>,
    pub(super) visible_text: String,
    pub(super) next_seq: u64,
    /// Reads calls out of the answer, where the prompt offers functions.
    pub(super) calls: Option<CallReader>,
    /// How many bytes `Part::Calling` has said so far.
    pub(super) called: usize,
}

impl StreamAccumulator {
    pub(super) fn new(item: usize, generation_prefix: &str, stop_strings: Vec<String>, emit_events: bool) -> Self {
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
            called: 0,
        }
    }

    /// The answer's bytes so far, those held back and its calls included, as they'll be kept.
    pub(super) fn written(&self) -> Vec<u8> {
        let said = self.calls.as_ref().map_or(&self.visible_text, |calls| &calls.written);
        let left = [self.holdback.as_bytes(), &self.utf8_pending].concat();
        let skipped = if self.skip_newlines { left.iter().take_while(|&&byte| byte == b'\n').count() } else { 0 };
        [said.as_bytes(), &left[skipped..]].concat()
    }

    pub(super) fn drain_new_events(&mut self, dst: &mut VecDeque<TextDelta>) {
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
        let Some(calls) = &mut self.calls else { return self.emit_part(Part::Text(chunk.to_owned()), host) };
        let (heard, writing) = (calls.read(chunk), calls.writing());
        let mut host = host;
        self.emit_parts(heard, host.as_deref_mut());
        if let Some(line) = writing {
            let at = self.called;
            self.called += line.len();
            self.say(0, at, Part::Calling(line), host);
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
        self.say(self.parts.len() - 1, byte_offset, part, host);
    }

    fn say(&mut self, part_index: usize, byte_offset: usize, part: Part, host: Option<&mut (dyn RequestHost + '_)>) {
        if self.emit_events {
            let delta = TextDelta {
                item: self.item,
                part_index,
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
    pub(super) fn push_token(&mut self, id: u32, tok: &Tokenizer, host: Option<&mut (dyn RequestHost + '_)>) -> Option<String> {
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
    pub(super) fn push_bytes(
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

    pub(super) fn finish(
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
