use std::collections::{BTreeMap, BTreeSet};
use std::sync::Weak;

use serde::{Deserialize, Serialize};

use crate::author::text::TokenKind;
use crate::exec::tensor_store::{DeviceTensorId, now};

use super::step_exec::DRAFT_PREFIX_MAX_REREAD_TOKENS;
use super::{DraftPolicy, Keep, MediaLayout, ModelState, State};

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
    pub(super) entries: Vec<CachedPrefixEntry>,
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

    /// Whether `later` goes on from all of it.
    pub(crate) fn leads_to(&self, later: &PrefixCandidate<'_>) -> bool {
        later.consumed > self.consumed && validate_reusable_prefix(&self.candidate(), later) == self.consumed
    }

    pub(super) fn bytes(&self) -> u64 {
        bytes_of([self])
    }

    /// Up to which token nobody writes into its rows. Other conversations begin with the system turn too: they'd get the room of the
    /// one that wrote on behind it.
    pub(crate) fn saves(&self) -> usize {
        if self.is_system { usize::MAX } else { self.consumed }
    }
}

/// A message that goes on from a saved point and is saved itself at `end` tokens. That's so as long as somebody has `alive`.
pub(crate) struct SavedLater {
    pub(crate) message: LlmPrefixQuery,
    pub(crate) end: usize,
    pub(crate) alive: Weak<()>,
}

impl LlmPrefixQuery {
    pub(crate) fn candidate(&self) -> PrefixCandidate<'_> {
        PrefixCandidate {
            authority_scope: self.authority_scope.as_deref(),
            role: &self.role,
            model_ptr: self.model_ptr,
            config_digest: self.config_digest,
            weights_revision: self.weights_revision,
            adapter_digest: self.adapter_digest,
            template_id: self.template_id.as_deref(),
            consumed: self.tokens.len(),
            tokens: &self.tokens,
            positions: &self.positions,
            mrope_positions: self.mrope_positions.as_deref(),
            kinds: &self.kinds,
            media_spans: &self.media_spans,
            has_recurrent: false,
        }
    }
}

/// What `entries` take. Those of one conversation share their rows.
fn bytes_of<'a>(entries: impl IntoIterator<Item = &'a CachedPrefixEntry>) -> u64 {
    let values = entries.into_iter().flat_map(|entry| entry.state.values());
    values.map(|value| (value.id(), value.byte_len())).collect::<BTreeMap<_, _>>().into_values().sum()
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
        let query_cand = query.candidate();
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
        self.entries[idx].last_used_seq = now();
        let mut state = self.entries[idx].state.clone();
        // The head can't be cut back: what it reads next is the target's row of the last token.
        if best_lcp < self.entries[idx].consumed {
            state.head = None;
        }
        Some((best_lcp, state))
    }

    pub(super) fn entry_release_ids(entry: CachedPrefixEntry, out: &mut Vec<DeviceTensorId>) {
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
        // One that was away with its model comes back as used when it was.
        if entry.last_used_seq == 0 {
            entry.last_used_seq = now();
        }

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
            if self.entries.get(oldest).is_some_and(|oldest| oldest.last_used_seq > entry.last_used_seq) {
                Self::entry_release_ids(entry, &mut to_release);
                return to_release;
            }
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

    /// The tensors that only earlier points of a conversation keep, also those before the point at which a message in `to_come` will
    /// be saved. The next message goes on from the latest, so without these a conversation is read again only if its last message
    /// is written anew, or was stopped before it was saved.
    pub(crate) fn only_in_earlier_points(&self, to_come: &[SavedLater]) -> BTreeSet<u64> {
        let is_earlier = |old: &CachedPrefixEntry| {
            let to_come = to_come.iter().map(|saved| PrefixCandidate { consumed: saved.end, ..saved.message.candidate() });
            let mut later = self.entries.iter().map(CachedPrefixEntry::candidate).chain(to_come);
            !old.is_system && later.any(|later| old.leads_to(&later))
        };
        let (earlier, latest): (Vec<_>, Vec<_>) = self.entries.iter().partition(|&entry| is_earlier(entry));
        let ids = |entries: Vec<&CachedPrefixEntry>| entries.into_iter().flat_map(|entry| entry.state.values().map(DeviceTensorId::id)).collect();
        let (earlier, latest): (BTreeSet<u64>, BTreeSet<u64>) = (ids(earlier), ids(latest));
        &earlier - &latest
    }

    /// Drops the entries of which something isn't kept any more, and returns their tensors for release.
    pub(crate) fn take_lost(&mut self, kept: impl Fn(&DeviceTensorId) -> bool) -> Vec<DeviceTensorId> {
        let mut to_release = Vec::new();
        for lost in self.entries.extract_if(.., |entry| !entry.state.values().all(&kept)) {
            Self::entry_release_ids(lost, &mut to_release);
        }
        to_release
    }

    pub(crate) fn latest_first(&self) -> Vec<&CachedPrefixEntry> {
        let mut entries: Vec<_> = self.entries.iter().collect();
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.last_used_seq));
        entries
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
            if crate::author::session::matches_project(entry.authority_scope.as_deref(), trimmed) {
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
