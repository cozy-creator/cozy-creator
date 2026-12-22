//! Two-cursor `ShiftedOwnKv` speculative verification, repair, rollback, and prefix-cut
//! restoration state machine (`cr-445` Milestone 3, `design/strassen-developer-api.md` §4
//! `f0fb08ccc`, `LLM-API-REVIEW-CODEX.md` "Recurrent state and the token loop").
//!
//! Strictly `#![forbid(unsafe_code)]`.
//!
//! Core invariants enforced by construction:
//! - **Two cursors**: `consumed_rows` (`C`, logical rows actually consumed by target KV / GDN /
//!   conv state) is tracked strictly separately from `committed_history` (`H`, canonical committed
//!   token history including at most one already-sampled pending anchor token `a`:
//!   `H == C || H == C + 1`). Only `C` is cacheable as materialized state rows.
//! - **ShiftedOwnKv repair**: Draft KV rows produced from recursive draft carries are NEVER
//!   assumed valid merely because a proposed token ID matched. Every accepted suffix repairs draft
//!   KV from verified **shifted target carries** `(token_i, target_carry_{i-1})`.
//! - **Atomic publication**: One predecessor-version check (`version`) commits target state,
//!   recurrent GDN + conv states, draft repair, committed token history, stop-string/UTF-8 buffer,
//!   visible output delta, usage counters, and RNG cursor together — or publishes nothing on
//!   cancellation before publication.
//! - **Terminal matched token**: If a matched proposal `d_m` terminates (EOG / stop token /
//!   stop string / budget exhaustion), state is kept ONLY through `d_m`, no later rows are
//!   consumed, and NO correction `c` or bonus token is emitted.
//! - **`DraftPolicy::Off` default**: `Auto` speculation stays disabled by default until proven
//!   faster on real GPU benchmarks; diagnostic forced proposals enable deterministic verification
//!   of every acceptance count `0..=k`, bonus, and rollback path.

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::exec::delta_net::{DeltaNetError, RecurrentLayerCheckpoint, RecurrentLayerState};

/// Typed errors emitted by the two-cursor speculative verification state machine.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SpeculativeError {
    #[error("invalid speculative state configuration: {0}")]
    InvalidConfig(String),
    #[error("verify batch width mismatch: expected {expected}, got {got}")]
    VerifyBatchWidthMismatch { expected: usize, got: usize },
    #[error("carry vector width mismatch at row {row}: expected {expected}, got {got}")]
    CarryWidthMismatch {
        row: usize,
        expected: usize,
        got: usize,
    },
    #[error("stale predecessor version: round expected v{expected}, session is at v{actual}")]
    StalePredecessorVersion { expected: u64, actual: u64 },
    #[error("cannot start a new round while round {active_round_id} is still open")]
    RoundAlreadyActive { active_round_id: u64 },
    #[error("no active verification round matching id {round_id}")]
    NoMatchingActiveRound { round_id: u64 },
    #[error(
        "no pending anchor token is available to drive a decode/verify round (C={consumed}, H={committed})"
    )]
    NoPendingAnchor { consumed: usize, committed: usize },
    #[error("generation already terminated ({reason:?})")]
    AlreadyTerminated { reason: SpeculativeStopReason },
    #[error("cannot {op} while an uncommitted verification round is active")]
    UncommittedRound { op: &'static str },
    #[error(
        "cannot capture KV snapshot with unconsumed pending token {pending} (C={consumed}, H={committed}): seal or flush first"
    )]
    UnconsumedPendingToken {
        consumed: usize,
        committed: usize,
        pending: u32,
    },
    #[error("grammar rejected target token {token} at verify row {row}")]
    GrammarRejected { row: usize, token: u32 },
    #[error("recurrent state error: {0}")]
    Recurrent(#[from] DeltaNetError),
}

/// Result alias for [`crate::author::speculative`].
pub type SpeculativeResult<T> = std::result::Result<T, SpeculativeError>;

/// Runtime speculative drafting policy (`DraftPolicy::Off` by default per `f0fb08ccc` & `cr-445`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SpecDraftPolicy {
    /// Speculative drafting disabled (default until measured faster on target GPU).
    #[default]
    Off,
    /// Opt-in speculative drafting up to `max_draft_tokens` proposals per round.
    Auto { max_draft_tokens: usize },
}

/// Module-local spec spelling alias (`strassen::author::speculative::DraftPolicy`).
pub use SpecDraftPolicy as DraftPolicy;

/// Diagnostic-only override allowing deterministic tests to feed exact candidate proposals
/// into the real verifier while `DraftPolicy::Auto` remains disabled (`cr-445` §11 amendment 8).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DiagnosticDraftOverride {
    #[default]
    None,
    /// Force the exact proposal token IDs `[d1, ..., dk]` for the next verification round.
    ForcedProposals(Vec<u32>),
}

/// Terminal reason recorded when generation finishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeStopReason {
    /// End-of-generation control token (excluded from visible text and `generated_tokens`).
    EndOfGeneration,
    /// Explicit caller `stop_tokens` control token.
    StopToken,
    /// Caller string stop sequence matched across committed token boundaries.
    StopString,
    /// Remaining `max_tokens` output budget reached zero.
    MaxTokens,
    /// Caller cancelled the active generation stream.
    Cancelled,
    /// Capacity limit prevented safe growth; committed partials preserved.
    Capacity,
}

/// Exact token & speculation usage counters (`f0fb08ccc` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SpeculativeUsage {
    /// Total prompt tokens including expanded multimodal tokens.
    pub prompt_tokens: usize,
    /// Prompt tokens satisfied from a restorable prefix checkpoint (subset of `prompt_tokens`).
    pub cached_prompt_tokens: usize,
    /// Committed generated tokens (includes thinking and string-stop triggering token;
    /// excludes rejected drafts and terminal control/EOG IDs).
    pub generated_tokens: usize,
    /// Total speculative draft proposals submitted to verification.
    pub drafted_tokens: usize,
    /// Total speculative draft proposals accepted by target verification.
    pub accepted_tokens: usize,
}

impl SpeculativeUsage {
    /// Total logical tokens (`prompt_tokens + generated_tokens`).
    #[inline]
    pub const fn total_tokens(&self) -> usize {
        self.prompt_tokens + self.generated_tokens
    }
}

// ============================================================================
// Lossless Stop-String & Partial UTF-8 Holdback Buffer
// ============================================================================

/// Incremental byte-level UTF-8 and stop-string holdback buffer (`f0fb08ccc` §4,
/// `LLM-API-REVIEW-CODEX.md`).
///
/// Guarantees:
/// - For stop `"END"`, feeding `"E"` then `"N"` holds `"EN"` until subsequent bytes disambiguate.
/// - Feeding `"D!"` triggers `StopString`, emitting zero bytes of `"END!"`.
/// - Feeding `"X"` instead disambiguates `"EN"` and emits `"ENX"` losslessly.
/// - Partial multi-byte UTF-8 sequences split across token boundaries are held until complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopStringBuffer {
    stops: Vec<Vec<u8>>,
    max_stop_len: usize,
    pending_bytes: Vec<u8>,
    matched_stop: Option<String>,
}

impl StopStringBuffer {
    /// Construct a buffer watching `stop_strings` (empty strings are ignored).
    pub fn new(stop_strings: &[String]) -> Self {
        let stops: Vec<Vec<u8>> = stop_strings
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.as_bytes().to_vec())
            .collect();
        let max_stop_len = stops.iter().map(Vec::len).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending_bytes: Vec::new(),
            matched_stop: None,
        }
    }

    /// Whether a stop string has already matched.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.matched_stop.is_some()
    }

    /// Currently buffered undecidable suffix bytes (potential stop prefix or incomplete UTF-8).
    #[inline]
    pub fn pending_bytes(&self) -> &[u8] {
        &self.pending_bytes
    }

    /// Feed committed token bytes, returning `(irreversible_visible_delta, matched_stop)`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> (String, bool) {
        if self.matched_stop.is_some() {
            return (String::new(), true);
        }
        self.pending_bytes.extend_from_slice(bytes);

        // Find the earliest complete stop match inside `pending_bytes`.
        let mut earliest: Option<(usize, usize)> = None;
        for (idx, stop) in self.stops.iter().enumerate() {
            if let Some(pos) = find_subslice(&self.pending_bytes, stop) {
                match earliest {
                    None => earliest = Some((pos, idx)),
                    Some((best_pos, _)) if pos < best_pos => earliest = Some((pos, idx)),
                    _ => {}
                }
            }
        }

        if let Some((pos, stop_idx)) = earliest {
            let emitted = String::from_utf8_lossy(&self.pending_bytes[..pos]).into_owned();
            self.matched_stop = Some(String::from_utf8_lossy(&self.stops[stop_idx]).into_owned());
            self.pending_bytes.clear();
            return (emitted, true);
        }

        // Determine longest trailing suffix that could be a strict prefix of any stop string.
        let stop_hold = self.longest_stop_prefix_suffix();
        let safe_before_stop = self.pending_bytes.len().saturating_sub(stop_hold);

        // Also hold any incomplete trailing UTF-8 codepoint at `safe_before_stop`.
        let emit_len = valid_utf8_prefix_len(&self.pending_bytes[..safe_before_stop]);
        if emit_len == 0 {
            return (String::new(), false);
        }

        let delta = String::from_utf8(self.pending_bytes[..emit_len].to_vec())
            .expect("valid_utf8_prefix_len guarantees valid UTF-8");
        self.pending_bytes.drain(..emit_len);
        (delta, false)
    }

    /// Flush remaining buffered bytes at a non-stop-string terminal boundary (`EndOfGeneration`,
    /// `MaxTokens`, `StopToken`). Never emits anything after a `StopString` match.
    pub fn flush_non_stop_terminal(&mut self) -> String {
        if self.matched_stop.is_some() || self.pending_bytes.is_empty() {
            self.pending_bytes.clear();
            return String::new();
        }
        let emitted = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        emitted
    }

    fn longest_stop_prefix_suffix(&self) -> usize {
        if self.max_stop_len <= 1 || self.pending_bytes.is_empty() {
            return 0;
        }
        let max_check = (self.max_stop_len - 1).min(self.pending_bytes.len());
        for len in (1..=max_check).rev() {
            let tail = &self.pending_bytes[self.pending_bytes.len() - len..];
            if self.stops.iter().any(|stop| stop.starts_with(tail)) {
                return len;
            }
        }
        0
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn valid_utf8_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(err) => {
            if err.error_len().is_none() {
                // Incomplete multi-byte UTF-8 sequence at the tail: emit everything before it.
                err.valid_up_to()
            } else {
                // Invalid byte sequence mid-buffer: advance past it safely so it doesn't wedge.
                bytes.len()
            }
        }
    }
}

// ============================================================================
// ShiftedOwnKv Draft Plane & Repair Plan
// ============================================================================

/// One verified `(token_i, prev_target_carry_{i-1})` pair populating `ShiftedOwnKv` draft KV.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftRepairEntry {
    /// Logical consumed row index `i` in the sequence.
    pub logical_row: usize,
    /// Token ID consumed at row `i`.
    pub token_id: u32,
    /// Verified target hidden carry from logical row `i - 1` (all zeros when `logical_row == 0`).
    pub prev_target_carry: Arc<Vec<f32>>,
}

/// Explicit draft KV repair directive emitted by target verification (`LLM-API-REVIEW-CODEX.md` [F]).
#[derive(Debug, Clone, PartialEq)]
pub struct DraftRepairPlan {
    /// Draft KV cursor to roll back to before replaying verified shifted pairs (`C_old`).
    pub rollback_draft_to: usize,
    /// Verified shifted pairs `(token_i, target_carry_{i-1})` to evaluate into draft KV so
    /// draft KV reaches `C_new` using strictly true target carries (never draft carries!).
    pub verified_pairs: Vec<DraftRepairEntry>,
    /// Final draft KV consumed cursor after applying `verified_pairs` (`== target C_new`).
    pub target_draft_consumed_rows: usize,
}

/// Immutable checkpoint of the `ShiftedOwnKv` draft plane at a committed cursor `C`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShiftedDraftCheckpoint {
    pub consumed_rows: usize,
    pub carry_dim: usize,
    pub verified_entries: Arc<Vec<DraftRepairEntry>>,
}

/// Private draft state plane for `DraftMode::ShiftedOwnKv` (Qwen3.5 / Qwen4 MTP).
///
/// Tracks:
/// - `verified_entries`: exact verified `(token_i, target_carry_{i-1})` rows committed to draft KV;
/// - `tentative_draft_carry_rows`: rows evaluated with approximate recursive draft carries during
///   proposal generation — explicitly marked dirty and ALWAYS repaired from verified target carries!
#[derive(Debug, Clone)]
pub struct ShiftedDraftPlane {
    carry_dim: usize,
    verified_entries: Arc<Vec<DraftRepairEntry>>,
    tentative_dirty_from: Option<usize>,
    tentative_draft_rows: usize,
}

impl ShiftedDraftPlane {
    pub fn new(carry_dim: usize) -> SpeculativeResult<Self> {
        if carry_dim == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "carry_dim must be > 0".into(),
            ));
        }
        Ok(Self {
            carry_dim,
            verified_entries: Arc::new(Vec::new()),
            tentative_dirty_from: None,
            tentative_draft_rows: 0,
        })
    }

    pub fn restore(cp: &ShiftedDraftCheckpoint) -> SpeculativeResult<Self> {
        if cp.carry_dim == 0 || cp.verified_entries.len() != cp.consumed_rows {
            return Err(SpeculativeError::InvalidConfig(format!(
                "invalid draft checkpoint: consumed={}, entries={}, carry_dim={}",
                cp.consumed_rows,
                cp.verified_entries.len(),
                cp.carry_dim
            )));
        }
        Ok(Self {
            carry_dim: cp.carry_dim,
            verified_entries: Arc::clone(&cp.verified_entries),
            tentative_dirty_from: None,
            tentative_draft_rows: 0,
        })
    }

    /// Number of verified shifted rows currently committed in the draft KV plane.
    #[inline]
    pub fn consumed_rows(&self) -> usize {
        self.verified_entries.len()
    }

    /// Read-only view of all verified shifted `(token_i, prev_target_carry)` rows.
    #[inline]
    pub fn verified_entries(&self) -> &[DraftRepairEntry] {
        self.verified_entries.as_slice()
    }

    /// True if recursive draft proposals have written unverified draft-carry KV rows that require
    /// rollback/repair before reuse.
    #[inline]
    pub const fn has_dirty_tentative_rows(&self) -> bool {
        self.tentative_dirty_from.is_some()
    }

    /// Number of tentative recursive draft rows currently awaiting target verification & repair.
    #[inline]
    pub const fn tentative_draft_rows(&self) -> usize {
        self.tentative_draft_rows
    }

    /// Append verified shifted catch-up rows (e.g. after prompt prefill or pending seal).
    pub fn append_verified(&mut self, entries: &[DraftRepairEntry]) -> SpeculativeResult<()> {
        let vec = Arc::make_mut(&mut self.verified_entries);
        for entry in entries {
            if entry.logical_row != vec.len() {
                return Err(SpeculativeError::InvalidConfig(format!(
                    "draft entry logical_row {} != expected {}",
                    entry.logical_row,
                    vec.len()
                )));
            }
            if entry.prev_target_carry.len() != self.carry_dim {
                return Err(SpeculativeError::CarryWidthMismatch {
                    row: entry.logical_row,
                    expected: self.carry_dim,
                    got: entry.prev_target_carry.len(),
                });
            }
            vec.push(entry.clone());
        }
        Ok(())
    }

    /// Record that `proposal_count` recursive draft steps wrote tentative draft-carry rows
    /// starting at the current verified cursor.
    pub fn mark_tentative_proposals(&mut self, proposal_count: usize) {
        if proposal_count > 0 {
            self.tentative_dirty_from = Some(self.verified_entries.len());
            self.tentative_draft_rows = proposal_count;
        }
    }

    /// Discard all tentative recursive draft rows and roll back draft KV to `rollback_to`.
    pub fn abort_tentative(&mut self, rollback_to: usize) {
        let vec = Arc::make_mut(&mut self.verified_entries);
        vec.truncate(rollback_to);
        self.tentative_dirty_from = None;
        self.tentative_draft_rows = 0;
    }

    /// Apply a verified [`DraftRepairPlan`]: roll back dirty tentative rows to `rollback_draft_to`
    /// and install the exact verified shifted target-carry entries through `target_draft_consumed_rows`.
    pub fn apply_repair(&mut self, plan: &DraftRepairPlan) -> SpeculativeResult<()> {
        let vec = Arc::make_mut(&mut self.verified_entries);
        if plan.rollback_draft_to > vec.len() {
            return Err(SpeculativeError::InvalidConfig(format!(
                "draft repair rollback {} exceeds current draft consumed {}",
                plan.rollback_draft_to,
                vec.len()
            )));
        }
        vec.truncate(plan.rollback_draft_to);
        self.tentative_dirty_from = None;
        self.tentative_draft_rows = 0;
        self.append_verified(&plan.verified_pairs)?;
        if self.consumed_rows() != plan.target_draft_consumed_rows {
            return Err(SpeculativeError::InvalidConfig(format!(
                "draft repair landed at {}, expected {}",
                self.consumed_rows(),
                plan.target_draft_consumed_rows
            )));
        }
        Ok(())
    }

    pub fn checkpoint(&self) -> SpeculativeResult<ShiftedDraftCheckpoint> {
        if self.tentative_dirty_from.is_some() {
            return Err(SpeculativeError::UncommittedRound {
                op: "draft checkpoint",
            });
        }
        Ok(ShiftedDraftCheckpoint {
            consumed_rows: self.verified_entries.len(),
            carry_dim: self.carry_dim,
            verified_entries: Arc::clone(&self.verified_entries),
        })
    }

    pub fn fork(&self) -> SpeculativeResult<Self> {
        if self.tentative_dirty_from.is_some() {
            return Err(SpeculativeError::UncommittedRound { op: "draft fork" });
        }
        Ok(Self {
            carry_dim: self.carry_dim,
            verified_entries: Arc::clone(&self.verified_entries),
            tentative_dirty_from: None,
            tentative_draft_rows: 0,
        })
    }
}

// ============================================================================
// Prefix Checkpoints & Multi-Turn Restoration (`LLM-API-REVIEW-CODEX.md`)
// ============================================================================

/// One legal, restorable prefix checkpoint stored in the `.reusable()` store (`f0fb08ccc` §4).
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixCheckpoint {
    /// Materialized consumed row count `C` at this cut (`token_prefix.len() == consumed_rows`).
    pub consumed_rows: usize,
    /// Exact canonical token IDs `0..consumed_rows` materialized in this cut.
    pub token_prefix: Vec<u32>,
    /// True iff this cut sits on a legal restoration boundary (outside bidirectional blocks).
    pub legal_boundary: bool,
    /// Whether the next-token unmasked distribution at `consumed_rows - 1` was also saved.
    pub has_saved_terminal_logits: bool,
    /// Target hidden carry at logical row `consumed_rows - 1` (`None` iff `consumed_rows == 0`).
    pub target_carry: Option<Arc<Vec<f32>>>,
    /// Coupled GDN + conv checkpoints for every recurrent layer at exact `consumed_rows`.
    pub recurrent_layers: Vec<RecurrentLayerCheckpoint>,
    /// Verified shifted draft plane checkpoint at exact `consumed_rows`.
    pub draft_checkpoint: ShiftedDraftCheckpoint,
}

/// Resolution plan returned by [`plan_prefix_restore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixRestorePlan {
    /// Index of the chosen checkpoint in the candidate list (`None` means prefill from row 0).
    pub checkpoint_index: Option<usize>,
    /// Logical consumed row count restored (`0` on miss; tokens `0..restored_rows` reused).
    pub restored_rows: usize,
    /// Suffix token range `restored_rows..prompt_len` that must be replayed through prefill.
    pub replay_start_index: usize,
    /// Whether the full prompt matched WITH saved terminal logits (no final-token replay needed).
    pub full_hit_with_logits: bool,
}

/// Select the longest legal restorable cut for `new_prompt_tokens` (`LLM-API-REVIEW-CODEX.md`).
///
/// Rules:
/// 1. Find exact longest common prefix `lcp` between `new_prompt_tokens` and each candidate cut.
/// 2. Only cuts with `cut.legal_boundary && cut.consumed_rows <= lcp` are eligible.
/// 3. If a candidate covers the entire prompt (`cut.consumed_rows == new_prompt_tokens.len()`)
///    but has `has_saved_terminal_logits == false`, it CANNOT supply the next distribution alone:
///    require `cut.consumed_rows < new_prompt_tokens.len()` so at least the final token replays!
/// 4. If no eligible cut exists, fall back cleanly to `restored_rows = 0, replay_start_index = 0`.
pub fn plan_prefix_restore(
    new_prompt_tokens: &[u32],
    candidates: &[PrefixCheckpoint],
) -> PrefixRestorePlan {
    let prompt_len = new_prompt_tokens.len();
    let mut best: Option<(usize, usize, bool)> = None; // (idx, restored_rows, full_with_logits)

    for (idx, cut) in candidates.iter().enumerate() {
        if !cut.legal_boundary || cut.token_prefix.len() != cut.consumed_rows {
            continue;
        }
        if cut.consumed_rows == 0 || cut.consumed_rows > prompt_len {
            continue;
        }
        let matches = new_prompt_tokens[..cut.consumed_rows] == cut.token_prefix[..];
        if !matches {
            continue;
        }
        let is_full = cut.consumed_rows == prompt_len;
        if is_full && !cut.has_saved_terminal_logits {
            // Full prefix hit without saved logits must back up to an earlier legal cut so
            // at least one suffix token replays to produce the next-token distribution!
            continue;
        }
        let better = match best {
            None => true,
            Some((_, best_rows, _)) => cut.consumed_rows > best_rows,
        };
        if better {
            best = Some((
                idx,
                cut.consumed_rows,
                is_full && cut.has_saved_terminal_logits,
            ));
        }
    }

    match best {
        Some((idx, restored_rows, full_hit_with_logits)) => PrefixRestorePlan {
            checkpoint_index: Some(idx),
            restored_rows,
            replay_start_index: restored_rows,
            full_hit_with_logits,
        },
        None => PrefixRestorePlan {
            checkpoint_index: None,
            restored_rows: 0,
            replay_start_index: 0,
            full_hit_with_logits: false,
        },
    }
}

// ============================================================================
// Two-Cursor `ShiftedOwnKv` Verification & Publication State Machine
// ============================================================================

/// Active round token handle enforcing single predecessor-version publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeRound {
    pub round_id: u64,
    pub expected_version: u64,
    pub pre_round_consumed_rows: usize,
    pub pre_round_committed_len: usize,
    pub anchor: u32,
    pub proposals: Vec<u32>,
    /// Exact target verification inputs `[anchor, d1, ..., dk]` (length `k + 1`).
    pub verify_inputs: Vec<u32>,
}

/// Target model outputs from evaluating `round.verify_inputs` (`[a, d1, ..., dk]`).
#[derive(Debug, Clone)]
pub struct VerifyBatchInput<'a> {
    /// Sampled target predictions for each verify row `0..=k` (`pred[j]` predicts token after `a, d1..=d_j`).
    pub target_predictions: &'a [u32],
    /// Verified target hidden carry row for each verify row `0..=k` (`th[j]` after consuming row `j`).
    pub target_carries: &'a [Vec<f32>],
}

/// Per-round verification policy hooks (EOG IDs, stop tokens, token-to-bytes detokenizer, grammar).
pub struct VerifyPolicy<'a> {
    /// End-of-generation control token IDs (excluded from visible text & `usage.generated_tokens`).
    pub eog_tokens: &'a [u32],
    /// Caller-declared terminal control token IDs (`GenerateOptions::stop_tokens`).
    pub stop_tokens: &'a [u32],
    /// Detokenize one committed token ID to raw UTF-8 bytes for stop-string/UTF-8 buffering.
    pub token_bytes: &'a dyn Fn(u32) -> Vec<u8>,
    /// Optional grammar oracle checking whether `candidate_token` is legal after the hypothetical
    /// accepted prefix `hypothetical_prefix`.
    pub grammar_allows: Option<&'a dyn Fn(&[u32], u32) -> bool>,
}

/// Complete receipt returned by [`ShiftedOwnKvState::verify_and_publish_round`].
#[derive(Debug, Clone, PartialEq)]
pub struct RoundPublishReceipt {
    pub published: bool,
    pub cancelled: bool,
    pub version: u64,
    pub consumed_rows: usize,
    pub committed_history_len: usize,
    pub pending_anchor: Option<u32>,
    /// Number of proposals `0..=k` that matched target predictions.
    pub accepted_matches: usize,
    /// Number of target input rows kept (`1 + accepted_matches` on match/mismatch, `0` on cancel).
    pub kept_consumed_in_round: usize,
    /// Whether an all-accepted bonus token (`j == k`) was emitted.
    pub emitted_bonus: bool,
    /// Whether a target correction token `c` was emitted (always `false` on terminal match or cancel).
    pub emitted_correction: Option<u32>,
    /// Newly committed non-control tokens appended to `committed_history` in this round.
    pub committed_tokens_delta: Vec<u32>,
    /// Terminal control/EOG token that ended the round without entering user-visible text.
    pub terminal_control_token: Option<u32>,
    /// Irreversible visible UTF-8 delta emitted by this publication.
    pub visible_delta: String,
    /// Draft KV repair plan applied to bring `ShiftedOwnKv` draft KV to exact verified state.
    pub draft_repair: Option<DraftRepairPlan>,
    pub stop_reason: Option<SpeculativeStopReason>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveRoundMeta {
    round_id: u64,
    expected_version: u64,
}

/// Complete two-cursor `ShiftedOwnKv` session state machine (`C` vs `H`, pending anchor `a`,
/// coupled recurrent GDN + conv layers, draft KV repair, stop-string/UTF-8 holdback, and CoW fork).
#[derive(Debug, Clone)]
pub struct ShiftedOwnKvState {
    carry_dim: usize,
    consumed_rows: usize,
    committed_history: Vec<u32>,
    pending_anchor: Option<u32>,
    last_target_carry: Option<Arc<Vec<f32>>>,
    recurrent_layers: Vec<RecurrentLayerState>,
    draft_plane: ShiftedDraftPlane,
    stop_buffer: StopStringBuffer,
    visible_output: String,
    usage: SpeculativeUsage,
    remaining_budget: usize,
    version: u64,
    next_round_id: u64,
    active_round: Option<ActiveRoundMeta>,
    terminated: Option<SpeculativeStopReason>,
    rng_cursor: u64,
}

impl ShiftedOwnKvState {
    /// Create a fresh session state at `C = 0, H = 0`.
    pub fn new(
        carry_dim: usize,
        max_tokens: usize,
        stop_strings: &[String],
        recurrent_layers: Vec<RecurrentLayerState>,
    ) -> SpeculativeResult<Self> {
        if carry_dim == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "carry_dim must be > 0".into(),
            ));
        }
        for layer in &recurrent_layers {
            if layer.consumed_rows()? != 0 {
                return Err(SpeculativeError::InvalidConfig(format!(
                    "fresh ShiftedOwnKvState expects recurrent layer {} at consumed_rows=0",
                    layer.layer_idx
                )));
            }
        }
        Ok(Self {
            carry_dim,
            consumed_rows: 0,
            committed_history: Vec::new(),
            pending_anchor: None,
            last_target_carry: None,
            recurrent_layers,
            draft_plane: ShiftedDraftPlane::new(carry_dim)?,
            stop_buffer: StopStringBuffer::new(stop_strings),
            visible_output: String::new(),
            usage: SpeculativeUsage::default(),
            remaining_budget: max_tokens,
            version: 0,
            next_round_id: 1,
            active_round: None,
            terminated: None,
            rng_cursor: 0,
        })
    }

    /// Restore a session from a verified [`PrefixCheckpoint`] for a new turn / suffix replay.
    ///
    /// Per `f0fb08ccc` §4: a fresh invocation always reinitializes its stop-string buffer,
    /// budget, usage, and grammar from its own request inputs.
    pub fn restore_from_checkpoint(
        cp: &PrefixCheckpoint,
        max_tokens: usize,
        stop_strings: &[String],
    ) -> SpeculativeResult<Self> {
        if cp.token_prefix.len() != cp.consumed_rows {
            return Err(SpeculativeError::InvalidConfig(format!(
                "checkpoint token_prefix len {} != consumed_rows {}",
                cp.token_prefix.len(),
                cp.consumed_rows
            )));
        }
        let carry_dim = cp.draft_checkpoint.carry_dim;
        if let Some(ref c) = cp.target_carry
            && c.len() != carry_dim
        {
            return Err(SpeculativeError::CarryWidthMismatch {
                row: cp.consumed_rows.saturating_sub(1),
                expected: carry_dim,
                got: c.len(),
            });
        }
        let mut layers = Vec::with_capacity(cp.recurrent_layers.len());
        for lcp in &cp.recurrent_layers {
            if lcp.consumed_rows != cp.consumed_rows {
                return Err(SpeculativeError::InvalidConfig(format!(
                    "recurrent layer {} checkpoint consumed_rows {} != cut {}",
                    lcp.layer_idx, lcp.consumed_rows, cp.consumed_rows
                )));
            }
            layers.push(RecurrentLayerState::restore(lcp)?);
        }
        let draft_plane = ShiftedDraftPlane::restore(&cp.draft_checkpoint)?;
        if draft_plane.consumed_rows() != cp.consumed_rows {
            return Err(SpeculativeError::InvalidConfig(format!(
                "draft checkpoint consumed_rows {} != cut {}",
                draft_plane.consumed_rows(),
                cp.consumed_rows
            )));
        }

        let usage = SpeculativeUsage {
            prompt_tokens: cp.consumed_rows,
            cached_prompt_tokens: cp.consumed_rows,
            ..SpeculativeUsage::default()
        };

        Ok(Self {
            carry_dim,
            consumed_rows: cp.consumed_rows,
            committed_history: cp.token_prefix.clone(),
            pending_anchor: None,
            last_target_carry: cp.target_carry.clone(),
            recurrent_layers: layers,
            draft_plane,
            stop_buffer: StopStringBuffer::new(stop_strings),
            visible_output: String::new(),
            usage,
            remaining_budget: max_tokens,
            version: 0,
            next_round_id: 1,
            active_round: None,
            terminated: None,
            rng_cursor: 0,
        })
    }

    #[inline]
    pub const fn consumed_rows(&self) -> usize {
        self.consumed_rows
    }

    #[inline]
    pub fn committed_history(&self) -> &[u32] {
        &self.committed_history
    }

    #[inline]
    pub fn committed_history_len(&self) -> usize {
        self.committed_history.len()
    }

    #[inline]
    pub const fn pending_anchor(&self) -> Option<u32> {
        self.pending_anchor
    }

    #[inline]
    pub fn last_target_carry(&self) -> Option<&[f32]> {
        self.last_target_carry.as_deref().map(Vec::as_slice)
    }

    #[inline]
    pub fn recurrent_layers(&self) -> &[RecurrentLayerState] {
        &self.recurrent_layers
    }

    #[inline]
    pub fn recurrent_layers_mut(&mut self) -> &mut [RecurrentLayerState] {
        &mut self.recurrent_layers
    }

    #[inline]
    pub fn draft_plane(&self) -> &ShiftedDraftPlane {
        &self.draft_plane
    }

    #[inline]
    pub fn visible_output(&self) -> &str {
        &self.visible_output
    }

    #[inline]
    pub const fn usage(&self) -> SpeculativeUsage {
        self.usage
    }

    #[inline]
    pub const fn remaining_budget(&self) -> usize {
        self.remaining_budget
    }

    #[inline]
    pub const fn version(&self) -> u64 {
        self.version
    }

    #[inline]
    pub const fn stop_reason(&self) -> Option<SpeculativeStopReason> {
        self.terminated
    }

    #[inline]
    pub const fn rng_cursor(&self) -> u64 {
        self.rng_cursor
    }

    /// Record completion of prompt (or suffix) prefill over `valid_tokens` inside a possibly
    /// larger execution bucket (`bucket_rows >= valid_tokens.len()`).
    ///
    /// - Padded rows `valid_tokens.len()..bucket_rows` change NO cursor, draft entry, or carry.
    /// - Catches up `ShiftedOwnKv` draft KV using true shifted pairs `(token_i, prev_target_carry)`.
    /// - Does NOT yet commit any generated token (`C == H` after this call).
    pub fn record_prefill_chunk(
        &mut self,
        valid_tokens: &[u32],
        bucket_rows: usize,
        target_carries: &[Vec<f32>],
    ) -> SpeculativeResult<()> {
        if self.active_round.is_some() {
            return Err(SpeculativeError::UncommittedRound {
                op: "record_prefill_chunk",
            });
        }
        if self.pending_anchor.is_some() {
            return Err(SpeculativeError::InvalidConfig(
                "cannot prefill while a pending anchor token is unconsumed".into(),
            ));
        }
        if valid_tokens.len() > bucket_rows {
            return Err(SpeculativeError::InvalidConfig(format!(
                "valid_tokens len {} exceeds bucket_rows {bucket_rows}",
                valid_tokens.len()
            )));
        }
        if target_carries.len() < valid_tokens.len() {
            return Err(SpeculativeError::VerifyBatchWidthMismatch {
                expected: valid_tokens.len(),
                got: target_carries.len(),
            });
        }

        let start_row = self.consumed_rows;
        let mut prev_carry = self
            .last_target_carry
            .clone()
            .unwrap_or_else(|| Arc::new(vec![0.0_f32; self.carry_dim]));

        let mut draft_entries = Vec::with_capacity(valid_tokens.len());
        for (i, &tok) in valid_tokens.iter().enumerate() {
            let carry = &target_carries[i];
            if carry.len() != self.carry_dim {
                return Err(SpeculativeError::CarryWidthMismatch {
                    row: i,
                    expected: self.carry_dim,
                    got: carry.len(),
                });
            }
            draft_entries.push(DraftRepairEntry {
                logical_row: start_row + i,
                token_id: tok,
                prev_target_carry: Arc::clone(&prev_carry),
            });
            prev_carry = Arc::new(carry.clone());
        }

        self.draft_plane.append_verified(&draft_entries)?;
        self.committed_history.extend_from_slice(valid_tokens);
        self.consumed_rows += valid_tokens.len();
        self.usage.prompt_tokens += valid_tokens.len();
        if !valid_tokens.is_empty() {
            self.last_target_carry = Some(prev_carry);
        }
        self.version += 1;
        self.assert_cursor_invariant();
        Ok(())
    }

    /// Commit the first generated prediction `a` sampled from the last prompt row (e.g. row 12
    /// of a 13-token prompt).
    ///
    /// Advances `H` (`13 -> 14`), keeps `C` (`13`), records `a` as `pending_anchor`, updates
    /// usage/stop-buffer/visible-text, and bumps `version`. No state claims to have consumed `a`!
    pub fn commit_first_prediction(
        &mut self,
        first_token: u32,
        policy: &VerifyPolicy<'_>,
    ) -> SpeculativeResult<String> {
        if self.active_round.is_some() {
            return Err(SpeculativeError::UncommittedRound {
                op: "commit_first_prediction",
            });
        }
        if self.pending_anchor.is_some() {
            return Err(SpeculativeError::InvalidConfig(
                "pending anchor already set before commit_first_prediction".into(),
            ));
        }
        if let Some(reason) = self.terminated {
            return Err(SpeculativeError::AlreadyTerminated { reason });
        }
        if self.remaining_budget == 0 {
            self.terminated = Some(SpeculativeStopReason::MaxTokens);
            self.version += 1;
            return Ok(String::new());
        }
        if let Some(grammar) = policy.grammar_allows
            && !grammar(&self.committed_history, first_token)
        {
            return Err(SpeculativeError::GrammarRejected {
                row: 0,
                token: first_token,
            });
        }

        self.rng_cursor += 1;
        if policy.eog_tokens.contains(&first_token) {
            self.terminated = Some(SpeculativeStopReason::EndOfGeneration);
            self.version += 1;
            return Ok(String::new());
        }
        if policy.stop_tokens.contains(&first_token) {
            self.terminated = Some(SpeculativeStopReason::StopToken);
            self.version += 1;
            return Ok(String::new());
        }

        let bytes = (policy.token_bytes)(first_token);
        let (mut delta, hit_stop) = self.stop_buffer.push_bytes(&bytes);
        self.committed_history.push(first_token);
        self.pending_anchor = Some(first_token);
        self.usage.generated_tokens += 1;
        self.remaining_budget -= 1;

        if hit_stop {
            self.terminated = Some(SpeculativeStopReason::StopString);
        } else if self.remaining_budget == 0 {
            let tail = self.stop_buffer.flush_non_stop_terminal();
            delta.push_str(&tail);
            self.terminated = Some(SpeculativeStopReason::MaxTokens);
        }

        self.visible_output.push_str(&delta);
        self.version += 1;
        self.assert_cursor_invariant();
        Ok(delta)
    }

    /// Resolve effective draft proposals for the next round respecting `DraftPolicy::Off` default,
    /// grammar lockstep rule, remaining budget, and optional diagnostic forced proposals.
    pub fn choose_proposals<F>(
        &self,
        policy: SpecDraftPolicy,
        diagnostic: &DiagnosticDraftOverride,
        grammar_active: bool,
        mut draft_fn: F,
    ) -> Vec<u32>
    where
        F: FnMut(usize) -> Vec<u32>,
    {
        if self.pending_anchor.is_none() || self.terminated.is_some() || self.remaining_budget == 0
        {
            return Vec::new();
        }
        if let DiagnosticDraftOverride::ForcedProposals(forced) = diagnostic {
            return forced.clone();
        }
        if grammar_active {
            // Lockstep single-step decode under grammar until per-row lookahead is qualified.
            return Vec::new();
        }
        match policy {
            SpecDraftPolicy::Off => Vec::new(),
            SpecDraftPolicy::Auto { max_draft_tokens } => {
                let k = max_draft_tokens.min(self.remaining_budget);
                if k == 0 {
                    Vec::new()
                } else {
                    let mut p = draft_fn(k);
                    p.truncate(k);
                    p
                }
            }
        }
    }

    /// Open a private verification round consuming `[pending_anchor, d1, ..., dk]`.
    ///
    /// Opens coupled tentative rounds on every recurrent GDN + conv layer and marks draft KV rows
    /// produced during recursive drafting as dirty pending target verification & repair.
    pub fn begin_verify_round(
        &mut self,
        proposals: Vec<u32>,
    ) -> SpeculativeResult<SpeculativeRound> {
        if let Some(active) = self.active_round {
            return Err(SpeculativeError::RoundAlreadyActive {
                active_round_id: active.round_id,
            });
        }
        if let Some(reason) = self.terminated {
            return Err(SpeculativeError::AlreadyTerminated { reason });
        }
        let Some(anchor) = self.pending_anchor else {
            return Err(SpeculativeError::NoPendingAnchor {
                consumed: self.consumed_rows,
                committed: self.committed_history.len(),
            });
        };

        // Open coupled tentative rounds on every recurrent layer (rollback any opened if one fails).
        let mut opened = 0usize;
        for idx in 0..self.recurrent_layers.len() {
            match self.recurrent_layers[idx].begin_round() {
                Ok(c) if c == self.consumed_rows => opened += 1,
                Ok(c) => {
                    let layer_idx = self.recurrent_layers[idx].layer_idx;
                    for prev in &mut self.recurrent_layers[..opened] {
                        let _ = prev.abort_round();
                    }
                    return Err(SpeculativeError::InvalidConfig(format!(
                        "recurrent layer {layer_idx} cursor {c} != session consumed_rows {}",
                        self.consumed_rows
                    )));
                }
                Err(err) => {
                    for prev in &mut self.recurrent_layers[..opened] {
                        let _ = prev.abort_round();
                    }
                    return Err(SpeculativeError::Recurrent(err));
                }
            }
        }

        self.draft_plane.mark_tentative_proposals(proposals.len());

        let round_id = self.next_round_id;
        self.next_round_id += 1;
        let expected_version = self.version;
        self.active_round = Some(ActiveRoundMeta {
            round_id,
            expected_version,
        });

        let mut verify_inputs = Vec::with_capacity(1 + proposals.len());
        verify_inputs.push(anchor);
        verify_inputs.extend_from_slice(&proposals);

        Ok(SpeculativeRound {
            round_id,
            expected_version,
            pre_round_consumed_rows: self.consumed_rows,
            pre_round_committed_len: self.committed_history.len(),
            anchor,
            proposals,
            verify_inputs,
        })
    }

    /// Abort an active round (e.g. cancellation before publication), restoring exact pre-round
    /// `C`, `H`, `pending_anchor`, recurrent layers, and draft plane with zero observable effects.
    pub fn abort_round(
        &mut self,
        round: SpeculativeRound,
    ) -> SpeculativeResult<RoundPublishReceipt> {
        self.validate_round_handle(&round)?;
        for layer in &mut self.recurrent_layers {
            layer.abort_round()?;
        }
        self.draft_plane.abort_tentative(self.consumed_rows);
        self.active_round = None;
        self.assert_cursor_invariant();

        Ok(RoundPublishReceipt {
            published: false,
            cancelled: true,
            version: self.version,
            consumed_rows: self.consumed_rows,
            committed_history_len: self.committed_history.len(),
            pending_anchor: self.pending_anchor,
            accepted_matches: 0,
            kept_consumed_in_round: 0,
            emitted_bonus: false,
            emitted_correction: None,
            committed_tokens_delta: Vec::new(),
            terminal_control_token: None,
            visible_delta: String::new(),
            draft_repair: None,
            stop_reason: None,
        })
    }

    /// Verify target predictions for `round`, construct the exact `ShiftedOwnKv` draft repair plan
    /// from verified target carries, and atomically publish (or abort cleanly if cancelled before
    /// publication).
    pub fn verify_and_publish_round(
        &mut self,
        round: SpeculativeRound,
        batch: &VerifyBatchInput<'_>,
        policy: &VerifyPolicy<'_>,
        cancelled_before_publish: bool,
    ) -> SpeculativeResult<RoundPublishReceipt> {
        self.validate_round_handle(&round)?;

        if cancelled_before_publish {
            return self.abort_round(round);
        }

        let k = round.proposals.len();
        let expected_w = k + 1;
        if batch.target_predictions.len() != expected_w {
            return Err(SpeculativeError::VerifyBatchWidthMismatch {
                expected: expected_w,
                got: batch.target_predictions.len(),
            });
        }
        if batch.target_carries.len() != expected_w {
            return Err(SpeculativeError::VerifyBatchWidthMismatch {
                expected: expected_w,
                got: batch.target_carries.len(),
            });
        }
        for (row, carry) in batch.target_carries.iter().enumerate() {
            if carry.len() != self.carry_dim {
                return Err(SpeculativeError::CarryWidthMismatch {
                    row,
                    expected: self.carry_dim,
                    got: carry.len(),
                });
            }
        }

        // Stage every side effect privately before atomic publication.
        let mut priv_stop = self.stop_buffer.clone();
        let mut priv_budget = self.remaining_budget;
        let mut priv_history = self.committed_history.clone();
        let mut visible_delta = String::new();
        let mut committed_tokens_delta: Vec<u32> = Vec::new();
        let mut generated_inc = 0usize;
        let mut rng_draws = 0u64;
        let mut accepted_matches = 0usize;
        let mut emitted_bonus = false;
        let mut emitted_correction: Option<u32> = None;
        let mut terminal_control_token: Option<u32> = None;
        let mut stop_reason: Option<SpeculativeStopReason> = None;
        let mut next_pending: Option<u32> = None;
        let mut terminal_matched = false;
        let mut mismatched = false;

        // 1. Verify each proposal d_{j+1} against target prediction at row j (0..k).
        for j in 0..k {
            let pred = batch.target_predictions[j];
            let prop = round.proposals[j];

            if let Some(grammar) = policy.grammar_allows
                && !grammar(&priv_history, pred)
            {
                return Err(SpeculativeError::GrammarRejected {
                    row: j,
                    token: pred,
                });
            }
            rng_draws += 1;

            if pred == prop {
                // Proposal `prop` matched target prediction!
                accepted_matches += 1;

                if policy.eog_tokens.contains(&prop) {
                    // Terminal EOG matched: keep state ONLY through `prop` (or prior non-EOG?
                    // Note: consuming row `j + 1` keeps state through `d_{j+1}` if appended,
                    // whereas EOG is a control ID excluded from `committed_history` & `usage`).
                    // To preserve `H == C` cleanly without putting control EOG in user text,
                    // keep consumed through row `j` (the row that predicted EOG) and emit no c!
                    // Wait: for non-EOG terminal matches (`stop_tokens`, `StopString`, `MaxTokens`),
                    // keep state through `d_{j+1}` and commit `d_{j+1}` with `H == C`!
                    terminal_control_token = Some(prop);
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::EndOfGeneration);
                    terminal_matched = true;
                    break;
                }
                if policy.stop_tokens.contains(&prop) {
                    terminal_control_token = Some(prop);
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::StopToken);
                    terminal_matched = true;
                    break;
                }

                // Visible / normal matched token: commit `prop`, check stop string & budget.
                priv_history.push(prop);
                committed_tokens_delta.push(prop);
                generated_inc += 1;
                priv_budget = priv_budget.saturating_sub(1);

                let bytes = (policy.token_bytes)(prop);
                let (delta, hit_stop) = priv_stop.push_bytes(&bytes);
                visible_delta.push_str(&delta);

                if hit_stop {
                    stop_reason = Some(SpeculativeStopReason::StopString);
                    terminal_matched = true;
                    break;
                }
                if priv_budget == 0 {
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::MaxTokens);
                    terminal_matched = true;
                    break;
                }
            } else {
                // Mismatch at proposal index `j`: target chooses correction `c = pred`.
                mismatched = true;
                if policy.eog_tokens.contains(&pred) {
                    terminal_control_token = Some(pred);
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::EndOfGeneration);
                } else if policy.stop_tokens.contains(&pred) {
                    terminal_control_token = Some(pred);
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::StopToken);
                } else if priv_budget > 0 {
                    emitted_correction = Some(pred);
                    priv_history.push(pred);
                    committed_tokens_delta.push(pred);
                    generated_inc += 1;
                    priv_budget -= 1;
                    next_pending = Some(pred);

                    let bytes = (policy.token_bytes)(pred);
                    let (delta, hit_stop) = priv_stop.push_bytes(&bytes);
                    visible_delta.push_str(&delta);

                    if hit_stop {
                        stop_reason = Some(SpeculativeStopReason::StopString);
                    } else if priv_budget == 0 {
                        let tail = priv_stop.flush_non_stop_terminal();
                        visible_delta.push_str(&tail);
                        stop_reason = Some(SpeculativeStopReason::MaxTokens);
                    }
                } else {
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::MaxTokens);
                }
                break;
            }
        }

        // 2. If all `k` proposals matched (including `k == 0` single-step decode) without
        //    terminating on a matched token, evaluate the bonus / next token from row `k`!
        if !mismatched && !terminal_matched {
            let bonus = batch.target_predictions[k];
            let grammar_ok = policy
                .grammar_allows
                .is_none_or(|g| g(&priv_history, bonus));
            if priv_budget > 0 && grammar_ok {
                rng_draws += 1;
                if policy.eog_tokens.contains(&bonus) {
                    terminal_control_token = Some(bonus);
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::EndOfGeneration);
                } else if policy.stop_tokens.contains(&bonus) {
                    terminal_control_token = Some(bonus);
                    let tail = priv_stop.flush_non_stop_terminal();
                    visible_delta.push_str(&tail);
                    stop_reason = Some(SpeculativeStopReason::StopToken);
                } else {
                    if k > 0 {
                        emitted_bonus = true;
                    } else {
                        emitted_correction = Some(bonus);
                    }
                    priv_history.push(bonus);
                    committed_tokens_delta.push(bonus);
                    generated_inc += 1;
                    priv_budget -= 1;
                    next_pending = Some(bonus);

                    let bytes = (policy.token_bytes)(bonus);
                    let (delta, hit_stop) = priv_stop.push_bytes(&bytes);
                    visible_delta.push_str(&delta);

                    if hit_stop {
                        stop_reason = Some(SpeculativeStopReason::StopString);
                    } else if priv_budget == 0 {
                        let tail = priv_stop.flush_non_stop_terminal();
                        visible_delta.push_str(&tail);
                        stop_reason = Some(SpeculativeStopReason::MaxTokens);
                    }
                }
            } else if !grammar_ok {
                return Err(SpeculativeError::GrammarRejected {
                    row: k,
                    token: bonus,
                });
            } else {
                let tail = priv_stop.flush_non_stop_terminal();
                visible_delta.push_str(&tail);
                stop_reason = Some(SpeculativeStopReason::MaxTokens);
            }
        }

        // 3. Determine exact number of target input rows kept (`keep_consumed`):
        //    - When `terminal_control_token` ended on a matched proposal `d_m`, `d_m` was NOT added
        //      to `committed_history` (`accepted_matches` counted it, `committed_tokens_delta` has
        //      `accepted_matches - 1` tokens), so target keeps `1 + (accepted_matches - 1)` inputs
        //      (all committed non-control tokens `[a, d1, ..., d_{m-1}]`), preserving `C == H`!
        //    - When a visible matched proposal `d_m` terminated (`StopString` or `MaxTokens`),
        //      `d_m` IS in `committed_history`, `next_pending` is `None`, and target keeps
        //      `1 + accepted_matches` inputs `[a, d1, ..., d_m]`, preserving `C == H`!
        //    - On mismatch (`j < k`): keeps `1 + j` inputs `[a, d1, ..., d_j]`. If `c` is pending,
        //      `H == C + 1`; if `c` was control EOG, `next_pending` is `None` and `H == C`!
        //    - On all-match (`j == k`): keeps `k + 1` inputs `[a, d1, ..., dk]`. If bonus `b` is
        //      pending, `H == C + 1`; otherwise `H == C`!
        let kept_consumed_in_round = if terminal_matched && terminal_control_token.is_some() {
            accepted_matches // 1 (anchor) + (accepted_matches - 1) non-control matches
        } else {
            1 + accepted_matches
        };
        debug_assert!(kept_consumed_in_round >= 1 && kept_consumed_in_round <= expected_w);

        // 4. Construct exact ShiftedOwnKv draft repair plan using ONLY verified target carries!
        let c_old = self.consumed_rows;
        let c_new = c_old + kept_consumed_in_round;
        let pre_round_carry = self
            .last_target_carry
            .clone()
            .unwrap_or_else(|| Arc::new(vec![0.0_f32; self.carry_dim]));

        let mut verified_pairs = Vec::with_capacity(kept_consumed_in_round);
        for r in 0..kept_consumed_in_round {
            let prev_target_carry = if r == 0 {
                Arc::clone(&pre_round_carry)
            } else {
                Arc::new(batch.target_carries[r - 1].clone())
            };
            verified_pairs.push(DraftRepairEntry {
                logical_row: c_old + r,
                token_id: round.verify_inputs[r],
                prev_target_carry,
            });
        }
        let draft_repair = DraftRepairPlan {
            rollback_draft_to: c_old,
            verified_pairs,
            target_draft_consumed_rows: c_new,
        };

        // 5. Commit atomically across recurrent layers, draft plane, cursors, text, and usage!
        for layer in &mut self.recurrent_layers {
            layer.commit_round(kept_consumed_in_round)?;
        }
        self.draft_plane.apply_repair(&draft_repair)?;

        self.consumed_rows = c_new;
        self.last_target_carry = Some(Arc::new(
            batch.target_carries[kept_consumed_in_round - 1].clone(),
        ));
        self.committed_history = priv_history;
        self.pending_anchor = next_pending;
        self.stop_buffer = priv_stop;
        self.visible_output.push_str(&visible_delta);
        self.usage.drafted_tokens += k;
        self.usage.accepted_tokens += accepted_matches;
        self.usage.generated_tokens += generated_inc;
        self.remaining_budget = priv_budget;
        self.rng_cursor += rng_draws;
        self.terminated = stop_reason;
        self.active_round = None;
        self.version += 1;

        self.assert_cursor_invariant();

        Ok(RoundPublishReceipt {
            published: true,
            cancelled: false,
            version: self.version,
            consumed_rows: self.consumed_rows,
            committed_history_len: self.committed_history.len(),
            pending_anchor: self.pending_anchor,
            accepted_matches,
            kept_consumed_in_round,
            emitted_bonus,
            emitted_correction,
            committed_tokens_delta,
            terminal_control_token,
            visible_delta,
            draft_repair: Some(draft_repair),
            stop_reason,
        })
    }

    /// Seal an unconsumed pending anchor token (consuming it into target & draft state without
    /// sampling a new token) so `C == H` before taking a KV snapshot (`f0fb08ccc` §4).
    pub fn seal_pending_anchor(
        &mut self,
        target_carry_after_anchor: Vec<f32>,
    ) -> SpeculativeResult<()> {
        if self.active_round.is_some() {
            return Err(SpeculativeError::UncommittedRound {
                op: "seal_pending_anchor",
            });
        }
        let Some(anchor) = self.pending_anchor else {
            return Ok(());
        };
        if target_carry_after_anchor.len() != self.carry_dim {
            return Err(SpeculativeError::CarryWidthMismatch {
                row: 0,
                expected: self.carry_dim,
                got: target_carry_after_anchor.len(),
            });
        }
        let prev_carry = self
            .last_target_carry
            .clone()
            .unwrap_or_else(|| Arc::new(vec![0.0_f32; self.carry_dim]));
        let entry = DraftRepairEntry {
            logical_row: self.consumed_rows,
            token_id: anchor,
            prev_target_carry: prev_carry,
        };
        self.draft_plane.append_verified(&[entry])?;
        self.consumed_rows += 1;
        self.last_target_carry = Some(Arc::new(target_carry_after_anchor));
        self.pending_anchor = None;
        self.version += 1;
        self.assert_cursor_invariant();
        Ok(())
    }

    /// Verify that no unconsumed pending token exists before exposing a KV snapshot (`f0fb08ccc` §4).
    pub fn check_snapshot_ready(&self) -> SpeculativeResult<usize> {
        if self.active_round.is_some() {
            return Err(SpeculativeError::UncommittedRound {
                op: "check_snapshot_ready",
            });
        }
        if let Some(pending) = self.pending_anchor {
            return Err(SpeculativeError::UnconsumedPendingToken {
                consumed: self.consumed_rows,
                committed: self.committed_history.len(),
                pending,
            });
        }
        Ok(self.consumed_rows)
    }

    /// Capture a restorable [`PrefixCheckpoint`] describing strictly the `C` materialized rows
    /// (`committed_history[..C]`), never claiming an unconsumed pending token is materialized!
    pub fn checkpoint_materialized(
        &self,
        legal_boundary: bool,
        has_saved_terminal_logits: bool,
    ) -> SpeculativeResult<PrefixCheckpoint> {
        if self.active_round.is_some() {
            return Err(SpeculativeError::UncommittedRound {
                op: "checkpoint_materialized",
            });
        }
        let mut rec_cps = Vec::with_capacity(self.recurrent_layers.len());
        for layer in &self.recurrent_layers {
            let cp = layer.checkpoint()?;
            if cp.consumed_rows != self.consumed_rows {
                return Err(SpeculativeError::InvalidConfig(format!(
                    "recurrent layer {} at {} != consumed_rows {}",
                    cp.layer_idx, cp.consumed_rows, self.consumed_rows
                )));
            }
            rec_cps.push(cp);
        }
        let draft_checkpoint = self.draft_plane.checkpoint()?;
        Ok(PrefixCheckpoint {
            consumed_rows: self.consumed_rows,
            token_prefix: self.committed_history[..self.consumed_rows].to_vec(),
            legal_boundary,
            has_saved_terminal_logits,
            target_carry: self.last_target_carry.clone(),
            recurrent_layers: rec_cps,
            draft_checkpoint,
        })
    }

    /// Copy-on-write fork of this committed session (`LLM-API-REVIEW-CODEX.md` row 7).
    ///
    /// Inherits exact `(C, H, pending_anchor, last_target_carry, version)` and forks every
    /// recurrent layer and draft plane via O(1) `Arc` sharing; subsequent branch writes never
    /// mutate sibling state.
    pub fn fork(&self) -> SpeculativeResult<Self> {
        if self.active_round.is_some() {
            return Err(SpeculativeError::UncommittedRound { op: "fork" });
        }
        let mut forked_layers = Vec::with_capacity(self.recurrent_layers.len());
        for layer in &self.recurrent_layers {
            forked_layers.push(layer.fork()?);
        }
        Ok(Self {
            carry_dim: self.carry_dim,
            consumed_rows: self.consumed_rows,
            committed_history: self.committed_history.clone(),
            pending_anchor: self.pending_anchor,
            last_target_carry: self.last_target_carry.clone(),
            recurrent_layers: forked_layers,
            draft_plane: self.draft_plane.fork()?,
            stop_buffer: self.stop_buffer.clone(),
            visible_output: self.visible_output.clone(),
            usage: self.usage,
            remaining_budget: self.remaining_budget,
            version: self.version,
            next_round_id: self.next_round_id,
            active_round: None,
            terminated: self.terminated,
            rng_cursor: self.rng_cursor,
        })
    }

    fn validate_round_handle(&self, round: &SpeculativeRound) -> SpeculativeResult<()> {
        if round.expected_version != self.version {
            return Err(SpeculativeError::StalePredecessorVersion {
                expected: round.expected_version,
                actual: self.version,
            });
        }
        match self.active_round {
            Some(meta)
                if meta.round_id == round.round_id
                    && meta.expected_version == round.expected_version =>
            {
                Ok(())
            }
            _ => Err(SpeculativeError::NoMatchingActiveRound {
                round_id: round.round_id,
            }),
        }
    }

    #[inline]
    fn assert_cursor_invariant(&self) {
        let expected_h = self.consumed_rows + usize::from(self.pending_anchor.is_some());
        debug_assert_eq!(
            self.committed_history.len(),
            expected_h,
            "two-cursor invariant violated: C={}, H={}, pending={:?}",
            self.consumed_rows,
            self.committed_history.len(),
            self.pending_anchor
        );
        if let Some(a) = self.pending_anchor {
            debug_assert_eq!(self.committed_history.last().copied(), Some(a));
        }
        debug_assert_eq!(self.draft_plane.consumed_rows(), self.consumed_rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::delta_net::{
        ConvHistorySpec, DeltaNetBatchInputs, DeltaNetSpec, RowMask, gdn_decay_gate_f32,
        l2_norm_per_head_f32, sigmoid_f32,
    };

    const EOG: u32 = 151_645;
    const STOP_TOK: u32 = 151_643;

    fn carry_for(tag: usize, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|i| ((tag * 17 + i * 3 + 1) as f32) * 0.01)
            .collect()
    }

    fn simple_tok_bytes(tok: u32) -> Vec<u8> {
        match tok {
            100 => b"a".to_vec(),
            101 => b"d1".to_vec(),
            102 => b"d2".to_vec(),
            103 => b"d3".to_vec(),
            104 => b"d4".to_vec(),
            200 => b"c".to_vec(),
            201 => b"b".to_vec(),
            301 => b"Hello E".to_vec(),
            302 => b"N".to_vec(),
            303 => b"D!".to_vec(),
            304 => b"X".to_vec(),
            // Multi-byte UTF-8 split ("€" = [0xE2, 0x82, 0xAC])
            401 => vec![0xE2, 0x82],
            402 => vec![0xAC],
            other => format!("<t{other}>").into_bytes(),
        }
    }

    fn make_recurrent_step_data(
        layer_spec: &DeltaNetSpec,
        channels: usize,
        seed: usize,
        rows: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let make_vec = |s: usize, len: usize, sc: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (((s * 97 + i * 29 + 13) % 89) as f32 - 44.0) * sc)
                .collect()
        };
        let raw = make_vec(seed + 1, rows * channels, 0.05);
        let q_raw = make_vec(seed + 2, rows * layer_spec.key_width(), 0.04);
        let k_raw = make_vec(seed + 3, rows * layer_spec.key_width(), 0.04);
        let q = l2_norm_per_head_f32(
            &q_raw,
            rows,
            layer_spec.num_k_heads,
            layer_spec.head_dim,
            1e-6,
        )
        .unwrap();
        let k = l2_norm_per_head_f32(
            &k_raw,
            rows,
            layer_spec.num_k_heads,
            layer_spec.head_dim,
            1e-6,
        )
        .unwrap();
        let v = make_vec(seed + 4, rows * layer_spec.value_width(), 0.03);
        let alpha = make_vec(seed + 5, rows * layer_spec.num_v_heads, 0.03);
        let g = gdn_decay_gate_f32(
            &alpha,
            &vec![-0.4_f32; layer_spec.num_v_heads],
            &vec![0.1_f32; layer_spec.num_v_heads],
            rows,
            layer_spec.num_v_heads,
        )
        .unwrap();
        let beta: Vec<f32> = make_vec(seed + 6, rows * layer_spec.num_v_heads, 0.04)
            .into_iter()
            .map(sigmoid_f32)
            .collect();
        (raw, q, k, v, g, beta)
    }

    #[test]
    fn codex_concrete_qwen35_trace_table_end_to_end() {
        // Verifies EVERY SINGLE ROW of Codex's concrete Qwen3.5 trace table in
        // `LLM-API-REVIEW-CODEX.md`:
        // 1. Prefill 13 valid prompt tokens in a 16-row bucket -> C=13, H=13.
        // 2. Commit first prediction a -> C=13, H=14, pending_anchor=Some(a).
        // 3. Four proposals [d1, d2, d3, d4] -> target evaluates [a, d1, d2, d3, d4].
        // 4. d1, d2 match, target chooses c instead of d3 -> C=16, H=17, pending=Some(c),
        //    keep target hidden row 2, repair draft through d2 from true shifted carries,
        //    never publish d3 or d4.
        // 5. Cancel midway through next round (tentative c consumption) -> C=16, H=17,
        //    c preserved exactly once, memoized checkpoint describes 16 consumed rows.
        // 6. New request from next turn (first changed token at index 9, legal cut at 8) ->
        //    restore through index 7 (C=8) and replay starting at index 8.
        // 7. Fork live session at 16/17 -> inherits c, branch writes isolated from sibling!
        let d_spec = DeltaNetSpec::new(2, 4, 8, 5).unwrap();
        let channels = 2 * d_spec.key_width() + d_spec.value_width();
        let c_spec = ConvHistorySpec::new(channels, 4, 1, 5).unwrap();
        let conv_w = vec![0.25_f32; channels * 4];
        let carry_dim = 16usize;

        let rec = RecurrentLayerState::new(0, c_spec, d_spec).unwrap();
        let mut session = ShiftedOwnKvState::new(carry_dim, 64, &[], vec![rec]).unwrap();

        // Default DraftPolicy MUST be Off!
        assert_eq!(DraftPolicy::default(), DraftPolicy::Off);
        assert!(
            session
                .choose_proposals(
                    DraftPolicy::default(),
                    &DiagnosticDraftOverride::None,
                    false,
                    |_| vec![1, 2]
                )
                .is_empty()
        );

        // Row 1: Prefill 13 valid tokens inside a 16-row bucket (rows 13..16 are execution pads).
        let prompt: Vec<u32> = (1..=13).collect();
        let prompt_carries: Vec<Vec<f32>> = (0..16).map(|i| carry_for(i + 1, carry_dim)).collect();
        let (raw16, q16, k16, v16, g16, b16) = make_recurrent_step_data(&d_spec, channels, 10, 16);

        // Advance recurrent layer with 13 valid rows inside 16-row bucket.
        session.recurrent_layers_mut()[0]
            .conv
            .apply_conv1d_committed(&raw16, &conv_w, 16, RowMask::ValidPrefix(13), true)
            .unwrap();
        session.recurrent_layers_mut()[0]
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q16,
                k: &k16,
                v: &v16,
                g: &g16,
                beta: &b16,
                bucket_rows: 16,
                mask: RowMask::ValidPrefix(13),
            })
            .unwrap();
        session
            .record_prefill_chunk(&prompt, 16, &prompt_carries[..13])
            .unwrap();

        assert_eq!(session.consumed_rows(), 13);
        assert_eq!(session.committed_history_len(), 13);
        assert_eq!(session.pending_anchor(), None);
        assert_eq!(session.draft_plane().consumed_rows(), 13);
        // Draft row 0 used zero carry; row 12 used target carry row 11.
        assert_eq!(
            session.draft_plane().verified_entries()[0]
                .prev_target_carry
                .as_slice(),
            &vec![0.0_f32; carry_dim][..]
        );
        assert_eq!(
            session.draft_plane().verified_entries()[12]
                .prev_target_carry
                .as_slice(),
            prompt_carries[11].as_slice()
        );

        // Save an illustrative legal cut at C=8 (for Row 6 multi-turn restoration test below).
        let mut cut8_session = ShiftedOwnKvState::new(
            carry_dim,
            64,
            &[],
            vec![RecurrentLayerState::new(0, c_spec, d_spec).unwrap()],
        )
        .unwrap();
        cut8_session.recurrent_layers_mut()[0]
            .conv
            .apply_conv1d_committed(
                &raw16[..8 * channels],
                &conv_w,
                8,
                RowMask::ValidPrefix(8),
                true,
            )
            .unwrap();
        cut8_session.recurrent_layers_mut()[0]
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q16[..8 * d_spec.key_width()],
                k: &k16[..8 * d_spec.key_width()],
                v: &v16[..8 * d_spec.value_width()],
                g: &g16[..8 * d_spec.num_v_heads],
                beta: &b16[..8 * d_spec.num_v_heads],
                bucket_rows: 8,
                mask: RowMask::ValidPrefix(8),
            })
            .unwrap();
        cut8_session
            .record_prefill_chunk(&prompt[..8], 8, &prompt_carries[..8])
            .unwrap();
        let cut_at_8 = cut8_session.checkpoint_materialized(true, false).unwrap();

        // Row 2: Commit first prediction `a = 100` -> C=13, H=14, pending_anchor=Some(100).
        let policy = VerifyPolicy {
            eog_tokens: &[EOG],
            stop_tokens: &[STOP_TOK],
            token_bytes: &simple_tok_bytes,
            grammar_allows: None,
        };
        let delta_a = session.commit_first_prediction(100, &policy).unwrap();
        assert_eq!(delta_a, "a");
        assert_eq!(session.consumed_rows(), 13);
        assert_eq!(session.committed_history_len(), 14);
        assert_eq!(session.pending_anchor(), Some(100));
        assert_eq!(session.usage().generated_tokens, 1);

        // Row 3 & 4: Diagnostic forced proposals [d1=101, d2=102, d3=103, d4=104].
        let proposals = session.choose_proposals(
            DraftPolicy::Off,
            &DiagnosticDraftOverride::ForcedProposals(vec![101, 102, 103, 104]),
            false,
            |_| unreachable!(),
        );
        assert_eq!(proposals, vec![101, 102, 103, 104]);

        let round = session.begin_verify_round(proposals).unwrap();
        assert_eq!(round.verify_inputs, vec![100, 101, 102, 103, 104]);
        assert!(session.draft_plane().has_dirty_tentative_rows());

        // Tentatively evaluate 5 rows [a, d1, d2, d3, d4] on recurrent layer.
        let (raw5, q5, k5, v5, g5, b5) = make_recurrent_step_data(&d_spec, channels, 50, 5);
        session.recurrent_layers_mut()[0]
            .conv
            .apply_conv1d_tentative(&raw5, &conv_w, 5, RowMask::ValidPrefix(5), true)
            .unwrap();
        session.recurrent_layers_mut()[0]
            .delta_net
            .apply_tentative(&DeltaNetBatchInputs {
                q: &q5,
                k: &k5,
                v: &v5,
                g: &g5,
                beta: &b5,
                bucket_rows: 5,
                mask: RowMask::ValidPrefix(5),
            })
            .unwrap();

        let th: Vec<Vec<f32>> = (0..5).map(|i| carry_for(100 + i, carry_dim)).collect();
        // Target predictions: row 0->101(d1), row 1->102(d2), row 2->200(c != d3!), row 3->999, row 4->998.
        let verify_in = VerifyBatchInput {
            target_predictions: &[101, 102, 200, 999, 998],
            target_carries: &th,
        };
        let receipt = session
            .verify_and_publish_round(round, &verify_in, &policy, false)
            .unwrap();

        assert!(receipt.published);
        assert!(!receipt.cancelled);
        assert_eq!(receipt.consumed_rows, 16);
        assert_eq!(receipt.committed_history_len, 17);
        assert_eq!(receipt.accepted_matches, 2);
        assert_eq!(receipt.kept_consumed_in_round, 3);
        assert_eq!(receipt.emitted_correction, Some(200));
        assert_eq!(receipt.pending_anchor, Some(200));
        assert_eq!(receipt.committed_tokens_delta, vec![101, 102, 200]);
        assert_eq!(session.visible_output(), "ad1d2c");
        assert_eq!(session.last_target_carry(), Some(th[2].as_slice()));
        assert!(!session.draft_plane().has_dirty_tentative_rows());
        assert_eq!(session.draft_plane().consumed_rows(), 16);

        // Verify draft KV rows 13, 14, 15 were repaired using TRUE shifted target carries!
        let draft_entries = session.draft_plane().verified_entries();
        assert_eq!(draft_entries[13].token_id, 100);
        assert_eq!(
            draft_entries[13].prev_target_carry.as_slice(),
            prompt_carries[12].as_slice()
        );
        assert_eq!(draft_entries[14].token_id, 101);
        assert_eq!(
            draft_entries[14].prev_target_carry.as_slice(),
            th[0].as_slice()
        );
        assert_eq!(draft_entries[15].token_id, 102);
        assert_eq!(
            draft_entries[15].prev_target_carry.as_slice(),
            th[1].as_slice()
        );

        // Verify bit-exact recurrent state equivalence to serial replay of the exact 16 consumed rows!
        let mut serial_rec = RecurrentLayerState::new(0, c_spec, d_spec).unwrap();
        serial_rec
            .conv
            .apply_conv1d_committed(
                &raw16[..13 * channels],
                &conv_w,
                13,
                RowMask::ValidPrefix(13),
                true,
            )
            .unwrap();
        serial_rec
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q16[..13 * d_spec.key_width()],
                k: &k16[..13 * d_spec.key_width()],
                v: &v16[..13 * d_spec.value_width()],
                g: &g16[..13 * d_spec.num_v_heads],
                beta: &b16[..13 * d_spec.num_v_heads],
                bucket_rows: 13,
                mask: RowMask::ValidPrefix(13),
            })
            .unwrap();
        serial_rec
            .conv
            .apply_conv1d_committed(
                &raw5[..3 * channels],
                &conv_w,
                3,
                RowMask::ValidPrefix(3),
                true,
            )
            .unwrap();
        serial_rec
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q5[..3 * d_spec.key_width()],
                k: &k5[..3 * d_spec.key_width()],
                v: &v5[..3 * d_spec.value_width()],
                g: &g5[..3 * d_spec.num_v_heads],
                beta: &b5[..3 * d_spec.num_v_heads],
                bucket_rows: 3,
                mask: RowMask::ValidPrefix(3),
            })
            .unwrap();
        assert_eq!(
            session.recurrent_layers()[0].delta_net.state_slice(),
            serial_rec.delta_net.state_slice()
        );
        assert_eq!(
            session.recurrent_layers()[0].conv.window_slice(),
            serial_rec.conv.window_slice()
        );

        // Row 5: Cancel midway through the next round (tentative `c=200` consumption).
        let next_round = session.begin_verify_round(vec![]).unwrap();
        assert_eq!(next_round.verify_inputs, vec![200]);
        let (raw1, q1, k1, v1, g1, b1) = make_recurrent_step_data(&d_spec, channels, 90, 1);
        session.recurrent_layers_mut()[0]
            .conv
            .apply_conv1d_tentative(&raw1, &conv_w, 1, RowMask::ValidPrefix(1), true)
            .unwrap();
        session.recurrent_layers_mut()[0]
            .delta_net
            .apply_tentative(&DeltaNetBatchInputs {
                q: &q1,
                k: &k1,
                v: &v1,
                g: &g1,
                beta: &b1,
                bucket_rows: 1,
                mask: RowMask::ValidPrefix(1),
            })
            .unwrap();
        let cancel_receipt = session
            .verify_and_publish_round(
                next_round,
                &VerifyBatchInput {
                    target_predictions: &[201],
                    target_carries: &[carry_for(200, carry_dim)],
                },
                &policy,
                true, // cancelled BEFORE publication!
            )
            .unwrap();
        assert!(!cancel_receipt.published);
        assert!(cancel_receipt.cancelled);
        assert_eq!(session.consumed_rows(), 16);
        assert_eq!(session.committed_history_len(), 17);
        assert_eq!(session.pending_anchor(), Some(200));
        // `c = 200` preserved EXACTLY ONCE!
        assert_eq!(
            session
                .committed_history()
                .iter()
                .filter(|&&id| id == 200)
                .count(),
            1
        );
        // Recurrent state restored bit-exact to C=16!
        assert_eq!(
            session.recurrent_layers()[0].delta_net.state_slice(),
            serial_rec.delta_net.state_slice()
        );
        // Memoized checkpoint describes strictly 16 consumed rows (NOT 17)!
        let cp16 = session.checkpoint_materialized(true, false).unwrap();
        assert_eq!(cp16.consumed_rows, 16);
        assert_eq!(cp16.token_prefix.len(), 16);
        assert_eq!(cp16.token_prefix.last().copied(), Some(102));
        // Snapshot refused while pending anchor `c=200` is unconsumed!
        assert!(matches!(
            session.check_snapshot_ready(),
            Err(SpeculativeError::UnconsumedPendingToken {
                consumed: 16,
                committed: 17,
                pending: 200
            })
        ));

        // Row 6: New turn whose first changed token is at index 9; latest restorable cut <= 9 is 8!
        let mut next_turn_prompt = prompt[..9].to_vec();
        next_turn_prompt.extend_from_slice(&[900, 901, 902]);
        let plan = plan_prefix_restore(&next_turn_prompt, &[cut_at_8.clone(), cp16.clone()]);
        assert_eq!(plan.checkpoint_index, Some(0));
        assert_eq!(plan.restored_rows, 8);
        assert_eq!(plan.replay_start_index, 8);
        assert!(!plan.full_hit_with_logits);

        // Full prefix hit WITHOUT saved terminal logits must back up to an earlier cut (C=8)!
        let full_prompt_16 = cp16.token_prefix.clone();
        let full_no_logits = plan_prefix_restore(&full_prompt_16, &[cut_at_8, cp16]);
        assert_eq!(full_no_logits.restored_rows, 8);
        assert_eq!(full_no_logits.replay_start_index, 8);

        // Row 7: Fork live session at C=16, H=17 -> inherits pending `c=200` and isolates branch writes!
        let mut forked = session.fork().unwrap();
        assert_eq!(forked.consumed_rows(), 16);
        assert_eq!(forked.committed_history_len(), 17);
        assert_eq!(forked.pending_anchor(), Some(200));

        // Advance `forked` by sealing `c=200` and confirm `session` is untouched.
        forked.recurrent_layers_mut()[0]
            .conv
            .apply_conv1d_committed(&raw1, &conv_w, 1, RowMask::ValidPrefix(1), true)
            .unwrap();
        forked.recurrent_layers_mut()[0]
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q1,
                k: &k1,
                v: &v1,
                g: &g1,
                beta: &b1,
                bucket_rows: 1,
                mask: RowMask::ValidPrefix(1),
            })
            .unwrap();
        forked
            .seal_pending_anchor(carry_for(555, carry_dim))
            .unwrap();
        assert_eq!(forked.consumed_rows(), 17);
        assert_eq!(forked.check_snapshot_ready().unwrap(), 17);
        assert_eq!(session.consumed_rows(), 16);
        assert_eq!(session.pending_anchor(), Some(200));
        assert_eq!(
            session.recurrent_layers()[0].delta_net.state_slice(),
            serial_rec.delta_net.state_slice()
        );
    }

    #[test]
    fn acceptance_counts_0_to_4_bonus_budget_and_terminal_matched_token() {
        let carry_dim = 8usize;
        let policy = VerifyPolicy {
            eog_tokens: &[EOG],
            stop_tokens: &[STOP_TOK],
            token_bytes: &simple_tok_bytes,
            grammar_allows: None,
        };

        // Test every acceptance count j in 0..=4 with k = 4 proposals [101, 102, 103, 104].
        for expected_matches in 0..=4usize {
            let mut s = ShiftedOwnKvState::new(carry_dim, 32, &[], vec![]).unwrap();
            s.record_prefill_chunk(
                &[1, 2, 3],
                4,
                &[
                    carry_for(1, carry_dim),
                    carry_for(2, carry_dim),
                    carry_for(3, carry_dim),
                ],
            )
            .unwrap();
            s.commit_first_prediction(100, &policy).unwrap();

            let round = s.begin_verify_round(vec![101, 102, 103, 104]).unwrap();
            let mut preds = vec![101, 102, 103, 104, 201]; // 201 = bonus when all 4 match
            if expected_matches < 4 {
                preds[expected_matches] = 200; // mismatch correction c=200
            }
            let carries: Vec<Vec<f32>> = (0..5).map(|i| carry_for(50 + i, carry_dim)).collect();
            let rec = s
                .verify_and_publish_round(
                    round,
                    &VerifyBatchInput {
                        target_predictions: &preds,
                        target_carries: &carries,
                    },
                    &policy,
                    false,
                )
                .unwrap();

            assert_eq!(rec.accepted_matches, expected_matches);
            assert_eq!(rec.kept_consumed_in_round, 1 + expected_matches);
            assert_eq!(s.consumed_rows(), 3 + 1 + expected_matches);
            assert_eq!(s.committed_history_len(), s.consumed_rows() + 1);
            if expected_matches == 4 {
                assert!(rec.emitted_bonus);
                assert_eq!(rec.pending_anchor, Some(201));
            } else {
                assert!(!rec.emitted_bonus);
                assert_eq!(rec.emitted_correction, Some(200));
                assert_eq!(rec.pending_anchor, Some(200));
            }
        }

        // All-accepted (j == 4) with remaining budget hitting 0 on d4: NO bonus emitted, C == H!
        let mut s_budget = ShiftedOwnKvState::new(carry_dim, 5, &[], vec![]).unwrap();
        s_budget
            .record_prefill_chunk(
                &[1, 2],
                2,
                &[carry_for(1, carry_dim), carry_for(2, carry_dim)],
            )
            .unwrap();
        s_budget.commit_first_prediction(100, &policy).unwrap(); // 1/5 budget used, 4 left
        let round = s_budget
            .begin_verify_round(vec![101, 102, 103, 104])
            .unwrap();
        let carries: Vec<Vec<f32>> = (0..5).map(|i| carry_for(60 + i, carry_dim)).collect();
        let rec = s_budget
            .verify_and_publish_round(
                round,
                &VerifyBatchInput {
                    target_predictions: &[101, 102, 103, 104, 201],
                    target_carries: &carries,
                },
                &policy,
                false,
            )
            .unwrap();
        assert_eq!(rec.accepted_matches, 4);
        assert!(!rec.emitted_bonus);
        assert_eq!(rec.stop_reason, Some(SpeculativeStopReason::MaxTokens));
        assert_eq!(rec.pending_anchor, None);
        assert_eq!(s_budget.consumed_rows(), 7);
        assert_eq!(s_budget.committed_history_len(), 7);
        assert_eq!(s_budget.usage().generated_tokens, 5);

        // Terminal matched token d2 (triggers stop string "END"): keep state ONLY through d2,
        // NEVER consume d3/d4, NEVER emit correction c!
        let mut s_term =
            ShiftedOwnKvState::new(carry_dim, 32, &["END".to_owned()], vec![]).unwrap();
        s_term
            .record_prefill_chunk(
                &[1, 2],
                2,
                &[carry_for(1, carry_dim), carry_for(2, carry_dim)],
            )
            .unwrap();
        // First anchor token 301 = "Hello E" -> emits "Hello ", holds "E".
        assert_eq!(
            s_term.commit_first_prediction(301, &policy).unwrap(),
            "Hello "
        );
        // Proposals: d1=302("N"), d2=303("D!"), d3=103, d4=104.
        let round = s_term.begin_verify_round(vec![302, 303, 103, 104]).unwrap();
        let rec = s_term
            .verify_and_publish_round(
                round,
                &VerifyBatchInput {
                    target_predictions: &[302, 303, 200, 999, 998],
                    target_carries: &carries,
                },
                &policy,
                false,
            )
            .unwrap();
        assert_eq!(rec.accepted_matches, 2);
        assert_eq!(rec.kept_consumed_in_round, 3); // [a=301, d1=302, d2=303] ONLY!
        assert_eq!(rec.emitted_correction, None); // NEVER emit c=200!
        assert!(!rec.emitted_bonus);
        assert_eq!(rec.pending_anchor, None);
        assert_eq!(rec.stop_reason, Some(SpeculativeStopReason::StopString));
        assert_eq!(s_term.visible_output(), "Hello "); // "END!" suppressed cleanly!
        assert_eq!(s_term.consumed_rows(), 5);
        assert_eq!(s_term.committed_history_len(), 5);
        assert_eq!(s_term.usage().generated_tokens, 3); // includes string-stop triggering token!
    }

    #[test]
    fn stop_string_holdback_disambiguation_and_utf8_split_across_rounds() {
        let mut buf = StopStringBuffer::new(&["END".to_owned()]);
        // "Hello E" -> emits "Hello ", holds "E"
        assert_eq!(buf.push_bytes(b"Hello E"), ("Hello ".to_owned(), false));
        assert_eq!(buf.pending_bytes(), b"E");
        // "N" -> holds "EN"
        assert_eq!(buf.push_bytes(b"N"), (String::new(), false));
        assert_eq!(buf.pending_bytes(), b"EN");
        // "X" -> disambiguates "EN", emits "ENX" losslessly!
        assert_eq!(buf.push_bytes(b"X"), ("ENX".to_owned(), false));
        assert!(buf.pending_bytes().is_empty());

        // Split UTF-8 "€" across two tokens [0xE2, 0x82] + [0xAC]
        assert_eq!(buf.push_bytes(&[0xE2, 0x82]), (String::new(), false));
        assert_eq!(buf.push_bytes(&[0xAC]), ("€".to_owned(), false));

        // Now match "END" split across two pushes
        assert_eq!(buf.push_bytes(b"ok EN"), ("ok ".to_owned(), false));
        assert_eq!(buf.push_bytes(b"Dtail"), (String::new(), true));
        assert!(buf.is_stopped());
        assert_eq!(buf.flush_non_stop_terminal(), "");
    }

    #[test]
    fn stale_predecessor_version_and_cancel_after_publish_behavior() {
        let carry_dim = 4usize;
        let policy = VerifyPolicy {
            eog_tokens: &[EOG],
            stop_tokens: &[STOP_TOK],
            token_bytes: &simple_tok_bytes,
            grammar_allows: None,
        };
        let mut s = ShiftedOwnKvState::new(carry_dim, 16, &[], vec![]).unwrap();
        s.record_prefill_chunk(&[1], 1, &[carry_for(1, carry_dim)])
            .unwrap();
        s.commit_first_prediction(100, &policy).unwrap();

        let round = s.begin_verify_round(vec![]).unwrap();
        let stale_copy = round.clone();
        let rec = s
            .verify_and_publish_round(
                round,
                &VerifyBatchInput {
                    target_predictions: &[200],
                    target_carries: &[carry_for(2, carry_dim)],
                },
                &policy,
                false,
            )
            .unwrap();
        assert!(rec.published);
        assert_eq!(s.consumed_rows(), 2);
        assert_eq!(s.committed_history_len(), 3);

        // Stale round handle from prior version MUST be refused!
        assert!(matches!(
            s.verify_and_publish_round(
                stale_copy,
                &VerifyBatchInput {
                    target_predictions: &[200],
                    target_carries: &[carry_for(2, carry_dim)],
                },
                &policy,
                false,
            ),
            Err(SpeculativeError::StalePredecessorVersion { .. })
        ));
    }

    #[test]
    fn grammar_forces_lockstep_and_rejects_illegal_target_prediction() {
        let carry_dim = 4usize;
        let mut s = ShiftedOwnKvState::new(carry_dim, 16, &[], vec![]).unwrap();
        s.record_prefill_chunk(&[1], 1, &[carry_for(1, carry_dim)])
            .unwrap();
        let policy_open = VerifyPolicy {
            eog_tokens: &[EOG],
            stop_tokens: &[STOP_TOK],
            token_bytes: &simple_tok_bytes,
            grammar_allows: None,
        };
        s.commit_first_prediction(100, &policy_open).unwrap();

        // Even with DraftPolicy::Auto, active grammar forces lockstep (0 proposals).
        let props = s.choose_proposals(
            DraftPolicy::Auto {
                max_draft_tokens: 4,
            },
            &DiagnosticDraftOverride::None,
            true,
            |_| vec![101, 102],
        );
        assert!(props.is_empty());

        // Grammar oracle rejecting token 999 prevents publication.
        let round = s.begin_verify_round(vec![]).unwrap();
        let allow_only_200 = |_prefix: &[u32], tok: u32| tok == 200;
        let policy_grammar = VerifyPolicy {
            eog_tokens: &[EOG],
            stop_tokens: &[STOP_TOK],
            token_bytes: &simple_tok_bytes,
            grammar_allows: Some(&allow_only_200),
        };
        assert!(matches!(
            s.verify_and_publish_round(
                round.clone(),
                &VerifyBatchInput {
                    target_predictions: &[999],
                    target_carries: &[carry_for(2, carry_dim)],
                },
                &policy_grammar,
                false,
            ),
            Err(SpeculativeError::GrammarRejected { row: 0, token: 999 })
        ));
        // Aborting leaves exact pre-round state intact.
        let abort = s.abort_round(round).unwrap();
        assert!(abort.cancelled);
        assert_eq!(s.consumed_rows(), 1);
        assert_eq!(s.committed_history_len(), 2);
    }
}
