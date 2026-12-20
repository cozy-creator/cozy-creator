//! Exact `cr-417` atomic rollback decode state machine (`DecodeStateMachine`, `ChatSessionState`)
//! addressing all `9abaac008` Q3 P0/P1 invariants:
//!
//! 1. **GDN & conv deferred-commit replay (`GdnRecurrentSnapshot`):** maintains `Committed{pos_c,
//!    S@pos_r, pending[<=k+1], n_keep}` with `pos_c = pos_r + n_keep`, widened conv history
//!    (`d_conv - 1 + k + 1`), single-use pending rollback, and explicit `Flush` before snapshot,
//!    eviction, or handoff.
//! 2. **Full qwen4exp atomic state:** KV cache, QSA indexer key cache + pooled keys + `stale_pos`,
//!    GDN state + pending inputs, DeltaNet conv history, separate dilated PLE conv history, PLE
//!    token window (with deterministic `u64` multiply-xor n-gram hash + EOS reset), MTP block KV
//!    + MTP indexer + carry row `pending_h`, grammar state, and penalty histogram.
//! 3. **Explicit commit protocol & step mode (`DecodeStepMode`):** distinguishes
//!    `SingleStepOverlap`, `HostSyncMtp`, and `DeviceCommitMtp`, refusing grammar lookahead under
//!    speculative overlap and handling host-owned `Overrun` (stop string / cancel) without
//!    publishing corrupt answer-end prefix snapshots.
//! 4. **Constrained decoding with MTP (`GrammarState`):** computes per-draft masks via tentative
//!    consumption and rollback, NEVER tentatively consumes EOS (preventing `llguidance` `scan_eos`
//!    rollback off-by-one), supports `ff_tokens`, and counts only committed non-EOS completion tokens.
//! 5. **Canonical sampling under speculation (`sample_canonical`):** canonical order
//!    (logits -> grammar mask -> penalties -> temperature -> top-k/top-p -> Gumbel-max keyed by
//!    `(seed, abs_pos)`), committing penalty histograms on accepted tokens only.
//! 6. **Prefix snapshots (`capture_prefix_snapshot` / `restore_prefix_snapshot`):** strictly
//!    refuses to snapshot from draft/uncommitted or overrun positions, flushes recurrent state
//!    first, and includes the full MTP + QSA + PLE + GDN + KV state atomically.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::PleConfig;
use crate::gdn::{PendingGdnToken, gdn_step_single_token};

/// Typed errors returned by [`DecodeStateMachine`] and [`ChatSessionState`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StateMachineError {
    #[error("constrained grammar decoding requires DecodeStepMode::HostSyncMtp (forbidden under speculative overlap {mode:?})")]
    GrammarRequiresHostSync { mode: DecodeStepMode },
    #[error("cannot start a new draft transaction while another transaction is active")]
    ActiveDraftTransaction,
    #[error("no active draft transaction to verify, commit, or roll back")]
    NoActiveDraftTransaction,
    #[error("cannot capture prefix snapshot from uncommitted draft position (phase={phase})")]
    CannotSnapshotUncommitted { phase: &'static str },
    #[error("cannot capture answer-end prefix snapshot from overrun sequence (host_pos={host_pos}, device_pos={device_pos})")]
    CannotSnapshotOverrun { host_pos: usize, device_pos: usize },
    #[error("cannot flush recurrent state while a draft transaction is active")]
    CannotFlushWhileDrafting,
    #[error("draft length {got} exceeds configured max_draft_tokens {max}")]
    DraftLengthExceedsMax { got: usize, max: usize },
    #[error("accepted_count {accepted} exceeds active draft length {draft_len}")]
    InvalidAcceptedCount { accepted: usize, draft_len: usize },
    #[error("KV/indexer capacity exceeded: required {required}, capacity {capacity}")]
    CapacityExceeded { required: usize, capacity: usize },
    #[error("verify batch width {got} does not match expected width {expected}")]
    VerifyBatchWidthMismatch { got: usize, expected: usize },
    #[error("pending rollback is single-use and was already consumed for this ubatch")]
    RollbackAlreadyUsed,
    #[error("grammar matcher failed: {0}")]
    Grammar(String),
    #[error("grammar matcher cancelled")]
    GrammarCancelled,
    #[error("grammar matcher rejected token {token}: {reason}")]
    GrammarRejected { token: u32, reason: String },
    #[error("cannot decode further: sequence is in Overrun state (host_pos={host_pos})")]
    SequenceOverrun { host_pos: usize },
    #[error("invalid state dimension: {0}")]
    InvalidDimensions(String),
}

pub type StateResult<T> = std::result::Result<T, StateMachineError>;

/// Execution & synchronization mode governing overlap vs speculative verification (`cr-417`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecodeStepMode {
    /// Unconstrained single-step ping-pong overlap (`draft_len = 0`).
    SingleStepOverlap,
    /// Host-synchronous speculative MTP verification (required when constrained grammar decoding
    /// is active so per-draft masks are built from committed state without speculative overlap).
    HostSyncMtp { draft_len: usize },
    /// Device-committed speculative MTP verification (device clamps `n_acc` against match length,
    /// EOG/stop token, remaining budget, and mapped capacity; forbids active grammar overlap).
    DeviceCommitMtp { draft_len: usize },
}

impl DecodeStepMode {
    /// Configured maximum draft tokens `k` for this step mode.
    pub const fn draft_len(self) -> usize {
        match self {
            Self::SingleStepOverlap => 0,
            Self::HostSyncMtp { draft_len } | Self::DeviceCommitMtp { draft_len } => draft_len,
        }
    }

    /// Required pre-mapped KV/indexer headroom ahead of `pos_c` before launching a step
    /// (`q3-state-machines.md` Finding 3: `2*(k+1)` under device overlap, `k+1` under host sync).
    pub const fn required_headroom(self) -> usize {
        let w = self.draft_len() + 1;
        match self {
            Self::DeviceCommitMtp { .. } => 2 * w,
            Self::SingleStepOverlap | Self::HostSyncMtp { .. } => w,
        }
    }
}

/// Deterministic `u64` multiply-xor n-gram hash for Qwen4Exp Per-Layer Embeddings (PLE)
/// matching `qwen4exp.cpp:1403-1442` (`q3-state-machines.md` Finding 6).
///
/// - Reads trailing `ngram_size` tokens ending at the current token (`window.last()`).
/// - Resets the n-gram window at the most recent `eos_token_id` (any predecessor at or before EOS
///   contributes `0`).
/// - Substitutes `image_token_id` with `eos_token_id` when specified.
pub fn ple_ngram_hash(
    window: &[u32],
    ngram_size: usize,
    head: usize,
    table_rows: usize,
    eos_token_id: u32,
    image_token_id: Option<u32>,
) -> usize {
    const MIX_PRIMES: [u64; 8] = [
        0x9E37_79B9_7F4A_7C15,
        0xBF58_476D_1CE4_E5B9,
        0x94D0_49BB_1331_11EB,
        0xD6E8_FEB8_6659_FD93,
        0xA076_1D64_78BD_642F,
        0xE703_7ED1_A0B4_28DB,
        0x8EBC_6AF0_9C88_C6E3,
        0x5899_65CC_7537_4CC3,
    ];
    if table_rows == 0 || window.is_empty() || ngram_size == 0 {
        return 0;
    }
    let n = ngram_size.min(window.len());
    let mut mixed: u64 = (head as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    for lag in 0..n {
        let raw_tok = window[window.len() - 1 - lag];
        // EOS resets the n-gram window for all older positions.
        if lag > 0 && raw_tok == eos_token_id {
            break;
        }
        let eff_tok = if Some(raw_tok) == image_token_id {
            eos_token_id
        } else {
            raw_tok
        };
        let mult = MIX_PRIMES[(lag + head) % MIX_PRIMES.len()];
        mixed ^= u64::from(eff_tok).wrapping_add(1).wrapping_mul(mult);
        mixed = mixed.rotate_left(13);
    }
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    mixed ^= mixed >> 33;
    (mixed as usize) % table_rows
}

/// Exact 64-bit prime-multiplier PLE n-gram hash matching `llama.cpp b13235`
/// (`qwen4exp.cpp:1465-1492`) verbatim.
///
/// - `ctx[0] = window.last()` (an EOS at `ctx[0]` does NOT cut its own predecessor context).
/// - For `s in 1..ngram_size`: missing predecessors (`s >= window.len()`) or `eos_token_id` set
///   `cut = true`; once cut, `ctx[s]` and all older slots read as `eos_token_id`.
/// - For each n-gram length `n in 2..=ngram_size`:
///   `mixed = XOR_{j=0..n} (ctx[j] as u64).wrapping_mul(layer_multipliers[j])`
///   and for `g in 0..heads_per_ngram`:
///   `row[h_i] = (mixed % head_vocab_sizes[h_i]) + head_offsets[h_i]`.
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

/// Per-layer Gated DeltaNet recurrent + conv1d state with `cr-417` deferred-commit replay.
///
/// Invariant: `pos_c == pos_r + n_keep` at every committed boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnRecurrentSnapshot {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_channels: usize,
    pub conv_kernel_size: usize,
    pub max_draft_tokens: usize,
    /// Committed position at which `state_s` and `conv_history` base window are materialized.
    pub pos_r: usize,
    /// Committed recurrent state matrix `[num_v_heads, key_head_dim, value_head_dim]` at `pos_r`.
    pub state_s: Vec<f32>,
    /// Committed conv history ring window `[conv_channels, conv_kernel_size - 1]` at `pos_r`.
    pub conv_history: Vec<f32>,
    /// Pending post-prologue GDN inputs (`len <= max_draft_tokens + 1`).
    pub pending_gdn: Vec<PendingGdnToken>,
    /// Pending pre-conv input columns (`len <= max_draft_tokens + 1`, each `len == conv_channels`),
    /// forming the widened `d_conv - 1 + k + 1` conv replay window.
    pub pending_conv_cols: Vec<Vec<f32>>,
    /// Number of pending tokens currently committed (`0 <= n_keep <= pending_gdn.len()`).
    pub n_keep: usize,
    /// Single-use guard preventing double rollback of the same ubatch.
    pub pending_rollback_used: bool,
}

impl GdnRecurrentSnapshot {
    /// Allocate a zero-initialized GDN + conv replay state for one linear-attention layer.
    pub fn new(
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        conv_kernel_size: usize,
        max_draft_tokens: usize,
    ) -> Self {
        let conv_channels = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim;
        let state_len = num_v_heads * key_head_dim * value_head_dim;
        let hist_w = conv_kernel_size.saturating_sub(1);
        Self {
            num_k_heads,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            conv_channels,
            conv_kernel_size,
            max_draft_tokens,
            pos_r: 0,
            state_s: vec![0.0_f32; state_len],
            conv_history: vec![0.0_f32; conv_channels * hist_w],
            pending_gdn: Vec::new(),
            pending_conv_cols: Vec::new(),
            n_keep: 0,
            pending_rollback_used: false,
        }
    }

    /// Logical committed position `pos_r + n_keep`.
    #[inline]
    pub const fn logical_pos(&self) -> usize {
        self.pos_r + self.n_keep
    }

    /// Replay `n_keep` pending tokens into `state_s` and shift `conv_history` forward so
    /// `pos_r == pos_c` and `n_keep == 0`.
    pub fn flush(&mut self) {
        if self.n_keep == 0 {
            self.pending_gdn.clear();
            self.pending_conv_cols.clear();
            self.pending_rollback_used = false;
            return;
        }
        let hist_w = self.conv_kernel_size.saturating_sub(1);
        for i in 0..self.n_keep {
            let tok = &self.pending_gdn[i];
            let _ = gdn_step_single_token(
                &mut self.state_s,
                None,
                &tok.k,
                &tok.v,
                &tok.g,
                &tok.beta,
                self.num_k_heads,
                self.num_v_heads,
                self.key_head_dim,
                self.value_head_dim,
            );
            if hist_w > 0 && let Some(col) = self.pending_conv_cols.get(i) {
                for (c, &val) in col.iter().enumerate().take(self.conv_channels) {
                    let h = &mut self.conv_history[c * hist_w..(c + 1) * hist_w];
                    h.copy_within(1..hist_w, 0);
                    h[hist_w - 1] = val;
                }
            }
        }
        self.pos_r += self.n_keep;
        self.n_keep = 0;
        self.pending_gdn.clear();
        self.pending_conv_cols.clear();
        self.pending_rollback_used = false;
    }

    /// Commit a single undrafted token directly (width 1 -> `n_keep = 0`, `pos_r += 1`).
    pub fn commit_single_direct(&mut self, token: &PendingGdnToken, conv_col: &[f32]) {
        self.flush();
        let _ = gdn_step_single_token(
            &mut self.state_s,
            None,
            &token.k,
            &token.v,
            &token.g,
            &token.beta,
            self.num_k_heads,
            self.num_v_heads,
            self.key_head_dim,
            self.value_head_dim,
        );
        let hist_w = self.conv_kernel_size.saturating_sub(1);
        if hist_w > 0 {
            for (c, &val) in conv_col.iter().enumerate().take(self.conv_channels) {
                let h = &mut self.conv_history[c * hist_w..(c + 1) * hist_w];
                h.copy_within(1..hist_w, 0);
                h[hist_w - 1] = val;
            }
        }
        self.pos_r += 1;
    }

    /// Retain ONLY `n_commit` accepted pending entries from a staged verify batch.
    pub fn commit_pending_slice(
        &mut self,
        staged_gdn: Vec<PendingGdnToken>,
        staged_conv: Vec<Vec<f32>>,
        n_commit: usize,
    ) {
        debug_assert_eq!(self.n_keep, 0, "must flush before staging verify batch");
        self.pending_gdn = staged_gdn.into_iter().take(n_commit).collect();
        self.pending_conv_cols = staged_conv.into_iter().take(n_commit).collect();
        self.n_keep = n_commit;
        self.pending_rollback_used = false;
    }
}

/// QSA lightning indexer key cache & pooled keys with `stale_pos` invalidation (`cr-417` P0).
///
/// Pool `i` aggregates indexer key cells `[i * pool_size .. (i + 1) * pool_size)`. Any rollback or
/// sequence edit sets `stale_pos = min(stale_pos, first_rejected_pos)` so pooled keys built from
/// rejected drafts are invalidated and recomputed strictly from committed keys.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerState {
    pub num_layers: usize,
    pub indexer_dim: usize,
    pub pool_size: usize,
    /// Per-layer indexer key cache `[layer][pos][indexer_dim]`.
    pub key_cache: Vec<Vec<Vec<f32>>>,
    /// Per-layer complete pooled keys `[layer][pool_idx][indexer_dim]`.
    pub pooled_keys: Vec<Vec<Vec<f32>>>,
    /// Earliest position whose pooled keys may be stale.
    pub stale_pos: usize,
    pub(crate) device_len: Option<usize>,
}

impl QsaIndexerState {
    pub fn new(num_layers: usize, indexer_dim: usize, pool_size: usize) -> Self {
        Self {
            num_layers,
            indexer_dim,
            pool_size: pool_size.max(1),
            key_cache: vec![Vec::new(); num_layers],
            pooled_keys: vec![Vec::new(); num_layers],
            stale_pos: 0,
            device_len: None,
        }
    }

    /// Current cached sequence length (`0` when `num_layers == 0`).
    pub fn seq_len(&self) -> usize {
        self.device_len.unwrap_or_else(|| self.key_cache.first().map_or(0, Vec::len))
    }

    /// Append one position's indexer keys across all QSA layers and update any completed pool.
    pub fn append_position(&mut self, per_layer_keys: &[Vec<f32>]) -> StateResult<()> {
        if self.device_len.is_some() {
            return Err(StateMachineError::InvalidDimensions("cannot append CPU keys to a device index".into()));
        }
        if per_layer_keys.len() != self.num_layers {
            return Err(StateMachineError::InvalidDimensions(format!(
                "QsaIndexerState expected {} layers, got {}",
                self.num_layers,
                per_layer_keys.len()
            )));
        }
        for (l, k) in per_layer_keys.iter().enumerate() {
            if k.len() != self.indexer_dim {
                return Err(StateMachineError::InvalidDimensions(format!(
                    "QsaIndexerState layer {l} key dim {} != {}",
                    k.len(),
                    self.indexer_dim
                )));
            }
            self.key_cache[l].push(k.clone());
        }
        self.recompute_stale_pools();
        Ok(())
    }

    /// Advance the logical sequence length by 1 when indexer keys live exclusively on GPU.
    pub fn advance_device_position(&mut self) {
        if self.num_layers != 0 {
            let len = self.seq_len() + 1;
            self.device_len = Some(len);
            self.stale_pos = len;
        }
    }

    /// Truncate indexer keys to `new_len` and mark `stale_pos = min(stale_pos, new_len)`,
    /// immediately dropping any pooled key at or after the rejected boundary (`q3-state-machines.md` §2).
    pub fn truncate_and_mark_stale(&mut self, new_len: usize) {
        if let Some(len) = &mut self.device_len {
            *len = (*len).min(new_len);
            self.stale_pos = *len;
            return;
        }
        self.stale_pos = self.stale_pos.min(new_len);
        let valid_pools = self.stale_pos / self.pool_size;
        for l in 0..self.num_layers {
            self.key_cache[l].truncate(new_len);
            self.pooled_keys[l].truncate(valid_pools);
        }
    }

    /// Recompute all complete pools from `stale_pos / pool_size` up to `seq_len() / pool_size`.
    pub fn recompute_stale_pools(&mut self) {
        if self.device_len.is_some() { return; }
        let len = self.seq_len();
        let total_complete_pools = len / self.pool_size;
        let start_pool = self.stale_pos / self.pool_size;
        let inv = 1.0_f32 / (self.pool_size as f32);

        for l in 0..self.num_layers {
            self.pooled_keys[l].truncate(start_pool);
            for p in start_pool..total_complete_pools {
                let mut acc = vec![0.0_f32; self.indexer_dim];
                let base = p * self.pool_size;
                for pos in base..base + self.pool_size {
                    let k = &self.key_cache[l][pos];
                    for d in 0..self.indexer_dim.min(k.len()) {
                        acc[d] += k[d] * inv;
                    }
                }
                self.pooled_keys[l].push(acc);
            }
        }
        self.stale_pos = len;
    }
}

/// Separate dilated causal Conv1d history for Qwen4Exp Per-Layer Embeddings (`cr-417` P0).
///
/// History length is `(conv_kernel_size - 1) * ngram_size` per channel, with deferred-commit
/// pending replay columns identical in discipline to [`GdnRecurrentSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct PleConvHistory {
    pub channels: usize,
    pub conv_kernel_size: usize,
    pub ngram_size: usize,
    pub pos_r: usize,
    /// Base committed history `[channels, (conv_kernel_size - 1) * ngram_size]` at `pos_r`.
    pub history: Vec<f32>,
    /// Pending PLE input columns (`len <= k_max + 1`).
    pub pending_cols: Vec<Vec<f32>>,
    pub n_keep: usize,
}

impl PleConvHistory {
    pub fn new(channels: usize, conv_kernel_size: usize, ngram_size: usize) -> Self {
        let hist_w = conv_kernel_size.saturating_sub(1) * ngram_size.max(1);
        Self {
            channels,
            conv_kernel_size,
            ngram_size: ngram_size.max(1),
            pos_r: 0,
            history: vec![0.0_f32; channels * hist_w],
            pending_cols: Vec::new(),
            n_keep: 0,
        }
    }

    #[inline]
    pub const fn history_width(&self) -> usize {
        self.conv_kernel_size.saturating_sub(1) * self.ngram_size
    }

    #[inline]
    pub const fn logical_pos(&self) -> usize {
        self.pos_r + self.n_keep
    }

    pub fn flush(&mut self) {
        if self.n_keep == 0 {
            self.pending_cols.clear();
            return;
        }
        let hist_w = self.history_width();
        for i in 0..self.n_keep {
            if hist_w > 0
                && let Some(col) = self.pending_cols.get(i)
            {
                for (c, &val) in col.iter().enumerate().take(self.channels) {
                    let h = &mut self.history[c * hist_w..(c + 1) * hist_w];
                    h.copy_within(1..hist_w, 0);
                    h[hist_w - 1] = val;
                }
            }
        }
        self.pos_r += self.n_keep;
        self.n_keep = 0;
        self.pending_cols.clear();
    }

    pub fn commit_single_direct(&mut self, col: &[f32]) {
        self.flush();
        let hist_w = self.history_width();
        if hist_w > 0 {
            for (c, &val) in col.iter().enumerate().take(self.channels) {
                let h = &mut self.history[c * hist_w..(c + 1) * hist_w];
                h.copy_within(1..hist_w, 0);
                h[hist_w - 1] = val;
            }
        }
        self.pos_r += 1;
    }

    pub fn commit_pending_slice(&mut self, staged: Vec<Vec<f32>>, n_commit: usize) {
        debug_assert_eq!(self.n_keep, 0, "must flush PLE conv before staging verify");
        self.pending_cols = staged.into_iter().take(n_commit).collect();
        self.n_keep = n_commit;
    }
}

/// Token window feeding Qwen4Exp's n-gram PLE hash (`cr-417` P0 / Finding 6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleTokenWindow {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub num_heads: usize,
    pub table_rows: usize,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
    /// Exact 64-bit prime multipliers from `qwen4exp.ple.layer_multipliers` (empty -> legacy fallback).
    pub layer_multipliers: Vec<u64>,
    /// Exact per-head table row offsets from `qwen4exp.ple.head_offsets`.
    pub head_offsets: Vec<u64>,
    /// Exact per-head vocab modulo sizes from `qwen4exp.ple.head_vocab_sizes`.
    pub head_vocab_sizes: Vec<u64>,
    /// Committed token history (exact rollback & prefix-cache rebuild).
    pub committed_tokens: Vec<u32>,
}

impl PleTokenWindow {
    pub fn new(
        ngram_size: usize,
        num_heads: usize,
        table_rows: usize,
        eos_token_id: u32,
        image_token_id: Option<u32>,
    ) -> Self {
        let ng = ngram_size.max(1);
        let nh = num_heads.max(1);
        Self {
            ngram_size: ng,
            heads_per_ngram: (nh / ng.saturating_sub(1).max(1)).max(1),
            num_heads: nh,
            table_rows: table_rows.max(1),
            eos_token_id,
            image_token_id,
            layer_multipliers: Vec::new(),
            head_offsets: Vec::new(),
            head_vocab_sizes: Vec::new(),
            committed_tokens: Vec::new(),
        }
    }

    /// Construct a [`PleTokenWindow`] carrying exact 64-bit prime-multiplier parameters from [`PleConfig`].
    pub fn from_ple_config(ple: &PleConfig) -> Self {
        let mut w = Self::new(
            ple.ngram_size,
            ple.num_heads,
            ple.table_rows,
            ple.eos_token_id,
            ple.image_token_id,
        );
        w.apply_ple_config(ple);
        w
    }

    /// Populate exact 64-bit prime-multiplier parameters from [`PleConfig`].
    pub fn apply_ple_config(&mut self, ple: &PleConfig) {
        self.ngram_size = ple.ngram_size.max(1);
        self.heads_per_ngram = ple.heads_per_ngram.max(1);
        self.num_heads = ple.num_heads.max(1);
        self.table_rows = ple.table_rows.max(1);
        self.eos_token_id = ple.eos_token_id;
        self.image_token_id = ple.image_token_id;
        self.layer_multipliers = ple.layer_multipliers.clone();
        self.head_offsets = ple.head_offsets.iter().map(|&x| u64::from(x)).collect();
        self.head_vocab_sizes = ple.head_vocab_sizes.iter().map(|&x| u64::from(x)).collect();
    }

    /// Returns `true` when exact 64-bit prime-multiplier parameters are configured.
    pub fn has_exact_u64_params(&self) -> bool {
        self.ngram_size >= 2
            && self.heads_per_ngram > 0
            && (self.ngram_size - 1) * self.heads_per_ngram == self.num_heads
            && self.layer_multipliers.len() >= self.ngram_size
            && self.head_offsets.len() == self.num_heads
            && self.head_vocab_sizes.len() == self.num_heads
    }

    /// Compute per-head PLE table row indices for `candidate_tokens` appended hypothetically after
    /// `committed_tokens` WITHOUT mutating the committed window!
    pub fn hash_candidates(&self, candidate_tokens: &[u32]) -> Vec<Vec<usize>> {
        let tail_keep = self.ngram_size.saturating_sub(1);
        let tail_start = self.committed_tokens.len().saturating_sub(tail_keep);
        let mut scratch = self.committed_tokens[tail_start..].to_vec();
        let use_exact = self.has_exact_u64_params();
        let mut out = Vec::with_capacity(candidate_tokens.len());
        for &tok in candidate_tokens {
            scratch.push(tok);
            let rows = if use_exact {
                ple_ngram_hash_exact_u64(
                    &scratch,
                    self.ngram_size,
                    self.heads_per_ngram,
                    self.eos_token_id,
                    &self.layer_multipliers,
                    &self.head_offsets,
                    &self.head_vocab_sizes,
                )
            } else {
                (0..self.num_heads)
                    .map(|h| {
                        ple_ngram_hash(
                            &scratch,
                            self.ngram_size,
                            h,
                            self.table_rows,
                            self.eos_token_id,
                            self.image_token_id,
                        )
                    })
                    .collect()
            };
            out.push(rows);
        }
        out
    }

    /// Hash a bonus row after accepted drafts, without publishing tentative tokens.
    pub(crate) fn hash_after(&self, prefix: &[u32], tokens: &[u32]) -> Vec<Vec<usize>> {
        if prefix.is_empty() {
            return self.hash_candidates(tokens);
        }
        self.hash_candidates(&[prefix, tokens].concat()).split_off(prefix.len())
    }

    pub fn push_committed(&mut self, token: u32) {
        self.committed_tokens.push(token);
    }

    pub fn truncate(&mut self, len: usize) {
        self.committed_tokens.truncate(len);
    }
}

/// MTP block state: its own KV cache, its own QSA indexer, and carry hidden-state row `pending_h`
/// (`q3-state-machines.md` Finding 2 & Finding 7).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpBlockState {
    pub head_identity: String,
    pub kv_dim: usize,
    pub hidden_dim: usize,
    pub mtp_kv_len: usize,
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    pub mtp_indexer: QsaIndexerState,
    /// MTP carry row `pending_h` (`hc * n_embd` floats) carried across steps and snapshots.
    pub pending_h: Vec<f32>,
}

impl MtpBlockState {
    pub fn new(
        head_identity: impl Into<String>,
        kv_dim: usize,
        hidden_dim: usize,
        indexer_dim: usize,
        pool_size: usize,
    ) -> Self {
        Self {
            head_identity: head_identity.into(),
            kv_dim,
            hidden_dim,
            mtp_kv_len: 0,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            mtp_indexer: QsaIndexerState::new(1, indexer_dim, pool_size),
            pending_h: vec![0.0_f32; hidden_dim],
        }
    }

    pub fn append_token(
        &mut self,
        k: Vec<f32>,
        v: Vec<f32>,
        indexer_k: Vec<f32>,
        next_pending_h: Vec<f32>,
    ) -> StateResult<()> {
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err(StateMachineError::InvalidDimensions(format!(
                "MtpBlockState kv dim mismatch: got ({}, {}), expected {}",
                k.len(),
                v.len(),
                self.kv_dim
            )));
        }
        if next_pending_h.len() != self.hidden_dim {
            return Err(StateMachineError::InvalidDimensions(format!(
                "MtpBlockState pending_h len {} != {}",
                next_pending_h.len(),
                self.hidden_dim
            )));
        }
        self.k_cache.push(k);
        self.v_cache.push(v);
        self.mtp_indexer.append_position(&[indexer_k])?;
        self.mtp_kv_len += 1;
        self.pending_h = next_pending_h;
        Ok(())
    }

    pub fn truncate_to(&mut self, new_len: usize, restored_pending_h: Vec<f32>) {
        self.k_cache.truncate(new_len);
        self.v_cache.truncate(new_len);
        self.mtp_indexer.truncate_and_mark_stale(new_len);
        self.mtp_kv_len = new_len;
        self.pending_h = restored_pending_h;
    }
}

/// Dense allowed-token mask over `0..vocab_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    pub allowed: Vec<bool>,
}

impl TokenMask {
    pub fn allow_all(vocab_size: usize) -> Self {
        Self {
            allowed: vec![true; vocab_size],
        }
    }

    pub fn singleton(vocab_size: usize, token: u32) -> Self {
        let mut allowed = vec![false; vocab_size];
        if (token as usize) < vocab_size {
            allowed[token as usize] = true;
        }
        Self { allowed }
    }

    #[inline]
    pub fn is_allowed(&self, token: u32) -> bool {
        self.allowed.get(token as usize).copied().unwrap_or(false)
    }
}

mod grammar;
pub use grammar::GrammarState;

/// Presence/frequency penalty histogram committing accepted tokens ONLY (`q3-state-machines.md` §5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PenaltyHistogram {
    counts: BTreeMap<u32, u32>,
}

impl PenaltyHistogram {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_committed(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
    }

    pub fn count_with_draft_prefix(&self, token: u32, earlier_drafts: &[u32]) -> u32 {
        let base = self.counts.get(&token).copied().unwrap_or(0);
        let extra = earlier_drafts.iter().filter(|&&t| t == token).count() as u32;
        base + extra
    }

    pub fn counts(&self) -> &BTreeMap<u32, u32> {
        &self.counts
    }
}

/// Canonical sampling parameters (`q3-state-machines.md` Finding 5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl SamplingParams {
    /// Deterministic greedy decoding parameters (`temperature = 0.0`, no penalties).
    #[inline]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }

    /// True iff sampling reduces to pure unconstrained greedy argmax (`temperature <= 0` and
    /// zero repetition penalties, regardless of `seed` / `top_k` / `top_p`).
    #[inline]
    pub const fn is_unconstrained_greedy(self) -> bool {
        self.temperature <= 0.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// Canonical single-position sampler (`q3-state-machines.md` Finding 5):
/// 1. Raw logits
/// 2. Grammar mask
/// 3. Presence & frequency penalties (committed histogram + `earlier_drafts` in the same verify)
/// 4. Temperature
/// 5. Top-k / top-p truncation
/// 6. Gumbel-max keyed strictly by `(seed, abs_pos)` so sample-and-match produces identical tokens
///    whether speculative drafting is enabled or disabled!
pub fn sample_canonical(
    logits: &[f32],
    mask: Option<&TokenMask>,
    penalties: &PenaltyHistogram,
    earlier_drafts: &[u32],
    params: SamplingParams,
    abs_pos: usize,
) -> u32 {
    let vocab = logits.len();
    if vocab == 0 {
        return 0;
    }

    // Verification samples the complete vocabulary once per candidate. With
    // no penalties or grammar, avoid building and sorting a duplicate logit array.
    if params.temperature <= 0.0 && mask.is_none()
        && params.presence_penalty == 0.0 && params.frequency_penalty == 0.0
    {
        let mut best = 0;
        for i in 1..vocab {
            if logits[i].total_cmp(&logits[best]).is_gt() {
                best = i;
            }
        }
        return best as u32;
    }

    // Steps 1–4: mask -> penalties -> temperature.
    let mut scores: Vec<(u32, f32)> = Vec::with_capacity(vocab);
    for (id, &raw) in logits.iter().enumerate() {
        let tok = id as u32;
        if mask.is_some_and(|m| !m.is_allowed(tok)) {
            continue;
        }
        let mut s = raw;
        let cnt = penalties.count_with_draft_prefix(tok, earlier_drafts);
        if cnt > 0 {
            if params.presence_penalty != 0.0 {
                s -= params.presence_penalty;
            }
            if params.frequency_penalty != 0.0 {
                s -= params.frequency_penalty * (cnt as f32);
            }
        }
        scores.push((tok, s));
    }
    if scores.is_empty() {
        return 0;
    }

    // Greedy path (`temperature <= 0`): deterministic lowest-id tie break.
    if params.temperature <= 0.0 {
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return scores[0].0;
    }

    let inv_t = 1.0_f32 / params.temperature;
    for (_, s) in &mut scores {
        *s *= inv_t;
    }

    // Step 5: sort descending and apply top-k / top-p truncation.
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if params.top_k > 0 && params.top_k < scores.len() {
        scores.truncate(params.top_k);
    }

    let max_s = scores[0].1;
    let mut probs: Vec<f32> = scores.iter().map(|&(_, s)| (s - max_s).exp()).collect();
    let sum_p: f32 = probs.iter().sum();
    if sum_p > 0.0 {
        for p in &mut probs {
            *p /= sum_p;
        }
    }

    if params.top_p < 1.0 && params.top_p > 0.0 {
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        scores.truncate(keep.max(1));
        probs.truncate(keep.max(1));
    }

    // Step 6: Gumbel-max keyed strictly by `(seed, abs_pos, token_id)`.
    let mut best_tok = scores[0].0;
    let mut best_key = f32::NEG_INFINITY;
    for (&(tok, _), &p) in scores.iter().zip(&probs) {
        let u = deterministic_uniform_01(params.seed, abs_pos as u64, u64::from(tok));
        let gumbel = -(-u.ln()).ln();
        let key = p.max(1e-30).ln() + gumbel;
        if key > best_key || (key == best_key && tok < best_tok) {
            best_key = key;
            best_tok = tok;
        }
    }
    best_tok
}

fn deterministic_uniform_01(seed: u64, pos: u64, tok: u64) -> f32 {
    let mut z = seed
        .wrapping_add(pos.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(tok.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map into `(0, 1)` open interval so `ln(u)` is always finite.
    let mantissa = (z >> 40) as u32; // 24-bit uniform
    ((mantissa as f32) + 0.5_f32) / 16_777_216.0_f32
}

/// Complete identity key for chat prefix cache entries (`cr-417` / `cr-418`).
///
/// Structurally separate from [`crate::TePrefixKey`] and captures model, adapter, tokenizer,
/// vision projector, MTP head, positions, media, format, project scope, and exact token prefix.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct ChatPrefixKey {
    pub model_id: String,
    pub adapter_id: Option<String>,
    pub tokenizer_id: String,
    pub vision_projector_id: Option<String>,
    pub mtp_head_identity: String,
    pub positions_fingerprint: u64,
    pub media_fingerprint: u64,
    pub format_tag: String,
    pub project_scope: String,
    pub token_prefix: Vec<u32>,
}

/// Dense attention KV cache state across all full/QSA layers.
#[derive(Debug, Clone, PartialEq)]
pub struct KvCacheState {
    pub num_layers: usize,
    pub kv_dim: usize,
    pub kv_seq_len: usize,
    pub k_cache: Vec<Vec<Vec<f32>>>,
    pub v_cache: Vec<Vec<Vec<f32>>>,
}

impl KvCacheState {
    pub fn new(num_layers: usize, kv_dim: usize) -> Self {
        Self {
            num_layers,
            kv_dim,
            kv_seq_len: 0,
            k_cache: vec![Vec::new(); num_layers],
            v_cache: vec![Vec::new(); num_layers],
        }
    }

    pub fn append_position(&mut self, ks: &[Vec<f32>], vs: &[Vec<f32>]) -> StateResult<()> {
        if ks.len() != self.num_layers || vs.len() != self.num_layers {
            return Err(StateMachineError::InvalidDimensions(format!(
                "KvCacheState expected {} layers, got ({}, {})",
                self.num_layers,
                ks.len(),
                vs.len()
            )));
        }
        for l in 0..self.num_layers {
            self.k_cache[l].push(ks[l].clone());
            self.v_cache[l].push(vs[l].clone());
        }
        self.kv_seq_len += 1;
        Ok(())
    }

    pub fn truncate(&mut self, new_len: usize) {
        for l in 0..self.num_layers {
            self.k_cache[l].truncate(new_len);
            self.v_cache[l].truncate(new_len);
        }
        self.kv_seq_len = new_len;
    }
}

/// Candidate per-position state outputs produced by a single verify forward pass (`width = k + 1`).
#[derive(Debug, Clone)]
pub struct VerifyTokenOutputs {
    /// Full/QSA attention K/V per attention layer (`[num_kv_layers][kv_dim]`).
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    /// Per-GDN-layer post-prologue GDN token and pre-conv column (`[num_gdn_layers]`).
    pub gdn_tokens: Vec<PendingGdnToken>,
    pub gdn_conv_cols: Vec<Vec<f32>>,
    /// Per-QSA-layer indexer key (`[num_qsa_layers][indexer_dim]`).
    pub qsa_indexer_k: Vec<Vec<f32>>,
    /// PLE pre-conv column (`[ple_channels]`).
    pub ple_conv_col: Vec<f32>,
    /// MTP block K, V, indexer key, and next carry hidden state `pending_h`.
    pub mtp_k: Vec<f32>,
    pub mtp_v: Vec<f32>,
    pub mtp_indexer_k: Vec<f32>,
    pub mtp_next_pending_h: Vec<f32>,
}

/// Plan returned by [`DecodeStateMachine::begin_draft`] containing per-draft grammar masks and
/// forced-token (`ff_tokens`) overrides.
#[derive(Debug, Clone)]
pub struct DraftPlan {
    pub base_pos_c: usize,
    pub effective_drafts: Vec<u32>,
    pub masks: Vec<TokenMask>,
    pub used_ff_tokens: bool,
    pub valid_grammar_draft_prefix: usize,
}

/// Verification summary returned by [`DecodeStateMachine::verify_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    pub accepted_draft_count: usize,
    pub pending_commit_tokens: Vec<u32>,
    pub rejected_draft_count: usize,
}

// Grammar matchers are opaque. Only clones of the same frozen matcher can be
// considered identical. A shared cursor length alone does not imply equivalence.
#[derive(Debug, Clone)]
struct FrozenGrammar(std::sync::Arc<GrammarState>);
impl PartialEq for FrozenGrammar {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Debug)]
pub(crate) struct DevicePrefix {
    pub model: u64,
    pub plan: crate::kv_cache::KvCachePlan,
    pub tensors: Vec<strassen::Tensor>,
    pub _reservation: strassen::weights::PinnedHostReservation,
}

impl PartialEq for DevicePrefix {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// Immutable atomic snapshot captured ONLY after `flush_recurrent()` at a committed position.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixSnapshot {
    pub key: ChatPrefixKey,
    pub pos_c: usize,
    pub kv: KvCacheState,
    pub gdn_layers: Vec<GdnRecurrentSnapshot>,
    pub qsa_indexer: QsaIndexerState,
    pub ple_conv: PleConvHistory,
    pub ple_window: PleTokenWindow,
    pub mtp: MtpBlockState,
    pub penalty_histogram: PenaltyHistogram,
    pub committed_tokens: Vec<u32>,
    pub grammar_committed_len: Option<usize>,
    grammar: Option<FrozenGrammar>,
    pub(crate) session_model: Option<u64>,
    pub(crate) device: Option<std::sync::Arc<DevicePrefix>>,
}

#[derive(Debug, Clone)]
struct ActiveDraftTx {
    base_pos_c: usize,
    draft_tokens: Vec<u32>,
    pre_draft_pending_h: Vec<f32>,
    staged_outputs: Option<Vec<VerifyTokenOutputs>>,
    verified_accepted_count: Option<usize>,
    verified_commit_tokens: Option<Vec<u32>>,
}

#[derive(Debug, Clone)]
enum TransactionPhase {
    Committed,
    Drafting(ActiveDraftTx),
    VerifiedPendingCommit(ActiveDraftTx),
    Overrun { host_pos: usize, device_pos: usize },
}

/// Configuration for initializing [`DecodeStateMachine`].
#[derive(Debug, Clone)]
pub struct DecodeStateConfig {
    pub step_mode: DecodeStepMode,
    pub capacity: usize,
    pub num_kv_layers: usize,
    pub kv_dim: usize,
    pub num_gdn_layers: usize,
    pub gdn_num_k_heads: usize,
    pub gdn_num_v_heads: usize,
    pub gdn_key_head_dim: usize,
    pub gdn_value_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub num_qsa_layers: usize,
    pub qsa_indexer_dim: usize,
    pub qsa_pool_size: usize,
    pub ple_channels: usize,
    pub ple_conv_kernel: usize,
    pub ple_ngram_size: usize,
    pub ple_num_heads: usize,
    pub ple_table_rows: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: Option<u32>,
    pub mtp_head_identity: String,
    pub mtp_kv_dim: usize,
    pub mtp_hidden_dim: usize,
    pub mtp_indexer_dim: usize,
    pub mtp_pool_size: usize,
}

/// Atomic speculative-decode state machine covering KV, GDN + conv replay, QSA indexer + pools,
/// PLE conv + token window, MTP KV + indexer + `pending_h`, grammar, penalty histogram, and output
/// stream (`cr-417`).
#[derive(Debug, Clone)]
pub struct DecodeStateMachine {
    pub step_mode: DecodeStepMode,
    pub capacity: usize,
    pub pos_c: usize,
    pub kv: KvCacheState,
    pub gdn_layers: Vec<GdnRecurrentSnapshot>,
    pub qsa_indexer: QsaIndexerState,
    pub ple_conv: PleConvHistory,
    pub ple_window: PleTokenWindow,
    pub mtp: MtpBlockState,
    pub grammar: Option<GrammarState>,
    pub penalty_histogram: PenaltyHistogram,
    pub output_stream: Vec<u32>,
    pub(crate) device_owned: bool,
    phase: TransactionPhase,
}

impl DecodeStateMachine {
    /// Initialize a clean [`DecodeStateMachine`] at `pos_c = 0` in `Committed` phase.
    pub fn new(cfg: DecodeStateConfig, grammar: Option<GrammarState>) -> StateResult<Self> {
        if grammar.is_some() && matches!(cfg.step_mode, DecodeStepMode::DeviceCommitMtp { .. }) {
            return Err(StateMachineError::GrammarRequiresHostSync {
                mode: cfg.step_mode,
            });
        }
        let max_k = cfg.step_mode.draft_len();
        let gdn_layers = (0..cfg.num_gdn_layers)
            .map(|_| {
                GdnRecurrentSnapshot::new(
                    cfg.gdn_num_k_heads,
                    cfg.gdn_num_v_heads,
                    cfg.gdn_key_head_dim,
                    cfg.gdn_value_head_dim,
                    cfg.gdn_conv_kernel,
                    max_k,
                )
            })
            .collect();

        Ok(Self {
            step_mode: cfg.step_mode,
            capacity: cfg.capacity,
            pos_c: 0,
            kv: KvCacheState::new(cfg.num_kv_layers, cfg.kv_dim),
            gdn_layers,
            qsa_indexer: QsaIndexerState::new(
                cfg.num_qsa_layers,
                cfg.qsa_indexer_dim,
                cfg.qsa_pool_size,
            ),
            ple_conv: PleConvHistory::new(
                cfg.ple_channels,
                cfg.ple_conv_kernel,
                cfg.ple_ngram_size,
            ),
            ple_window: PleTokenWindow::new(
                cfg.ple_ngram_size,
                cfg.ple_num_heads,
                cfg.ple_table_rows,
                cfg.ple_eos_token_id,
                cfg.ple_image_token_id,
            ),
            mtp: MtpBlockState::new(
                cfg.mtp_head_identity,
                cfg.mtp_kv_dim,
                cfg.mtp_hidden_dim,
                cfg.mtp_indexer_dim,
                cfg.mtp_pool_size,
            ),
            grammar,
            penalty_histogram: PenaltyHistogram::new(),
            output_stream: Vec::new(),
            device_owned: false,
            phase: TransactionPhase::Committed,
        })
    }

    /// Configure exact 64-bit prime-multiplier PLE hash parameters from a model's [`PleConfig`].
    pub fn set_ple_exact_params(&mut self, ple: &PleConfig) {
        self.ple_window.apply_ple_config(ple);
    }

    /// Returns `true` iff no draft/verify transaction is open and the sequence is not in `Overrun`.
    pub fn is_committed(&self) -> bool {
        matches!(self.phase, TransactionPhase::Committed)
    }

    /// Returns `true` if host-owned overrun (stop string / mid-flight cancel) was recorded.
    pub fn is_overrun(&self) -> bool {
        matches!(self.phase, TransactionPhase::Overrun { .. })
    }

    /// Commit a single undrafted token directly (`width = 1`, `n_keep = 0` throughout).
    pub fn step_undrafted_token(
        &mut self,
        token: u32,
        outputs: VerifyTokenOutputs,
    ) -> StateResult<()> {
        match &self.phase {
            TransactionPhase::Committed => {}
            TransactionPhase::Overrun { host_pos, .. } => {
                return Err(StateMachineError::SequenceOverrun {
                    host_pos: *host_pos,
                });
            }
            TransactionPhase::Drafting(_) | TransactionPhase::VerifiedPendingCommit(_) => {
                return Err(StateMachineError::ActiveDraftTransaction);
            }
        }
        if self.pos_c + 1 > self.capacity {
            return Err(StateMachineError::CapacityExceeded {
                required: self.pos_c + 1,
                capacity: self.capacity,
            });
        }
        self.flush_recurrent()?;

        if let Some(ref mut g) = self.grammar {
            g.commit_tokens(&[token])?;
        }
        self.kv.append_position(&outputs.kv_k, &outputs.kv_v)?;
        for (l, gdn) in self.gdn_layers.iter_mut().enumerate() {
            gdn.commit_single_direct(&outputs.gdn_tokens[l], &outputs.gdn_conv_cols[l]);
        }
        self.qsa_indexer.append_position(&outputs.qsa_indexer_k)?;
        self.ple_conv.commit_single_direct(&outputs.ple_conv_col);
        self.ple_window.push_committed(token);
        self.mtp.append_token(
            outputs.mtp_k,
            outputs.mtp_v,
            outputs.mtp_indexer_k,
            outputs.mtp_next_pending_h,
        )?;
        self.penalty_histogram.record_committed(token);
        self.output_stream.push(token);
        self.pos_c += 1;
        self.assert_invariants();
        Ok(())
    }

    /// O(1) commit of a single undrafted token when KV, GDN, QSA, and PLE recurrent states live
    /// directly on the CUDA device (eliminates host zero-vector allocations and CPU GDN replay!).
    pub fn step_undrafted_device_token(
        &mut self,
        token: u32,
        pending_h: Option<Vec<f32>>,
    ) -> StateResult<()> {
        if let Some(h) = &pending_h
            && h.len() != self.mtp.hidden_dim
            && self.step_mode.draft_len() > 0
        {
            return Err(StateMachineError::InvalidDimensions(format!(
                "draft carry width {} != {}", h.len(), self.mtp.hidden_dim
            )));
        }
        match &self.phase {
            TransactionPhase::Committed => {}
            TransactionPhase::Overrun { host_pos, .. } => {
                return Err(StateMachineError::SequenceOverrun {
                    host_pos: *host_pos,
                });
            }
            TransactionPhase::Drafting(_) | TransactionPhase::VerifiedPendingCommit(_) => {
                return Err(StateMachineError::ActiveDraftTransaction);
            }
        }
        if self.pos_c + 1 > self.capacity {
            return Err(StateMachineError::CapacityExceeded {
                required: self.pos_c + 1,
                capacity: self.capacity,
            });
        }
        self.flush_recurrent()?;

        if let Some(ref mut g) = self.grammar {
            g.commit_tokens(&[token])?;
        }
        self.device_owned = true;
        self.kv.kv_seq_len += 1;
        for gdn in &mut self.gdn_layers {
            gdn.pos_r += 1;
        }
        self.qsa_indexer.advance_device_position();
        self.ple_conv.pos_r += 1;
        self.ple_window.push_committed(token);
        self.mtp.mtp_kv_len += 1;
        self.mtp.mtp_indexer.advance_device_position();
        if let Some(h) = pending_h && h.len() == self.mtp.hidden_dim {
            self.mtp.pending_h = h;
        }
        self.penalty_histogram.record_committed(token);
        self.output_stream.push(token);
        self.pos_c += 1;
        self.assert_invariants();
        Ok(())
    }

    /// Begin a speculative draft/verify transaction for `draft_tokens` (`len <= k`).
    ///
    /// - Enforces that active grammar decoding only runs in [`DecodeStepMode::HostSyncMtp`].
    /// - Flushes any prior `n_keep` replay window so `pos_r == pos_c` before capturing the batch.
    /// - Honors grammar `ff_tokens` (replacing MTP drafts with singleton-mask forced tokens when
    ///   available) and computes tentative per-draft grammar masks with exact rollback.
    pub fn begin_draft(&mut self, draft_tokens: &[u32]) -> StateResult<DraftPlan> {
        match &self.phase {
            TransactionPhase::Committed => {}
            TransactionPhase::Overrun { host_pos, .. } => {
                return Err(StateMachineError::SequenceOverrun {
                    host_pos: *host_pos,
                });
            }
            TransactionPhase::Drafting(_) | TransactionPhase::VerifiedPendingCommit(_) => {
                return Err(StateMachineError::ActiveDraftTransaction);
            }
        }

        if self.grammar.is_some() && !matches!(self.step_mode, DecodeStepMode::HostSyncMtp { .. }) {
            return Err(StateMachineError::GrammarRequiresHostSync {
                mode: self.step_mode,
            });
        }

        let max_k = self.step_mode.draft_len();
        if draft_tokens.len() > max_k {
            return Err(StateMachineError::DraftLengthExceedsMax {
                got: draft_tokens.len(),
                max: max_k,
            });
        }

        let required = self.pos_c + self.step_mode.required_headroom();
        if required > self.capacity {
            return Err(StateMachineError::CapacityExceeded {
                required,
                capacity: self.capacity,
            });
        }

        // Flush previous ubatch's `n_keep` pending replay into `S@pos_r`, conv, PLE conv, and QSA pools!
        self.flush_recurrent()?;

        let mut effective_drafts = draft_tokens.to_vec();
        let mut used_ff_tokens = false;
        let (masks, valid_grammar_draft_prefix) = if let Some(ref mut g) = self.grammar {
            let ff = g.compute_ff_tokens()?;
            if !ff.is_empty() && !effective_drafts.is_empty() {
                let take = ff.len().min(effective_drafts.len());
                effective_drafts.truncate(take);
                effective_drafts.copy_from_slice(&ff[..take]);
                used_ff_tokens = true;
            } else if !ff.is_empty() {
                // No proposed draft. The grammar can still force an entire prefix.
                effective_drafts.extend(ff.into_iter().take(max_k));
                used_ff_tokens = !effective_drafts.is_empty();
            }
            g.compute_tentative_draft_masks(&effective_drafts)?
        } else {
            (Vec::new(), effective_drafts.len())
        };

        let tx = ActiveDraftTx {
            base_pos_c: self.pos_c,
            draft_tokens: effective_drafts.clone(),
            pre_draft_pending_h: self.mtp.pending_h.clone(),
            staged_outputs: None,
            verified_accepted_count: None,
            verified_commit_tokens: None,
        };
        self.phase = TransactionPhase::Drafting(tx);

        Ok(DraftPlan {
            base_pos_c: self.pos_c,
            effective_drafts,
            masks,
            used_ff_tokens,
            valid_grammar_draft_prefix,
        })
    }

    /// Stage the candidate `w = k + 1` forward-verify outputs into the active transaction.
    ///
    /// Notice: KV, QSA indexer (including any pool completed by a draft!), and MTP KV temporarily
    /// hold the speculative rows `base_pos_c .. base_pos_c + w` just like on-device verify kernels
    /// do, and [`Self::commit_accepted`] / [`Self::rollback_rejected`] atomically truncates and
    /// invalidates every rejected position (including `stale_pos` for QSA pools!).
    pub fn stage_verify_outputs(&mut self, batch: Vec<VerifyTokenOutputs>) -> StateResult<()> {
        let TransactionPhase::Drafting(ref mut tx) = self.phase else {
            return Err(StateMachineError::NoActiveDraftTransaction);
        };
        let expected_w = tx.draft_tokens.len() + 1;
        if batch.len() != expected_w {
            return Err(StateMachineError::VerifyBatchWidthMismatch {
                got: batch.len(),
                expected: expected_w,
            });
        }
        // Write speculative KV / QSA indexer (potentially completing a pool!) / MTP KV rows.
        for item in &batch {
            self.kv.append_position(&item.kv_k, &item.kv_v)?;
            self.qsa_indexer.append_position(&item.qsa_indexer_k)?;
            self.mtp.append_token(
                item.mtp_k.clone(),
                item.mtp_v.clone(),
                item.mtp_indexer_k.clone(),
                item.mtp_next_pending_h.clone(),
            )?;
        }
        tx.staged_outputs = Some(batch);
        Ok(())
    }

    /// Verify the active draft transaction with `accepted_count in 0..=k` accepted drafts and an
    /// optional `bonus_token` (sampled at verify row `accepted_count`).
    ///
    /// Must be followed by [`Self::commit_accepted`] or [`Self::rollback_rejected`].
    pub fn verify_draft(
        &mut self,
        accepted_count: usize,
        bonus_token: Option<u32>,
    ) -> StateResult<VerifyOutcome> {
        let prev = std::mem::replace(&mut self.phase, TransactionPhase::Committed);
        let TransactionPhase::Drafting(mut tx) = prev else {
            self.phase = prev;
            return Err(StateMachineError::NoActiveDraftTransaction);
        };
        let k = tx.draft_tokens.len();
        if accepted_count > k {
            self.phase = TransactionPhase::Drafting(tx);
            return Err(StateMachineError::InvalidAcceptedCount {
                accepted: accepted_count,
                draft_len: k,
            });
        }
        let mut commit_tokens = tx.draft_tokens[..accepted_count].to_vec();
        if let Some(bonus) = bonus_token {
            commit_tokens.push(bonus);
        }
        let rejected = k - accepted_count;
        tx.verified_accepted_count = Some(accepted_count);
        tx.verified_commit_tokens = Some(commit_tokens.clone());
        self.phase = TransactionPhase::VerifiedPendingCommit(tx);

        Ok(VerifyOutcome {
            accepted_draft_count: accepted_count,
            pending_commit_tokens: commit_tokens,
            rejected_draft_count: rejected,
        })
    }

    /// Atomically commit ONLY the accepted tokens (plus bonus token if present) to KV, GDN replay,
    /// DeltaNet conv, QSA indexer (+ stale pool invalidation/recompute), PLE conv + token window,
    /// MTP KV + indexer + `pending_h`, grammar, penalty histogram, and output stream!
    pub fn commit_accepted(&mut self) -> StateResult<Vec<u32>> {
        let prev = std::mem::replace(&mut self.phase, TransactionPhase::Committed);
        let TransactionPhase::VerifiedPendingCommit(tx) = prev else {
            self.phase = prev;
            return Err(StateMachineError::NoActiveDraftTransaction);
        };
        let commit_tokens = tx.verified_commit_tokens.unwrap_or_default();
        let n_commit = commit_tokens.len();
        let new_pos_c = tx.base_pos_c + n_commit;

        // 1. Validate & commit grammar first (never mutates other components if grammar rejects!).
        if let Some(ref mut g) = self.grammar
            && let Err(e) = g.commit_tokens(&commit_tokens)
        {
            // Restore transaction so caller can roll back cleanly.
            self.phase = TransactionPhase::VerifiedPendingCommit(ActiveDraftTx {
                verified_commit_tokens: Some(commit_tokens),
                ..tx
            });
            return Err(e);
        }

        // 2. Truncate speculative KV, QSA indexer (marking stale_pos!), and MTP KV/indexer.
        self.kv.truncate(new_pos_c);
        self.qsa_indexer.truncate_and_mark_stale(new_pos_c);
        self.qsa_indexer.recompute_stale_pools();

        let committed_pending_h = if n_commit == 0 {
            tx.pre_draft_pending_h
        } else if let Some(ref staged) = tx.staged_outputs {
            staged[n_commit - 1].mtp_next_pending_h.clone()
        } else {
            self.mtp.pending_h.clone()
        };
        self.mtp.truncate_to(new_pos_c, committed_pending_h);
        self.mtp.mtp_indexer.recompute_stale_pools();

        // 3. Retain ONLY `0..n_commit` pending rows in every GDN layer & PLE conv history!
        if let Some(staged) = tx.staged_outputs {
            let num_gdn = self.gdn_layers.len();
            for l in 0..num_gdn {
                let gdn_toks: Vec<PendingGdnToken> =
                    staged.iter().map(|s| s.gdn_tokens[l].clone()).collect();
                let conv_cols: Vec<Vec<f32>> =
                    staged.iter().map(|s| s.gdn_conv_cols[l].clone()).collect();
                self.gdn_layers[l].commit_pending_slice(gdn_toks, conv_cols, n_commit);
            }
            let ple_cols: Vec<Vec<f32>> = staged.iter().map(|s| s.ple_conv_col.clone()).collect();
            self.ple_conv.commit_pending_slice(ple_cols, n_commit);
        }

        // 4. Commit ONLY accepted tokens to PLE token window, penalty histogram, and output stream!
        for &tok in &commit_tokens {
            self.ple_window.push_committed(tok);
            self.penalty_histogram.record_committed(tok);
            self.output_stream.push(tok);
        }

        self.pos_c = new_pos_c;
        self.phase = TransactionPhase::Committed;
        self.assert_invariants();
        Ok(commit_tokens)
    }

    /// Commit device-resident rows after replay of only the accepted prefix.
    /// Validate the whole grammar splice before changing any visible cursor.
    pub(crate) fn commit_device_verified(&mut self, hidden: &[Vec<f32>]) -> StateResult<Vec<u32>> {
        let TransactionPhase::VerifiedPendingCommit(tx) = &self.phase else {
            return Err(StateMachineError::NoActiveDraftTransaction);
        };
        let tokens = tx
            .verified_commit_tokens
            .as_ref()
            .ok_or(StateMachineError::NoActiveDraftTransaction)?
            .clone();
        if tx.staged_outputs.is_some()
            || hidden.len() < tokens.len()
            || tokens.is_empty()
            || hidden[tokens.len() - 1].len() != self.mtp.hidden_dim
        {
            return Err(StateMachineError::InvalidDimensions(
                "invalid device verify carry".into(),
            ));
        }
        if let Some(g) = &mut self.grammar {
            // Validate without mutating the live matcher, then commit on the
            // original so its cancellation handle survives success and rejection.
            g.clone().commit_tokens(&tokens)?;
            g.commit_tokens(&tokens)?;
        }
        // begin_draft already checked capacity and flushed recurrent deltas.
        self.phase = TransactionPhase::Committed;
        let grammar = self.grammar.take();
        for &token in &tokens {
            self.step_undrafted_device_token(token, None)?;
        }
        self.mtp.pending_h = hidden[tokens.len() - 1].clone();
        self.grammar = grammar;
        Ok(tokens)
    }

    /// Atomically discard ALL uncommitted draft/verify state, restoring exact pre-draft state.
    pub fn rollback_rejected(&mut self) -> StateResult<()> {
        let prev = std::mem::replace(&mut self.phase, TransactionPhase::Committed);
        let tx = match prev {
            TransactionPhase::Drafting(tx) | TransactionPhase::VerifiedPendingCommit(tx) => tx,
            other => {
                self.phase = other;
                return Err(StateMachineError::NoActiveDraftTransaction);
            }
        };
        self.kv.truncate(tx.base_pos_c);
        self.qsa_indexer.truncate_and_mark_stale(tx.base_pos_c);
        self.qsa_indexer.recompute_stale_pools();
        self.mtp.truncate_to(tx.base_pos_c, tx.pre_draft_pending_h);
        self.mtp.mtp_indexer.recompute_stale_pools();
        self.ple_window.truncate(tx.base_pos_c);
        for gdn in &mut self.gdn_layers {
            gdn.pending_gdn.clear();
            gdn.pending_conv_cols.clear();
            gdn.n_keep = 0;
        }
        self.ple_conv.pending_cols.clear();
        self.ple_conv.n_keep = 0;
        self.pos_c = tx.base_pos_c;
        self.phase = TransactionPhase::Committed;
        self.assert_invariants();
        Ok(())
    }

    /// Record a host-owned stop event (e.g. stop string matched at token 1 of a 3-token accepted
    /// run, or mid-flight cancellation) so no corrupt answer-end prefix snapshot can be published.
    pub fn mark_overrun(&mut self, host_pos: usize) {
        self.phase = TransactionPhase::Overrun {
            host_pos,
            device_pos: self.pos_c,
        };
    }

    /// Replay `n_keep` pending tokens into all GDN states, DeltaNet conv windows, and PLE conv
    /// histories, and refresh any stale QSA pools (`pos_r == pos_c`, `n_keep == 0`).
    pub fn flush_recurrent(&mut self) -> StateResult<()> {
        if matches!(
            self.phase,
            TransactionPhase::Drafting(_) | TransactionPhase::VerifiedPendingCommit(_)
        ) {
            return Err(StateMachineError::CannotFlushWhileDrafting);
        }
        for gdn in &mut self.gdn_layers {
            gdn.flush();
        }
        self.ple_conv.flush();
        self.qsa_indexer.recompute_stale_pools();
        self.mtp.mtp_indexer.recompute_stale_pools();
        Ok(())
    }

    /// Capture an immutable atomic [`PrefixSnapshot`] for the chat prefix cache (`cr-417` P1).
    ///
    /// Enforces TWO critical invariants:
    /// 1. **STRICTLY REFUSES** to snapshot from draft/uncommitted or overrun positions.
    /// 2. **STRICTLY FLUSHES** all recurrent/conv/PLE/QSA state FIRST so `pos_r == pos_c` and
    ///    `n_keep == 0` inside the published snapshot.
    pub fn capture_prefix_snapshot(&mut self, key: ChatPrefixKey) -> StateResult<PrefixSnapshot> {
        self.capture_with_device(key, None)
    }

    pub(crate) fn validate_snapshot_phase(&self) -> StateResult<()> {
        match &self.phase {
            TransactionPhase::Committed => {}
            TransactionPhase::Drafting(_) => {
                return Err(StateMachineError::CannotSnapshotUncommitted { phase: "Drafting" });
            }
            TransactionPhase::VerifiedPendingCommit(_) => {
                return Err(StateMachineError::CannotSnapshotUncommitted {
                    phase: "VerifiedPendingCommit",
                });
            }
            TransactionPhase::Overrun {
                host_pos,
                device_pos,
            } => {
                return Err(StateMachineError::CannotSnapshotOverrun {
                    host_pos: *host_pos,
                    device_pos: *device_pos,
                });
            }
        }

        Ok(())
    }

    pub(crate) fn snapshot_host_bytes(&self, key: &ChatPrefixKey) -> usize {
        let mirrors = self.gdn_layers.iter().fold(0usize, |n, g| {
            n.saturating_add(g.state_s.len()).saturating_add(g.conv_history.len())
        });
        mirrors.saturating_add(self.ple_conv.history.len())
            .saturating_add(self.mtp.pending_h.len())
            .saturating_add(key.token_prefix.len()).saturating_mul(4)
            .saturating_add(self.pos_c.saturating_mul(64))
    }

    pub(crate) fn capture_with_device(
        &mut self, key: ChatPrefixKey, device: Option<std::sync::Arc<DevicePrefix>>,
    ) -> StateResult<PrefixSnapshot> {
        if self.device_owned != device.is_some() {
            return Err(StateMachineError::InvalidDimensions(
                "device prefix requires QwenDecodeSession snapshot".into()));
        }
        self.validate_snapshot_phase()?;
        // Flush recurrent GDN / conv / PLE / QSA state FIRST before capturing snapshot!
        self.flush_recurrent()?;
        self.assert_invariants();

        Ok(PrefixSnapshot {
            key,
            pos_c: self.pos_c,
            kv: self.kv.clone(),
            gdn_layers: self.gdn_layers.clone(),
            qsa_indexer: self.qsa_indexer.clone(),
            ple_conv: self.ple_conv.clone(),
            ple_window: self.ple_window.clone(),
            mtp: self.mtp.clone(),
            penalty_histogram: self.penalty_histogram.clone(),
            committed_tokens: self.output_stream.clone(),
            grammar_committed_len: self.grammar.as_ref().map(GrammarState::committed_len),
            session_model: None,
            grammar: self.grammar.clone().map(|g| FrozenGrammar(std::sync::Arc::new(g))),
            device,
        })
    }

    /// Atomically restore ALL decode state from a previously captured [`PrefixSnapshot`].
    pub fn restore_prefix_snapshot(&mut self, snapshot: &PrefixSnapshot) -> StateResult<()> {
        if snapshot.device.is_some() {
            return Err(StateMachineError::InvalidDimensions(
                "device prefix requires QwenDecodeSession restore".into()));
        }
        self.restore_committed(snapshot)
    }

    pub(crate) fn restore_committed(&mut self, snapshot: &PrefixSnapshot) -> StateResult<()> {
        if !self.is_committed() && !self.is_overrun() {
            return Err(StateMachineError::ActiveDraftTransaction);
        }
        if snapshot.grammar.is_some() && matches!(self.step_mode, DecodeStepMode::DeviceCommitMtp { .. }) {
            return Err(StateMachineError::GrammarRequiresHostSync { mode: self.step_mode });
        }
        if snapshot.pos_c > self.capacity
            || snapshot.committed_tokens.len() != snapshot.pos_c
            || snapshot.kv.kv_seq_len != snapshot.pos_c
            || snapshot.kv.num_layers != self.kv.num_layers
            || snapshot.kv.kv_dim != self.kv.kv_dim
            || snapshot.mtp.mtp_kv_len != snapshot.pos_c
            || snapshot.mtp.pending_h.len() != self.mtp.hidden_dim
            || snapshot.ple_window.committed_tokens != snapshot.committed_tokens
            || snapshot.ple_conv.pos_r != snapshot.pos_c || snapshot.ple_conv.n_keep != 0
            || snapshot.grammar_committed_len != snapshot.grammar.as_ref().map(|g| g.0.committed_len())
            || snapshot.qsa_indexer.num_layers != self.qsa_indexer.num_layers
            || (snapshot.qsa_indexer.num_layers > 0 && snapshot.qsa_indexer.seq_len() != snapshot.pos_c)
            || snapshot.gdn_layers.len() != self.gdn_layers.len()
            || snapshot.gdn_layers.iter().zip(&self.gdn_layers).any(|(g, dst)| {
                g.pos_r != snapshot.pos_c || g.n_keep != 0 || g.state_s.len() != dst.state_s.len()
                    || g.conv_history.len() != dst.conv_history.len()
            })
        {
            return Err(StateMachineError::InvalidDimensions(
                "incompatible prefix geometry".into(),
            ));
        }
        self.grammar = snapshot.grammar.as_ref().map(|g| (*g.0).clone());
        self.device_owned = snapshot.device.is_some();
        self.pos_c = snapshot.pos_c;
        self.kv = snapshot.kv.clone();
        self.gdn_layers = snapshot.gdn_layers.clone();
        self.qsa_indexer = snapshot.qsa_indexer.clone();
        self.ple_conv = snapshot.ple_conv.clone();
        self.ple_window = snapshot.ple_window.clone();
        self.mtp = snapshot.mtp.clone();
        self.penalty_histogram = snapshot.penalty_histogram.clone();
        self.output_stream = snapshot.committed_tokens.clone();
        self.phase = TransactionPhase::Committed;
        self.assert_invariants();
        Ok(())
    }

    fn assert_invariants(&self) {
        debug_assert_eq!(self.kv.kv_seq_len, self.pos_c);
        debug_assert_eq!(self.mtp.mtp_kv_len, self.pos_c);
        debug_assert_eq!(self.ple_window.committed_tokens.len(), self.pos_c);
        debug_assert_eq!(self.output_stream.len(), self.pos_c);
        if self.qsa_indexer.num_layers > 0 {
            debug_assert_eq!(self.qsa_indexer.seq_len(), self.pos_c);
        }
        for gdn in &self.gdn_layers {
            debug_assert_eq!(gdn.logical_pos(), self.pos_c);
        }
        debug_assert_eq!(self.ple_conv.logical_pos(), self.pos_c);
    }
}

/// Interactive autoregressive chat session state (`cr-417`, `cr-418`).
///
/// Strictly separated from [`crate::PrefillOnlyCtx`]: owns a [`DecodeStateMachine`] and a
/// session/machine chat prefix cache keyed exclusively by [`ChatPrefixKey`].
#[derive(Debug, Clone)]
pub struct ChatSessionState {
    pub session_id: String,
    pub decode: DecodeStateMachine,
    prefix_cache: BTreeMap<ChatPrefixKey, PrefixSnapshot>,
}

impl ChatSessionState {
    pub fn new(session_id: impl Into<String>, decode: DecodeStateMachine) -> Self {
        Self {
            session_id: session_id.into(),
            decode,
            prefix_cache: BTreeMap::new(),
        }
    }

    /// Flush recurrent state, capture an atomic snapshot, and publish it under `key`.
    /// Refuses if the decoder is mid-draft or in `Overrun`!
    pub fn publish_prefix_snapshot(&mut self, key: ChatPrefixKey) -> StateResult<()> {
        let snap = self.decode.capture_prefix_snapshot(key.clone())?;
        self.prefix_cache.insert(key, snap);
        Ok(())
    }

    /// Look up a cached chat prefix snapshot by [`ChatPrefixKey`].
    pub fn get_prefix_snapshot(&self, key: &ChatPrefixKey) -> Option<&PrefixSnapshot> {
        self.prefix_cache.get(key)
    }

    /// Restore from a cached snapshot by key.
    pub fn restore_cached_prefix(&mut self, key: &ChatPrefixKey) -> StateResult<bool> {
        if let Some(snap) = self.prefix_cache.get(key).cloned() {
            self.decode.restore_prefix_snapshot(&snap)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Invalidate all prefix snapshots belonging to `project_scope` (e.g. project forget / reclaim).
    pub fn invalidate_project_scope(&mut self, project_scope: &str) -> usize {
        let before = self.prefix_cache.len();
        self.prefix_cache
            .retain(|k, _| k.project_scope != project_scope);
        before - self.prefix_cache.len()
    }

    /// Number of cached chat prefix snapshots.
    pub fn cached_prefix_count(&self) -> usize {
        self.prefix_cache.len()
    }
}

#[cfg(test)]
mod grammar_tests {
    use super::*;

    #[test]
    fn rejects_invalid_and_post_eos_suffixes_atomically() {
        let mut grammar = GrammarState::json_probe(None, 64, 2).unwrap();
        let json = [10, 11, 12, 13, 15, 16, 12, 17, 19];
        assert!(grammar.commit_tokens(&[10, 2]).is_err());
        assert_eq!(grammar.committed_len(), 0);
        grammar.commit_tokens(&json).unwrap();
        assert!(grammar.commit_tokens(&[2, 10]).is_err());
        assert_eq!(grammar.committed_len(), json.len());
        assert!(!grammar.is_stopped());
    }
}
