//! Gated DeltaNet recurrent attention and causal depthwise 1D convolution history primitives
//! (`cr-445` Milestone 3, `design/strassen-developer-api.md` §4 `f0fb08ccc`,
//! `LLM-API-REVIEW-CODEX.md` §3 [E]).
//!
//! Strictly `#![forbid(unsafe_code)]` with:
//! - Exact F32-accumulated **Gated DeltaNet** recurrence (`q, k: [n, Hk, d]`, `v: [n, Hv, d]`,
//!   `Hv % Hk == 0`, value head `h` uses key/query head `h % Hk`, state `S: [Hv, d, d]`):
//!   `M = exp(g) * S`, `S' = M + k * [beta * (v - M^T k)]^T`, `y = S'^T q / sqrt(d)`.
//! - Explicit valid-row masking ([`RowMask`]: valid prefix or per-row ordinals `>= 0`):
//!   **zero execution padding ever mutates `S` or the convolution history window**.
//! - Recoverable pre-round state snapshots + bounded replay logs ([`DeltaNetState`],
//!   [`ConvHistoryState`], [`RecurrentLayerState`]) supporting `checkpoint()`, `restore()`,
//!   `rollback_to(consumed_rows)`, and O(1) copy-on-write `fork()` so speculative rejection
//!   replays ONLY the kept valid inputs and produces bit-exact equivalence to serial execution.
//! - CUDA dispatch parameter builders targeting unmodified upstream `ggml/src/ggml-cuda/`
//!   `gated_delta_net.cu` and `ssm-conv.cu` shims via `cuda_ffi` (`n_tokens = valid_rows` only).

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CuDevicePtr, GgmlGdnLaunch, GgmlSsmConvLaunch};

/// Typed errors emitted by Gated DeltaNet and causal convolution state operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DeltaNetError {
    #[error("invalid DeltaNet geometry: {0}")]
    InvalidGeometry(String),
    #[error("invalid tensor length for '{name}': got {got}, expected {expected}")]
    LengthMismatch {
        name: &'static str,
        got: usize,
        expected: usize,
    },
    #[error("non-finite value detected in '{name}' at index {index}")]
    NonFiniteInput { name: &'static str, index: usize },
    #[error("valid row count {valid_rows} exceeds bucket capacity {bucket_rows}")]
    ValidRowsOutOfBounds {
        valid_rows: usize,
        bucket_rows: usize,
    },
    #[error("cannot start a tentative round while another tentative round is already active")]
    RoundAlreadyActive,
    #[error("no tentative round is currently active")]
    NoActiveRound,
    #[error(
        "tentative valid rows {requested} exceed bounded replay capacity {capacity} (available {available})"
    )]
    ReplayCapacityExceeded {
        requested: usize,
        capacity: usize,
        available: usize,
    },
    #[error(
        "cannot roll back to consumed_rows={target}: must be within base={base}..=current={current}"
    )]
    RollbackOutOfRange {
        target: usize,
        base: usize,
        current: usize,
    },
    #[error("cannot {op} while an uncommitted tentative round is active")]
    UncommittedTentativeRound { op: &'static str },
    #[error("checkpoint spec mismatch: state has {state_desc}, checkpoint has {checkpoint_desc}")]
    CheckpointSpecMismatch {
        state_desc: String,
        checkpoint_desc: String,
    },
    #[error("coupled recurrent layer cursor mismatch: conv={conv_rows}, delta_net={delta_rows}")]
    CoupledCursorMismatch { conv_rows: usize, delta_rows: usize },
    #[error("CUDA dispatch refused: {0}")]
    CudaDispatchRefused(String),
}

/// Result alias for [`crate::exec::delta_net`].
pub type DeltaNetResult<T> = std::result::Result<T, DeltaNetError>;

/// Valid-row mask distinguishing live logical rows from execution-only padding inside a bucket.
///
/// Per `f0fb08ccc` §4: *"Drop padding from every mutation, tap, sampler, history, convolution and
/// reduction. A zero vector through a recurrent update still changes state."*
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowMask<'a> {
    /// Leading `valid_rows` rows (`0..valid_rows`) are live; trailing rows are execution padding.
    ValidPrefix(usize),
    /// Per-row logical token ordinals (`ordinal >= 0` is live; `ordinal < 0` is execution padding).
    Ordinals(&'a [i32]),
}

impl<'a> RowMask<'a> {
    /// Validate this mask against `bucket_rows` and return the count of valid rows.
    pub fn validate_and_count(self, bucket_rows: usize) -> DeltaNetResult<usize> {
        match self {
            Self::ValidPrefix(valid) => {
                if valid > bucket_rows {
                    return Err(DeltaNetError::ValidRowsOutOfBounds {
                        valid_rows: valid,
                        bucket_rows,
                    });
                }
                Ok(valid)
            }
            Self::Ordinals(ords) => {
                if ords.len() != bucket_rows {
                    return Err(DeltaNetError::LengthMismatch {
                        name: "ordinals",
                        got: ords.len(),
                        expected: bucket_rows,
                    });
                }
                Ok(ords.iter().filter(|&&o| o >= 0).count())
            }
        }
    }

    /// Return `true` iff bucket row `row` is a live logical row (not execution padding).
    #[inline]
    pub fn is_valid(self, row: usize) -> bool {
        match self {
            Self::ValidPrefix(valid) => row < valid,
            Self::Ordinals(ords) => ords.get(row).is_some_and(|&o| o >= 0),
        }
    }

    /// If all valid rows form a single contiguous prefix `0..valid`, return `Some(valid)`.
    pub fn contiguous_prefix_len(self, bucket_rows: usize) -> DeltaNetResult<Option<usize>> {
        match self {
            Self::ValidPrefix(valid) => {
                if valid > bucket_rows {
                    return Err(DeltaNetError::ValidRowsOutOfBounds {
                        valid_rows: valid,
                        bucket_rows,
                    });
                }
                Ok(Some(valid))
            }
            Self::Ordinals(ords) => {
                if ords.len() != bucket_rows {
                    return Err(DeltaNetError::LengthMismatch {
                        name: "ordinals",
                        got: ords.len(),
                        expected: bucket_rows,
                    });
                }
                let mut seen_pad = false;
                let mut valid = 0usize;
                for &ord in ords {
                    if ord >= 0 {
                        if seen_pad {
                            return Ok(None);
                        }
                        valid += 1;
                    } else {
                        seen_pad = true;
                    }
                }
                Ok(Some(valid))
            }
        }
    }
}

/// Geometry and bounded replay policy for one Gated DeltaNet recurrent layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeltaNetSpec {
    /// Number of query/key heads (`Hk > 0`).
    pub num_k_heads: usize,
    /// Number of value heads (`Hv > 0`, must satisfy `Hv % Hk == 0`).
    pub num_v_heads: usize,
    /// Per-head dimension `d` (`d > 0`; state matrix per value head is `[d, d]`).
    pub head_dim: usize,
    /// Maximum number of valid tentative steps retained in the bounded replay log
    /// (typically `max_draft_tokens + 1`, e.g. `5` for `k = 4` proposals + 1 anchor).
    pub max_replay_width: usize,
}

impl DeltaNetSpec {
    /// Construct and validate a [`DeltaNetSpec`].
    pub fn new(
        num_k_heads: usize,
        num_v_heads: usize,
        head_dim: usize,
        max_replay_width: usize,
    ) -> DeltaNetResult<Self> {
        let spec = Self {
            num_k_heads,
            num_v_heads,
            head_dim,
            max_replay_width,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate all structural invariants (`Hk > 0`, `Hv > 0`, `Hv % Hk == 0`, `d > 0`).
    pub fn validate(&self) -> DeltaNetResult<()> {
        if self.num_k_heads == 0 || self.num_v_heads == 0 || self.head_dim == 0 {
            return Err(DeltaNetError::InvalidGeometry(format!(
                "num_k_heads={}, num_v_heads={}, head_dim={} must all be > 0",
                self.num_k_heads, self.num_v_heads, self.head_dim
            )));
        }
        if !self.num_v_heads.is_multiple_of(self.num_k_heads) {
            return Err(DeltaNetError::InvalidGeometry(format!(
                "num_v_heads ({}) must be a multiple of num_k_heads ({})",
                self.num_v_heads, self.num_k_heads
            )));
        }
        self.num_v_heads
            .checked_mul(self.head_dim)
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or_else(|| {
                DeltaNetError::InvalidGeometry("state matrix element count overflows usize".into())
            })?;
        Ok(())
    }

    /// Key/query head index paired with value head `v_head` (`h % Hk`, per `f0fb08ccc` §4).
    #[inline]
    pub const fn key_head_for(&self, v_head: usize) -> usize {
        v_head % self.num_k_heads
    }

    /// Flattened key/query width per token (`Hk * d`).
    #[inline]
    pub const fn key_width(&self) -> usize {
        self.num_k_heads * self.head_dim
    }

    /// Flattened value/output width per token (`Hv * d`).
    #[inline]
    pub const fn value_width(&self) -> usize {
        self.num_v_heads * self.head_dim
    }

    /// Total F32 elements in the recurrent state matrix `S: [Hv, d, d]`.
    #[inline]
    pub const fn state_len(&self) -> usize {
        self.num_v_heads * self.head_dim * self.head_dim
    }

    /// Default query readout scale `1.0 / sqrt(d)`.
    #[inline]
    pub fn readout_scale(&self) -> f32 {
        1.0_f32 / (self.head_dim as f32).sqrt()
    }
}

/// Borrowed F32 inputs for one Gated DeltaNet batch of `bucket_rows` rows.
#[derive(Debug, Clone, Copy)]
pub struct DeltaNetBatchInputs<'a> {
    /// Unit-L2-normalized queries `[bucket_rows, Hk, d]`.
    pub q: &'a [f32],
    /// Unit-L2-normalized keys `[bucket_rows, Hk, d]`.
    pub k: &'a [f32],
    /// Values `[bucket_rows, Hv, d]`.
    pub v: &'a [f32],
    /// Log decay `g` per value head `[bucket_rows, Hv]` (typically `<= 0`).
    pub g: &'a [f32],
    /// Sigmoid update gate `beta` per value head `[bucket_rows, Hv]` in `(0, 1)`.
    pub beta: &'a [f32],
    /// Total bucket capacity rows (`n`).
    pub bucket_rows: usize,
    /// Live vs. execution-padding mask.
    pub mask: RowMask<'a>,
}

impl<'a> DeltaNetBatchInputs<'a> {
    /// Validate tensor lengths and finiteness on all valid rows.
    pub fn validate(&self, spec: &DeltaNetSpec) -> DeltaNetResult<usize> {
        spec.validate()?;
        let valid_count = self.mask.validate_and_count(self.bucket_rows)?;
        let expected_qk = self
            .bucket_rows
            .checked_mul(spec.key_width())
            .ok_or_else(|| DeltaNetError::InvalidGeometry("q/k size overflow".into()))?;
        let expected_v = self
            .bucket_rows
            .checked_mul(spec.value_width())
            .ok_or_else(|| DeltaNetError::InvalidGeometry("v size overflow".into()))?;
        let expected_gb = self
            .bucket_rows
            .checked_mul(spec.num_v_heads)
            .ok_or_else(|| DeltaNetError::InvalidGeometry("g/beta size overflow".into()))?;
        check_len("q", self.q.len(), expected_qk)?;
        check_len("k", self.k.len(), expected_qk)?;
        check_len("v", self.v.len(), expected_v)?;
        check_len("g", self.g.len(), expected_gb)?;
        check_len("beta", self.beta.len(), expected_gb)?;

        let kw = spec.key_width();
        let vw = spec.value_width();
        let hv = spec.num_v_heads;
        for row in 0..self.bucket_rows {
            if !self.mask.is_valid(row) {
                continue;
            }
            check_finite("q", &self.q[row * kw..(row + 1) * kw], row * kw)?;
            check_finite("k", &self.k[row * kw..(row + 1) * kw], row * kw)?;
            check_finite("v", &self.v[row * vw..(row + 1) * vw], row * vw)?;
            check_finite("g", &self.g[row * hv..(row + 1) * hv], row * hv)?;
            check_finite("beta", &self.beta[row * hv..(row + 1) * hv], row * hv)?;
        }
        Ok(valid_count)
    }
}

/// One valid step's saved inputs for exact bounded replay on speculative rejection.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetReplayRecord {
    /// Key `[Hk * d]`.
    pub k: Vec<f32>,
    /// Value `[Hv * d]`.
    pub v: Vec<f32>,
    /// Log decay `[Hv]`.
    pub g: Vec<f32>,
    /// Sigmoid update gate `[Hv]`.
    pub beta: Vec<f32>,
}

/// Immutable materialized snapshot of one [`DeltaNetState`] at a committed logical row count.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetCheckpoint {
    pub spec: DeltaNetSpec,
    pub consumed_rows: usize,
    /// Materialized F32 recurrent matrix `S: [Hv, d, d]`.
    pub state: Arc<Vec<f32>>,
}

/// Recoverable, copy-on-write Gated DeltaNet recurrent state with bounded speculative replay.
///
/// Maintains:
/// - `base_state` at `base_consumed_rows` (protected pre-round base);
/// - `pending_replay`: bounded list of valid-step inputs `(k, v, g, beta)` applied after `base`;
/// - `current_state` at `consumed_rows() == base_consumed_rows + pending_replay.len()`.
///
/// Guarantees:
/// 1. Execution padding rows never mutate `S` and never enter `pending_replay`.
/// 2. `rollback_to(target)` reconstructs `current_state` by replaying ONLY `pending_replay[..keep]`
///    over `base_state`, guaranteeing bit-exact equivalence to serial execution of `target` rows.
/// 3. `abort_round()` restores `base_state` without floating-point drift.
/// 4. `fork()` clones `Arc` buffers in O(1); subsequent writes trigger copy-on-write so sibling
///    branches never mutate one another.
#[derive(Debug, Clone)]
pub struct DeltaNetState {
    spec: DeltaNetSpec,
    base_state: Arc<Vec<f32>>,
    base_consumed_rows: usize,
    pending_replay: Vec<DeltaNetReplayRecord>,
    current_state: Arc<Vec<f32>>,
    active_round_start: Option<usize>,
}

impl DeltaNetState {
    /// Allocate a zero-initialized [`DeltaNetState`] at `consumed_rows == 0`.
    pub fn new(spec: DeltaNetSpec) -> DeltaNetResult<Self> {
        spec.validate()?;
        let zeros = Arc::new(vec![0.0_f32; spec.state_len()]);
        Ok(Self {
            spec,
            base_state: Arc::clone(&zeros),
            base_consumed_rows: 0,
            pending_replay: Vec::with_capacity(spec.max_replay_width),
            current_state: zeros,
            active_round_start: None,
        })
    }

    /// Restore a [`DeltaNetState`] from an immutable [`DeltaNetCheckpoint`].
    pub fn restore(checkpoint: &DeltaNetCheckpoint) -> DeltaNetResult<Self> {
        checkpoint.spec.validate()?;
        check_len(
            "checkpoint.state",
            checkpoint.state.len(),
            checkpoint.spec.state_len(),
        )?;
        Ok(Self {
            spec: checkpoint.spec,
            base_state: Arc::clone(&checkpoint.state),
            base_consumed_rows: checkpoint.consumed_rows,
            pending_replay: Vec::with_capacity(checkpoint.spec.max_replay_width),
            current_state: Arc::clone(&checkpoint.state),
            active_round_start: None,
        })
    }

    #[inline]
    pub const fn spec(&self) -> DeltaNetSpec {
        self.spec
    }

    /// Number of logical rows materialized in the protected `base_state`.
    #[inline]
    pub const fn base_consumed_rows(&self) -> usize {
        self.base_consumed_rows
    }

    /// Total logical rows currently reflected in `current_state` (`base + pending`).
    #[inline]
    pub fn consumed_rows(&self) -> usize {
        self.base_consumed_rows + self.pending_replay.len()
    }

    /// Number of valid steps currently retained in the bounded replay log.
    #[inline]
    pub fn pending_replay_len(&self) -> usize {
        self.pending_replay.len()
    }

    /// Whether a tentative speculative round is currently open.
    #[inline]
    pub const fn has_active_round(&self) -> bool {
        self.active_round_start.is_some()
    }

    /// Read-only view of the current F32 recurrent state matrix `[Hv, d, d]`.
    #[inline]
    pub fn state_slice(&self) -> &[f32] {
        self.current_state.as_slice()
    }

    /// Fold all committed pending replay records into `base_state` so the replay log is empty.
    pub fn materialize(&mut self) -> DeltaNetResult<()> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::UncommittedTentativeRound { op: "materialize" });
        }
        if !self.pending_replay.is_empty() {
            self.base_state = Arc::clone(&self.current_state);
            self.base_consumed_rows += self.pending_replay.len();
            self.pending_replay.clear();
        }
        Ok(())
    }

    /// Apply a committed (non-speculative) batch such as prompt prefill or ordinary decode.
    ///
    /// Folds any prior pending records first, advances `S` on ONLY valid rows (`mask.is_valid`),
    /// leaves padded output rows zeroed, and advances `consumed_rows` by the valid row count.
    pub fn apply_committed(
        &mut self,
        inputs: &DeltaNetBatchInputs<'_>,
    ) -> DeltaNetResult<Vec<f32>> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::RoundAlreadyActive);
        }
        self.materialize()?;
        let valid_count = inputs.validate(&self.spec)?;
        let state = Arc::make_mut(&mut self.base_state);
        let out = delta_net_forward_f32(state, &self.spec, inputs)?;
        self.base_consumed_rows += valid_count;
        self.current_state = Arc::clone(&self.base_state);
        Ok(out)
    }

    /// Open a tentative speculative verification round.
    ///
    /// Materializes any prior committed pending records into the protected `base_state` first so
    /// earlier pending inputs are never overwritten before being folded (`LLM-API-REVIEW-CODEX`).
    pub fn begin_round(&mut self) -> DeltaNetResult<usize> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::RoundAlreadyActive);
        }
        self.materialize()?;
        let start = self.base_consumed_rows;
        self.active_round_start = Some(start);
        Ok(start)
    }

    /// Evaluate a tentative batch inside an active round, appending ONLY valid rows to the
    /// bounded replay log while preserving `base_state` untouched for exact rollback.
    pub fn apply_tentative(
        &mut self,
        inputs: &DeltaNetBatchInputs<'_>,
    ) -> DeltaNetResult<Vec<f32>> {
        if self.active_round_start.is_none() {
            return Err(DeltaNetError::NoActiveRound);
        }
        let valid_count = inputs.validate(&self.spec)?;
        let available = self
            .spec
            .max_replay_width
            .saturating_sub(self.pending_replay.len());
        if valid_count > available {
            return Err(DeltaNetError::ReplayCapacityExceeded {
                requested: valid_count,
                capacity: self.spec.max_replay_width,
                available,
            });
        }

        let kw = self.spec.key_width();
        let vw = self.spec.value_width();
        let hv = self.spec.num_v_heads;
        let state = Arc::make_mut(&mut self.current_state);
        let mut out = vec![0.0_f32; inputs.bucket_rows * vw];

        for row in 0..inputs.bucket_rows {
            if !inputs.mask.is_valid(row) {
                continue;
            }
            let q_row = &inputs.q[row * kw..(row + 1) * kw];
            let k_row = &inputs.k[row * kw..(row + 1) * kw];
            let v_row = &inputs.v[row * vw..(row + 1) * vw];
            let g_row = &inputs.g[row * hv..(row + 1) * hv];
            let beta_row = &inputs.beta[row * hv..(row + 1) * hv];
            delta_net_step_f32(
                state,
                &self.spec,
                Some(q_row),
                k_row,
                v_row,
                g_row,
                beta_row,
                Some(&mut out[row * vw..(row + 1) * vw]),
            );
            self.pending_replay.push(DeltaNetReplayRecord {
                k: k_row.to_vec(),
                v: v_row.to_vec(),
                g: g_row.to_vec(),
                beta: beta_row.to_vec(),
            });
        }

        Ok(out)
    }

    /// Roll back `current_state` to `target_consumed_rows` within `base_consumed_rows..=consumed_rows()`.
    ///
    /// Replays ONLY the kept prefix `pending_replay[..keep]` over `base_state` using the exact
    /// F32 single-step recurrence, guaranteeing bit-exact equivalence to serial execution.
    pub fn rollback_to(&mut self, target_consumed_rows: usize) -> DeltaNetResult<()> {
        let current = self.consumed_rows();
        if target_consumed_rows < self.base_consumed_rows || target_consumed_rows > current {
            return Err(DeltaNetError::RollbackOutOfRange {
                target: target_consumed_rows,
                base: self.base_consumed_rows,
                current,
            });
        }
        let keep = target_consumed_rows - self.base_consumed_rows;
        self.pending_replay.truncate(keep);
        if keep == 0 {
            self.current_state = Arc::clone(&self.base_state);
            return Ok(());
        }
        let mut rebuilt = (*self.base_state).clone();
        for rec in &self.pending_replay {
            delta_net_step_f32(
                &mut rebuilt,
                &self.spec,
                None,
                &rec.k,
                &rec.v,
                &rec.g,
                &rec.beta,
                None,
            );
        }
        self.current_state = Arc::new(rebuilt);
        Ok(())
    }

    /// Commit `keep_valid_in_round` valid rows from the active tentative round, replaying ONLY
    /// those kept inputs over `base_state` and promoting the result into `base_state`.
    pub fn commit_round(&mut self, keep_valid_in_round: usize) -> DeltaNetResult<usize> {
        let Some(round_start) = self.active_round_start else {
            return Err(DeltaNetError::NoActiveRound);
        };
        let target = round_start + keep_valid_in_round;
        self.rollback_to(target)?;
        self.active_round_start = None;
        self.materialize()?;
        Ok(self.consumed_rows())
    }

    /// Abort the active tentative round, restoring the exact pre-round `base_state`.
    pub fn abort_round(&mut self) -> DeltaNetResult<usize> {
        let Some(round_start) = self.active_round_start else {
            return Err(DeltaNetError::NoActiveRound);
        };
        self.rollback_to(round_start)?;
        self.active_round_start = None;
        Ok(self.consumed_rows())
    }

    /// Capture an immutable checkpoint at the current committed cursor.
    ///
    /// Refuses while an uncommitted tentative round is active.
    pub fn checkpoint(&self) -> DeltaNetResult<DeltaNetCheckpoint> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::UncommittedTentativeRound { op: "checkpoint" });
        }
        Ok(DeltaNetCheckpoint {
            spec: self.spec,
            consumed_rows: self.consumed_rows(),
            state: Arc::clone(&self.current_state),
        })
    }

    /// Create an O(1) copy-on-write fork of this committed state.
    ///
    /// Subsequent updates on either the parent or the fork copy-on-write via `Arc::make_mut` so
    /// sibling recurrent matrices can never alias or corrupt each other.
    pub fn fork(&self) -> DeltaNetResult<Self> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::UncommittedTentativeRound { op: "fork" });
        }
        Ok(Self {
            spec: self.spec,
            base_state: Arc::clone(&self.base_state),
            base_consumed_rows: self.base_consumed_rows,
            pending_replay: self.pending_replay.clone(),
            current_state: Arc::clone(&self.current_state),
            active_round_start: None,
        })
    }
}

/// Exact single-step F32 Gated DeltaNet recurrence (`f0fb08ccc` §4):
/// - Value head `h` uses key/query head `kh = h % Hk`.
/// - `M = exp(g_h) * S_h`
/// - `S'_h = M + k_kh * [beta_h * (v_h - M^T k_kh)]^T`
/// - `y_h = (S'_h^T q_kh) / sqrt(d)` (computed only when `q` and `y_out` are `Some`).
#[allow(clippy::too_many_arguments)]
pub fn delta_net_step_f32(
    state: &mut [f32],
    spec: &DeltaNetSpec,
    q: Option<&[f32]>,
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    mut y_out: Option<&mut [f32]>,
) {
    let d = spec.head_dim;
    let d2 = d * d;
    let scale = spec.readout_scale();

    for h in 0..spec.num_v_heads {
        let kh = spec.key_head_for(h);
        let k_h = &k[kh * d..(kh + 1) * d];
        let v_h = &v[h * d..(h + 1) * d];
        let decay = g[h].exp();
        let beta_h = beta[h];
        let s_head = &mut state[h * d2..(h + 1) * d2];

        // 1. M = exp(g) * S
        for val in s_head.iter_mut() {
            *val *= decay;
        }

        // 2. For each column j in 0..d:
        //    (M^T k)_j = sum_i M[i, j] * k_i
        //    delta_j = beta * (v_j - (M^T k)_j)
        //    S'[i, j] = M[i, j] + k_i * delta_j
        for j in 0..d {
            let mut mt_k = 0.0_f32;
            for (i, &k_i) in k_h.iter().enumerate() {
                mt_k += s_head[i * d + j] * k_i;
            }
            let delta = beta_h * (v_h[j] - mt_k);
            for (i, &k_i) in k_h.iter().enumerate() {
                s_head[i * d + j] += k_i * delta;
            }
        }

        // 3. y = S'^T q / sqrt(d)
        if let (Some(q_all), Some(y_all)) = (q, y_out.as_deref_mut()) {
            let q_h = &q_all[kh * d..(kh + 1) * d];
            let y_h = &mut y_all[h * d..(h + 1) * d];
            for (j, y_j) in y_h.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (i, &q_i) in q_h.iter().enumerate() {
                    acc += s_head[i * d + j] * q_i;
                }
                *y_j = acc * scale;
            }
        }
    }
}

/// Exact F32 batch Gated DeltaNet forward over `inputs.bucket_rows`, skipping all execution
/// padding rows (`!mask.is_valid(row)`) with zero mutation to `state`.
pub fn delta_net_forward_f32(
    state: &mut [f32],
    spec: &DeltaNetSpec,
    inputs: &DeltaNetBatchInputs<'_>,
) -> DeltaNetResult<Vec<f32>> {
    inputs.validate(spec)?;
    check_len("state", state.len(), spec.state_len())?;

    let kw = spec.key_width();
    let vw = spec.value_width();
    let hv = spec.num_v_heads;
    let mut out = vec![0.0_f32; inputs.bucket_rows * vw];

    for row in 0..inputs.bucket_rows {
        if !inputs.mask.is_valid(row) {
            continue;
        }
        delta_net_step_f32(
            state,
            spec,
            Some(&inputs.q[row * kw..(row + 1) * kw]),
            &inputs.k[row * kw..(row + 1) * kw],
            &inputs.v[row * vw..(row + 1) * vw],
            &inputs.g[row * hv..(row + 1) * hv],
            &inputs.beta[row * hv..(row + 1) * hv],
            Some(&mut out[row * vw..(row + 1) * vw]),
        );
    }

    Ok(out)
}

/// Exact per-head unit L2 normalization matching `LLM-API-REVIEW-CODEX.md` [E]:
/// `scale(unweighted_rms(x, eps / d), 1 / sqrt(d)) == x / sqrt(sum(x^2) + eps)`.
pub fn l2_norm_per_head_f32(
    x: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) -> DeltaNetResult<Vec<f32>> {
    if heads == 0 || head_dim == 0 || !eps.is_finite() || eps < 0.0 {
        return Err(DeltaNetError::InvalidGeometry(format!(
            "invalid l2_norm_per_head_f32 params heads={heads}, head_dim={head_dim}, eps={eps}"
        )));
    }
    let expected = rows * heads * head_dim;
    check_len("x", x.len(), expected)?;
    let eps_over_d = eps / (head_dim as f32);
    let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; expected];
    for r in 0..rows {
        for h in 0..heads {
            let off = (r * heads + h) * head_dim;
            let src = &x[off..off + head_dim];
            let mean_sq = src.iter().map(|&v| v * v).sum::<f32>() / (head_dim as f32);
            let scale = (1.0_f32 / (mean_sq + eps_over_d).sqrt()) * inv_sqrt_d;
            let dst = &mut out[off..off + head_dim];
            for (d_val, &s_val) in dst.iter_mut().zip(src.iter()) {
                *d_val = s_val * scale;
            }
        }
    }
    Ok(out)
}

/// Exact GDN log-decay gate `g = ssm_a * softplus(alpha + ssm_dt_bias)` (`LLM-API-REVIEW-CODEX.md` [E]).
pub fn gdn_decay_gate_f32(
    alpha: &[f32],
    ssm_a: &[f32],
    ssm_dt_bias: &[f32],
    rows: usize,
    num_v_heads: usize,
) -> DeltaNetResult<Vec<f32>> {
    check_len("alpha", alpha.len(), rows * num_v_heads)?;
    check_len("ssm_a", ssm_a.len(), num_v_heads)?;
    check_len("ssm_dt_bias", ssm_dt_bias.len(), num_v_heads)?;
    let mut out = vec![0.0_f32; rows * num_v_heads];
    for r in 0..rows {
        for h in 0..num_v_heads {
            let idx = r * num_v_heads + h;
            let x = alpha[idx] + ssm_dt_bias[h];
            out[idx] = ssm_a[h] * stable_softplus_f32(x);
        }
    }
    Ok(out)
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` in F32.
#[inline]
pub fn stable_softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

/// Numerically stable `sigmoid(x) = 1 / (1 + exp(-x))` in F32.
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0_f32 / (1.0_f32 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0_f32 + e)
    }
}

/// Exact `silu(x) = x * sigmoid(x)` in F32.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

// ============================================================================
// Causal Depthwise 1D Convolution Window History (`kv.history`)
// ============================================================================

/// Geometry and replay policy for a causal depthwise 1D convolution window history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConvHistorySpec {
    /// Channel width per row (e.g. `2 * Hk * d + Hv * d` for GDN QKV).
    pub channels: usize,
    /// Convolution kernel taps (`>= 1`, e.g. `4` for Qwen3.5 GDN).
    pub kernel_size: usize,
    /// Temporal dilation (`>= 1`, `1` for Qwen3.5 GDN, `3` for Qwen4 PLE).
    pub dilation: usize,
    /// Bounded replay width for tentative speculative rows.
    pub max_replay_width: usize,
}

impl ConvHistorySpec {
    /// Construct and validate a [`ConvHistorySpec`].
    pub fn new(
        channels: usize,
        kernel_size: usize,
        dilation: usize,
        max_replay_width: usize,
    ) -> DeltaNetResult<Self> {
        let spec = Self {
            channels,
            kernel_size,
            dilation,
            max_replay_width,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Number of prior pre-conv raw rows retained (`(kernel_size - 1) * dilation`).
    #[inline]
    pub const fn keep_rows(&self) -> usize {
        self.kernel_size.saturating_sub(1) * self.dilation
    }

    /// Total F32 elements stored in the retained history window `[keep_rows, channels]`.
    #[inline]
    pub const fn history_len(&self) -> usize {
        self.keep_rows() * self.channels
    }

    pub fn validate(&self) -> DeltaNetResult<()> {
        if self.channels == 0 || self.kernel_size == 0 || self.dilation == 0 {
            return Err(DeltaNetError::InvalidGeometry(format!(
                "ConvHistorySpec channels={}, kernel_size={}, dilation={} must all be > 0",
                self.channels, self.kernel_size, self.dilation
            )));
        }
        self.keep_rows()
            .checked_mul(self.channels)
            .ok_or_else(|| DeltaNetError::InvalidGeometry("conv history size overflow".into()))?;
        Ok(())
    }
}

/// Immutable materialized snapshot of one [`ConvHistoryState`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConvHistoryCheckpoint {
    pub spec: ConvHistorySpec,
    pub consumed_rows: usize,
    /// Left-zeroed trailing `[keep_rows, channels]` raw pre-conv rows (oldest first).
    pub window: Arc<Vec<f32>>,
}

/// Recoverable, copy-on-write pre-convolution raw row history (`kv.history`).
///
/// Stores the last `keep = (kernel_size - 1) * dilation` **pre-convolution** raw rows in
/// chronological order `[keep, channels]`, left-zeroed initially.
/// Execution padding never enters the persisted window, and rollback reconstructs the exact
/// window at any target `consumed_rows` in `base..=current`.
#[derive(Debug, Clone)]
pub struct ConvHistoryState {
    spec: ConvHistorySpec,
    base_window: Arc<Vec<f32>>,
    base_consumed_rows: usize,
    /// Valid pre-conv raw rows pushed since `base_consumed_rows`, flattened `[pending_count, channels]`.
    pending_raw_rows: Vec<f32>,
    pending_count: usize,
    current_window: Arc<Vec<f32>>,
    active_round_start: Option<usize>,
}

impl ConvHistoryState {
    /// Allocate a left-zeroed [`ConvHistoryState`] at `consumed_rows == 0`.
    pub fn new(spec: ConvHistorySpec) -> DeltaNetResult<Self> {
        spec.validate()?;
        let zeros = Arc::new(vec![0.0_f32; spec.history_len()]);
        Ok(Self {
            spec,
            base_window: Arc::clone(&zeros),
            base_consumed_rows: 0,
            pending_raw_rows: Vec::with_capacity(spec.max_replay_width * spec.channels),
            pending_count: 0,
            current_window: zeros,
            active_round_start: None,
        })
    }

    /// Restore a [`ConvHistoryState`] from an immutable [`ConvHistoryCheckpoint`].
    pub fn restore(checkpoint: &ConvHistoryCheckpoint) -> DeltaNetResult<Self> {
        checkpoint.spec.validate()?;
        check_len(
            "checkpoint.window",
            checkpoint.window.len(),
            checkpoint.spec.history_len(),
        )?;
        Ok(Self {
            spec: checkpoint.spec,
            base_window: Arc::clone(&checkpoint.window),
            base_consumed_rows: checkpoint.consumed_rows,
            pending_raw_rows: Vec::with_capacity(
                checkpoint.spec.max_replay_width * checkpoint.spec.channels,
            ),
            pending_count: 0,
            current_window: Arc::clone(&checkpoint.window),
            active_round_start: None,
        })
    }

    #[inline]
    pub const fn spec(&self) -> ConvHistorySpec {
        self.spec
    }

    #[inline]
    pub const fn base_consumed_rows(&self) -> usize {
        self.base_consumed_rows
    }

    #[inline]
    pub const fn consumed_rows(&self) -> usize {
        self.base_consumed_rows + self.pending_count
    }

    #[inline]
    pub const fn has_active_round(&self) -> bool {
        self.active_round_start.is_some()
    }

    /// Current `[keep_rows, channels]` pre-conv history window (oldest row at index 0).
    #[inline]
    pub fn window_slice(&self) -> &[f32] {
        self.current_window.as_slice()
    }

    /// Materialize committed pending rows into `base_window`.
    pub fn materialize(&mut self) -> DeltaNetResult<()> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::UncommittedTentativeRound { op: "materialize" });
        }
        if self.pending_count > 0 {
            self.base_window = Arc::clone(&self.current_window);
            self.base_consumed_rows += self.pending_count;
            self.pending_raw_rows.clear();
            self.pending_count = 0;
        }
        Ok(())
    }

    /// Apply a committed causal depthwise 1D convolution (+ optional SiLU) over `raw`
    /// (`[bucket_rows, channels]`), persisting ONLY valid rows (`mask.is_valid`).
    ///
    /// `conv_weight` has shape `[channels, kernel_size]` (oldest tap `0` to current tap `kernel - 1`).
    pub fn apply_conv1d_committed(
        &mut self,
        raw: &[f32],
        conv_weight: &[f32],
        bucket_rows: usize,
        mask: RowMask<'_>,
        apply_silu: bool,
    ) -> DeltaNetResult<Vec<f32>> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::RoundAlreadyActive);
        }
        self.materialize()?;
        let valid_count = validate_conv_inputs(&self.spec, raw, conv_weight, bucket_rows, mask)?;
        let window = Arc::make_mut(&mut self.base_window);
        let out = eval_causal_conv1d_step_window(
            window,
            &self.spec,
            raw,
            conv_weight,
            bucket_rows,
            mask,
            apply_silu,
            None,
        );
        self.base_consumed_rows += valid_count;
        self.current_window = Arc::clone(&self.base_window);
        Ok(out)
    }

    /// Begin a tentative round, folding any prior committed pending rows into `base_window`.
    pub fn begin_round(&mut self) -> DeltaNetResult<usize> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::RoundAlreadyActive);
        }
        self.materialize()?;
        let start = self.base_consumed_rows;
        self.active_round_start = Some(start);
        Ok(start)
    }

    /// Evaluate a tentative causal depthwise 1D convolution (+ optional SiLU) inside an active
    /// round, recording ONLY valid pre-conv raw rows for exact rollback.
    pub fn apply_conv1d_tentative(
        &mut self,
        raw: &[f32],
        conv_weight: &[f32],
        bucket_rows: usize,
        mask: RowMask<'_>,
        apply_silu: bool,
    ) -> DeltaNetResult<Vec<f32>> {
        if self.active_round_start.is_none() {
            return Err(DeltaNetError::NoActiveRound);
        }
        let valid_count = validate_conv_inputs(&self.spec, raw, conv_weight, bucket_rows, mask)?;
        let available = self
            .spec
            .max_replay_width
            .saturating_sub(self.pending_count);
        if valid_count > available {
            return Err(DeltaNetError::ReplayCapacityExceeded {
                requested: valid_count,
                capacity: self.spec.max_replay_width,
                available,
            });
        }
        let window = Arc::make_mut(&mut self.current_window);
        let out = eval_causal_conv1d_step_window(
            window,
            &self.spec,
            raw,
            conv_weight,
            bucket_rows,
            mask,
            apply_silu,
            Some(&mut self.pending_raw_rows),
        );
        self.pending_count += valid_count;
        Ok(out)
    }

    /// Roll back the convolution history window to `target_consumed_rows` within `base..=current`.
    pub fn rollback_to(&mut self, target_consumed_rows: usize) -> DeltaNetResult<()> {
        let current = self.consumed_rows();
        if target_consumed_rows < self.base_consumed_rows || target_consumed_rows > current {
            return Err(DeltaNetError::RollbackOutOfRange {
                target: target_consumed_rows,
                base: self.base_consumed_rows,
                current,
            });
        }
        let keep_pending = target_consumed_rows - self.base_consumed_rows;
        let c = self.spec.channels;
        self.pending_count = keep_pending;
        self.pending_raw_rows.truncate(keep_pending * c);

        let keep_w = self.spec.keep_rows();
        if keep_w == 0 || keep_pending == 0 {
            self.current_window = Arc::clone(&self.base_window);
            return Ok(());
        }

        // Reconstruct the exact trailing `keep_w` rows from `concat(base_window, pending_raw_rows)`.
        let mut rebuilt = vec![0.0_f32; keep_w * c];
        if keep_pending >= keep_w {
            let start = (keep_pending - keep_w) * c;
            rebuilt.copy_from_slice(&self.pending_raw_rows[start..keep_pending * c]);
        } else {
            let from_base = keep_w - keep_pending;
            let base_start = (keep_w - from_base) * c;
            rebuilt[..from_base * c].copy_from_slice(&self.base_window[base_start..]);
            rebuilt[from_base * c..].copy_from_slice(&self.pending_raw_rows[..keep_pending * c]);
        }
        self.current_window = Arc::new(rebuilt);
        Ok(())
    }

    /// Commit `keep_valid_in_round` valid rows from the active round and promote into `base_window`.
    pub fn commit_round(&mut self, keep_valid_in_round: usize) -> DeltaNetResult<usize> {
        let Some(round_start) = self.active_round_start else {
            return Err(DeltaNetError::NoActiveRound);
        };
        let target = round_start + keep_valid_in_round;
        self.rollback_to(target)?;
        self.active_round_start = None;
        self.materialize()?;
        Ok(self.consumed_rows())
    }

    /// Abort the active round, restoring exact `base_window`.
    pub fn abort_round(&mut self) -> DeltaNetResult<usize> {
        let Some(round_start) = self.active_round_start else {
            return Err(DeltaNetError::NoActiveRound);
        };
        self.rollback_to(round_start)?;
        self.active_round_start = None;
        Ok(self.consumed_rows())
    }

    /// Capture an immutable checkpoint at the current committed cursor.
    pub fn checkpoint(&self) -> DeltaNetResult<ConvHistoryCheckpoint> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::UncommittedTentativeRound { op: "checkpoint" });
        }
        Ok(ConvHistoryCheckpoint {
            spec: self.spec,
            consumed_rows: self.consumed_rows(),
            window: Arc::clone(&self.current_window),
        })
    }

    /// Create an O(1) copy-on-write fork of this committed convolution history.
    pub fn fork(&self) -> DeltaNetResult<Self> {
        if self.active_round_start.is_some() {
            return Err(DeltaNetError::UncommittedTentativeRound { op: "fork" });
        }
        Ok(Self {
            spec: self.spec,
            base_window: Arc::clone(&self.base_window),
            base_consumed_rows: self.base_consumed_rows,
            pending_raw_rows: self.pending_raw_rows.clone(),
            pending_count: self.pending_count,
            current_window: Arc::clone(&self.current_window),
            active_round_start: None,
        })
    }
}

/// Evaluate causal depthwise 1D convolution over a pre-concatenated window
/// `window_and_inputs: [keep + n_rows, channels]` with `conv_weight: [channels, kernel_size]`,
/// returning `[n_rows, channels]` (stateless reference helper).
pub fn causal_depthwise_conv1d_f32(
    window_and_inputs: &[f32],
    conv_weight: &[f32],
    spec: &ConvHistorySpec,
    n_rows: usize,
    apply_silu: bool,
) -> DeltaNetResult<Vec<f32>> {
    spec.validate()?;
    let keep = spec.keep_rows();
    let c = spec.channels;
    let k = spec.kernel_size;
    let dil = spec.dilation;
    check_len(
        "window_and_inputs",
        window_and_inputs.len(),
        (keep + n_rows) * c,
    )?;
    check_len("conv_weight", conv_weight.len(), c * k)?;

    let mut out = vec![0.0_f32; n_rows * c];
    for t in 0..n_rows {
        let cur_idx = keep + t;
        for ch in 0..c {
            let w_ch = &conv_weight[ch * k..(ch + 1) * k];
            let mut acc = 0.0_f32;
            for (tap, &w_val) in w_ch.iter().enumerate() {
                let back = (k - 1 - tap) * dil;
                let src_row = cur_idx - back;
                acc += window_and_inputs[src_row * c + ch] * w_val;
            }
            out[t * c + ch] = if apply_silu { silu_f32(acc) } else { acc };
        }
    }
    Ok(out)
}

// ============================================================================
// Coupled Recurrent Layer State (`ConvHistoryState` + `DeltaNetState`)
// ============================================================================

/// Immutable coupled checkpoint for one Qwen3.5 GDN layer (convolution history + recurrent matrix).
#[derive(Debug, Clone, PartialEq)]
pub struct RecurrentLayerCheckpoint {
    pub layer_idx: usize,
    pub consumed_rows: usize,
    pub conv: ConvHistoryCheckpoint,
    pub delta_net: DeltaNetCheckpoint,
}

/// Coupled Qwen3.5 GDN recurrent layer state enforcing identical logical `consumed_rows` across
/// both [`ConvHistoryState`] and [`DeltaNetState`] at every commit, rollback, checkpoint, and fork.
#[derive(Debug, Clone)]
pub struct RecurrentLayerState {
    pub layer_idx: usize,
    pub conv: ConvHistoryState,
    pub delta_net: DeltaNetState,
}

impl RecurrentLayerState {
    /// Allocate a fresh coupled recurrent layer state at `consumed_rows == 0`.
    pub fn new(
        layer_idx: usize,
        conv_spec: ConvHistorySpec,
        delta_spec: DeltaNetSpec,
    ) -> DeltaNetResult<Self> {
        Ok(Self {
            layer_idx,
            conv: ConvHistoryState::new(conv_spec)?,
            delta_net: DeltaNetState::new(delta_spec)?,
        })
    }

    /// Restore from a coupled [`RecurrentLayerCheckpoint`].
    pub fn restore(cp: &RecurrentLayerCheckpoint) -> DeltaNetResult<Self> {
        if cp.conv.consumed_rows != cp.delta_net.consumed_rows
            || cp.conv.consumed_rows != cp.consumed_rows
        {
            return Err(DeltaNetError::CoupledCursorMismatch {
                conv_rows: cp.conv.consumed_rows,
                delta_rows: cp.delta_net.consumed_rows,
            });
        }
        Ok(Self {
            layer_idx: cp.layer_idx,
            conv: ConvHistoryState::restore(&cp.conv)?,
            delta_net: DeltaNetState::restore(&cp.delta_net)?,
        })
    }

    /// Verified logical consumed row count shared by both sub-states.
    pub fn consumed_rows(&self) -> DeltaNetResult<usize> {
        let c = self.conv.consumed_rows();
        let d = self.delta_net.consumed_rows();
        if c != d {
            return Err(DeltaNetError::CoupledCursorMismatch {
                conv_rows: c,
                delta_rows: d,
            });
        }
        Ok(c)
    }

    /// Begin a coupled tentative round on both convolution history and DeltaNet state.
    pub fn begin_round(&mut self) -> DeltaNetResult<usize> {
        let _ = self.consumed_rows()?;
        let c = self.conv.begin_round()?;
        match self.delta_net.begin_round() {
            Ok(d) if d == c => Ok(c),
            Ok(d) => {
                let _ = self.conv.abort_round();
                Err(DeltaNetError::CoupledCursorMismatch {
                    conv_rows: c,
                    delta_rows: d,
                })
            }
            Err(err) => {
                let _ = self.conv.abort_round();
                Err(err)
            }
        }
    }

    /// Commit `keep_valid_in_round` valid rows atomically across both sub-states.
    pub fn commit_round(&mut self, keep_valid_in_round: usize) -> DeltaNetResult<usize> {
        let c = self.conv.commit_round(keep_valid_in_round)?;
        let d = self.delta_net.commit_round(keep_valid_in_round)?;
        if c != d {
            return Err(DeltaNetError::CoupledCursorMismatch {
                conv_rows: c,
                delta_rows: d,
            });
        }
        Ok(c)
    }

    /// Abort the active tentative round atomically across both sub-states.
    pub fn abort_round(&mut self) -> DeltaNetResult<usize> {
        let c = self.conv.abort_round()?;
        let d = self.delta_net.abort_round()?;
        if c != d {
            return Err(DeltaNetError::CoupledCursorMismatch {
                conv_rows: c,
                delta_rows: d,
            });
        }
        Ok(c)
    }

    /// Roll back both sub-states atomically to `target_consumed_rows`.
    pub fn rollback_to(&mut self, target_consumed_rows: usize) -> DeltaNetResult<()> {
        self.conv.rollback_to(target_consumed_rows)?;
        self.delta_net.rollback_to(target_consumed_rows)?;
        Ok(())
    }

    /// Capture an immutable coupled checkpoint at the committed cursor.
    pub fn checkpoint(&self) -> DeltaNetResult<RecurrentLayerCheckpoint> {
        let consumed_rows = self.consumed_rows()?;
        Ok(RecurrentLayerCheckpoint {
            layer_idx: self.layer_idx,
            consumed_rows,
            conv: self.conv.checkpoint()?,
            delta_net: self.delta_net.checkpoint()?,
        })
    }

    /// Copy-on-write fork of this coupled recurrent layer state.
    pub fn fork(&self) -> DeltaNetResult<Self> {
        let _ = self.consumed_rows()?;
        Ok(Self {
            layer_idx: self.layer_idx,
            conv: self.conv.fork()?,
            delta_net: self.delta_net.fork()?,
        })
    }
}

// ============================================================================
// CUDA Dispatch Plan & Launch Builders (`ggml_gdn` + `ggml_ssm_conv`)
// ============================================================================

/// Backend-neutral validated launch plan for dispatching Gated DeltaNet to the unmodified
/// upstream `ggml/src/ggml-cuda/gated_delta_net.cu` kernel (`strassen_ggml_gdn`).
///
/// Crucially sets `n_tokens = valid_rows` (NOT `bucket_rows`) so execution padding rows inside
/// a padded bucket never enter `gated_delta_net.cu` and never decay or mutate `state_out`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaNetCudaPlan {
    pub s_v: i32,
    pub h_v: i32,
    pub h_qk: i32,
    pub n_tokens: i32,
    pub n_seqs: i32,
    pub rq3: i32,
    pub sq1: i64,
    pub sq2: i64,
    pub sq3: i64,
    pub sv1: i64,
    pub sv2: i64,
    pub sv3: i64,
    pub sb1: i64,
    pub sb2: i64,
    pub sb3: i64,
    pub scale: f32,
    pub allow_mma_prefill: bool,
}

impl DeltaNetCudaPlan {
    /// Build a validated single-sequence CUDA launch plan for `bucket_rows` masked by `mask`.
    ///
    /// Returns `Ok(None)` when `valid_rows == 0` (caller must copy `state_in -> state_out`
    /// without launching the kernel so state is untouched).
    /// Refuses non-prefix masks or unsupported `head_dim` (`!= 16|32|64|128`) loudly rather than
    /// silently mutating state on padded rows.
    pub fn single_sequence(
        spec: &DeltaNetSpec,
        bucket_rows: usize,
        mask: RowMask<'_>,
        allow_mma_prefill: bool,
    ) -> DeltaNetResult<Option<Self>> {
        spec.validate()?;
        if !matches!(spec.head_dim, 16 | 32 | 64 | 128) {
            return Err(DeltaNetError::CudaDispatchRefused(format!(
                "ggml_gdn supports head_dim in {{16, 32, 64, 128}}, got {}",
                spec.head_dim
            )));
        }
        let Some(valid_rows) = mask.contiguous_prefix_len(bucket_rows)? else {
            return Err(DeltaNetError::CudaDispatchRefused(
                "non-contiguous valid-row mask must be split or compacted before ggml_gdn launch"
                    .into(),
            ));
        };
        if valid_rows == 0 {
            return Ok(None);
        }
        let s_v = to_i32_checked(spec.head_dim, "head_dim")?;
        let h_v = to_i32_checked(spec.num_v_heads, "num_v_heads")?;
        let h_qk = to_i32_checked(spec.num_k_heads, "num_k_heads")?;
        let n_tokens = to_i32_checked(valid_rows, "valid_rows")?;
        let d = spec.head_dim as i64;
        let hk = spec.num_k_heads as i64;
        let hv = spec.num_v_heads as i64;
        let cap = bucket_rows as i64;

        Ok(Some(Self {
            s_v,
            h_v,
            h_qk,
            n_tokens,
            n_seqs: 1,
            rq3: 1,
            sq1: d,
            sq2: hk * d,
            sq3: cap * hk * d,
            sv1: d,
            sv2: hv * d,
            sv3: cap * hv * d,
            sb1: 1,
            sb2: hv,
            sb3: cap * hv,
            scale: spec.readout_scale(),
            allow_mma_prefill: allow_mma_prefill && spec.head_dim == 128 && valid_rows > 1,
        }))
    }

    /// Construct the safe `cuda_ffi::GgmlGdnLaunch` descriptor for device pointers.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn to_ggml_launch(
        self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        g: CuDevicePtr,
        beta: CuDevicePtr,
        state_in: CuDevicePtr,
        dst: CuDevicePtr,
        state_out: CuDevicePtr,
    ) -> GgmlGdnLaunch {
        GgmlGdnLaunch {
            q,
            k,
            v,
            g,
            beta,
            state_in,
            dst,
            state_out,
            sq1: self.sq1,
            sq2: self.sq2,
            sq3: self.sq3,
            sv1: self.sv1,
            sv2: self.sv2,
            sv3: self.sv3,
            sb1: self.sb1,
            sb2: self.sb2,
            sb3: self.sb3,
            scale: self.scale,
            s_v: self.s_v,
            h_v: self.h_v,
            h_qk: self.h_qk,
            n_tokens: self.n_tokens,
            n_seqs: self.n_seqs,
            rq3: self.rq3,
            kda: false,
            allow_mma_prefill: self.allow_mma_prefill,
        }
    }
}

/// Backend-neutral validated launch plan for dispatching causal depthwise Conv1d (`dilation == 1`)
/// to unmodified upstream `ggml/src/ggml-cuda/ssm-conv.cu` (`strassen_ggml_ssm_conv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmConvCudaPlan {
    pub nc: i32,
    pub nr: i32,
    pub n_t: i32,
    pub n_s: i32,
    pub src0_nb0: i32,
    pub src0_nb1: i32,
    pub src0_nb2: i32,
    pub src1_nb1: i32,
    pub dst_nb0: i32,
    pub dst_nb1: i32,
    pub dst_nb2: i32,
    pub apply_silu: bool,
}

impl SsmConvCudaPlan {
    /// Build a validated single-sequence `ssm_conv` CUDA launch plan over ONLY valid prefix rows.
    pub fn single_sequence(
        spec: &ConvHistorySpec,
        bucket_rows: usize,
        mask: RowMask<'_>,
        apply_silu: bool,
    ) -> DeltaNetResult<Option<Self>> {
        spec.validate()?;
        if spec.dilation != 1 {
            return Err(DeltaNetError::CudaDispatchRefused(format!(
                "ggml_ssm_conv requires dilation == 1 (got {}); route dilated conv1d through dilated_causal_conv1d_silu_f32",
                spec.dilation
            )));
        }
        if !matches!(spec.kernel_size, 2 | 3 | 4 | 5 | 7 | 9 | 15) {
            return Err(DeltaNetError::CudaDispatchRefused(format!(
                "ggml_ssm_conv unsupported kernel_size={} (supported: 2, 3, 4, 5, 7, 9, 15)",
                spec.kernel_size
            )));
        }
        if !spec.channels.is_multiple_of(128) {
            return Err(DeltaNetError::CudaDispatchRefused(format!(
                "ggml_ssm_conv requires channels divisible by 128, got {}",
                spec.channels
            )));
        }
        let Some(valid_rows) = mask.contiguous_prefix_len(bucket_rows)? else {
            return Err(DeltaNetError::CudaDispatchRefused(
                "non-contiguous valid-row mask must be split or compacted before ggml_ssm_conv launch"
                    .into(),
            ));
        };
        if valid_rows == 0 {
            return Ok(None);
        }
        let nc = to_i32_checked(spec.kernel_size, "kernel_size")?;
        let nr = to_i32_checked(spec.channels, "channels")?;
        let n_t = to_i32_checked(valid_rows, "valid_rows")?;
        let total_t = spec.kernel_size - 1 + valid_rows;
        Ok(Some(Self {
            nc,
            nr,
            n_t,
            n_s: 1,
            src0_nb0: 4,
            src0_nb1: to_i32_checked(total_t * 4, "src0_nb1")?,
            src0_nb2: to_i32_checked(spec.channels * total_t * 4, "src0_nb2")?,
            src1_nb1: to_i32_checked(spec.kernel_size * 4, "src1_nb1")?,
            dst_nb0: 4,
            dst_nb1: to_i32_checked(spec.channels * 4, "dst_nb1")?,
            dst_nb2: to_i32_checked(valid_rows * spec.channels * 4, "dst_nb2")?,
            apply_silu,
        }))
    }

    /// Construct the safe `cuda_ffi::GgmlSsmConvLaunch` descriptor for device pointers.
    #[cfg(feature = "cuda")]
    pub fn to_ggml_launch(
        self,
        src0: CuDevicePtr,
        src1: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        dst: CuDevicePtr,
    ) -> GgmlSsmConvLaunch {
        GgmlSsmConvLaunch {
            src0,
            src1,
            bias,
            dst,
            src0_nb0: self.src0_nb0,
            src0_nb1: self.src0_nb1,
            src0_nb2: self.src0_nb2,
            src1_nb1: self.src1_nb1,
            dst_nb0: self.dst_nb0,
            dst_nb1: self.dst_nb1,
            dst_nb2: self.dst_nb2,
            nc: self.nc,
            nr: self.nr,
            n_t: self.n_t,
            n_s: self.n_s,
            apply_silu: self.apply_silu,
        }
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn check_len(name: &'static str, got: usize, expected: usize) -> DeltaNetResult<()> {
    if got != expected {
        return Err(DeltaNetError::LengthMismatch {
            name,
            got,
            expected,
        });
    }
    Ok(())
}

#[inline]
fn check_finite(name: &'static str, slice: &[f32], base_offset: usize) -> DeltaNetResult<()> {
    for (i, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(DeltaNetError::NonFiniteInput {
                name,
                index: base_offset + i,
            });
        }
    }
    Ok(())
}

#[inline]
fn to_i32_checked(value: usize, name: &'static str) -> DeltaNetResult<i32> {
    i32::try_from(value).map_err(|_| {
        DeltaNetError::CudaDispatchRefused(format!("{name} ({value}) exceeds i32::MAX"))
    })
}

fn validate_conv_inputs(
    spec: &ConvHistorySpec,
    raw: &[f32],
    conv_weight: &[f32],
    bucket_rows: usize,
    mask: RowMask<'_>,
) -> DeltaNetResult<usize> {
    spec.validate()?;
    let valid_count = mask.validate_and_count(bucket_rows)?;
    check_len("raw", raw.len(), bucket_rows * spec.channels)?;
    check_len(
        "conv_weight",
        conv_weight.len(),
        spec.channels * spec.kernel_size,
    )?;
    check_finite("conv_weight", conv_weight, 0)?;
    let c = spec.channels;
    for row in 0..bucket_rows {
        if mask.is_valid(row) {
            check_finite("raw", &raw[row * c..(row + 1) * c], row * c)?;
        }
    }
    Ok(valid_count)
}

#[allow(clippy::too_many_arguments)]
fn eval_causal_conv1d_step_window(
    window: &mut [f32],
    spec: &ConvHistorySpec,
    raw: &[f32],
    conv_weight: &[f32],
    bucket_rows: usize,
    mask: RowMask<'_>,
    apply_silu: bool,
    mut record_valid_raw: Option<&mut Vec<f32>>,
) -> Vec<f32> {
    let c = spec.channels;
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let keep = spec.keep_rows();
    let mut out = vec![0.0_f32; bucket_rows * c];

    for row in 0..bucket_rows {
        if !mask.is_valid(row) {
            continue;
        }
        let raw_row = &raw[row * c..(row + 1) * c];
        let out_row = &mut out[row * c..(row + 1) * c];

        for ch in 0..c {
            let w_ch = &conv_weight[ch * k..(ch + 1) * k];
            let mut acc = 0.0_f32;
            for (tap, &w_val) in w_ch.iter().enumerate() {
                let sample = if tap + 1 == k {
                    raw_row[ch]
                } else {
                    let back = (k - 1 - tap) * dil;
                    let hist_idx = keep - back;
                    window[hist_idx * c + ch]
                };
                acc += sample * w_val;
            }
            out_row[ch] = if apply_silu { silu_f32(acc) } else { acc };
        }

        // Persist ONLY valid pre-conv raw rows into the sliding history window.
        if let Some(log) = record_valid_raw.as_deref_mut() {
            log.extend_from_slice(raw_row);
        }
        if keep > 0 {
            if keep > 1 {
                window.copy_within(c..keep * c, 0);
            }
            window[(keep - 1) * c..keep * c].copy_from_slice(raw_row);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_vec(seed: usize, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let raw = ((seed * 131 + i * 37 + 19) % 101) as f32 - 50.0;
                raw * scale
            })
            .collect()
    }

    fn make_gdn_inputs(
        spec: &DeltaNetSpec,
        rows: usize,
        seed: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let q_raw = deterministic_vec(seed + 1, rows * spec.key_width(), 0.05);
        let k_raw = deterministic_vec(seed + 2, rows * spec.key_width(), 0.05);
        let q = l2_norm_per_head_f32(&q_raw, rows, spec.num_k_heads, spec.head_dim, 1e-6).unwrap();
        let k = l2_norm_per_head_f32(&k_raw, rows, spec.num_k_heads, spec.head_dim, 1e-6).unwrap();
        let v = deterministic_vec(seed + 3, rows * spec.value_width(), 0.04);
        let alpha = deterministic_vec(seed + 4, rows * spec.num_v_heads, 0.03);
        let ssm_a = vec![-0.35_f32; spec.num_v_heads];
        let dt_bias = vec![0.2_f32; spec.num_v_heads];
        let g = gdn_decay_gate_f32(&alpha, &ssm_a, &dt_bias, rows, spec.num_v_heads).unwrap();
        let beta_raw = deterministic_vec(seed + 5, rows * spec.num_v_heads, 0.04);
        let beta: Vec<f32> = beta_raw.into_iter().map(sigmoid_f32).collect();
        (q, k, v, g, beta)
    }

    #[test]
    fn head_mapping_uses_h_mod_hk_and_exact_delta_net_formula() {
        // Hk = 2, Hv = 4 -> value head h uses h % 2 (h=0->0, h=1->1, h=2->0, h=3->1).
        let spec = DeltaNetSpec::new(2, 4, 4, 8).unwrap();
        assert_eq!(spec.key_head_for(0), 0);
        assert_eq!(spec.key_head_for(1), 1);
        assert_eq!(spec.key_head_for(2), 0);
        assert_eq!(spec.key_head_for(3), 1);

        let mut state = vec![0.0_f32; spec.state_len()];
        // Give k head 0 = [1,0,0,0], k head 1 = [0,1,0,0]; same for q.
        let q = vec![
            1.0, 0.0, 0.0, 0.0, // hk=0
            0.0, 1.0, 0.0, 0.0, // hk=1
        ];
        let k = q.clone();
        let v = vec![
            1.0, 2.0, 3.0, 4.0, // hv=0 -> hk=0
            5.0, 6.0, 7.0, 8.0, // hv=1 -> hk=1
            9.0, 10.0, 11.0, 12.0, // hv=2 -> hk=0
            13.0, 14.0, 15.0, 16.0, // hv=3 -> hk=1
        ];
        let g = vec![0.0, 0.0, 0.0, 0.0]; // exp(0) = 1
        let beta = vec![1.0, 1.0, 1.0, 1.0];
        let inputs = DeltaNetBatchInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            bucket_rows: 1,
            mask: RowMask::ValidPrefix(1),
        };
        let y = delta_net_forward_f32(&mut state, &spec, &inputs).unwrap();
        // With S=0, beta=1, q=k unit vector, y = (S'^T q)/sqrt(4) = v / 2.
        for (got, &v_val) in y.iter().zip(v.iter()) {
            assert!((*got - v_val * 0.5).abs() < 1e-6);
        }
        // Check hv=2 wrote row 0 (hk=0), NOT row 1 (which hv / (Hv/Hk) = 1 would have done!).
        let s_hv2 = &state[2 * 16..3 * 16];
        assert_eq!(&s_hv2[0..4], &[9.0, 10.0, 11.0, 12.0]);
        assert_eq!(&s_hv2[4..8], &[0.0, 0.0, 0.0, 0.0]);
        // Check hv=1 wrote row 1 (hk=1), NOT row 0!
        let s_hv1 = &state[16..32];
        assert_eq!(&s_hv1[0..4], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&s_hv1[4..8], &[5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn padded_13_in_16_bucket_never_mutates_gdn_or_conv_state() {
        // Codex concrete trace row 1: 13 valid prompt rows inside a 16-row execution bucket.
        let delta_spec = DeltaNetSpec::new(2, 4, 8, 5).unwrap();
        let channels = 2 * delta_spec.key_width() + delta_spec.value_width();
        let conv_spec = ConvHistorySpec::new(channels, 4, 1, 5).unwrap();

        let (q16, k16, v16, g16, b16) = make_gdn_inputs(&delta_spec, 16, 10);
        let raw16 = deterministic_vec(99, 16 * channels, 0.07);
        let conv_w = deterministic_vec(77, channels * 4, 0.1);

        // Unpadded exact 13-row reference.
        let mut ref_layer = RecurrentLayerState::new(0, conv_spec, delta_spec).unwrap();
        let ref_conv = ref_layer
            .conv
            .apply_conv1d_committed(
                &raw16[..13 * channels],
                &conv_w,
                13,
                RowMask::ValidPrefix(13),
                true,
            )
            .unwrap();
        let ref_gdn = ref_layer
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q16[..13 * delta_spec.key_width()],
                k: &k16[..13 * delta_spec.key_width()],
                v: &v16[..13 * delta_spec.value_width()],
                g: &g16[..13 * delta_spec.num_v_heads],
                beta: &b16[..13 * delta_spec.num_v_heads],
                bucket_rows: 13,
                mask: RowMask::ValidPrefix(13),
            })
            .unwrap();

        // Padded 16-row bucket with nonzero garbage/NaN-free values in rows 13..16 and ValidPrefix(13).
        let mut pad_layer = RecurrentLayerState::new(0, conv_spec, delta_spec).unwrap();
        let pad_conv = pad_layer
            .conv
            .apply_conv1d_committed(&raw16, &conv_w, 16, RowMask::ValidPrefix(13), true)
            .unwrap();
        let pad_gdn = pad_layer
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

        // Also test via explicit ordinals [0..13, -1, -1, -1].
        let ordinals = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, -1, -1];
        let mut ord_layer = RecurrentLayerState::new(0, conv_spec, delta_spec).unwrap();
        let _ = ord_layer
            .conv
            .apply_conv1d_committed(&raw16, &conv_w, 16, RowMask::Ordinals(&ordinals), true)
            .unwrap();
        let _ = ord_layer
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q16,
                k: &k16,
                v: &v16,
                g: &g16,
                beta: &b16,
                bucket_rows: 16,
                mask: RowMask::Ordinals(&ordinals),
            })
            .unwrap();

        assert_eq!(ref_layer.consumed_rows().unwrap(), 13);
        assert_eq!(pad_layer.consumed_rows().unwrap(), 13);
        assert_eq!(ord_layer.consumed_rows().unwrap(), 13);

        // Bit-exact recurrent matrix S and convolution history window!
        assert_eq!(
            pad_layer.delta_net.state_slice(),
            ref_layer.delta_net.state_slice()
        );
        assert_eq!(
            ord_layer.delta_net.state_slice(),
            ref_layer.delta_net.state_slice()
        );
        assert_eq!(pad_layer.conv.window_slice(), ref_layer.conv.window_slice());
        assert_eq!(ord_layer.conv.window_slice(), ref_layer.conv.window_slice());

        // Outputs on rows 0..13 match bit-for-bit; padded rows 13..16 are strictly zeroed.
        assert_eq!(&pad_conv[..13 * channels], &ref_conv[..]);
        assert!(pad_conv[13 * channels..].iter().all(|&v| v == 0.0));
        assert_eq!(&pad_gdn[..13 * delta_spec.value_width()], &ref_gdn[..]);
        assert!(
            pad_gdn[13 * delta_spec.value_width()..]
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn speculative_rollback_and_abort_match_serial_replay_bit_for_bit_for_0_to_4_matches() {
        let delta_spec = DeltaNetSpec::new(2, 4, 8, 5).unwrap();
        let channels = 2 * delta_spec.key_width() + delta_spec.value_width();
        let conv_spec = ConvHistorySpec::new(channels, 4, 1, 5).unwrap();
        let conv_w = deterministic_vec(31, channels * 4, 0.08);

        // Prefill 13 rows + 5 verify rows [a, d1, d2, d3, d4] = 18 total rows.
        let (q18, k18, v18, g18, b18) = make_gdn_inputs(&delta_spec, 18, 200);
        let raw18 = deterministic_vec(210, 18 * channels, 0.05);

        let kw = delta_spec.key_width();
        let vw = delta_spec.value_width();
        let hv = delta_spec.num_v_heads;

        // Build base state after 13 prompt rows.
        let mut base = RecurrentLayerState::new(0, conv_spec, delta_spec).unwrap();
        base.conv
            .apply_conv1d_committed(
                &raw18[..13 * channels],
                &conv_w,
                13,
                RowMask::ValidPrefix(13),
                true,
            )
            .unwrap();
        base.delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q18[..13 * kw],
                k: &k18[..13 * kw],
                v: &v18[..13 * vw],
                g: &g18[..13 * hv],
                beta: &b18[..13 * hv],
                bucket_rows: 13,
                mask: RowMask::ValidPrefix(13),
            })
            .unwrap();
        let pre_round_cp = base.checkpoint().unwrap();

        // Test abort (keep 0) and every acceptance count j in 0..=4 (keep 1 + j rows: 1..=5).
        for keep_in_round in 0..=5usize {
            let mut spec_state = RecurrentLayerState::restore(&pre_round_cp).unwrap();
            assert_eq!(spec_state.begin_round().unwrap(), 13);

            // Tentatively consume all 5 rows [a, d1, d2, d3, d4].
            spec_state
                .conv
                .apply_conv1d_tentative(
                    &raw18[13 * channels..18 * channels],
                    &conv_w,
                    5,
                    RowMask::ValidPrefix(5),
                    true,
                )
                .unwrap();
            spec_state
                .delta_net
                .apply_tentative(&DeltaNetBatchInputs {
                    q: &q18[13 * kw..18 * kw],
                    k: &k18[13 * kw..18 * kw],
                    v: &v18[13 * vw..18 * vw],
                    g: &g18[13 * hv..18 * hv],
                    beta: &b18[13 * hv..18 * hv],
                    bucket_rows: 5,
                    mask: RowMask::ValidPrefix(5),
                })
                .unwrap();

            // Cannot checkpoint or fork while uncommitted tentative round is active.
            assert!(matches!(
                spec_state.checkpoint(),
                Err(DeltaNetError::UncommittedTentativeRound { .. })
            ));
            assert!(matches!(
                spec_state.fork(),
                Err(DeltaNetError::UncommittedTentativeRound { .. })
            ));

            if keep_in_round == 0 {
                assert_eq!(spec_state.abort_round().unwrap(), 13);
            } else {
                assert_eq!(
                    spec_state.commit_round(keep_in_round).unwrap(),
                    13 + keep_in_round
                );
            }

            // Build independent serial oracle over exact `13 + keep_in_round` tokens one by one.
            let total_kept = 13 + keep_in_round;
            let mut serial = RecurrentLayerState::new(0, conv_spec, delta_spec).unwrap();
            for t in 0..total_kept {
                serial
                    .conv
                    .apply_conv1d_committed(
                        &raw18[t * channels..(t + 1) * channels],
                        &conv_w,
                        1,
                        RowMask::ValidPrefix(1),
                        true,
                    )
                    .unwrap();
                serial
                    .delta_net
                    .apply_committed(&DeltaNetBatchInputs {
                        q: &q18[t * kw..(t + 1) * kw],
                        k: &k18[t * kw..(t + 1) * kw],
                        v: &v18[t * vw..(t + 1) * vw],
                        g: &g18[t * hv..(t + 1) * hv],
                        beta: &b18[t * hv..(t + 1) * hv],
                        bucket_rows: 1,
                        mask: RowMask::ValidPrefix(1),
                    })
                    .unwrap();
            }

            assert_eq!(spec_state.consumed_rows().unwrap(), total_kept);
            assert_eq!(
                spec_state.conv.window_slice(),
                serial.conv.window_slice(),
                "conv history must be bit-exact to serial replay for keep_in_round={keep_in_round}"
            );
            assert_eq!(
                spec_state.delta_net.state_slice(),
                serial.delta_net.state_slice(),
                "GDN state S must be bit-exact to serial replay for keep_in_round={keep_in_round}"
            );
        }
    }

    #[test]
    fn cow_fork_isolates_parent_and_child_writes() {
        let delta_spec = DeltaNetSpec::new(2, 4, 8, 5).unwrap();
        let channels = 2 * delta_spec.key_width() + delta_spec.value_width();
        let conv_spec = ConvHistorySpec::new(channels, 4, 1, 5).unwrap();
        let conv_w = deterministic_vec(51, channels * 4, 0.06);

        let (q, k, v, g, b) = make_gdn_inputs(&delta_spec, 6, 400);
        let raw = deterministic_vec(410, 6 * channels, 0.04);
        let kw = delta_spec.key_width();
        let vw = delta_spec.value_width();
        let hv = delta_spec.num_v_heads;

        let mut parent = RecurrentLayerState::new(0, conv_spec, delta_spec).unwrap();
        parent
            .conv
            .apply_conv1d_committed(
                &raw[..4 * channels],
                &conv_w,
                4,
                RowMask::ValidPrefix(4),
                true,
            )
            .unwrap();
        parent
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q[..4 * kw],
                k: &k[..4 * kw],
                v: &v[..4 * vw],
                g: &g[..4 * hv],
                beta: &b[..4 * hv],
                bucket_rows: 4,
                mask: RowMask::ValidPrefix(4),
            })
            .unwrap();

        let mut child = parent.fork().unwrap();
        let snap_s = parent.delta_net.state_slice().to_vec();
        let snap_w = parent.conv.window_slice().to_vec();

        // Advance child with row 4 and parent with row 5 — neither may mutate the other.
        child
            .conv
            .apply_conv1d_committed(
                &raw[4 * channels..5 * channels],
                &conv_w,
                1,
                RowMask::ValidPrefix(1),
                true,
            )
            .unwrap();
        child
            .delta_net
            .apply_committed(&DeltaNetBatchInputs {
                q: &q[4 * kw..5 * kw],
                k: &k[4 * kw..5 * kw],
                v: &v[4 * vw..5 * vw],
                g: &g[4 * hv..5 * hv],
                beta: &b[4 * hv..5 * hv],
                bucket_rows: 1,
                mask: RowMask::ValidPrefix(1),
            })
            .unwrap();

        assert_eq!(parent.consumed_rows().unwrap(), 4);
        assert_eq!(parent.delta_net.state_slice(), snap_s.as_slice());
        assert_eq!(parent.conv.window_slice(), snap_w.as_slice());
        assert_ne!(
            child.delta_net.state_slice(),
            parent.delta_net.state_slice()
        );
        assert_ne!(child.conv.window_slice(), parent.conv.window_slice());
    }

    #[test]
    fn cuda_plans_gate_on_valid_prefix_and_refuse_non_contiguous_holes() {
        let spec = DeltaNetSpec::new(16, 32, 128, 5).unwrap();
        let plan = DeltaNetCudaPlan::single_sequence(&spec, 16, RowMask::ValidPrefix(13), true)
            .unwrap()
            .expect("non-empty prefix must produce a launch plan");
        assert_eq!(plan.n_tokens, 13);
        assert_eq!(plan.sq3, 16 * 16 * 128);
        assert_eq!(plan.sv3, 16 * 32 * 128);
        assert_eq!(plan.sb3, 16 * 32);
        assert!(plan.allow_mma_prefill);

        // Zero valid rows -> None (skip launch, zero state mutation).
        assert!(
            DeltaNetCudaPlan::single_sequence(&spec, 16, RowMask::ValidPrefix(0), true)
                .unwrap()
                .is_none()
        );

        // Non-contiguous hole [0, -1, 1] -> loud refusal.
        let hole = [0, -1, 1];
        assert!(matches!(
            DeltaNetCudaPlan::single_sequence(&spec, 3, RowMask::Ordinals(&hole), true),
            Err(DeltaNetError::CudaDispatchRefused(_))
        ));

        let conv_spec = ConvHistorySpec::new(256, 4, 1, 5).unwrap();
        let conv_plan =
            SsmConvCudaPlan::single_sequence(&conv_spec, 16, RowMask::ValidPrefix(13), true)
                .unwrap()
                .expect("valid ssm_conv plan");
        assert_eq!(conv_plan.n_t, 13);
        assert_eq!(conv_plan.nc, 4);
        assert_eq!(conv_plan.nr, 256);
    }
}
