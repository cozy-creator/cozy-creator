//! Unified diffusion / flow-matching sampler library (`strassen::author::sampler`, `cr-435`,
//! `cr-428`, `API-REVISION` A1–A4).
//!
//! Provides:
//! - A1 data-bound steps ([`StepInfo`], [`Step`]) so changing `sigma`, `sigma_next`, `dt`,
//!   `timestep`, and named table rows NEVER re-records or recompiles the graph.
//! - A2 joint on-device guidance ([`Guided`], [`Guidance`], [`Interval`], [`Branches`], [`Preds`])
//!   with 100% on-device [`Guidance::apply_op`] (`Cfg`, `CfgZeroStar`, `Apg` — zero host readbacks).
//! - A3 sampler library ([`Sampler`], [`SamplerKind`], [`Grid`], [`Truncation`], [`Prediction`],
//!   [`Sampler::step_op`], [`Sampler::integrate_op`], [`Sampler::history`]).
//! - A4 deterministic noise declarations ([`Rng`], [`NoiseKey`], [`NoiseSpec`], [`NoiseStream`]).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::author::facade::{Request, Tensor};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, InputRecorder, Value};
use crate::author::noise::{NoiseSpec, NoiseStream};
use crate::author::ops::Ops;
use crate::exec::graph::{DType, TensorDesc, ValId};

const PROJ_EPS: f64 = 1e-8;
const L2_NORM_EPS: f32 = 1e-6;

fn err_op(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail: detail.into(),
    }
}

fn err_shape(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidShape {
        op: op.into(),
        detail: detail.into(),
    }
}

// ============================================================================
// A2 · Joint Guidance Types
// ============================================================================

/// Active step interval for [`Guided`] conditioning (`API-REVISION` A2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "interval", rename_all = "snake_case")]
pub enum Interval {
    Always,
    Sigma { lo: f32, hi: f32 },
    Steps(Range<u32>),
}

impl Interval {
    #[inline]
    pub fn contains(&self, step: &StepInfo) -> bool {
        match self {
            Self::Always => true,
            Self::Sigma { lo, hi } => step.sigma >= *lo && step.sigma <= *hi,
            Self::Steps(range) => u32::try_from(step.index).is_ok_and(|idx| range.contains(&idx)),
        }
    }

    pub fn validate(&self) -> AuthorResult<()> {
        match self {
            Self::Always | Self::Steps(_) => Ok(()),
            Self::Sigma { lo, hi } => {
                if lo.is_finite() && hi.is_finite() && lo <= hi {
                    Ok(())
                } else {
                    Err(err_op(
                        "Interval",
                        format!("invalid sigma interval [{lo}, {hi}]"),
                    ))
                }
            }
        }
    }
}

/// Classifier-Free Guidance strategy applied on device to joint predictions (`API-REVISION` A2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Guidance {
    Cfg {
        scale: f32,
    },
    Apg {
        scale: f32,
        momentum: f32,
        norm_threshold: f32,
    },
    CfgZeroStar {
        scale: f32,
        zero_init_steps: u32,
    },
}

impl Guidance {
    #[inline]
    pub const fn is_zero_init_step(&self, step_index: usize) -> bool {
        matches!(self, Self::CfgZeroStar { zero_init_steps, .. } if step_index < (*zero_init_steps as usize))
    }

    pub fn validate(&self) -> AuthorResult<()> {
        let ok = match *self {
            Self::Cfg { scale } | Self::CfgZeroStar { scale, .. } => scale.is_finite(),
            Self::Apg {
                scale,
                momentum,
                norm_threshold,
            } => {
                scale.is_finite()
                    && momentum.is_finite()
                    && norm_threshold.is_finite()
                    && norm_threshold >= 0.0
            }
        };
        if ok {
            Ok(())
        } else {
            Err(err_op("Guidance", format!("invalid guidance: {self:?}")))
        }
    }

    /// Record 100% on-device FP32 guidance for `Cfg`, `CfgZeroStar`, and `Apg` (`API-REVISION` A2).
    ///
    /// Uses only CUDA-bound device primitives (`subtract`, `add`, `scale_by`, `l2_normalize_rows`,
    /// `bmm_nt`, `relu`) with ZERO host readbacks. Returns `(guided_pred, next_apg_momentum)`.
    pub fn apply_op<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        p: Preds<'g>,
        momentum: Option<Value<'g>>,
    ) -> AuthorResult<(Value<'g>, Option<Value<'g>>)> {
        self.validate()?;
        if !st.guided() {
            if p.uncond.is_some() {
                return Err(err_op(
                    "Guidance::apply_op",
                    "unguided step received unexpected uncond prediction",
                ));
            }
            return Ok((p.cond, momentum));
        }

        match *self {
            Self::Cfg { scale } => {
                let u = p.uncond.ok_or_else(|| {
                    err_op(
                        "Guidance::apply_op",
                        "guided Cfg step requires uncond prediction",
                    )
                })?;
                check_same_shape(ops, p.cond, u, "Guidance::apply_op")?;
                let ((c, dt), (u, _)) = (to_f32_op(ops, p.cond)?, to_f32_op(ops, u)?);
                let diff = ops.subtract(c, u)?;
                let scaled = scale_with_step_or_const(ops, st, diff, "__guidance_scale", scale)?;
                let out = ops.add(u, scaled)?;
                Ok((from_f32_op(ops, out, dt)?, momentum))
            }
            Self::CfgZeroStar {
                scale,
                zero_init_steps,
            } => {
                if zero_init_steps > 0 && st.is_zero_init(zero_init_steps) {
                    return Ok((ops.scale(p.cond, 0.0)?, momentum));
                }
                let u = p.uncond.ok_or_else(|| {
                    err_op(
                        "Guidance::apply_op",
                        "guided CfgZeroStar step requires uncond prediction",
                    )
                })?;
                check_same_shape(ops, p.cond, u, "Guidance::apply_op")?;
                let orig_desc = ops.desc(p.cond)?;
                let n = orig_desc.numel()?;
                let (batch_dim, item_numel) = if orig_desc.shape.len() <= 1 {
                    (1usize, n)
                } else {
                    let b = orig_desc.shape[0];
                    (b, n / b)
                };
                let ((c, dt), (u, _)) = (to_f32_op(ops, p.cond)?, to_f32_op(ops, u)?);
                let c_row = ops.reshape(c, [batch_dim, 1, item_numel])?;
                let u_row = ops.reshape(u, [batch_dim, 1, item_numel])?;
                let u_hat = ops.l2_normalize_rows(u_row, L2_NORM_EPS)?;
                let dot_uhat = ops.bmm_nt(c_row, u_hat)?;
                let dot_exp = ops.expand(dot_uhat, &[batch_dim, 1, item_numel])?;
                let proj_row = ops.mul(u_hat, dot_exp)?;
                let proj = ops.reshape(proj_row, orig_desc.shape.clone())?;
                // s* * u + scale * (c - s* * u) == scale * (c - proj) + proj
                let diff = ops.subtract(c, proj)?;
                let scaled = scale_with_step_or_const(ops, st, diff, "__guidance_scale", scale)?;
                let out = ops.add(scaled, proj)?;
                Ok((from_f32_op(ops, out, dt)?, momentum))
            }
            Self::Apg {
                scale,
                momentum: mom_coeff,
                norm_threshold,
            } => {
                let u = p.uncond.ok_or_else(|| {
                    err_op(
                        "Guidance::apply_op",
                        "guided Apg step requires uncond prediction",
                    )
                })?;
                check_same_shape(ops, p.cond, u, "Guidance::apply_op")?;
                let orig_desc = ops.desc(p.cond)?;
                let n = orig_desc.numel()?;
                let (batch_dim, item_numel) = if orig_desc.shape.len() <= 1 {
                    (1usize, n)
                } else {
                    let b = orig_desc.shape[0];
                    (b, n / b)
                };
                let ((c, dt), (u, _)) = (to_f32_op(ops, p.cond)?, to_f32_op(ops, u)?);
                let mut diff = ops.subtract(c, u)?;

                let next_momentum = if mom_coeff != 0.0 {
                    if let Some(prev_avg) = momentum {
                        check_same_shape(
                            ops,
                            p.cond,
                            prev_avg,
                            "Guidance::apply_op(apg_momentum)",
                        )?;
                        let (prev_f32, _) = to_f32_op(ops, prev_avg)?;
                        let scaled_prev = scale_with_step_or_const(
                            ops,
                            st,
                            prev_f32,
                            "__apg_momentum",
                            mom_coeff,
                        )?;
                        let updated = ops.add(diff, scaled_prev)?;
                        diff = updated;
                        Some(updated)
                    } else {
                        Some(diff)
                    }
                } else {
                    momentum
                };

                if norm_threshold > 0.0 {
                    let d_row = ops.reshape(diff, [batch_dim, 1, item_numel])?;
                    let d_hat = ops.l2_normalize_rows(d_row, L2_NORM_EPS)?;
                    let d_norm = ops.bmm_nt(d_row, d_hat)?; // [B, 1, 1] F32 == per-item ||diff||_2
                    let eta = if let Some(t) = try_step_table(st, "__apg_norm_threshold")? {
                        let t3 = ops.reshape(t, [1, 1, 1])?;
                        if batch_dim == 1 {
                            t3
                        } else {
                            ops.expand(t3, &[batch_dim, 1, 1])?
                        }
                    } else {
                        // Standalone fallback without bound table: 2*sigmoid(0) == 1.0 -> scale by eta.
                        let zero = ops.scale(d_norm, 0.0)?;
                        let one = ops.two_sigmoid(zero)?;
                        ops.scale(one, norm_threshold)?
                    };
                    // min(||d||_2, eta) = eta - relu(eta - ||d||_2) per batch item
                    let gap = ops.subtract(eta, d_norm)?;
                    let clamped_norm = ops.subtract(eta, ops.relu(gap)?)?;
                    let clamped_norm_exp = ops.expand(clamped_norm, &[batch_dim, 1, item_numel])?;
                    let clamped_row = ops.mul(d_hat, clamped_norm_exp)?;
                    let clamped = ops.reshape(clamped_row, orig_desc.shape.clone())?;
                    // Preserve `diff`'s layout via zero-diff add only when layout differs.
                    diff = if orig_desc.layout == crate::exec::graph::Layout::Contiguous {
                        clamped
                    } else {
                        let zeros = ops.scale(diff, 0.0)?;
                        ops.add(zeros, clamped)?
                    };
                }

                // Per-item orthogonal component: d_orth = diff - (<diff, c_hat> * c_hat)
                let c_row = ops.reshape(c, [batch_dim, 1, item_numel])?;
                let c_hat = ops.l2_normalize_rows(c_row, L2_NORM_EPS)?;
                let d_row2 = ops.reshape(diff, [batch_dim, 1, item_numel])?;
                let dot_chat = ops.bmm_nt(d_row2, c_hat)?;
                let dot_chat_exp = ops.expand(dot_chat, &[batch_dim, 1, item_numel])?;
                let proj_row = ops.mul(c_hat, dot_chat_exp)?;
                let proj = ops.reshape(proj_row, orig_desc.shape.clone())?;
                let d_orth = ops.subtract(diff, proj)?;
                let scaled_orth = scale_with_step_or_const(
                    ops,
                    st,
                    d_orth,
                    "__guidance_scale_minus_1",
                    scale - 1.0,
                )?;
                let out = ops.add(c, scaled_orth)?;
                Ok((from_f32_op(ops, out, dt)?, next_momentum))
            }
        }
    }
}

/// Joint conditioning wrapper pairing conditional + unconditional bindings with [`Guidance`] and
/// [`Interval`] (`API-REVISION` A2).
#[derive(Debug, Clone, PartialEq)]
pub struct Guided<T> {
    pub cond: T,
    pub uncond: T,
    pub guidance: Guidance,
    pub interval: Interval,
}

impl<T> Guided<T> {
    #[inline]
    pub fn new(cond: T, uncond: T, guidance: Guidance) -> Self {
        Self {
            cond,
            uncond,
            guidance,
            interval: Interval::Always,
        }
    }

    #[inline]
    pub fn with_interval(mut self, interval: Interval) -> Self {
        self.interval = interval;
        self
    }
}

/// Recording-local view of both conditioning branches passed to a guided predictor (`API-REVISION` A2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Branches<V> {
    pub cond: V,
    pub uncond: V,
}

/// Joint conditional/unconditional prediction pair returned by a guided predictor (`API-REVISION` A2).
///
/// `uncond` must be `Some` iff `st.guided()` is `true` (or omitted on `CfgZeroStar` zero-init).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Preds<'g> {
    pub cond: Value<'g>,
    pub uncond: Option<Value<'g>>,
}

impl<'g> Preds<'g> {
    #[inline]
    pub const fn joint(cond: Value<'g>, uncond: Value<'g>) -> Self {
        Self {
            cond,
            uncond: Some(uncond),
        }
    }

    #[inline]
    pub const fn cond_only(cond: Value<'g>) -> Self {
        Self { cond, uncond: None }
    }
}

// ============================================================================
// A1 · Data-Bound StepInfo and Step<'g>
// ============================================================================

/// Resolved dynamic step input captured during a [`crate::author::facade::Bindings`] recording
/// (`advance` / `compute`) so the host binds table scalars, per-step tensor rows, auto sequence
/// lengths, and per-step noise tensors BEFORE launch.
#[derive(Debug, Clone)]
pub(crate) enum ResolvedDynamicInput {
    ScalarF32(f32),
    ScalarI64(i64),
    Tensor(HostTensor),
    Noise(NoiseSpec),
}

/// Identifies which stage's sigma/alpha coordinates a [`Step`] represents inside multi-stage
/// integrators (`Heun` stage 1 uses `sigma_next`; `PiFlow` substep `k` uses `sigma_k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StageSigmaKind {
    Primary,
    HeunNext,
    PiFlowSubstep { k: u32, substeps: u32 },
}

impl StageSigmaKind {
    fn qualify_table_name(self, base: &str) -> Cow<'_, str> {
        match self {
            Self::Primary => Cow::Borrowed(base),
            Self::HeunNext => Cow::Owned(format!("__s1{base}")),
            Self::PiFlowSubstep { k: 0, .. } => Cow::Borrowed(base),
            Self::PiFlowSubstep { k, .. } => Cow::Owned(format!("__pf{k}{base}")),
        }
    }
}

/// Opaque per-step identity yielded once per logical accepted update by [`Sampler::steps`]
/// (`be67dad04`, `API-REVISION` A1).
///
/// Built exclusively by [`Sampler::steps`]: carries the schedule index, sigmas, real model
/// timestep, per-step named table rows, optional [`NoiseStream`], guided flag, prediction kind,
/// and sigma space so explicit `Request::advance` loops lose nothing compared to `Request::sample`.
#[derive(Clone, Debug, PartialEq)]
pub struct StepInfo {
    index: usize,
    schedule_index: usize,
    total: usize,
    sigma: f32,
    sigma_next: f32,
    timestep: f32,
    regime: u32,
    stream_active_mask: u64,
    is_terminal: bool,
    tables: Arc<BTreeMap<&'static str, f32>>,
    noise_stream: Option<NoiseStream>,
    guided: bool,
    predicts: PredictionKind,
    sigma_space: SigmaSpace,
    sampler_ctx: Option<Arc<Sampler>>,
}

impl StepInfo {
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub fn schedule_index(&self) -> usize {
        self.schedule_index
    }

    #[inline]
    pub fn total(&self) -> usize {
        self.total
    }

    #[inline]
    pub fn sigma(&self) -> f32 {
        self.sigma
    }

    #[inline]
    pub fn sigma_next(&self) -> f32 {
        self.sigma_next
    }

    #[inline]
    pub fn timestep(&self) -> f32 {
        self.timestep
    }

    #[inline]
    pub fn dt(&self) -> f32 {
        self.sigma_next - self.sigma
    }

    #[inline]
    pub fn guided(&self) -> bool {
        self.guided
    }

    /// Structural regime ID for this step (defaults to `0` unless set via [`Sampler::with_step_regimes`]).
    #[inline]
    pub fn regime(&self) -> u32 {
        self.regime
    }

    #[inline]
    pub(crate) fn stream_active_mask(&self) -> u64 {
        self.stream_active_mask
    }

    #[inline]
    pub(crate) fn with_stream_active_mask(mut self, mask: u64) -> Self {
        self.stream_active_mask = mask;
        self
    }

    /// Set this step's `guided` flag according to `interval` for explicit `Request::advance` loops.
    #[inline]
    pub fn guided_in(mut self, interval: &Interval) -> Self {
        self.guided = interval.contains(&self);
        self
    }

    #[inline]
    pub(crate) fn is_terminal(&self) -> bool {
        self.is_terminal
    }

    #[inline]
    pub(crate) fn predicts(&self) -> PredictionKind {
        self.predicts
    }

    #[inline]
    pub(crate) fn sigma_space(&self) -> SigmaSpace {
        self.sigma_space
    }

    #[inline]
    pub(crate) fn resolve_table_value(&self, name: &str) -> AuthorResult<f32> {
        if let Some(&v) = self.tables.get(name) {
            return Ok(v);
        }
        if let Some(ref sampler) = self.sampler_ctx {
            return sampler.resolve_table_value(name, self.index);
        }
        Err(err_op(
            "Step::table",
            format!("step table '{name}' is not bound in this recording"),
        ))
    }

    #[inline]
    pub(crate) fn can_resolve_table(&self, name: &str) -> bool {
        self.tables.contains_key(name)
            || self
                .sampler_ctx
                .as_ref()
                .is_some_and(|s| s.resolve_table_value(name, self.index).is_ok())
    }

    #[inline]
    pub(crate) fn tensor_table_desc(&self, name: &str) -> AuthorResult<TensorDesc> {
        self.sampler_ctx
            .as_ref()
            .ok_or_else(|| {
                err_op(
                    "Step::tensor",
                    format!("step tensor table '{name}' is not bound in this recording"),
                )
            })?
            .tensor_table_desc(name)
    }

    #[inline]
    pub(crate) fn resolve_tensor_table(&self, name: &str) -> AuthorResult<&HostTensor> {
        self.sampler_ctx
            .as_ref()
            .ok_or_else(|| {
                err_op(
                    "Step::tensor",
                    format!("step tensor table '{name}' is not bound in this recording"),
                )
            })?
            .resolve_tensor_table(name, self.index)
    }
}

/// Dynamic noise tensor requested via [`Step::noise`] during one recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StepNoiseRequest {
    pub(crate) slot: u32,
    pub(crate) stage: u8,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
    pub(crate) val_id: ValId,
}

/// Ordered dynamic input appended to `OpGraph.inputs` during a recording via [`Step::table`],
/// [`Step::tensor`], or [`Step::noise`]. Preserves exact append order and `ValId` so the host
/// binds handles 1-to-1 with `graph.inputs` even when interleaved with `ops.seq(&layout)` inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DynamicStepInput {
    Table { name: String, val_id: ValId },
    Tensor {
        name: String,
        desc: TensorDesc,
        val_id: ValId,
    },
    Noise(StepNoiseRequest),
}

impl DynamicStepInput {
    #[inline]
    pub(crate) fn val_id(&self) -> ValId {
        match self {
            Self::Table { val_id, .. } | Self::Tensor { val_id, .. } => *val_id,
            Self::Noise(req) => req.val_id,
        }
    }
}

/// Host facts actually inspected during a recording through [`Step`] methods.
///
/// Only facts read join the recording cache key so unaffected steps share one compiled executable.
#[derive(Debug, Clone, Default)]
pub(crate) struct StepFactReads {
    pub(crate) read_index: bool,
    pub(crate) read_regime: bool,
    pub(crate) read_stream_active_mask: u64,
    #[allow(dead_code)]
    pub(crate) read_stage: bool,
    pub(crate) read_guided: bool,
    pub(crate) read_terminal: bool,
    pub(crate) read_zero_init: Option<u32>,
    pub(crate) dynamic_tables: BTreeMap<String, ValId>,
    pub(crate) dynamic_tensors: BTreeMap<String, ValId>,
    pub(crate) noise_requests: Vec<StepNoiseRequest>,
    pub(crate) dynamic_inputs: Vec<DynamicStepInput>,
}

/// Recording-local step handle (`API-REVISION` A1).
///
/// Data values (`sigma`, `sigma_next`, `dt`, `timestep`, `table`, `noise`) bind as graph inputs so
/// changing step scalars NEVER recompiles. Host facts (`index`, `stage`, `guided`) join the
/// recording cache key ONLY when read.
#[derive(Clone)]
pub struct Step<'g> {
    sigma: Value<'g>,
    sigma_next: Value<'g>,
    dt: Value<'g>,
    timestep: Value<'g>,
    tables: BTreeMap<String, Value<'g>>,
    step_info: StepInfo,
    host_stage: u8,
    stage_kind: StageSigmaKind,
    host_guided: bool,
    host_is_terminal: bool,
    sample_mode: bool,
    bind_ordinal: usize,
    facts: Rc<RefCell<StepFactReads>>,
    dynamic_sink: Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>>,
    recorder: Option<InputRecorder<'g>>,
}

impl std::fmt::Debug for Step<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Step")
            .field("index", &self.step_info.index)
            .field("schedule_index", &self.step_info.schedule_index)
            .field("total", &self.step_info.total)
            .field("stage", &self.host_stage)
            .field("guided", &self.host_guided)
            .field("tables", &self.tables.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl<'g> Step<'g> {
    /// Internal test/recording constructor from pre-bound scalar [`Value<'g>`] inputs.
    #[allow(dead_code)]
    pub(crate) fn from_values(
        ops: &Ops<'g>,
        info: StepInfo,
        sigma: Value<'g>,
        sigma_next: Value<'g>,
        dt: Value<'g>,
        timestep: Value<'g>,
    ) -> Self {
        let guided = info.guided;
        let is_terminal = info.is_terminal;
        Self {
            sigma,
            sigma_next,
            dt,
            timestep,
            tables: BTreeMap::new(),
            step_info: info,
            host_stage: 0,
            stage_kind: StageSigmaKind::Primary,
            host_guided: guided,
            host_is_terminal: is_terminal,
            sample_mode: false,
            bind_ordinal: 0,
            facts: Rc::new(RefCell::new(StepFactReads::default())),
            dynamic_sink: None,
            recorder: Some(ops.input_recorder()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_bind_context(
        info: StepInfo,
        sigma: Value<'g>,
        sigma_next: Value<'g>,
        dt: Value<'g>,
        timestep: Value<'g>,
        bind_ordinal: usize,
        dynamic_sink: Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>>,
        recorder: Option<InputRecorder<'g>>,
    ) -> Self {
        let guided = info.guided;
        let is_terminal = info.is_terminal;
        Self {
            sigma,
            sigma_next,
            dt,
            timestep,
            tables: BTreeMap::new(),
            step_info: info,
            host_stage: 0,
            stage_kind: StageSigmaKind::Primary,
            host_guided: guided,
            host_is_terminal: is_terminal,
            sample_mode: false,
            bind_ordinal,
            facts: Rc::new(RefCell::new(StepFactReads::default())),
            dynamic_sink,
            recorder,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_sample_recording(
        info: StepInfo,
        sigma: Value<'g>,
        sigma_next: Value<'g>,
        dt: Value<'g>,
        timestep: Value<'g>,
        guided: bool,
        is_terminal: bool,
        recorder: InputRecorder<'g>,
    ) -> Self {
        Self {
            sigma,
            sigma_next,
            dt,
            timestep,
            tables: BTreeMap::new(),
            step_info: info,
            host_stage: 0,
            stage_kind: StageSigmaKind::Primary,
            host_guided: guided,
            host_is_terminal: is_terminal,
            sample_mode: true,
            bind_ordinal: 0,
            facts: Rc::new(RefCell::new(StepFactReads::default())),
            dynamic_sink: None,
            recorder: Some(recorder),
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn with_guided(mut self, guided: bool) -> Self {
        self.host_guided = guided;
        self
    }

    #[inline]
    pub(crate) fn with_stage(mut self, stage: u8) -> Self {
        self.host_stage = stage;
        self
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn with_table_value(mut self, name: impl Into<String>, value: Value<'g>) -> Self {
        self.tables.insert(name.into(), value);
        self
    }

    #[inline]
    pub(crate) fn with_stage_at_next(&self, stage: u8, next_timestep: Value<'g>) -> Self {
        let mut derived = self.clone();
        derived.host_stage = stage;
        derived.stage_kind = StageSigmaKind::HeunNext;
        derived.sigma = self.sigma_next;
        derived.timestep = next_timestep;
        derived
    }

    #[inline]
    pub(crate) fn with_stage_sigma(
        &self,
        k: u32,
        substeps: u32,
        sigma: Value<'g>,
        timestep: Value<'g>,
        dt: Value<'g>,
    ) -> Self {
        let mut derived = self.clone();
        derived.host_stage = k as u8;
        derived.stage_kind = if k == 0 {
            StageSigmaKind::Primary
        } else {
            StageSigmaKind::PiFlowSubstep { k, substeps }
        };
        derived.sigma = sigma;
        derived.timestep = timestep;
        derived.dt = dt;
        derived
    }

    #[inline]
    pub(crate) fn facts_snapshot(&self) -> StepFactReads {
        self.facts.borrow().clone()
    }

    #[inline]
    pub(crate) fn is_terminal(&self) -> bool {
        self.facts.borrow_mut().read_terminal = true;
        self.host_is_terminal
    }

    #[inline]
    pub(crate) fn is_zero_init(&self, zero_init_steps: u32) -> bool {
        self.facts.borrow_mut().read_zero_init = Some(zero_init_steps);
        self.step_info.index < (zero_init_steps as usize)
    }

    #[inline]
    pub(crate) fn host_index_raw(&self) -> usize {
        self.step_info.index
    }

    #[inline]
    pub(crate) fn stage_kind(&self) -> StageSigmaKind {
        self.stage_kind
    }

    /// Bound scalar `sigma` at the current stage (data input, never re-records).
    #[inline]
    pub fn sigma(&self) -> Value<'g> {
        self.sigma
    }

    /// Bound scalar `sigma_next` (data input, never re-records).
    #[inline]
    pub fn sigma_next(&self) -> Value<'g> {
        self.sigma_next
    }

    /// Bound scalar `dt = sigma_next - sigma` (data input, never re-records).
    #[inline]
    pub fn dt(&self) -> Value<'g> {
        self.dt
    }

    /// Bound scalar model timestep (defaults to `sigma`, or discrete VP timestep on [`Grid::Vp`]).
    #[inline]
    pub fn timestep(&self) -> Value<'g> {
        self.timestep
    }

    /// Look up this step's bound scalar from a named column added via [`Sampler::with_table`].
    pub fn table(&self, name: &str) -> AuthorResult<Value<'g>> {
        if let Some(&v) = self.tables.get(name) {
            return Ok(v);
        }
        if let Some(rec) = self.recorder {
            if self.sample_mode {
                let mut facts = self.facts.borrow_mut();
                if let Some(&val_id) = facts.dynamic_tables.get(name) {
                    return Ok(Value::from_val_id(val_id));
                }
                let desc = TensorDesc::contiguous(Vec::new(), DType::F32);
                let val = rec.add_input(&format!("step_table_{name}"), desc);
                facts.dynamic_tables.insert(name.to_owned(), val.id());
                facts.dynamic_inputs.push(DynamicStepInput::Table {
                    name: name.to_owned(),
                    val_id: val.id(),
                });
                return Ok(val);
            }
            if let Some(ref sink) = self.dynamic_sink {
                {
                    let facts = self.facts.borrow();
                    if let Some(&val_id) = facts.dynamic_tables.get(name) {
                        return Ok(Value::from_val_id(val_id));
                    }
                }
                let scalar_val = self.step_info.resolve_table_value(name)?;
                let mut facts = self.facts.borrow_mut();
                let desc = TensorDesc::contiguous(Vec::new(), DType::F32);
                let val = rec.add_input(&format!("step{}_table_{name}", self.bind_ordinal), desc);
                facts.dynamic_tables.insert(name.to_owned(), val.id());
                facts.dynamic_inputs.push(DynamicStepInput::Table {
                    name: name.to_owned(),
                    val_id: val.id(),
                });
                sink.borrow_mut()
                    .insert(val.id(), ResolvedDynamicInput::ScalarF32(scalar_val));
                return Ok(val);
            }
        }
        Err(err_op(
            "Step::table",
            format!("step table '{name}' is not bound in this recording"),
        ))
    }

    /// Look up this step's bound tensor row from a named column added via
    /// [`Sampler::with_tensor_table`] (pre-uploaded ONCE before step 0 for zero-recompile CUDA
    /// Graph replay across steps, e.g. precomputed sinusoidal timestep embeddings).
    pub fn tensor(&self, name: &str) -> AuthorResult<Value<'g>> {
        if let Some(rec) = self.recorder {
            if self.sample_mode {
                {
                    let facts = self.facts.borrow();
                    if let Some(&val_id) = facts.dynamic_tensors.get(name) {
                        return Ok(Value::from_val_id(val_id));
                    }
                }
                let desc = self.step_info.tensor_table_desc(name)?;
                let mut facts = self.facts.borrow_mut();
                let val = rec.add_input(&format!("step_tensor_{name}"), desc.clone());
                facts.dynamic_tensors.insert(name.to_owned(), val.id());
                facts.dynamic_inputs.push(DynamicStepInput::Tensor {
                    name: name.to_owned(),
                    desc,
                    val_id: val.id(),
                });
                return Ok(val);
            }
            if let Some(ref sink) = self.dynamic_sink {
                {
                    let facts = self.facts.borrow();
                    if let Some(&val_id) = facts.dynamic_tensors.get(name) {
                        return Ok(Value::from_val_id(val_id));
                    }
                }
                let host_t = self.step_info.resolve_tensor_table(name)?.clone();
                let desc = host_t.desc().clone();
                let mut facts = self.facts.borrow_mut();
                let val = rec.add_input(
                    &format!("step{}_tensor_{name}", self.bind_ordinal),
                    desc.clone(),
                );
                facts.dynamic_tensors.insert(name.to_owned(), val.id());
                facts.dynamic_inputs.push(DynamicStepInput::Tensor {
                    name: name.to_owned(),
                    desc,
                    val_id: val.id(),
                });
                sink.borrow_mut()
                    .insert(val.id(), ResolvedDynamicInput::Tensor(host_t));
                return Ok(val);
            }
        }
        Err(err_op(
            "Step::tensor",
            format!("step tensor table '{name}' is not bound in this recording"),
        ))
    }

    /// Bind a deterministic per-step noise tensor keyed by `(sampler stream, slot, schedule_index, stage)`
    /// (`API-REVISION` A1 & A4).
    pub fn noise(&self, slot: u32, shape: &[usize], dtype: DType) -> AuthorResult<Value<'g>> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(err_shape(
                "Step::noise",
                format!("noise shape {:?} must be non-empty", shape),
            ));
        }
        if !matches!(dtype, DType::F32 | DType::Bf16 | DType::Fp16) {
            return Err(err_op(
                "Step::noise",
                format!("noise dtype must be floating-point (F32/Bf16/Fp16), got {dtype}"),
            ));
        }
        let stream = self.step_info.noise_stream.as_ref().ok_or_else(|| {
            err_op(
                "Step::noise",
                "Step::noise requires Sampler::with_noise(NoiseStream); refusing implicit seed 0",
            )
        })?;
        let rec = self.recorder.ok_or_else(|| {
            err_op(
                "Step::noise",
                "Step::noise requires an active recording context",
            )
        })?;
        let mut facts = self.facts.borrow_mut();
        if let Some(existing) = facts
            .noise_requests
            .iter()
            .find(|r| r.stage == self.host_stage && r.slot == slot)
        {
            if existing.shape != shape || existing.dtype != dtype {
                return Err(err_shape(
                    "Step::noise",
                    format!(
                        "conflicting noise request for (stage={}, slot={slot}): existing {:?} {} vs {:?} {}",
                        self.host_stage, existing.shape, existing.dtype, shape, dtype
                    ),
                ));
            }
            return Ok(Value::from_val_id(existing.val_id));
        }
        let desc = TensorDesc::contiguous(shape.to_vec(), dtype);
        let val = rec.add_input(
            &format!(
                "step{}_noise_s{}_k{slot}",
                self.bind_ordinal, self.host_stage
            ),
            desc,
        );
        let req = StepNoiseRequest {
            slot,
            stage: self.host_stage,
            shape: shape.to_vec(),
            dtype,
            val_id: val.id(),
        };
        facts.noise_requests.push(req.clone());
        facts.dynamic_inputs.push(DynamicStepInput::Noise(req));
        if let Some(ref sink) = self.dynamic_sink {
            let spec = stream.step_spec(
                slot,
                self.step_info.schedule_index,
                self.host_stage,
                shape,
                dtype,
            );
            sink.borrow_mut()
                .insert(val.id(), ResolvedDynamicInput::Noise(spec));
        }
        Ok(val)
    }

    /// Host fact: zero-based step index in the resolved schedule. Reading joins the recording key.
    #[inline]
    pub fn index(&self) -> usize {
        self.facts.borrow_mut().read_index = true;
        self.step_info.index
    }

    /// Host fact: structural regime ID configured via [`Sampler::with_step_regimes`] (defaults to
    /// `0`). Reading joins the recording key by regime rather than per-step index so steps sharing
    /// a regime (e.g. dense prefix vs sparse suffix) reuse one compiled graph!
    #[inline]
    pub fn regime(&self) -> u32 {
        self.facts.borrow_mut().read_regime = true;
        self.step_info.regime
    }

    /// Host fact for multi-stream sampling: whether stream `stream_index` has a non-zero update
    /// `dt` on this step. Reading joins the recording key for that stream bit only.
    #[inline]
    pub fn stream_active(&self, stream_index: usize) -> bool {
        if stream_index >= 64 {
            return false;
        }
        let bit = 1u64 << stream_index;
        self.facts.borrow_mut().read_stream_active_mask |= bit;
        (self.step_info.stream_active_mask & bit) != 0
    }

    /// Host fact: stage index within a multi-stage update (0 = predictor, 1 = corrector).
    /// Reading joins the recording key.
    #[inline]
    pub fn stage(&self) -> u8 {
        self.facts.borrow_mut().read_stage = true;
        self.host_stage
    }

    /// Host fact: whether guidance is active on this step. Reading joins the recording key.
    #[inline]
    pub fn guided(&self) -> bool {
        self.facts.borrow_mut().read_guided = true;
        self.host_guided
    }
}

fn try_step_table<'g>(st: &Step<'g>, name: &str) -> AuthorResult<Option<Value<'g>>> {
    if st.tables.contains_key(name)
        || st.sample_mode
        || (st.dynamic_sink.is_some() && st.step_info.can_resolve_table(name))
    {
        Ok(Some(st.table(name)?))
    } else {
        Ok(None)
    }
}

fn scale_with_step_or_const<'g>(
    ops: &Ops<'g>,
    st: &Step<'g>,
    x: Value<'g>,
    table_name: &str,
    fallback_const: f32,
) -> AuthorResult<Value<'g>> {
    if let Some(s) = try_step_table(st, table_name)? {
        ops.scale_by(x, s)
    } else {
        ops.scale(x, fallback_const)
    }
}

// ============================================================================
// A3 · Sampler Library (`Grid`, `Truncation`, `Prediction`, `SamplerKind`, `Sampler`)
// ============================================================================

/// Model prediction parameterization declared once on [`Sampler::new`] (`be67dad04`, `API-REVISION` A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionKind {
    Velocity,
    Epsilon,
    V,
    Sample,
}

/// Noise-schedule coordinate space for [`Grid::Sigmas`] (`be67dad04`, `API-REVISION` A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SigmaSpace {
    Flow,
    VarianceExploding,
}

/// Model prediction parameterization consumed by [`Sampler::step_op`] / [`Sampler::integrate_op`]
/// (`API-REVISION` A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Prediction<'g> {
    Velocity(Value<'g>),
    Epsilon(Value<'g>),
    V(Value<'g>),
    Sample(Value<'g>),
}

impl<'g> Prediction<'g> {
    #[inline]
    pub const fn value(self) -> Value<'g> {
        match self {
            Self::Velocity(v) | Self::Epsilon(v) | Self::V(v) | Self::Sample(v) => v,
        }
    }

    #[inline]
    pub const fn kind(self) -> PredictionKind {
        match self {
            Self::Velocity(_) => PredictionKind::Velocity,
            Self::Epsilon(_) => PredictionKind::Epsilon,
            Self::V(_) => PredictionKind::V,
            Self::Sample(_) => PredictionKind::Sample,
        }
    }

    #[inline]
    pub const fn from_kind(kind: PredictionKind, value: Value<'g>) -> Self {
        match kind {
            PredictionKind::Velocity => Self::Velocity(value),
            PredictionKind::Epsilon => Self::Epsilon(value),
            PredictionKind::V => Self::V(value),
            PredictionKind::Sample => Self::Sample(value),
        }
    }
}

/// Schedule grid backing a [`Sampler`] (`be67dad04`, `API-REVISION` A3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "grid", rename_all = "snake_case")]
pub enum Grid {
    Sigmas {
        sigmas: Vec<f32>,
        space: SigmaSpace,
    },
    Times {
        t: Vec<f32>,
        increasing: bool,
    },
    Vp {
        alphas_cumprod: Vec<f32>,
        timesteps: Vec<u32>,
    },
}

impl Grid {
    /// Construct a validated [`Grid::Sigmas`] schedule with an explicit [`SigmaSpace`].
    pub fn sigmas(sigmas: Vec<f32>, space: SigmaSpace) -> AuthorResult<Self> {
        validate_sigmas(&sigmas, false)?;
        if space == SigmaSpace::Flow && sigmas.iter().any(|&s| s > 1.0) {
            return Err(err_op(
                "Grid::sigmas",
                "SigmaSpace::Flow sigmas must be in [0.0, 1.0]; use SigmaSpace::VarianceExploding for Karras/EDM sigmas > 1",
            ));
        }
        Ok(Self::Sigmas { sigmas, space })
    }

    /// Rational-shifted FlowMatch sigma grid `shift * t / (1 + (shift - 1) * t)` over `1.0 -> 0.0`.
    pub fn flow_match_shifted(steps: usize, shift: f64) -> AuthorResult<Self> {
        Ok(Self::Sigmas {
            sigmas: flow_match_shifted(steps, shift)?,
            space: SigmaSpace::Flow,
        })
    }

    /// Exponential/empirical mu-shifted FlowMatch sigma grid `exp(mu) / (exp(mu) + (1/t - 1))`.
    pub fn flow_shift_mu(steps: usize, mu: f64) -> AuthorResult<Self> {
        if steps == 0 || !mu.is_finite() {
            return Err(err_op(
                "Grid::flow_shift_mu",
                format!("invalid steps={steps} mu={mu}"),
            ));
        }
        let exp_mu = mu.exp();
        let sigmas = (0..=steps)
            .map(|i| {
                let t = 1.0 - (i as f64) / (steps as f64);
                (if t <= 0.0 {
                    0.0
                } else if t >= 1.0 {
                    1.0
                } else {
                    exp_mu / (exp_mu + (1.0 / t - 1.0))
                }) as f32
            })
            .collect();
        Ok(Self::Sigmas {
            sigmas,
            space: SigmaSpace::Flow,
        })
    }

    /// Karras sigma grid on `[sigma_max, sigma_min]` with exponent `rho`, followed by terminal `0.0`.
    pub fn karras(steps: usize, sigma_min: f64, sigma_max: f64, rho: f64) -> AuthorResult<Self> {
        Ok(Self::Sigmas {
            sigmas: karras_sigmas(steps, sigma_min, sigma_max, rho)?,
            space: SigmaSpace::VarianceExploding,
        })
    }

    /// Logit-normal / sigmoid-shifted rectified-flow schedule over `1.0 -> 0.0`.
    pub fn logit_normal(steps: usize, shift: f64) -> AuthorResult<Self> {
        if steps == 0 || !shift.is_finite() {
            return Err(err_op(
                "Grid::logit_normal",
                format!("invalid steps={steps} shift={shift}"),
            ));
        }
        let sigmas = (0..=steps)
            .map(|i| {
                let u = 1.0 - (i as f64) / (steps as f64);
                (if u <= 0.0 {
                    0.0
                } else if u >= 1.0 {
                    1.0
                } else {
                    let logit = (u / (1.0 - u)).ln() + shift;
                    1.0 / (1.0 + (-logit).exp())
                }) as f32
            })
            .collect();
        Ok(Self::Sigmas {
            sigmas,
            space: SigmaSpace::Flow,
        })
    }
}

/// Schedule truncation rule for img2img / denoise strength (`API-REVISION` A3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "truncation", rename_all = "snake_case")]
pub enum Truncation {
    InsertSigma(f32),
    DiffusersFloor(f32),
}

/// ODE / SDE integration family implemented by [`Sampler`] (`API-REVISION` A3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SamplerKind {
    Euler,
    Heun,
    Dpm2m,
    UniPc { order: u8, bh2: bool },
    Ddim { eta: f32 },
    EulerAncestral { eta: f32 },
    PiFlow { substeps: u32 },
}

/// Rectified-flow log-SNR `lambda(sigma) = ln((1 - sigma) / sigma)` on `[0, 1]`.
#[inline]
pub fn log_snr(sigma: f64) -> f64 {
    if sigma <= 0.0 {
        f64::INFINITY
    } else if sigma >= 1.0 {
        f64::NEG_INFINITY
    } else {
        (1.0 - sigma).ln() - sigma.ln()
    }
}

/// Rational-shifted FlowMatch sigma grid `shift * t / (1 + (shift - 1) * t)` over `1.0 -> 0.0`.
pub fn flow_match_shifted(steps: usize, shift: f64) -> AuthorResult<Vec<f32>> {
    if steps == 0 || !shift.is_finite() || shift <= 0.0 {
        return Err(err_op(
            "flow_match_shifted",
            format!("invalid steps={steps} shift={shift}"),
        ));
    }
    Ok((0..=steps)
        .map(|i| {
            let t = 1.0 - (i as f64) / (steps as f64);
            (if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                (shift * t) / (1.0 + (shift - 1.0) * t)
            }) as f32
        })
        .collect())
}

/// Karras sigma grid on `[sigma_max, sigma_min]` with exponent `rho`, followed by terminal `0.0`.
pub fn karras_sigmas(
    steps: usize,
    sigma_min: f64,
    sigma_max: f64,
    rho: f64,
) -> AuthorResult<Vec<f32>> {
    if steps == 0
        || !sigma_min.is_finite()
        || !sigma_max.is_finite()
        || !rho.is_finite()
        || sigma_min <= 0.0
        || sigma_max < sigma_min
        || rho <= 0.0
    {
        return Err(err_op("karras_sigmas", "invalid Karras params"));
    }
    let (hi, lo) = (sigma_max.powf(1.0 / rho), sigma_min.powf(1.0 / rho));
    let mut out: Vec<f32> = (0..steps)
        .map(|i| {
            let r = if steps == 1 {
                0.0
            } else {
                (i as f64) / ((steps - 1) as f64)
            };
            (hi + r * (lo - hi)).powf(rho) as f32
        })
        .collect();
    out.push(0.0);
    Ok(out)
}

fn validate_sigmas(sigmas: &[f32], increasing: bool) -> AuthorResult<()> {
    if sigmas.len() < 2 || sigmas.iter().any(|&s| !s.is_finite() || s < 0.0) {
        return Err(err_op(
            "Sampler::new",
            "grid must have len >= 2 and finite non-negative entries",
        ));
    }
    let ordered = if increasing {
        sigmas.windows(2).all(|w| w[0] <= w[1])
    } else {
        sigmas.windows(2).all(|w| w[0] >= w[1])
    };
    if !ordered {
        return Err(err_op(
            "Sampler::new",
            "grid entries must be monotonic in the declared direction",
        ));
    }
    Ok(())
}

/// Host FP32 APG running-average state (used by [`apply_guidance_f32`] reference oracle).
#[derive(Debug, Clone, Default)]
pub struct ApgState {
    running_avg: Option<Vec<f32>>,
}

impl ApgState {
    pub fn reset(&mut self) {
        self.running_avg = None;
    }
}

/// Host FP32 DPM-Solver++(2M) state (used by [`step_dpm_2m_f32`] reference oracle).
#[derive(Debug, Clone, Default)]
pub struct Dpm2mState {
    prev_x0: Option<Vec<f32>>,
    prev_sigma: Option<f32>,
}

impl Dpm2mState {
    pub fn reset(&mut self) {
        self.prev_x0 = None;
        self.prev_sigma = None;
    }
}

/// Host FP32 UniPC state (used by [`step_unipc_f32`] reference oracle).
#[derive(Debug, Clone)]
pub struct UniPcState {
    order: u8,
    bh2: bool,
    outputs: Vec<Vec<f32>>,
    sigmas: Vec<f64>,
    last_latent: Option<Vec<f32>>,
    last_order: usize,
}

impl UniPcState {
    pub fn new(order: u8) -> AuthorResult<Self> {
        Self::with_variant(order, true)
    }

    pub fn with_variant(order: u8, bh2: bool) -> AuthorResult<Self> {
        if !(1..=2).contains(&order) {
            return Err(err_op("UniPcState", format!("order {order} not in 1..=2")));
        }
        Ok(Self {
            order,
            bh2,
            outputs: Vec::new(),
            sigmas: Vec::new(),
            last_latent: None,
            last_order: 0,
        })
    }

    pub fn reset(&mut self) {
        self.outputs.clear();
        self.sigmas.clear();
        self.last_latent = None;
        self.last_order = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScheduleSpace {
    FlowDecreasing,
    FlowIncreasing,
    VarianceExploding,
    Vp,
}

fn parse_stage_prefix(name: &str, kind: SamplerKind) -> (StageSigmaKind, &str) {
    if let Some(rest) = name.strip_prefix("__s1")
        && rest.starts_with("__")
    {
        return (StageSigmaKind::HeunNext, rest);
    }
    if let Some(after_pf) = name.strip_prefix("__pf")
        && let Some(sep) = after_pf.find("__")
        && let Ok(k) = after_pf[..sep].parse::<u32>()
    {
        let substeps = match kind {
            SamplerKind::PiFlow { substeps } => substeps.max(1),
            _ => 1,
        };
        return (
            StageSigmaKind::PiFlowSubstep { k, substeps },
            &after_pf[sep..],
        );
    }
    (StageSigmaKind::Primary, name)
}

fn vp_timestep_for_sigma(
    alphas_cumprod: &[f32],
    target_sigma: f32,
    fallback_bracket: Option<((f32, f32), (f32, f32))>,
) -> f32 {
    let t64 = f64::from(target_sigma);
    let sigma_at = |a: f32| -> f64 { ((1.0 - f64::from(a)) / f64::from(a)).max(0.0).sqrt() };
    if alphas_cumprod.len() >= 2 {
        let s_first = sigma_at(alphas_cumprod[0]);
        if t64 <= s_first {
            return 0.0;
        }
        for k in 0..(alphas_cumprod.len() - 1) {
            let s_lo = sigma_at(alphas_cumprod[k]);
            let s_hi = sigma_at(alphas_cumprod[k + 1]);
            if t64 >= s_lo && t64 <= s_hi {
                let frac = if s_lo > 0.0 && s_hi > s_lo {
                    (t64.ln() - s_lo.ln()) / (s_hi.ln() - s_lo.ln())
                } else if s_hi > s_lo {
                    (t64 - s_lo) / (s_hi - s_lo)
                } else {
                    0.0
                };
                return (k as f64 + frac.clamp(0.0, 1.0)) as f32;
            }
        }
        let last_idx = alphas_cumprod.len() - 1;
        if t64 >= sigma_at(alphas_cumprod[last_idx]) {
            return last_idx as f32;
        }
    }
    if let Some(((s_hi, t_hi), (s_lo, t_lo))) = fallback_bracket {
        let denom = f64::from(s_hi) - f64::from(s_lo);
        if denom.abs() > 1e-12 {
            let w = ((t64 - f64::from(s_lo)) / denom).clamp(0.0, 1.0);
            return (f64::from(t_lo) + w * (f64::from(t_hi) - f64::from(t_lo))) as f32;
        }
    }
    0.0
}

/// Canonical denoising sampler pairing [`SamplerKind`], [`Grid`], [`PredictionKind`], named
/// per-step tables, and an optional [`NoiseStream`] (`be67dad04`, `API-REVISION` A1 & A3).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sampler {
    pub kind: SamplerKind,
    predicts: PredictionKind,
    sigma_space: SigmaSpace,
    grid: Grid,
    sigmas: Vec<f32>,
    model_timesteps: Vec<f32>,
    vp_alphas: Option<Vec<f32>>,
    increasing: bool,
    schedule_offset: usize,
    #[serde(skip)]
    step_regimes: Option<Vec<u32>>,
    #[serde(skip)]
    global_step_offset: usize,
    #[serde(skip)]
    global_total_steps: Option<usize>,
    #[serde(skip)]
    progress_stage: Option<&'static str>,
    tables: BTreeMap<&'static str, Vec<f32>>,
    #[serde(skip)]
    tensor_tables: BTreeMap<&'static str, Vec<HostTensor>>,
    noise_stream: Option<NoiseStream>,
}

impl Sampler {
    /// Construct a validated [`Sampler`] from an integrator [`SamplerKind`], [`Grid`], and
    /// declared [`PredictionKind`] (`be67dad04`).
    ///
    /// Refuses any `(kind, grid, predicts)` combination that has no implemented formula BEFORE
    /// recording.
    pub fn new(kind: SamplerKind, grid: Grid, predicts: PredictionKind) -> AuthorResult<Self> {
        match kind {
            SamplerKind::UniPc { order, .. } if !(1..=2).contains(&order) => {
                return Err(err_op("Sampler::new", "UniPc order must be 1..=2"));
            }
            SamplerKind::Ddim { eta } | SamplerKind::EulerAncestral { eta }
                if !eta.is_finite() || eta < 0.0 =>
            {
                return Err(err_op(
                    "Sampler::new",
                    format!("eta must be finite >= 0, got {eta}"),
                ));
            }
            SamplerKind::PiFlow { substeps } if substeps == 0 => {
                return Err(err_op("Sampler::new", "PiFlow substeps must be >= 1"));
            }
            _ => {}
        }

        let (sigmas, model_timesteps, vp_alphas, increasing, sigma_space) = match &grid {
            Grid::Sigmas { sigmas: s, space } => {
                validate_sigmas(s, false)?;
                if *space == SigmaSpace::Flow && s.iter().any(|&v| v > 1.0) {
                    return Err(err_op(
                        "Sampler::new",
                        "SigmaSpace::Flow sigmas must be in [0.0, 1.0]; use SigmaSpace::VarianceExploding for Karras/EDM sigmas",
                    ));
                }
                (s.clone(), s.clone(), None, false, *space)
            }
            Grid::Times { t, increasing } => {
                validate_sigmas(t, *increasing)?;
                if t.iter().any(|&v| v > 1.0) {
                    return Err(err_op(
                        "Sampler::new",
                        "Grid::Times entries must be in [0.0, 1.0]",
                    ));
                }
                (t.clone(), t.clone(), None, *increasing, SigmaSpace::Flow)
            }
            Grid::Vp {
                alphas_cumprod,
                timesteps,
            } => {
                if alphas_cumprod.is_empty() || timesteps.is_empty() {
                    return Err(err_op(
                        "Sampler::new",
                        "Grid::Vp requires non-empty alphas_cumprod and timesteps",
                    ));
                }
                if alphas_cumprod
                    .iter()
                    .any(|&a| !a.is_finite() || a <= 0.0 || a > 1.0)
                {
                    return Err(err_op(
                        "Sampler::new",
                        "Grid::Vp alphas_cumprod entries must be finite in (0, 1]",
                    ));
                }
                let mut sigs = Vec::with_capacity(timesteps.len() + 1);
                let mut alphas = Vec::with_capacity(timesteps.len() + 1);
                let mut model_t = Vec::with_capacity(timesteps.len() + 1);
                for &ts in timesteps {
                    let idx = ts as usize;
                    let a = *alphas_cumprod.get(idx).ok_or_else(|| {
                        err_op(
                            "Sampler::new",
                            format!(
                                "Grid::Vp timestep {ts} out of bounds for alphas_cumprod len {}",
                                alphas_cumprod.len()
                            ),
                        )
                    })?;
                    let sigma = ((1.0 - f64::from(a)) / f64::from(a)).max(0.0).sqrt() as f32;
                    sigs.push(sigma);
                    alphas.push(a);
                    model_t.push(ts as f32);
                }
                sigs.push(0.0);
                alphas.push(1.0);
                model_t.push(0.0);
                validate_sigmas(&sigs, false)?;
                (
                    sigs,
                    model_t,
                    Some(alphas),
                    false,
                    SigmaSpace::VarianceExploding,
                )
            }
        };

        // Refuse `(grid, predicts)` combinations that have no well-defined mathematical formula.
        match (&grid, predicts) {
            (
                Grid::Sigmas {
                    space: SigmaSpace::Flow,
                    ..
                }
                | Grid::Times { .. },
                PredictionKind::V,
            ) => {
                return Err(err_op(
                    "Sampler::new",
                    "PredictionKind::V has no formula on rectified-flow grids; use Velocity, Epsilon, or Sample",
                ));
            }
            (
                Grid::Sigmas {
                    space: SigmaSpace::VarianceExploding,
                    ..
                },
                PredictionKind::Velocity,
            ) => {
                return Err(err_op(
                    "Sampler::new",
                    "PredictionKind::Velocity has no formula on VarianceExploding grids; use Epsilon, V, or Sample",
                ));
            }
            (Grid::Vp { .. }, PredictionKind::Velocity) => {
                return Err(err_op(
                    "Sampler::new",
                    "PredictionKind::Velocity has no formula on Grid::Vp; use Epsilon, V, or Sample",
                ));
            }
            _ => {}
        }

        let sampler = Self {
            kind,
            predicts,
            sigma_space,
            grid,
            sigmas,
            model_timesteps,
            vp_alphas,
            increasing,
            schedule_offset: 0,
            step_regimes: None,
            global_step_offset: 0,
            global_total_steps: None,
            progress_stage: Some("sampling"),
            tables: BTreeMap::new(),
            tensor_tables: BTreeMap::new(),
            noise_stream: None,
        };
        sampler.validate_evaluated_endpoints("Sampler::new")?;
        Ok(sampler)
    }

    fn validate_evaluated_endpoints(&self, op: &str) -> AuthorResult<()> {
        let space = self.schedule_space();
        let check_inv_alpha = (matches!(self.predicts, PredictionKind::Epsilon)
            && matches!(
                space,
                ScheduleSpace::FlowDecreasing | ScheduleSpace::FlowIncreasing | ScheduleSpace::Vp
            ))
            || (space == ScheduleSpace::Vp
                && matches!(self.kind, SamplerKind::Heun | SamplerKind::PiFlow { .. }));
        let check_inv_noise_sigma = matches!(self.predicts, PredictionKind::Sample)
            && matches!(
                self.kind,
                SamplerKind::Heun | SamplerKind::PiFlow { .. } | SamplerKind::Ddim { .. }
            );
        if !check_inv_alpha && !check_inv_noise_sigma {
            return Ok(());
        }
        let alpha_eps = if matches!(
            space,
            ScheduleSpace::FlowDecreasing | ScheduleSpace::FlowIncreasing
        ) {
            1e-7
        } else {
            1e-12
        };
        let total = self.num_steps();
        for step_index in 0..total {
            let mut stages = vec![StageSigmaKind::Primary];
            let sigma_next = self.sigmas[step_index + 1];
            let is_terminal = if self.increasing {
                sigma_next >= 1.0
            } else {
                sigma_next <= 0.0
            };
            match self.kind {
                SamplerKind::Heun if !is_terminal => stages.push(StageSigmaKind::HeunNext),
                SamplerKind::PiFlow { substeps } => {
                    let sub = substeps.max(1);
                    for k in 1..sub {
                        stages.push(StageSigmaKind::PiFlowSubstep { k, substeps: sub });
                    }
                }
                _ => {}
            }
            for stage in stages {
                let (s_stage, alpha, noise_sigma) = self.stage_coords(stage, step_index)?;
                if check_inv_alpha && alpha.abs() <= alpha_eps {
                    return Err(err_op(
                        op,
                        format!(
                            "singular evaluated endpoint at step {step_index} (sigma={s_stage}): {:?} cannot invert zero signal coefficient alpha={alpha:.3e}; start below sigma=1.0 or use PredictionKind::Velocity/Sample",
                            self.predicts
                        ),
                    ));
                }
                if check_inv_noise_sigma && noise_sigma.abs() <= 1e-12 {
                    return Err(err_op(
                        op,
                        format!(
                            "singular evaluated endpoint at step {step_index} (sigma={s_stage}): {:?} with PredictionKind::Sample cannot invert zero noise coefficient noise_sigma={noise_sigma:.3e}",
                            self.kind
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn schedule_space(&self) -> ScheduleSpace {
        if self.vp_alphas.is_some() {
            ScheduleSpace::Vp
        } else if self.increasing {
            ScheduleSpace::FlowIncreasing
        } else if self.sigma_space == SigmaSpace::VarianceExploding {
            ScheduleSpace::VarianceExploding
        } else {
            ScheduleSpace::FlowDecreasing
        }
    }

    /// Truncate the schedule for img2img / denoise strength while preserving `schedule_index`.
    pub fn truncated(mut self, t: Truncation) -> AuthorResult<Self> {
        let total = self.num_steps();
        if total == 0 {
            return Err(err_op("Sampler::truncated", "cannot truncate empty grid"));
        }
        match t {
            Truncation::InsertSigma(target) => {
                if !target.is_finite() || target < 0.0 {
                    return Err(err_op(
                        "Sampler::truncated",
                        format!("invalid InsertSigma({target})"),
                    ));
                }
                if self.increasing {
                    if target < self.sigmas[0] || target >= *self.sigmas.last().unwrap_or(&1.0) {
                        return Err(err_op(
                            "Sampler::truncated",
                            format!("InsertSigma({target}) outside increasing grid"),
                        ));
                    }
                    let pos = self
                        .sigmas
                        .iter()
                        .position(|&s| s >= target)
                        .unwrap_or(total);
                    if (self.sigmas[pos] - target).abs() <= 1e-7 {
                        self.slice_from(pos);
                    } else {
                        let mut next_s = Vec::with_capacity(self.sigmas.len() - pos + 1);
                        next_s.push(target);
                        next_s.extend_from_slice(&self.sigmas[pos..]);
                        let mut next_t = Vec::with_capacity(next_s.len());
                        next_t.push(target);
                        next_t.extend_from_slice(&self.model_timesteps[pos..]);
                        self.sigmas = next_s;
                        self.model_timesteps = next_t;
                        self.vp_alphas = None;
                        self.step_regimes = None;
                        self.tables.clear();
                        self.tensor_tables.clear();
                        self.schedule_offset =
                            self.schedule_offset.saturating_add(pos.saturating_sub(1));
                    }
                } else {
                    if target > self.sigmas[0] || target <= *self.sigmas.last().unwrap_or(&0.0) {
                        return Err(err_op(
                            "Sampler::truncated",
                            format!(
                                "InsertSigma({target}) outside sigma range ({}, {}]",
                                self.sigmas.last().copied().unwrap_or(0.0),
                                self.sigmas[0]
                            ),
                        ));
                    }
                    let pos = self
                        .sigmas
                        .iter()
                        .position(|&s| s <= target)
                        .unwrap_or(total);
                    if (self.sigmas[pos] - target).abs() <= 1e-7 {
                        self.slice_from(pos);
                    } else {
                        let inserted_ts = if let Grid::Vp {
                            ref alphas_cumprod, ..
                        } = self.grid
                        {
                            let fallback = (pos > 0).then(|| {
                                (
                                    (self.sigmas[pos - 1], self.model_timesteps[pos - 1]),
                                    (self.sigmas[pos], self.model_timesteps[pos]),
                                )
                            });
                            vp_timestep_for_sigma(alphas_cumprod, target, fallback)
                        } else {
                            target
                        };
                        let mut next_s = Vec::with_capacity(self.sigmas.len() - pos + 1);
                        next_s.push(target);
                        next_s.extend_from_slice(&self.sigmas[pos..]);
                        let mut next_t = Vec::with_capacity(next_s.len());
                        next_t.push(inserted_ts);
                        next_t.extend_from_slice(&self.model_timesteps[pos..]);
                        if let Some(ref alphas) = self.vp_alphas {
                            let alpha_target =
                                (1.0 / (1.0 + f64::from(target) * f64::from(target))) as f32;
                            let mut next_a = Vec::with_capacity(next_s.len());
                            next_a.push(alpha_target);
                            next_a.extend_from_slice(&alphas[pos..]);
                            self.vp_alphas = Some(next_a);
                        }
                        self.sigmas = next_s;
                        self.model_timesteps = next_t;
                        self.step_regimes = None;
                        self.tables.clear();
                        self.tensor_tables.clear();
                        self.schedule_offset =
                            self.schedule_offset.saturating_add(pos.saturating_sub(1));
                    }
                }
            }
            Truncation::DiffusersFloor(strength) => {
                if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
                    return Err(err_op(
                        "Sampler::truncated",
                        format!("invalid DiffusersFloor({strength}): must be in (0, 1]"),
                    ));
                }
                // Compensate for f32 rounding error (< 0.5 ULP ~ 6e-8) so e.g. 10 * 0.7_f32 == 7
                // and 20 * 0.7_f32 == 14 matching Python `int(num_inference_steps * strength)`.
                let prod = (total as f64) * f64::from(strength);
                let init_steps = (prod + 5e-7 * prod.max(1.0)).floor() as usize;
                let active = init_steps.clamp(1, total);
                let start = total - active;
                self.slice_from(start);
            }
        }
        if self.num_steps() == 0 {
            return Err(err_op(
                "Sampler::truncated",
                "truncation left zero active steps",
            ));
        }
        self.validate_evaluated_endpoints("Sampler::truncated")?;
        Ok(self)
    }

    fn slice_from(&mut self, start: usize) {
        self.sigmas = self.sigmas[start..].to_vec();
        self.model_timesteps = self.model_timesteps[start..].to_vec();
        if let Some(ref alphas) = self.vp_alphas {
            self.vp_alphas = Some(alphas[start..].to_vec());
        }
        if let Some(ref regimes) = self.step_regimes {
            self.step_regimes = (start < regimes.len()).then(|| regimes[start..].to_vec());
        }
        for rows in self.tables.values_mut() {
            if start < rows.len() {
                *rows = rows[start..].to_vec();
            }
        }
        for rows in self.tensor_tables.values_mut() {
            if start < rows.len() {
                *rows = rows[start..].to_vec();
            }
        }
        self.schedule_offset = self.schedule_offset.saturating_add(start);
    }

    /// Attach a named per-step scalar table bound as data via [`Step::table`].
    /// Names starting with `"__"` are reserved for internal solver coefficients (`AUDIT.md` P1).
    pub fn with_table(mut self, name: &'static str, rows: Vec<f32>) -> AuthorResult<Self> {
        if name.starts_with("__") {
            return Err(err_op(
                "Sampler::with_table",
                format!("table name '{name}' uses reserved internal prefix '__'"),
            ));
        }
        let n = self.num_steps();
        if (rows.len() != n && rows.len() != n + 1) || rows.iter().any(|v| !v.is_finite()) {
            return Err(err_op(
                "Sampler::with_table",
                format!(
                    "table '{name}' must have {n} or {} finite entries, got {}",
                    n + 1,
                    rows.len()
                ),
            ));
        }
        self.tables.insert(name, rows);
        Ok(self)
    }

    /// Attach a named per-step tensor table bound as data via [`Step::tensor`].
    /// Every row must share the exact same [`TensorDesc`]; rows are pre-uploaded ONCE before step 0
    /// so CUDA Graph capture/replay incurs ZERO re-recording and ZERO per-step H2D.
    pub fn with_tensor_table(
        mut self,
        name: &'static str,
        rows: Vec<HostTensor>,
    ) -> AuthorResult<Self> {
        if name.starts_with("__") {
            return Err(err_op(
                "Sampler::with_tensor_table",
                format!("tensor table name '{name}' uses reserved internal prefix '__'"),
            ));
        }
        let n = self.num_steps();
        if rows.len() != n && rows.len() != n + 1 {
            return Err(err_op(
                "Sampler::with_tensor_table",
                format!(
                    "tensor table '{name}' must have {n} or {} entries, got {}",
                    n + 1,
                    rows.len()
                ),
            ));
        }
        let first_desc = rows
            .first()
            .ok_or_else(|| err_op("Sampler::with_tensor_table", "tensor table cannot be empty"))?
            .desc();
        for (i, row) in rows.iter().enumerate().skip(1) {
            if row.desc() != first_desc {
                return Err(err_shape(
                    "Sampler::with_tensor_table",
                    format!(
                        "tensor table '{name}' row {i} desc {:?} != row 0 desc {:?}",
                        row.desc(),
                        first_desc
                    ),
                ));
            }
        }
        self.tensor_tables.insert(name, rows);
        Ok(self)
    }

    pub(crate) fn tensor_table_desc(&self, name: &str) -> AuthorResult<TensorDesc> {
        self.tensor_tables
            .get(name)
            .and_then(|rows| rows.first())
            .map(|row| row.desc().clone())
            .ok_or_else(|| {
                err_op(
                    "Step::tensor",
                    format!("step tensor table '{name}' is not bound on this Sampler"),
                )
            })
    }

    pub(crate) fn resolve_tensor_table(
        &self,
        name: &str,
        step_index: usize,
    ) -> AuthorResult<&HostTensor> {
        let rows = self.tensor_tables.get(name).ok_or_else(|| {
            err_op(
                "Step::tensor",
                format!("step tensor table '{name}' is not bound on this Sampler"),
            )
        })?;
        rows.get(step_index).ok_or_else(|| {
            err_op(
                "Step::tensor",
                format!(
                    "step index {step_index} out of bounds for tensor table '{name}' (len {})",
                    rows.len()
                ),
            )
        })
    }

    /// Attach per-step structural regime IDs (`len == num_steps`) read via [`Step::regime`] so
    /// steps sharing a regime (e.g. dense prefix vs sparse suffix) reuse one compiled graph.
    pub fn with_step_regimes(mut self, regimes: Vec<u32>) -> AuthorResult<Self> {
        let n = self.num_steps();
        if regimes.len() != n {
            return Err(err_op(
                "Sampler::with_step_regimes",
                format!("step regimes must have {n} entries, got {}", regimes.len()),
            ));
        }
        self.step_regimes = Some(regimes);
        Ok(self)
    }

    /// Configure global `(step_offset, total_steps)` for multi-phase schedules so progress events
    /// and cooperative `StepYieldGate` boundaries use global step coordinates across phases.
    pub fn with_step_window(
        mut self,
        step_offset: usize,
        total_steps: usize,
    ) -> AuthorResult<Self> {
        let n = self.num_steps();
        if total_steps == 0 || step_offset.saturating_add(n) > total_steps {
            return Err(err_op(
                "Sampler::with_step_window",
                format!(
                    "step window [{step_offset}..{}) exceeds total_steps={total_steps}",
                    step_offset.saturating_add(n)
                ),
            ));
        }
        self.global_step_offset = step_offset;
        self.global_total_steps = Some(total_steps);
        Ok(self)
    }

    /// Configure the progress stage label (`Some("denoising")`) or suppress progress emission
    /// (`None`, e.g. for distributed follower ranks or inner refinement passes).
    #[inline]
    pub fn with_progress_stage(mut self, stage: Option<&'static str>) -> Self {
        self.progress_stage = stage;
        self
    }

    #[inline]
    pub fn step_regime_at(&self, index: usize) -> u32 {
        self.step_regimes
            .as_ref()
            .and_then(|r| r.get(index).copied())
            .unwrap_or(0)
    }

    #[inline]
    pub fn global_step_index(&self, local_index: usize) -> usize {
        self.global_step_offset.saturating_add(local_index)
    }

    #[inline]
    pub fn global_total_steps(&self) -> usize {
        self.global_total_steps.unwrap_or_else(|| self.num_steps())
    }

    #[inline]
    pub fn progress_stage(&self) -> Option<&'static str> {
        self.progress_stage
    }

    /// Attach a deterministic [`NoiseStream`] backing [`Step::noise`] draws during sampling.
    #[inline]
    pub fn with_noise(mut self, stream: NoiseStream) -> Self {
        self.noise_stream = Some(stream);
        self
    }

    #[inline]
    pub fn kind(&self) -> SamplerKind {
        self.kind
    }

    #[inline]
    pub fn predicts(&self) -> PredictionKind {
        self.predicts
    }

    #[inline]
    pub fn sigma_space(&self) -> SigmaSpace {
        self.sigma_space
    }

    #[inline]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    #[inline]
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    #[inline]
    pub fn num_steps(&self) -> usize {
        self.sigmas.len().saturating_sub(1)
    }

    #[inline]
    pub(crate) fn requires_noise(&self) -> bool {
        matches!(
            self.kind,
            SamplerKind::EulerAncestral { eta } | SamplerKind::Ddim { eta } if eta > 0.0
        )
    }

    #[inline]
    pub(crate) fn noise_stream(&self) -> Option<&NoiseStream> {
        self.noise_stream.as_ref()
    }

    #[inline]
    pub(crate) fn model_timestep_at(&self, index: usize) -> f32 {
        self.model_timesteps
            .get(index)
            .copied()
            .unwrap_or_else(|| self.sigmas.get(index).copied().unwrap_or(0.0))
    }

    #[inline]
    pub(crate) fn is_step_terminal(&self, step: &StepInfo) -> bool {
        step.is_terminal()
    }

    /// Yield **ONE [`StepInfo`] per accepted logical update** (`len == self.num_steps()`).
    pub fn steps(&self) -> impl ExactSizeIterator<Item = StepInfo> + DoubleEndedIterator + '_ {
        let total = self.num_steps();
        let offset = self.schedule_offset;
        let sampler_ctx = Arc::new(self.clone());
        let predicts = self.predicts;
        let sigma_space = self.sigma_space;
        let noise_stream = self.noise_stream.clone();
        let increasing = self.increasing;
        (0..total).map(move |index| {
            let sigma = self.sigmas[index];
            let sigma_next = self.sigmas[index + 1];
            let timestep = self.model_timestep_at(index);
            let is_terminal = if increasing {
                sigma_next >= 1.0
            } else {
                sigma_next <= 0.0
            };
            let mut row_tables = BTreeMap::new();
            for (&name, rows) in &self.tables {
                if let Some(&val) = rows.get(index) {
                    row_tables.insert(name, val);
                }
            }
            StepInfo {
                index,
                schedule_index: offset + index,
                total,
                sigma,
                sigma_next,
                timestep,
                regime: self.step_regime_at(index),
                stream_active_mask: 0,
                is_terminal,
                tables: Arc::new(row_tables),
                noise_stream: noise_stream.clone(),
                guided: false,
                predicts,
                sigma_space,
                sampler_ctx: Some(Arc::clone(&sampler_ctx)),
            }
        })
    }

    /// Number of persistent on-device history tensors required by this integrator.
    #[inline]
    pub fn history_len(&self) -> usize {
        match self.kind {
            SamplerKind::Dpm2m => 1,
            SamplerKind::UniPc { .. } => 3,
            SamplerKind::Euler
            | SamplerKind::Heun
            | SamplerKind::Ddim { .. }
            | SamplerKind::EulerAncestral { .. }
            | SamplerKind::PiFlow { .. } => 0,
        }
    }

    /// Allocate zero-initialized F32 device history tensors matching `like` for stateful
    /// multistep samplers (`Dpm2m`, `UniPc`) (`API-REVISION` A3).
    pub fn history<'r>(
        &self,
        req: &mut Request<'r>,
        like: &Tensor<'r>,
    ) -> AuthorResult<Vec<Tensor<'r>>> {
        let count = self.history_len();
        let mut out = Vec::with_capacity(count);
        let desc = TensorDesc::new(like.shape().to_vec(), DType::F32, like.layout());
        for _ in 0..count {
            out.push(req.zeros(desc.clone())?);
        }
        Ok(out)
    }

    #[inline]
    fn alpha_sigma_at(&self, index: usize) -> (f64, f64) {
        let s = f64::from(self.sigmas[index]);
        match self.schedule_space() {
            ScheduleSpace::FlowDecreasing => (1.0 - s, s),
            ScheduleSpace::FlowIncreasing => (s, 1.0 - s),
            ScheduleSpace::VarianceExploding => (1.0, s),
            ScheduleSpace::Vp => {
                let a_bar = self
                    .vp_alphas
                    .as_ref()
                    .and_then(|v| v.get(index).copied())
                    .map(f64::from)
                    .unwrap_or(1.0);
                (a_bar.max(0.0).sqrt(), (1.0 - a_bar).max(0.0).sqrt())
            }
        }
    }

    fn stage_coords(
        &self,
        stage: StageSigmaKind,
        step_index: usize,
    ) -> AuthorResult<(f64, f64, f64)> {
        let s0 = *self.sigmas.get(step_index).ok_or_else(|| {
            err_op(
                "Step::table",
                format!("step index {step_index} out of bounds"),
            )
        })?;
        let s1 = *self.sigmas.get(step_index + 1).ok_or_else(|| {
            err_op(
                "Step::table",
                format!("step index {} out of bounds", step_index + 1),
            )
        })?;
        let (s_stage, vp_a_bar) = match stage {
            StageSigmaKind::Primary => (
                f64::from(s0),
                self.vp_alphas
                    .as_ref()
                    .and_then(|v| v.get(step_index).copied())
                    .map(f64::from),
            ),
            StageSigmaKind::HeunNext => (
                f64::from(s1),
                self.vp_alphas
                    .as_ref()
                    .and_then(|v| v.get(step_index + 1).copied())
                    .map(f64::from),
            ),
            StageSigmaKind::PiFlowSubstep { k, substeps } => {
                let frac = f64::from(k) / f64::from(substeps.max(1));
                let s_k = f64::from(s0) + frac * (f64::from(s1) - f64::from(s0));
                let a_k = self.vp_alphas.as_ref().map(|_| 1.0 / (1.0 + s_k * s_k));
                (s_k, a_k)
            }
        };
        let (alpha, noise_sigma) = match self.schedule_space() {
            ScheduleSpace::FlowDecreasing => (1.0 - s_stage, s_stage),
            ScheduleSpace::FlowIncreasing => (s_stage, 1.0 - s_stage),
            ScheduleSpace::VarianceExploding => (1.0, s_stage),
            ScheduleSpace::Vp => {
                let a_bar = vp_a_bar.unwrap_or(1.0);
                (a_bar.max(0.0).sqrt(), (1.0 - a_bar).max(0.0).sqrt())
            }
        };
        Ok((s_stage, alpha, noise_sigma))
    }

    fn resolve_stage_table_value(
        &self,
        stage: StageSigmaKind,
        base_name: &str,
        step_index: usize,
    ) -> AuthorResult<f32> {
        let (s_stage, alpha, noise_sigma) = self.stage_coords(stage, step_index)?;
        match base_name {
            "__alpha" => Ok(alpha as f32),
            "__inv_alpha" => {
                if alpha.abs() <= 1e-12 {
                    return Err(err_op(
                        "Step::table",
                        format!(
                            "singular inversion 1/alpha at step {step_index} (sigma={s_stage}, alpha={alpha:.3e}): signal coefficient is zero"
                        ),
                    ));
                }
                Ok((1.0 / alpha) as f32)
            }
            "__noise_sigma" => Ok(noise_sigma as f32),
            "__inv_noise_sigma" => {
                if noise_sigma.abs() <= 1e-12 {
                    return Err(err_op(
                        "Step::table",
                        format!(
                            "singular inversion 1/noise_sigma at step {step_index} (sigma={s_stage}, noise_sigma={noise_sigma:.3e}): noise coefficient is zero"
                        ),
                    ));
                }
                Ok((1.0 / noise_sigma) as f32)
            }
            "__one_minus_t" => Ok((1.0 - s_stage) as f32),
            "__v_x0_x_coeff" | "__v_x0_v_coeff" | "__v_eps_x_coeff" | "__v_eps_v_coeff" => {
                let (x0_x, x0_v, eps_x, eps_v) = match self.schedule_space() {
                    ScheduleSpace::Vp => (alpha, noise_sigma, noise_sigma, alpha),
                    ScheduleSpace::VarianceExploding => {
                        let denom = s_stage * s_stage + 1.0;
                        let sqrt_denom = denom.sqrt();
                        (
                            1.0 / denom,
                            s_stage / sqrt_denom,
                            s_stage / denom,
                            1.0 / sqrt_denom,
                        )
                    }
                    ScheduleSpace::FlowDecreasing | ScheduleSpace::FlowIncreasing => {
                        return Err(err_op(
                            "Step::table",
                            "v-prediction coefficients are undefined on rectified-flow grids",
                        ));
                    }
                };
                Ok(match base_name {
                    "__v_x0_x_coeff" => x0_x as f32,
                    "__v_x0_v_coeff" => x0_v as f32,
                    "__v_eps_x_coeff" => eps_x as f32,
                    "__v_eps_v_coeff" => eps_v as f32,
                    _ => unreachable!(),
                })
            }
            other => Err(err_op(
                "Step::table",
                format!("unknown stage sampler table '{other}'"),
            )),
        }
    }

    /// Resolve a user-attached or internal per-step scalar table value for `step_index`.
    /// Internal `__`-prefixed solver keys are never shadowed by user tables (`AUDIT.md` P1).
    pub(crate) fn resolve_table_value(&self, name: &str, step_index: usize) -> AuthorResult<f32> {
        if !name.starts_with("__")
            && let Some(rows) = self.tables.get(name)
        {
            return rows.get(step_index).copied().ok_or_else(|| {
                err_op(
                    "Step::table",
                    format!(
                        "step index {step_index} out of bounds for table '{name}' (len {})",
                        rows.len()
                    ),
                )
            });
        }
        let s = *self.sigmas.get(step_index).ok_or_else(|| {
            err_op(
                "Step::table",
                format!("step index {step_index} out of bounds"),
            )
        })?;
        let s_next = *self.sigmas.get(step_index + 1).ok_or_else(|| {
            err_op(
                "Step::table",
                format!("step index {} out of bounds", step_index + 1),
            )
        })?;
        let s64 = f64::from(s);
        let sn64 = f64::from(s_next);

        let (stage_kind, base_name) = parse_stage_prefix(name, self.kind);
        if matches!(
            base_name,
            "__alpha"
                | "__inv_alpha"
                | "__noise_sigma"
                | "__inv_noise_sigma"
                | "__one_minus_t"
                | "__v_x0_x_coeff"
                | "__v_x0_v_coeff"
                | "__v_eps_x_coeff"
                | "__v_eps_v_coeff"
        ) {
            return self.resolve_stage_table_value(stage_kind, base_name, step_index);
        }

        match name {
            "__timestep_next" => Ok(self.model_timestep_at(step_index + 1)),
            "__euler_x_coeff" | "__euler_x0_coeff" => {
                let (a0, sig0) = self.alpha_sigma_at(step_index);
                let (a1, sig1) = self.alpha_sigma_at(step_index + 1);
                let (cx, cx0) = if sig0 <= 1e-12 {
                    (0.0, a1)
                } else {
                    let r = sig1 / sig0;
                    (r, a1 - a0 * r)
                };
                Ok(match name {
                    "__euler_x_coeff" => cx as f32,
                    "__euler_x0_coeff" => cx0 as f32,
                    _ => unreachable!(),
                })
            }
            "__dpm_sc" | "__dpm_cc" | "__dpm_pc" => {
                let cur = self.alpha_sigma_at(step_index);
                let next = self.alpha_sigma_at(step_index + 1);
                let prev = (step_index > 0).then(|| self.alpha_sigma_at(step_index - 1));
                let (sc, cc, pc) = dpm_2m_coeffs_alpha_sigma(cur, next, prev);
                Ok(match name {
                    "__dpm_sc" => sc,
                    "__dpm_cc" => cc,
                    "__dpm_pc" => pc,
                    _ => unreachable!(),
                })
            }
            "__unipc_c_x" | "__unipc_c_last" | "__unipc_c_m0" | "__unipc_c_p"
            | "__unipc_c_corr" | "__unipc_p_cur" | "__unipc_p_m0" | "__unipc_p_p" => {
                let (max_order, bh2) = match self.kind {
                    SamplerKind::UniPc { order, bh2 } => (usize::from(order.clamp(1, 2)), bh2),
                    _ => (2, true),
                };
                let cur = self.alpha_sigma_at(step_index);
                let next = self.alpha_sigma_at(step_index + 1);
                let (c_x, c_last, c_m0, c_p, c_corr) = if step_index == 0 {
                    (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32)
                } else {
                    let prev0 = self.alpha_sigma_at(step_index - 1);
                    let prev1 = (step_index >= 2).then(|| self.alpha_sigma_at(step_index - 2));
                    let prev_ord = if cur.1 <= 0.0 {
                        1
                    } else {
                        max_order.min(step_index)
                    };
                    let (xs, m0c, pc, cc) =
                        unipc_coeffs_alpha_sigma(cur, prev0, prev1, prev_ord, true, bh2);
                    (0.0_f32, xs, m0c, pc, cc)
                };
                let ord = if next.1 <= 0.0 {
                    1
                } else {
                    max_order.min(step_index + 1)
                };
                let prev0 = (step_index >= 1).then(|| self.alpha_sigma_at(step_index - 1));
                let (p_cur, p_m0, p_p, _) =
                    unipc_coeffs_alpha_sigma(next, cur, prev0, ord, false, bh2);
                Ok(match name {
                    "__unipc_c_x" => c_x,
                    "__unipc_c_last" => c_last,
                    "__unipc_c_m0" => c_m0,
                    "__unipc_c_p" => c_p,
                    "__unipc_c_corr" => c_corr,
                    "__unipc_p_cur" => p_cur,
                    "__unipc_p_m0" => p_m0,
                    "__unipc_p_p" => p_p,
                    _ => unreachable!(),
                })
            }
            "__ddim_c_x0" | "__ddim_c_eps" | "__ddim_c_noise" => {
                let eta = match self.kind {
                    SamplerKind::Ddim { eta } => f64::from(eta),
                    _ => 0.0,
                };
                let (c_x0, c_eps, c_noise) = if let Some(ref alphas) = self.vp_alphas {
                    let a_t = f64::from(alphas[step_index]);
                    let a_prev = f64::from(alphas[step_index + 1]);
                    let sig_ddim = if a_prev >= 1.0 || (1.0 - a_t) <= 1e-12 {
                        0.0
                    } else {
                        eta * (((1.0 - a_prev) / (1.0 - a_t)) * (1.0 - a_t / a_prev).max(0.0))
                            .max(0.0)
                            .sqrt()
                    };
                    let dir = (1.0 - a_prev - sig_ddim * sig_ddim).max(0.0).sqrt();
                    (a_prev.max(0.0).sqrt() as f32, dir as f32, sig_ddim as f32)
                } else {
                    let (_, sig0) = self.alpha_sigma_at(step_index);
                    let (a1, sig1) = self.alpha_sigma_at(step_index + 1);
                    let sig_up = if sig1 <= 0.0 || sig0 <= 1e-12 {
                        0.0
                    } else {
                        let raw = eta
                            * ((sig1 * sig1 * (sig0 * sig0 - sig1 * sig1).max(0.0))
                                / (sig0 * sig0))
                                .sqrt();
                        raw.min(sig1)
                    };
                    let sig_down = (sig1 * sig1 - sig_up * sig_up).max(0.0).sqrt();
                    (a1 as f32, sig_down as f32, sig_up as f32)
                };
                Ok(match name {
                    "__ddim_c_x0" => c_x0,
                    "__ddim_c_eps" => c_eps,
                    "__ddim_c_noise" => c_noise,
                    _ => unreachable!(),
                })
            }
            "__anc_c_x" | "__anc_c_x0" | "__anc_sigma_up" => {
                let eta = match self.kind {
                    SamplerKind::EulerAncestral { eta } => f64::from(eta),
                    _ => 1.0,
                };
                let (a0, sig0) = self.alpha_sigma_at(step_index);
                let (a1, sig1) = self.alpha_sigma_at(step_index + 1);
                if matches!(self.schedule_space(), ScheduleSpace::FlowDecreasing | ScheduleSpace::FlowIncreasing) {
                    // Down to less noise than the next step has, and up to it again. As the picture is `1 - sigma` of the mix,
                    // it's scaled as well (Lightricks' `EulerAncestralDiffusionStep`, ComfyUI's `euler_ancestral` for flows).
                    let share = if sig0 <= 1e-12 { 0.0 } else { sig1 / sig0 * (1.0 + (sig1 / sig0 - 1.0) * eta) };
                    let rescale = a1 / (1.0 - sig0 * share);
                    let kept = rescale * share * sig0;
                    return Ok(match name {
                        "__anc_c_x" => rescale * share,
                        "__anc_c_x0" => rescale * (1.0 - share),
                        _ => (sig1 * sig1 - kept * kept).max(0.0).sqrt(),
                    } as f32);
                }
                let (sig_up, sig_down) = if let Some(ref alphas) = self.vp_alphas {
                    let a_t = f64::from(alphas[step_index]);
                    let a_prev = f64::from(alphas[step_index + 1]);
                    let su = if a_prev >= 1.0 || (1.0 - a_t) <= 1e-12 {
                        0.0
                    } else {
                        (eta * (((1.0 - a_prev) / (1.0 - a_t)) * (1.0 - a_t / a_prev).max(0.0))
                            .max(0.0)
                            .sqrt())
                        .min(sig1)
                    };
                    (su, (sig1 * sig1 - su * su).max(0.0).sqrt())
                } else {
                    let su = if sig1 <= 0.0 || sig0 <= 1e-12 {
                        0.0
                    } else {
                        let raw = eta
                            * ((sig1 * sig1 * (sig0 * sig0 - sig1 * sig1).max(0.0))
                                / (sig0 * sig0))
                                .sqrt();
                        raw.min(sig1)
                    };
                    (su, (sig1 * sig1 - su * su).max(0.0).sqrt())
                };
                let (c_x, c_x0) = if sig0 <= 1e-12 {
                    (0.0, a1)
                } else {
                    let cx = sig_down / sig0;
                    (cx, a1 - a0 * cx)
                };
                Ok(match name {
                    "__anc_c_x" => c_x as f32,
                    "__anc_c_x0" => c_x0 as f32,
                    "__anc_sigma_up" => sig_up as f32,
                    _ => unreachable!(),
                })
            }
            _ if name.starts_with("__piflow_sigma_") => {
                let k: usize = name["__piflow_sigma_".len()..]
                    .parse()
                    .map_err(|_| err_op("Step::table", format!("invalid piflow table '{name}'")))?;
                let sub = match self.kind {
                    SamplerKind::PiFlow { substeps } => substeps.max(1) as usize,
                    _ => 1,
                };
                let frac = (k as f64) / (sub as f64);
                Ok((s64 + frac * (sn64 - s64)) as f32)
            }
            _ if name.starts_with("__piflow_timestep_") => {
                let k: usize = name["__piflow_timestep_".len()..]
                    .parse()
                    .map_err(|_| err_op("Step::table", format!("invalid piflow table '{name}'")))?;
                let sub = match self.kind {
                    SamplerKind::PiFlow { substeps } => substeps.max(1) as usize,
                    _ => 1,
                };
                let frac = (k as f64) / (sub as f64);
                let t0 = f64::from(self.model_timestep_at(step_index));
                let t1 = f64::from(self.model_timestep_at(step_index + 1));
                Ok((t0 + frac * (t1 - t0)) as f32)
            }
            "__piflow_dt_sub" => {
                let sub = match self.kind {
                    SamplerKind::PiFlow { substeps } => f64::from(substeps.max(1)),
                    _ => 1.0,
                };
                Ok(((sn64 - s64) / sub) as f32)
            }
            other => Err(err_op(
                "Step::table",
                format!("unknown sampler table '{other}'"),
            )),
        }
    }

    fn scale_stage_table<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x: Value<'g>,
        base_name: &str,
    ) -> AuthorResult<Value<'g>> {
        let qualified = st.stage_kind().qualify_table_name(base_name);
        let fallback =
            self.resolve_stage_table_value(st.stage_kind(), base_name, st.host_index_raw())?;
        scale_with_step_or_const(ops, st, x, qualified.as_ref(), fallback)
    }

    fn validate_prediction(&self, op: &str, pred: Prediction<'_>) -> AuthorResult<()> {
        if pred.kind() != self.predicts {
            return Err(err_op(
                op,
                format!(
                    "prediction {:?} does not match sampler's declared PredictionKind::{:?}",
                    pred.kind(),
                    self.predicts
                ),
            ));
        }
        Ok(())
    }

    /// Convert any valid [`Prediction`] at `st`'s current stage coordinates into the probability-
    /// flow ODE derivative `d` (used by `Heun` and `PiFlow` at EVERY stage with that stage's own
    /// sigma/alpha!).
    fn prediction_to_ode_deriv_f32<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x_f32: Value<'g>,
        pred: Prediction<'g>,
    ) -> AuthorResult<Value<'g>> {
        let (p_f32, _) = to_f32_op(ops, pred.value())?;
        check_same_shape(ops, x_f32, p_f32, "prediction_to_ode_deriv")?;
        match self.schedule_space() {
            ScheduleSpace::FlowDecreasing => match pred {
                Prediction::Velocity(_) => Ok(p_f32),
                Prediction::Sample(_) => {
                    // v = (x - x0) / s_stage
                    let diff = ops.subtract(x_f32, p_f32)?;
                    self.scale_stage_table(ops, st, diff, "__inv_noise_sigma")
                }
                Prediction::Epsilon(_) => {
                    // v = (eps - x) / (1 - s_stage)
                    let diff = ops.subtract(p_f32, x_f32)?;
                    self.scale_stage_table(ops, st, diff, "__inv_alpha")
                }
                Prediction::V(_) => Err(err_op(
                    "prediction_to_ode_deriv",
                    "Prediction::V is unsupported on rectified-flow grids",
                )),
            },
            ScheduleSpace::FlowIncreasing => match pred {
                Prediction::Velocity(_) => Ok(p_f32),
                Prediction::Sample(_) => {
                    // v = (x0 - x) / (1 - t_stage)
                    let diff = ops.subtract(p_f32, x_f32)?;
                    self.scale_stage_table(ops, st, diff, "__inv_noise_sigma")
                }
                Prediction::Epsilon(_) => {
                    // v = (x - eps) / t_stage
                    let diff = ops.subtract(x_f32, p_f32)?;
                    self.scale_stage_table(ops, st, diff, "__inv_alpha")
                }
                Prediction::V(_) => Err(err_op(
                    "prediction_to_ode_deriv",
                    "Prediction::V is unsupported on rectified-flow grids",
                )),
            },
            ScheduleSpace::VarianceExploding => match pred {
                Prediction::Epsilon(_) => Ok(p_f32),
                Prediction::Sample(_) => {
                    // d = (x - x0) / s_stage
                    let diff = ops.subtract(x_f32, p_f32)?;
                    self.scale_stage_table(ops, st, diff, "__inv_noise_sigma")
                }
                Prediction::V(_) => self.prediction_to_eps_f32(ops, st, x_f32, pred),
                Prediction::Velocity(_) => Err(err_op(
                    "prediction_to_ode_deriv",
                    "Prediction::Velocity is unsupported on VarianceExploding grids",
                )),
            },
            ScheduleSpace::Vp => self.prediction_to_eps_f32(ops, st, x_f32, pred),
        }
    }

    fn prediction_to_x0_f32<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x_f32: Value<'g>,
        pred: Prediction<'g>,
    ) -> AuthorResult<Value<'g>> {
        let (p_f32, _) = to_f32_op(ops, pred.value())?;
        check_same_shape(ops, x_f32, p_f32, "prediction_to_x0")?;
        match pred {
            Prediction::Sample(_) => Ok(p_f32),
            Prediction::Velocity(_) => match self.schedule_space() {
                ScheduleSpace::FlowDecreasing => {
                    // x0 = x - t * v
                    let sv = ops.scale_by(p_f32, st.sigma())?;
                    ops.subtract(x_f32, sv)
                }
                ScheduleSpace::FlowIncreasing => {
                    // x0 = x + (1 - t) * v
                    let term = self.scale_stage_table(ops, st, p_f32, "__one_minus_t")?;
                    ops.add(x_f32, term)
                }
                ScheduleSpace::VarianceExploding | ScheduleSpace::Vp => Err(err_op(
                    "prediction_to_x0",
                    "Prediction::Velocity is unsupported on VarianceExploding/Vp grids",
                )),
            },
            Prediction::Epsilon(_) => match self.schedule_space() {
                ScheduleSpace::VarianceExploding => {
                    // x0 = x - sigma * eps
                    let se = ops.scale_by(p_f32, st.sigma())?;
                    ops.subtract(x_f32, se)
                }
                ScheduleSpace::FlowDecreasing => {
                    // x0 = (x - sigma * eps) / (1 - sigma)
                    let se = ops.scale_by(p_f32, st.sigma())?;
                    let num = ops.subtract(x_f32, se)?;
                    self.scale_stage_table(ops, st, num, "__inv_alpha")
                }
                ScheduleSpace::FlowIncreasing | ScheduleSpace::Vp => {
                    // x0 = (x - noise_sigma * eps) / alpha
                    let se = self.scale_stage_table(ops, st, p_f32, "__noise_sigma")?;
                    let num = ops.subtract(x_f32, se)?;
                    self.scale_stage_table(ops, st, num, "__inv_alpha")
                }
            },
            Prediction::V(_) => match self.schedule_space() {
                ScheduleSpace::Vp | ScheduleSpace::VarianceExploding => {
                    let a_term = self.scale_stage_table(ops, st, x_f32, "__v_x0_x_coeff")?;
                    let b_term = self.scale_stage_table(ops, st, p_f32, "__v_x0_v_coeff")?;
                    ops.subtract(a_term, b_term)
                }
                ScheduleSpace::FlowDecreasing | ScheduleSpace::FlowIncreasing => Err(err_op(
                    "prediction_to_x0",
                    "Prediction::V is unsupported on rectified-flow grids",
                )),
            },
        }
    }

    fn prediction_to_eps_f32<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x_f32: Value<'g>,
        pred: Prediction<'g>,
    ) -> AuthorResult<Value<'g>> {
        let (p_f32, _) = to_f32_op(ops, pred.value())?;
        check_same_shape(ops, x_f32, p_f32, "prediction_to_eps")?;
        match pred {
            Prediction::Epsilon(_) => Ok(p_f32),
            Prediction::V(_) => match self.schedule_space() {
                ScheduleSpace::Vp | ScheduleSpace::VarianceExploding => {
                    let a_term = self.scale_stage_table(ops, st, x_f32, "__v_eps_x_coeff")?;
                    let b_term = self.scale_stage_table(ops, st, p_f32, "__v_eps_v_coeff")?;
                    ops.add(a_term, b_term)
                }
                ScheduleSpace::FlowDecreasing | ScheduleSpace::FlowIncreasing => Err(err_op(
                    "prediction_to_eps",
                    "Prediction::V is unsupported on rectified-flow grids",
                )),
            },
            Prediction::Velocity(_) => match self.schedule_space() {
                ScheduleSpace::FlowDecreasing => {
                    // eps = x + (1 - t) * v
                    let term = self.scale_stage_table(ops, st, p_f32, "__one_minus_t")?;
                    ops.add(x_f32, term)
                }
                ScheduleSpace::FlowIncreasing => {
                    // eps = x - t * v
                    let term = ops.scale_by(p_f32, st.sigma())?;
                    ops.subtract(x_f32, term)
                }
                ScheduleSpace::VarianceExploding | ScheduleSpace::Vp => Err(err_op(
                    "prediction_to_eps",
                    "Prediction::Velocity is unsupported on VarianceExploding/Vp grids",
                )),
            },
            Prediction::Sample(_) => {
                // eps = (x - alpha * x0) / noise_sigma
                let ax0 = if self.schedule_space() == ScheduleSpace::VarianceExploding {
                    p_f32
                } else {
                    self.scale_stage_table(ops, st, p_f32, "__alpha")?
                };
                let num = ops.subtract(x_f32, ax0)?;
                self.scale_stage_table(ops, st, num, "__inv_noise_sigma")
            }
        }
    }

    /// Record a single-evaluation on-device update (`API-REVISION` A3).
    ///
    /// - **Refuses** multi-stage / multistep integrators (`Heun`, `Dpm2m`, `UniPc`, `PiFlow`) with
    ///   a typed `AuthorError::InvalidOp` BEFORE recording any ops. Use [`Self::integrate_op`] for
    ///   those integrators.
    /// - **Refuses** any [`Prediction`] variant that does not match [`Self::predicts`].
    /// - **Refuses** stochastic `Ddim`/`EulerAncestral` (`eta > 0`) without [`Self::with_noise`].
    pub fn step_op<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x: Value<'g>,
        p: Prediction<'g>,
        hist: &[Value<'g>],
    ) -> AuthorResult<(Value<'g>, Vec<Value<'g>>)> {
        self.validate_prediction("Sampler::step_op", p)?;
        match self.kind {
            SamplerKind::Heun => {
                return Err(err_op(
                    "Sampler::step_op",
                    "Heun is a 2-stage integrator and cannot run via single-prediction step_op; use Sampler::integrate_op",
                ));
            }
            SamplerKind::Dpm2m => {
                return Err(err_op(
                    "Sampler::step_op",
                    "Dpm2m is a multistep integrator requiring schedule history; use Sampler::integrate_op",
                ));
            }
            SamplerKind::UniPc { .. } => {
                return Err(err_op(
                    "Sampler::step_op",
                    "UniPc is a multistep predictor-corrector requiring schedule history; use Sampler::integrate_op",
                ));
            }
            SamplerKind::PiFlow { .. } => {
                return Err(err_op(
                    "Sampler::step_op",
                    "PiFlow is a multi-substep integrator; use Sampler::integrate_op",
                ));
            }
            SamplerKind::Euler => {
                if !hist.is_empty() {
                    return Err(err_op(
                        "Sampler::step_op",
                        format!("Euler expects 0 history tensors, got {}", hist.len()),
                    ));
                }
                check_same_shape(ops, x, p.value(), "Sampler::step_op")?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let next_f32 = match p {
                    Prediction::Velocity(v) => {
                        let (v_f32, _) = to_f32_op(ops, v)?;
                        let delta = ops.scale_by(v_f32, st.dt())?;
                        ops.add(x_f32, delta)?
                    }
                    other => {
                        let x0 = self.prediction_to_x0_f32(ops, st, x_f32, other)?;
                        let idx = st.host_index_raw();
                        let cx = self.resolve_table_value("__euler_x_coeff", idx)?;
                        let cx0 = self.resolve_table_value("__euler_x0_coeff", idx)?;
                        let t_x = scale_with_step_or_const(ops, st, x_f32, "__euler_x_coeff", cx)?;
                        let t_x0 = scale_with_step_or_const(ops, st, x0, "__euler_x0_coeff", cx0)?;
                        ops.add(t_x, t_x0)?
                    }
                };
                Ok((from_f32_op(ops, next_f32, orig_dt)?, Vec::new()))
            }
            SamplerKind::Ddim { eta } => {
                if !hist.is_empty() {
                    return Err(err_op(
                        "Sampler::step_op",
                        format!("Ddim expects 0 history tensors, got {}", hist.len()),
                    ));
                }
                if eta > 0.0 && self.noise_stream.is_none() {
                    return Err(err_op(
                        "Sampler::step_op",
                        "Ddim with eta > 0 requires Sampler::with_noise(NoiseStream); refusing implicit seed 0",
                    ));
                }
                check_same_shape(ops, x, p.value(), "Sampler::step_op")?;
                let x_desc = ops.desc(x)?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let x0 = self.prediction_to_x0_f32(ops, st, x_f32, p)?;
                let eps = self.prediction_to_eps_f32(ops, st, x_f32, p)?;
                let idx = st.host_index_raw();
                let c_x0 = self.resolve_table_value("__ddim_c_x0", idx)?;
                let c_eps = self.resolve_table_value("__ddim_c_eps", idx)?;
                let t0 = scale_with_step_or_const(ops, st, x0, "__ddim_c_x0", c_x0)?;
                let t1 = scale_with_step_or_const(ops, st, eps, "__ddim_c_eps", c_eps)?;
                let mut next = ops.add(t0, t1)?;
                if eta > 0.0 {
                    let c_noise = self.resolve_table_value("__ddim_c_noise", idx)?;
                    let z = st.noise(0, &x_desc.shape, DType::F32)?;
                    let t2 = scale_with_step_or_const(ops, st, z, "__ddim_c_noise", c_noise)?;
                    next = ops.add(next, t2)?;
                }
                Ok((from_f32_op(ops, next, orig_dt)?, Vec::new()))
            }
            SamplerKind::EulerAncestral { eta } => {
                if !hist.is_empty() {
                    return Err(err_op(
                        "Sampler::step_op",
                        format!(
                            "EulerAncestral expects 0 history tensors, got {}",
                            hist.len()
                        ),
                    ));
                }
                if eta > 0.0 && self.noise_stream.is_none() {
                    return Err(err_op(
                        "Sampler::step_op",
                        "EulerAncestral with eta > 0 requires Sampler::with_noise(NoiseStream); refusing implicit seed 0",
                    ));
                }
                check_same_shape(ops, x, p.value(), "Sampler::step_op")?;
                let x_desc = ops.desc(x)?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let x0 = self.prediction_to_x0_f32(ops, st, x_f32, p)?;
                let idx = st.host_index_raw();
                let c_x = self.resolve_table_value("__anc_c_x", idx)?;
                let c_x0 = self.resolve_table_value("__anc_c_x0", idx)?;
                let t_x = scale_with_step_or_const(ops, st, x_f32, "__anc_c_x", c_x)?;
                let t_x0 = scale_with_step_or_const(ops, st, x0, "__anc_c_x0", c_x0)?;
                let mut next = ops.add(t_x, t_x0)?;
                if eta > 0.0 {
                    let sig_up = self.resolve_table_value("__anc_sigma_up", idx)?;
                    let z = st.noise(0, &x_desc.shape, DType::F32)?;
                    let noise_term =
                        scale_with_step_or_const(ops, st, z, "__anc_sigma_up", sig_up)?;
                    next = ops.add(next, noise_term)?;
                }
                Ok((from_f32_op(ops, next, orig_dt)?, Vec::new()))
            }
        }
    }

    /// Record ALL stages of one logical update inside a single recording (`API-REVISION` A3).
    ///
    /// - Drives `Euler`, `Heun` (preserving Heun's terminal Euler exception when `sigma_next <= 0`),
    ///   `Dpm2m`, `UniPc`, `Ddim`, `EulerAncestral`, and `PiFlow` strictly on device with bound
    ///   scalar inputs (zero per-step graph compiles!).
    pub fn integrate_op<'g, F>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x: Value<'g>,
        hist: &[Value<'g>],
        mut f: F,
    ) -> AuthorResult<(Value<'g>, Vec<Value<'g>>)>
    where
        F: FnMut(&Step<'g>, Value<'g>) -> AuthorResult<Prediction<'g>>,
    {
        match self.kind {
            SamplerKind::Euler | SamplerKind::Ddim { .. } | SamplerKind::EulerAncestral { .. } => {
                let pred = f(st, x)?;
                self.step_op(ops, st, x, pred, hist)
            }
            SamplerKind::Heun => {
                if !hist.is_empty() {
                    return Err(err_op(
                        "Sampler::integrate_op",
                        format!("Heun expects 0 history tensors, got {}", hist.len()),
                    ));
                }
                let st0 = st.clone().with_stage(0);
                let p0 = f(&st0, x)?;
                self.validate_prediction("Sampler::integrate_op", p0)?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let d0 = self.prediction_to_ode_deriv_f32(ops, &st0, x_f32, p0)?;
                if self.schedule_space() == ScheduleSpace::Vp {
                    // VP probability-flow ODE in EDM coordinates: x_edm = x_t / alpha_t,
                    // d(x_edm)/d(s_edm) = eps, x_{t_next} = alpha_{t_next} * x_edm_next.
                    let x_edm_0 = self.scale_stage_table(ops, &st0, x_f32, "__inv_alpha")?;
                    if st.is_terminal() {
                        let x_edm_next = ops.add(x_edm_0, ops.scale_by(d0, st.dt())?)?;
                        return Ok((from_f32_op(ops, x_edm_next, orig_dt)?, Vec::new()));
                    }
                    let next_ts =
                        try_step_table(st, "__timestep_next")?.unwrap_or_else(|| st.sigma_next());
                    let st1 = st.with_stage_at_next(1, next_ts);
                    let x_edm_pred = ops.add(x_edm_0, ops.scale_by(d0, st.dt())?)?;
                    let x_pred_f32 = self.scale_stage_table(ops, &st1, x_edm_pred, "__alpha")?;
                    let x_pred = from_f32_op(ops, x_pred_f32, orig_dt)?;
                    let p1 = f(&st1, x_pred)?;
                    self.validate_prediction("Sampler::integrate_op", p1)?;
                    let d1 = self.prediction_to_ode_deriv_f32(ops, &st1, x_pred_f32, p1)?;
                    let half_dt = ops.scale(st.dt(), 0.5)?;
                    let d_sum = ops.add(d0, d1)?;
                    let x_edm_next = ops.add(x_edm_0, ops.scale_by(d_sum, half_dt)?)?;
                    let next = self.scale_stage_table(ops, &st1, x_edm_next, "__alpha")?;
                    return Ok((from_f32_op(ops, next, orig_dt)?, Vec::new()));
                }
                if st.is_terminal() {
                    // Terminal Euler exception at sigma_next == 0 (or 1.0 when increasing).
                    let next = ops.add(x_f32, ops.scale_by(d0, st.dt())?)?;
                    return Ok((from_f32_op(ops, next, orig_dt)?, Vec::new()));
                }
                let x_pred_f32 = ops.add(x_f32, ops.scale_by(d0, st.dt())?)?;
                let x_pred = from_f32_op(ops, x_pred_f32, orig_dt)?;
                let next_ts =
                    try_step_table(st, "__timestep_next")?.unwrap_or_else(|| st.sigma_next());
                let st1 = st.with_stage_at_next(1, next_ts);
                let p1 = f(&st1, x_pred)?;
                self.validate_prediction("Sampler::integrate_op", p1)?;
                let d1 = self.prediction_to_ode_deriv_f32(ops, &st1, x_pred_f32, p1)?;
                // 0.5 is a structural constant of Heun (identical across every step!).
                let half_dt = ops.scale(st.dt(), 0.5)?;
                let d_sum = ops.add(d0, d1)?;
                let next = ops.add(x_f32, ops.scale_by(d_sum, half_dt)?)?;
                Ok((from_f32_op(ops, next, orig_dt)?, Vec::new()))
            }
            SamplerKind::Dpm2m => {
                if hist.len() > 1 {
                    return Err(err_op(
                        "Sampler::integrate_op",
                        format!("Dpm2m expects 0 or 1 history tensor, got {}", hist.len()),
                    ));
                }
                let p = f(st, x)?;
                self.validate_prediction("Sampler::integrate_op", p)?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let x0 = self.prediction_to_x0_f32(ops, st, x_f32, p)?;
                let idx = st.host_index_raw();
                let sc = self.resolve_table_value("__dpm_sc", idx)?;
                let cc = self.resolve_table_value("__dpm_cc", idx)?;
                let pc = self.resolve_table_value("__dpm_pc", idx)?;
                let t_x = scale_with_step_or_const(ops, st, x_f32, "__dpm_sc", sc)?;
                let t_x0 = scale_with_step_or_const(ops, st, x0, "__dpm_cc", cc)?;
                let mut next = ops.add(t_x, t_x0)?;
                if let Some(&prev_x0) = hist.first() {
                    check_same_shape(ops, x_f32, prev_x0, "Sampler::integrate_op(Dpm2m)")?;
                    let (prev_f32, _) = to_f32_op(ops, prev_x0)?;
                    let t_p = scale_with_step_or_const(ops, st, prev_f32, "__dpm_pc", pc)?;
                    next = ops.add(next, t_p)?;
                }
                Ok((from_f32_op(ops, next, orig_dt)?, vec![x0]))
            }
            SamplerKind::UniPc { .. } => {
                if hist.len() != 3 {
                    return Err(err_op(
                        "Sampler::integrate_op",
                        format!(
                            "UniPc expects 3 history tensors from Sampler::history, got {}",
                            hist.len()
                        ),
                    ));
                }
                let (prev_older, prev_newer, last_lat) = (hist[0], hist[1], hist[2]);
                check_same_shape(ops, x, prev_older, "Sampler::integrate_op(UniPc)")?;
                check_same_shape(ops, x, prev_newer, "Sampler::integrate_op(UniPc)")?;
                check_same_shape(ops, x, last_lat, "Sampler::integrate_op(UniPc)")?;
                let p = f(st, x)?;
                self.validate_prediction("Sampler::integrate_op", p)?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let (p_old, _) = to_f32_op(ops, prev_older)?;
                let (p_new, _) = to_f32_op(ops, prev_newer)?;
                let (l_lat, _) = to_f32_op(ops, last_lat)?;
                let x0 = self.prediction_to_x0_f32(ops, st, x_f32, p)?;
                let idx = st.host_index_raw();
                // Corrector stage (fixed arity across ALL steps -> 1 compiled graph for whole schedule!):
                let c_x = self.resolve_table_value("__unipc_c_x", idx)?;
                let c_last = self.resolve_table_value("__unipc_c_last", idx)?;
                let c_m0 = self.resolve_table_value("__unipc_c_m0", idx)?;
                let c_p = self.resolve_table_value("__unipc_c_p", idx)?;
                let c_corr = self.resolve_table_value("__unipc_c_corr", idx)?;
                let cur = ops.add(
                    scale_with_step_or_const(ops, st, x_f32, "__unipc_c_x", c_x)?,
                    scale_with_step_or_const(ops, st, l_lat, "__unipc_c_last", c_last)?,
                )?;
                let cur = ops.add(
                    cur,
                    scale_with_step_or_const(ops, st, p_new, "__unipc_c_m0", c_m0)?,
                )?;
                let cur = ops.add(
                    cur,
                    scale_with_step_or_const(ops, st, p_old, "__unipc_c_p", c_p)?,
                )?;
                let cur = ops.add(
                    cur,
                    scale_with_step_or_const(ops, st, x0, "__unipc_c_corr", c_corr)?,
                )?;
                // Predictor stage:
                let p_cur = self.resolve_table_value("__unipc_p_cur", idx)?;
                let p_m0 = self.resolve_table_value("__unipc_p_m0", idx)?;
                let p_p = self.resolve_table_value("__unipc_p_p", idx)?;
                let next = ops.add(
                    scale_with_step_or_const(ops, st, cur, "__unipc_p_cur", p_cur)?,
                    scale_with_step_or_const(ops, st, x0, "__unipc_p_m0", p_m0)?,
                )?;
                let next = ops.add(
                    next,
                    scale_with_step_or_const(ops, st, p_new, "__unipc_p_p", p_p)?,
                )?;
                Ok((from_f32_op(ops, next, orig_dt)?, vec![p_new, x0, cur]))
            }
            SamplerKind::PiFlow { substeps } => {
                if !hist.is_empty() {
                    return Err(err_op(
                        "Sampler::integrate_op",
                        format!("PiFlow expects 0 history tensors, got {}", hist.len()),
                    ));
                }
                let sub = substeps.max(1);
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let dt_sub_val = if let Some(v) = try_step_table(st, "__piflow_dt_sub")? {
                    v
                } else {
                    ops.scale(st.dt(), 1.0 / (sub as f32))?
                };
                if self.schedule_space() == ScheduleSpace::Vp {
                    let mut x_edm = self.scale_stage_table(ops, st, x_f32, "__inv_alpha")?;
                    for k in 0..sub {
                        let sigma_k = if k == 0 {
                            st.sigma()
                        } else {
                            let key = format!("__piflow_sigma_{k}");
                            if let Some(v) = try_step_table(st, &key)? {
                                v
                            } else {
                                let frac = (k as f32) / (sub as f32);
                                ops.add(st.sigma(), ops.scale(st.dt(), frac)?)?
                            }
                        };
                        let ts_k = if k == 0 {
                            st.timestep()
                        } else {
                            let key = format!("__piflow_timestep_{k}");
                            try_step_table(st, &key)?.unwrap_or(sigma_k)
                        };
                        let st_k = st.with_stage_sigma(k, sub, sigma_k, ts_k, dt_sub_val);
                        let cur_f32 = if k == 0 {
                            x_f32
                        } else {
                            self.scale_stage_table(ops, &st_k, x_edm, "__alpha")?
                        };
                        let cur_in = from_f32_op(ops, cur_f32, orig_dt)?;
                        let pk = f(&st_k, cur_in)?;
                        self.validate_prediction("Sampler::integrate_op", pk)?;
                        let dk = self.prediction_to_ode_deriv_f32(ops, &st_k, cur_f32, pk)?;
                        x_edm = ops.add(x_edm, ops.scale_by(dk, dt_sub_val)?)?;
                    }
                    let next_ts =
                        try_step_table(st, "__timestep_next")?.unwrap_or_else(|| st.sigma_next());
                    let st_end = st.with_stage_at_next(sub as u8, next_ts);
                    let next_f32 = self.scale_stage_table(ops, &st_end, x_edm, "__alpha")?;
                    return Ok((from_f32_op(ops, next_f32, orig_dt)?, Vec::new()));
                }
                let mut cur = x;
                for k in 0..sub {
                    let sigma_k = if k == 0 {
                        st.sigma()
                    } else {
                        let key = format!("__piflow_sigma_{k}");
                        if let Some(v) = try_step_table(st, &key)? {
                            v
                        } else {
                            let frac = (k as f32) / (sub as f32);
                            ops.add(st.sigma(), ops.scale(st.dt(), frac)?)?
                        }
                    };
                    let ts_k = if k == 0 {
                        st.timestep()
                    } else {
                        let key = format!("__piflow_timestep_{k}");
                        try_step_table(st, &key)?.unwrap_or(sigma_k)
                    };
                    let st_k = st.with_stage_sigma(k, sub, sigma_k, ts_k, dt_sub_val);
                    let pk = f(&st_k, cur)?;
                    self.validate_prediction("Sampler::integrate_op", pk)?;
                    let (cur_f32, _) = to_f32_op(ops, cur)?;
                    let dk = self.prediction_to_ode_deriv_f32(ops, &st_k, cur_f32, pk)?;
                    let next_f32 = ops.add(cur_f32, ops.scale_by(dk, dt_sub_val)?)?;
                    cur = from_f32_op(ops, next_f32, orig_dt)?;
                }
                Ok((cur, Vec::new()))
            }
        }
    }
}

// ============================================================================
// Host FP32 Reference Oracles (for numerical parity & unit testing)
// ============================================================================

/// Optimal CFG-Zero* projection scalar `s* = <cond, uncond> / (||uncond||^2 + eps)`.
pub fn cfg_zero_star_scale_f32(cond: &[f32], uncond: &[f32]) -> AuthorResult<f32> {
    check_len(cond, uncond, "cfg_zero_star_scale_f32")?;
    let (dot, u2) = cond
        .iter()
        .zip(uncond)
        .fold((0.0_f64, 0.0_f64), |(d, n), (&c, &u)| {
            (
                d + f64::from(c) * f64::from(u),
                n + f64::from(u) * f64::from(u),
            )
        });
    Ok(if u2 <= 1e-12 {
        0.0
    } else {
        (dot / (u2 + PROJ_EPS)) as f32
    })
}

/// Apply [`Guidance`] in strict FP32 host math (`Cfg`, `Apg`, `CfgZeroStar`).
pub fn apply_guidance_f32(
    guidance: Guidance,
    cond: &[f32],
    uncond: Option<&[f32]>,
    step_index: usize,
    apg_state: Option<&mut ApgState>,
) -> AuthorResult<Vec<f32>> {
    guidance.validate()?;
    match guidance {
        Guidance::Cfg { scale } => {
            let u = uncond.ok_or_else(|| err_op("apply_guidance_f32", "Cfg requires uncond"))?;
            check_len(cond, u, "apply_guidance_f32")?;
            Ok(cond
                .iter()
                .zip(u)
                .map(|(&c, &un)| un + scale * (c - un))
                .collect())
        }
        Guidance::CfgZeroStar {
            scale,
            zero_init_steps,
        } => {
            if step_index < (zero_init_steps as usize) {
                return Ok(vec![0.0_f32; cond.len()]);
            }
            let u = uncond
                .ok_or_else(|| err_op("apply_guidance_f32", "CfgZeroStar requires uncond"))?;
            check_len(cond, u, "apply_guidance_f32")?;
            let s = cfg_zero_star_scale_f32(cond, u)?;
            Ok(cond
                .iter()
                .zip(u)
                .map(|(&c, &un)| s * un + scale * (c - s * un))
                .collect())
        }
        Guidance::Apg {
            scale,
            momentum,
            norm_threshold,
        } => {
            let u = uncond.ok_or_else(|| err_op("apply_guidance_f32", "Apg requires uncond"))?;
            check_len(cond, u, "apply_guidance_f32")?;
            let mut diff: Vec<f32> = cond.iter().zip(u).map(|(&c, &un)| c - un).collect();
            if momentum != 0.0
                && let Some(st) = apg_state
            {
                match &mut st.running_avg {
                    Some(prev) if prev.len() == diff.len() => {
                        for (d, p) in diff.iter_mut().zip(prev.iter_mut()) {
                            *p = *d + momentum * *p;
                            *d = *p;
                        }
                    }
                    slot => *slot = Some(diff.clone()),
                }
            }
            if norm_threshold > 0.0 {
                let norm = diff
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt();
                if norm > f64::from(norm_threshold) && norm > 0.0 {
                    let s = (f64::from(norm_threshold) / norm) as f32;
                    for d in &mut diff {
                        *d *= s;
                    }
                }
            }
            let (dot, c2) = diff
                .iter()
                .zip(cond)
                .fold((0.0_f64, 0.0_f64), |(d, n), (&df, &c)| {
                    (
                        d + f64::from(df) * f64::from(c),
                        n + f64::from(c) * f64::from(c),
                    )
                });
            let (proj, k) = (
                if c2 > 1e-12 {
                    (dot / (c2 + PROJ_EPS)) as f32
                } else {
                    0.0
                },
                scale - 1.0,
            );
            Ok(cond
                .iter()
                .zip(&diff)
                .map(|(&c, &d)| c + k * (d - proj * c))
                .collect())
        }
    }
}

/// Host FP32 first-order rectified-flow Euler step (`latent += dt * pred`).
pub fn step_euler_f32(latent: &mut [f32], pred: &[f32], dt: f32) -> AuthorResult<()> {
    check_len(latent, pred, "step_euler_f32")?;
    for (x, &v) in latent.iter_mut().zip(pred) {
        *x += dt * v;
    }
    Ok(())
}

/// Host FP32 2nd-order Heun step applying optional `guidance` to **BOTH** slopes (Euler at `sigma_next <= 0`).
pub fn step_heun_f32<F>(
    latent: &mut [f32],
    step: StepInfo,
    guidance: Option<Guidance>,
    mut apg_state: Option<&mut ApgState>,
    mut eval: F,
) -> AuthorResult<()>
where
    F: FnMut(&[f32], f32, bool) -> AuthorResult<Vec<f32>>,
{
    if let Some(g) = guidance {
        g.validate()?;
    }
    let dt = step.dt();
    let mut eval_g = |x: &[f32], sigma: f32| -> AuthorResult<Vec<f32>> {
        let Some(g) = guidance else {
            return eval(x, sigma, true);
        };
        let cond = eval(x, sigma, true)?;
        if g.is_zero_init_step(step.index) {
            return apply_guidance_f32(g, &cond, None, step.index, None);
        }
        let uncond = eval(x, sigma, false)?;
        apply_guidance_f32(
            g,
            &cond,
            Some(&uncond),
            step.index,
            apg_state.as_deref_mut(),
        )
    };
    let v0 = eval_g(latent, step.sigma)?;
    check_len(latent, &v0, "step_heun_f32")?;
    if step.sigma_next <= 0.0 {
        return step_euler_f32(latent, &v0, dt);
    }
    let x_pred: Vec<f32> = latent.iter().zip(&v0).map(|(&x, &v)| x + dt * v).collect();
    let v1 = eval_g(&x_pred, step.sigma_next)?;
    check_len(latent, &v1, "step_heun_f32")?;
    for ((x, &a), &b) in latent.iter_mut().zip(&v0).zip(&v1) {
        *x += 0.5_f32 * dt * (a + b);
    }
    Ok(())
}

/// Host FP32 DPM-Solver++(2M) step sharing exact coefficients with [`Sampler::integrate_op`].
pub fn step_dpm_2m_f32(
    latent: &mut [f32],
    pred: &[f32],
    step: StepInfo,
    state: &mut Dpm2mState,
) -> AuthorResult<()> {
    check_len(latent, pred, "step_dpm_2m_f32")?;
    let sigma = f64::from(step.sigma());
    let x0: Vec<f32> = match step.predicts() {
        PredictionKind::Sample => pred.to_vec(),
        _ => latent
            .iter()
            .zip(pred)
            .map(|(&x, &v)| (f64::from(x) - sigma * f64::from(v)) as f32)
            .collect(),
    };
    let to_pair = |s: f64| match step.sigma_space() {
        SigmaSpace::Flow => (1.0 - s, s),
        SigmaSpace::VarianceExploding => (1.0, s),
    };
    let (sc, cc, pc) = dpm_2m_coeffs_alpha_sigma(
        to_pair(sigma),
        to_pair(f64::from(step.sigma_next())),
        state.prev_sigma.map(|ps| to_pair(f64::from(ps))),
    );
    let prev = if pc != 0.0 {
        state.prev_x0.as_deref()
    } else {
        None
    };
    for (i, (x, &m0)) in latent.iter_mut().zip(&x0).enumerate() {
        *x = sc * *x + cc * m0 + prev.map_or(0.0, |p| pc * p[i]);
    }
    state.prev_x0 = Some(x0);
    state.prev_sigma = Some(step.sigma());
    Ok(())
}

/// Host FP32 UniPC step sharing exact coefficients with [`Sampler::integrate_op`].
pub fn step_unipc_f32(
    latent: &mut [f32],
    pred: &[f32],
    step: StepInfo,
    state: &mut UniPcState,
) -> AuthorResult<()> {
    check_len(latent, pred, "step_unipc_f32")?;
    let sigma = f64::from(step.sigma());
    let space = step.sigma_space();
    let x0: Vec<f32> = match step.predicts() {
        PredictionKind::Sample => pred.to_vec(),
        _ => latent
            .iter()
            .zip(pred)
            .map(|(&x, &v)| x - step.sigma() * v)
            .collect(),
    };
    let cur = match state.last_latent.as_deref() {
        Some(last) if !state.outputs.is_empty() => unipc_update_f32(
            &state.outputs,
            &state.sigmas,
            sigma,
            last,
            state.last_order,
            Some(&x0),
            state.bh2,
            space,
        ),
        _ => latent.to_vec(),
    };
    if state.outputs.len() >= 2 {
        state.outputs.remove(0);
        state.sigmas.remove(0);
    }
    state.outputs.push(x0);
    state.sigmas.push(sigma);
    let ord = if step.sigma_next() <= 0.0 {
        1
    } else {
        usize::from(state.order).min(state.outputs.len())
    };
    state.last_order = ord;
    state.last_latent = Some(cur.clone());
    latent.copy_from_slice(&unipc_update_f32(
        &state.outputs,
        &state.sigmas,
        f64::from(step.sigma_next()),
        &cur,
        ord,
        None,
        state.bh2,
        space,
    ));
    Ok(())
}

// ============================================================================
// Internal Helpers & Integrator Coefficients
// ============================================================================

fn check_len(a: &[f32], b: &[f32], op: &str) -> AuthorResult<()> {
    if a.len() == b.len() {
        Ok(())
    } else {
        Err(err_shape(op, format!("len {} != {}", a.len(), b.len())))
    }
}

fn check_same_shape<'g>(ops: &Ops<'g>, a: Value<'g>, b: Value<'g>, op: &str) -> AuthorResult<()> {
    let (sa, sb) = (ops.shape(a)?, ops.shape(b)?);
    if sa == sb {
        Ok(())
    } else {
        Err(err_shape(op, format!("shape {sa:?} != {sb:?}")))
    }
}

fn to_f32_op<'g>(ops: &Ops<'g>, v: Value<'g>) -> AuthorResult<(Value<'g>, DType)> {
    let dt = ops.dtype(v)?;
    Ok(if dt == DType::F32 {
        (v, dt)
    } else {
        (ops.cast(v, DType::F32)?, dt)
    })
}

fn from_f32_op<'g>(ops: &Ops<'g>, v: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
    if target == DType::F32 {
        Ok(v)
    } else {
        ops.cast(v, target)
    }
}

#[inline]
fn alpha_sigma_log_snr(alpha: f64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        f64::INFINITY
    } else if alpha <= 0.0 {
        f64::NEG_INFINITY
    } else {
        alpha.ln() - sigma.ln()
    }
}

fn dpm_2m_coeffs_alpha_sigma(
    cur: (f64, f64),
    next: (f64, f64),
    prev: Option<(f64, f64)>,
) -> (f32, f32, f32) {
    let (a_s, s_s) = cur;
    let (a_t, s_t) = next;
    if s_t <= 0.0 {
        return (0.0, a_t as f32, 0.0);
    }
    let (lam_s, lam_t) = (alpha_sigma_log_snr(a_s, s_s), alpha_sigma_log_snr(a_t, s_t));
    let h = lam_t - lam_s;
    let x0_s = -a_t * if !h.is_finite() { -1.0 } else { (-h).exp_m1() };
    let k = prev.and_then(|(a_p, s_p)| {
        let h0 = lam_s - alpha_sigma_log_snr(a_p, s_p);
        if h.abs() < 1e-12 || h0.abs() < 1e-12 {
            None
        } else if !h0.is_finite() || !h.is_finite() {
            Some(0.0)
        } else {
            Some(0.5 / (h0 / h))
        }
    });
    let (cc, pc) = k.map_or((x0_s, 0.0), |r| (x0_s * (1.0 + r), -x0_s * r));
    ((s_t / s_s.max(1e-12)) as f32, cc as f32, pc as f32)
}

fn unipc_coeffs_alpha_sigma(
    target: (f64, f64),
    s0: (f64, f64),
    s1: Option<(f64, f64)>,
    order: usize,
    has_corr: bool,
    bh2: bool,
) -> (f32, f32, f32, f32) {
    let (a_t, sig_t) = target;
    let (a_0, sig_0) = s0;
    if sig_t <= 0.0 && !has_corr && order <= 1 {
        return (0.0, a_t as f32, 0.0, 0.0);
    }
    let lam_s0 = alpha_sigma_log_snr(a_0, sig_0);
    let h = alpha_sigma_log_snr(a_t, sig_t) - lam_s0;
    if h.abs() < 1e-12 {
        return (1.0, 0.0, 0.0, 0.0);
    }
    let rk = if order >= 2 {
        s1.map(|(a_1, sig_1)| (alpha_sigma_log_snr(a_1, sig_1) - lam_s0) / h)
    } else {
        None
    };
    let (hp1, rhos) = if !h.is_finite() {
        (-1.0, [0.5, 0.0])
    } else {
        let (hh, hp1) = (-h, (-h).exp_m1());
        let b0 = if bh2 {
            let hpk1 = hp1 / hh - 1.0;
            hpk1 / hp1
        } else {
            0.5
        };
        match rk {
            None => (hp1, [0.5, 0.0]),
            Some(r) if !r.is_finite() || (1.0 - r).abs() < 1e-12 => (hp1, [0.0, b0]),
            Some(r) => {
                let b1 = if bh2 {
                    let hpk1 = hp1 / hh - 1.0;
                    ((hpk1 / hh - 0.5) * 2.0) / hp1
                } else {
                    1.0 / 3.0
                };
                (hp1, [(b0 - b1) / (1.0 - r), (b1 - r * b0) / (1.0 - r)])
            }
        }
    };
    let (xs, bs) = ((sig_t / sig_0.max(1e-12)) as f32, (a_t * hp1) as f32);
    let (pw, cw) = match (has_corr, rk) {
        (false, Some(r)) if r.is_finite() && r.abs() > 1e-12 => ((0.5 / r) as f32, 0.0),
        (false, _) => (0.0, 0.0),
        (true, Some(r)) if r.is_finite() && r.abs() > 1e-12 => {
            ((rhos[0] / r) as f32, rhos[1] as f32)
        }
        (true, _) => (0.0, rhos[0] as f32),
    };
    (xs, -bs + bs * (pw + cw), -bs * pw, -bs * cw)
}

#[allow(clippy::too_many_arguments)]
fn unipc_update_f32(
    outputs: &[Vec<f32>],
    sigmas: &[f64],
    sigma_t: f64,
    x: &[f32],
    order: usize,
    corr: Option<&[f32]>,
    bh2: bool,
    space: SigmaSpace,
) -> Vec<f32> {
    let to_pair = |s: f64| match space {
        SigmaSpace::Flow => (1.0 - s, s),
        SigmaSpace::VarianceExploding => (1.0, s),
    };
    let n = outputs.len();
    let prev = (order >= 2 && n >= 2).then(|| (outputs[n - 2].as_slice(), sigmas[n - 2]));
    let (xs, m0c, pc, cc) = unipc_coeffs_alpha_sigma(
        to_pair(sigma_t),
        to_pair(sigmas[n - 1]),
        prev.map(|(_, s)| to_pair(s)),
        order,
        corr.is_some(),
        bh2,
    );
    (0..x.len())
        .map(|i| {
            xs * x[i]
                + m0c * outputs[n - 1][i]
                + prev.map_or(0.0, |(p, _)| pc * p[i])
                + corr.map_or(0.0, |c| cc * c[i])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::author::MemoryWeightResolver;
    use crate::author::pipeline::{compile_plan_for, decode_f32_slice, encode_f32_slice};
    use crate::exec::cuda_backend::LiveExecBackend;
    use crate::exec::executor::OomStepDownRunner;
    use crate::exec::graph::TensorDesc;
    use crate::exec::planner::HardwareBudget;
    use crate::kernels::SmArch;
    use crate::engine::Engine;

    fn test_budget() -> HardwareBudget {
        HardwareBudget {
            usable_vram_bytes: 16 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        }
    }

    fn make_vp_alphas_cumprod(num_train_steps: usize) -> Vec<f32> {
        // Standard linear-sqrt beta schedule (SD 1.5 / SDXL style):
        // beta_start = 0.00085, beta_end = 0.012 -> sigma(999) ~ 14.61.
        let b0 = 0.00085_f64.sqrt();
        let b1 = 0.012_f64.sqrt();
        let mut prod = 1.0_f64;
        let mut out = Vec::with_capacity(num_train_steps);
        for i in 0..num_train_steps {
            let frac = if num_train_steps <= 1 {
                0.0
            } else {
                (i as f64) / ((num_train_steps - 1) as f64)
            };
            let beta = (b0 + frac * (b1 - b0)).powi(2);
            prod *= 1.0 - beta;
            out.push(prod as f32);
        }
        out
    }

    fn run_single_output_graph(
        graph: &crate::exec::graph::OpGraph,
        inputs: &[Vec<u8>],
    ) -> Vec<f32> {
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let ladder = compile_plan_for(graph, &backend, &test_budget()).unwrap();
        let ins: BTreeMap<ValId, Vec<u8>> = graph
            .inputs
            .iter()
            .copied()
            .zip(inputs.iter().cloned())
            .collect();
        let (exec, _) = OomStepDownRunner::run(graph, &ladder, &mut backend, &ins).unwrap();
        decode_f32_slice(&exec.outputs[&graph.outputs[0]], DType::F32).unwrap()
    }

    #[test]
    fn steps_yield_one_per_logical_update_and_step_op_refuses_multistage() {
        let grid = Grid::flow_match_shifted(3, 1.0).unwrap();
        let euler =
            Sampler::new(SamplerKind::Euler, grid.clone(), PredictionKind::Velocity).unwrap();
        let steps: Vec<StepInfo> = euler.steps().collect();
        assert_eq!(steps.len(), euler.num_steps());
        assert_eq!(
            steps.iter().map(StepInfo::index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            steps
                .iter()
                .map(StepInfo::schedule_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        let d = TensorDesc::contiguous([1], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let samplers = [
            Sampler::new(SamplerKind::Euler, grid.clone(), PredictionKind::Velocity).unwrap(),
            Sampler::new(SamplerKind::Heun, grid.clone(), PredictionKind::Velocity).unwrap(),
            Sampler::new(SamplerKind::Dpm2m, grid.clone(), PredictionKind::Velocity).unwrap(),
            Sampler::new(
                SamplerKind::UniPc {
                    order: 2,
                    bh2: true,
                },
                grid.clone(),
                PredictionKind::Velocity,
            )
            .unwrap(),
            Sampler::new(
                SamplerKind::PiFlow { substeps: 2 },
                grid,
                PredictionKind::Velocity,
            )
            .unwrap(),
        ];
        let mut results = Vec::new();
        for s in &samplers {
            let step = s.steps().nth(1).unwrap();
            let graph = Ops::record(
                &[
                    ("x", d.clone()),
                    ("v", d.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step, ins[2], ins[3], ins[4], ins[5]);
                    let (next, _) =
                        s.step_op(ops, &st, ins[0], Prediction::Velocity(ins[1]), &[])?;
                    Ok(next)
                },
            );
            results.push(graph.map(|g| g.fingerprint).ok());
        }
        assert!(results[0].is_some(), "Euler must succeed in step_op");
        assert!(
            results[1..].iter().all(Option::is_none),
            "Heun, Dpm2m, UniPc, PiFlow must refuse single-prediction step_op"
        );
    }

    #[test]
    fn shifted_schedule_steps_share_one_graph_fingerprint() {
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(28, 3.0).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let d = TensorDesc::contiguous([1, 4], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let mut fps = std::collections::BTreeSet::new();
        for step in sampler.steps() {
            let g = Ops::record(
                &[
                    ("x", d.clone()),
                    ("v", d.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step, ins[2], ins[3], ins[4], ins[5]);
                    let (next, _) =
                        sampler.step_op(ops, &st, ins[0], Prediction::Velocity(ins[1]), &[])?;
                    Ok(next)
                },
            )
            .unwrap();
            fps.insert(g.fingerprint);
        }
        assert_eq!(
            fps.len(),
            1,
            "all 28 shifted Euler steps must produce ONE identical GraphFingerprint"
        );
    }

    #[test]
    fn heun_dual_slope_cfg_and_on_device_integrate_op_parity() {
        let guidance = Guidance::Cfg { scale: 2.0 };
        let sampler = Sampler::new(
            SamplerKind::Heun,
            Grid::sigmas(vec![1.0, 0.75, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let (mut latent, mut eval_count) = (vec![5.0_f32], 0usize);
        let steps: Vec<StepInfo> = sampler.steps().collect();
        for step in &steps {
            step_heun_f32(
                &mut latent,
                step.clone(),
                Some(guidance),
                None,
                |x, _, is_cond| {
                    eval_count += 1;
                    Ok(vec![x[0] + if is_cond { 1.0 } else { -1.0 }])
                },
            )
            .unwrap();
        }
        assert_eq!((latent, eval_count), (vec![-1.4375], 6));

        let step0 = steps[0].clone().guided_in(&Interval::Always);
        let desc = TensorDesc::contiguous([1], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let graph = Ops::record(
            &[
                ("x", desc.clone()),
                ("one", desc.clone()),
                ("neg", desc),
                ("sigma", scalar.clone()),
                ("sigma_next", scalar.clone()),
                ("dt", scalar.clone()),
                ("ts", scalar),
            ],
            &MemoryWeightResolver::new(),
            |ops, ins| {
                let st = Step::from_values(ops, step0.clone(), ins[3], ins[4], ins[5], ins[6]);
                let (next, _) =
                    sampler.integrate_op(ops, &st, ins[0], &[], |stage_st, cur_x| {
                        let cond = ops.add(cur_x, ins[1])?;
                        let uncond = ops.add(cur_x, ins[2])?;
                        let (v, _) =
                            guidance.apply_op(ops, stage_st, Preds::joint(cond, uncond), None)?;
                        Ok(Prediction::Velocity(v))
                    })?;
                Ok(next)
            },
        )
        .unwrap();
        let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();
        let out = run_single_output_graph(
            &graph,
            &[
                f(5.0),
                f(1.0),
                f(-1.0),
                f(step0.sigma()),
                f(step0.sigma_next()),
                f(step0.dt()),
                f(step0.timestep()),
            ],
        );
        assert_eq!(out, vec![3.25]);
    }

    #[test]
    fn cfg_zero_star_and_apg_on_device_match_host_f32_reference() {
        let (cond, uncond) = ([3.0_f32, 4.0, 0.0], [6.0_f32, 0.0, 0.0]);
        let cfg0 = Guidance::CfgZeroStar {
            scale: 4.0,
            zero_init_steps: 1,
        };
        assert_eq!(
            apply_guidance_f32(cfg0, &cond, Some(&uncond), 0, None).unwrap(),
            vec![0.0; 3]
        );
        let s_star = cfg_zero_star_scale_f32(&cond, &uncond).unwrap();
        assert!((s_star - 0.5).abs() < 1e-6);
        let expected_cfg0 = apply_guidance_f32(cfg0, &cond, Some(&uncond), 1, None).unwrap();
        assert!((expected_cfg0[0] - 3.0).abs() < 1e-5 && (expected_cfg0[1] - 16.0).abs() < 1e-5);

        let desc = TensorDesc::contiguous([3], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::sigmas(vec![1.0, 0.75, 0.5, 0.25, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let step1 = sampler.steps().nth(1).unwrap().guided_in(&Interval::Always);
        let run_guidance = |g: Guidance, c: &[f32], u: &[f32]| -> Vec<f32> {
            let graph = Ops::record(
                &[
                    ("c", desc.clone()),
                    ("u", desc.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step1.clone(), ins[2], ins[3], ins[4], ins[5]);
                    let (out, _) = g.apply_op(ops, &st, Preds::joint(ins[0], ins[1]), None)?;
                    Ok(out)
                },
            )
            .unwrap();
            let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();
            run_single_output_graph(
                &graph,
                &[
                    encode_f32_slice(c, DType::F32).unwrap(),
                    encode_f32_slice(u, DType::F32).unwrap(),
                    f(step1.sigma()),
                    f(step1.sigma_next()),
                    f(step1.dt()),
                    f(step1.timestep()),
                ],
            )
        };

        let dev_cfg0 = run_guidance(cfg0, &cond, &uncond);
        for (&a, &b) in dev_cfg0.iter().zip(&expected_cfg0) {
            assert!((a - b).abs() < 1e-4, "CfgZeroStar device {a} != host {b}");
        }

        let apg = Guidance::Apg {
            scale: 5.0,
            momentum: 0.0,
            norm_threshold: 2.0,
        };
        let par_u = [1.5_f32, 2.0, 0.0];
        let orth_u = [3.0_f32, 4.0, -10.0];
        let dev_par = run_guidance(apg, &cond, &par_u);
        let dev_orth = run_guidance(apg, &cond, &orth_u);
        let ref_par = apply_guidance_f32(apg, &cond, Some(&par_u), 1, None).unwrap();
        let ref_orth = apply_guidance_f32(apg, &cond, Some(&orth_u), 1, None).unwrap();
        for (&a, &b) in dev_par.iter().zip(&ref_par) {
            assert!((a - b).abs() < 1e-4, "APG par device {a} != host {b}");
        }
        for (&a, &b) in dev_orth.iter().zip(&ref_orth) {
            assert!((a - b).abs() < 1e-4, "APG orth device {a} != host {b}");
        }
    }

    #[test]
    fn a6_sampler_new_validates_combinations_and_step_op_refuses_mismatch() {
        let flow = Grid::flow_match_shifted(4, 1.0).unwrap();
        let times_inc = Grid::Times {
            t: vec![0.0, 0.5, 1.0],
            increasing: true,
        };
        let karras = Grid::karras(4, 0.03, 14.6146, 7.0).unwrap();
        let vp = Grid::Vp {
            alphas_cumprod: make_vp_alphas_cumprod(1000),
            timesteps: vec![999, 749, 499, 249],
        };

        // Invalid combinations MUST be refused BEFORE recording:
        assert!(matches!(
            Sampler::new(SamplerKind::Euler, flow.clone(), PredictionKind::V),
            Err(AuthorError::InvalidOp { .. })
        ));
        assert!(matches!(
            Sampler::new(SamplerKind::Euler, times_inc.clone(), PredictionKind::V),
            Err(AuthorError::InvalidOp { .. })
        ));
        assert!(matches!(
            Sampler::new(SamplerKind::Euler, karras.clone(), PredictionKind::Velocity),
            Err(AuthorError::InvalidOp { .. })
        ));
        assert!(matches!(
            Sampler::new(SamplerKind::Euler, vp.clone(), PredictionKind::Velocity),
            Err(AuthorError::InvalidOp { .. })
        ));
        // High Karras sigma declared as SigmaSpace::Flow MUST be refused:
        assert!(matches!(
            Grid::sigmas(vec![14.6, 5.0, 0.0], SigmaSpace::Flow),
            Err(AuthorError::InvalidOp { .. })
        ));

        // Valid combinations succeed with expected SigmaSpace & PredictionKind:
        let s_karras = Sampler::new(SamplerKind::Euler, karras, PredictionKind::Epsilon).unwrap();
        assert_eq!(s_karras.predicts(), PredictionKind::Epsilon);
        assert_eq!(s_karras.sigma_space(), SigmaSpace::VarianceExploding);

        let s_vp = Sampler::new(SamplerKind::Euler, vp, PredictionKind::V).unwrap();
        assert_eq!(s_vp.predicts(), PredictionKind::V);
        let vp_step0 = s_vp.steps().next().unwrap();
        assert_eq!(vp_step0.timestep(), 999.0);
        assert!(
            (vp_step0.sigma() - 14.6146).abs() < 0.05,
            "VP sigma(999) should be ~14.61, got {}",
            vp_step0.sigma()
        );

        // step_op MUST refuse a Prediction variant that mismatches Sampler::predicts():
        let d = TensorDesc::contiguous([2], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let step0 = s_karras.steps().next().unwrap();
        let mismatch = Ops::record(
            &[
                ("x", d.clone()),
                ("p", d),
                ("sigma", scalar.clone()),
                ("sigma_next", scalar.clone()),
                ("dt", scalar.clone()),
                ("ts", scalar),
            ],
            &MemoryWeightResolver::new(),
            |ops, ins| {
                let st = Step::from_values(ops, step0, ins[2], ins[3], ins[4], ins[5]);
                let (nx, _) =
                    s_karras.step_op(ops, &st, ins[0], Prediction::Sample(ins[1]), &[])?;
                Ok(nx)
            },
        );
        assert!(matches!(mismatch, Err(AuthorError::InvalidOp { .. })));
    }

    #[test]
    fn a10_1_dpm2m_and_unipc_karras_and_vp_exact_at_high_sigma() {
        // Karras sigmas reaching 14.6146 (previously clamped to 1.0 -> no-op!).
        let karras_grid = Grid::sigmas(
            vec![14.6146, 8.0, 4.0, 1.5, 0.0],
            SigmaSpace::VarianceExploding,
        )
        .unwrap();
        let dpm_karras = Sampler::new(
            SamplerKind::Dpm2m,
            karras_grid.clone(),
            PredictionKind::Epsilon,
        )
        .unwrap();

        // Step 0 (14.6146 -> 8.0): exact VE DPM++ 2M coefficients (NOT clamped to sc=1, cc=0!).
        let sc0 = dpm_karras.resolve_table_value("__dpm_sc", 0).unwrap();
        let cc0 = dpm_karras.resolve_table_value("__dpm_cc", 0).unwrap();
        let pc0 = dpm_karras.resolve_table_value("__dpm_pc", 0).unwrap();
        let expect_sc0 = (8.0_f64 / 14.6146_f64) as f32;
        let expect_cc0 = (1.0 - 8.0_f64 / 14.6146_f64) as f32;
        assert!(
            (sc0 - expect_sc0).abs() < 1e-5,
            "Karras DPM++ 2M sc0={sc0} != {expect_sc0}"
        );
        assert!(
            (cc0 - expect_cc0).abs() < 1e-5,
            "Karras DPM++ 2M cc0={cc0} != {expect_cc0}"
        );
        assert_eq!(pc0, 0.0);

        // Step 1 (8.0 -> 4.0, prev = 14.6146): exact 2nd-order log-SNR lambda = -ln(sigma).
        let lam_p = -(14.6146_f64.ln());
        let lam_s = -(8.0_f64.ln());
        let lam_t = -(4.0_f64.ln());
        let h0 = lam_s - lam_p;
        let h = lam_t - lam_s;
        let r = h0 / h;
        let k = 0.5 / r;
        let x0_s = -((-h).exp_m1());
        let sc1 = dpm_karras.resolve_table_value("__dpm_sc", 1).unwrap();
        let cc1 = dpm_karras.resolve_table_value("__dpm_cc", 1).unwrap();
        let pc1 = dpm_karras.resolve_table_value("__dpm_pc", 1).unwrap();
        assert!((sc1 - 0.5).abs() < 1e-5);
        assert!((cc1 - (x0_s * (1.0 + k)) as f32).abs() < 1e-5);
        assert!((pc1 - (-x0_s * k) as f32).abs() < 1e-5);

        // Full multi-step Karras integration via host reference oracle for Dpm2m & UniPc:
        // Ground truth x(sigma) = x0 + sigma * eps with constant eps -> MUST recover exact x0!
        let x0_true = [2.5_f32, -1.25, 0.75, 4.0];
        let eps_true = [-0.5_f32, 1.0, 0.25, -0.75];
        for use_unipc in [false, true] {
            let mut lat: Vec<f32> = x0_true
                .iter()
                .zip(&eps_true)
                .map(|(&x0, &e)| x0 + 14.6146 * e)
                .collect();
            let mut dpm_st = Dpm2mState::default();
            let mut unipc_st = UniPcState::with_variant(2, true).unwrap();
            let sampler = Sampler::new(
                if use_unipc {
                    SamplerKind::UniPc {
                        order: 2,
                        bh2: true,
                    }
                } else {
                    SamplerKind::Dpm2m
                },
                karras_grid.clone(),
                PredictionKind::Epsilon,
            )
            .unwrap();
            for step in sampler.steps() {
                if use_unipc {
                    step_unipc_f32(&mut lat, &eps_true, step.clone(), &mut unipc_st).unwrap();
                } else {
                    step_dpm_2m_f32(&mut lat, &eps_true, step.clone(), &mut dpm_st).unwrap();
                }
                // Check intermediate marginal x(sigma_next) = x0 + sigma_next * eps!
                for (i, &got) in lat.iter().enumerate() {
                    let want = x0_true[i] + step.sigma_next() * eps_true[i];
                    assert!(
                        (got - want).abs() < 1e-3,
                        "Karras {} step {} [{i}]: got {got} != want {want}",
                        if use_unipc { "UniPc" } else { "Dpm2m" },
                        step.index()
                    );
                }
            }
        }

        // Grid::Vp exact log-SNR = ln(sqrt(alpha_bar) / sqrt(1 - alpha_bar)):
        let alphas = make_vp_alphas_cumprod(1000);
        let vp_grid = Grid::Vp {
            alphas_cumprod: alphas.clone(),
            timesteps: vec![999, 749, 499, 249],
        };
        let dpm_vp =
            Sampler::new(SamplerKind::Dpm2m, vp_grid.clone(), PredictionKind::Epsilon).unwrap();
        let a0 = f64::from(alphas[999]);
        let a1 = f64::from(alphas[749]);
        let (alpha0, sig0) = (a0.sqrt(), (1.0 - a0).sqrt());
        let (alpha1, sig1) = (a1.sqrt(), (1.0 - a1).sqrt());
        let h_vp = (alpha1 / sig1).ln() - (alpha0 / sig0).ln();
        let expect_vp_sc = (sig1 / sig0) as f32;
        let expect_vp_cc = (-alpha1 * (-h_vp).exp_m1()) as f32;
        assert!((dpm_vp.resolve_table_value("__dpm_sc", 0).unwrap() - expect_vp_sc).abs() < 1e-5);
        assert!((dpm_vp.resolve_table_value("__dpm_cc", 0).unwrap() - expect_vp_cc).abs() < 1e-5);

        let unipc_vp = Sampler::new(
            SamplerKind::UniPc {
                order: 2,
                bh2: false,
            },
            vp_grid,
            PredictionKind::Epsilon,
        )
        .unwrap();
        let p_cur = unipc_vp.resolve_table_value("__unipc_p_cur", 0).unwrap();
        let p_m0 = unipc_vp.resolve_table_value("__unipc_p_m0", 0).unwrap();
        assert!((p_cur - expect_vp_sc).abs() < 1e-5);
        assert!((p_m0 - expect_vp_cc).abs() < 1e-5);
    }

    #[test]
    fn a10_2_stochastic_samplers_refuse_missing_noise_stream() {
        let grid = Grid::flow_match_shifted(4, 1.0).unwrap();
        let d = TensorDesc::contiguous([1, 4], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        for kind in [
            SamplerKind::EulerAncestral { eta: 1.0 },
            SamplerKind::Ddim { eta: 0.5 },
        ] {
            let sampler = Sampler::new(kind, grid.clone(), PredictionKind::Velocity).unwrap();
            let step0 = sampler.steps().next().unwrap();
            let res = Ops::record(
                &[
                    ("x", d.clone()),
                    ("v", d.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step0, ins[2], ins[3], ins[4], ins[5]);
                    sampler
                        .integrate_op(ops, &st, ins[0], &[], |_, _| {
                            Ok(Prediction::Velocity(ins[1]))
                        })
                        .map(|(nx, _)| nx)
                },
            );
            assert!(
                matches!(res, Err(AuthorError::InvalidOp { .. })),
                "{kind:?} without with_noise must refuse with InvalidOp, got {res:?}"
            );
        }

        // Deterministic eta == 0.0 MUST succeed without a noise stream.
        for kind in [
            SamplerKind::EulerAncestral { eta: 0.0 },
            SamplerKind::Ddim { eta: 0.0 },
        ] {
            let sampler = Sampler::new(kind, grid.clone(), PredictionKind::Velocity).unwrap();
            let step0 = sampler.steps().next().unwrap();
            let res = Ops::record(
                &[
                    ("x", d.clone()),
                    ("v", d.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step0, ins[2], ins[3], ins[4], ins[5]);
                    sampler
                        .step_op(ops, &st, ins[0], Prediction::Velocity(ins[1]), &[])
                        .map(|(nx, _)| nx)
                },
            );
            assert!(
                res.is_ok(),
                "{kind:?} with eta == 0.0 must succeed without noise stream"
            );
        }
    }

    #[test]
    fn a10_3_diffusers_floor_exact_step_counts() {
        for (total, strength, expect) in [
            (10usize, 0.7_f32, 7usize),
            (20, 0.7, 14),
            (10, 0.9, 9),
            (100, 0.7, 70),
            (10, 0.4, 4),
            (10, 0.6999, 6),
        ] {
            let base = Sampler::new(
                SamplerKind::Euler,
                Grid::flow_match_shifted(total, 1.0).unwrap(),
                PredictionKind::Velocity,
            )
            .unwrap();
            let trunc = base
                .truncated(Truncation::DiffusersFloor(strength))
                .unwrap();
            assert_eq!(
                trunc.num_steps(),
                expect,
                "DiffusersFloor({strength}) on {total} steps: expected {expect}, got {}",
                trunc.num_steps()
            );
            let first = trunc.steps().next().unwrap();
            assert_eq!(first.schedule_index(), total - expect);
        }
    }

    #[test]
    fn a10_4_heun_and_piflow_use_each_stages_own_sigma() {
        // Test Heun & PiFlow on Karras (10.0 -> 5.0, non-terminal!) with Sample (x0) prediction.
        // True x(sigma) = x0 + sigma * eps with x0 = 2.0, eps = 1.0:
        //   x(10.0) = 12.0 -> x(5.0) MUST be 7.0!
        // Without A10.4 fix, Heun stage 1 divides (7.0 - 2.0) by stage 0's sigma=10.0 instead of
        // stage 1's sigma=5.0, getting d1 = 0.5 and x_next = 12.0 + 0.5*(-5)*(1 + 0.5) = 8.25!
        let karras = Grid::sigmas(vec![10.0, 5.0, 0.0], SigmaSpace::VarianceExploding).unwrap();
        let d = TensorDesc::contiguous([2], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();

        for kind in [SamplerKind::Heun, SamplerKind::PiFlow { substeps: 4 }] {
            let sampler = Sampler::new(kind, karras.clone(), PredictionKind::Sample).unwrap();
            let step0 = sampler.steps().next().unwrap();
            let graph = Ops::record(
                &[
                    ("x", d.clone()),
                    ("x0", d.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step0.clone(), ins[2], ins[3], ins[4], ins[5]);
                    sampler
                        .integrate_op(ops, &st, ins[0], &[], |_, _| Ok(Prediction::Sample(ins[1])))
                        .map(|(nx, _)| nx)
                },
            )
            .unwrap();
            let out = run_single_output_graph(
                &graph,
                &[
                    encode_f32_slice(&[12.0, -7.0], DType::F32).unwrap(), // x0=[2, 3], eps=[1, -1]
                    encode_f32_slice(&[2.0, 3.0], DType::F32).unwrap(),
                    f(step0.sigma()),
                    f(step0.sigma_next()),
                    f(step0.dt()),
                    f(step0.timestep()),
                ],
            );
            let want = [7.0_f32, -2.0_f32]; // x0 + 5.0 * eps
            for (i, (&got, &exp)) in out.iter().zip(&want).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-4,
                    "{kind:?} Karras Sample [{i}]: got {got} != {exp}"
                );
            }
        }

        // Also verify Flow (0.8 -> 0.4, non-terminal!) with Epsilon prediction:
        // x(s) = (1 - s)*x0 + s*eps with x0 = 2.0, eps = 10.0:
        //   x(0.8) = 8.4 -> x(0.4) MUST be 5.2!
        let flow = Grid::sigmas(vec![0.8, 0.4, 0.0], SigmaSpace::Flow).unwrap();
        for kind in [SamplerKind::Heun, SamplerKind::PiFlow { substeps: 4 }] {
            let sampler = Sampler::new(kind, flow.clone(), PredictionKind::Epsilon).unwrap();
            let step0 = sampler.steps().next().unwrap();
            let graph = Ops::record(
                &[
                    ("x", d.clone()),
                    ("eps", d.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step0.clone(), ins[2], ins[3], ins[4], ins[5]);
                    sampler
                        .integrate_op(ops, &st, ins[0], &[], |_, _| {
                            Ok(Prediction::Epsilon(ins[1]))
                        })
                        .map(|(nx, _)| nx)
                },
            )
            .unwrap();
            let out = run_single_output_graph(
                &graph,
                &[
                    encode_f32_slice(&[8.4, 8.4], DType::F32).unwrap(),
                    encode_f32_slice(&[10.0, 10.0], DType::F32).unwrap(),
                    f(step0.sigma()),
                    f(step0.sigma_next()),
                    f(step0.dt()),
                    f(step0.timestep()),
                ],
            );
            for &got in &out {
                assert!(
                    (got - 5.2).abs() < 1e-4,
                    "{kind:?} Flow Epsilon: got {got} != 5.2"
                );
            }
        }

        // Also verify Karras (10.0 -> 5.0) with V prediction (stage 0 and stage 1 have different v(sigma)!):
        let heun_v = Sampler::new(SamplerKind::Heun, karras, PredictionKind::V).unwrap();
        let step0 = heun_v.steps().next().unwrap();
        let v_at = |s: f32, x0: f32, eps: f32| -> f32 {
            let d = (s * s + 1.0).sqrt();
            (1.0 / d) * eps - (s / d) * x0
        };
        let graph_v = Ops::record(
            &[
                ("x", d.clone()),
                ("v0", d.clone()),
                ("v1", d),
                ("sigma", scalar.clone()),
                ("sigma_next", scalar.clone()),
                ("dt", scalar.clone()),
                ("ts", scalar),
            ],
            &MemoryWeightResolver::new(),
            |ops, ins| {
                let st = Step::from_values(ops, step0.clone(), ins[3], ins[4], ins[5], ins[6]);
                heun_v
                    .integrate_op(ops, &st, ins[0], &[], |stage_st, _| {
                        let pv = if stage_st.stage() == 0 {
                            ins[1]
                        } else {
                            ins[2]
                        };
                        Ok(Prediction::V(pv))
                    })
                    .map(|(nx, _)| nx)
            },
        )
        .unwrap();
        let out_v = run_single_output_graph(
            &graph_v,
            &[
                encode_f32_slice(&[12.0, -7.0], DType::F32).unwrap(),
                encode_f32_slice(&[v_at(10.0, 2.0, 1.0), v_at(10.0, 3.0, -1.0)], DType::F32)
                    .unwrap(),
                encode_f32_slice(&[v_at(5.0, 2.0, 1.0), v_at(5.0, 3.0, -1.0)], DType::F32).unwrap(),
                f(step0.sigma()),
                f(step0.sigma_next()),
                f(step0.dt()),
                f(step0.timestep()),
            ],
        );
        assert!((out_v[0] - 7.0).abs() < 1e-4 && (out_v[1] - (-2.0)).abs() < 1e-4);
    }

    /// What Lightricks' `EulerAncestralDiffusionStep` makes of the picture so far, the finished picture and the noise.
    #[test]
    fn an_ancestral_step_of_a_flow_is_the_makers() {
        let sigmas = vec![1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0];
        for (eta, step, theirs) in [
            (1.0, 0, [0.4953165, 0.00625, 0.8615106]),
            (1.0, 4, [0.5192288, 0.0776443, 0.7554309]),
            (1.0, 6, [0.259446, 0.5067773, 0.3776209]),
            (1.0, 7, [0.0, 1.0, 0.0]),
            (0.5, 5, [0.5653376, 0.2237663, 0.5111969]),
        ] {
            let grid = Grid::sigmas(sigmas.clone(), SigmaSpace::Flow).unwrap();
            let sampler = Sampler::new(SamplerKind::EulerAncestral { eta }, grid, PredictionKind::Velocity).unwrap();
            let ours = ["__anc_c_x", "__anc_c_x0", "__anc_sigma_up"].map(|name| sampler.resolve_table_value(name, step).unwrap());
            assert!(ours.iter().zip(theirs).all(|(a, b): (&f32, f32)| (a - b).abs() < 2e-6), "eta {eta}, step {step}: {ours:?}, not {theirs:?}");
        }
    }

    #[test]
    fn a10_5_euler_ancestral_flow_vs_edm_and_per_item_batch_guidance() {
        // Part 1: EulerAncestral Flow vs EDM deterministic mean at s=0.8 -> s_next=0.5, eta=1.0:
        // With x0 = 4.0, eps = 0.0:
        //   - Flow marginal at s_next=0.5 has mean (1 - 0.5) * 4.0 = 2.0 (NOT (1 - 0.3125)*4 = 2.75!)
        //   - EDM marginal at s_next=0.5 has mean 1.0 * 4.0 = 4.0!
        let anc_flow = Sampler::new(
            SamplerKind::EulerAncestral { eta: 1.0 },
            Grid::sigmas(vec![0.8, 0.5, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let anc_ve = Sampler::new(
            SamplerKind::EulerAncestral { eta: 1.0 },
            Grid::sigmas(vec![0.8, 0.5, 0.0], SigmaSpace::VarianceExploding).unwrap(),
            PredictionKind::Epsilon,
        )
        .unwrap();

        let cx_flow = anc_flow.resolve_table_value("__anc_c_x", 0).unwrap();
        let cx0_flow = anc_flow.resolve_table_value("__anc_c_x0", 0).unwrap();
        let x_flow_0 = (1.0 - 0.8) * 4.0_f32; // 0.8
        let mean_flow = cx_flow * x_flow_0 + cx0_flow * 4.0;
        assert!(
            (mean_flow - 2.0).abs() < 1e-5,
            "Flow EulerAncestral mean must be (1 - 0.5)*4 = 2.0, got {mean_flow}"
        );

        let cx_ve = anc_ve.resolve_table_value("__anc_c_x", 0).unwrap();
        let cx0_ve = anc_ve.resolve_table_value("__anc_c_x0", 0).unwrap();
        let mean_ve = cx_ve * 4.0 + cx0_ve * 4.0;
        assert!(
            (mean_ve - 4.0).abs() < 1e-5,
            "VE EulerAncestral mean must be 4.0, got {mean_ve}"
        );

        // Part 2: Batch-size-2 per-item normalization for BOTH CfgZeroStar and Apg!
        // Item 0: c0 = [3, 4, 0], u0 = [6, 0, 0] (s*_0 = 0.5, ||c0 - u0|| = 5)
        // Item 1: c1 = [100, 200, 0], u1 = [10, 0, 0] (s*_1 = 10.0, ||c1 - u1|| ~ 219.3)
        let desc_b2 = TensorDesc::contiguous([2, 3], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::sigmas(vec![1.0, 0.75, 0.5, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let step1 = sampler.steps().nth(1).unwrap().guided_in(&Interval::Always);
        let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();

        let run_b2 = |g: Guidance, c: &[f32; 6], u: &[f32; 6]| -> Vec<f32> {
            let graph = Ops::record(
                &[
                    ("c", desc_b2.clone()),
                    ("u", desc_b2.clone()),
                    ("sigma", scalar.clone()),
                    ("sigma_next", scalar.clone()),
                    ("dt", scalar.clone()),
                    ("ts", scalar.clone()),
                ],
                &MemoryWeightResolver::new(),
                |ops, ins| {
                    let st = Step::from_values(ops, step1.clone(), ins[2], ins[3], ins[4], ins[5]);
                    let (out, _) = g.apply_op(ops, &st, Preds::joint(ins[0], ins[1]), None)?;
                    Ok(out)
                },
            )
            .unwrap();
            run_single_output_graph(
                &graph,
                &[
                    encode_f32_slice(c, DType::F32).unwrap(),
                    encode_f32_slice(u, DType::F32).unwrap(),
                    f(step1.sigma()),
                    f(step1.sigma_next()),
                    f(step1.dt()),
                    f(step1.timestep()),
                ],
            )
        };

        let c_b2 = [3.0_f32, 4.0, 0.0, 100.0, 200.0, 0.0];
        let u_b2 = [6.0_f32, 0.0, 0.0, 10.0, 0.0, 0.0];
        let cfg0 = Guidance::CfgZeroStar {
            scale: 4.0,
            zero_init_steps: 1,
        };
        let got_cfg0 = run_b2(cfg0, &c_b2, &u_b2);
        let exp0 = apply_guidance_f32(cfg0, &c_b2[..3], Some(&u_b2[..3]), 1, None).unwrap();
        let exp1 = apply_guidance_f32(cfg0, &c_b2[3..], Some(&u_b2[3..]), 1, None).unwrap();
        for (i, (&a, &b)) in got_cfg0[..3].iter().zip(&exp0).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "CfgZeroStar batch[0][{i}]: got {a} != per-item {b}"
            );
        }
        for (i, (&a, &b)) in got_cfg0[3..].iter().zip(&exp1).enumerate() {
            assert!(
                (a - b).abs() < 1e-2,
                "CfgZeroStar batch[1][{i}]: got {a} != per-item {b}"
            );
        }

        // APG with norm_threshold = 2.0:
        // Item 0 has ||diff_0|| = 1.0 < 2.0 (MUST NOT be clamped!).
        // Item 1 has ||diff_1|| = 100.0 > 2.0 (MUST be clamped to 2.0!).
        let c_apg = [3.0_f32, 4.0, 0.0, 10.0, 0.0, 0.0];
        let u_apg = [3.0_f32, 4.0, -1.0, 10.0, -100.0, 0.0];
        let apg = Guidance::Apg {
            scale: 5.0,
            momentum: 0.0,
            norm_threshold: 2.0,
        };
        let got_apg = run_b2(apg, &c_apg, &u_apg);
        let apg_exp0 = apply_guidance_f32(apg, &c_apg[..3], Some(&u_apg[..3]), 1, None).unwrap();
        let apg_exp1 = apply_guidance_f32(apg, &c_apg[3..], Some(&u_apg[3..]), 1, None).unwrap();
        for (i, (&a, &b)) in got_apg[..3].iter().zip(&apg_exp0).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "APG batch[0][{i}]: got {a} != per-item {b}"
            );
        }
        for (i, (&a, &b)) in got_apg[3..].iter().zip(&apg_exp1).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "APG batch[1][{i}]: got {a} != per-item {b}"
            );
        }
    }

    #[test]
    fn a10_6_insert_sigma_on_vp_and_increasing_times_x0_sign() {
        // Part 1: Truncation::InsertSigma on Grid::Vp MUST compute matching interpolated VP
        // timestep (NOT store raw sigma as timestep!).
        let alphas = make_vp_alphas_cumprod(1000);
        let vp_grid = Grid::Vp {
            alphas_cumprod: alphas.clone(),
            timesteps: vec![999, 749, 499, 249],
        };
        let base_vp = Sampler::new(SamplerKind::Euler, vp_grid, PredictionKind::Epsilon).unwrap();
        let sigma_600 = ((1.0 - f64::from(alphas[600])) / f64::from(alphas[600])).sqrt() as f32;
        let trunc_vp = base_vp
            .truncated(Truncation::InsertSigma(sigma_600))
            .unwrap();
        let first_step = trunc_vp.steps().next().unwrap();
        assert!((first_step.sigma() - sigma_600).abs() < 1e-5);
        assert!(
            (first_step.timestep() - 600.0).abs() < 0.5,
            "InsertSigma on Grid::Vp must interpolate timestep ~600.0, got {} (raw sigma was {sigma_600})",
            first_step.timestep()
        );

        // Part 2: Grid::Times { increasing: true } sign convention:
        // x(t) = t * x0 + (1 - t) * eps, v = x0 - eps, dt = t_next - t > 0, x0 = x + (1 - t) * v!
        let inc_grid = Grid::Times {
            t: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            increasing: true,
        };
        let dpm_inc = Sampler::new(SamplerKind::Dpm2m, inc_grid, PredictionKind::Velocity).unwrap();
        let step1 = dpm_inc.steps().nth(1).unwrap(); // t = 0.25 -> 0.50
        assert!((step1.dt() - 0.25).abs() < 1e-6);

        let d = TensorDesc::contiguous([2], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();
        // Record `prediction_to_x0_f32` directly at t = 0.25 with x0 = [3, -1], eps = [-1, 3]:
        //   x(0.25) = 0.25*[3, -1] + 0.75*[-1, 3] = [0.0, 2.0]
        //   v = x0 - eps = [4.0, -4.0]
        //   x + (1 - 0.25)*v = [0 + 3, 2 - 3] = [3.0, -1.0] == x0!
        // (Old code computed x - t*v = [-1.0, 3.0] == eps instead of x0!)
        let g = Ops::record(
            &[
                ("x", d.clone()),
                ("v", d),
                ("sigma", scalar.clone()),
                ("sigma_next", scalar.clone()),
                ("dt", scalar.clone()),
                ("ts", scalar),
            ],
            &MemoryWeightResolver::new(),
            |ops, ins| {
                let st = Step::from_values(ops, step1.clone(), ins[2], ins[3], ins[4], ins[5]);
                dpm_inc.prediction_to_x0_f32(ops, &st, ins[0], Prediction::Velocity(ins[1]))
            },
        )
        .unwrap();
        let x0_got = run_single_output_graph(
            &g,
            &[
                encode_f32_slice(&[0.0, 2.0], DType::F32).unwrap(),
                encode_f32_slice(&[4.0, -4.0], DType::F32).unwrap(),
                f(step1.sigma()),
                f(step1.sigma_next()),
                f(step1.dt()),
                f(step1.timestep()),
            ],
        );
        assert!(
            (x0_got[0] - 3.0).abs() < 1e-5 && (x0_got[1] - (-1.0)).abs() < 1e-5,
            "increasing Grid::Times x0 recovery must be [3.0, -1.0], got {x0_got:?}"
        );
    }
}
