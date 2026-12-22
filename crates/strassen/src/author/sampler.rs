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

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;

use serde::{Deserialize, Serialize};

use crate::author::facade::{Request, Tensor};
use crate::author::net::{AuthorError, AuthorResult, InputRecorder, Ops, Value};
use crate::exec::graph::{DType, TensorDesc, ValId};
use crate::toolkit::noise::TorchCpuRng;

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
// A4 · Deterministic Noise Declarations
// ============================================================================

/// Declared pseudo-random normal generator (`API-REVISION` A4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rng {
    TorchCpu,
    Philox4x32,
    SplitMix64BoxMuller,
    Xorshift128Plus,
}

/// Deterministic counter key identifying a noise draw (`API-REVISION` A4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoiseKey {
    pub seed: u64,
    pub stream: u32,
    pub offset: u64,
}

impl NoiseKey {
    #[inline]
    pub const fn new(seed: u64, stream: u32, offset: u64) -> Self {
        Self {
            seed,
            stream,
            offset,
        }
    }
}

/// Package-declared noise draw specification (`API-REVISION` A4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoiseSpec {
    pub rng: Rng,
    pub key: NoiseKey,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub draw_order: Option<Vec<usize>>,
}

impl NoiseSpec {
    pub fn new(rng: Rng, key: NoiseKey, shape: impl Into<Vec<usize>>, dtype: DType) -> Self {
        Self {
            rng,
            key,
            shape: shape.into(),
            dtype,
            draw_order: None,
        }
    }

    pub fn with_draw_order(mut self, order: impl Into<Vec<usize>>) -> Self {
        self.draw_order = Some(order.into());
        self
    }
}

/// Host-side cursor maintaining deterministic upstream draw order across consecutive draws
/// (`API-REVISION` A4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoiseStream {
    rng: Rng,
    seed: u64,
    stream: u32,
    offset: u64,
}

impl NoiseStream {
    #[inline]
    pub const fn new(rng: Rng, seed: u64, stream: u32) -> Self {
        Self {
            rng,
            seed,
            stream,
            offset: 0,
        }
    }

    #[inline]
    pub const fn rng(&self) -> Rng {
        self.rng
    }

    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    pub const fn stream(&self) -> u32 {
        self.stream
    }

    #[inline]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Produce the next [`NoiseSpec`] and advance the element cursor by `shape.iter().product()`.
    pub fn next(&mut self, shape: &[usize], dtype: DType) -> NoiseSpec {
        let count: u64 = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .unwrap_or(u64::MAX);
        let key = NoiseKey {
            seed: self.seed,
            stream: self.stream,
            offset: self.offset,
        };
        self.offset = self.offset.saturating_add(count);
        NoiseSpec {
            rng: self.rng,
            key,
            shape: shape.to_vec(),
            dtype,
            draw_order: None,
        }
    }

    /// Derive a deterministic per-step [`NoiseSpec`] keyed by `(stream, slot, schedule_index, stage)`
    /// so retries produce identical bits.
    pub(crate) fn step_spec(
        &self,
        slot: u32,
        schedule_index: usize,
        stage: u8,
        shape: &[usize],
        dtype: DType,
    ) -> NoiseSpec {
        // Mix (stream, slot, schedule_index, stage) deterministically into a collision-free key.
        let mut h = self
            .seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(u64::from(self.stream).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add(u64::from(slot).wrapping_mul(0x94d0_49bb_1331_11eb))
            .wrapping_add((schedule_index as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
            .wrapping_add(u64::from(stage).wrapping_mul(0x2545_f491_4f6c_dd1d))
            .wrapping_add(self.offset);
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        NoiseSpec {
            rng: self.rng,
            key: NoiseKey {
                seed: h,
                stream: slot,
                offset: 0,
            },
            shape: shape.to_vec(),
            dtype,
            draw_order: None,
        }
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xd251_1f53;
    const M1: u64 = 0xcd9e_8d57;
    const W0: u32 = 0x9e37_79b9;
    const W1: u32 = 0xbb67_ae85;
    for _ in 0..10 {
        let p0 = M0.wrapping_mul(u64::from(ctr[0]));
        let p1 = M1.wrapping_mul(u64::from(ctr[2]));
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

fn box_muller_pair(u1_raw: f64, u2_raw: f64) -> (f32, f32) {
    let u1 = (1.0 - u1_raw).max(1e-12);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2_raw;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

/// Fill deterministic standard-normal `f32` values matching `spec` (including optional `draw_order`).
pub(crate) fn fill_noise_f32(spec: &NoiseSpec) -> AuthorResult<Vec<f32>> {
    let desc = TensorDesc::contiguous(spec.shape.clone(), spec.dtype);
    let numel = desc.numel()?;
    if numel == 0 {
        return Err(err_shape(
            "NoiseSpec",
            format!("noise shape {:?} must be non-empty", spec.shape),
        ));
    }
    let raw = match spec.rng {
        Rng::TorchCpu => {
            let seed = if spec.key.stream == 0 {
                spec.key.seed
            } else {
                spec.key
                    .seed
                    .wrapping_add(u64::from(spec.key.stream).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            };
            let mut rng = TorchCpuRng::manual_seed(seed);
            let offset = usize::try_from(spec.key.offset).map_err(|_| {
                err_op(
                    "NoiseSpec",
                    format!("offset {} overflows usize", spec.key.offset),
                )
            })?;
            if offset > 0 {
                let _ = rng.randn_f32(offset);
            }
            rng.randn_f32(numel)
        }
        Rng::SplitMix64BoxMuller => {
            let mut st = spec
                .key
                .seed
                .wrapping_add(u64::from(spec.key.stream).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            let pairs_skip = spec.key.offset / 2;
            for _ in 0..pairs_skip {
                let _ = splitmix64_next(&mut st);
                let _ = splitmix64_next(&mut st);
            }
            let odd = (spec.key.offset & 1) == 1;
            let mut out = Vec::with_capacity(numel);
            if odd {
                let u1 = ((splitmix64_next(&mut st) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let u2 = ((splitmix64_next(&mut st) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let (_, z1) = box_muller_pair(u1, u2);
                out.push(z1);
            }
            while out.len() < numel {
                let u1 = ((splitmix64_next(&mut st) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let u2 = ((splitmix64_next(&mut st) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let (z0, z1) = box_muller_pair(u1, u2);
                out.push(z0);
                if out.len() < numel {
                    out.push(z1);
                }
            }
            out
        }
        Rng::Philox4x32 => {
            let key = [spec.key.seed as u32, (spec.key.seed >> 32) as u32];
            let mut out = Vec::with_capacity(numel);
            let mut elem = spec.key.offset;
            const INV_2_32: f64 = 1.0 / 4_294_967_296.0;
            while out.len() < numel {
                let blk = elem / 4;
                let lane = (elem % 4) as usize;
                let words =
                    philox4x32_10([blk as u32, (blk >> 32) as u32, spec.key.stream, 0], key);
                let (z0, z1) = box_muller_pair(
                    f64::from(words[0]) * INV_2_32,
                    f64::from(words[1]) * INV_2_32,
                );
                let (z2, z3) = box_muller_pair(
                    f64::from(words[2]) * INV_2_32,
                    f64::from(words[3]) * INV_2_32,
                );
                let quad = [z0, z1, z2, z3];
                for &v in &quad[lane..] {
                    if out.len() < numel {
                        out.push(v);
                        elem += 1;
                    }
                }
            }
            out
        }
        Rng::Xorshift128Plus => {
            let mut seed_st = spec
                .key
                .seed
                .wrapping_add(u64::from(spec.key.stream).wrapping_mul(0x94d0_49bb_1331_11eb));
            let mut s0 = splitmix64_next(&mut seed_st).max(1);
            let mut s1 = splitmix64_next(&mut seed_st).max(1);
            let mut next_u64 = || {
                let mut x = s0;
                let y = s1;
                s0 = y;
                x ^= x << 23;
                s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
                s1.wrapping_add(y)
            };
            let pairs_skip = spec.key.offset / 2;
            for _ in 0..pairs_skip {
                let _ = next_u64();
                let _ = next_u64();
            }
            let odd = (spec.key.offset & 1) == 1;
            let mut out = Vec::with_capacity(numel);
            const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
            if odd {
                let u1 = ((next_u64() >> 11) as f64) * INV_2_53;
                let u2 = ((next_u64() >> 11) as f64) * INV_2_53;
                out.push(box_muller_pair(u1, u2).1);
            }
            while out.len() < numel {
                let u1 = ((next_u64() >> 11) as f64) * INV_2_53;
                let u2 = ((next_u64() >> 11) as f64) * INV_2_53;
                let (z0, z1) = box_muller_pair(u1, u2);
                out.push(z0);
                if out.len() < numel {
                    out.push(z1);
                }
            }
            out
        }
    };

    let Some(ref order) = spec.draw_order else {
        return Ok(raw);
    };
    let rank = spec.shape.len();
    let mut seen = vec![false; rank];
    if order.len() != rank
        || !order
            .iter()
            .all(|&a| a < rank && !std::mem::replace(&mut seen[a], true))
    {
        return Err(err_shape(
            "NoiseSpec",
            format!("invalid draw_order {order:?} for shape {:?}", spec.shape),
        ));
    }
    if order.iter().enumerate().all(|(i, &a)| i == a) {
        return Ok(raw);
    }
    let draw_shape: Vec<usize> = order.iter().map(|&a| spec.shape[a]).collect();
    let mut out_strides = vec![1usize; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        out_strides[a] = out_strides[a + 1] * spec.shape[a + 1];
    }
    let mut out = vec![0.0_f32; numel];
    let mut draw_coords = vec![0usize; rank];
    for &val in &raw {
        let mut dst = 0usize;
        for (draw_ax, &orig_ax) in order.iter().enumerate() {
            dst += draw_coords[draw_ax] * out_strides[orig_ax];
        }
        out[dst] = val;
        for a in (0..rank).rev() {
            draw_coords[a] += 1;
            if draw_coords[a] < draw_shape[a] {
                break;
            }
            draw_coords[a] = 0;
        }
    }
    Ok(out)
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
                let ((c, dt), (u, _)) = (to_f32_op(ops, p.cond)?, to_f32_op(ops, u)?);
                let c_row = ops.reshape(c, [1, n])?;
                let u_row = ops.reshape(u, [1, n])?;
                let u_hat = ops.l2_normalize_rows(u_row, L2_NORM_EPS)?;
                let dot_uhat = ops.bmm_nt(c_row, u_hat)?;
                let proj_row = ops.scale_by(u_hat, dot_uhat)?;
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
                    let d_row = ops.reshape(diff, [1, n])?;
                    let d_hat = ops.l2_normalize_rows(d_row, L2_NORM_EPS)?;
                    let d_norm = ops.bmm_nt(d_row, d_hat)?; // [1, 1] F32 == ||diff||_2
                    let eta = if let Some(t) = try_step_table(st, "__apg_norm_threshold")? {
                        ops.reshape(t, [1, 1])?
                    } else {
                        // Standalone fallback without bound table: 2*sigmoid(0) == 1.0 -> scale by eta.
                        let zero = ops.scale(d_norm, 0.0)?;
                        let one = ops.two_sigmoid(zero)?;
                        ops.scale(one, norm_threshold)?
                    };
                    // min(||d||_2, eta) = eta - relu(eta - ||d||_2)
                    let gap = ops.subtract(eta, d_norm)?;
                    let clamped_norm = ops.subtract(eta, ops.relu(gap)?)?;
                    let clamped_row = ops.scale_by(d_hat, clamped_norm)?;
                    let clamped = ops.reshape(clamped_row, orig_desc.shape.clone())?;
                    // Preserve `diff`'s layout via zero-diff add only when layout differs.
                    diff = if orig_desc.layout == crate::exec::graph::Layout::Contiguous {
                        clamped
                    } else {
                        let zeros = ops.scale(diff, 0.0)?;
                        ops.add(zeros, clamped)?
                    };
                }

                // Orthogonal component: d_orth = diff - (<diff, c_hat> * c_hat)
                let c_row = ops.reshape(c, [1, n])?;
                let c_hat = ops.l2_normalize_rows(c_row, L2_NORM_EPS)?;
                let d_row2 = ops.reshape(diff, [1, n])?;
                let dot_chat = ops.bmm_nt(d_row2, c_hat)?;
                let proj_row = ops.scale_by(c_hat, dot_chat)?;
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

/// Per-step schedule metadata yielded once per logical accepted update by [`Sampler::steps`]
/// (`API-REVISION` A1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepInfo {
    pub index: usize,
    pub schedule_index: usize,
    pub total: usize,
    pub sigma: f32,
    pub sigma_next: f32,
}

impl StepInfo {
    #[inline]
    pub fn dt(&self) -> f32 {
        self.sigma_next - self.sigma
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

/// Ordered dynamic input appended to `OpGraph.inputs` during a recording via [`Step::table`] or
/// [`Step::noise`]. Preserves exact append order so the host binds handles 1-to-1 with `graph.inputs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DynamicStepInput {
    Table { name: String },
    Noise(StepNoiseRequest),
}

/// Host facts actually inspected during a recording through [`Step`] methods.
///
/// Only facts read join the recording cache key so unaffected steps share one compiled executable.
#[derive(Debug, Clone, Default)]
pub(crate) struct StepFactReads {
    pub(crate) read_index: bool,
    #[allow(dead_code)]
    pub(crate) read_stage: bool,
    pub(crate) read_guided: bool,
    pub(crate) read_terminal: bool,
    pub(crate) read_zero_init: Option<u32>,
    pub(crate) dynamic_tables: BTreeMap<String, ValId>,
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
    host_index: usize,
    host_schedule_index: usize,
    host_total: usize,
    host_stage: u8,
    host_guided: bool,
    host_is_terminal: bool,
    allow_dynamic_tables: bool,
    facts: Rc<RefCell<StepFactReads>>,
    recorder: Option<InputRecorder<'g>>,
}

impl std::fmt::Debug for Step<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Step")
            .field("index", &self.host_index)
            .field("schedule_index", &self.host_schedule_index)
            .field("total", &self.host_total)
            .field("stage", &self.host_stage)
            .field("guided", &self.host_guided)
            .field("tables", &self.tables.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl<'g> Step<'g> {
    /// Construct a [`Step<'g>`] directly inside an `Ops::record` closure from pre-bound scalar
    /// [`Value<'g>`] inputs.
    pub fn from_values(
        ops: &Ops<'g>,
        info: StepInfo,
        sigma: Value<'g>,
        sigma_next: Value<'g>,
        dt: Value<'g>,
        timestep: Value<'g>,
    ) -> Self {
        Self {
            sigma,
            sigma_next,
            dt,
            timestep,
            tables: BTreeMap::new(),
            host_index: info.index,
            host_schedule_index: info.schedule_index,
            host_total: info.total,
            host_stage: 0,
            host_guided: false,
            host_is_terminal: info.sigma_next <= 0.0,
            allow_dynamic_tables: false,
            facts: Rc::new(RefCell::new(StepFactReads::default())),
            recorder: Some(ops.input_recorder()),
        }
    }

    pub(crate) fn from_bind_context(
        info: StepInfo,
        sigma: Value<'g>,
        sigma_next: Value<'g>,
        dt: Value<'g>,
        timestep: Value<'g>,
        recorder: Option<InputRecorder<'g>>,
    ) -> Self {
        Self {
            sigma,
            sigma_next,
            dt,
            timestep,
            tables: BTreeMap::new(),
            host_index: info.index,
            host_schedule_index: info.schedule_index,
            host_total: info.total,
            host_stage: 0,
            host_guided: false,
            host_is_terminal: info.sigma_next <= 0.0,
            allow_dynamic_tables: false,
            facts: Rc::new(RefCell::new(StepFactReads::default())),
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
            host_index: info.index,
            host_schedule_index: info.schedule_index,
            host_total: info.total,
            host_stage: 0,
            host_guided: guided,
            host_is_terminal: is_terminal,
            allow_dynamic_tables: true,
            facts: Rc::new(RefCell::new(StepFactReads::default())),
            recorder: Some(recorder),
        }
    }

    #[inline]
    pub fn with_guided(mut self, guided: bool) -> Self {
        self.host_guided = guided;
        self
    }

    #[inline]
    pub fn with_stage(mut self, stage: u8) -> Self {
        self.host_stage = stage;
        self
    }

    #[inline]
    pub fn with_table_value(mut self, name: impl Into<String>, value: Value<'g>) -> Self {
        self.tables.insert(name.into(), value);
        self
    }

    #[inline]
    pub(crate) fn with_stage_at_next(&self, stage: u8, next_timestep: Value<'g>) -> Self {
        let mut derived = self.clone();
        derived.host_stage = stage;
        derived.sigma = self.sigma_next;
        derived.timestep = next_timestep;
        derived
    }

    #[inline]
    pub(crate) fn with_stage_sigma(&self, stage: u8, sigma: Value<'g>, dt: Value<'g>) -> Self {
        let mut derived = self.clone();
        derived.host_stage = stage;
        derived.sigma = sigma;
        derived.timestep = sigma;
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
        self.host_index < (zero_init_steps as usize)
    }

    #[inline]
    pub(crate) fn host_index_raw(&self) -> usize {
        self.host_index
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
        if self.allow_dynamic_tables
            && let Some(rec) = self.recorder
        {
            let mut facts = self.facts.borrow_mut();
            if let Some(&val_id) = facts.dynamic_tables.get(name) {
                return Ok(Value::from_val_id(val_id));
            }
            let desc = TensorDesc::contiguous(Vec::new(), DType::F32);
            let val = rec.add_input(&format!("step_table_{name}"), desc);
            facts.dynamic_tables.insert(name.to_owned(), val.id());
            facts.dynamic_inputs.push(DynamicStepInput::Table {
                name: name.to_owned(),
            });
            return Ok(val);
        }
        Err(err_op(
            "Step::table",
            format!("step table '{name}' is not bound in this recording"),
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
        let val = rec.add_input(&format!("step_noise_s{}_k{slot}", self.host_stage), desc);
        let req = StepNoiseRequest {
            slot,
            stage: self.host_stage,
            shape: shape.to_vec(),
            dtype,
            val_id: val.id(),
        };
        facts.noise_requests.push(req.clone());
        facts.dynamic_inputs.push(DynamicStepInput::Noise(req));
        Ok(val)
    }

    /// Host fact: zero-based step index in the resolved schedule. Reading joins the recording key.
    #[inline]
    pub fn index(&self) -> usize {
        self.facts.borrow_mut().read_index = true;
        self.host_index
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
    if st.tables.contains_key(name) || st.allow_dynamic_tables {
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
}

/// Schedule grid backing a [`Sampler`] (`API-REVISION` A3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "grid", rename_all = "snake_case")]
pub enum Grid {
    Sigmas(Vec<f32>),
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
    /// Construct a validated [`Grid::Sigmas`] schedule.
    pub fn sigmas(sigmas: Vec<f32>) -> AuthorResult<Self> {
        validate_sigmas(&sigmas, false)?;
        Ok(Self::Sigmas(sigmas))
    }

    /// Rational-shifted FlowMatch sigma grid `shift * t / (1 + (shift - 1) * t)` over `1.0 -> 0.0`.
    pub fn flow_match_shifted(steps: usize, shift: f64) -> AuthorResult<Self> {
        Ok(Self::Sigmas(flow_match_shifted(steps, shift)?))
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
        Ok(Self::Sigmas(sigmas))
    }

    /// Karras sigma grid on `[sigma_max, sigma_min]` with exponent `rho`, followed by terminal `0.0`.
    pub fn karras(steps: usize, sigma_min: f64, sigma_max: f64, rho: f64) -> AuthorResult<Self> {
        Ok(Self::Sigmas(karras_sigmas(
            steps, sigma_min, sigma_max, rho,
        )?))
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
        Ok(Self::Sigmas(sigmas))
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

/// Canonical denoising sampler pairing [`SamplerKind`], [`Grid`], named per-step tables, and an
/// optional [`NoiseStream`] (`API-REVISION` A1 & A3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sampler {
    pub kind: SamplerKind,
    grid: Grid,
    sigmas: Vec<f32>,
    model_timesteps: Vec<f32>,
    vp_alphas: Option<Vec<f32>>,
    increasing: bool,
    schedule_offset: usize,
    tables: BTreeMap<String, Vec<f32>>,
    noise_stream: Option<NoiseStream>,
}

impl Sampler {
    /// Construct a validated [`Sampler`] from an integrator [`SamplerKind`] and [`Grid`].
    pub fn new(kind: SamplerKind, grid: Grid) -> AuthorResult<Self> {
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

        let (sigmas, model_timesteps, vp_alphas, increasing) = match &grid {
            Grid::Sigmas(s) => {
                validate_sigmas(s, false)?;
                (s.clone(), s.clone(), None, false)
            }
            Grid::Times { t, increasing } => {
                validate_sigmas(t, *increasing)?;
                (t.clone(), t.clone(), None, *increasing)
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
                (sigs, model_t, Some(alphas), false)
            }
        };

        Ok(Self {
            kind,
            grid,
            sigmas,
            model_timesteps,
            vp_alphas,
            increasing,
            schedule_offset: 0,
            tables: BTreeMap::new(),
            noise_stream: None,
        })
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
                        self.tables.clear();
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
                        let mut next_s = Vec::with_capacity(self.sigmas.len() - pos + 1);
                        next_s.push(target);
                        next_s.extend_from_slice(&self.sigmas[pos..]);
                        let mut next_t = Vec::with_capacity(next_s.len());
                        next_t.push(target);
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
                        self.tables.clear();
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
                let init_steps = ((total as f64) * f64::from(strength)).floor() as usize;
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
        Ok(self)
    }

    fn slice_from(&mut self, start: usize) {
        self.sigmas = self.sigmas[start..].to_vec();
        self.model_timesteps = self.model_timesteps[start..].to_vec();
        if let Some(ref alphas) = self.vp_alphas {
            self.vp_alphas = Some(alphas[start..].to_vec());
        }
        for rows in self.tables.values_mut() {
            if start < rows.len() {
                *rows = rows[start..].to_vec();
            }
        }
        self.schedule_offset = self.schedule_offset.saturating_add(start);
    }

    /// Attach a named per-step scalar table bound as data via [`Step::table`].
    pub fn with_table(mut self, name: &'static str, rows: Vec<f32>) -> AuthorResult<Self> {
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
        self.tables.insert(name.to_owned(), rows);
        Ok(self)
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
        if self.increasing {
            step.sigma_next >= 1.0
        } else {
            step.sigma_next <= 0.0
        }
    }

    /// Yield **ONE [`StepInfo`] per accepted logical update** (`len == self.num_steps()`).
    pub fn steps(&self) -> impl ExactSizeIterator<Item = StepInfo> + DoubleEndedIterator + '_ {
        let total = self.num_steps();
        let offset = self.schedule_offset;
        (0..total).map(move |index| StepInfo {
            index,
            schedule_index: offset + index,
            total,
            sigma: self.sigmas[index],
            sigma_next: self.sigmas[index + 1],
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

    /// Resolve a user-attached or internal per-step scalar table value for `step_index`.
    pub(crate) fn resolve_table_value(&self, name: &str, step_index: usize) -> AuthorResult<f32> {
        if let Some(rows) = self.tables.get(name) {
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
        match name {
            "__timestep_next" => Ok(self.model_timestep_at(step_index + 1)),
            "__inv_sigma" => Ok(if s.abs() < 1e-12 {
                0.0
            } else {
                (1.0 / s64) as f32
            }),
            "__inv_one_minus_sigma" => Ok(if (1.0 - s64).abs() < 1e-12 {
                0.0
            } else {
                (1.0 / (1.0 - s64)) as f32
            }),
            "__euler_x_coeff" => Ok(if s64.abs() < 1e-12 {
                0.0
            } else {
                (sn64 / s64) as f32
            }),
            "__euler_x0_coeff" => Ok(if s64.abs() < 1e-12 {
                1.0
            } else {
                (1.0 - sn64 / s64) as f32
            }),
            "__vp_sqrt_alpha" | "__vp_sqrt_one_minus_alpha" | "__vp_inv_sqrt_alpha" => {
                let a = self
                    .vp_alphas
                    .as_ref()
                    .and_then(|v| v.get(step_index).copied())
                    .map(f64::from)
                    .unwrap_or_else(|| (1.0 - s64).clamp(0.0, 1.0).powi(2));
                let sa = a.max(1e-12).sqrt();
                match name {
                    "__vp_sqrt_alpha" => Ok(sa as f32),
                    "__vp_sqrt_one_minus_alpha" => Ok((1.0 - a).max(0.0).sqrt() as f32),
                    "__vp_inv_sqrt_alpha" => Ok((1.0 / sa) as f32),
                    _ => unreachable!(),
                }
            }
            "__dpm_sc" | "__dpm_cc" | "__dpm_pc" => {
                let prev_s = (step_index > 0).then(|| f64::from(self.sigmas[step_index - 1]));
                let (sc, cc, pc) = dpm_2m_coeffs(s64, sn64, prev_s);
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
                let (c_x, c_last, c_m0, c_p, c_corr) = if step_index == 0 {
                    (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32)
                } else {
                    let s0 = f64::from(self.sigmas[step_index - 1]);
                    let s1 = (step_index >= 2).then(|| f64::from(self.sigmas[step_index - 2]));
                    let prev_ord = if s <= 0.0 {
                        1
                    } else {
                        max_order.min(step_index)
                    };
                    let (xs, m0c, pc, cc) = unipc_coeffs(s64, s0, s1, prev_ord, true, bh2);
                    (0.0_f32, xs, m0c, pc, cc)
                };
                let ord = if s_next <= 0.0 {
                    1
                } else {
                    max_order.min(step_index + 1)
                };
                let prev_s = (step_index >= 1).then(|| f64::from(self.sigmas[step_index - 1]));
                let (p_cur, p_m0, p_p, _) = unipc_coeffs(sn64, s64, prev_s, ord, false, bh2);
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
                    let sig_up = if sn64 <= 0.0 || s64 <= 1e-12 {
                        0.0
                    } else {
                        let raw = eta
                            * ((sn64 * sn64 * (s64 * s64 - sn64 * sn64).max(0.0)) / (s64 * s64))
                                .sqrt();
                        raw.min(sn64)
                    };
                    let sig_down = (sn64 * sn64 - sig_up * sig_up).max(0.0).sqrt();
                    ((1.0 - sig_down) as f32, sig_down as f32, sig_up as f32)
                };
                Ok(match name {
                    "__ddim_c_x0" => c_x0,
                    "__ddim_c_eps" => c_eps,
                    "__ddim_c_noise" => c_noise,
                    _ => unreachable!(),
                })
            }
            "__anc_dt_down" | "__anc_sigma_up" => {
                let eta = match self.kind {
                    SamplerKind::EulerAncestral { eta } => f64::from(eta),
                    _ => 1.0,
                };
                let sig_up = if sn64 <= 0.0 || s64 <= 1e-12 {
                    0.0
                } else {
                    let raw = eta
                        * ((sn64 * sn64 * (s64 * s64 - sn64 * sn64).max(0.0)) / (s64 * s64)).sqrt();
                    raw.min(sn64)
                };
                let sig_down = (sn64 * sn64 - sig_up * sig_up).max(0.0).sqrt();
                let dt_down = sig_down - s64;
                Ok(match name {
                    "__anc_dt_down" => dt_down as f32,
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

    fn prediction_to_velocity_f32<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x_f32: Value<'g>,
        pred: Prediction<'g>,
    ) -> AuthorResult<Value<'g>> {
        let (p_f32, _) = to_f32_op(ops, pred.value())?;
        check_same_shape(ops, x_f32, p_f32, "prediction_to_velocity")?;
        match pred {
            Prediction::Velocity(_) => Ok(p_f32),
            Prediction::Sample(_) => {
                // v = (x - x0) / sigma
                let diff = ops.subtract(x_f32, p_f32)?;
                let inv_s = self.resolve_table_value("__inv_sigma", st.host_index_raw())?;
                scale_with_step_or_const(ops, st, diff, "__inv_sigma", inv_s)
            }
            Prediction::Epsilon(_) => {
                if self.vp_alphas.is_some() {
                    let x0 = self.prediction_to_x0_f32(ops, st, x_f32, pred)?;
                    let diff = ops.subtract(x_f32, x0)?;
                    let inv_s = self.resolve_table_value("__inv_sigma", st.host_index_raw())?;
                    scale_with_step_or_const(ops, st, diff, "__inv_sigma", inv_s)
                } else {
                    let diff = ops.subtract(p_f32, x_f32)?;
                    let inv =
                        self.resolve_table_value("__inv_one_minus_sigma", st.host_index_raw())?;
                    scale_with_step_or_const(ops, st, diff, "__inv_one_minus_sigma", inv)
                }
            }
            Prediction::V(_) => {
                let x0 = self.prediction_to_x0_f32(ops, st, x_f32, pred)?;
                let diff = ops.subtract(x_f32, x0)?;
                let inv_s = self.resolve_table_value("__inv_sigma", st.host_index_raw())?;
                scale_with_step_or_const(ops, st, diff, "__inv_sigma", inv_s)
            }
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
            Prediction::Velocity(_) => {
                // x0 = x - sigma * v
                let sv = ops.scale_by(p_f32, st.sigma())?;
                ops.subtract(x_f32, sv)
            }
            Prediction::Epsilon(_) => {
                if self.vp_alphas.is_some() {
                    let idx = st.host_index_raw();
                    let s1m = self.resolve_table_value("__vp_sqrt_one_minus_alpha", idx)?;
                    let inv_sa = self.resolve_table_value("__vp_inv_sqrt_alpha", idx)?;
                    let term =
                        scale_with_step_or_const(ops, st, p_f32, "__vp_sqrt_one_minus_alpha", s1m)?;
                    let num = ops.subtract(x_f32, term)?;
                    scale_with_step_or_const(ops, st, num, "__vp_inv_sqrt_alpha", inv_sa)
                } else {
                    let idx = st.host_index_raw();
                    let inv = self.resolve_table_value("__inv_one_minus_sigma", idx)?;
                    let se = ops.scale_by(p_f32, st.sigma())?;
                    let num = ops.subtract(x_f32, se)?;
                    scale_with_step_or_const(ops, st, num, "__inv_one_minus_sigma", inv)
                }
            }
            Prediction::V(_) => {
                let idx = st.host_index_raw();
                let sa = self.resolve_table_value("__vp_sqrt_alpha", idx)?;
                let s1m = self.resolve_table_value("__vp_sqrt_one_minus_alpha", idx)?;
                let a_term = scale_with_step_or_const(ops, st, x_f32, "__vp_sqrt_alpha", sa)?;
                let b_term =
                    scale_with_step_or_const(ops, st, p_f32, "__vp_sqrt_one_minus_alpha", s1m)?;
                ops.subtract(a_term, b_term)
            }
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
            Prediction::V(_) => {
                let idx = st.host_index_raw();
                let sa = self.resolve_table_value("__vp_sqrt_alpha", idx)?;
                let s1m = self.resolve_table_value("__vp_sqrt_one_minus_alpha", idx)?;
                let a_term = scale_with_step_or_const(ops, st, p_f32, "__vp_sqrt_alpha", sa)?;
                let b_term =
                    scale_with_step_or_const(ops, st, x_f32, "__vp_sqrt_one_minus_alpha", s1m)?;
                ops.add(a_term, b_term)
            }
            Prediction::Velocity(_) | Prediction::Sample(_) => {
                let x0 = self.prediction_to_x0_f32(ops, st, x_f32, pred)?;
                let v = self.prediction_to_velocity_f32(ops, st, x_f32, pred)?;
                // Under rectified flow: eps = x0 + v
                ops.add(x0, v)
            }
        }
    }

    /// Record a single-evaluation on-device update (`API-REVISION` A3).
    ///
    /// **Refuses** multi-stage / multistep integrators (`Heun`, `Dpm2m`, `UniPc`, `PiFlow`) with
    /// a typed `AuthorError::InvalidOp` BEFORE recording any ops! Use [`Self::integrate_op`] for
    /// those integrators.
    pub fn step_op<'g>(
        &self,
        ops: &Ops<'g>,
        st: &Step<'g>,
        x: Value<'g>,
        p: Prediction<'g>,
        hist: &[Value<'g>],
    ) -> AuthorResult<(Value<'g>, Vec<Value<'g>>)> {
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
                check_same_shape(ops, x, p.value(), "Sampler::step_op")?;
                let x_desc = ops.desc(x)?;
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let v_f32 = self.prediction_to_velocity_f32(ops, st, x_f32, p)?;
                let idx = st.host_index_raw();
                let dt_down = self.resolve_table_value("__anc_dt_down", idx)?;
                let delta = scale_with_step_or_const(ops, st, v_f32, "__anc_dt_down", dt_down)?;
                let mut next = ops.add(x_f32, delta)?;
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
                let (x_f32, orig_dt) = to_f32_op(ops, x)?;
                let v0 = self.prediction_to_velocity_f32(ops, &st0, x_f32, p0)?;
                if st.is_terminal() {
                    // Terminal Euler exception at sigma_next == 0 (or 1.0 when increasing).
                    let next = ops.add(x_f32, ops.scale_by(v0, st.dt())?)?;
                    return Ok((from_f32_op(ops, next, orig_dt)?, Vec::new()));
                }
                let x_pred_f32 = ops.add(x_f32, ops.scale_by(v0, st.dt())?)?;
                let x_pred = from_f32_op(ops, x_pred_f32, orig_dt)?;
                let next_ts =
                    try_step_table(st, "__timestep_next")?.unwrap_or_else(|| st.sigma_next());
                let st1 = st.with_stage_at_next(1, next_ts);
                let p1 = f(&st1, x_pred)?;
                let v1 = self.prediction_to_velocity_f32(ops, &st1, x_pred_f32, p1)?;
                // 0.5 is a structural constant of Heun (identical across every step!).
                let half_dt = ops.scale(st.dt(), 0.5)?;
                let v_sum = ops.add(v0, v1)?;
                let next = ops.add(x_f32, ops.scale_by(v_sum, half_dt)?)?;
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
                let orig_dt = ops.dtype(x)?;
                let mut cur = x;
                let dt_sub_val = if let Some(v) = try_step_table(st, "__piflow_dt_sub")? {
                    v
                } else {
                    ops.scale(st.dt(), 1.0 / (sub as f32))?
                };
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
                    let st_k = st.with_stage_sigma(k as u8, sigma_k, dt_sub_val);
                    let pk = f(&st_k, cur)?;
                    let (cur_f32, _) = to_f32_op(ops, cur)?;
                    let vk = self.prediction_to_velocity_f32(ops, &st_k, cur_f32, pk)?;
                    let next_f32 = ops.add(cur_f32, ops.scale_by(vk, dt_sub_val)?)?;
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
    let sigma = f64::from(step.sigma);
    let x0: Vec<f32> = latent
        .iter()
        .zip(pred)
        .map(|(&x, &v)| (f64::from(x) - sigma * f64::from(v)) as f32)
        .collect();
    let (sc, cc, pc) = dpm_2m_coeffs(
        sigma,
        f64::from(step.sigma_next),
        state.prev_sigma.map(f64::from),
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
    state.prev_sigma = Some(step.sigma);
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
    let sigma = f64::from(step.sigma);
    let x0: Vec<f32> = latent
        .iter()
        .zip(pred)
        .map(|(&x, &v)| x - step.sigma * v)
        .collect();
    let cur = match state.last_latent.as_deref() {
        Some(last) if !state.outputs.is_empty() => unipc_update_f32(
            &state.outputs,
            &state.sigmas,
            sigma,
            last,
            state.last_order,
            Some(&x0),
            state.bh2,
        ),
        _ => latent.to_vec(),
    };
    if state.outputs.len() >= 2 {
        state.outputs.remove(0);
        state.sigmas.remove(0);
    }
    state.outputs.push(x0);
    state.sigmas.push(sigma);
    let ord = if step.sigma_next <= 0.0 {
        1
    } else {
        usize::from(state.order).min(state.outputs.len())
    };
    state.last_order = ord;
    state.last_latent = Some(cur.clone());
    latent.copy_from_slice(&unipc_update_f32(
        &state.outputs,
        &state.sigmas,
        f64::from(step.sigma_next),
        &cur,
        ord,
        None,
        state.bh2,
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

fn dpm_2m_coeffs(sigma_now: f64, sigma_next: f64, prev_sigma: Option<f64>) -> (f32, f32, f32) {
    if sigma_next <= 0.0 {
        return (0.0, 1.0, 0.0);
    }
    let (s_s, s_t) = (sigma_now.clamp(0.0, 1.0), sigma_next.clamp(0.0, 1.0));
    let (lam_s, lam_t) = (log_snr(s_s), log_snr(s_t));
    let h = lam_t - lam_s;
    let x0_s = -(1.0 - s_t) * if !h.is_finite() { -1.0 } else { (-h).exp_m1() };
    let k = prev_sigma.and_then(|ps| {
        let h0 = lam_s - log_snr(ps.clamp(0.0, 1.0));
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

fn unipc_coeffs(
    sigma_t: f64,
    sigma_s0: f64,
    sigma_s1: Option<f64>,
    order: usize,
    has_corr: bool,
    bh2: bool,
) -> (f32, f32, f32, f32) {
    if sigma_t <= 0.0 && !has_corr && order <= 1 {
        return (0.0, 1.0, 0.0, 0.0);
    }
    let (lam_s0, h) = (log_snr(sigma_s0), log_snr(sigma_t) - log_snr(sigma_s0));
    if h.abs() < 1e-12 {
        return (1.0, 0.0, 0.0, 0.0);
    }
    let rk = if order >= 2 {
        sigma_s1.map(|s1| (log_snr(s1) - lam_s0) / h)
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
    let (xs, bs) = (
        (sigma_t / sigma_s0.max(1e-12)) as f32,
        ((1.0 - sigma_t) * hp1) as f32,
    );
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

fn unipc_update_f32(
    outputs: &[Vec<f32>],
    sigmas: &[f64],
    sigma_t: f64,
    x: &[f32],
    order: usize,
    corr: Option<&[f32]>,
    bh2: bool,
) -> Vec<f32> {
    let n = outputs.len();
    let prev = (order >= 2 && n >= 2).then(|| (outputs[n - 2].as_slice(), sigmas[n - 2]));
    let (xs, m0c, pc, cc) = unipc_coeffs(
        sigma_t,
        sigmas[n - 1],
        prev.map(|(_, s)| s),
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
    use crate::v1::engine::Engine;

    fn test_budget() -> HardwareBudget {
        HardwareBudget {
            usable_vram_bytes: 16 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        }
    }

    #[test]
    fn steps_yield_one_per_logical_update_and_step_op_refuses_multistage() {
        let grid = Grid::flow_match_shifted(3, 1.0).unwrap();
        let euler = Sampler::new(SamplerKind::Euler, grid.clone()).unwrap();
        let steps: Vec<StepInfo> = euler.steps().collect();
        assert_eq!(steps.len(), euler.num_steps());
        assert_eq!(
            steps.iter().map(|s| s.index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            steps.iter().map(|s| s.schedule_index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        let d = TensorDesc::contiguous([1], DType::F32);
        let scalar = TensorDesc::contiguous(Vec::<usize>::new(), DType::F32);
        let samplers = [
            Sampler::new(SamplerKind::Euler, grid.clone()).unwrap(),
            Sampler::new(SamplerKind::Heun, grid.clone()).unwrap(),
            Sampler::new(SamplerKind::Dpm2m, grid.clone()).unwrap(),
            Sampler::new(
                SamplerKind::UniPc {
                    order: 2,
                    bh2: true,
                },
                grid.clone(),
            )
            .unwrap(),
            Sampler::new(SamplerKind::PiFlow { substeps: 2 }, grid).unwrap(),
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
            Grid::sigmas(vec![1.0, 0.75, 0.0]).unwrap(),
        )
        .unwrap();
        let (mut latent, mut eval_count) = (vec![5.0_f32], 0usize);
        let steps: Vec<StepInfo> = sampler.steps().collect();
        for &step in &steps {
            step_heun_f32(&mut latent, step, Some(guidance), None, |x, _, is_cond| {
                eval_count += 1;
                Ok(vec![x[0] + if is_cond { 1.0 } else { -1.0 }])
            })
            .unwrap();
        }
        assert_eq!((latent, eval_count), (vec![-1.4375], 6));

        let step0 = steps[0];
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
                let st =
                    Step::from_values(ops, step0, ins[3], ins[4], ins[5], ins[6]).with_guided(true);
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
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let ladder = compile_plan_for(&graph, &backend, &test_budget()).unwrap();
        let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();
        let ins = BTreeMap::from([
            (graph.inputs[0], f(5.0)),
            (graph.inputs[1], f(1.0)),
            (graph.inputs[2], f(-1.0)),
            (graph.inputs[3], f(step0.sigma)),
            (graph.inputs[4], f(step0.sigma_next)),
            (graph.inputs[5], f(step0.dt())),
            (graph.inputs[6], f(step0.sigma)),
        ]);
        let (exec, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &ins).unwrap();
        assert_eq!(
            decode_f32_slice(&exec.outputs[&graph.outputs[0]], DType::F32).unwrap(),
            vec![3.25]
        );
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
        let step1 = StepInfo {
            index: 1,
            schedule_index: 1,
            total: 4,
            sigma: 0.75,
            sigma_next: 0.5,
        };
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
                    let st = Step::from_values(ops, step1, ins[2], ins[3], ins[4], ins[5])
                        .with_guided(true);
                    let (out, _) = g.apply_op(ops, &st, Preds::joint(ins[0], ins[1]), None)?;
                    Ok(out)
                },
            )
            .unwrap();
            let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
            let ladder = compile_plan_for(&graph, &backend, &test_budget()).unwrap();
            let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();
            let ins = BTreeMap::from([
                (graph.inputs[0], encode_f32_slice(c, DType::F32).unwrap()),
                (graph.inputs[1], encode_f32_slice(u, DType::F32).unwrap()),
                (graph.inputs[2], f(step1.sigma)),
                (graph.inputs[3], f(step1.sigma_next)),
                (graph.inputs[4], f(step1.dt())),
                (graph.inputs[5], f(step1.sigma)),
            ]);
            let (exec, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &ins).unwrap();
            decode_f32_slice(&exec.outputs[&graph.outputs[0]], DType::F32).unwrap()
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
}
