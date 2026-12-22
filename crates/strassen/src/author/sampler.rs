//! Unified diffusion / flow-matching sampler library (`strassen::author::sampler`, `cr-435` + `cr-428`).
//!
//! Canonical **`sampler`** naming (reserving `scheduler` for request/GPU scheduling). Provides
//! [`Guidance`], [`SamplerKind`], [`StepBranch`], [`StepInfo`], [`Sampler`], pure on-device [`Net`]
//! ops (`apply_guidance_op`, `step_op`, `heun_correct_op`, `dpm_2m_step_op`, `unipc_step_op`), and
//! host FP32 reference functions. Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::Ops;
use crate::exec::graph::DType;

const PROJ_EPS: f64 = 1e-8;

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

/// Classifier-Free Guidance strategy applied to conditional / unconditional predictions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Guidance {
    None,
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
        zero_init_steps: usize,
    },
}

impl Guidance {
    #[inline]
    pub const fn requires_uncond(&self) -> bool {
        !matches!(self, Self::None)
    }
    #[inline]
    pub const fn is_zero_init_step(&self, step_index: usize) -> bool {
        matches!(self, Self::CfgZeroStar { zero_init_steps, .. } if step_index < *zero_init_steps)
    }
    pub fn validate(&self) -> AuthorResult<()> {
        let ok = match *self {
            Self::None => true,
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
}

/// ODE integration family implemented by [`Sampler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SamplerKind {
    FlowEuler,
    FlowHeun,
    DpmSolver2M { karras: bool },
    UniPc { order: u8 },
}

/// Conditioning branch selector carried on [`StepInfo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepBranch {
    Single,
    Cond,
    Uncond,
}

/// Per-step schedule metadata yielded by [`Sampler::steps`] and consumed by [`Sampler::step_op`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepInfo {
    pub index: usize,
    pub total: usize,
    pub sigma: f32,
    pub sigma_next: f32,
    pub dt: f32,
    pub branch: StepBranch,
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

#[derive(Debug, Clone, Default)]
pub struct ApgState {
    running_avg: Option<Vec<f32>>,
}
impl ApgState {
    pub fn reset(&mut self) {
        self.running_avg = None;
    }
}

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

#[derive(Debug, Clone)]
pub struct UniPcState {
    order: u8,
    outputs: Vec<Vec<f32>>,
    sigmas: Vec<f64>,
    last_latent: Option<Vec<f32>>,
    last_order: usize,
}
impl UniPcState {
    pub fn new(order: u8) -> AuthorResult<Self> {
        if !(1..=2).contains(&order) {
            return Err(err_op("UniPcState", format!("order {order} not in 1..=2")));
        }
        Ok(Self {
            order,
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

#[derive(Debug, Clone, Default)]
pub struct UniPcDeviceState<'g> {
    pub prev_outputs: Vec<(Value<'g>, f32)>,
    pub last_latent: Option<Value<'g>>,
    pub last_order: usize,
}

/// Canonical denoising sampler pairing [`SamplerKind`], non-increasing `sigmas`, and [`Guidance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sampler {
    pub kind: SamplerKind,
    pub sigmas: Vec<f32>,
    pub guidance: Guidance,
}

impl Sampler {
    pub fn flow_euler(steps: u32) -> AuthorResult<Self> {
        Self::from_sigmas(
            SamplerKind::FlowEuler,
            flow_match_shifted(steps as usize, 1.0)?,
        )
    }
    pub fn flow_heun(steps: u32) -> AuthorResult<Self> {
        Self::from_sigmas(
            SamplerKind::FlowHeun,
            flow_match_shifted(steps as usize, 1.0)?,
        )
    }
    pub fn uni_pc(steps: u32, order: u8) -> AuthorResult<Self> {
        Self::from_sigmas(
            SamplerKind::UniPc { order },
            flow_match_shifted(steps as usize, 1.0)?,
        )
    }

    pub fn dpm_solver_2m(steps: u32, karras: bool) -> AuthorResult<Self> {
        let s = if karras {
            karras_sigmas(steps as usize, 0.002, 1.0, 7.0)?
        } else {
            flow_match_shifted(steps as usize, 1.0)?
        };
        Self::from_sigmas(SamplerKind::DpmSolver2M { karras }, s)
    }

    pub fn from_sigmas(kind: SamplerKind, sigmas: Vec<f32>) -> AuthorResult<Self> {
        if let SamplerKind::UniPc { order } = kind {
            if !(1..=2).contains(&order) {
                return Err(err_op("Sampler::from_sigmas", "UniPC order must be 1..=2"));
            }
        }
        if sigmas.len() < 2
            || sigmas.iter().any(|&s| !s.is_finite() || s < 0.0)
            || sigmas.windows(2).any(|w| w[0] < w[1])
        {
            return Err(err_op(
                "Sampler::from_sigmas",
                "sigmas must have len >= 2, finite >= 0, non-increasing",
            ));
        }
        Ok(Self {
            kind,
            sigmas,
            guidance: Guidance::None,
        })
    }

    pub fn with_guidance(mut self, guidance: Guidance) -> AuthorResult<Self> {
        guidance.validate()?;
        self.guidance = guidance;
        Ok(self)
    }
    #[inline]
    pub fn num_steps(&self) -> usize {
        self.sigmas.len().saturating_sub(1)
    }

    pub fn with_shift(mut self, shift: f32) -> AuthorResult<Self> {
        let sh = f64::from(shift);
        if !sh.is_finite() || sh <= 0.0 {
            return Err(err_op(
                "Sampler::with_shift",
                format!("invalid shift {shift}"),
            ));
        }
        for s in &mut self.sigmas {
            let v = f64::from(*s);
            if v > 0.0 && v < 1.0 {
                *s = ((sh * v) / (1.0 + (sh - 1.0) * v)) as f32;
            }
        }
        Ok(self)
    }

    pub fn with_denoise(mut self, strength: f32) -> AuthorResult<Self> {
        let st = f64::from(strength);
        if !st.is_finite() || st <= 0.0 || st > 1.0 {
            return Err(err_op(
                "Sampler::with_denoise",
                format!("invalid strength {strength}"),
            ));
        }
        let total = self.num_steps();
        let active = ((total as f64) * st).round().max(1.0) as usize;
        self.sigmas = self.sigmas[total.saturating_sub(active)..].to_vec();
        Ok(self)
    }

    pub fn steps(&self) -> Vec<StepInfo> {
        let (total, guided) = (self.num_steps(), self.guidance.requires_uncond());
        let mut out = Vec::with_capacity(if guided { total * 2 } else { total });
        for index in 0..total {
            let (sigma, sigma_next) = (self.sigmas[index], self.sigmas[index + 1]);
            let mk = |branch| StepInfo {
                index,
                total,
                sigma,
                sigma_next,
                dt: sigma_next - sigma,
                branch,
            };
            if guided {
                out.push(mk(StepBranch::Cond));
                out.push(mk(StepBranch::Uncond));
            } else {
                out.push(mk(StepBranch::Single));
            }
        }
        out
    }

    /// Record on-device FP32 guidance (`None`, `Cfg`, `CfgZeroStar` zero-init).
    pub fn apply_guidance_op<'g>(
        &self,
        ops: &Ops<'g>,
        cond: Value<'g>,
        uncond: Option<Value<'g>>,
        step: StepInfo,
    ) -> AuthorResult<Value<'g>> {
        self.guidance.validate()?;
        match self.guidance {
            Guidance::None => Ok(cond),
            Guidance::Cfg { scale } => {
                let u = uncond.ok_or_else(|| err_op("apply_guidance_op", "Cfg requires uncond"))?;
                check_same_shape(ops, cond, u, "apply_guidance_op")?;
                if scale.to_bits() == 1.0_f32.to_bits() {
                    return Ok(cond);
                }
                let ((c, dt), (u, _)) = (to_f32_op(ops, cond)?, to_f32_op(ops, u)?);
                let diff = ops.subtract(c, u)?;
                from_f32_op(ops, ops.add(u, ops.scale(diff, scale)?)?, dt)
            }
            Guidance::CfgZeroStar {
                zero_init_steps, ..
            } if step.index < zero_init_steps => ops.scale(cond, 0.0),
            Guidance::CfgZeroStar { .. } | Guidance::Apg { .. } => Err(err_op(
                "apply_guidance_op",
                "projected guidance requires apply_guidance_projected_op or apply_guidance_f32",
            )),
        }
    }

    /// Record on-device projected guidance (`CfgZeroStar` / `Apg`) in FP32 from scalar stats.
    pub fn apply_guidance_projected_op<'g>(
        &self,
        ops: &Ops<'g>,
        cond: Value<'g>,
        uncond: Value<'g>,
        step: StepInfo,
        proj_coeff: f32,
        norm_scale: f32,
    ) -> AuthorResult<Value<'g>> {
        self.guidance.validate()?;
        check_same_shape(ops, cond, uncond, "apply_guidance_projected_op")?;
        if !proj_coeff.is_finite() || !norm_scale.is_finite() {
            return Err(err_op("apply_guidance_projected_op", "non-finite scalar"));
        }
        match self.guidance {
            Guidance::None | Guidance::Cfg { .. } => {
                self.apply_guidance_op(ops, cond, Some(uncond), step)
            }
            Guidance::CfgZeroStar {
                scale,
                zero_init_steps,
            } => {
                if step.index < zero_init_steps {
                    return ops.scale(cond, 0.0);
                }
                let ((c, dt), (u, _)) = (to_f32_op(ops, cond)?, to_f32_op(ops, uncond)?);
                from_f32_op(
                    ops,
                    weighted_sum_op(ops, &[(c, scale), (u, (1.0 - scale) * proj_coeff)])?,
                    dt,
                )
            }
            Guidance::Apg { scale, .. } => {
                let ((c, dt), (u, _)) = (to_f32_op(ops, cond)?, to_f32_op(ops, uncond)?);
                let (delta, k) = (ops.subtract(c, u)?, scale - 1.0);
                from_f32_op(
                    ops,
                    weighted_sum_op(ops, &[(c, 1.0 - k * proj_coeff), (delta, k * norm_scale)])?,
                    dt,
                )
            }
        }
    }

    /// Record one on-device FP32 denoising step (`latent + dt * pred`; zero host round-trips).
    pub fn step_op<'g>(
        &self,
        ops: &Ops<'g>,
        latent: Value<'g>,
        pred: Value<'g>,
        step: StepInfo,
    ) -> AuthorResult<Value<'g>> {
        check_same_shape(ops, latent, pred, "step_op")?;
        if step.dt == 0.0 {
            return Ok(latent);
        }
        let ((x, dt), (v, _)) = (to_f32_op(ops, latent)?, to_f32_op(ops, pred)?);
        from_f32_op(ops, weighted_sum_op(ops, &[(x, 1.0), (v, step.dt)])?, dt)
    }

    /// Record 2nd-order on-device Heun corrector (`latent + 0.5 * dt * (v0 + v1)`).
    pub fn heun_correct_op<'g>(
        &self,
        ops: &Ops<'g>,
        latent: Value<'g>,
        v0: Value<'g>,
        v1: Value<'g>,
        step: StepInfo,
    ) -> AuthorResult<Value<'g>> {
        check_same_shape(ops, latent, v0, "heun_correct_op")?;
        check_same_shape(ops, latent, v1, "heun_correct_op")?;
        if step.sigma_next <= 0.0 {
            return self.step_op(ops, latent, v0, step);
        }
        let ((x, dt), (a, _), (b, _)) = (
            to_f32_op(ops, latent)?,
            to_f32_op(ops, v0)?,
            to_f32_op(ops, v1)?,
        );
        from_f32_op(
            ops,
            weighted_sum_op(ops, &[(x, 1.0), (ops.add(a, b)?, 0.5 * step.dt)])?,
            dt,
        )
    }

    /// Record on-device DPM-Solver++(2M) step returning `(next_latent, current_x0)`.
    pub fn dpm_2m_step_op<'g>(
        &self,
        ops: &Ops<'g>,
        latent: Value<'g>,
        pred: Value<'g>,
        prev_x0: Option<(Value<'g>, f32)>,
        step: StepInfo,
    ) -> AuthorResult<(Value<'g>, Value<'g>)> {
        check_same_shape(ops, latent, pred, "dpm_2m_step_op")?;
        let ((x, dt), (v, _)) = (to_f32_op(ops, latent)?, to_f32_op(ops, pred)?);
        let x0 = if step.sigma == 0.0 {
            x
        } else {
            ops.subtract(x, ops.scale(v, step.sigma)?)?
        };
        let (sc, cc, pc) = dpm_2m_coeffs(
            f64::from(step.sigma),
            f64::from(step.sigma_next),
            prev_x0.map(|(_, s)| f64::from(s)),
        );
        let next = match prev_x0 {
            Some((p, _)) if pc != 0.0 => {
                check_same_shape(ops, latent, p, "dpm_2m_step_op")?;
                weighted_sum_op(ops, &[(x, sc), (x0, cc), (to_f32_op(ops, p)?.0, pc)])?
            }
            _ => weighted_sum_op(ops, &[(x, sc), (x0, cc)])?,
        };
        Ok((from_f32_op(ops, next, dt)?, x0))
    }

    /// Record on-device rectified-flow UniPC-bh2 step keeping multistep history on device.
    pub fn unipc_step_op<'g>(
        &self,
        ops: &Ops<'g>,
        latent: Value<'g>,
        pred: Value<'g>,
        state: &mut UniPcDeviceState<'g>,
        step: StepInfo,
    ) -> AuthorResult<Value<'g>> {
        check_same_shape(ops, latent, pred, "unipc_step_op")?;
        let max_order = match self.kind {
            SamplerKind::UniPc { order } => usize::from(order.clamp(1, 2)),
            _ => 2,
        };
        let ((x, dt), (v, _)) = (to_f32_op(ops, latent)?, to_f32_op(ops, pred)?);
        let x0 = if step.sigma == 0.0 {
            x
        } else {
            ops.subtract(x, ops.scale(v, step.sigma)?)?
        };
        let cur = match state.last_latent {
            Some(last) if !state.prev_outputs.is_empty() => unipc_update_op(
                ops,
                &state.prev_outputs,
                f64::from(step.sigma),
                last,
                state.last_order,
                Some(x0),
            )?,
            _ => x,
        };
        if state.prev_outputs.len() >= 2 {
            state.prev_outputs.remove(0);
        }
        state.prev_outputs.push((x0, step.sigma));
        let ord = if step.sigma_next <= 0.0 {
            1
        } else {
            max_order.min(state.prev_outputs.len())
        };
        state.last_order = ord;
        state.last_latent = Some(cur);
        from_f32_op(
            ops,
            unipc_update_op(
                ops,
                &state.prev_outputs,
                f64::from(step.sigma_next),
                cur,
                ord,
                None,
            )?,
            dt,
        )
    }
}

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

/// Apply [`Guidance`] in strict FP32 host math (`None`, `Cfg`, `Apg`, `CfgZeroStar`).
pub fn apply_guidance_f32(
    guidance: Guidance,
    cond: &[f32],
    uncond: Option<&[f32]>,
    step_index: usize,
    apg_state: Option<&mut ApgState>,
) -> AuthorResult<Vec<f32>> {
    guidance.validate()?;
    match guidance {
        Guidance::None => Ok(cond.to_vec()),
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
            if step_index < zero_init_steps {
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
            if momentum != 0.0 {
                if let Some(st) = apg_state {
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

/// Host FP32 2nd-order Heun step applying `guidance` to **BOTH** slopes (Euler at `sigma_next <= 0`).
pub fn step_heun_f32<F>(
    latent: &mut [f32],
    step: StepInfo,
    guidance: Guidance,
    mut apg_state: Option<&mut ApgState>,
    mut eval: F,
) -> AuthorResult<()>
where
    F: FnMut(&[f32], f32, StepBranch) -> AuthorResult<Vec<f32>>,
{
    guidance.validate()?;
    let mut eval_g = |x: &[f32], sigma: f32| -> AuthorResult<Vec<f32>> {
        if !guidance.requires_uncond() {
            return eval(x, sigma, StepBranch::Single);
        }
        let cond = eval(x, sigma, StepBranch::Cond)?;
        if guidance.is_zero_init_step(step.index) {
            return apply_guidance_f32(guidance, &cond, None, step.index, None);
        }
        let uncond = eval(x, sigma, StepBranch::Uncond)?;
        apply_guidance_f32(
            guidance,
            &cond,
            Some(&uncond),
            step.index,
            apg_state.as_deref_mut(),
        )
    };
    let v0 = eval_g(latent, step.sigma)?;
    check_len(latent, &v0, "step_heun_f32")?;
    if step.sigma_next <= 0.0 {
        return step_euler_f32(latent, &v0, step.dt);
    }
    let x_pred: Vec<f32> = latent
        .iter()
        .zip(&v0)
        .map(|(&x, &v)| x + step.dt * v)
        .collect();
    let v1 = eval_g(&x_pred, step.sigma_next)?;
    check_len(latent, &v1, "step_heun_f32")?;
    for ((x, &a), &b) in latent.iter_mut().zip(&v0).zip(&v1) {
        *x += 0.5_f32 * step.dt * (a + b);
    }
    Ok(())
}

/// Host FP32 DPM-Solver++(2M) step sharing exact coefficients with [`Sampler::dpm_2m_step_op`].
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

/// Host FP32 UniPC-bh2 step sharing exact coefficients with [`Sampler::unipc_step_op`].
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
    ));
    Ok(())
}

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

fn weighted_sum_op<'g>(ops: &Ops<'g>, terms: &[(Value<'g>, f32)]) -> AuthorResult<Value<'g>> {
    let (mut acc, mut fallback) = (None, None);
    for &(val, w) in terms {
        fallback = fallback.or(Some(val));
        if w == 0.0 {
            continue;
        }
        let term = if w.to_bits() == 1.0_f32.to_bits() {
            val
        } else {
            ops.scale(val, w)?
        };
        acc = Some(match acc {
            None => term,
            Some(p) => ops.add(p, term)?,
        });
    }
    match (acc, fallback) {
        (Some(v), _) => Ok(v),
        (None, Some(v)) => ops.scale(v, 0.0),
        _ => Err(err_op("weighted_sum_op", "empty")),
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
        let hpk1 = hp1 / hh - 1.0;
        let b0 = hpk1 / hp1;
        match rk {
            None => (hp1, [0.5, 0.0]),
            Some(r) if !r.is_finite() || (1.0 - r).abs() < 1e-12 => (hp1, [0.0, b0]),
            Some(r) => {
                let b1 = ((hpk1 / hh - 0.5) * 2.0) / hp1;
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
) -> Vec<f32> {
    let n = outputs.len();
    let prev = (order >= 2 && n >= 2).then(|| (outputs[n - 2].as_slice(), sigmas[n - 2]));
    let (xs, m0c, pc, cc) = unipc_coeffs(
        sigma_t,
        sigmas[n - 1],
        prev.map(|(_, s)| s),
        order,
        corr.is_some(),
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

fn unipc_update_op<'g>(
    ops: &Ops<'g>,
    outputs: &[(Value<'g>, f32)],
    sigma_t: f64,
    x: Value<'g>,
    order: usize,
    corr: Option<Value<'g>>,
) -> AuthorResult<Value<'g>> {
    let n = outputs.len();
    let (m0, s0) = outputs[n - 1];
    let prev = (order >= 2 && n >= 2).then(|| outputs[n - 2]);
    let (xs, m0c, pc, cc) = unipc_coeffs(
        sigma_t,
        f64::from(s0),
        prev.map(|(_, s)| f64::from(s)),
        order,
        corr.is_some(),
    );
    let mut terms = vec![(x, xs), (m0, m0c)];
    if let Some((p, _)) = prev {
        terms.push((p, pc));
    }
    if let Some(c) = corr {
        terms.push((c, cc));
    }
    weighted_sum_op(ops, &terms)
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

    #[test]
    fn heun_dual_slope_cfg_and_on_device_op_parity() {
        let sampler = Sampler::from_sigmas(SamplerKind::FlowHeun, vec![1.0, 0.75, 0.0])
            .unwrap()
            .with_guidance(Guidance::Cfg { scale: 2.0 })
            .unwrap();
        let (mut latent, mut branches) = (vec![5.0_f32], Vec::new());
        let intervals: Vec<StepInfo> = sampler
            .steps()
            .into_iter()
            .filter(|s| s.branch == StepBranch::Cond)
            .collect();
        for &step in &intervals {
            step_heun_f32(&mut latent, step, sampler.guidance, None, |x, _, br| {
                branches.push(br);
                Ok(vec![
                    x[0] + if br == StepBranch::Uncond { -1.0 } else { 1.0 },
                ])
            })
            .unwrap();
        }
        assert_eq!((latent, branches.len()), (vec![-1.4375], 6));

        let (step0, desc) = (intervals[0], TensorDesc::contiguous([1], DType::F32));
        let graph = Ops::record(
            &[("x", desc.clone()), ("one", desc.clone()), ("neg", desc)],
            &MemoryWeightResolver::new(),
            |ops, ins| {
                let v0 = sampler.apply_guidance_op(
                    ops,
                    ops.add(ins[0], ins[1])?,
                    Some(ops.add(ins[0], ins[2])?),
                    step0,
                )?;
                let xp = sampler.step_op(ops, ins[0], v0, step0)?;
                let v1 = sampler.apply_guidance_op(
                    ops,
                    ops.add(xp, ins[1])?,
                    Some(ops.add(xp, ins[2])?),
                    step0,
                )?;
                sampler.heun_correct_op(ops, ins[0], v0, v1, step0)
            },
        )
        .unwrap();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let budget = HardwareBudget {
            usable_vram_bytes: 16 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
        let f = |v: f32| encode_f32_slice(&[v], DType::F32).unwrap();
        let ins = BTreeMap::from([
            (graph.inputs[0], f(5.0)),
            (graph.inputs[1], f(1.0)),
            (graph.inputs[2], f(-1.0)),
        ]);
        let (exec, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &ins).unwrap();
        assert_eq!(
            decode_f32_slice(&exec.outputs[&graph.outputs[0]], DType::F32).unwrap(),
            vec![3.25]
        );
    }

    #[test]
    fn cfg_zero_star_projection_and_apg_orthogonality() {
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
        assert!(
            cond.iter()
                .zip(&uncond)
                .map(|(&c, &u)| (c - s_star * u) * u)
                .sum::<f32>()
                .abs()
                < 1e-5
        );
        let guided = apply_guidance_f32(cfg0, &cond, Some(&uncond), 1, None).unwrap();
        let guided_5x = apply_guidance_f32(cfg0, &cond, Some(&[30.0, 0.0, 0.0]), 1, None).unwrap();
        assert!((guided[0] - 3.0).abs() < 1e-5 && (guided[1] - 16.0).abs() < 1e-5);
        assert!(
            guided
                .iter()
                .zip(&guided_5x)
                .all(|(&a, &b)| (a - b).abs() < 1e-5)
        );

        let apg = Guidance::Apg {
            scale: 5.0,
            momentum: 0.0,
            norm_threshold: 2.0,
        };
        let par = apply_guidance_f32(apg, &cond, Some(&[1.5_f32, 2.0, 0.0]), 1, None).unwrap();
        assert!(par.iter().zip(&cond).all(|(&o, &c)| (o - c).abs() < 1e-5));
        let orth = apply_guidance_f32(apg, &cond, Some(&[3.0_f32, 4.0, -10.0]), 1, None).unwrap();
        assert!((orth[0] - 3.0).abs() < 1e-5 && (orth[2] - 8.0).abs() < 1e-5);
    }
}
