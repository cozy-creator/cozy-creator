//! Model-agnostic multi-stream coupled latent sampling (`cr-475`).
//!
//! Generalizes [`Sampler`] / [`crate::author::Request::sample`] to `M >= 1` simultaneous coupled
//! latent streams (for example joint video + audio flow-matching models with independent per-stream
//! Euler schedules and optional clean/frozen auxiliary streams), keeping all state updates,
//! regime-keyed graph caching, VRAM-aware tensor-table streaming, progress reporting, and
//! `StepYieldGate` boundaries strictly on device.
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::noise::NoiseStream;
use crate::author::ops::Ops;
use crate::author::sampler::{Grid, PredictionKind, Sampler, SamplerKind};
use crate::exec::graph::DType;

/// Maximum simultaneous latent streams supported by [`MultiStreamSampler`] (backed by a 64-bit
/// host activity mask).
pub const MAX_MULTI_STREAM_COUNT: usize = 64;

fn err_op(op: &str, detail: impl Into<String>) -> AuthorError {
    AuthorError::InvalidOp {
        op: op.into(),
        detail: detail.into(),
    }
}

/// Per-stream Euler step-size schedule for [`MultiStreamSampler`].
///
/// Each entry `dts[k]` is applied strictly in FP32 as `x_next = x + dt * velocity`. A `0.0` entry
/// marks the stream frozen on step `k` (`Step::stream_active(stream_idx) == false`), allowing the
/// predictor to skip that stream's output projection and return `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamUpdateSchedule {
    dts: Vec<f32>,
}

impl StreamUpdateSchedule {
    /// Construct a validated per-stream schedule from explicit finite `dt` scalars (`len >= 1`).
    pub fn from_dts(dts: Vec<f32>) -> AuthorResult<Self> {
        if dts.is_empty() {
            return Err(err_op(
                "StreamUpdateSchedule::from_dts",
                "dt schedule cannot be empty",
            ));
        }
        if let Some((idx, &v)) = dts.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(err_op(
                "StreamUpdateSchedule::from_dts",
                format!("non-finite dt {v} at step {idx}"),
            ));
        }
        Ok(Self { dts })
    }

    /// Construct exact data-ward rectified-flow Euler `dt` scalars:
    /// `(1 - sigma_{k+1} / sigma_k) * (1 - t_k)`, returning `0.0` cleanly whenever `sigma_k <= 0.0`
    /// (clean/fixed auxiliary stream).
    pub fn from_dataward_euler(sigmas: &[f32], timesteps: &[f32]) -> AuthorResult<Self> {
        if timesteps.is_empty() || sigmas.len() != timesteps.len() + 1 {
            return Err(err_op(
                "StreamUpdateSchedule::from_dataward_euler",
                format!(
                    "expected sigmas.len() == timesteps.len() + 1 >= 2, got sigmas={} timesteps={}",
                    sigmas.len(),
                    timesteps.len()
                ),
            ));
        }
        let mut dts = Vec::with_capacity(timesteps.len());
        for (i, &t) in timesteps.iter().enumerate() {
            let s = sigmas[i];
            let s_next = sigmas[i + 1];
            if !s.is_finite() || !s_next.is_finite() || !t.is_finite() {
                return Err(err_op(
                    "StreamUpdateSchedule::from_dataward_euler",
                    format!("non-finite schedule value at step {i}: sigma={s}, sigma_next={s_next}, t={t}"),
                ));
            }
            let dt = if s <= 0.0 {
                0.0_f32
            } else {
                (1.0_f32 - s_next / s) * (1.0_f32 - t)
            };
            dts.push(dt);
        }
        Self::from_dts(dts)
    }

    /// Construct a frozen (all-zero `dt`) schedule of `num_steps` steps.
    pub fn frozen(num_steps: usize) -> AuthorResult<Self> {
        Self::from_dts(vec![0.0_f32; num_steps])
    }

    #[inline]
    pub fn num_steps(&self) -> usize {
        self.dts.len()
    }

    #[inline]
    pub fn dts(&self) -> &[f32] {
        &self.dts
    }

    #[inline]
    pub fn dt_at(&self, step_index: usize) -> AuthorResult<f32> {
        self.dts.get(step_index).copied().ok_or_else(|| {
            err_op(
                "StreamUpdateSchedule::dt_at",
                format!(
                    "step index {step_index} out of bounds for len {}",
                    self.dts.len()
                ),
            )
        })
    }

    #[inline]
    pub fn is_active_at(&self, step_index: usize) -> bool {
        self.dts.get(step_index).copied().unwrap_or(0.0) != 0.0
    }
}

/// Coupled multi-stream denoising sampler pairing a base [`Sampler`] (step metadata, scalar &
/// tensor tables, structural regimes, progress window, and optional noise stream) with one
/// [`StreamUpdateSchedule`] per latent stream.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStreamSampler {
    base: Sampler,
    streams: Vec<StreamUpdateSchedule>,
}

impl MultiStreamSampler {
    /// Construct a [`MultiStreamSampler`] from `1..=64` equal-length per-stream schedules,
    /// synthesizing a uniform `[0, 1]` base [`Sampler`] automatically.
    pub fn new(streams: Vec<StreamUpdateSchedule>) -> AuthorResult<Self> {
        let num_steps = validate_streams("MultiStreamSampler::new", &streams)?;
        let times: Vec<f32> = (0..=num_steps)
            .map(|i| (i as f32) / (num_steps as f32))
            .collect();
        let base = Sampler::new(
            SamplerKind::Euler,
            Grid::Times {
                t: times,
                increasing: true,
            },
            PredictionKind::Velocity,
        )?;
        Ok(Self { base, streams })
    }

    /// Construct a [`MultiStreamSampler`] backed by an explicit base [`Sampler`] whose step count
    /// matches every stream schedule.
    pub fn from_base(base: Sampler, streams: Vec<StreamUpdateSchedule>) -> AuthorResult<Self> {
        let num_steps = validate_streams("MultiStreamSampler::from_base", &streams)?;
        if base.num_steps() != num_steps {
            return Err(err_op(
                "MultiStreamSampler::from_base",
                format!(
                    "base sampler has {} steps, but stream schedules have {num_steps}",
                    base.num_steps()
                ),
            ));
        }
        Ok(Self { base, streams })
    }

    /// Attach a named per-step scalar table bound as data via [`crate::author::Step::table`].
    pub fn with_table(mut self, name: &'static str, rows: Vec<f32>) -> AuthorResult<Self> {
        self.base = self.base.with_table(name, rows)?;
        Ok(self)
    }

    /// Attach a named per-step tensor table bound as data via [`crate::author::Step::tensor`].
    pub fn with_tensor_table(
        mut self,
        name: &'static str,
        rows: Vec<HostTensor>,
    ) -> AuthorResult<Self> {
        self.base = self.base.with_tensor_table(name, rows)?;
        Ok(self)
    }

    /// Attach per-step structural regime IDs read via [`crate::author::Step::regime`] so steps
    /// sharing a regime (e.g. dense prefix vs sparse suffix) reuse one compiled graph.
    pub fn with_step_regimes(mut self, regimes: Vec<u32>) -> AuthorResult<Self> {
        self.base = self.base.with_step_regimes(regimes)?;
        Ok(self)
    }

    /// Configure global `(step_offset, total_steps)` for multi-phase runs so progress callbacks
    /// and cooperative `StepYieldGate` boundaries use global step coordinates across phases.
    pub fn with_step_window(
        mut self,
        step_offset: usize,
        total_steps: usize,
    ) -> AuthorResult<Self> {
        self.base = self.base.with_step_window(step_offset, total_steps)?;
        Ok(self)
    }

    /// Configure the progress stage label (`Some("denoising")`) or suppress progress emission
    /// (`None`, e.g. for distributed follower ranks or inner refinement passes).
    pub fn with_progress_stage(mut self, stage: Option<&'static str>) -> Self {
        self.base = self.base.with_progress_stage(stage);
        self
    }

    /// Attach a deterministic [`NoiseStream`] backing [`crate::author::Step::noise`].
    pub fn with_noise(mut self, stream: NoiseStream) -> Self {
        self.base = self.base.with_noise(stream);
        self
    }

    #[inline]
    pub fn base(&self) -> &Sampler {
        &self.base
    }

    #[inline]
    pub fn num_streams(&self) -> usize {
        self.streams.len()
    }

    #[inline]
    pub fn num_steps(&self) -> usize {
        self.base.num_steps()
    }

    #[inline]
    pub fn stream_schedules(&self) -> &[StreamUpdateSchedule] {
        &self.streams
    }

    /// Bitmask of streams whose `dt != 0.0` on `step_index`.
    #[inline]
    pub fn stream_active_mask(&self, step_index: usize) -> u64 {
        let mut mask = 0u64;
        for (i, s) in self.streams.iter().enumerate() {
            if s.is_active_at(step_index) {
                mask |= 1u64 << i;
            }
        }
        mask
    }
}

fn validate_streams(op: &str, streams: &[StreamUpdateSchedule]) -> AuthorResult<usize> {
    if streams.is_empty() {
        return Err(err_op(op, "multi-stream sampler requires at least 1 stream"));
    }
    if streams.len() > MAX_MULTI_STREAM_COUNT {
        return Err(err_op(
            op,
            format!(
                "multi-stream sampler supports at most {MAX_MULTI_STREAM_COUNT} streams, got {}",
                streams.len()
            ),
        ));
    }
    let num_steps = streams[0].num_steps();
    if num_steps == 0 {
        return Err(err_op(op, "stream schedules must have at least 1 step"));
    }
    for (idx, s) in streams.iter().enumerate().skip(1) {
        if s.num_steps() != num_steps {
            return Err(err_op(
                op,
                format!(
                    "stream {idx} has {} steps, expected {num_steps} to match stream 0",
                    s.num_steps()
                ),
            ));
        }
    }
    Ok(num_steps)
}

/// Apply one per-stream FP32 Euler velocity update `x + dt * v` inside an [`Ops<'g>`] recording,
/// preserving `x`'s dtype and returning `x` untouched when `pred` is `None`.
pub(crate) fn apply_stream_euler_update_op<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    pred: Option<Value<'g>>,
    dt: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let Some(v) = pred else {
        return Ok(x);
    };
    let x_desc = ops.desc(x)?;
    let v_desc = ops.desc(v)?;
    if x_desc.shape != v_desc.shape {
        return Err(AuthorError::InvalidShape {
            op: "Request::sample_streams".into(),
            detail: format!(
                "stream velocity shape {:?} != latent state shape {:?}",
                v_desc.shape, x_desc.shape
            ),
        });
    }
    let orig_dt = x_desc.dtype;
    let x_f32 = if orig_dt == DType::F32 {
        x
    } else {
        ops.cast(x, DType::F32)?
    };
    let v_f32 = if v_desc.dtype == DType::F32 {
        v
    } else {
        ops.cast(v, DType::F32)?
    };
    let next_f32 = ops.add(x_f32, ops.scale_by(v_f32, dt)?)?;
    if orig_dt == DType::F32 {
        Ok(next_f32)
    } else {
        ops.cast(next_f32, orig_dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataward_euler_and_frozen_schedules_match_exact_f32_formula() {
        let v_sigs = [1.0_f32, 0.92, 0.75, 0.0];
        let v_ts: Vec<f32> = v_sigs[..3].iter().map(|&s| 1.0 - s).collect();
        let a_sigs = [1.0_f32, 0.75, 0.4, 0.0];
        let a_ts: Vec<f32> = a_sigs[..3].iter().map(|&s| 1.0 - s).collect();

        let v_sched = StreamUpdateSchedule::from_dataward_euler(&v_sigs, &v_ts).unwrap();
        let a_sched = StreamUpdateSchedule::from_dataward_euler(&a_sigs, &a_ts).unwrap();
        for i in 0..3 {
            let exp_v = (1.0_f32 - v_sigs[i + 1] / v_sigs[i]) * (1.0_f32 - v_ts[i]);
            let exp_a = (1.0_f32 - a_sigs[i + 1] / a_sigs[i]) * (1.0_f32 - a_ts[i]);
            assert_eq!(v_sched.dt_at(i).unwrap().to_bits(), exp_v.to_bits());
            assert_eq!(a_sched.dt_at(i).unwrap().to_bits(), exp_a.to_bits());
            assert_ne!(v_sched.dt_at(i).unwrap(), a_sched.dt_at(i).unwrap());
        }

        let frozen = StreamUpdateSchedule::frozen(3).unwrap();
        let ms = MultiStreamSampler::new(vec![v_sched, frozen])
            .unwrap()
            .with_step_regimes(vec![0, 0, 1])
            .unwrap()
            .with_step_window(4, 8)
            .unwrap()
            .with_progress_stage(Some("denoising"));

        assert_eq!(ms.num_streams(), 2);
        assert_eq!(ms.num_steps(), 3);
        assert_eq!(ms.stream_active_mask(0), 0b01);
        assert_eq!(ms.stream_active_mask(2), 0b01);
        assert_eq!(ms.base().step_regime_at(0), 0);
        assert_eq!(ms.base().step_regime_at(2), 1);
        assert_eq!(ms.base().global_step_index(1), 5);
        assert_eq!(ms.base().global_total_steps(), 8);
        assert_eq!(ms.base().progress_stage(), Some("denoising"));

        // Mismatched stream lengths and invalid step windows fail loudly.
        assert!(
            MultiStreamSampler::new(vec![
                StreamUpdateSchedule::from_dts(vec![0.5, 0.5]).unwrap(),
                StreamUpdateSchedule::from_dts(vec![0.5]).unwrap(),
            ])
            .is_err()
        );
        assert!(
            MultiStreamSampler::new(vec![StreamUpdateSchedule::from_dts(vec![0.5, 0.5]).unwrap()])
                .unwrap()
                .with_step_window(3, 4)
                .is_err()
        );
    }
}
