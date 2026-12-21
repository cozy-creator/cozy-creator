//! Flow-matching samplers for Kandinsky 6.0 (`cr-428`):
//! - [`FlowMatchEulerSampler`]: Base SFT 50-step shifted Euler with Classifier-Free Guidance
//!   (`shift = 5.0`).
//! - [`PiflowSampler`] + [`DxPolicy`]: Distilled 10-step π-Flow (`n_grid = 10`, `CFG = 1.0`,
//!   `shift = 5.0`, `final_step_size_scale = 0.5`, `num_policy_substeps = 128`, `eps = 1e-6`),
//!   exact port of `kandinsky/core/algo/piflow_math.py` and `piflow_sampler.py`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};

use crate::{Kandinsky6Error, Result};

/// Flow-matching time shift: `shift * t / (1 + (shift - 1) * t)`.
#[inline]
pub fn shift_timestep(t: f64, shift: f64) -> f64 {
    strassen::diffusion::rational_time_shift(shift, t)
}

/// Inverse of [`shift_timestep`]: `sigma / (shift + (1 - shift) * sigma)`.
#[inline]
pub fn unwarp_timestep(sigma: f64, shift: f64) -> f64 {
    sigma / (shift + (1.0 - shift) * sigma)
}

/// Base SFT shifted Flow-Matching Euler sampler (50 steps, `shift = 5.0`, CFG `5.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlowMatchEulerSampler {
    pub shift: f64,
    pub num_train_timesteps: f64,
}

impl Default for FlowMatchEulerSampler {
    fn default() -> Self {
        Self::default_kandinsky6()
    }
}

impl FlowMatchEulerSampler {
    pub const fn default_kandinsky6() -> Self {
        Self {
            shift: 5.0,
            num_train_timesteps: 1000.0,
        }
    }

    /// Generate `steps + 1` shifted sigmas descending from `1.0` to `0.0`.
    pub fn sigmas(&self, steps: usize) -> Vec<f64> {
        strassen::diffusion::FlowMatch {
            grid: strassen::diffusion::FlowMatchGrid::Inclusive,
            shift: strassen::diffusion::FlowMatchShiftKind::Rational(self.shift),
            terminal: None,
            append_zero: false,
            precision: strassen::diffusion::FlowMatchPrecision::F64,
        }
        .sigmas(steps, 0)
    }

    /// DiT conditioning timestep (`sigma * num_train_timesteps`).
    #[inline]
    pub fn timestep_from_sigma(&self, sigma: f64) -> f32 {
        (sigma * self.num_train_timesteps) as f32
    }

    /// Compile-time-safe named-field Classifier-Free Guidance blend:
    /// `uncond + scale * (cond - uncond)` via [`strassen::diffusion::cfg_blend_slice_f32`].
    pub fn cfg_blend_named(args: CfgArgs<'_, [f32]>) -> Result<Vec<f32>> {
        if args.cond.len() != args.uncond.len() {
            return Err(Kandinsky6Error::Sampler(format!(
                "CFG velocity length mismatch: cond={}, uncond={}",
                args.cond.len(),
                args.uncond.len()
            )));
        }
        let mut out = vec![0.0_f32; args.cond.len()];
        cfg_blend_slice_f32(args, &mut out)?;
        Ok(out)
    }

    /// Classifier-free guidance blend: `v_uncond + guidance * (v_cond - v_uncond)`.
    ///
    /// Delegates directly to [`Self::cfg_blend_named`] with explicit named [`CfgArgs`] so
    /// conditional and unconditional predictions can never be silently swapped.
    pub fn cfg_blend(v_cond: &[f32], v_uncond: &[f32], guidance_scale: f32) -> Result<Vec<f32>> {
        Self::cfg_blend_named(CfgArgs {
            cond: v_cond,
            uncond: v_uncond,
            scale: guidance_scale,
        })
    }

    /// One Flow-Matching Euler step in-place: `x <- x + (sigma_next - sigma_cur) * v`.
    pub fn step_in_place(
        x: &mut [f32],
        velocity: &[f32],
        sigma_cur: f64,
        sigma_next: f64,
    ) -> Result<()> {
        if x.len() != velocity.len() {
            return Err(Kandinsky6Error::Sampler(format!(
                "Euler step length mismatch: x={}, v={}",
                x.len(),
                velocity.len()
            )));
        }
        let dt = (sigma_next - sigma_cur) as f32;
        for (xi, &vi) in x.iter_mut().zip(velocity.iter()) {
            *xi += dt * vi;
        }
        Ok(())
    }
}

/// One segment descriptor emitted by [`PiflowSampler::segments`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiflowSegment {
    pub step_idx: usize,
    pub tau_src: f64,
    pub tau_dst: f64,
    pub segment_size: f64,
    pub sigma_src: f64,
    pub dit_timestep: f32,
}

/// Network-free DX policy over one π-Flow segment (`mode = "grid"`), exact port of
/// `kandinsky/core/algo/piflow_math.py::DXPolicy`.
#[derive(Debug, Clone)]
pub struct DxPolicy {
    /// Predicted clean targets `x_0` for each grid point, laid out as `[n_grid][elem_len]`.
    pub x0_grid: Vec<f32>,
    pub n_grid: usize,
    pub elem_len: usize,
    pub raw_t_src: f64,
    pub raw_t_dst: f64,
    pub segment_size: f64,
    pub shift: f64,
    pub eps: f64,
}

impl DxPolicy {
    /// Construct a `DxPolicy` from grid velocity prediction `u_grid` (`[n_grid, elem_len]` flat),
    /// current state `x_t_src` (`[elem_len]`), shifted `sigma_t_src`, and `segment_size`.
    pub fn from_grid_velocity(
        u_grid: &[f32],
        n_grid: usize,
        x_t_src: &[f32],
        sigma_t_src: f64,
        segment_size: f64,
        shift: f64,
        eps: f64,
    ) -> Result<Self> {
        let elem_len = x_t_src.len();
        if n_grid == 0 || u_grid.len() != n_grid * elem_len {
            return Err(Kandinsky6Error::Sampler(format!(
                "DxPolicy u_grid length ({}) != n_grid ({n_grid}) * elem_len ({elem_len})",
                u_grid.len()
            )));
        }
        let raw_t_src = unwarp_timestep(sigma_t_src, shift);
        let raw_t_dst = (raw_t_src - segment_size).max(0.0);
        let eff_seg = (raw_t_src - raw_t_dst).max(eps);

        // x_0[g, i] = x_t_src[i] - sigma_t_src * u_grid[g, i]
        let s = sigma_t_src as f32;
        let mut x0_grid = vec![0.0f32; n_grid * elem_len];
        for g in 0..n_grid {
            let u_slice = &u_grid[g * elem_len..(g + 1) * elem_len];
            let x0_slice = &mut x0_grid[g * elem_len..(g + 1) * elem_len];
            for i in 0..elem_len {
                x0_slice[i] = x_t_src[i] - s * u_slice[i];
            }
        }

        Ok(Self {
            x0_grid,
            n_grid,
            elem_len,
            raw_t_src,
            raw_t_dst,
            segment_size: eff_seg,
            shift,
            eps,
        })
    }

    /// Evaluate policy velocity `pi(x_t, sigma_t) = (x_t - x_0(raw_t)) / max(sigma_t, eps)` into `out_vel`.
    pub fn velocity_into(&self, x_t: &[f32], sigma_t: f64, out_vel: &mut [f32]) -> Result<()> {
        if x_t.len() != self.elem_len || out_vel.len() != self.elem_len {
            return Err(Kandinsky6Error::Sampler(format!(
                "DxPolicy velocity buffer mismatch: expected {}, got x={} out={}",
                self.elem_len,
                x_t.len(),
                out_vel.len()
            )));
        }
        let raw_t = unwarp_timestep(sigma_t, self.shift);
        let denom = sigma_t.max(self.eps) as f32;
        let inv_denom = 1.0f32 / denom;

        if self.n_grid < 2 {
            for i in 0..self.elem_len {
                out_vel[i] = (x_t[i] - self.x0_grid[i]) * inv_denom;
            }
            return Ok(());
        }

        let norm_t = ((raw_t - self.raw_t_dst) / self.segment_size).clamp(0.0, 1.0);
        let scaled = norm_t * ((self.n_grid - 1) as f64);
        let t0 = (scaled.floor() as usize).min(self.n_grid - 2);
        let t1 = t0 + 1;
        let w1 = (scaled - (t0 as f64)) as f32;
        let w0 = ((t1 as f64) - scaled) as f32;

        let g0 = &self.x0_grid[t0 * self.elem_len..(t0 + 1) * self.elem_len];
        let g1 = &self.x0_grid[t1 * self.elem_len..(t1 + 1) * self.elem_len];
        for i in 0..self.elem_len {
            let x0 = w0 * g0[i] + w1 * g1[i];
            out_vel[i] = (x_t[i] - x0) * inv_denom;
        }
        Ok(())
    }

    /// Integrate `policy.pi` from `raw_t_start` to `raw_t_end` over `total_substeps` Euler substeps,
    /// matching `policy_rollout_fm` in `piflow_math.py`.
    pub fn rollout_in_place(
        &self,
        x_t: &mut [f32],
        sigma_t_start: f64,
        raw_t_start: f64,
        raw_t_end: f64,
        total_substeps: usize,
    ) -> Result<f64> {
        let delta_raw_t = raw_t_start - raw_t_end;
        let num_substeps =
            ((delta_raw_t * (total_substeps as f64)).round() as isize).max(1) as usize;
        let substep_size = delta_raw_t / (num_substeps as f64);

        let mut raw_t = raw_t_start;
        let mut sigma_t = sigma_t_start;
        let mut vel = vec![0.0f32; self.elem_len];

        for _ in 0..num_substeps {
            self.velocity_into(x_t, sigma_t, &mut vel)?;
            let raw_t_next = (raw_t - substep_size).max(0.0);
            let sigma_t_next = shift_timestep(raw_t_next, self.shift);
            let ds = (sigma_t_next - sigma_t) as f32;
            for (xi, &vi) in x_t.iter_mut().zip(vel.iter()) {
                *xi += ds * vi;
            }
            raw_t = raw_t_next;
            sigma_t = sigma_t_next;
        }

        Ok(sigma_t)
    }
}

/// Distilled π-Flow sampler (`n_grid = 10`, `shift = 5.0`, `final_step_size_scale = 0.5`,
/// `num_policy_substeps = 128`, `eps = 1e-6`, CFG-free).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PiflowSampler {
    pub shift: f64,
    pub final_step_size_scale: f64,
    pub num_policy_substeps: usize,
    pub eps: f64,
    pub num_train_timesteps: f64,
}

impl Default for PiflowSampler {
    fn default() -> Self {
        Self::default_kandinsky6()
    }
}

impl PiflowSampler {
    pub const fn default_kandinsky6() -> Self {
        Self {
            shift: 5.0,
            final_step_size_scale: 0.5,
            num_policy_substeps: 128,
            eps: 1e-6,
            num_train_timesteps: 1000.0,
        }
    }

    /// Compute the exact sequence of `num_steps` π-Flow segments from `tau = 1.0` to `eps`.
    pub fn segments(&self, num_steps: usize) -> Result<Vec<PiflowSegment>> {
        if num_steps == 0 {
            return Err(Kandinsky6Error::Sampler(
                "PiflowSampler requires num_steps >= 1".into(),
            ));
        }
        let final_scale = self.final_step_size_scale.max(self.eps);
        let one_minus_final = 1.0 - final_scale;
        let base_segment_size = 1.0 / ((num_steps as f64) - one_minus_final);

        let mut tau_src = 1.0f64;
        let mut out = Vec::with_capacity(num_steps);
        for step_idx in 0..num_steps {
            let is_final = step_idx + 1 == num_steps;
            let segment_size = base_segment_size * if is_final { final_scale } else { 1.0 };
            let tau_dst = (tau_src - segment_size).max(self.eps);
            let sigma_src = shift_timestep(tau_src, self.shift);
            out.push(PiflowSegment {
                step_idx,
                tau_src,
                tau_dst,
                segment_size,
                sigma_src,
                dit_timestep: (sigma_src * self.num_train_timesteps) as f32,
            });
            tau_src = tau_dst;
        }
        Ok(out)
    }

    /// Return the `num_steps + 1` boundary sigmas for logging/schedule introspection.
    pub fn sigmas(&self, num_steps: usize) -> Vec<f64> {
        let segs = self.segments(num_steps.max(1)).unwrap_or_default();
        let mut s: Vec<f64> = segs.iter().map(|seg| seg.sigma_src).collect();
        s.push(0.0);
        s
    }

    /// Execute one π-Flow segment rollout on `x_t` given DiT grid velocity `u_grid` (`[n_grid, elem_len]`).
    pub fn step_segment(
        &self,
        x_t: &mut [f32],
        u_grid: &[f32],
        n_grid: usize,
        seg: &PiflowSegment,
    ) -> Result<f64> {
        let policy = DxPolicy::from_grid_velocity(
            u_grid,
            n_grid,
            x_t,
            seg.sigma_src,
            seg.segment_size,
            self.shift,
            self.eps,
        )?;
        policy.rollout_in_place(
            x_t,
            seg.sigma_src,
            seg.tau_src,
            seg.tau_dst,
            self.num_policy_substeps,
        )
    }
}
