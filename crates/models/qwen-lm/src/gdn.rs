//! Gated DeltaNet linear attention + depthwise causal Conv1d on Strassen (`cr-401`, `cr-417`).
//!
//! Implements both:
//! - Chunked prefill (`GatedDeltaNetLayer::forward_prefill_chunked`) for Qwen3.5 / Qwen3.5-MoE /
//!   Qwen4Exp text-encoder and prompt prefill, mathematically equivalent to the exact recurrence.
//! - Single-token exact rank-1 recurrence (`gdn_step_single_token`) and causal depthwise Conv1d
//!   step (`causal_conv1d_step`) shared by the `cr-417` deferred-commit replay state machine so
//!   replayed and undrafted decode states match bit-for-bit.

#![forbid(unsafe_code)]

use crate::model::linear_forward_match_weight_dtype;
use strassen::ctx::StepCtx;
use strassen::nn::{Linear, copy_into, to_dtype};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{WeightLoader, WeightTensor};
use strassen::{Error, Result};

/// Gated DeltaNet layer hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnSpec {
    pub hidden_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_size: usize,
    pub rms_norm_eps: f32,
    /// `true` for Qwen4Exp (`RMSNorm(o) * sigmoid(z)`, `qwen4exp.cpp:723-733`),
    /// `false` for Qwen3.5/3.6 (`RMSNorm(o) * silu(z)`).
    pub use_sigmoid_output_gate: bool,
}

impl GdnSpec {
    #[inline]
    pub const fn key_dim(&self) -> usize {
        self.num_k_heads * self.key_head_dim
    }

    #[inline]
    pub const fn value_dim(&self) -> usize {
        self.num_v_heads * self.value_head_dim
    }

    #[inline]
    pub const fn qkv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    #[inline]
    pub const fn state_len(&self) -> usize {
        self.num_v_heads * self.key_head_dim * self.value_head_dim
    }

    #[inline]
    pub const fn conv_history_width(&self) -> usize {
        self.conv_kernel_size.saturating_sub(1)
    }
}

/// Weights for one Qwen3.5 / Qwen4 Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetLayer {
    pub spec: GdnSpec,
    /// Fused `q, k, v` projection `[hidden_size -> 2*key_dim + value_dim]`.
    pub qkv_proj: Linear,
    /// Output gate projection `[hidden_size -> value_dim]`.
    pub z_proj: Linear,
    /// Decay logit projection `[hidden_size -> num_v_heads]`.
    pub a_proj: Linear,
    /// Update gate beta logit projection `[hidden_size -> num_v_heads]`.
    pub b_proj: Linear,
    /// Depthwise causal Conv1d kernel `[qkv_dim, conv_kernel_size]`.
    pub conv1d_weight: WeightTensor,
    /// Log-decay parameter `A_log` `[num_v_heads]`.
    pub a_log: WeightTensor,
    /// Time-step bias `dt_bias` `[num_v_heads]`.
    pub dt_bias: WeightTensor,
    /// Per-head gated RMSNorm weight `[value_head_dim]`.
    pub norm_weight: WeightTensor,
    /// Output projection `[value_dim -> hidden_size]`.
    pub out_proj: Linear,
}

/// Post-prologue per-token GDN inputs saved for `cr-417` deferred-commit replay.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingGdnToken {
    /// Post-conv/L2-norm keys `[num_k_heads * key_head_dim]`.
    pub k: Vec<f32>,
    /// Post-conv values `[num_v_heads * value_head_dim]`.
    pub v: Vec<f32>,
    /// Log-space decay `g <= 0` per value head `[num_v_heads]`.
    pub g: Vec<f32>,
    /// Update gate `beta in (0, 1)` per value head `[num_v_heads]`.
    pub beta: Vec<f32>,
}

impl GatedDeltaNetLayer {
    /// Declaratively load Gated DeltaNet weights from a Strassen [`WeightLoader`].
    pub fn load(spec: GdnSpec, g: &WeightLoader) -> Result<Self> {
        let d = spec.hidden_size;
        let qkv_dim = spec.qkv_dim();
        let val_dim = spec.value_dim();
        let hv = spec.num_v_heads;
        let dv = spec.value_head_dim;
        let k_conv = spec.conv_kernel_size;

        Ok(Self {
            spec,
            qkv_proj: g.linear("in_proj_qkv", d, qkv_dim)?,
            z_proj: g.linear("in_proj_z", d, val_dim)?,
            a_proj: g.linear_no_quant("in_proj_a", d, hv)?,
            b_proj: g.linear_no_quant("in_proj_b", d, hv)?,
            conv1d_weight: g.tensor("conv1d.weight", [qkv_dim, k_conv])?,
            a_log: g.tensor("A_log", [hv])?,
            dt_bias: g.tensor("dt_bias", [hv])?,
            norm_weight: g.tensor("norm.weight", [dv])?,
            out_proj: g.linear("out_proj", val_dim, d)?,
        })
    }

    /// Execute stateless chunked Gated DeltaNet prefill on `[1, seq, hidden_size]`.
    ///
    /// Chunk boundaries split the sequence into contiguous blocks of `chunk_size` tokens while
    /// carrying the recurrent `[H_v, d_k, d_v]` state matrix and depthwise causal Conv1d halo
    /// exactly across chunks.
    pub fn forward_prefill_chunked(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        chunk_size: usize,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if x.ndim() != 3 || x.dim(0)? != 1 {
            return Err(Error::Config(format!(
                "GatedDeltaNetLayer::forward_prefill_chunked expects [1, S, D], got {:?}",
                x.shape()
            )));
        }
        let seq_len = x.dim(1)?;
        let hidden = x.dim(2)?;
        if hidden != self.spec.hidden_size {
            return Err(Error::Config(format!(
                "GatedDeltaNetLayer hidden mismatch: got {hidden}, expected {}",
                self.spec.hidden_size
            )));
        }
        let chunk_sz = chunk_size.max(1);
        let qkv_dim = self.spec.qkv_dim();
        let val_dim = self.spec.value_dim();
        let hk = self.spec.num_k_heads;
        let hv = self.spec.num_v_heads;
        let dk = self.spec.key_head_dim;
        let dv = self.spec.value_head_dim;
        let k_conv = self.spec.conv_kernel_size;
        let key_dim = self.spec.key_dim();
        let eps = self.spec.rms_norm_eps;

        let out_dtype = x.dtype();
        let x_2d = x.view([seq_len, hidden])?;

        let (qkv_host, z_host, a_host, b_host, conv_w, a_log_w, dt_bias_w, norm_w) =
            ctx.scope(|s| {
                let qkv_t = linear_forward_match_weight_dtype(s, &self.qkv_proj, &x_2d)?;
                let z_t = linear_forward_match_weight_dtype(s, &self.z_proj, &x_2d)?;
                let a_t = linear_forward_match_weight_dtype(s, &self.a_proj, &x_2d)?;
                let b_t = linear_forward_match_weight_dtype(s, &self.b_proj, &x_2d)?;
                Ok((
                    s.to_host_f32(&qkv_t)?,
                    s.to_host_f32(&z_t)?,
                    s.to_host_f32(&a_t)?,
                    s.to_host_f32(&b_t)?,
                    s.to_host_f32(self.conv1d_weight.as_tensor())?,
                    s.to_host_f32(self.a_log.as_tensor())?,
                    s.to_host_f32(self.dt_bias.as_tensor())?,
                    s.to_host_f32(self.norm_weight.as_tensor())?,
                ))
            })?;

        let mut conv_state = vec![0.0_f32; qkv_dim * self.spec.conv_history_width()];
        let mut state_s = vec![0.0_f32; self.spec.state_len()];
        let mut raw_out = vec![0.0_f32; seq_len * val_dim];

        // Process in chunks of `chunk_sz` tokens (intra-chunk WY/delta projection + inter-chunk state carry).
        let mut chunk_start = 0usize;
        while chunk_start < seq_len {
            let chunk_end = (chunk_start + chunk_sz).min(seq_len);
            let c_len = chunk_end - chunk_start;

            // 1. Causal depthwise Conv1d + SiLU over this chunk using carried `conv_state`.
            let mut conv_chunk = vec![0.0_f32; c_len * qkv_dim];
            for local_t in 0..c_len {
                let t = chunk_start + local_t;
                let row = &qkv_host[t * qkv_dim..(t + 1) * qkv_dim];
                let conved = causal_conv1d_silu_step(
                    &mut conv_state,
                    &conv_w,
                    row,
                    qkv_dim,
                    k_conv,
                );
                conv_chunk[local_t * qkv_dim..(local_t + 1) * qkv_dim].copy_from_slice(&conved);
            }

            // 2. Normalize Q/K, compute per-head gates `(g, beta)`, and advance chunk state.
            let mut chunk_q = vec![0.0_f32; c_len * key_dim];
            let mut chunk_k = vec![0.0_f32; c_len * key_dim];
            let mut chunk_v = vec![0.0_f32; c_len * val_dim];
            let mut chunk_g = vec![0.0_f32; c_len * hv];
            let mut chunk_beta = vec![0.0_f32; c_len * hv];
            let q_scale = 1.0_f32 / (dk as f32).sqrt();

            for local_t in 0..c_len {
                let t = chunk_start + local_t;
                let base = &conv_chunk[local_t * qkv_dim..(local_t + 1) * qkv_dim];
                let q_src = &base[0..key_dim];
                let k_src = &base[key_dim..2 * key_dim];
                let v_src = &base[2 * key_dim..2 * key_dim + val_dim];

                for h in 0..hk {
                    let qh = &q_src[h * dk..(h + 1) * dk];
                    let kh = &k_src[h * dk..(h + 1) * dk];
                    let q_inv = l2_inv_norm(qh, 1e-6) * q_scale;
                    let k_inv = l2_inv_norm(kh, 1e-6);
                    let dst_q = &mut chunk_q[local_t * key_dim + h * dk..local_t * key_dim + (h + 1) * dk];
                    let dst_k = &mut chunk_k[local_t * key_dim + h * dk..local_t * key_dim + (h + 1) * dk];
                    for d_i in 0..dk {
                        dst_q[d_i] = qh[d_i] * q_inv;
                        dst_k[d_i] = kh[d_i] * k_inv;
                    }
                }
                chunk_v[local_t * val_dim..(local_t + 1) * val_dim].copy_from_slice(v_src);

                for h in 0..hv {
                    let a_val = a_host[t * hv + h];
                    let b_val = b_host[t * hv + h];
                    let beta = sigmoid_f32(b_val);
                    let decay_rate = a_log_w[h].clamp(-20.0, 20.0).exp();
                    let g = -decay_rate * softplus_f32(a_val + dt_bias_w[h]);
                    chunk_g[local_t * hv + h] = g;
                    chunk_beta[local_t * hv + h] = beta;
                }
            }

            // 3. Chunked Gated DeltaNet update + query readout.
            let chunk_out = gdn_chunk_forward(
                &mut state_s,
                &chunk_q,
                &chunk_k,
                &chunk_v,
                &chunk_g,
                &chunk_beta,
                c_len,
                hk,
                hv,
                dk,
                dv,
            );

            // 4. Per-head gated RMSNorm: `RMSNorm(o_h) * sigmoid(z_h)` (Qwen4Exp) or `silu(z_h)` (Qwen3.5).
            for local_t in 0..c_len {
                let t = chunk_start + local_t;
                for h in 0..hv {
                    let off = local_t * val_dim + h * dv;
                    let o_h = &chunk_out[off..off + dv];
                    let z_h = &z_host[t * val_dim + h * dv..t * val_dim + (h + 1) * dv];
                    let mut sq_sum = 0.0_f32;
                    for &v in o_h {
                        sq_sum += v * v;
                    }
                    let inv_rms = 1.0_f32 / ((sq_sum / dv as f32) + eps).sqrt();
                    let dst = &mut raw_out[t * val_dim + h * dv..t * val_dim + (h + 1) * dv];
                    for d_i in 0..dv {
                        let normed = o_h[d_i] * inv_rms * norm_w[d_i];
                        let g_z = if self.spec.use_sigmoid_output_gate {
                            sigmoid_f32(z_h[d_i])
                        } else {
                            silu_f32(z_h[d_i])
                        };
                        dst[d_i] = normed * g_z;
                    }
                }
            }

            chunk_start = chunk_end;
        }

        // 5. Project back to `[1, seq_len, hidden_size]` via Strassen `out_proj`.
        let proj = ctx.scoped_out([seq_len, hidden], out_dtype, |s, out| {
            let gated_f32 = s.from_host_f32(&raw_out, [seq_len, val_dim])?;
            let gated = if out_dtype == DType::F32 {
                gated_f32
            } else {
                to_dtype(s, &gated_f32, out_dtype)?
            };
            let proj_out = linear_forward_match_weight_dtype(s, &self.out_proj, &gated)?;
            copy_into(s, &proj_out, out)
        })?;
        proj.view([1, seq_len, hidden])
    }
}

/// Advance a single causal depthwise Conv1d step + SiLU activation, mutating `conv_history`
/// (`[channels, kernel_size - 1]`, oldest-to-newest columns per channel).
pub fn causal_conv1d_silu_step(
    conv_history: &mut [f32],
    conv_weight: &[f32],
    input_col: &[f32],
    channels: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let hist_w = kernel_size.saturating_sub(1);
    let mut out = vec![0.0_f32; channels];
    for c in 0..channels {
        let w = &conv_weight[c * kernel_size..(c + 1) * kernel_size];
        let mut acc = 0.0_f32;
        if hist_w > 0 {
            let h = &mut conv_history[c * hist_w..(c + 1) * hist_w];
            for j in 0..hist_w {
                acc += h[j] * w[j];
            }
            acc += input_col[c] * w[hist_w];
            // Shift ring window left by 1 and append `input_col[c]`.
            h.copy_within(1..hist_w, 0);
            h[hist_w - 1] = input_col[c];
        } else {
            acc = input_col[c] * w[0];
        }
        out[c] = silu_f32(acc);
    }
    out
}

/// Exact single-token Gated DeltaNet recurrence update on `state_s` (`[H_v, d_k, d_v]`).
///
/// Used by BOTH undrafted token decode and `cr-417` deferred-commit replay so replayed states
/// match undrafted decode bit-for-bit.
/// Returns the query readout `[H_v * d_v]` when `q` is provided (`Some`), or empty `Vec` during
/// replay-only `Flush` passes (`q = None`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_single_token(
    state_s: &mut [f32],
    q: Option<&[f32]>,
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    num_k_heads: usize,
    num_v_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
) -> Vec<f32> {
    let heads_per_k = num_v_heads / num_k_heads.max(1);
    let mut out = if q.is_some() {
        vec![0.0_f32; num_v_heads * value_head_dim]
    } else {
        Vec::new()
    };

    for hv in 0..num_v_heads {
        let hk = hv / heads_per_k.max(1);
        let k_h = &k[hk * key_head_dim..(hk + 1) * key_head_dim];
        let v_h = &v[hv * value_head_dim..(hv + 1) * value_head_dim];
        let decay = g[hv].exp();
        let beta_h = beta[hv];
        let s_head = &mut state_s
            [hv * key_head_dim * value_head_dim..(hv + 1) * key_head_dim * value_head_dim];

        // 1. Decay state: S <- exp(g) * S.
        for val in s_head.iter_mut() {
            *val *= decay;
        }

        // 2. Predict value: v_pred = S^T @ k, delta = beta * (v - v_pred), S <- S + outer(k, delta).
        for dv_i in 0..value_head_dim {
            let mut v_pred = 0.0_f32;
            for dk_i in 0..key_head_dim {
                v_pred += s_head[dk_i * value_head_dim + dv_i] * k_h[dk_i];
            }
            let delta = beta_h * (v_h[dv_i] - v_pred);
            for dk_i in 0..key_head_dim {
                s_head[dk_i * value_head_dim + dv_i] += k_h[dk_i] * delta;
            }
        }

        // 3. Query readout: o = S^T @ q.
        if let Some(q_all) = q {
            let q_h = &q_all[hk * key_head_dim..(hk + 1) * key_head_dim];
            let o_h = &mut out[hv * value_head_dim..(hv + 1) * value_head_dim];
            for dv_i in 0..value_head_dim {
                let mut acc = 0.0_f32;
                for dk_i in 0..key_head_dim {
                    acc += s_head[dk_i * value_head_dim + dv_i] * q_h[dk_i];
                }
                o_h[dv_i] = acc;
            }
        }
    }
    out
}

/// Chunked Gated DeltaNet prefill kernel (WY-factorized intra-chunk solve + inter-chunk state carry)
/// producing outputs mathematically equivalent to sequential [`gdn_step_single_token`].
#[allow(clippy::too_many_arguments)]
pub fn gdn_chunk_forward(
    state_s: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    chunk_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
) -> Vec<f32> {
    let key_dim = num_k_heads * key_head_dim;
    let val_dim = num_v_heads * value_head_dim;
    let heads_per_k = num_v_heads / num_k_heads.max(1);
    let mut out = vec![0.0_f32; chunk_len * val_dim];

    if chunk_len == 0 {
        return out;
    }

    // Per value-head WY representation over the chunk `0..C`:
    //   Let cum_g[t] = sum_{i=0..=t} g[i].
    //   Recurrence: S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T.
    //   Define scaled residual u_t = beta_t (v_t - exp(g_t) S_{t-1}^T k_t).
    //   Then u_t solves the unit lower-triangular system:
    //     u_t + beta_t * sum_{j < t} exp(cum_g[t] - cum_g[j]) (k_t · k_j) u_j
    //         = beta_t * (v_t - exp(cum_g[t]) * S_0^T k_t),
    //   and readout is:
    //     o_t = exp(cum_g[t]) * S_0^T q_t + sum_{j <= t} exp(cum_g[t] - cum_g[j]) (q_t · k_j) u_j,
    //   and chunk-end state is:
    //     S_C = exp(cum_g[C-1]) * S_0 + sum_{j=0..C} exp(cum_g[C-1] - cum_g[j]) k_j u_j^T.
    let mut cum_g = vec![0.0_f32; chunk_len];
    let mut u = vec![0.0_f32; chunk_len * value_head_dim];
    let mut rhs = vec![0.0_f32; value_head_dim];

    for hv in 0..num_v_heads {
        let hk = hv / heads_per_k.max(1);
        let s_head = &mut state_s
            [hv * key_head_dim * value_head_dim..(hv + 1) * key_head_dim * value_head_dim];

        // Cumulative log-decay across chunk.
        let mut acc_g = 0.0_f32;
        for t in 0..chunk_len {
            acc_g += g[t * num_v_heads + hv];
            cum_g[t] = acc_g;
        }

        // Forward substitution solving the unit lower-triangular WY system for `u[t, :]`.
        for t in 0..chunk_len {
            let k_t = &k[t * key_dim + hk * key_head_dim..t * key_dim + (hk + 1) * key_head_dim];
            let v_t = &v[t * val_dim + hv * value_head_dim..t * val_dim + (hv + 1) * value_head_dim];
            let beta_t = beta[t * num_v_heads + hv];
            let exp_ct = cum_g[t].exp();

            // RHS_t = v_t - exp(cum_g[t]) * (S_0^T @ k_t) - sum_{j < t} exp(cum_g[t] - cum_g[j]) * (k_t · k_j) * u_j.
            for d_v in 0..value_head_dim {
                let mut s0_k = 0.0_f32;
                for d_k in 0..key_head_dim {
                    s0_k += s_head[d_k * value_head_dim + d_v] * k_t[d_k];
                }
                rhs[d_v] = v_t[d_v] - exp_ct * s0_k;
            }
            for j in 0..t {
                let k_j = &k[j * key_dim + hk * key_head_dim..j * key_dim + (hk + 1) * key_head_dim];
                let mut dot = 0.0_f32;
                for d_k in 0..key_head_dim {
                    dot += k_t[d_k] * k_j[d_k];
                }
                let coeff = (cum_g[t] - cum_g[j]).exp() * dot;
                let u_j = &u[j * value_head_dim..(j + 1) * value_head_dim];
                for d_v in 0..value_head_dim {
                    rhs[d_v] -= coeff * u_j[d_v];
                }
            }
            let u_t = &mut u[t * value_head_dim..(t + 1) * value_head_dim];
            for d_v in 0..value_head_dim {
                u_t[d_v] = beta_t * rhs[d_v];
            }
        }

        // Readout `o_t` for every token in the chunk.
        for t in 0..chunk_len {
            let q_t = &q[t * key_dim + hk * key_head_dim..t * key_dim + (hk + 1) * key_head_dim];
            let o_t = &mut out[t * val_dim + hv * value_head_dim..t * val_dim + (hv + 1) * value_head_dim];
            let exp_ct = cum_g[t].exp();
            for d_v in 0..value_head_dim {
                let mut s0_q = 0.0_f32;
                for d_k in 0..key_head_dim {
                    s0_q += s_head[d_k * value_head_dim + d_v] * q_t[d_k];
                }
                o_t[d_v] = exp_ct * s0_q;
            }
            for j in 0..=t {
                let k_j = &k[j * key_dim + hk * key_head_dim..j * key_dim + (hk + 1) * key_head_dim];
                let mut dot = 0.0_f32;
                for d_k in 0..key_head_dim {
                    dot += q_t[d_k] * k_j[d_k];
                }
                let coeff = (cum_g[t] - cum_g[j]).exp() * dot;
                let u_j = &u[j * value_head_dim..(j + 1) * value_head_dim];
                for d_v in 0..value_head_dim {
                    o_t[d_v] += coeff * u_j[d_v];
                }
            }
        }

        // Inter-chunk state carry: `S_C = exp(cum_g[C-1]) * S_0 + sum_j exp(cum_g[C-1] - cum_g[j]) k_j u_j^T`.
        let final_decay = cum_g[chunk_len - 1].exp();
        for val in s_head.iter_mut() {
            *val *= final_decay;
        }
        for j in 0..chunk_len {
            let scale = (cum_g[chunk_len - 1] - cum_g[j]).exp();
            let k_j = &k[j * key_dim + hk * key_head_dim..j * key_dim + (hk + 1) * key_head_dim];
            let u_j = &u[j * value_head_dim..(j + 1) * value_head_dim];
            for d_k in 0..key_head_dim {
                let ks = k_j[d_k] * scale;
                let row = &mut s_head[d_k * value_head_dim..(d_k + 1) * value_head_dim];
                for d_v in 0..value_head_dim {
                    row[d_v] += ks * u_j[d_v];
                }
            }
        }
    }

    out
}

#[inline]
fn l2_inv_norm(v: &[f32], eps: f32) -> f32 {
    let sq: f32 = v.iter().map(|&x| x * x).sum();
    1.0_f32 / (sq + eps).sqrt()
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}
