//! Scaled Dot-Product Attention ([`Attention`], [`AttnSpec`], [`KvCacheOp`], [`UlyssesMode`])
//! with GQA, cross-attention, strided QKV views, KV-cache, head gating, `AttentionPolicy`
//! dispatch, and transparent 1×–8× multi-GPU Ulysses Sequence Parallelism (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::v1::ctx::StepCtx;
use crate::v1::nn::ops::cat;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::{contiguous, to_dtype};
#[cfg(feature = "cuda")]
use crate::v1::tensor::DType;
use crate::v1::tensor::{Layout, Tensor};
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use crate::ops::{SdpaBackend, select_sdpa_backend};
use crate::v1::adapter::AttentionBackend;

/// Ulysses Sequence Parallelism mode for [`Attention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum UlyssesMode {
    /// Automatically execute 1×–8× Ulysses All-to-All SP whenever `ctx.world_size() > 1`
    /// and non-causal MHA geometry applies (`batch == 1`, equal or unequal `seq_q`/`seq_k`).
    #[default]
    Auto,
    /// Disable Ulysses SP and execute strictly local SDPA (e.g. cross-attention against
    /// replicated prompt K/V).
    Disabled,
}

/// Optional KV-cache operation executed seamlessly inside [`Attention::forward`].
#[derive(Debug)]
#[non_exhaustive]
pub enum KvCacheOp<'a> {
    /// Extract current K and V tensors into caller-provided persistent cache buffers.
    Extract {
        k_out: &'a mut Tensor,
        v_out: &'a mut Tensor,
    },
    /// Prepend static cached prefix K/V (`[B, S_prefix, H_kv, D]`) ahead of current K/V.
    StaticPrefix {
        k_prefix: &'a Tensor,
        v_prefix: &'a Tensor,
    },
    /// Append current K/V into `k_cache`/`v_cache` at `write_offset` along sequence axis `1`,
    /// then attend over `0..write_offset + seq_k`.
    Append {
        k_cache: &'a mut Tensor,
        v_cache: &'a mut Tensor,
        write_offset: usize,
    },
}

/// Extensible per-call attention specification (`#[non_exhaustive]` for SemVer safety).
#[derive(Debug)]
#[non_exhaustive]
pub struct AttnSpec<'a> {
    pub layer_idx: usize,
    pub step_idx: usize,
    pub total_steps: usize,
    pub causal: bool,
    pub scale: Option<f32>,
    pub protected_prefix_tokens: usize,
    pub kv_cache: Option<KvCacheOp<'a>>,
    pub head_gate: Option<&'a Tensor>,
    /// Optional additive attention logit bias broadcast across `[B, H, S_q, S_k]`
    /// (supports `[S_k]`, `[1|S_q, S_k]`, `[1|H, 1|S_q, S_k]`, or `[1|B, 1|H, 1|S_q, S_k]`,
    /// e.g. Krea 2 per-query-range `RowBias`).
    pub row_bias: Option<&'a Tensor>,
    pub ulysses: UlyssesMode,
    /// Optional explicit global query sequence length for multi-GPU Ulysses SP with uneven shards
    /// (required when `global_seq_len` is not divisible by `world_size` to prevent NCCL deadlock).
    pub global_seq_len: Option<usize>,
    /// Optional explicit global key/value sequence length for unequal-length (`seq_q != seq_k`)
    /// multi-GPU Ulysses cross-attention (e.g. LTX-2.5 Audio↔Video cross-attention).
    pub global_kv_seq_len: Option<usize>,
}

impl Default for AttnSpec<'_> {
    fn default() -> Self {
        Self {
            layer_idx: 0,
            step_idx: 0,
            total_steps: 0,
            causal: false,
            scale: None,
            protected_prefix_tokens: 0,
            kv_cache: None,
            head_gate: None,
            row_bias: None,
            ulysses: UlyssesMode::Auto,
            global_seq_len: None,
            global_kv_seq_len: None,
        }
    }
}

impl<'a> AttnSpec<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_layer(mut self, layer_idx: usize) -> Self {
        self.layer_idx = layer_idx;
        self
    }

    pub fn with_step(mut self, step_idx: usize) -> Self {
        self.step_idx = step_idx;
        self
    }

    pub fn with_total_steps(mut self, total_steps: usize) -> Self {
        self.total_steps = total_steps;
        self
    }

    pub fn with_causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = Some(scale);
        self
    }

    pub fn with_protected_prefix(mut self, tokens: usize) -> Self {
        self.protected_prefix_tokens = tokens;
        self
    }

    pub fn with_kv_cache(mut self, op: KvCacheOp<'a>) -> Self {
        self.kv_cache = Some(op);
        self
    }

    pub fn with_head_gate(mut self, gate: &'a Tensor) -> Self {
        self.head_gate = Some(gate);
        self
    }

    pub fn with_row_bias(mut self, bias: &'a Tensor) -> Self {
        self.row_bias = Some(bias);
        self
    }

    pub fn with_ulysses(mut self, ulysses: UlyssesMode) -> Self {
        self.ulysses = ulysses;
        self
    }

    pub fn with_global_seq(mut self, global_seq_len: usize) -> Self {
        self.global_seq_len = Some(global_seq_len);
        self
    }

    pub fn with_global_kv_seq(mut self, global_kv_seq_len: usize) -> Self {
        self.global_kv_seq_len = Some(global_kv_seq_len);
        self
    }
}

/// Multi-Head / Grouped-Query / Cross-Attention module (`[B, S_q, H, D]` × `[B, S_k, H_kv, D]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl Attention {
    /// Standard Multi-Head Attention (`kv_heads == heads`).
    pub fn new(heads: usize, head_dim: usize) -> Self {
        Self {
            heads,
            kv_heads: heads,
            head_dim,
        }
    }

    /// Grouped-Query Attention (`heads` must be a positive multiple of `kv_heads`).
    pub fn gqa(heads: usize, kv_heads: usize, head_dim: usize) -> Result<Self> {
        if heads == 0 || kv_heads == 0 || head_dim == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::Config(format!(
                "invalid Attention::gqa config: heads={heads}, kv_heads={kv_heads}, head_dim={head_dim}"
            )));
        }
        Ok(Self {
            heads,
            kv_heads,
            head_dim,
        })
    }

    /// Execute SDPA into a newly allocated `[B, S_q, H, D]` scratch tensor.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: AttnSpec<'_>,
    ) -> Result<Tensor> {
        q.validate_live()?;
        if q.ndim() != 4 {
            return Err(Error::Config(format!(
                "Attention expects 4D [B, S_q, H, D] q, got {:?}",
                q.shape()
            )));
        }
        let out_shape = [q.dim(0)?, q.dim(1)?, self.heads, self.head_dim];
        ctx.scoped_out(out_shape, q.dtype(), |s, out| {
            self.forward_into(s, q, k, v, spec, out)
        })
        .map(|t| t.with_layout(Layout::Bshd))
    }

    /// Execute SDPA directly into caller-provided `out` (`[B, S_q, H, D]`).
    pub fn forward_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mut spec: AttnSpec<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        q.validate_live()?;
        k.validate_live()?;
        v.validate_live()?;
        out.validate_live()?;
        if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || out.ndim() != 4 {
            return Err(Error::Config(format!(
                "Attention expects 4D [B, S, H, D] tensors (got q={:?}, k={:?}, v={:?}, out={:?})",
                q.shape(),
                k.shape(),
                v.shape(),
                out.shape()
            )));
        }
        let (b, s_q, h_q, d_q) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (bk, s_k, h_k, d_k) = (k.dim(0)?, k.dim(1)?, k.dim(2)?, k.dim(3)?);
        let (bv, s_v, h_v, d_v) = (v.dim(0)?, v.dim(1)?, v.dim(2)?, v.dim(3)?);
        if h_q != self.heads || d_q != self.head_dim {
            return Err(Error::Config(format!(
                "Attention q shape {:?} does not match configured heads={}, head_dim={}",
                q.shape(),
                self.heads,
                self.head_dim
            )));
        }
        if bk != b || bv != b || s_v != s_k || h_k != self.kv_heads || h_v != self.kv_heads || d_k != d_q || d_v != d_q {
            return Err(Error::Config(format!(
                "Attention k/v shape mismatch: q={:?}, k={:?}, v={:?} (expected kv_heads={}, head_dim={})",
                q.shape(),
                k.shape(),
                v.shape(),
                self.kv_heads,
                self.head_dim
            )));
        }
        if out.shape() != [b, s_q, h_q, d_q] {
            return Err(Error::Config(format!(
                "Attention out shape {:?} != expected [{b}, {s_q}, {h_q}, {d_q}]",
                out.shape()
            )));
        }
        if q.dtype() != k.dtype() || q.dtype() != v.dtype() || q.dtype() != out.dtype() {
            return Err(Error::Config(format!(
                "Attention dtype mismatch: q={}, k={}, v={}, out={}",
                q.dtype(),
                k.dtype(),
                v.dtype(),
                out.dtype()
            )));
        }
        // Validate strided QKV inner layout: head & head_dim axes must be packed (`stride[3] == 1`, `stride[2] == D`).
        for (name, t) in [("q", q), ("k", k), ("v", v), ("out", out)] {
            if t.strides()[3] != 1 || (t.shape()[2] > 1 && t.strides()[2] != d_q) {
                return Err(Error::Config(format!(
                    "Attention {name} requires packed [H, D] inner strides (got shape={:?}, strides={:?}); call contiguous(ctx) first",
                    t.shape(),
                    t.strides()
                )));
            }
        }
        if let Some(gate) = spec.head_gate {
            gate.validate_live()?;
            if gate.numel() != b * s_q * h_q {
                return Err(Error::Config(format!(
                    "Attention head_gate numel {} != B*S_q*H ({})",
                    gate.numel(),
                    b * s_q * h_q
                )));
            }
        }
        if let Some(bias) = spec.row_bias {
            bias.validate_live()?;
            if bias.dtype() != crate::v1::tensor::DType::F32 && bias.dtype() != q.dtype() {
                return Err(Error::Config(format!(
                    "Attention row_bias dtype {} must be F32 or match q dtype {}",
                    bias.dtype(),
                    q.dtype()
                )));
            }
        }

        let scale = spec
            .scale
            .unwrap_or_else(|| 1.0f32 / (self.head_dim as f32).sqrt());

        // Handle KV-cache ops before SDPA.
        let (k_eff, v_eff): (Tensor, Tensor) = match spec.kv_cache.take() {
            None => (k.clone(), v.clone()),
            Some(KvCacheOp::Extract { k_out, v_out }) => {
                copy_tensor_into(ctx, k, k_out)?;
                copy_tensor_into(ctx, v, v_out)?;
                (k.clone(), v.clone())
            }
            Some(KvCacheOp::StaticPrefix { k_prefix, v_prefix }) => {
                let k_full = cat(ctx, &[k_prefix, k], 1)?;
                let v_full = cat(ctx, &[v_prefix, v], 1)?;
                (k_full, v_full)
            }
            Some(KvCacheOp::Append {
                k_cache,
                v_cache,
                write_offset,
            }) => {
                let mut k_dst = k_cache.narrow(1, write_offset, s_k)?;
                let mut v_dst = v_cache.narrow(1, write_offset, s_k)?;
                copy_tensor_into(ctx, k, &mut k_dst)?;
                copy_tensor_into(ctx, v, &mut v_dst)?;
                let total_len = write_offset + s_k;
                (
                    k_cache.narrow(1, 0, total_len)?,
                    v_cache.narrow(1, 0, total_len)?,
                )
            }
        };

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            return self.forward_cuda_into(ctx, q, &k_eff, &v_eff, &spec, scale, out);
        }

        self.forward_cpu_into(ctx, q, &k_eff, &v_eff, &spec, scale, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_cpu_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: &AttnSpec<'_>,
        scale: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        if spec.ulysses == UlyssesMode::Auto && ctx.world_size() > 1 {
            return Err(Error::Unsupported(format!(
                "multi-rank Ulysses Attention (world_size={}) requires a live CUDA NCCL ProcessGroup",
                ctx.world_size()
            )));
        }

        let (b, s_q, h_q, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (s_k, h_kv) = (k.dim(1)?, k.dim(2)?);
        let heads_per_kv = h_q / h_kv;

        let q_vals = ctx.engine().read_tensor_f32_cpu(q)?;
        let k_vals = ctx.engine().read_tensor_f32_cpu(k)?;
        let v_vals = ctx.engine().read_tensor_f32_cpu(v)?;
        let gate_vals = match spec.head_gate {
            Some(g) => Some(ctx.engine().read_tensor_f32_cpu(g)?),
            None => None,
        };
        let bias_info = match spec.row_bias {
            Some(bias) => {
                let dims = resolve_row_bias_dims(bias.shape(), b, h_q, s_q, s_k)?;
                let vals = ctx.engine().read_tensor_f32_cpu(bias)?;
                Some((dims, vals))
            }
            None => None,
        };

        let mut out_vals = vec![0.0f32; b * s_q * h_q * d];
        let mut scores = vec![0.0f32; s_k];

        for bi in 0..b {
            for h in 0..h_q {
                let kv_h = h / heads_per_kv;
                for qi in 0..s_q {
                    let q_base = ((bi * s_q + qi) * h_q + h) * d;
                    let max_ki = if spec.causal {
                        if s_k >= s_q {
                            qi + 1 + (s_k - s_q)
                        } else {
                            (qi + 1).min(s_k)
                        }
                    } else {
                        s_k
                    };
                    let mut max_score = f32::NEG_INFINITY;
                    for (ki, sc) in scores.iter_mut().enumerate().take(max_ki) {
                        let k_base = ((bi * s_k + ki) * h_kv + kv_h) * d;
                        let mut dot = 0.0f32;
                        for di in 0..d {
                            dot += q_vals[q_base + di] * k_vals[k_base + di];
                        }
                        let mut s_val = dot * scale;
                        if let Some(((bb, hb, qb, kb), ref bvals)) = bias_info {
                            let b_idx = (((bi % bb) * hb + (h % hb)) * qb + (qi % qb)) * kb + ki;
                            s_val += bvals[b_idx];
                        }
                        *sc = s_val;
                        if s_val > max_score {
                            max_score = s_val;
                        }
                    }
                    let mut denom = 0.0f32;
                    if max_score.is_finite() {
                        for sc in scores.iter_mut().take(max_ki) {
                            let e = (*sc - max_score).exp();
                            *sc = e;
                            denom += e;
                        }
                    } else {
                        for sc in scores.iter_mut().take(max_ki) {
                            *sc = 0.0;
                        }
                    }
                    let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    // Matches `attn_head_gate_bf16_kernel`: LTX-2.5 `2.0 * sigmoid(logit)`
                    // (identity when `logit == 0`).
                    let gate_mult = match &gate_vals {
                        Some(gv) => {
                            let logit = gv[(bi * s_q + qi) * h_q + h];
                            2.0 / (1.0 + (-logit).exp())
                        }
                        None => 1.0,
                    };
                    let o_base = ((bi * s_q + qi) * h_q + h) * d;
                    for di in 0..d {
                        let mut acc = 0.0f32;
                        for (ki, &p) in scores.iter().enumerate().take(max_ki) {
                            let v_base = ((bi * s_k + ki) * h_kv + kv_h) * d;
                            acc += (p * inv_denom) * v_vals[v_base + di];
                        }
                        out_vals[o_base + di] = acc * gate_mult;
                    }
                }
            }
        }
        ctx.engine().write_tensor_f32_cpu(out, &out_vals)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda_into(
        &self,
        ctx: &StepCtx,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        spec: &AttnSpec<'_>,
        scale: f32,
        out: &mut Tensor,
    ) -> Result<()> {
        if q.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA Attention currently requires BF16 (got {})",
                q.dtype()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let (b, s_q, h_q, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        let (s_k, h_kv) = (k.dim(1)?, k.dim(2)?);

        if let Some(bias) = spec.row_bias {
            if spec.ulysses == UlyssesMode::Auto
                && ctx.dist().is_some_and(|pg| pg.is_distributed())
            {
                return Err(Error::Unsupported(
                    "CUDA Ulysses SP does not support AttnSpec::row_bias".into(),
                ));
            }
            let (bb, hb, qb, kb) = resolve_row_bias_dims(bias.shape(), b, h_q, s_q, s_k)?;
            if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
                return Err(Error::Config(format!(
                    "CUDA GQA requires heads ({h_q}) to be a positive multiple of kv_heads ({h_kv})"
                )));
            }
            let need_contiguous_out = spec.head_gate.is_some();
            let (out_target, needs_copy_back) = if !need_contiguous_out || out.is_contiguous() {
                (out.clone(), false)
            } else {
                (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
            };
            let q_va = cuda.resolve_va(q)?;
            let k_va = cuda.resolve_va(k)?;
            let v_va = cuda.resolve_va(v)?;
            let out_va = cuda.resolve_va(&out_target)?;
            let mut bias_c = contiguous(ctx, bias)?;
            let bias_dims = [
                i32::try_from(bb).map_err(|_| Error::Config("row_bias batch dim overflows i32".into()))?,
                i32::try_from(hb).map_err(|_| Error::Config("row_bias head dim overflows i32".into()))?,
                i32::try_from(qb).map_err(|_| Error::Config("row_bias seq_q dim overflows i32".into()))?,
                i32::try_from(kb).map_err(|_| Error::Config("row_bias seq_k dim overflows i32".into()))?,
            ];
            let bias_is_f32 = bias_c.dtype() == DType::F32;
            let req_align =
                crate::cuda_ffi::cudnn_sdpa_bias_required_alignment(bias_dims[3], bias_is_f32);
            if !cuda.resolve_va(&bias_c)?.is_multiple_of(req_align) {
                let mut aligned = ctx.alloc(bias_c.shape().to_vec(), bias_c.dtype())?;
                copy_tensor_into(ctx, &bias_c, &mut aligned)?;
                bias_c = aligned;
            }
            let bias_key = crate::cuda_ffi::CudnnSdpaBiasKey {
                dims: bias_dims,
                is_f32: bias_is_f32,
            };
            let mut executed = crate::cuda_ffi::try_cudnn_sdpa_bf16_ex(
                cuda.device(),
                q_va,
                k_va,
                v_va,
                out_va,
                b as i32,
                h_q as i32,
                h_kv as i32,
                s_q as i32,
                s_k as i32,
                d as i32,
                q.strides()[0] as i64,
                q.strides()[1] as i64,
                k.strides()[0] as i64,
                k.strides()[1] as i64,
                v.strides()[0] as i64,
                v.strides()[1] as i64,
                out_target.strides()[0] as i64,
                out_target.strides()[1] as i64,
                scale,
                spec.causal,
                Some((cuda.resolve_va(&bias_c)?, bias_key)),
                ctx.is_capturing(),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
            if !executed && bias_is_f32 {
                // Some cuDNN 9.x builds only fuse BF16 bias into BF16 Flash SDPA; retry in BF16.
                let bias_bf16 = to_dtype(ctx, &bias_c, DType::Bf16)?;
                let bf16_key = crate::cuda_ffi::CudnnSdpaBiasKey {
                    dims: bias_dims,
                    is_f32: false,
                };
                executed = crate::cuda_ffi::try_cudnn_sdpa_bf16_ex(
                    cuda.device(),
                    q_va,
                    k_va,
                    v_va,
                    out_va,
                    b as i32,
                    h_q as i32,
                    h_kv as i32,
                    s_q as i32,
                    s_k as i32,
                    d as i32,
                    q.strides()[0] as i64,
                    q.strides()[1] as i64,
                    k.strides()[0] as i64,
                    k.strides()[1] as i64,
                    v.strides()[0] as i64,
                    v.strides()[1] as i64,
                    out_target.strides()[0] as i64,
                    out_target.strides()[1] as i64,
                    scale,
                    spec.causal,
                    Some((cuda.resolve_va(&bias_bf16)?, bf16_key)),
                    ctx.is_capturing(),
                    cuda.cublas_workspace(),
                    cuda.compute_stream(),
                )?;
            }
            if !executed {
                return Err(Error::Unsupported(format!(
                    "CUDA Attention with AttnSpec::row_bias {:?} requires cuDNN 9 Composite Flash SDPA support (B={b}, H_q={h_q}, H_kv={h_kv}, S_q={s_q}, S_k={s_k}, D={d}, causal={})",
                    bias.shape(),
                    spec.causal
                )));
            }
            if let Some(gate) = spec.head_gate {
                let g_c = contiguous(ctx, gate)?;
                cuda.ops().attn_head_gate_bf16(
                    cuda.resolve_va(&out_target)?,
                    cuda.resolve_va(&g_c)?,
                    (b * s_q) as i64,
                    h_q as i32,
                    d as i32,
                    cuda.compute_stream(),
                )?;
            }
            if needs_copy_back {
                copy_tensor_into(ctx, &out_target, out)?;
            }
            return Ok(());
        }

        // Transparent 1x..8x Ulysses Sequence Parallelism inside `nn::Attention`!
        if spec.ulysses == UlyssesMode::Auto
            && let Some(pg) = ctx.dist()
            && pg.is_distributed()
        {
            if ctx.is_capturing() {
                return Err(Error::Schedule(
                    "Ulysses NCCL All-to-All cannot execute inside a CUDA graph capture segment; wrap attention in ctx.no_graph(...)".into(),
                ));
            }
            if b != 1 || h_q != h_kv || spec.causal {
                return Err(Error::Unsupported(format!(
                    "Ulysses SP currently supports batch=1 non-causal MHA attention (got B={b}, S_q={s_q}, S_k={s_k}, H={h_q}, H_kv={h_kv}, causal={})",
                    spec.causal
                )));
            }
            let global_seq_q = spec
                .global_seq_len
                .unwrap_or_else(|| s_q.saturating_mul(pg.world_size()));
            let global_seq_kv = spec.global_kv_seq_len.unwrap_or_else(|| {
                if s_k == s_q && spec.global_seq_len.is_some() {
                    global_seq_q
                } else {
                    s_k.saturating_mul(pg.world_size())
                }
            });
            let cross_plan = pg.ulysses_cross_plan(global_seq_q, global_seq_kv, h_q, d)?;
            if cross_plan.q_seq_count(pg.rank()) != s_q {
                return Err(Error::Config(format!(
                    "Ulysses SP rank {} local seq_q {s_q} does not match UlyssesCrossPlan expected {} for global_seq_q={global_seq_q} (pass AttnSpec::with_global_seq for uneven shards)",
                    pg.rank(),
                    cross_plan.q_seq_count(pg.rank())
                )));
            }
            if cross_plan.kv_seq_count(pg.rank()) != s_k {
                return Err(Error::Config(format!(
                    "Ulysses SP rank {} local seq_k {s_k} does not match UlyssesCrossPlan expected {} for global_seq_kv={global_seq_kv} (pass AttnSpec::with_global_kv_seq for uneven cross-attn shards)",
                    pg.rank(),
                    cross_plan.kv_seq_count(pg.rank())
                )));
            }
            let q_c = contiguous(ctx, q)?;
            let k_c = contiguous(ctx, k)?;
            let v_c = contiguous(ctx, v)?;
            let (out_target, needs_copy_back) = if out.is_contiguous() {
                (out.clone(), false)
            } else {
                (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
            };
            let out_t_va = cuda.resolve_va(&out_target)?;
            pg.ulysses_cross_sdpa_bf16(
                ctx.engine(),
                cuda.resolve_va(&q_c)?,
                cuda.resolve_va(&k_c)?,
                cuda.resolve_va(&v_c)?,
                out_t_va,
                global_seq_q,
                global_seq_kv,
                h_q,
                d,
                scale,
            )?;
            if let Some(gate) = spec.head_gate {
                let g_c = contiguous(ctx, gate)?;
                cuda.ops().attn_head_gate_bf16(
                    cuda.resolve_va(&out_target)?,
                    cuda.resolve_va(&g_c)?,
                    (b * s_q) as i64,
                    h_q as i32,
                    d as i32,
                    cuda.compute_stream(),
                )?;
            }
            if needs_copy_back {
                copy_tensor_into(ctx, &out_target, out)?;
            }
            return Ok(());
        }

        if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(Error::Config(format!(
                "CUDA GQA requires heads ({h_q}) to be a positive multiple of kv_heads ({h_kv})"
            )));
        }
        if spec.causal && d > 256 {
            return Err(Error::Unsupported(
                "CUDA causal SDPA requires cuDNN 9 bottom-right causal SDPA support (head_dim <= 256)".into(),
            ));
        }

        // Large head_dim (e.g. SDXL VAE head_dim=512) dispatches through `StrassenConvVaeOps::flash_sdpa_bf16`
        // which requires contiguous Q/K/V/O buffers.
        let need_contiguous_out = d > 256 || spec.head_gate.is_some();
        let (out_target, needs_copy_back) = if !need_contiguous_out || out.is_contiguous() {
            (out.clone(), false)
        } else {
            (ctx.alloc([b, s_q, h_q, d], out.dtype())?, true)
        };

        let policy = ctx.attn_policy();
        let mut ran_native_gqa = false;
        if should_try_native_cudnn_gqa(
            h_q,
            h_kv,
            d,
            s_q,
            s_k,
            spec.causal,
            policy.backend,
            cuda.ops().cudnn_sdpa_available(),
        ) {
            let q_va = cuda.resolve_va(q)?;
            let k_va = cuda.resolve_va(k)?;
            let v_va = cuda.resolve_va(v)?;
            let out_va = cuda.resolve_va(&out_target)?;
            ran_native_gqa = crate::cuda_ffi::try_cudnn_gqa_sdpa_bf16(
                cuda.device(),
                q_va,
                k_va,
                v_va,
                out_va,
                b as i32,
                h_q as i32,
                h_kv as i32,
                s_q as i32,
                s_k as i32,
                d as i32,
                q.strides()[0] as i64,
                q.strides()[1] as i64,
                k.strides()[0] as i64,
                k.strides()[1] as i64,
                v.strides()[0] as i64,
                v.strides()[1] as i64,
                out_target.strides()[0] as i64,
                out_target.strides()[1] as i64,
                scale,
                spec.causal,
                ctx.is_capturing(),
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
        }

        if !ran_native_gqa {
            if spec.causal && !cuda.ops().cudnn_sdpa_causal_available() {
                return Err(Error::Unsupported(
                    "CUDA causal SDPA requires cuDNN 9 bottom-right causal SDPA support (head_dim <= 256)".into(),
                ));
            }
            // Transparent fallback when GQA could not use native cuDNN 9 GQA (e.g. Fa2 forced,
            // d > 256, unaligned strides, or cuDNN 9 absent): expand K/V to `h_q` heads.
            let (k_mha, v_mha): (Tensor, Tensor) = if h_kv != h_q {
                (
                    expand_gqa_kv_tensor(ctx, k, h_q)?,
                    expand_gqa_kv_tensor(ctx, v, h_q)?,
                )
            } else {
                (k.clone(), v.clone())
            };
            let o_stride = out_target.strides()[1] as i64;

            if spec.causal {
                let out_va = cuda.resolve_va(&out_target)?;
                let q_va = cuda.resolve_va(q)?;
                let k_va = cuda.resolve_va(&k_mha)?;
                let v_va = cuda.resolve_va(&v_mha)?;
                let q_stride = q.strides()[1] as i64;
                let k_stride = k_mha.strides()[1] as i64;
                let v_stride = v_mha.strides()[1] as i64;
                cuda.ops().cudnn_sdpa_causal_bf16(
                    q_va,
                    k_va,
                    v_va,
                    out_va,
                    b as i32,
                    h_q as i32,
                    s_q as i32,
                    s_k as i32,
                    d as i32,
                    q_stride,
                    k_stride,
                    v_stride,
                    o_stride,
                    scale,
                    cuda.compute_stream(),
                )?;
            } else if d > 256 {
                let q_c = contiguous(ctx, q)?;
                let k_c = contiguous(ctx, &k_mha)?;
                let v_c = contiguous(ctx, &v_mha)?;
                let conv_ops = cuda.conv_vae_ops().ok_or_else(|| {
                    Error::Kernel(format!(
                        "CUDA Attention head_dim={d} (>256) requires strassen_conv_vae bundle"
                    ))
                })?;
                conv_ops.flash_sdpa_bf16(
                    cuda.resolve_va(&q_c)?,
                    cuda.resolve_va(&k_c)?,
                    cuda.resolve_va(&v_c)?,
                    cuda.resolve_va(&out_target)?,
                    b,
                    h_q,
                    s_q,
                    s_k,
                    d,
                    scale,
                    cuda.compute_stream(),
                )?;
            } else {
                let out_va = cuda.resolve_va(&out_target)?;
                let q_va = cuda.resolve_va(q)?;
                let k_va = cuda.resolve_va(&k_mha)?;
                let v_va = cuda.resolve_va(&v_mha)?;
                let q_stride = q.strides()[1] as i64;
                let k_stride = k_mha.strides()[1] as i64;
                let v_stride = v_mha.strides()[1] as i64;
                let _dense = policy.should_use_dense(spec.layer_idx, spec.step_idx, spec.total_steps);
                let use_cudnn = match policy.backend {
                    AttentionBackend::Cudnn9 => cuda.ops().cudnn_sdpa_available(),
                    AttentionBackend::Fa2 => false,
                    _ => {
                        select_sdpa_backend(ctx.engine().arch(), d, cuda.ops().cudnn_sdpa_available())
                            == SdpaBackend::Cudnn9Flash
                    }
                };
                if use_cudnn {
                    cuda.ops().cudnn_sdpa_bf16(
                        q_va,
                        k_va,
                        v_va,
                        out_va,
                        b as i32,
                        h_q as i32,
                        s_q as i32,
                        s_k as i32,
                        d as i32,
                        q_stride,
                        k_stride,
                        v_stride,
                        o_stride,
                        scale,
                        cuda.compute_stream(),
                    )?;
                } else if select_sdpa_backend(ctx.engine().arch(), d, false)
                    == SdpaBackend::StrassenFlashScalar
                {
                    cuda.ops().flash_sdpa_bf16_scalar(
                        q_va,
                        k_va,
                        v_va,
                        out_va,
                        b as i32,
                        h_q as i32,
                        s_q as i32,
                        s_k as i32,
                        d as i32,
                        q_stride,
                        k_stride,
                        v_stride,
                        o_stride,
                        scale,
                        cuda.compute_stream(),
                    )?;
                } else {
                    cuda.ops().flash_sdpa_bf16(
                        q_va,
                        k_va,
                        v_va,
                        out_va,
                        b as i32,
                        h_q as i32,
                        s_q as i32,
                        s_k as i32,
                        d as i32,
                        q_stride,
                        k_stride,
                        v_stride,
                        o_stride,
                        scale,
                        cuda.compute_stream(),
                    )?;
                }
            }
        }

        if let Some(gate) = spec.head_gate {
            let g_c = contiguous(ctx, gate)?;
            cuda.ops().attn_head_gate_bf16(
                cuda.resolve_va(&out_target)?,
                cuda.resolve_va(&g_c)?,
                (b * s_q) as i64,
                h_q as i32,
                d as i32,
                cuda.compute_stream(),
            )?;
        }

        if needs_copy_back {
            copy_tensor_into(ctx, &out_target, out)?;
        }

        Ok(())
    }
}

fn copy_tensor_into(ctx: &StepCtx, src: &Tensor, dst: &mut Tensor) -> Result<()> {
    src.validate_live()?;
    dst.validate_live()?;
    if src.shape() != dst.shape() || src.dtype() != dst.dtype() {
        return Err(Error::Config(format!(
            "KV cache copy mismatch: src={:?} ({}), dst={:?} ({})",
            src.shape(),
            src.dtype(),
            dst.shape(),
            dst.dtype()
        )));
    }
    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let src_c = contiguous(ctx, src)?;
        let cuda = ctx.engine().cuda_inner()?;
        let src_va = cuda.resolve_va(&src_c)?;
        let dst_va = cuda.resolve_va(dst)?;
        if dst.is_contiguous() {
            return cuda.dtod_async(dst_va, src_va, src_c.byte_len());
        }
        // Strided 4D `[B, S, H, D]` destination (e.g. `B > 1` KV-cache append along axis 1 OR
        // strided QKV slice along axis 1): copy via lock-free 2D strided D2D!
        if dst.ndim() == 4
            && dst.strides()[3] == 1
            && (dst.shape()[2] <= 1 || dst.strides()[2] == dst.shape()[3])
        {
            let eb = dst.dtype().byte_size();
            let (b, s, h, d) = (dst.shape()[0], dst.shape()[1], dst.shape()[2], dst.shape()[3]);
            // Case A: packed `[S, H, D]` per batch (e.g. `k_cache.narrow(1, write_offset, s_k)` with B > 1).
            if s <= 1 || dst.strides()[1] == h * d {
                let width_bytes = s * h * d * eb;
                let dst_pitch = dst.strides()[0] * eb;
                return cuda.memcpy_2d_dtod_async(
                    dst_va,
                    dst_pitch,
                    0,
                    src_va,
                    width_bytes,
                    0,
                    width_bytes,
                    b,
                );
            }
            // Case B: strided per-token `[H, D]` (e.g. fused QKV projection slice).
            let width_bytes = h * d * eb;
            let dst_pitch = dst.strides()[1] * eb;
            for bi in 0..b {
                let b_src = src_va + (bi * s * width_bytes) as u64;
                let b_dst = dst_va + (bi * dst.strides()[0] * eb) as u64;
                cuda.memcpy_2d_dtod_async(
                    b_dst,
                    dst_pitch,
                    0,
                    b_src,
                    width_bytes,
                    0,
                    width_bytes,
                    s,
                )?;
            }
            return Ok(());
        }
        return Err(Error::Config(format!(
            "CUDA copy_tensor_into unsupported non-contiguous destination shape={:?} strides={:?}",
            dst.shape(),
            dst.strides()
        )));
    }

    let vals = ctx.engine().read_tensor_f32_cpu(src)?;
    ctx.engine().write_tensor_f32_cpu(dst, &vals)
}

/// Validate and normalize an additive attention `row_bias` shape to broadcastable 4D `(B_b, H_b, S_q_b, S_k)`.
fn resolve_row_bias_dims(
    shape: &[usize],
    b: usize,
    h_q: usize,
    s_q: usize,
    s_k: usize,
) -> Result<(usize, usize, usize, usize)> {
    let (bb, hb, qb, kb) = match *shape {
        [k] => (1, 1, 1, k),
        [q, k] => (1, 1, q, k),
        [h, q, k] => (1, h, q, k),
        [bi, h, q, k] => (bi, h, q, k),
        _ => {
            return Err(Error::Config(format!(
                "Attention row_bias expects 1D..4D shape broadcastable to [{b}, {h_q}, {s_q}, {s_k}], got {shape:?}"
            )));
        }
    };
    let dim_ok = |actual: usize, target: usize| actual == 1 || actual == target;
    if kb != s_k || !dim_ok(bb, b) || !dim_ok(hb, h_q) || !dim_ok(qb, s_q) {
        return Err(Error::Config(format!(
            "Attention row_bias shape {shape:?} is not broadcastable to [{b}, {h_q}, {s_q}, {s_k}]"
        )));
    }
    Ok((bb, hb, qb, kb))
}

/// Whether CUDA GQA (`h_kv != h_q`) should attempt native cuDNN 9 Composite Flash SDPA directly
/// without allocating and repeating K/V buffers to `h_q` heads.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn should_try_native_cudnn_gqa(
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    seq_q: usize,
    seq_k: usize,
    causal: bool,
    backend: AttentionBackend,
    cudnn_available: bool,
) -> bool {
    cudnn_available
        && h_kv != h_q
        && h_kv > 0
        && h_q.is_multiple_of(h_kv)
        && head_dim <= 256
        && (!causal || seq_q <= seq_k)
        && backend != AttentionBackend::Fa2
}

/// Expand `[B, S, H_kv, D]` to `[B, S, H_q, D]` by repeating each KV head `H_q / H_kv` times.
/// Used as a transparent fallback when native cuDNN 9 GQA is unavailable or declined.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn expand_gqa_kv_tensor(
    ctx: &StepCtx,
    x: &Tensor,
    num_heads: usize,
) -> Result<Tensor> {
    let (b, seq, num_kv_heads, head_dim) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if num_kv_heads == num_heads {
        return Ok(x.clone());
    }
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::Config(format!(
            "expand_gqa_kv_tensor requires num_heads ({num_heads}) divisible by num_kv_heads ({num_kv_heads})"
        )));
    }
    let groups = num_heads / num_kv_heads;
    let x_u = x.unsqueeze(3)?;
    let refs: Vec<&Tensor> = vec![&x_u; groups];
    let repeated = cat(ctx, &refs, 3)?;
    repeated.view([b, seq, num_heads, head_dim])
}

#[cfg(test)]
mod gqa_tests {
    use super::*;

    #[test]
    fn native_cudnn_gqa_dispatch_policy_checks_all_invariants() {
        // Krea-2 GQA (48Q:12KV, D=128) non-causal & causal
        assert!(should_try_native_cudnn_gqa(
            48,
            12,
            128,
            4096,
            4096,
            false,
            AttentionBackend::Auto,
            true
        ));
        assert!(should_try_native_cudnn_gqa(
            48,
            12,
            128,
            128,
            512,
            true,
            AttentionBackend::Cudnn9,
            true
        ));
        // MHA (h_q == h_kv) uses standard sidecar MHA path, not GQA helper
        assert!(!should_try_native_cudnn_gqa(
            32,
            32,
            128,
            1024,
            1024,
            false,
            AttentionBackend::Auto,
            true
        ));
        // Forced Fa2 declines native cuDNN GQA
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            128,
            4096,
            4096,
            false,
            AttentionBackend::Fa2,
            true
        ));
        // Unavailable cuDNN declines native cuDNN GQA
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            128,
            4096,
            4096,
            false,
            AttentionBackend::Auto,
            false
        ));
        // head_dim > 256 or causal seq_q > seq_k or non-divisible heads decline native cuDNN GQA
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            512,
            1024,
            1024,
            false,
            AttentionBackend::Auto,
            true
        ));
        assert!(!should_try_native_cudnn_gqa(
            48,
            12,
            128,
            64,
            32,
            true,
            AttentionBackend::Auto,
            true
        ));
        assert!(!should_try_native_cudnn_gqa(
            48,
            10,
            128,
            128,
            128,
            false,
            AttentionBackend::Auto,
            true
        ));
    }

    #[test]
    fn gqa_cpu_matches_expanded_mha_non_causal_and_causal() {
        let ctx = StepCtx::new(4 * 1024 * 1024);
        ctx.begin_step();

        let (b, s_q, s_k, h_q, h_kv, d) = (2, 5, 7, 8, 2, 16);
        let q_f32: Vec<f32> = (0..(b * s_q * h_q * d))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let k_f32: Vec<f32> = (0..(b * s_k * h_kv * d))
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let v_f32: Vec<f32> = (0..(b * s_k * h_kv * d))
            .map(|i| (((i * 19 + 11) % 23) as f32 - 11.0) * 0.05)
            .collect();

        let q = ctx.from_host_f32(&q_f32, [b, s_q, h_q, d]).unwrap();
        let k = ctx.from_host_f32(&k_f32, [b, s_k, h_kv, d]).unwrap();
        let v = ctx.from_host_f32(&v_f32, [b, s_k, h_kv, d]).unwrap();

        let k_exp = expand_gqa_kv_tensor(&ctx, &k, h_q).unwrap();
        let v_exp = expand_gqa_kv_tensor(&ctx, &v, h_q).unwrap();
        assert_eq!(k_exp.shape(), &[b, s_k, h_q, d]);
        assert_eq!(v_exp.shape(), &[b, s_k, h_q, d]);

        let gqa = Attention::gqa(h_q, h_kv, d).unwrap();
        let mha = Attention::new(h_q, d);

        for causal in [false, true] {
            let out_gqa = gqa
                .forward(&ctx, &q, &k, &v, AttnSpec::new().with_causal(causal))
                .unwrap();
            let out_mha = mha
                .forward(&ctx, &q, &k_exp, &v_exp, AttnSpec::new().with_causal(causal))
                .unwrap();
            let a = ctx.to_host_f32(&out_gqa).unwrap();
            let b_ref = ctx.to_host_f32(&out_mha).unwrap();
            let max_diff = a
                .iter()
                .zip(b_ref.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "GQA vs expanded MHA (causal={causal}) max_diff={max_diff}"
            );
        }
    }
}
