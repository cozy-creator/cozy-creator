//! Unified dense + quantized + fused-prologue + runtime-LoRA [`Linear`] layer (`strassen::nn`).
//!
//! Strictly `#![forbid(unsafe_code)]`: transparently dispatches `cuBLASLt` (BF16/FP16),
//! `int8.convrot` (`linear_int8_best` + fused `CozyInt8Prologue`), `fp8.rowwise` (`linear_fp8`),
//! `w4a8.convrot` (`linear_w4a8` + fused `CozyInt8Prologue`), `nvfp4` (`linear_nvfp4`),
//! `svdq.nvfp4` (`linear_svdq`), bias addition, and active runtime [`crate::v1::adapter::LoraSet`]
//! low-rank deltas without any model-side branching.

#![forbid(unsafe_code)]

use crate::kernels::QuantLane;
use crate::toolkit::quant_cache::{CachedQuantAct, QuantActKey, QuantScheme};
use crate::v1::ctx::StepCtx;
use crate::v1::nn::norm::{LayerNorm, RMSNorm};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::v1::nn::ops::{cat, copy_into};
use crate::v1::nn::ops::{
    GateMode, contiguous, gate_residual_in_place_with_mode, gelu_tanh, silu, situ, swiglu,
    swiglu_split,
};
use crate::v1::tensor::{DType, Tensor};
use crate::v1::weights::{WeightTensor, is_row_concatenable_lane};
use crate::{Error, Result};

use crate::ops::{
    Int8GemmBackend, QuantKernelCapabilities, W4a8ExecPath, select_fp8_gemm_family_for_shape,
    select_int8_gemm_backend, select_w4a8_exec_path,
};
#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CozyInt8Prologue, CuDevicePtr};
#[cfg(feature = "cuda")]
use crate::ops::gpu as gpu_ops;
#[cfg(feature = "cuda")]
use crate::raw_tensor::TensorView;
#[cfg(feature = "cuda")]
use crate::v1::nn::ops::resolve_rows_per_mod;
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalBufSlice, MetalDType};
#[cfg(feature = "metal")]
use crate::v1::nn::ops::to_dtype;

/// Default GEMM tile/cluster config sentinel (`-1`) passed to Cozy's quantized GEMM launchers
/// (`linear_int8_best`, `linear_fp8`, `linear_w4a8`) so each per-SM kernel invokes its shape-aware
/// `choose(M, N, K[, sms])` selector instead of pinning config `0`.
pub const DEFAULT_AUTO_GEMM_CONFIG: i32 = -1;

/// Scratch-allocated INT8 unpacked weight matrix for a [`QuantLane::W4A8ConvRot`] [`Linear`]
/// layer, amortized across multiple chunked invocations within a single [`StepCtx`] scope.
///
/// Allocated strictly inside the caller's scratch scope so it is automatically discarded when the
/// block/phase scope exits and maintains deterministic scratch VAs for CUDA `StepGraph` capture.
/// Holds `None` when the layer is not `W4A8ConvRot` or when the chunk size does not select
/// `W4a8ExecPath::UnpackToInt8`, making callers completely lane-agnostic.
#[derive(Debug)]
pub struct PreparedW4a8Weight {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    weight_name: String,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    out_features: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    in_features: usize,
    levels: Option<Tensor>,
}

impl PreparedW4a8Weight {
    /// Construct an empty (no-op) handle for non-W4A8 layers or single-chunk invocations.
    pub fn none() -> Self {
        Self {
            weight_name: String::new(),
            out_features: 0,
            in_features: 0,
            levels: None,
        }
    }

    /// Whether this handle holds a live pre-unpacked INT8 `[N, K]` weight matrix.
    pub fn is_unpacked(&self) -> bool {
        self.levels.is_some()
    }
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[inline]
fn lane_needs_per_row_scale(lane: QuantLane) -> bool {
    matches!(
        lane,
        QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::W4A8ConvRot
    )
}

/// Validate bound encoded parts for `QuantLane::Fp8Tensorwise`:
/// - stored weight lane MUST be `QuantLane::Fp8Tensorwise` (rejects forcing tensorwise FP8 on
///   BF16 or rowwise FP8 weights);
/// - `"weight"` part MUST be E4M3 (`F8_E4M3` / `fp8_e4m3`, failing loudly on `F8_E5M2`) with
///   shape `[n, k]` and byte length `n * k`;
/// - `"scale"` part MUST be 1-element `F32` (4 B, failing loudly on `BF16`/`F16` or `[N]` scales).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn validate_fp8_tensorwise_parts(
    name: &str,
    stored_lane: QuantLane,
    n: usize,
    k: usize,
    w_dtype: &str,
    w_shape: &[u64],
    w_len: u64,
    s_dtype: &str,
    s_shape: &[u64],
    s_len: u64,
) -> Result<()> {
    if stored_lane != QuantLane::Fp8Tensorwise {
        return Err(Error::Config(format!(
            "CUDA Linear {name:?} Fp8Tensorwise execution requires weight stored in QuantLane::Fp8Tensorwise (got {stored_lane:?})"
        )));
    }
    if !(w_dtype.eq_ignore_ascii_case("f8_e4m3") || w_dtype.eq_ignore_ascii_case("fp8_e4m3")) {
        return Err(Error::Unsupported(format!(
            "CUDA Linear {name:?} Fp8Tensorwise requires E4M3 weight dtype (F8_E4M3/fp8_e4m3), got {w_dtype:?}"
        )));
    }
    let expected_w_len = (n as u64).checked_mul(k as u64).ok_or_else(|| {
        Error::Config(format!(
            "Linear {name:?} Fp8Tensorwise weight size overflow"
        ))
    })?;
    if w_shape != [n as u64, k as u64] || w_len != expected_w_len {
        return Err(Error::Weights(format!(
            "CUDA Linear {name:?} Fp8Tensorwise weight part mismatch: expected shape [{n}, {k}] ({expected_w_len} B), got shape {w_shape:?} ({w_len} B)"
        )));
    }
    if !s_dtype.eq_ignore_ascii_case("f32") {
        return Err(Error::Unsupported(format!(
            "CUDA Linear {name:?} Fp8Tensorwise requires F32 scalar scale dtype, got {s_dtype:?}"
        )));
    }
    let scale_numel = s_shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
    if scale_numel != Some(1) || s_len != 4 {
        return Err(Error::Weights(format!(
            "CUDA Linear {name:?} Fp8Tensorwise requires 1-element F32 scalar scale (4 B), got shape {s_shape:?} ({s_len} B)"
        )));
    }
    Ok(())
}

/// Whether `QuantLane::Fp8Tensorwise` can execute directly via single-row GPU per-tensor
/// activation quantization (`strassen_fp8_quantize` with `m = 1, k = M * K <= 32768`) +
/// `CublasLt::linear_fp8_e4m3` (`SCALAR_32F`), versus broadcasting the scalar weight scale
/// `[1] -> [N]` on GPU into `gpu_ops::linear_fp8` for larger activation tensors.
#[inline]
fn fp8_tensorwise_uses_scalar_cublas(
    m: usize,
    n: usize,
    k: usize,
    out_is_bf16: bool,
    x_is_bf16_or_fp16: bool,
    bias_is_bf16_or_none: bool,
) -> bool {
    m.checked_mul(k)
        .is_some_and(|mk| mk > 0 && mk <= 32_768 && mk.is_multiple_of(16))
        && n > 0
        && n.is_multiple_of(16)
        && k > 0
        && k.is_multiple_of(16)
        && out_is_bf16
        && x_is_bf16_or_fp16
        && bias_is_bf16_or_none
}

/// Optional fused activation/normalization prologue applied immediately before [`Linear`] GEMM.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LinearPrologue<'a> {
    None,
    AdaLnLayerNorm {
        shift: &'a Tensor,
        scale: &'a Tensor,
        eps: f32,
    },
    AdaLnRmsNorm {
        weight: Option<&'a Tensor>,
        shift: &'a Tensor,
        scale: &'a Tensor,
        eps: f32,
    },
    SwiGlu {
        gate_first: bool,
    },
    /// Split SwiGLU (`silu(gate) * up`) where the primary `x` input is `gate` (`[..., K]`) and
    /// `up` is a separate `[..., K]` tensor of identical shape and dtype, fusing directly into
    /// `CozyInt8Prologue::ACT_SWIGLU` (`up != null`) on quantized lanes without materializing an
    /// intermediate `[..., K]` BF16 buffer.
    SwiGluSplit {
        up: &'a Tensor,
    },
    /// Gated SiTU (`(4 * tanh(g/4) * sig(g)) * (25 * tanh(u/25))`) over packed `[..., 2 * K]`
    /// laid out as `[up | gate]` (`up = x[..., :K]`, `gate = x[..., K:]`), matching
    /// `CozyInt8Prologue::ACT_SITU`.
    SiTU,
    GeluTanh,
    Silu,
}

/// Reusable pre-quantized ConvRot-256 INT8 activation (`q_act [M, K] I8`, `act_scales [M] F32`)
/// — and automatically FP8 E4M3 (`fp8`) when sibling linears execute on `Fp8Rowwise` — shared
/// across multiple sibling [`Linear`] projections reading the exact same input activation `x`
/// (e.g. `to_q`/`to_k`/`to_v` or `gate_proj`/`up_proj`), quantizing **once** instead of 2–4×.
///
/// On CPU, BF16, NVFP4, SVDQ, or low-batch `M <= 4` INT8 GEMV shapes, this transparently holds
/// `x` without allocating quantized scratch so sibling [`Linear::forward_prepared`] calls incur
/// zero overhead.
#[derive(Debug, Clone)]
pub struct PreparedInt8Input {
    x: Tensor,
    k: usize,
    write_version: u64,
    q_act: Option<Tensor>,
    act_scales: Option<Tensor>,
    fp8: Option<PreparedFp8Input>,
}

impl PreparedInt8Input {
    /// Pre-quantize `x` via ConvRot-256 FWHT + INT8 scaling once (routed through
    /// `ctx.quant_act_cache()`) when executing on CUDA (or `Engine::dry_run`) with a supported
    /// INT8 GEMM shape (`M > 4` / non-GEMV, `K % 256 == 0`, `K <= 32768`, BF16/FP16).
    /// On CPU or unsupported shapes/lanes, wraps `x` cleanly without INT8 scratch allocation.
    pub fn prepare(ctx: &StepCtx, x: &Tensor) -> Result<Self> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config("PreparedInt8Input requires rank >= 1 input tensor".into()));
        }
        let (k, write_version) = (x.dim(-1)?, x.write_version());
        let m = x.numel() / k;
        let arch = ctx.engine().arch();

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let cuda = ctx.engine().cuda_inner()?;
            if int8_prequant_eligible(arch, x.dtype(), m, k, QuantKernelCapabilities::from_ops(cuda.ops())) {
                let c = quantize_cached_cuda(ctx, cuda, x, m, k, QuantScheme::Int8ConvRot, &LinearPrologue::None, true)?
                    .expect("can_insert=true always materializes");
                return Ok(Self { x: x.clone(), k, write_version, q_act: Some(c.q_act), act_scales: Some(c.act_scales), fp8: None });
            }
            return Ok(Self { x: x.clone(), k, write_version, q_act: None, act_scales: None, fp8: None });
        }

        if ctx.engine().is_dry_run()
            && int8_prequant_eligible(arch, x.dtype(), m, k, QuantKernelCapabilities::for_arch(arch))
        {
            let c = quantize_cached_dry_run(ctx, x, m, k, QuantScheme::Int8ConvRot, &LinearPrologue::None, true)?
                .expect("can_insert=true always materializes");
            return Ok(Self { x: x.clone(), k, write_version, q_act: Some(c.q_act), act_scales: Some(c.act_scales), fp8: None });
        }

        Ok(Self { x: x.clone(), k, write_version, q_act: None, act_scales: None, fp8: None })
    }

    /// Pre-quantize `x` once if and only if at least two sibling `linears` will execute on a
    /// ConvRot-256 INT8 activation lane (`Int8ConvRot` or `W4A8ConvRot`) or FP8 rowwise lane
    /// (`Fp8Rowwise`) on CUDA (or `Engine::dry_run`). When fewer than two siblings share an 8-bit
    /// activation lane (e.g. BF16, NVFP4, or CPU), avoids all scratch allocation and work.
    pub fn for_linears(ctx: &StepCtx, x: &Tensor, linears: &[&Linear]) -> Result<Self> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config(
                "PreparedInt8Input::for_linears requires rank >= 1 input tensor".into(),
            ));
        }
        let k = x.dim(-1)?;

        if ctx.engine().is_cuda() || ctx.engine().is_dry_run() {
            let arch = ctx.engine().arch();
            let policy = ctx.quant_policy();
            let convrot_siblings = linears
                .iter()
                .filter(|lin| {
                    lin.quantizable
                        && lin.in_features == k
                        && matches!(
                            lin.resolved_effective_lane(policy, arch),
                            Some(QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot)
                        )
                })
                .count();
            if convrot_siblings >= 2 {
                return Self::prepare(ctx, x);
            }
            let fp8_siblings = linears
                .iter()
                .filter(|lin| {
                    lin.quantizable
                        && lin.in_features == k
                        && lin.resolved_effective_lane(policy, arch) == Some(QuantLane::Fp8Rowwise)
                })
                .count();
            if fp8_siblings >= 2 {
                let fp8_prep = PreparedFp8Input::for_linears(ctx, x, linears)?;
                let x_kept = fp8_prep.tensor().clone();
                return Ok(Self {
                    x: x_kept,
                    k,
                    write_version: x.write_version(),
                    q_act: None,
                    act_scales: None,
                    fp8: if fp8_prep.is_prequantized() {
                        Some(fp8_prep)
                    } else {
                        None
                    },
                });
            }
            return Ok(Self {
                x: x.clone(),
                k,
                write_version: x.write_version(),
                q_act: None,
                act_scales: None,
                fp8: None,
            });
        }

        Ok(Self {
            x: x.clone(),
            k,
            write_version: x.write_version(),
            q_act: None,
            act_scales: None,
            fp8: None,
        })
    }

    /// Underlying activation tensor `[..., K]`.
    #[inline]
    pub fn tensor(&self) -> &Tensor {
        &self.x
    }

    /// Input feature width `K`.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.k
    }

    /// Whether pre-quantized INT8 or FP8 `(q_act, act_scales)` buffers were materialized for reuse.
    #[inline]
    pub fn is_prequantized(&self) -> bool {
        (self.q_act.is_some() && self.act_scales.is_some())
            || self.fp8.as_ref().is_some_and(PreparedFp8Input::is_prequantized)
    }
}

/// Reusable pre-quantized rowwise FP8 E4M3 activation (`q_act [M, K] Fp8E4m3`,
/// `act_scales [M] F32`) shared across multiple sibling `Fp8Rowwise` [`Linear`] projections
/// reading the same input activation `x` (e.g. `to_q`/`to_k`/`to_v` or `gate_proj`/`up_proj`),
/// running per-row E4M3 quantization **once** instead of 2–4× (`quantize_once`).
///
/// On CPU, non-FP8 lanes, or unsupported shapes (`K % 16 != 0` / `K > 32768`), transparently holds
/// `x` without allocating FP8 scratch so sibling [`Linear::forward_prepared_fp8`] calls incur zero
/// overhead.
#[derive(Debug, Clone)]
pub struct PreparedFp8Input {
    x: Tensor,
    k: usize,
    write_version: u64,
    q_act: Option<Tensor>,
    act_scales: Option<Tensor>,
}

impl PreparedFp8Input {
    /// Pre-quantize `x` to rowwise FP8 E4M3 once (routed through `ctx.quant_act_cache()`) when
    /// executing on CUDA (or `Engine::dry_run`) with an FP8-capable architecture
    /// (`Sm89`/`Sm90`/`Sm100`/`Sm103`/`Sm120`/`Sm121`), `K % 16 == 0`, `K <= 32768`, and
    /// BF16/FP16 input.
    pub fn prepare(ctx: &StepCtx, x: &Tensor) -> Result<Self> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config("PreparedFp8Input requires rank >= 1 input tensor".into()));
        }
        let (k, write_version) = (x.dim(-1)?, x.write_version());
        let m = x.numel() / k;
        let arch = ctx.engine().arch();

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let cuda = ctx.engine().cuda_inner()?;
            if fp8_prequant_eligible(arch, x.dtype(), m, 2048, k, cuda.ops().has_fp8_gemm(), cuda.ops().has_fp8_quantize()) {
                let c = quantize_cached_cuda(ctx, cuda, x, m, k, QuantScheme::Fp8Rowwise, &LinearPrologue::None, true)?
                    .expect("can_insert=true always materializes");
                return Ok(Self { x: x.clone(), k, write_version, q_act: Some(c.q_act), act_scales: Some(c.act_scales) });
            }
            return Ok(Self { x: x.clone(), k, write_version, q_act: None, act_scales: None });
        }

        if ctx.engine().is_dry_run()
            && fp8_prequant_eligible(arch, x.dtype(), m, 2048, k, arch.spec().has_fp8_tc, true)
        {
            let c = quantize_cached_dry_run(ctx, x, m, k, QuantScheme::Fp8Rowwise, &LinearPrologue::None, true)?
                .expect("can_insert=true always materializes");
            return Ok(Self { x: x.clone(), k, write_version, q_act: Some(c.q_act), act_scales: Some(c.act_scales) });
        }

        Ok(Self { x: x.clone(), k, write_version, q_act: None, act_scales: None })
    }

    /// Pre-quantize `x` once to FP8 E4M3 if and only if at least two sibling `linears` will
    /// execute on `QuantLane::Fp8Rowwise` on CUDA (or `Engine::dry_run`).
    pub fn for_linears(ctx: &StepCtx, x: &Tensor, linears: &[&Linear]) -> Result<Self> {
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(Error::Config(
                "PreparedFp8Input::for_linears requires rank >= 1 input tensor".into(),
            ));
        }
        let k = x.dim(-1)?;

        if ctx.engine().is_cuda() || ctx.engine().is_dry_run() {
            let arch = ctx.engine().arch();
            let policy = ctx.quant_policy();
            let fp8_siblings = linears
                .iter()
                .filter(|lin| {
                    lin.quantizable
                        && lin.in_features == k
                        && lin.resolved_effective_lane(policy, arch) == Some(QuantLane::Fp8Rowwise)
                })
                .count();
            if fp8_siblings >= 2 {
                return Self::prepare(ctx, x);
            }
            return Ok(Self {
                x: x.clone(),
                k,
                write_version: x.write_version(),
                q_act: None,
                act_scales: None,
            });
        }

        Ok(Self {
            x: x.clone(),
            k,
            write_version: x.write_version(),
            q_act: None,
            act_scales: None,
        })
    }

    /// Underlying activation tensor `[..., K]`.
    #[inline]
    pub fn tensor(&self) -> &Tensor {
        &self.x
    }

    /// Input feature width `K`.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.k
    }

    /// Whether FP8 E4M3 `(q_act, act_scales)` buffers were materialized for reuse.
    #[inline]
    pub fn is_prequantized(&self) -> bool {
        self.q_act.is_some() && self.act_scales.is_some()
    }
}

/// Unified linear projection `[..., in_features] -> [..., out_features]` supporting dense BF16/FP16,
/// quantized INT8 ConvRot / FP8 rowwise / NVFP4 SVDQ, fused [`LinearPrologue`], and runtime LoRAs.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: WeightTensor,
    pub bias: Option<WeightTensor>,
    pub in_features: usize,
    pub out_features: usize,
    pub quantizable: bool,
    pub lora_target: String,
}

impl Linear {
    /// Canonical `StepVerifier` / `DryRunTape` op name for this [`Linear`].
    #[inline]
    fn verified_op_name(&self) -> &'static str {
        if self.quantizable && !matches!(self.weight.lane, QuantLane::Bf16 | QuantLane::Fp16) {
            "linear_quant"
        } else {
            "linear"
        }
    }

    /// Canonical module name used for [`crate::v1::adapter::LoraSet`] lookup.
    #[inline]
    pub fn name(&self) -> &str {
        &self.lora_target
    }

    /// Return every canonical `(lora_target, out_features)` slice covered by this [`Linear`].
    ///
    /// For a standard `Linear`, returns `[(self.name(), self.out_features)]`. For a load-time
    /// row-concatenated `Linear` built via [`crate::v1::weights::WeightLoader::linear_concat_rows`],
    /// returns each constituent member's `(lora_target, out_features)` in declaration order.
    pub fn lora_targets(&self) -> Vec<(&str, usize)> {
        if let Some(info) = self.weight.concat_info() {
            info.members
                .iter()
                .map(|m| (m.lora_target.as_str(), m.out_features))
                .collect()
        } else {
            vec![(self.name(), self.out_features)]
        }
    }

    /// Full checkpoint weight key (e.g. `"transformer_blocks.0.attn.to_q.weight"`).
    #[inline]
    pub fn weight_key(&self) -> &str {
        &self.weight.key
    }

    /// Returns `true` if `loras` contains any active, NOT-YET-BAKED deltas targeting this
    /// [`Linear`] (or any constituent member of a row-concatenated [`Linear`]).
    ///
    /// Once adapters have been eagerly baked and marked on `loras` (via
    /// [`crate::v1::adapter::LoraSet::mark_baked`] / `with_baked_modules` / `with_all_baked`),
    /// this returns `false` so fused prequantized FP8/INT8 and CUTLASS EVT paths stay 100%
    /// eligible with zero runtime LoRA GEMMs.
    pub fn has_active_loras(&self, loras: &crate::v1::adapter::LoraSet) -> bool {
        if let Some(info) = self.weight.concat_info() {
            info.members
                .iter()
                .any(|m| loras.has_unbaked_deltas_for(&m.lora_target))
        } else {
            loras.has_unbaked_deltas_for(self.name())
        }
    }

    /// Resolve a copy-on-write quantized baked weight overlay (`Fp8Rowwise`, `Int8ConvRot`,
    /// `Nvfp4`) when `self.has_active_loras(s.loras())` is `true` and `choose_lora_execution_mode`
    /// selects [`crate::v1::adapter::LoraExecutionMode::EagerBake`].
    ///
    /// Base `varena` weight regions are NEVER mutated in place; reverting on LoRA change or clear
    /// is O(1) lossless with zero ULP drift. All bound weight groups bake into `varena::Region`
    /// CoW `BakedBlockOverlay`s (evicting shadowed base slabs immediately for `~0 B` net extra
    /// VRAM) so `resolve_va` / `resolve_weight_part_va` already return the baked VAs directly.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_baked_quant_vas_cuda(
        &self,
        s: &StepCtx,
        cuda: &crate::v1::engine::CudaEngineInner,
        effective_lane: QuantLane,
        src_w_va: CuDevicePtr,
        src_s_va: CuDevicePtr,
        src_s2_va: Option<CuDevicePtr>,
        _n: usize,
        _k: usize,
    ) -> Result<Option<(CuDevicePtr, CuDevicePtr, Option<CuDevicePtr>)>> {
        if !self.has_active_loras(s.loras()) {
            return Ok(None);
        }
        let support = cuda.ops().quant_bake_support(true);
        let mode = crate::v1::adapter::choose_lora_execution_mode(
            effective_lane,
            s.loras().has_dora(),
            cuda.planned_denoise_steps(),
            1,
            support,
        );
        if mode != crate::v1::adapter::LoraExecutionMode::EagerBake {
            return Ok(None);
        }
        let loras = s.loras();
        let all_active_baked = if let Some(info) = self.weight.concat_info() {
            info.members.iter().all(|m| {
                !loras.has_unbaked_deltas_for(&m.lora_target)
                    || cuda.is_tensor_baked_in_group(
                        &m.weight.group,
                        &m.weight.key,
                        effective_lane,
                        loras,
                    )
            })
        } else {
            cuda.is_tensor_baked_in_group(
                &self.weight.group,
                self.weight_key(),
                effective_lane,
                loras,
            )
        };
        if all_active_baked {
            // `resolve_va` / `resolve_weight_part_va` already resolved `(src_w_va, src_s_va,
            // src_s2_va)` into the active CoW `varena::Region` `BakedBlockOverlay`.
            return Ok(Some((src_w_va, src_s_va, src_s2_va)));
        }
        Ok(None)
    }

    fn resolved_effective_lane(
        &self,
        policy: &crate::v1::adapter::QuantPolicy,
        arch: crate::kernels::SmArch,
    ) -> Option<QuantLane> {
        if !self.quantizable {
            return Some(QuantLane::Bf16);
        }
        if let Some(info) = self.weight.concat_info() {
            if !info.is_packed || info.members.is_empty() {
                return None;
            }
            let first = policy.resolve_lane(&info.members[0].weight.key, info.members[0].weight.lane, arch);
            if !is_row_concatenable_lane(first) {
                return None;
            }
            if info
                .members
                .iter()
                .all(|m| policy.resolve_lane(&m.weight.key, m.weight.lane, arch) == first)
            {
                Some(first)
            } else {
                None
            }
        } else {
            Some(policy.resolve_lane(self.weight_key(), self.weight.lane, arch))
        }
    }

    #[cfg(feature = "cuda")]
    fn resolve_weight_and_scale_vas_cuda(
        &self,
        cuda: &crate::v1::engine::CudaEngineInner,
        effective_lane: QuantLane,
    ) -> Result<Option<(CuDevicePtr, Option<CuDevicePtr>)>> {
        let needs_scale = lane_needs_per_row_scale(effective_lane);
        let Some(info) = self.weight.concat_info() else {
            let w_va = cuda.resolve_va(self.weight.as_tensor())?;
            let ws_va = if needs_scale {
                Some(cuda.resolve_weight_part_va(&self.weight, "scale")?)
            } else {
                None
            };
            return Ok(Some((w_va, ws_va)));
        };

        if !info.is_packed || !is_row_concatenable_lane(effective_lane) || info.members.is_empty() {
            return Ok(None);
        }

        let base_w_va = cuda.resolve_va(info.members[0].weight.as_tensor())?;
        let mut expected_w_va = base_w_va;
        for member in &info.members {
            let va = cuda.resolve_va(member.weight.as_tensor())?;
            if va != expected_w_va {
                return Ok(None);
            }
            let elem_bytes = if needs_scale {
                1usize
            } else {
                member.weight.dtype.byte_size()
            };
            let step = (member.out_features * self.in_features * elem_bytes) as u64;
            expected_w_va = expected_w_va.saturating_add(step);
        }

        if needs_scale {
            let base_s_va = cuda.resolve_weight_part_va(&info.members[0].weight, "scale")?;
            let mut expected_s_va = base_s_va;
            for member in &info.members {
                let s_va = cuda.resolve_weight_part_va(&member.weight, "scale")?;
                if s_va != expected_s_va {
                    return Ok(None);
                }
                expected_s_va = expected_s_va.saturating_add((member.out_features * 4) as u64);
            }
            Ok(Some((base_w_va, Some(base_s_va))))
        } else {
            Ok(Some((base_w_va, None)))
        }
    }

    /// Execute `[..., in_features] -> [..., out_features]` into a newly allocated scratch tensor.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        self.forward_with_prologue(ctx, x, LinearPrologue::None)
    }

    /// Execute `[..., in_features] -> [..., out_features]` directly into caller-provided `out`.
    pub fn forward_into(&self, ctx: &StepCtx, x: &Tensor, out: &mut Tensor) -> Result<()> {
        self.forward_with_prologue_into(ctx, x, LinearPrologue::None, out)
    }

    /// Prepare a shared ConvRot-256 INT8 activation once for multiple sibling [`Linear`] layers
    /// reading the same input `x` (e.g. `to_q`/`to_k`/`to_v` or `gate`/`up`).
    pub fn prepare_int8_input(
        ctx: &StepCtx,
        x: &Tensor,
        siblings: &[&Linear],
    ) -> Result<PreparedInt8Input> {
        PreparedInt8Input::for_linears(ctx, x, siblings)
    }

    /// Prepare a shared rowwise FP8 E4M3 activation once for multiple sibling `Fp8Rowwise`
    /// [`Linear`] layers reading the same input `x` (e.g. `to_q`/`to_k`/`to_v` or `gate`/`up`).
    pub fn prepare_fp8_input(
        ctx: &StepCtx,
        x: &Tensor,
        siblings: &[&Linear],
    ) -> Result<PreparedFp8Input> {
        PreparedFp8Input::for_linears(ctx, x, siblings)
    }

    /// Execute `[..., in_features] -> [..., out_features]` reusing a [`PreparedFp8Input`]
    /// (skipping redundant per-row E4M3 quantization on `Fp8Rowwise`).
    pub fn forward_prepared_fp8(
        &self,
        ctx: &StepCtx,
        prepared: &PreparedFp8Input,
    ) -> Result<Tensor> {
        prepared.x.validate_live()?;
        let out_shape = self.validated_out_shape(&prepared.x, &LinearPrologue::None)?;
        ctx.scoped_out(out_shape, prepared.x.dtype(), |s, out| {
            self.forward_prepared_fp8_into(s, prepared, out)
        })
    }

    /// Execute `[..., in_features] -> [..., out_features]` into caller-provided `out`, reusing a
    /// [`PreparedFp8Input`] when available.
    pub fn forward_prepared_fp8_into(
        &self,
        ctx: &StepCtx,
        prepared: &PreparedFp8Input,
        out: &mut Tensor,
    ) -> Result<()> {
        prepared.x.validate_live()?;
        out.validate_live()?;
        let expected_out = self.validated_out_shape(&prepared.x, &LinearPrologue::None)?;
        if out.shape() != expected_out.as_slice() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prepared_fp8_into output shape mismatch: expected {:?}, got {:?}",
                self.name(),
                expected_out.as_slice(),
                out.shape()
            )));
        }
        if out.dtype() != prepared.x.dtype() {
            return Err(Error::Config(format!(
                "Linear {:?} dtype mismatch: x={}, out={}",
                self.name(),
                prepared.x.dtype(),
                out.dtype()
            )));
        }

        if prepared.write_version == prepared.x.write_version()
            && let (Some(q_act), Some(act_scales)) = (&prepared.q_act, &prepared.act_scales)
            && q_act.is_live()
            && act_scales.is_live()
        {
            let arch = ctx.engine().arch();
            if self.resolved_effective_lane(ctx.quant_policy(), arch) == Some(QuantLane::Fp8Rowwise)
            {
                #[cfg(feature = "cuda")]
                if ctx.engine().is_cuda() {
                    let _verify = ctx.enter_verified_op(self.verified_op_name(), &[out]);
                    return self.forward_prepared_fp8_cuda_into(
                        ctx,
                        &prepared.x,
                        q_act,
                        act_scales,
                        out,
                    );
                }
                if ctx.engine().is_dry_run() {
                    let cached = (
                        QuantLane::Fp8Rowwise,
                        CachedQuantAct::new(
                            q_act.clone(),
                            act_scales.clone(),
                            q_act.scratch_epoch(),
                            prepared.x.scratch_epoch(),
                        ),
                    );
                    return self.forward_with_prologue_w4a8_into_inner(
                        ctx,
                        &prepared.x,
                        LinearPrologue::None,
                        None,
                        Some(&cached),
                        out,
                    );
                }
            }
        }

        self.forward_into(ctx, &prepared.x, out)
    }

    /// Returns `true` when this [`Linear`] executes on CUDA `QuantLane::Fp8Rowwise` with a shape
    /// supported by `linear_fp8_prepared`, has a sidecar exporting `strassen_fused_blocks` (`cr-370`
    /// FP8), and has NO active runtime LoRAs that require an unquantized BF16 input activation.
    #[inline]
    pub fn accepts_prequantized_fp8_only(&self, ctx: &StepCtx, rows: usize) -> bool {
        if !self.quantizable
            || rows == 0
            || self.in_features == 0
            || !self.in_features.is_multiple_of(16)
            || self.in_features > 32_768
            || self.has_active_loras(ctx.loras())
        {
            return false;
        }
        let arch = ctx.engine().arch();
        if self.resolved_effective_lane(ctx.quant_policy(), arch) != Some(QuantLane::Fp8Rowwise) {
            return false;
        }
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda()
            && let Ok(cuda) = ctx.engine().cuda_inner()
        {
            return cuda.ops().has_fused_blocks()
                && select_fp8_gemm_family_for_shape(arch, cuda.ops().has_fp8_gemm(), rows, self.out_features).is_some()
                && self.resolve_weight_and_scale_vas_cuda(cuda, QuantLane::Fp8Rowwise).ok().flatten().is_some_and(|(_, ws)| ws.is_some());
        }
        ctx.engine().is_dry_run()
            && select_fp8_gemm_family_for_shape(arch, arch.spec().has_fp8_tc, rows, self.out_features).is_some()
    }

    /// Execute `[..., in_features] -> [..., out_features]` directly from pre-quantized rowwise FP8
    /// E4M3 activations `(q_act, act_scales)` (e.g. produced by
    /// [`RMSNorm::forward_residual_adaln_fp8`]) without requiring an unquantized BF16 input buffer.
    ///
    /// Callers MUST gate with [`Self::accepts_prequantized_fp8_only`]: returns an error if active
    /// runtime LoRAs are attached or if the linear is not executing on CUDA `Fp8Rowwise`.
    pub fn forward_prequantized_fp8_into(
        &self,
        ctx: &StepCtx,
        q_act: &Tensor,
        act_scales: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        q_act.validate_live()?;
        act_scales.validate_live()?;
        out.validate_live()?;
        if q_act.dtype() != DType::Fp8E4m3 {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prequantized_fp8_into requires Fp8E4m3 q_act (got {})",
                self.name(),
                q_act.dtype()
            )));
        }
        if act_scales.dtype() != DType::F32 {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prequantized_fp8_into requires F32 act_scales (got {})",
                self.name(),
                act_scales.dtype()
            )));
        }
        if !q_act.is_contiguous() || !act_scales.is_contiguous() || !out.is_contiguous() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prequantized_fp8_into requires contiguous q_act, act_scales, and out",
                self.name()
            )));
        }
        let expected_out = self.validated_out_shape(q_act, &LinearPrologue::None)?;
        if out.shape() != expected_out.as_slice() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prequantized_fp8_into output shape mismatch: expected {:?}, got {:?}",
                self.name(),
                expected_out.as_slice(),
                out.shape()
            )));
        }
        let k = self.in_features;
        let n = self.out_features;
        let m = out.numel() / n;
        if act_scales.numel() != m {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prequantized_fp8_into act_scales numel {} != rows {m}",
                self.name(),
                act_scales.numel()
            )));
        }

        let _verify = ctx.enter_verified_op("linear_quant", &[out]);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if self.has_active_loras(ctx.loras()) {
                return Err(Error::Unsupported(format!(
                    "Linear {:?} forward_prequantized_fp8_into cannot apply runtime LoRAs without BF16 input; gate with accepts_prequantized_fp8_only",
                    self.name()
                )));
            }
            let cuda = ctx.engine().cuda_inner()?;
            let arch = ctx.engine().arch();
            if self.resolved_effective_lane(ctx.quant_policy(), arch) != Some(QuantLane::Fp8Rowwise)
            {
                return Err(Error::Unsupported(format!(
                    "Linear {:?} forward_prequantized_fp8_into requires Fp8Rowwise lane",
                    self.name()
                )));
            }
            let Some((w_va, Some(ws_va))) =
                self.resolve_weight_and_scale_vas_cuda(cuda, QuantLane::Fp8Rowwise)?
            else {
                return Err(Error::Unsupported(format!(
                    "Linear {:?} forward_prequantized_fp8_into missing Fp8Rowwise weight/scale",
                    self.name()
                )));
            };
            let bias_view = match &self.bias {
                Some(b) => Some(TensorView::new(
                    cuda.resolve_va(b.as_tensor())?,
                    b.dtype,
                    vec![n],
                )?),
                None => None,
            };
            let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
            let q_view = TensorView::new(cuda.resolve_va(q_act)?, DType::Fp8E4m3, vec![m, k])?;
            let as_view = TensorView::new(cuda.resolve_va(act_scales)?, DType::F32, vec![m])?;
            let w_view = TensorView::new(w_va, DType::Fp8E4m3, vec![n, k])?;
            let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
            gpu_ops::linear_fp8_prepared(
                cuda.cublas(),
                cuda.ops(),
                arch,
                &q_view,
                &as_view,
                &w_view,
                &ws_view,
                bias_view.as_ref(),
                &out_view,
                ctx.engine().sm_count(),
                DEFAULT_AUTO_GEMM_CONFIG,
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
            return Ok(());
        }

        if ctx.record_dry_run_op("linear_quant", &[q_act, act_scales], &[out], None) { return Ok(()); }
        let _ = (k, m);
        Err(Error::Unsupported(format!(
            "Linear {:?} forward_prequantized_fp8_into requires CUDA",
            self.name()
        )))
    }

    /// Execute `[..., in_features] -> [..., out_features]` reusing a [`PreparedInt8Input`]
    /// (skipping redundant ConvRot-256 FWHT + INT8 quantization on `Int8ConvRot`/`W4A8ConvRot`
    /// and redundant rowwise FP8 quantization on `Fp8Rowwise`).
    pub fn forward_prepared(
        &self,
        ctx: &StepCtx,
        prepared: &PreparedInt8Input,
    ) -> Result<Tensor> {
        prepared.x.validate_live()?;
        let out_shape = self.validated_out_shape(&prepared.x, &LinearPrologue::None)?;
        ctx.scoped_out(out_shape, prepared.x.dtype(), |s, out| {
            self.forward_prepared_into(s, prepared, out)
        })
    }

    /// Execute `[..., in_features] -> [..., out_features]` into caller-provided `out`, reusing a
    /// [`PreparedInt8Input`] when available.
    pub fn forward_prepared_into(
        &self,
        ctx: &StepCtx,
        prepared: &PreparedInt8Input,
        out: &mut Tensor,
    ) -> Result<()> {
        prepared.x.validate_live()?;
        out.validate_live()?;
        let expected_out = self.validated_out_shape(&prepared.x, &LinearPrologue::None)?;
        if out.shape() != expected_out.as_slice() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_prepared_into output shape mismatch: expected {:?}, got {:?}",
                self.name(),
                expected_out.as_slice(),
                out.shape()
            )));
        }
        if out.dtype() != prepared.x.dtype() {
            return Err(Error::Config(format!(
                "Linear {:?} dtype mismatch: x={}, out={}",
                self.name(),
                prepared.x.dtype(),
                out.dtype()
            )));
        }

        if prepared.write_version == prepared.x.write_version() {
            if let Some(fp8_prep) = &prepared.fp8 {
                return self.forward_prepared_fp8_into(ctx, fp8_prep, out);
            }
            if let (Some(q_act), Some(act_scales)) = (&prepared.q_act, &prepared.act_scales)
                && q_act.is_live()
                && act_scales.is_live()
            {
                let arch = ctx.engine().arch();
                if let Some(effective_lane) = self.resolved_effective_lane(ctx.quant_policy(), arch)
                    && matches!(
                        effective_lane,
                        QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot
                    )
                {
                    #[cfg(feature = "cuda")]
                    if ctx.engine().is_cuda() {
                        let _verify = ctx.enter_verified_op(self.verified_op_name(), &[out]);
                        return self.forward_prepared_cuda_into(
                            ctx,
                            &prepared.x,
                            q_act,
                            act_scales,
                            effective_lane,
                            None,
                            out,
                        );
                    }
                    if ctx.engine().is_dry_run() {
                        let cached = (
                            effective_lane,
                            CachedQuantAct::new(
                                q_act.clone(),
                                act_scales.clone(),
                                q_act.scratch_epoch(),
                                prepared.x.scratch_epoch(),
                            ),
                        );
                        return self.forward_with_prologue_w4a8_into_inner(
                            ctx,
                            &prepared.x,
                            LinearPrologue::None,
                            None,
                            Some(&cached),
                            out,
                        );
                    }
                }
            }
        }

        self.forward_into(ctx, &prepared.x, out)
    }

    /// Execute fused packed SwiGLU (`silu(gate) * up`) prologue + linear projection over `[..., 2 * K]`.
    /// When `gate_first == false` (`[up | gate]`), fuses directly into `CozyInt8Prologue::ACT_SWIGLU`
    /// on quantized lanes.
    pub fn forward_with_swiglu_prologue(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        gate_first: bool,
    ) -> Result<Tensor> {
        self.forward_with_prologue(ctx, x, LinearPrologue::SwiGlu { gate_first })
    }

    /// Execute fused packed SwiGLU prologue + linear projection directly into `out`.
    pub fn forward_with_swiglu_prologue_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        gate_first: bool,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_with_prologue_into(ctx, x, LinearPrologue::SwiGlu { gate_first }, out)
    }

    /// Execute fused split SwiGLU (`silu(gate) * up`) + linear projection over separate `[..., K]`
    /// `gate` and `up` tensors, fusing directly into `CozyInt8Prologue::ACT_SWIGLU` (`up != null`)
    /// on quantized lanes without materializing an intermediate `[..., K]` BF16 buffer.
    pub fn forward_swiglu_split(
        &self,
        ctx: &StepCtx,
        gate: &Tensor,
        up: &Tensor,
    ) -> Result<Tensor> {
        self.forward_with_prologue(ctx, gate, LinearPrologue::SwiGluSplit { up })
    }

    /// Execute fused split SwiGLU (`silu(gate) * up`) + linear projection directly into `out`.
    pub fn forward_swiglu_split_into(
        &self,
        ctx: &StepCtx,
        gate: &Tensor,
        up: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_with_prologue_into(ctx, gate, LinearPrologue::SwiGluSplit { up }, out)
    }

    /// Pre-unpack a [`QuantLane::W4A8ConvRot`] weight into caller-scoped INT8 `[N, K]` scratch
    /// once so chunked loops (such as H3's 14-chunk FFN) reuse the unpacked matrix across every
    /// chunk instead of re-unpacking 147 MiB per chunk.
    ///
    /// Returns [`PreparedW4a8Weight::none()`] cleanly on non-CUDA engines, non-W4A8 lanes,
    /// row-concatenated weights, or when `chunk_rows` does not select `UnpackToInt8`.
    pub fn prepare_w4a8_weight(
        &self,
        ctx: &StepCtx,
        chunk_rows: usize,
    ) -> Result<PreparedW4a8Weight> {
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() && self.weight.concat_info().is_none() {
            let arch = ctx.engine().arch();
            if self.resolved_effective_lane(ctx.quant_policy(), arch)
                == Some(QuantLane::W4A8ConvRot)
            {
                let k = self.in_features;
                let n = self.out_features;
                if k.is_multiple_of(256) && n >= 8 && n.is_multiple_of(8) {
                    let cuda = ctx.engine().cuda_inner()?;
                    let caps = QuantKernelCapabilities::from_ops(cuda.ops());
                    if matches!(
                        select_w4a8_exec_path(
                            arch,
                            chunk_rows,
                            k,
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.ops().has_w4a8_unpack(),
                            caps,
                        ),
                        Some(W4a8ExecPath::UnpackToInt8(_))
                    ) {
                        let levels = ctx.alloc([n, k], DType::I8)?;
                        // Resolve all VAs strictly after `ctx.alloc`.
                        let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                        let gs_va = cuda.resolve_weight_part_va(&self.weight, "group_scale")?;
                        let cb_va = cuda.resolve_weight_part_va(&self.weight, "codebook").ok();
                        let levels_va = cuda.resolve_va(&levels)?;
                        let n_i32 = i32::try_from(n)
                            .map_err(|_| Error::Config(format!("n={n} exceeds i32::MAX")))?;
                        let k_i32 = i32::try_from(k)
                            .map_err(|_| Error::Config(format!("k={k} exceeds i32::MAX")))?;
                        cuda.ops().w4a8_unpack(
                            w_va,
                            gs_va,
                            cb_va,
                            levels_va,
                            n_i32,
                            k_i32,
                            ctx.engine().sm_count(),
                            cuda.compute_stream(),
                        )?;
                        return Ok(PreparedW4a8Weight {
                            weight_name: self.name().to_owned(),
                            out_features: n,
                            in_features: k,
                            levels: Some(levels),
                        });
                    }
                }
            }
        }
        if ctx.engine().is_dry_run() && self.weight.concat_info().is_none() {
            let arch = ctx.engine().arch();
            if self.resolved_effective_lane(ctx.quant_policy(), arch)
                == Some(QuantLane::W4A8ConvRot)
            {
                let k = self.in_features;
                let n = self.out_features;
                if k.is_multiple_of(256)
                    && n >= 8
                    && n.is_multiple_of(8)
                    && matches!(
                        select_w4a8_exec_path(
                            arch,
                            chunk_rows,
                            k,
                            DEFAULT_AUTO_GEMM_CONFIG,
                            arch.spec().has_int8_tc,
                            QuantKernelCapabilities::for_arch(arch),
                        ),
                        Some(W4a8ExecPath::UnpackToInt8(_))
                    )
                {
                    let levels = ctx.alloc([n, k], DType::I8)?;
                    return Ok(PreparedW4a8Weight {
                        weight_name: self.name().to_owned(),
                        out_features: n,
                        in_features: k,
                        levels: Some(levels),
                    });
                }
            }
        }
        Ok(PreparedW4a8Weight::none())
    }

    /// Execute linear projection reusing an optional pre-unpacked [`PreparedW4a8Weight`].
    pub fn forward_with_w4a8(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        w4a8: &PreparedW4a8Weight,
    ) -> Result<Tensor> {
        self.forward_with_prologue_w4a8(ctx, x, LinearPrologue::None, Some(w4a8))
    }

    /// Execute fused packed SwiGLU prologue + linear projection reusing an optional pre-unpacked
    /// [`PreparedW4a8Weight`].
    pub fn forward_with_swiglu_prologue_w4a8(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        gate_first: bool,
        w4a8: &PreparedW4a8Weight,
    ) -> Result<Tensor> {
        self.forward_with_prologue_w4a8(
            ctx,
            x,
            LinearPrologue::SwiGlu { gate_first },
            Some(w4a8),
        )
    }

    /// Execute fused prologue + linear projection into a newly allocated scratch tensor,
    /// optionally reusing a pre-unpacked [`PreparedW4a8Weight`].
    pub fn forward_with_prologue_w4a8(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        w4a8: Option<&PreparedW4a8Weight>,
    ) -> Result<Tensor> {
        x.validate_live()?;
        let out_shape = self.validated_out_shape(x, &prologue)?;
        let cached = self.try_prepare_quant_act_cached(ctx, x, &prologue)?;
        ctx.scoped_out(out_shape, x.dtype(), |s, out| {
            self.forward_with_prologue_w4a8_into_inner(s, x, prologue, w4a8, cached.as_ref(), out)
        })
    }

    /// Whether this [`Linear`] executes as a single contiguous unquantized BF16 weight with no
    /// active runtime LoRA deltas (eligible for grouped BF16 MoE GEMM dispatch).
    #[inline]
    pub fn is_unquantized_bf16_no_lora(&self, ctx: &StepCtx) -> bool {
        if self.weight.dtype != DType::Bf16
            || self.weight.concat_info().is_some()
            || self.bias.as_ref().is_some_and(|b| b.dtype != DType::Bf16)
            || self.has_active_loras(ctx.loras())
        {
            return false;
        }
        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            let arch = ctx.engine().arch();
            return self.resolved_effective_lane(ctx.quant_policy(), arch) == Some(QuantLane::Bf16);
        }
        true
    }

    /// Whether this [`Linear`] can execute its FP8 E4M3 rowwise GEMM + residual/gate epilogue
    /// via the native CUTLASS 4.x `sm_120a` EVT kernel (`strassen_cutlass_fp8_gemm_evt_res_gate_sm120`)
    /// for `(rows, out_dtype)`.
    #[inline]
    pub fn can_use_cutlass_evt_sm120(
        &self,
        ctx: &StepCtx,
        rows: usize,
        out_dtype: DType,
    ) -> bool {
        #[cfg(feature = "cuda")]
        {
            if !ctx.engine().is_cuda() {
                return false;
            }
            let arch = ctx.engine().arch();
            if !matches!(
                arch,
                crate::kernels::SmArch::Sm120 | crate::kernels::SmArch::Sm121
            ) {
                return false;
            }
            let Ok(cuda) = ctx.engine().cuda_inner() else {
                return false;
            };
            if !cuda.ops().has_cutlass_fp8_gemm_evt_sm120() || !cuda.ops().has_fp8_quantize() {
                return false;
            }
            if self.resolved_effective_lane(ctx.quant_policy(), arch) != Some(QuantLane::Fp8Rowwise)
            {
                return false;
            }
            if self.has_active_loras(ctx.loras()) {
                return false;
            }
            if !matches!(out_dtype, DType::Bf16 | DType::Fp16) {
                return false;
            }
            if self.bias.as_ref().is_some_and(|b| b.dtype != out_dtype) {
                return false;
            }
            let k = self.in_features;
            let n = self.out_features;
            rows >= 16
                && k > 0
                && k.is_multiple_of(16)
                && k <= 32_768
                && n > 0
                && n.is_multiple_of(16)
                && rows <= i32::MAX as usize
                && k <= i32::MAX as usize
                && n <= i32::MAX as usize
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (ctx, rows, out_dtype);
            false
        }
    }

    /// Execute `residual_in_out += gate_eff * (x @ W^T + bias?)` in-place, fusing the residual
    /// addition and optional per-channel `[N]` linear or `tanh` gate directly into the CUTLASS 4.x
    /// `sm_120a` FP8 rowwise EVT epilogue when eligible, and falling back cleanly to
    /// `self.forward` + [`gate_residual_in_place_with_mode`] on every other GPU, lane, or shape.
    pub fn forward_residual_gate_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        residual_in_out: &mut Tensor,
    ) -> Result<()> {
        self.forward_with_prologue_residual_gate_into(
            ctx,
            x,
            LinearPrologue::None,
            gate,
            gate_mode,
            residual_in_out,
        )
    }

    /// Execute `residual_in_out += gate_eff * (prologue(x) @ W^T + bias?)` in-place, fusing BOTH
    /// supported activation prologues (into `fp8_quantize`) AND residual+gate epilogue (into
    /// `strassen_cutlass_fp8_gemm_evt_res_gate_sm120`) on `sm_120`/`sm_121` FP8 rowwise lanes,
    /// with an exact fallback to `self.forward_with_prologue` + [`gate_residual_in_place_with_mode`].
    pub fn forward_with_prologue_residual_gate_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        residual_in_out: &mut Tensor,
    ) -> Result<()> {
        x.validate_live()?;
        residual_in_out.validate_live()?;
        if let Some(g) = gate {
            g.validate_live()?;
        }
        let expected_out = self.validated_out_shape(x, &prologue)?;
        if residual_in_out.shape() != expected_out.as_slice() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_residual_gate_into residual shape mismatch: expected {:?}, got {:?}",
                self.name(),
                expected_out.as_slice(),
                residual_in_out.shape()
            )));
        }
        if residual_in_out.dtype() != x.dtype() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_residual_gate_into dtype mismatch: x={}, residual={}",
                self.name(),
                x.dtype(),
                residual_in_out.dtype()
            )));
        }

        #[cfg(feature = "cuda")]
        if self.try_forward_cutlass_evt_sm120_into(
            ctx,
            x,
            &prologue,
            gate,
            gate_mode,
            residual_in_out,
        )? {
            ctx.record_verified_op(self.verified_op_name(), &[residual_in_out]);
            ctx.record_verified_op("gate_residual_in_place", &[residual_in_out]);
            return Ok(());
        }

        ctx.scope(|s| {
            let y = self.forward_with_prologue(s, x, prologue)?;
            gate_residual_in_place_with_mode(s, residual_in_out, &y, gate, gate_mode)
        })
    }

    #[cfg(feature = "cuda")]
    fn try_forward_cutlass_evt_sm120_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: &LinearPrologue<'_>,
        gate: Option<&Tensor>,
        gate_mode: GateMode,
        residual_in_out: &mut Tensor,
    ) -> Result<bool> {
        let k = self.in_features;
        let n = self.out_features;
        let m = residual_in_out.numel() / n;
        if !self.can_use_cutlass_evt_sm120(ctx, m, residual_in_out.dtype())
            || !residual_in_out.is_contiguous()
        {
            return Ok(false);
        }
        // `strassen_cutlass_fp8_gemm_evt_res_gate_sm120` broadcasts a single `[N]` gate row across
        // all `M` rows; fall back cleanly for per-batch (`B > 1`) or per-token gates.
        if let Some(g) = gate
            && (g.dtype() != residual_in_out.dtype() || g.numel() != n)
        {
            return Ok(false);
        }

        let cuda = ctx.engine().cuda_inner()?;
        let Some((w_va, Some(ws_w_va))) =
            self.resolve_weight_and_scale_vas_cuda(cuda, QuantLane::Fp8Rowwise)?
        else {
            return Ok(false);
        };
        if !w_va.is_multiple_of(16) {
            return Ok(false);
        }

        let out_half = residual_in_out.dtype() == DType::Fp16;
        let tanh_gate = gate.is_some() && gate_mode == GateMode::Tanh;
        let m_i32 = m as i32;
        let n_i32 = n as i32;
        let k_i32 = k as i32;
        let ws_bytes = cuda.ops().cutlass_fp8_gemm_evt_workspace_bytes(
            m_i32, n_i32, k_i32, out_half, true, tanh_gate,
        )?;

        ctx.scope(|s| {
            let _suppress = s.suppress_verified_ops();
            let can_fuse_quant_prologue =
                can_fuse_quant_prologue_for_lane(QuantLane::Fp8Rowwise, prologue);
            let x_for_gemm = if can_fuse_quant_prologue {
                contiguous(s, x)?
            } else {
                apply_prologue_tensor(s, x, prologue.clone())?
            };
            // Allocate EVERY scratch buffer strictly BEFORE calling `build_cozy_int8_prologue` or
            // resolving any VA so geometric scratch slab growth cannot leave a stale `CuDevicePtr`.
            let q_act = s.alloc([m, k], DType::Fp8E4m3)?;
            let act_scales = s.alloc([m], DType::F32)?;
            let gate_c = match gate {
                Some(g) => Some(contiguous(s, g)?),
                None => None,
            };
            let ws_buf = if ws_bytes > 0 {
                Some(s.alloc([ws_bytes], DType::U8)?)
            } else {
                None
            };
            let quant_prologue_opt = if can_fuse_quant_prologue {
                build_cozy_int8_prologue(s, cuda, prologue, m, k)?
            } else {
                None
            };

            let x_va = cuda.resolve_va(&x_for_gemm)?;
            let q_va = cuda.resolve_va(&q_act)?;
            let as_va = cuda.resolve_va(&act_scales)?;
            let res_va = cuda.resolve_va(residual_in_out)?;
            if !(q_va | w_va | res_va).is_multiple_of(16) {
                return Ok(false);
            }
            let gate_va = match &gate_c {
                Some(g) => Some(cuda.resolve_va(g)?),
                None => None,
            };
            let bias_va = match &self.bias {
                Some(b) => Some(cuda.resolve_va(b.as_tensor())?),
                None => None,
            };
            let ws_va = match &ws_buf {
                Some(ws) => Some(cuda.resolve_va(ws)?),
                None => None,
            };

            cuda.ops().fp8_quantize(
                x_va,
                x_for_gemm.dtype() == DType::Fp16,
                q_va,
                as_va,
                m_i32,
                k_i32,
                quant_prologue_opt.as_ref().map(|p| &p.c),
                cuda.compute_stream(),
            )?;
            cuda.ops().cutlass_fp8_gemm_evt_res_gate_sm120(
                q_va,
                w_va,
                Some(as_va),
                Some(ws_w_va),
                bias_va,
                gate_va,
                Some(res_va),
                res_va,
                n as i64,
                n as i64,
                out_half,
                tanh_gate,
                m_i32,
                n_i32,
                k_i32,
                s.engine().sm_count(),
                ws_va,
                ws_bytes,
                cuda.compute_stream(),
            )?;
            Ok(true)
        })
    }

    /// Execute fused prologue + linear projection into a newly allocated scratch tensor.
    pub fn forward_with_prologue(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
    ) -> Result<Tensor> {
        self.forward_with_prologue_w4a8(ctx, x, prologue, None)
    }

    /// Execute fused prologue + linear projection directly into `out`.
    pub fn forward_with_prologue_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        self.forward_with_prologue_w4a8_into(ctx, x, prologue, None, out)
    }

    /// Execute fused prologue + linear projection directly into `out`, optionally reusing a
    /// pre-unpacked [`PreparedW4a8Weight`].
    pub fn forward_with_prologue_w4a8_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        w4a8: Option<&PreparedW4a8Weight>,
        out: &mut Tensor,
    ) -> Result<()> {
        x.validate_live()?;
        out.validate_live()?;
        let expected_out = self.validated_out_shape(x, &prologue)?;
        if out.shape() != expected_out.as_slice() {
            return Err(Error::Config(format!(
                "Linear {:?} forward_into output shape mismatch: expected {:?}, got {:?}",
                self.name(),
                expected_out.as_slice(),
                out.shape()
            )));
        }
        if out.dtype() != x.dtype() {
            return Err(Error::Config(format!(
                "Linear {:?} dtype mismatch: x={}, out={}",
                self.name(),
                x.dtype(),
                out.dtype()
            )));
        }
        let cached = self.try_prepare_quant_act_cached(ctx, x, &prologue)?;
        self.forward_with_prologue_w4a8_into_inner(ctx, x, prologue, w4a8, cached.as_ref(), out)
    }

    fn try_prepare_quant_act_cached(&self, ctx: &StepCtx, x: &Tensor, prologue: &LinearPrologue<'_>) -> Result<Option<(QuantLane, CachedQuantAct)>> {
        if !self.quantizable || ctx.engine().is_metal() { return Ok(None); }
        let arch = ctx.engine().arch();
        let Some(effective_lane) = self.resolved_effective_lane(ctx.quant_policy(), arch) else { return Ok(None); };
        let Some(scheme) = QuantScheme::from_quant_lane(effective_lane) else { return Ok(None); };
        if matches!(scheme, QuantScheme::Fp8Tensorwise) { return Ok(None); }
        let k = self.in_features;
        let expected_in = match prologue { LinearPrologue::SwiGlu { .. } | LinearPrologue::SiTU => k.saturating_mul(2), _ => k };
        if expected_in == 0 || x.numel() == 0 || !x.numel().is_multiple_of(expected_in) { return Ok(None); }
        let m = x.numel() / expected_in;
        let can_insert = ctx.scratch().has_active_scope() || !ctx.is_capturing();

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if !matches!(prologue, LinearPrologue::None) && (self.has_active_loras(ctx.loras()) || !can_fuse_quant_prologue_for_lane(effective_lane, prologue)) {
                return Ok(None);
            }
            let cuda = ctx.engine().cuda_inner()?;
            let eligible = match scheme {
                QuantScheme::Int8ConvRot => int8_prequant_eligible(arch, x.dtype(), m, k, QuantKernelCapabilities::from_ops(cuda.ops())),
                QuantScheme::Fp8Rowwise => fp8_prequant_eligible(arch, x.dtype(), m, self.out_features, k, cuda.ops().has_fp8_gemm(), cuda.ops().has_fp8_quantize()),
                QuantScheme::Nvfp4 | QuantScheme::Fp8Tensorwise => false,
            };
            if !eligible || self.resolve_weight_and_scale_vas_cuda(cuda, effective_lane)?.is_none_or(|(_, ws)| ws.is_none()) {
                return Ok(None);
            }
            return Ok(quantize_cached_cuda(ctx, cuda, x, m, k, scheme, prologue, can_insert)?.map(|c| (effective_lane, c)));
        }

        if ctx.engine().is_dry_run() {
            if !matches!(prologue, LinearPrologue::None) && (self.has_active_loras(ctx.loras()) || !can_fuse_quant_prologue_for_lane(effective_lane, prologue)) {
                return Ok(None);
            }
            let eligible = match scheme {
                QuantScheme::Int8ConvRot => int8_prequant_eligible(arch, x.dtype(), m, k, QuantKernelCapabilities::for_arch(arch)),
                QuantScheme::Fp8Rowwise => fp8_prequant_eligible(arch, x.dtype(), m, self.out_features, k, arch.spec().has_fp8_tc, true),
                QuantScheme::Nvfp4 | QuantScheme::Fp8Tensorwise => false,
            };
            if !eligible { return Ok(None); }
            return Ok(quantize_cached_dry_run(ctx, x, m, k, scheme, prologue, can_insert)?.map(|c| (effective_lane, c)));
        }

        let key = QuantActKey::from_tensor(x, scheme, scheme.default_rotation_tag(), prologue_cache_tag(prologue));
        if !can_insert { return Ok(ctx.quant_act_cache().get(&key).map(|c| (effective_lane, c))); }
        let (cached, _) = ctx.quant_act_cache().get_or_quantize(key, || {
            let (q, s) = match scheme {
                QuantScheme::Int8ConvRot => (ctx.alloc([m, k], DType::I8)?, ctx.alloc([m], DType::F32)?),
                QuantScheme::Fp8Rowwise => (ctx.alloc([m, k], DType::Fp8E4m3)?, ctx.alloc([m], DType::F32)?),
                QuantScheme::Nvfp4 => (ctx.alloc([m, k.div_ceil(2)], DType::U8)?, ctx.alloc([m, k.div_ceil(16)], DType::U8)?),
                QuantScheme::Fp8Tensorwise => (ctx.alloc([m, k], DType::Fp8E4m3)?, ctx.alloc([1], DType::F32)?),
            };
            Ok(CachedQuantAct::new(q, s, Some(ctx.scratch().current_epoch()), x.scratch_epoch()))
        })?;
        Ok(Some((effective_lane, cached)))
    }

    fn forward_with_prologue_w4a8_into_inner(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        w4a8: Option<&PreparedW4a8Weight>,
        cached_quant: Option<&(QuantLane, CachedQuantAct)>,
        out: &mut Tensor,
    ) -> Result<()> {
        let op = self.verified_op_name();
        let _verify = ctx.enter_verified_op(op, &[out]);

        #[cfg(feature = "cuda")]
        if ctx.engine().is_cuda() {
            if let Some((lane, c)) = cached_quant && c.is_live() {
                return match lane {
                    QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot => self.forward_prepared_cuda_into(ctx, x, &c.q_act, &c.act_scales, *lane, w4a8, out),
                    QuantLane::Fp8Rowwise => self.forward_prepared_fp8_cuda_into(ctx, x, &c.q_act, &c.act_scales, out),
                    _ => self.forward_cuda_into_inner(ctx, x, prologue, w4a8, out),
                };
            }
            return self.forward_cuda_into_inner(ctx, x, prologue, w4a8, out);
        }

        #[cfg(feature = "metal")]
        if ctx.engine().is_metal() {
            let _ = (w4a8, cached_quant);
            return self.forward_metal_into(ctx, x, prologue, out);
        }

        if ctx.engine().is_dry_run() {
            return self.forward_dry_run_into_inner(ctx, op, x, &prologue, w4a8, cached_quant, out);
        }

        let _ = (w4a8, cached_quant);
        self.forward_cpu_into(ctx, x, prologue, out)
    }

    fn forward_dry_run_into_inner(
        &self,
        ctx: &StepCtx,
        op: &str,
        x: &Tensor,
        prologue: &LinearPrologue<'_>,
        pre_unpacked_w4a8: Option<&PreparedW4a8Weight>,
        cached_quant: Option<&(QuantLane, CachedQuantAct)>,
        out: &mut Tensor,
    ) -> Result<()> {
        let arch = ctx.engine().arch();
        let k = self.in_features;
        let n = self.out_features;
        let m = if n > 0 { out.numel() / n } else { 0 };
        let caps = QuantKernelCapabilities::for_arch(arch);
        let needs_w4a8_unpack = |lane: QuantLane| {
            lane == QuantLane::W4A8ConvRot
                && pre_unpacked_w4a8.is_none_or(|p| p.levels.is_none())
                && k.is_multiple_of(256)
                && n >= 8
                && n.is_multiple_of(8)
                && matches!(
                    select_w4a8_exec_path(
                        arch,
                        m,
                        k,
                        DEFAULT_AUTO_GEMM_CONFIG,
                        arch.spec().has_int8_tc,
                        caps,
                    ),
                    Some(W4a8ExecPath::UnpackToInt8(_))
                )
        };
        ctx.scope(|s| {
            if let Some((lane, c)) = cached_quant
                && c.is_live()
            {
                let _levels = if needs_w4a8_unpack(*lane) {
                    Some(s.alloc([n, k], DType::I8)?)
                } else {
                    None
                };
                s.record_dry_run_op(op, &[x], &[out], None);
                return Ok(());
            }
            if m > 0
                && k > 0
                && let Some(effective_lane) = self.resolved_effective_lane(ctx.quant_policy(), arch)
            {
                let can_fuse = can_fuse_quant_prologue_for_lane(effective_lane, prologue);
                let _x_pro = if !can_fuse && !matches!(prologue, LinearPrologue::None) {
                    Some(s.alloc([m, k], x.dtype())?)
                } else {
                    None
                };
                match effective_lane {
                    QuantLane::Int8ConvRot => {
                        let _q = s.alloc([m, k], DType::I8)?;
                        let _sc = s.alloc([m], DType::F32)?;
                    }
                    QuantLane::Fp8Rowwise => {
                        let _q = s.alloc([m, k], DType::Fp8E4m3)?;
                        let _sc = s.alloc([m], DType::F32)?;
                    }
                    QuantLane::Fp8Tensorwise => {
                        let _q = s.alloc([m, k], DType::Fp8E4m3)?;
                        if fp8_tensorwise_uses_scalar_cublas(
                            m,
                            n,
                            k,
                            out.dtype() == DType::Bf16,
                            matches!(x.dtype(), DType::Bf16 | DType::Fp16),
                            self.bias.as_ref().is_none_or(|b| b.dtype == DType::Bf16),
                        ) {
                            let _sc = s.alloc([1], DType::F32)?;
                        } else {
                            let _sc = s.alloc([m], DType::F32)?;
                            let _ws = s.alloc([n], DType::F32)?;
                        }
                    }
                    QuantLane::W4A8ConvRot => {
                        let _q = s.alloc([m, k], DType::I8)?;
                        let _sc = s.alloc([m], DType::F32)?;
                        if needs_w4a8_unpack(effective_lane) {
                            let _levels = s.alloc([n, k], DType::I8)?;
                        }
                    }
                    QuantLane::SvdqNvfp4 if k >= 16 => {
                        let _act_packed = s.alloc([m, k / 2], DType::U8)?;
                        let _ascales = s.alloc([m, k / 16], DType::U8)?;
                    }
                    QuantLane::SvdqNvfp4
                    | QuantLane::Nvfp4
                    | QuantLane::Bf16
                    | QuantLane::Fp16 => {}
                }
            }
            s.record_dry_run_op(op, &[x], &[out], None);
            Ok(())
        })
    }

    #[cfg(feature = "metal")]
    fn forward_metal_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        if self.has_active_loras(ctx.loras()) {
            return Err(Error::Unsupported(format!(
                "runtime LoRA deltas on Linear {:?} are not yet implemented on Metal backend",
                self.name()
            )));
        }
        if let Some(info) = self.weight.concat_info()
            && !info.is_packed
        {
            return ctx.scope(|s| {
                let x_post = apply_prologue_tensor(s, x, prologue)?;
                let mut outs = Vec::with_capacity(info.members.len());
                for member in &info.members {
                    let sub = Linear {
                        weight: member.weight.clone(),
                        bias: None,
                        in_features: self.in_features,
                        out_features: member.out_features,
                        quantizable: self.quantizable,
                        lora_target: member.lora_target.clone(),
                    };
                    outs.push(sub.forward(s, &x_post)?);
                }
                let refs: Vec<&Tensor> = outs.iter().collect();
                let joined = cat(s, &refs, -1)?;
                copy_into(s, &joined, out)
            });
        }
        let x_eff = match prologue {
            LinearPrologue::None => contiguous(ctx, x)?,
            LinearPrologue::AdaLnLayerNorm { shift, scale, eps } => {
                LayerNorm::no_affine(self.in_features, eps).forward_adaln(ctx, x, shift, scale)?
            }
            LinearPrologue::AdaLnRmsNorm {
                weight,
                shift,
                scale,
                eps,
            } => match weight {
                Some(w) => apply_adaln_rmsnorm_with_tensor_weight(ctx, x, w, shift, scale, eps)?,
                None => RMSNorm::no_affine(self.in_features, eps)
                    .forward_adaln(ctx, x, shift, scale)?,
            },
            LinearPrologue::SwiGlu { gate_first } => swiglu(ctx, x, gate_first)?,
            LinearPrologue::SwiGluSplit { up } => swiglu_split(ctx, x, up)?,
            LinearPrologue::GeluTanh => gelu_tanh(ctx, x)?,
            LinearPrologue::Silu => silu(ctx, x)?,
            LinearPrologue::SiTU => {
                return Err(Error::Unsupported(
                    "Metal LinearPrologue::SiTU is not yet implemented".into(),
                ));
            }
        };

        let dt = MetalDType::from_dtype(x_eff.dtype())?;
        if self.weight.dtype != x_eff.dtype() {
            return Err(Error::Config(format!(
                "Metal Linear {:?} weight dtype {} != input dtype {}",
                self.name(),
                self.weight.dtype,
                x_eff.dtype()
            )));
        }
        if out.dtype() != x_eff.dtype() {
            return Err(Error::Config(format!(
                "Metal Linear {:?} output dtype {} != input dtype {}",
                self.name(),
                out.dtype(),
                x_eff.dtype()
            )));
        }

        let m = x_eff.numel() / self.in_features;
        let k = self.in_features;
        let n = self.out_features;
        let out_is_contig = out.is_contiguous();
        let out_scratch = if out_is_contig {
            None
        } else {
            Some(ctx.alloc(out.dim_vec(), out.dtype())?)
        };
        let out_target = out_scratch.as_ref().unwrap_or(out);
        // Cast mismatched bias dtype (e.g. F32 bias on an F16 linear) to `x_eff.dtype()` for
        // MPS-eligible F16/F32 GEMMs so `MPSMatrixMultiplication` stays engaged instead of
        // falling back to scalar `gemm_tiled`.
        let bias_cast = match &self.bias {
            Some(b)
                if b.dtype != x_eff.dtype()
                    && matches!(x_eff.dtype(), DType::Fp16 | DType::F32) =>
            {
                Some(to_dtype(ctx, b.as_tensor(), x_eff.dtype())?)
            }
            _ => None,
        };

        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_eff)?;
        let (w_buf, w_off) = metal.resolve_tensor(self.weight.as_tensor())?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(out_target)?;
        let bias_resolved = match (&self.bias, &bias_cast) {
            (_, Some(casted)) => {
                let b_dt = MetalDType::from_dtype(casted.dtype())?;
                let (b_buf, b_off) = metal.resolve_tensor(casted)?;
                Some((b_buf, b_off, b_dt))
            }
            (Some(b), None) => {
                let b_dt = MetalDType::from_dtype(b.dtype)?;
                let (b_buf, b_off) = metal.resolve_tensor(b.as_tensor())?;
                Some((b_buf, b_off, b_dt))
            }
            (None, None) => None,
        };
        let bias_arg = bias_resolved
            .as_ref()
            .map(|(b_buf, b_off, b_dt)| (MetalBufSlice::new(b_buf, *b_off), *b_dt));

        metal.ctx().matmul_nt(
            MetalBufSlice::new(&x_buf, x_off),
            MetalBufSlice::new(&w_buf, w_off),
            bias_arg,
            MetalBufSlice::new(&o_buf, o_off),
            m,
            n,
            k,
            dt,
        )?;

        if let Some(ref tmp) = out_scratch {
            copy_into(ctx, tmp, out)?;
        }
        Ok(())
    }

    fn validated_out_shape(
        &self,
        x: &Tensor,
        prologue: &LinearPrologue<'_>,
    ) -> Result<crate::v1::tensor::DimVec> {
        if x.ndim() == 0 {
            return Err(Error::Config(format!(
                "Linear {:?} requires rank >= 1 input",
                self.name()
            )));
        }
        let expected_in = match prologue {
            LinearPrologue::SwiGlu { .. } | LinearPrologue::SiTU => {
                self.in_features.checked_mul(2).ok_or_else(|| {
                    Error::Config(format!(
                        "Linear {:?} gated prologue in_features overflow",
                        self.name()
                    ))
                })?
            }
            LinearPrologue::SwiGluSplit { up } => {
                up.validate_live()?;
                if up.shape() != x.shape() || up.dtype() != x.dtype() {
                    return Err(Error::Config(format!(
                        "Linear {:?} SwiGluSplit gate/up mismatch: gate={:?} ({}), up={:?} ({})",
                        self.name(),
                        x.shape(),
                        x.dtype(),
                        up.shape(),
                        up.dtype()
                    )));
                }
                self.in_features
            }
            _ => self.in_features,
        };
        let actual_in = x.dim(-1)?;
        if actual_in != expected_in {
            return Err(Error::Config(format!(
                "Linear {:?} input last dim {actual_in} != expected {expected_in} (shape {:?})",
                self.name(),
                x.shape()
            )));
        }
        let mut out_shape = x.dim_vec();
        out_shape.as_mut_slice()[x.ndim() - 1] = self.out_features;
        Ok(out_shape)
    }

    fn forward_cpu_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        ctx.scope(|s| {
            let x_post = apply_prologue_tensor(s, x, prologue)?;
            let x_vals = s.engine().read_tensor_f32_cpu(&x_post)?;
            let w_vals = if let Some(info) = self.weight.concat_info() {
                let mut combined = Vec::with_capacity(self.out_features * self.in_features);
                for member in &info.members {
                    combined.extend_from_slice(&s.engine().read_weight_f32_cpu(&member.weight)?);
                }
                combined
            } else {
                s.engine().read_weight_f32_cpu(&self.weight)?
            };
            let b_vals = match &self.bias {
                Some(b) => Some(s.engine().read_weight_f32_cpu(b)?),
                None => None,
            };

            let k = self.in_features;
            let n = self.out_features;
            let m = x_post.numel() / k;

            let mut y = vec![0.0f32; m * n];
            for row in 0..m {
                let x_row = &x_vals[row * k..(row + 1) * k];
                let y_row = &mut y[row * n..(row + 1) * n];
                for col in 0..n {
                    let w_row = &w_vals[col * k..(col + 1) * k];
                    let mut acc = b_vals.as_ref().map_or(0.0f64, |b| f64::from(b[col]));
                    for i in 0..k {
                        acc += f64::from(x_row[i]) * f64::from(w_row[i]);
                    }
                    y_row[col] = acc as f32;
                }
            }

            // Apply active runtime LoRA low-rank deltas (either on `self.name()` or on each
            // constituent member's canonical `lora_target` slice for row-concatenated linears).
            let lora_slices: Vec<(&str, usize, usize)> =
                if let Some(info) = self.weight.concat_info() {
                    info.members
                        .iter()
                        .map(|mem| (mem.lora_target.as_str(), mem.row_offset, mem.out_features))
                        .collect()
                } else {
                    vec![(self.name(), 0, n)]
                };
            for (target_name, row_off, slice_n) in lora_slices {
                let deltas = s.loras().unbaked_deltas_for(target_name);
                for delta in deltas {
                    if delta.dora_magnitude.is_some() {
                        return Err(Error::Unsupported(format!(
                            "runtime DoRA delta on {target_name:?} requires eager weight baking via LoraSet::bake_*_weight"
                        )));
                    }
                    if delta.in_features != k || delta.out_features != slice_n {
                        return Err(Error::Weights(format!(
                            "runtime LoRA {:?} shape [{}, {}] does not match Linear {target_name:?} [{slice_n}, {k}]",
                            delta.adapter_name, delta.out_features, delta.in_features
                        )));
                    }
                    let r = delta.rank;
                    let scale = f64::from(delta.effective_scale);
                    let mut h = vec![0.0f64; r];
                    for row in 0..m {
                        let x_row = &x_vals[row * k..(row + 1) * k];
                        for (ri, h_slot) in h.iter_mut().enumerate().take(r) {
                            let a_row = &delta.down[ri * k..(ri + 1) * k];
                            let mut sum = 0.0f64;
                            for i in 0..k {
                                sum += f64::from(x_row[i]) * f64::from(a_row[i]);
                            }
                            *h_slot = sum * scale;
                        }
                        let y_slice = &mut y[row * n + row_off..row * n + row_off + slice_n];
                        for (col, y_slot) in y_slice.iter_mut().enumerate().take(slice_n) {
                            let b_row = &delta.up[col * r..(col + 1) * r];
                            let mut sum = 0.0f64;
                            for (ri, &hv) in h.iter().enumerate().take(r) {
                                sum += f64::from(b_row[ri]) * hv;
                            }
                            *y_slot = (f64::from(*y_slot) + sum) as f32;
                        }
                    }
                }
            }

            s.engine().write_tensor_f32_cpu(out, &y)
        })
    }

    #[cfg(feature = "cuda")]
    fn fallback_concat_cuda_into(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        out: &mut Tensor,
    ) -> Result<()> {
        let info = self.weight.concat_info().ok_or_else(|| {
            Error::Config(format!(
                "Linear {:?} fallback_concat_cuda_into requires concat_info",
                self.name()
            ))
        })?;
        ctx.scope(|s| {
            let x_post = apply_prologue_tensor(s, x, prologue)?;
            let member_linears: Vec<Linear> = info
                .members
                .iter()
                .map(|mem| Linear {
                    weight: mem.weight.clone(),
                    bias: None,
                    in_features: self.in_features,
                    out_features: mem.out_features,
                    quantizable: self.quantizable,
                    lora_target: mem.lora_target.clone(),
                })
                .collect();
            let member_refs: Vec<&Linear> = member_linears.iter().collect();
            let prep = PreparedInt8Input::for_linears(s, &x_post, &member_refs)?;
            let mut outs = Vec::with_capacity(member_linears.len());
            for lin in &member_linears {
                outs.push(lin.forward_prepared(s, &prep)?);
            }
            let out_refs: Vec<&Tensor> = outs.iter().collect();
            let joined = cat(s, &out_refs, -1)?;
            copy_into(s, &joined, out)
        })
    }

    #[cfg(feature = "cuda")]
    fn resolve_pre_unpacked_w4a8<'a>(&self, pre: Option<&'a PreparedW4a8Weight>) -> Result<Option<&'a Tensor>> {
        let Some(t) = pre.and_then(|p| p.levels.as_ref()) else { return Ok(None); };
        let prep = pre.expect("pre exists");
        t.validate_live()?;
        if prep.weight_name != self.name() || prep.out_features != self.out_features || prep.in_features != self.in_features {
            return Err(Error::Config(format!(
                "PreparedW4a8Weight ({:?} [{}, {}]) does not match Linear {:?} [{}, {}]",
                prep.weight_name, prep.out_features, prep.in_features, self.name(), self.out_features, self.in_features
            )));
        }
        Ok(Some(t))
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda_into_inner(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        prologue: LinearPrologue<'_>,
        pre_unpacked_w4a8: Option<&PreparedW4a8Weight>,
        out: &mut Tensor,
    ) -> Result<()> {
        if !out.is_contiguous() {
            return Err(Error::Config(format!(
                "CUDA Linear {:?} requires contiguous output tensor",
                self.name()
            )));
        }
        let cuda = ctx.engine().cuda_inner()?;
        let arch = ctx.engine().arch();
        // Synchronize active CoW `BakedBlockOverlay` state strictly BEFORE resolving any weight,
        // bias, or prologue VAs so every pointer in this Linear resolves coherently to the baked
        // `varena::Region` (after shadowed base-slab eviction) and never references an unmapped VA.
        cuda.sync_active_lora_fingerprint(ctx.loras(), ctx.is_capturing());
        if self.has_active_loras(ctx.loras()) {
            let _ = cuda.ensure_block_overlay_for_group(
                &self.weight.group,
                ctx.loras(),
                ctx.quant_policy(),
                arch,
                ctx.is_capturing(),
            )?;
        }
        let Some(effective_lane) = self.resolved_effective_lane(ctx.quant_policy(), arch) else {
            return self.fallback_concat_cuda_into(ctx, x, prologue, out);
        };
        let concat_vas = if self.weight.concat_info().is_some() {
            match self.resolve_weight_and_scale_vas_cuda(cuda, effective_lane)? {
                Some(vas) => Some(vas),
                None => return self.fallback_concat_cuda_into(ctx, x, prologue, out),
            }
        } else {
            None
        };

        let k = self.in_features;
        let n = self.out_features;
        let m = out.numel() / n;
        let bias_view = match &self.bias {
            Some(b) => Some(TensorView::new(
                cuda.resolve_va(b.as_tensor())?,
                b.dtype,
                vec![n],
            )?),
            None => None,
        };

        ctx.scope(|s| {
            // Check whether prologue can be fused directly inside `CozyInt8Prologue` (INT8/FP8/W4A8)
            // or must be materialized first as a BF16 scratch activation.
            let can_fuse_quant_prologue =
                can_fuse_quant_prologue_for_lane(effective_lane, &prologue);

            let x_for_gemm: Tensor = if can_fuse_quant_prologue {
                contiguous(s, x)?
            } else {
                apply_prologue_tensor(s, x, prologue.clone())?
            };
            let has_fused_quant_prologue =
                can_fuse_quant_prologue && !matches!(prologue, LinearPrologue::None);
            let x_cols = x_for_gemm.dim(-1)?;

            // Resolve every scratch-backed VA strictly AFTER all `s.alloc(...)` and `contiguous(...)`
            // calls in each arm so geometric scratch-slab growth can never leave a stale `CuDevicePtr`.
            let mut lora_baked_into_weight = false;
            match effective_lane {
                QuantLane::Int8ConvRot => {
                    let q_act = s.alloc([m, k], DType::I8)?;
                    let act_scales = s.alloc([m], DType::F32)?;
                    let quant_prologue_opt = if can_fuse_quant_prologue {
                        build_cozy_int8_prologue(s, cuda, &prologue, m, k)?
                    } else {
                        None
                    };
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let q_view = TensorView::new(cuda.resolve_va(&q_act)?, DType::I8, vec![m, k])?;
                    let as_view =
                        TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                    let (mut w_va, mut ws_va) = match concat_vas {
                        Some((w, Some(ws))) => (w, ws),
                        _ => (
                            cuda.resolve_va(self.weight.as_tensor())?,
                            cuda.resolve_weight_part_va(&self.weight, "scale")?,
                        ),
                    };
                    if let Some((bw, bs, _)) = self.try_resolve_baked_quant_vas_cuda(
                        s,
                        cuda,
                        QuantLane::Int8ConvRot,
                        w_va,
                        ws_va,
                        None,
                        n,
                        k,
                    )? {
                        w_va = bw;
                        ws_va = bs;
                        lora_baked_into_weight = true;
                    }
                    let w_view = TensorView::new(w_va, DType::I8, vec![n, k])?;
                    let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                    gpu_ops::linear_int8_best(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &q_view,
                        &as_view,
                        &w_view,
                        &ws_view,
                        bias_view.as_ref(),
                        &out_view,
                        quant_prologue_opt.as_ref().map(|p| &p.c),
                        s.engine().sm_count(),
                        DEFAULT_AUTO_GEMM_CONFIG,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::Fp8Rowwise => {
                    let q_act = s.alloc([m, k], DType::Fp8E4m3)?;
                    let act_scales = s.alloc([m], DType::F32)?;
                    let quant_prologue_opt = if can_fuse_quant_prologue {
                        build_cozy_int8_prologue(s, cuda, &prologue, m, k)?
                    } else {
                        None
                    };
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let q_view =
                        TensorView::new(cuda.resolve_va(&q_act)?, DType::Fp8E4m3, vec![m, k])?;
                    let as_view =
                        TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                    let (mut w_va, mut ws_va) = match concat_vas {
                        Some((w, Some(ws))) => (w, ws),
                        _ => (
                            cuda.resolve_va(self.weight.as_tensor())?,
                            cuda.resolve_weight_part_va(&self.weight, "scale")?,
                        ),
                    };
                    if let Some((bw, bs, _)) = self.try_resolve_baked_quant_vas_cuda(
                        s,
                        cuda,
                        QuantLane::Fp8Rowwise,
                        w_va,
                        ws_va,
                        None,
                        n,
                        k,
                    )? {
                        w_va = bw;
                        ws_va = bs;
                        lora_baked_into_weight = true;
                    }
                    let w_view = TensorView::new(w_va, DType::Fp8E4m3, vec![n, k])?;
                    let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                    gpu_ops::linear_fp8(
                        cuda.cublas(),
                        cuda.ops(),
                        arch,
                        &x_view,
                        &q_view,
                        &as_view,
                        &w_view,
                        &ws_view,
                        bias_view.as_ref(),
                        &out_view,
                        quant_prologue_opt.as_ref().map(|p| &p.c),
                        s.engine().sm_count(),
                        DEFAULT_AUTO_GEMM_CONFIG,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::Fp8Tensorwise => {
                    if !arch.spec().has_fp8_tc {
                        return Err(Error::Unsupported(format!(
                            "CUDA Linear {:?} Fp8Tensorwise requires FP8 Tensor Cores (sm_89+), unavailable on {arch:?}",
                            self.name()
                        )));
                    }
                    if !k.is_multiple_of(16) {
                        return Err(Error::Config(format!(
                            "Linear {:?} Fp8Tensorwise requires in_features ({k}) divisible by 16",
                            self.name()
                        )));
                    }
                    if !cuda.ops().has_fp8_quantize() {
                        return Err(Error::Unsupported(format!(
                            "CUDA Linear {:?} Fp8Tensorwise requires sidecar strassen_fp8_quantize",
                            self.name()
                        )));
                    }
                    let (w_dtype, w_shape, w_len) =
                        cuda.resolve_weight_part_meta(&self.weight, "weight")?;
                    let (s_dtype, s_shape, s_len) =
                        cuda.resolve_weight_part_meta(&self.weight, "scale")?;
                    validate_fp8_tensorwise_parts(
                        self.name(),
                        self.weight.lane,
                        n,
                        k,
                        &w_dtype,
                        &w_shape,
                        w_len,
                        &s_dtype,
                        &s_shape,
                        s_len,
                    )?;
                    let use_scalar_cublas = fp8_tensorwise_uses_scalar_cublas(
                        m,
                        n,
                        k,
                        out.dtype() == DType::Bf16,
                        matches!(x_for_gemm.dtype(), DType::Bf16 | DType::Fp16),
                        self.bias.as_ref().is_none_or(|b| b.dtype == DType::Bf16),
                    );
                    if use_scalar_cublas {
                        let q_act = s.alloc([m, k], DType::Fp8E4m3)?;
                        let act_scale = s.alloc([1], DType::F32)?;
                        let x_va = cuda.resolve_va(&x_for_gemm)?;
                        let q_va = cuda.resolve_va(&q_act)?;
                        let as_va = cuda.resolve_va(&act_scale)?;
                        let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                        let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                        let out_va = cuda.resolve_va(out)?;
                        // Single-row flatten `[1, M*K]` computes exact global `amax / 448.0` on GPU,
                        // then dispatches `CublasLt::linear_fp8_e4m3` (`SCALAR_32F`) + optional bias.
                        cuda.ops().fp8_quantize(
                            x_va,
                            x_for_gemm.dtype() == DType::Fp16,
                            q_va,
                            as_va,
                            1,
                            (m * k) as i32,
                            None,
                            cuda.compute_stream(),
                        )?;
                        cuda.cublas().linear_fp8_e4m3(
                            q_va,
                            w_va,
                            out_va,
                            as_va,
                            ws_va,
                            m,
                            n,
                            k,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                        crate::v1::telemetry::inc_gemm_fp8_tensorwise();
                        if let Some(ref b) = bias_view {
                            cuda.ops().add_bias_bf16(
                                out_va,
                                b.ptr(),
                                m as i64,
                                n as i32,
                                cuda.compute_stream(),
                            )?;
                        }
                    } else {
                        // Large activations (`M*K > 32768`) or FP16/non-16-aligned N: broadcast
                        // scalar weight scale `[1] -> [N]` on GPU (zero host sync, CUDA-Graph-safe)
                        // and run per-row activation quantization + shape-aware FP8 Tensor Core GEMM.
                        let q_act = s.alloc([m, k], DType::Fp8E4m3)?;
                        let act_scales = s.alloc([m], DType::F32)?;
                        let w_scale_vec = s.alloc([n], DType::F32)?;
                        let x_view = TensorView::new(
                            cuda.resolve_va(&x_for_gemm)?,
                            x_for_gemm.dtype(),
                            vec![m, x_cols],
                        )?;
                        let out_view =
                            TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                        let q_view =
                            TensorView::new(cuda.resolve_va(&q_act)?, DType::Fp8E4m3, vec![m, k])?;
                        let as_view =
                            TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                        let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                        let ws_scalar_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                        let ws_vec_va = cuda.resolve_va(&w_scale_vec)?;
                        cuda.ops().copy_strided(
                            ws_scalar_va,
                            ws_vec_va,
                            &[n as i64],
                            &[0],
                            4,
                            cuda.compute_stream(),
                        )?;
                        let w_view = TensorView::new(w_va, DType::Fp8E4m3, vec![n, k])?;
                        let ws_view = TensorView::new(ws_vec_va, DType::F32, vec![n])?;
                        gpu_ops::linear_fp8(
                            cuda.cublas(),
                            cuda.ops(),
                            arch,
                            &x_view,
                            &q_view,
                            &as_view,
                            &w_view,
                            &ws_view,
                            bias_view.as_ref(),
                            &out_view,
                            None,
                            s.engine().sm_count(),
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    }
                }
                QuantLane::SvdqNvfp4 => {
                    let rank = derive_svdq_rank(cuda, &self.weight, k, n)?;
                    let act_packed = s.alloc([m, k / 2], DType::U8)?;
                    let ascales = s.alloc([m, k / 16], DType::U8)?;
                    let la = s.alloc([m, rank], DType::Bf16)?;
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let p_va = cuda.resolve_weight_part_va(&self.weight, "p")?;
                    let gx_va = cuda.resolve_weight_part_va(&self.weight, "gx")?;
                    let down_va = cuda.resolve_weight_part_va(&self.weight, "down")?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "wscales")?;
                    let gw_va = cuda.resolve_weight_part_va(&self.weight, "gw")?;
                    let up_va = cuda.resolve_weight_part_va(&self.weight, "up")?;
                    let c_view = match cuda.resolve_weight_part_va(&self.weight, "c") {
                        Ok(va) => Some(TensorView::new(va, DType::F32, vec![n])?),
                        Err(_) => None,
                    };
                    gpu_ops::linear_svdq(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &TensorView::new(p_va, DType::F32, vec![k])?,
                        &TensorView::new(gx_va, DType::F32, vec![1])?,
                        &TensorView::new(down_va, DType::Bf16, vec![rank, k])?,
                        &TensorView::new(cuda.resolve_va(&act_packed)?, DType::U8, vec![m, k / 2])?,
                        &TensorView::new(cuda.resolve_va(&ascales)?, DType::U8, vec![m, k / 16])?,
                        &TensorView::new(cuda.resolve_va(&la)?, DType::Bf16, vec![m, rank])?,
                        &TensorView::new(w_va, DType::U8, vec![n, k / 2])?,
                        &TensorView::new(ws_va, DType::U8, vec![n, k / 16])?,
                        &TensorView::new(gw_va, DType::F32, vec![1])?,
                        c_view.as_ref(),
                        &TensorView::new(up_va, DType::Bf16, vec![n, rank])?,
                        bias_view.as_ref(),
                        &out_view,
                        rank,
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::W4A8ConvRot => {
                    if !k.is_multiple_of(256) {
                        return Err(Error::Config(format!(
                            "Linear {:?} W4A8ConvRot requires in_features ({k}) divisible by 256",
                            self.name()
                        )));
                    }
                    if n < 8 || !n.is_multiple_of(8) {
                        return Err(Error::Config(format!(
                            "Linear {:?} W4A8ConvRot requires out_features ({n}) >= 8 and divisible by 8",
                            self.name()
                        )));
                    }
                    let q_act = s.alloc([m, k], DType::I8)?;
                    let act_scales = s.alloc([m], DType::F32)?;
                    let quant_prologue_opt = if can_fuse_quant_prologue {
                        build_cozy_int8_prologue(s, cuda, &prologue, m, k)?
                    } else {
                        None
                    };
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let q_view = TensorView::new(cuda.resolve_va(&q_act)?, DType::I8, vec![m, k])?;
                    let as_view =
                        TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?;
                    let w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let gs_va = cuda.resolve_weight_part_va(&self.weight, "group_scale")?;
                    let ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let cb_va = cuda.resolve_weight_part_va(&self.weight, "codebook").ok();
                    let cb_view = match cb_va {
                        Some(va) => Some(TensorView::new(va, DType::F32, vec![16])?),
                        None => None,
                    };
                    let pre_levels = self.resolve_pre_unpacked_w4a8(pre_unpacked_w4a8)?;
                    let caps = QuantKernelCapabilities::from_ops(cuda.ops());
                    if let Some(levels) = pre_levels {
                        // Reuse already-unpacked INT8 `[N, K]` matrix across chunks (zero
                        // per-chunk scratch allocation and zero redundant `w4a8_unpack`).
                        gpu_ops::quantize_int8_convrot(
                            cuda.ops(),
                            arch,
                            &x_view,
                            &q_view,
                            &as_view,
                            quant_prologue_opt.as_ref().map(|p| &p.c),
                            cuda.compute_stream(),
                        )?;
                        let levels_va = cuda.resolve_va(levels)?;
                        let levels_view = TensorView::new(levels_va, DType::I8, vec![n, k])?;
                        let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                        gpu_ops::linear_int8_prepared(
                            cuda.ops(),
                            arch,
                            &q_view,
                            &as_view,
                            &levels_view,
                            &ws_view,
                            bias_view.as_ref(),
                            &out_view,
                            s.engine().sm_count(),
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    } else if matches!(
                        select_w4a8_exec_path(
                            arch,
                            m,
                            k,
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.ops().has_w4a8_unpack(),
                            caps,
                        ),
                        Some(W4a8ExecPath::UnpackToInt8(_))
                    ) {
                        gpu_ops::quantize_int8_convrot(
                            cuda.ops(),
                            arch,
                            &x_view,
                            &q_view,
                            &as_view,
                            quant_prologue_opt.as_ref().map(|p| &p.c),
                            cuda.compute_stream(),
                        )?;
                        let levels = s.alloc([n, k], DType::I8)?;
                        let levels_va = cuda.resolve_va(&levels)?;
                        let n_i32 = i32::try_from(n)
                            .map_err(|_| Error::Config(format!("n={n} exceeds i32::MAX")))?;
                        let k_i32 = i32::try_from(k)
                            .map_err(|_| Error::Config(format!("k={k} exceeds i32::MAX")))?;
                        cuda.ops().w4a8_unpack(
                            w_va,
                            gs_va,
                            cb_va,
                            levels_va,
                            n_i32,
                            k_i32,
                            s.engine().sm_count(),
                            cuda.compute_stream(),
                        )?;
                        let levels_view = TensorView::new(levels_va, DType::I8, vec![n, k])?;
                        let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                        gpu_ops::linear_int8_prepared(
                            cuda.ops(),
                            arch,
                            &q_view,
                            &as_view,
                            &levels_view,
                            &ws_view,
                            bias_view.as_ref(),
                            &out_view,
                            s.engine().sm_count(),
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    } else {
                        gpu_ops::linear_w4a8(
                            cuda.ops(),
                            arch,
                            &x_view,
                            &q_view,
                            &as_view,
                            &TensorView::new(w_va, DType::U8, vec![n, k / 2])?,
                            &TensorView::new(gs_va, DType::U8, vec![n, k / 16])?,
                            &TensorView::new(ws_va, DType::F32, vec![n])?,
                            cb_view.as_ref(),
                            bias_view.as_ref(),
                            &out_view,
                            quant_prologue_opt.as_ref().map(|p| &p.c),
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.compute_stream(),
                        )?;
                    }
                }
                QuantLane::Nvfp4 => {
                    if !k.is_multiple_of(16) {
                        return Err(Error::Config(format!(
                            "Linear {:?} Nvfp4 requires in_features ({k}) divisible by 16",
                            self.name()
                        )));
                    }
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let mut w_va = cuda.resolve_va(self.weight.as_tensor())?;
                    let mut ws_va = cuda.resolve_weight_part_va(&self.weight, "scale")?;
                    let mut ws2_va = cuda.resolve_weight_part_va(&self.weight, "scale_2")?;
                    if let Some((bw, bs, Some(bs2))) = self.try_resolve_baked_quant_vas_cuda(
                        s,
                        cuda,
                        QuantLane::Nvfp4,
                        w_va,
                        ws_va,
                        Some(ws2_va),
                        n,
                        k,
                    )? {
                        w_va = bw;
                        ws_va = bs;
                        ws2_va = bs2;
                        lora_baked_into_weight = true;
                    }
                    gpu_ops::linear_nvfp4(
                        cuda.ops(),
                        arch,
                        &x_view,
                        &TensorView::new(w_va, DType::U8, vec![n, k / 2])?,
                        &TensorView::new(ws_va, DType::U8, vec![n, k / 16])?,
                        &TensorView::new(ws2_va, DType::F32, vec![1])?,
                        bias_view.as_ref(),
                        &out_view,
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::Bf16 | QuantLane::Fp16 => {
                    let x_view =
                        TensorView::new(cuda.resolve_va(&x_for_gemm)?, x_for_gemm.dtype(), vec![m, x_cols])?;
                    let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
                    let w_va = match concat_vas {
                        Some((w, _)) => w,
                        None => cuda.resolve_va(self.weight.as_tensor())?,
                    };
                    let w_view = TensorView::new(w_va, self.weight.dtype, vec![n, k])?;
                    if x_for_gemm.dtype() == DType::F32
                        && self.weight.dtype == DType::F32
                        && out.dtype() == DType::F32
                    {
                        gpu_ops::linear_f32(
                            cuda.cublas(),
                            cuda.conv_vae_ops(),
                            &x_view,
                            &w_view,
                            bias_view.as_ref(),
                            &out_view,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    } else if x_for_gemm.dtype() == DType::Fp16
                        && self.weight.dtype == DType::Fp16
                        && out.dtype() == DType::Fp16
                    {
                        gpu_ops::linear_fp16(
                            cuda.cublas(),
                            &x_view,
                            &w_view,
                            bias_view.as_ref(),
                            &out_view,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    } else {
                        gpu_ops::linear_bf16(
                            cuda.cublas(),
                            cuda.ops(),
                            &x_view,
                            &w_view,
                            bias_view.as_ref(),
                            &out_view,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    }
                }
            }

            // Runtime LoRA deltas on CUDA (skipped when already folded into baked quantized weight).
            if !lora_baked_into_weight && self.has_active_loras(s.loras()) {
                let x_lora = if has_fused_quant_prologue {
                    // When prologue was fused inside quantized GEMM, materialize post-prologue input for LoRA branch.
                    apply_prologue_tensor(s, x, prologue)?
                } else {
                    x_for_gemm
                };
                self.apply_runtime_loras_cuda(s, cuda, &x_lora, out, m, n, k)?;
            }

            Ok(())
        })
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_prepared_cuda_into(
        &self,
        ctx: &StepCtx,
        x_raw: &Tensor,
        q_act: &Tensor,
        act_scales: &Tensor,
        effective_lane: QuantLane,
        pre_unpacked_w4a8: Option<&PreparedW4a8Weight>,
        out: &mut Tensor,
    ) -> Result<()> {
        if !out.is_contiguous() {
            return Err(Error::Config(format!(
                "CUDA Linear {:?} requires contiguous output tensor",
                self.name()
            )));
        }
        q_act.validate_live()?;
        act_scales.validate_live()?;
        let cuda = ctx.engine().cuda_inner()?;
        let arch = ctx.engine().arch();
        cuda.sync_active_lora_fingerprint(ctx.loras(), ctx.is_capturing());
        if self.has_active_loras(ctx.loras()) {
            let _ = cuda.ensure_block_overlay_for_group(
                &self.weight.group,
                ctx.loras(),
                ctx.quant_policy(),
                arch,
                ctx.is_capturing(),
            )?;
        }
        let k = self.in_features;
        let n = self.out_features;
        let m = out.numel() / n;
        let bias_view = match &self.bias {
            Some(b) => Some(TensorView::new(
                cuda.resolve_va(b.as_tensor())?,
                b.dtype,
                vec![n],
            )?),
            None => None,
        };

        let Some((w_va, Some(ws_va))) =
            self.resolve_weight_and_scale_vas_cuda(cuda, effective_lane)?
        else {
            return self.forward_into(ctx, x_raw, out);
        };

        ctx.scope(|s| {
            let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
            let q_view = TensorView::new(cuda.resolve_va(q_act)?, DType::I8, vec![m, k])?;
            let as_view = TensorView::new(cuda.resolve_va(act_scales)?, DType::F32, vec![m])?;
            let mut lora_baked_into_weight = false;

            match effective_lane {
                QuantLane::Int8ConvRot => {
                    let (eff_w_va, eff_ws_va) = if let Some((bw, bs, _)) = self
                        .try_resolve_baked_quant_vas_cuda(
                            s,
                            cuda,
                            QuantLane::Int8ConvRot,
                            w_va,
                            ws_va,
                            None,
                            n,
                            k,
                        )? {
                        lora_baked_into_weight = true;
                        (bw, bs)
                    } else {
                        (w_va, ws_va)
                    };
                    let w_view = TensorView::new(eff_w_va, DType::I8, vec![n, k])?;
                    let ws_view = TensorView::new(eff_ws_va, DType::F32, vec![n])?;
                    gpu_ops::linear_int8_prepared(
                        cuda.ops(),
                        arch,
                        &q_view,
                        &as_view,
                        &w_view,
                        &ws_view,
                        bias_view.as_ref(),
                        &out_view,
                        s.engine().sm_count(),
                        DEFAULT_AUTO_GEMM_CONFIG,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                }
                QuantLane::W4A8ConvRot => {
                    let ws_view = TensorView::new(ws_va, DType::F32, vec![n])?;
                    if !k.is_multiple_of(256) || n < 8 || !n.is_multiple_of(8) {
                        return Err(Error::Config(format!(
                            "Linear {:?} W4A8ConvRot invalid shape [{n}, {k}] (requires k%256==0, n>=8, n%8==0)",
                            self.name()
                        )));
                    }
                    if !out_view.ptr().is_multiple_of(16) {
                        return Err(Error::Config(format!(
                            "Linear {:?} W4A8ConvRot requires 16-byte aligned output pointer",
                            self.name()
                        )));
                    }
                    let gs_va = cuda.resolve_weight_part_va(&self.weight, "group_scale")?;
                    let cb_va = cuda.resolve_weight_part_va(&self.weight, "codebook").ok();
                    let out_half = match out.dtype() {
                        DType::Bf16 => false,
                        DType::Fp16 => true,
                        other => {
                            return Err(Error::Config(format!(
                                "Linear {:?} W4A8ConvRot requires BF16/FP16 output, got {other}",
                                self.name()
                            )));
                        }
                    };
                    let pre_levels = self.resolve_pre_unpacked_w4a8(pre_unpacked_w4a8)?;
                    let caps = QuantKernelCapabilities::from_ops(cuda.ops());
                    if let Some(levels) = pre_levels {
                        let lv = TensorView::new(cuda.resolve_va(levels)?, DType::I8, vec![n, k])?;
                        gpu_ops::linear_int8_prepared(cuda.ops(), arch, &q_view, &as_view, &lv, &ws_view, bias_view.as_ref(), &out_view, s.engine().sm_count(), DEFAULT_AUTO_GEMM_CONFIG, cuda.cublas_workspace(), cuda.compute_stream())?;
                    } else if matches!(
                        select_w4a8_exec_path(
                            arch,
                            m,
                            k,
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.ops().has_w4a8_unpack(),
                            caps,
                        ),
                        Some(W4a8ExecPath::UnpackToInt8(_))
                    ) {
                        let levels = s.alloc([n, k], DType::I8)?;
                        let levels_va = cuda.resolve_va(&levels)?;
                        let n_i32 = i32::try_from(n)
                            .map_err(|_| Error::Config(format!("n={n} exceeds i32::MAX")))?;
                        let k_i32 = i32::try_from(k)
                            .map_err(|_| Error::Config(format!("k={k} exceeds i32::MAX")))?;
                        cuda.ops().w4a8_unpack(
                            w_va,
                            gs_va,
                            cb_va,
                            levels_va,
                            n_i32,
                            k_i32,
                            s.engine().sm_count(),
                            cuda.compute_stream(),
                        )?;
                        let levels_view = TensorView::new(levels_va, DType::I8, vec![n, k])?;
                        gpu_ops::linear_int8_prepared(
                            cuda.ops(),
                            arch,
                            &q_view,
                            &as_view,
                            &levels_view,
                            &ws_view,
                            bias_view.as_ref(),
                            &out_view,
                            s.engine().sm_count(),
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.cublas_workspace(),
                            cuda.compute_stream(),
                        )?;
                    } else {
                        cuda.ops().w4a8_gemm(
                            q_view.ptr(),
                            w_va,
                            gs_va,
                            cb_va,
                            as_view.ptr(),
                            ws_va,
                            bias_view.as_ref().map(TensorView::ptr),
                            out_view.ptr(),
                            out_half,
                            i32::try_from(m)
                                .map_err(|_| Error::Config(format!("m={m} exceeds i32::MAX")))?,
                            i32::try_from(n)
                                .map_err(|_| Error::Config(format!("n={n} exceeds i32::MAX")))?,
                            i32::try_from(k)
                                .map_err(|_| Error::Config(format!("k={k} exceeds i32::MAX")))?,
                            DEFAULT_AUTO_GEMM_CONFIG,
                            cuda.compute_stream(),
                        )?;
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "Linear {:?} forward_prepared_cuda_into does not support lane {other:?}",
                        self.name()
                    )));
                }
            }

            if !lora_baked_into_weight && self.has_active_loras(s.loras()) {
                let x_lora = contiguous(s, x_raw)?;
                self.apply_runtime_loras_cuda(s, cuda, &x_lora, out, m, n, k)?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "cuda")]
    fn forward_prepared_fp8_cuda_into(
        &self,
        ctx: &StepCtx,
        x_raw: &Tensor,
        q_act: &Tensor,
        act_scales: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        if !out.is_contiguous() {
            return Err(Error::Config(format!(
                "CUDA Linear {:?} requires contiguous output tensor",
                self.name()
            )));
        }
        q_act.validate_live()?;
        act_scales.validate_live()?;
        let cuda = ctx.engine().cuda_inner()?;
        let arch = ctx.engine().arch();
        cuda.sync_active_lora_fingerprint(ctx.loras(), ctx.is_capturing());
        if self.has_active_loras(ctx.loras()) {
            let _ = cuda.ensure_block_overlay_for_group(
                &self.weight.group,
                ctx.loras(),
                ctx.quant_policy(),
                arch,
                ctx.is_capturing(),
            )?;
        }
        let k = self.in_features;
        let n = self.out_features;
        let m = out.numel() / n;
        let bias_view = match &self.bias {
            Some(b) => Some(TensorView::new(
                cuda.resolve_va(b.as_tensor())?,
                b.dtype,
                vec![n],
            )?),
            None => None,
        };
        let Some((w_va, Some(ws_va))) =
            self.resolve_weight_and_scale_vas_cuda(cuda, QuantLane::Fp8Rowwise)?
        else {
            return self.forward_into(ctx, x_raw, out);
        };

        ctx.scope(|s| {
            let mut lora_baked_into_weight = false;
            let (eff_w_va, eff_ws_va) = if let Some((bw, bs, _)) = self
                .try_resolve_baked_quant_vas_cuda(
                    s,
                    cuda,
                    QuantLane::Fp8Rowwise,
                    w_va,
                    ws_va,
                    None,
                    n,
                    k,
                )? {
                lora_baked_into_weight = true;
                (bw, bs)
            } else {
                (w_va, ws_va)
            };
            let out_view = TensorView::new(cuda.resolve_va(out)?, out.dtype(), vec![m, n])?;
            let q_view = TensorView::new(cuda.resolve_va(q_act)?, DType::Fp8E4m3, vec![m, k])?;
            let as_view = TensorView::new(cuda.resolve_va(act_scales)?, DType::F32, vec![m])?;
            let w_view = TensorView::new(eff_w_va, DType::Fp8E4m3, vec![n, k])?;
            let ws_view = TensorView::new(eff_ws_va, DType::F32, vec![n])?;
            gpu_ops::linear_fp8_prepared(
                cuda.cublas(),
                cuda.ops(),
                arch,
                &q_view,
                &as_view,
                &w_view,
                &ws_view,
                bias_view.as_ref(),
                &out_view,
                s.engine().sm_count(),
                DEFAULT_AUTO_GEMM_CONFIG,
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;

            if !lora_baked_into_weight && self.has_active_loras(s.loras()) {
                let x_lora = contiguous(s, x_raw)?;
                self.apply_runtime_loras_cuda(s, cuda, &x_lora, out, m, n, k)?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn apply_runtime_loras_cuda(
        &self,
        s: &StepCtx,
        cuda: &crate::v1::engine::CudaEngineInner,
        x_lora: &Tensor,
        out: &mut Tensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if let Some(info) = self.weight.concat_info() {
            for member in &info.members {
                let deltas = s.loras().unbaked_deltas_for(&member.lora_target);
                if deltas.is_empty() {
                    continue;
                }
                if out.dtype() != DType::Bf16 {
                    return Err(Error::Unsupported(format!(
                        "CUDA runtime LoRA deltas currently require BF16 outputs (got {})",
                        out.dtype()
                    )));
                }
                for delta in deltas {
                    if delta.dora_magnitude.is_some() {
                        return Err(Error::Unsupported(format!(
                            "CUDA runtime DoRA on {:?} requires eager weight baking via LoraSet::bake_bf16_weight",
                            member.lora_target
                        )));
                    }
                    if delta.in_features != k || delta.out_features != member.out_features {
                        return Err(Error::Weights(format!(
                            "CUDA runtime LoRA {:?} shape [{}, {}] does not match Linear {:?} [{}, {k}]",
                            delta.adapter_name,
                            delta.out_features,
                            delta.in_features,
                            member.lora_target,
                            member.out_features
                        )));
                    }
                    let r = delta.rank;
                    let cache_key = format!(
                        "{}::{}::concat@{}:{n}",
                        delta.adapter_name, delta.target_module, member.row_offset
                    );
                    // Probe `lora_cache` first with `is_capturing = true` so warm / capture /
                    // eager hits incur zero host `padded_up` allocation; materialize `padded_up`
                    // lazily on cold cache miss only.
                    let (a_buf, b_buf) =
                        match cuda.get_or_upload_lora_bf16(&cache_key, &[], &[], true) {
                            Ok(pair) => pair,
                            Err(err) if s.is_capturing() => return Err(err),
                            Err(_) => {
                                let mut padded_up = vec![0.0f32; n * r];
                                let start = member.row_offset * r;
                                padded_up[start..start + member.out_features * r]
                                    .copy_from_slice(delta.up);
                                cuda.get_or_upload_lora_bf16(
                                    &cache_key,
                                    delta.down,
                                    &padded_up,
                                    false,
                                )?
                            }
                        };
                    let tmp_h = s.alloc([m, r], DType::Bf16)?;
                    // Resolve `xl_va` and `out_va` strictly AFTER `tmp_h` allocation!
                    let xl_va = cuda.resolve_va(x_lora)?;
                    let out_va = cuda.resolve_va(out)?;
                    let th_va = cuda.resolve_va(&tmp_h)?;
                    cuda.cublas().linear_bf16(
                        xl_va,
                        a_buf.ptr(),
                        th_va,
                        m,
                        r,
                        k,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                    cuda.cublas().linear_bf16_accum(
                        th_va,
                        b_buf.ptr(),
                        out_va,
                        m,
                        n,
                        r,
                        delta.effective_scale,
                        cuda.cublas_workspace(),
                        cuda.compute_stream(),
                    )?;
                }
            }
            return Ok(());
        }

        let deltas = s.loras().unbaked_deltas_for(self.name());
        if deltas.is_empty() {
            return Ok(());
        }
        if out.dtype() != DType::Bf16 {
            return Err(Error::Unsupported(format!(
                "CUDA runtime LoRA deltas currently require BF16 outputs (got {})",
                out.dtype()
            )));
        }
        for delta in deltas {
            if delta.dora_magnitude.is_some() {
                return Err(Error::Unsupported(format!(
                    "CUDA runtime DoRA on {:?} requires eager weight baking via LoraSet::bake_bf16_weight",
                    self.name()
                )));
            }
            if delta.in_features != k || delta.out_features != n {
                return Err(Error::Weights(format!(
                    "CUDA runtime LoRA {:?} shape [{}, {}] does not match Linear {:?} [{n}, {k}]",
                    delta.adapter_name,
                    delta.out_features,
                    delta.in_features,
                    self.name()
                )));
            }
            let cache_key = format!("{}::{}", delta.adapter_name, delta.target_module);
            let (a_buf, b_buf) = cuda.get_or_upload_lora_bf16(
                &cache_key,
                delta.down,
                delta.up,
                s.is_capturing(),
            )?;
            let r = delta.rank;
            let tmp_h = s.alloc([m, r], DType::Bf16)?;
            // Resolve `xl_va` and `out_va` strictly AFTER `tmp_h` allocation!
            let xl_va = cuda.resolve_va(x_lora)?;
            let out_va = cuda.resolve_va(out)?;
            let th_va = cuda.resolve_va(&tmp_h)?;
            cuda.cublas().linear_bf16(
                xl_va,
                a_buf.ptr(),
                th_va,
                m,
                r,
                k,
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
            // Accumulate `out += effective_scale * (tmp_h @ B^T)` directly in-place via
            // cuBLASLt `beta = 1.0`, avoiding both the `[m, n]` `tmp_out` allocation and the
            // separate scale/residual kernels!
            cuda.cublas().linear_bf16_accum(
                th_va,
                b_buf.ptr(),
                out_va,
                m,
                n,
                r,
                delta.effective_scale,
                cuda.cublas_workspace(),
                cuda.compute_stream(),
            )?;
        }
        Ok(())
    }
}

#[inline]
fn int8_prequant_eligible(arch: crate::kernels::SmArch, dtype: DType, m: usize, k: usize, caps: QuantKernelCapabilities) -> bool {
    matches!(dtype, DType::Bf16 | DType::Fp16)
        && matches!(
            select_int8_gemm_backend(arch, m, k, false, true, caps),
            Some(Int8GemmBackend::TmaWgmma | Int8GemmBackend::TmaTcgen05 | Int8GemmBackend::MmaSyncSm80)
        )
}

#[inline]
fn fp8_prequant_eligible(arch: crate::kernels::SmArch, dtype: DType, m: usize, n: usize, k: usize, has_fp8_gemm: bool, has_fp8_quantize: bool) -> bool {
    matches!(dtype, DType::Bf16 | DType::Fp16)
        && has_fp8_quantize
        && m > 0 && k > 0 && k.is_multiple_of(16) && k <= 32_768
        && select_fp8_gemm_family_for_shape(arch, has_fp8_gemm, m.max(1), n).is_some()
}

fn quantize_cached_dry_run(
    ctx: &StepCtx, x: &Tensor, m: usize, k: usize, scheme: QuantScheme, prologue: &LinearPrologue<'_>, can_insert: bool,
) -> Result<Option<CachedQuantAct>> {
    let key = QuantActKey::from_tensor(x, scheme, scheme.default_rotation_tag(), prologue_cache_tag(prologue));
    if !can_insert { return Ok(ctx.quant_act_cache().get(&key)); }
    let q_dtype = match scheme {
        QuantScheme::Int8ConvRot => DType::I8,
        QuantScheme::Fp8Rowwise | QuantScheme::Fp8Tensorwise => DType::Fp8E4m3,
        QuantScheme::Nvfp4 => DType::U8,
    };
    let (cached, _) = ctx.quant_act_cache().get_or_quantize(key, || {
        Ok(CachedQuantAct::new(ctx.alloc([m, k], q_dtype)?, ctx.alloc([m], DType::F32)?, Some(ctx.scratch().current_epoch()), x.scratch_epoch()))
    })?;
    Ok(Some(cached))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn quantize_cached_cuda(
    ctx: &StepCtx, cuda: &crate::v1::engine::CudaEngineInner, x: &Tensor, m: usize, k: usize,
    scheme: QuantScheme, prologue: &LinearPrologue<'_>, can_insert: bool,
) -> Result<Option<CachedQuantAct>> {
    let key = QuantActKey::from_tensor(x, scheme, scheme.default_rotation_tag(), prologue_cache_tag(prologue));
    if !can_insert { return Ok(ctx.quant_act_cache().get(&key)); }
    let arch = ctx.engine().arch();
    let (cached, _) = ctx.quant_act_cache().get_or_quantize(key, || {
        let q_act = ctx.alloc([m, k], if scheme == QuantScheme::Int8ConvRot { DType::I8 } else { DType::Fp8E4m3 })?;
        let act_scales = ctx.alloc([m], DType::F32)?;
        ctx.scope(|s| {
            let x_c = contiguous(s, x)?;
            let qp = build_cozy_int8_prologue(s, cuda, prologue, m, k)?;
            match scheme {
                QuantScheme::Int8ConvRot => gpu_ops::quantize_int8_convrot(
                    cuda.ops(), arch,
                    &TensorView::new(cuda.resolve_va(&x_c)?, x_c.dtype(), vec![m, x_c.dim(-1)?])?,
                    &TensorView::new(cuda.resolve_va(&q_act)?, DType::I8, vec![m, k])?,
                    &TensorView::new(cuda.resolve_va(&act_scales)?, DType::F32, vec![m])?,
                    qp.as_ref().map(|p| &p.c), cuda.compute_stream(),
                ),
                QuantScheme::Fp8Rowwise => cuda.ops().fp8_quantize(
                    cuda.resolve_va(&x_c)?, x_c.dtype() == DType::Fp16, cuda.resolve_va(&q_act)?, cuda.resolve_va(&act_scales)?,
                    i32::try_from(m).map_err(|_| Error::Config(format!("FP8 quant m={m} exceeds i32::MAX")))?,
                    i32::try_from(k).map_err(|_| Error::Config(format!("FP8 quant k={k} exceeds i32::MAX")))?,
                    qp.as_ref().map(|p| &p.c), cuda.compute_stream(),
                ),
                _ => Ok(()),
            }
        })?;
        Ok(CachedQuantAct::new(q_act, act_scales, Some(ctx.scratch().current_epoch()), x.scratch_epoch()))
    })?;
    Ok(Some(cached))
}

fn prologue_cache_tag(prologue: &LinearPrologue<'_>) -> u64 {
    let mix = |mut h: u64, bytes: &[u8]| {
        for &b in bytes { h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3); }
        h
    };
    let mix_t = |h: u64, t: &Tensor| mix(mix(mix(h, &t.storage_id().to_le_bytes()), &(t.effective_byte_offset() as u64).to_le_bytes()), &t.write_version().to_le_bytes());
    let off = 0xcbf2_9ce4_8422_2325u64;
    match prologue {
        LinearPrologue::None => 0,
        LinearPrologue::GeluTanh => 1,
        LinearPrologue::Silu => 2,
        LinearPrologue::SiTU => 3,
        LinearPrologue::SwiGlu { gate_first: false } => 4,
        LinearPrologue::SwiGlu { gate_first: true } => 5,
        LinearPrologue::AdaLnLayerNorm { shift, scale, eps } => mix(mix_t(mix_t(mix(off, &[6]), shift), scale), &eps.to_bits().to_le_bytes()),
        LinearPrologue::AdaLnRmsNorm { weight, shift, scale, eps } => {
            let h = weight.map_or(mix(off, &[7]), |w| mix_t(mix(off, &[7]), w));
            mix(mix_t(mix_t(h, shift), scale), &eps.to_bits().to_le_bytes())
        }
        LinearPrologue::SwiGluSplit { up } => mix_t(mix(off, &[8]), up),
    }
}

/// Whether `prologue` can be fused directly into `CozyInt8Prologue` (`rotate_quantize` /
/// `fp8_quantize`) for `lane`.
///
/// Important layout invariants matching `cozy-runtime/kernels/csrc/gemm/rotate.cu`:
/// - `CozyInt8Prologue::ACT_SITU` expects packed `[up | gate]` (`LinearPrologue::SiTU`), NOT plain SiLU.
/// - `CozyInt8Prologue::ACT_SWIGLU` with `up == null` expects packed `[up | gate]` (`gate_first == false`).
/// - `CozyInt8Prologue::ACT_SWIGLU` with `up != null` takes `x = gate` and `prologue.up = up` (`SwiGluSplit`).
#[inline]
pub(crate) fn can_fuse_quant_prologue_for_lane(
    lane: QuantLane,
    prologue: &LinearPrologue<'_>,
) -> bool {
    matches!(
        lane,
        QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::W4A8ConvRot
    ) && matches!(
        prologue,
        LinearPrologue::None
            | LinearPrologue::AdaLnLayerNorm { .. }
            | LinearPrologue::AdaLnRmsNorm { weight: None, .. }
            | LinearPrologue::GeluTanh
            | LinearPrologue::SiTU
            | LinearPrologue::SwiGlu { gate_first: false }
            | LinearPrologue::SwiGluSplit { .. }
    )
}

/// Materialize `prologue(x)` into a contiguous scratch tensor (zero-copy when `None` + contiguous).
fn apply_prologue_tensor(
    ctx: &StepCtx,
    x: &Tensor,
    prologue: LinearPrologue<'_>,
) -> Result<Tensor> {
    match prologue {
        LinearPrologue::None => contiguous(ctx, x),
        LinearPrologue::AdaLnLayerNorm { shift, scale, eps } => {
            let ln = LayerNorm::no_affine(x.dim(-1)?, eps);
            ln.forward_adaln(ctx, x, shift, scale)
        }
        LinearPrologue::AdaLnRmsNorm {
            weight,
            shift,
            scale,
            eps,
        } => {
            let dim = x.dim(-1)?;
            let normed = if let Some(w) = weight {
                // Apply RMSNorm with arbitrary runtime weight tensor + AdaLN modulation.
                apply_adaln_rmsnorm_with_tensor_weight(ctx, x, w, shift, scale, eps)?
            } else {
                let rms = RMSNorm::no_affine(dim, eps);
                rms.forward_adaln(ctx, x, shift, scale)?
            };
            Ok(normed)
        }
        LinearPrologue::SwiGlu { gate_first } => swiglu(ctx, x, gate_first),
        LinearPrologue::SwiGluSplit { up } => swiglu_split(ctx, x, up),
        LinearPrologue::SiTU => situ(ctx, x, false),
        LinearPrologue::GeluTanh => gelu_tanh(ctx, x),
        LinearPrologue::Silu => silu(ctx, x),
    }
}

fn apply_adaln_rmsnorm_with_tensor_weight(
    ctx: &StepCtx,
    x: &Tensor,
    weight: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    x.validate_live()?;
    weight.validate_live()?;
    shift.validate_live()?;
    scale.validate_live()?;
    let cols = x.dim(-1)?;
    if weight.numel() != cols {
        return Err(Error::Config(format!(
            "AdaLnRmsNorm weight numel {} != dim {cols}",
            weight.numel()
        )));
    }
    let x_c = contiguous(ctx, x)?;
    let out = ctx.alloc_like(&x_c)?;
    let rows = x_c.numel() / cols;
    let (shift_rows, rows_per_mod) =
        crate::v1::nn::ops::resolve_rows_per_mod("AdaLnRmsNorm", rows, cols, shift)?;
    let (scale_rows, rows_per_scale) =
        crate::v1::nn::ops::resolve_rows_per_mod("AdaLnRmsNorm", rows, cols, scale)?;
    if rows_per_mod != rows_per_scale {
        return Err(Error::Config(format!(
            "AdaLnRmsNorm shift rows ({shift_rows}) != scale rows ({scale_rows})"
        )));
    }

    #[cfg(feature = "cuda")]
    if ctx.engine().is_cuda() {
        let cuda = ctx.engine().cuda_inner()?;
        let w_c = contiguous(ctx, weight)?;
        let sh_c = contiguous(ctx, shift)?;
        let sc_c = contiguous(ctx, scale)?;
        cuda.ops().fused_adaln_rmsnorm_bf16(
            cuda.resolve_va(&out)?,
            cuda.resolve_va(&x_c)?,
            Some(cuda.resolve_va(&w_c)?),
            Some(cuda.resolve_va(&sh_c)?),
            Some(cuda.resolve_va(&sc_c)?),
            rows as i64,
            cols as i32,
            rows_per_mod,
            eps,
            cuda.compute_stream(),
        )?;
        return Ok(out);
    }

    #[cfg(feature = "metal")]
    if ctx.engine().is_metal() {
        let w_c = contiguous(ctx, weight)?;
        let sh_c = to_dtype(ctx, shift, x_c.dtype())?;
        let sc_c = to_dtype(ctx, scale, x_c.dtype())?;
        let dt = MetalDType::from_dtype(x_c.dtype())?;
        let w_dt = MetalDType::from_dtype(w_c.dtype())?;
        let metal = ctx.engine().metal_inner()?;
        let (x_buf, x_off) = metal.resolve_tensor(&x_c)?;
        let (w_buf, w_off) = metal.resolve_tensor(&w_c)?;
        let (sh_buf, sh_off) = metal.resolve_tensor(&sh_c)?;
        let (sc_buf, sc_off) = metal.resolve_tensor(&sc_c)?;
        let (o_buf, o_off) = metal.resolve_tensor_mut(&out)?;
        metal.ctx().rms_norm(
            MetalBufSlice::new(&x_buf, x_off),
            Some((MetalBufSlice::new(&w_buf, w_off), w_dt)),
            Some(MetalBufSlice::new(&sh_buf, sh_off)),
            Some(MetalBufSlice::new(&sc_buf, sc_off)),
            MetalBufSlice::new(&o_buf, o_off),
            rows,
            cols,
            false,
            shift_rows,
            rows_per_mod.max(1) as usize,
            eps,
            dt,
        )?;
        return Ok(out);
    }

    let x_vals = ctx.engine().read_tensor_f32_cpu(&x_c)?;
    let w_vals = ctx.engine().read_tensor_f32_cpu(weight)?;
    let sh_vals = ctx.engine().read_tensor_f32_cpu(shift)?;
    let sc_vals = ctx.engine().read_tensor_f32_cpu(scale)?;
    let rpm = rows_per_mod.max(1) as usize;
    let mut res = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x_vals[r * cols..(r + 1) * cols];
        let mut sq = 0.0f32;
        for &v in row {
            sq += v * v;
        }
        let inv_rms = 1.0f32 / (sq / (cols as f32) + eps).sqrt();
        let mr = (r / rpm).min(shift_rows - 1);
        for c in 0..cols {
            let v = row[c] * inv_rms * w_vals[c];
            res[r * cols + c] = v * (1.0 + sc_vals[mr * cols + c]) + sh_vals[mr * cols + c];
        }
    }
    ctx.engine().write_tensor_f32_cpu(&out, &res)?;
    Ok(out)
}

/// Fused C-ABI prologue descriptor paired with its materialized scratch `shift`/`scale` tensors
/// so their lifetime stays explicitly bound until after the quantized GEMM kernel launch.
#[cfg(feature = "cuda")]
struct PreparedPrologue {
    c: CozyInt8Prologue,
    _keep_alive: [Option<Tensor>; 2],
}

#[cfg(feature = "cuda")]
fn build_cozy_int8_prologue(
    ctx: &StepCtx,
    cuda: &crate::v1::engine::CudaEngineInner,
    prologue: &LinearPrologue<'_>,
    rows: usize,
    cols: usize,
) -> Result<Option<PreparedPrologue>> {
    match prologue {
        LinearPrologue::None => Ok(None),
        LinearPrologue::AdaLnLayerNorm { shift, scale, eps } => {
            let (sh_rows, rpm) = resolve_rows_per_mod("CozyInt8Prologue(shift)", rows, cols, shift)?;
            let (sc_rows, rpm2) = resolve_rows_per_mod("CozyInt8Prologue(scale)", rows, cols, scale)?;
            if rpm != rpm2 {
                return Err(Error::Config(format!(
                    "CozyInt8Prologue shift rows ({sh_rows}) != scale rows ({sc_rows})"
                )));
            }
            let sh_c = contiguous(ctx, shift)?;
            let sc_c = contiguous(ctx, scale)?;
            let sh_va = cuda.resolve_va(&sh_c)?;
            let sc_va = cuda.resolve_va(&sc_c)?;
            let stride = if sh_rows > 1 { cols as i64 } else { 0 };
            Ok(Some(PreparedPrologue {
                c: CozyInt8Prologue {
                    scale: sc_va as *const std::ffi::c_void,
                    shift: sh_va as *const std::ffi::c_void,
                    scale_stride: stride,
                    shift_stride: stride,
                    rows_per_entry: rpm as std::ffi::c_int,
                    norm: CozyInt8Prologue::NORM_LAYER,
                    eps: *eps,
                    activation: CozyInt8Prologue::ACT_NONE,
                    up: std::ptr::null(),
                },
                _keep_alive: [Some(sh_c), Some(sc_c)],
            }))
        }
        LinearPrologue::AdaLnRmsNorm {
            weight: None,
            shift,
            scale,
            eps,
        } => {
            let (sh_rows, rpm) = resolve_rows_per_mod("CozyInt8Prologue(shift)", rows, cols, shift)?;
            let (sc_rows, rpm2) = resolve_rows_per_mod("CozyInt8Prologue(scale)", rows, cols, scale)?;
            if rpm != rpm2 {
                return Err(Error::Config(format!(
                    "CozyInt8Prologue shift rows ({sh_rows}) != scale rows ({sc_rows})"
                )));
            }
            let sh_c = contiguous(ctx, shift)?;
            let sc_c = contiguous(ctx, scale)?;
            let sh_va = cuda.resolve_va(&sh_c)?;
            let sc_va = cuda.resolve_va(&sc_c)?;
            let stride = if sh_rows > 1 { cols as i64 } else { 0 };
            Ok(Some(PreparedPrologue {
                c: CozyInt8Prologue {
                    scale: sc_va as *const std::ffi::c_void,
                    shift: sh_va as *const std::ffi::c_void,
                    scale_stride: stride,
                    shift_stride: stride,
                    rows_per_entry: rpm as std::ffi::c_int,
                    norm: CozyInt8Prologue::NORM_RMS,
                    eps: *eps,
                    activation: CozyInt8Prologue::ACT_NONE,
                    up: std::ptr::null(),
                },
                _keep_alive: [Some(sh_c), Some(sc_c)],
            }))
        }
        LinearPrologue::GeluTanh => Ok(Some(PreparedPrologue {
            c: CozyInt8Prologue {
                activation: CozyInt8Prologue::ACT_GELU_TANH,
                ..CozyInt8Prologue::default()
            },
            _keep_alive: [None, None],
        })),
        LinearPrologue::SiTU => Ok(Some(PreparedPrologue {
            c: CozyInt8Prologue {
                activation: CozyInt8Prologue::ACT_SITU,
                ..CozyInt8Prologue::default()
            },
            _keep_alive: [None, None],
        })),
        LinearPrologue::SwiGlu { gate_first: false } => Ok(Some(PreparedPrologue {
            c: CozyInt8Prologue {
                activation: CozyInt8Prologue::ACT_SWIGLU,
                ..CozyInt8Prologue::default()
            },
            _keep_alive: [None, None],
        })),
        LinearPrologue::SwiGluSplit { up } => {
            let up_c = contiguous(ctx, up)?;
            let up_va = cuda.resolve_va(&up_c)?;
            Ok(Some(PreparedPrologue {
                c: CozyInt8Prologue {
                    activation: CozyInt8Prologue::ACT_SWIGLU,
                    up: up_va as *const std::ffi::c_void,
                    ..CozyInt8Prologue::default()
                },
                _keep_alive: [Some(up_c), None],
            }))
        }
        _ => Ok(None),
    }
}

#[cfg(feature = "cuda")]
fn derive_svdq_rank(
    cuda: &crate::v1::engine::CudaEngineInner,
    weight: &WeightTensor,
    k: usize,
    n: usize,
) -> Result<usize> {
    if let Ok(down_shape) = cuda.resolve_weight_part_shape(weight, "down")
        && down_shape.len() == 2
        && down_shape[1] as usize == k
        && down_shape[0] > 0
    {
        return Ok(down_shape[0] as usize);
    }
    if let Ok(up_shape) = cuda.resolve_weight_part_shape(weight, "up")
        && up_shape.len() == 2
        && up_shape[0] as usize == n
        && up_shape[1] > 0
    {
        return Ok(up_shape[1] as usize);
    }
    Err(Error::Weights(format!(
        "SVDQ weight {:?} missing valid 2D \"down\" ([rank, {k}]) or \"up\" ([{n}, rank]) part metadata",
        weight.key
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        DEFAULT_AUTO_GEMM_CONFIG, Linear, LinearPrologue, PreparedFp8Input, PreparedInt8Input,
        can_fuse_quant_prologue_for_lane,
    };
    use crate::kernels::QuantLane;
    use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use crate::v1::ctx::StepCtx;
    use crate::v1::nn::ops::{swiglu, swiglu_split};
    use crate::v1::tensor::DType;
    use crate::v1::weights::WeightLoader;

    #[test]
    fn default_auto_gemm_config_enables_per_sm_shape_selection() {
        assert_eq!(
            DEFAULT_AUTO_GEMM_CONFIG, -1,
            "quantized GEMM launchers must pass -1 (auto choose(M, N, K)) rather than hardcoded 0"
        );
    }

    #[test]
    fn quant_prologue_fusion_policy_matches_rotate_cu_contract() {
        let ctx = StepCtx::new(256 * 1024);
        ctx.begin_step();
        let up = ctx.alloc([4, 8], DType::Bf16).unwrap();

        for lane in [
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::W4A8ConvRot,
        ] {
            assert!(can_fuse_quant_prologue_for_lane(
                lane,
                &LinearPrologue::SwiGlu { gate_first: false }
            ));
            assert!(can_fuse_quant_prologue_for_lane(
                lane,
                &LinearPrologue::SwiGluSplit { up: &up }
            ));
            assert!(can_fuse_quant_prologue_for_lane(lane, &LinearPrologue::SiTU));
            assert!(can_fuse_quant_prologue_for_lane(
                lane,
                &LinearPrologue::GeluTanh
            ));
            // Packed [gate | up] must NOT fuse into rotate.cu's [up | gate] halves kernel.
            assert!(!can_fuse_quant_prologue_for_lane(
                lane,
                &LinearPrologue::SwiGlu { gate_first: true }
            ));
            assert!(!can_fuse_quant_prologue_for_lane(lane, &LinearPrologue::Silu));
        }

        // Dense BF16 / NVFP4 / SVDQ never fuse CozyInt8Prologue.
        for lane in [QuantLane::Bf16, QuantLane::Nvfp4, QuantLane::SvdqNvfp4] {
            assert!(!can_fuse_quant_prologue_for_lane(
                lane,
                &LinearPrologue::SwiGlu { gate_first: false }
            ));
            assert!(!can_fuse_quant_prologue_for_lane(
                lane,
                &LinearPrologue::SwiGluSplit { up: &up }
            ));
        }
    }

    #[test]
    fn swiglu_packed_and_split_prologues_match_eager_cpu_and_lora() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 42);
        let w_down = loader.linear_bias("mlp.down", 8, 6).unwrap();

        let delta = LoraLayerDelta::new(
            "mlp.down",
            8,
            6,
            2,
            2.0,
            vec![0.05f32; 2 * 8],
            vec![-0.03f32; 6 * 2],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let adapter =
            LoraAdapter::from_layers("test_swiglu", LoraFormat::StandardLora, 1.0, vec![delta]);
        let loras = Arc::new(LoraSet::empty().with_adapter(adapter));
        let ctx = StepCtx::new(1024 * 1024).with_loras(loras);
        ctx.begin_step();

        let gate_f32: Vec<f32> = (0..32)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let up_f32: Vec<f32> = (0..32)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let mut packed_up_gate = Vec::with_capacity(64);
        let mut packed_gate_up = Vec::with_capacity(64);
        for row in 0..4 {
            packed_up_gate.extend_from_slice(&up_f32[row * 8..(row + 1) * 8]);
            packed_up_gate.extend_from_slice(&gate_f32[row * 8..(row + 1) * 8]);
            packed_gate_up.extend_from_slice(&gate_f32[row * 8..(row + 1) * 8]);
            packed_gate_up.extend_from_slice(&up_f32[row * 8..(row + 1) * 8]);
        }

        let gate = ctx.from_host_f32(&gate_f32, [4, 8]).unwrap();
        let up = ctx.from_host_f32(&up_f32, [4, 8]).unwrap();
        let x_up_gate = ctx.from_host_f32(&packed_up_gate, [4, 16]).unwrap();
        let x_gate_up = ctx.from_host_f32(&packed_gate_up, [4, 16]).unwrap();

        let eager_split = w_down
            .forward(&ctx, &swiglu_split(&ctx, &gate, &up).unwrap())
            .unwrap();
        let fused_split = w_down.forward_swiglu_split(&ctx, &gate, &up).unwrap();
        let mut fused_split_into = ctx.alloc([4, 6], DType::F32).unwrap();
        w_down
            .forward_swiglu_split_into(&ctx, &gate, &up, &mut fused_split_into)
            .unwrap();

        let eager_packed_false = w_down
            .forward(&ctx, &swiglu(&ctx, &x_up_gate, false).unwrap())
            .unwrap();
        let fused_packed_false = w_down
            .forward_with_swiglu_prologue(&ctx, &x_up_gate, false)
            .unwrap();
        let fused_packed_true = w_down
            .forward_with_swiglu_prologue(&ctx, &x_gate_up, true)
            .unwrap();

        let ref_vals = ctx.to_host_f32(&eager_split).unwrap();
        for (name, cand) in [
            ("forward_swiglu_split", &fused_split),
            ("forward_swiglu_split_into", &fused_split_into),
            ("eager_packed_false", &eager_packed_false),
            ("forward_with_swiglu_prologue(false)", &fused_packed_false),
            ("forward_with_swiglu_prologue(true)", &fused_packed_true),
        ] {
            let got = ctx.to_host_f32(cand).unwrap();
            let max_diff = ref_vals
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "{name} max_diff={max_diff}");
        }

        // Shape/dtype error guards for SwiGluSplit
        let bad_up = ctx.alloc([4, 4], DType::F32).unwrap();
        assert!(w_down.forward_swiglu_split(&ctx, &gate, &bad_up).is_err());
        let bad_dtype = ctx.alloc([4, 8], DType::Bf16).unwrap();
        assert!(w_down.forward_swiglu_split(&ctx, &gate, &bad_dtype).is_err());

        // Strided 2D [prefix | gate | up] view -> SwiGlu { gate_first: true } & swiglu_into parity
        let mut wide = Vec::with_capacity(4 * 20);
        for row in 0..4 {
            wide.extend_from_slice(&[0.25f32; 4]);
            wide.extend_from_slice(&gate_f32[row * 8..(row + 1) * 8]);
            wide.extend_from_slice(&up_f32[row * 8..(row + 1) * 8]);
        }
        let wide_t = ctx.from_host_f32(&wide, [4, 20]).unwrap();
        let strided_gate_up = wide_t.narrow(1, 4, 16).unwrap();
        assert!(!strided_gate_up.is_contiguous());
        let strided_out = w_down
            .forward_with_swiglu_prologue(&ctx, &strided_gate_up, true)
            .unwrap();
        let got_strided = ctx.to_host_f32(&strided_out).unwrap();
        let strided_diff = ref_vals
            .iter()
            .zip(got_strided.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            strided_diff < 1e-4,
            "strided SwiGlu {{ gate_first: true }} max_diff={strided_diff}"
        );

        let dst_buf = ctx.alloc([4, 12], DType::F32).unwrap();
        let mut dst_slice = dst_buf.narrow(1, 4, 8).unwrap();
        assert!(!dst_slice.is_contiguous());
        crate::v1::nn::ops::swiglu_into(&ctx, &strided_gate_up, true, &mut dst_slice).unwrap();
        let direct_swiglu = swiglu(&ctx, &x_gate_up, true).unwrap();
        let got_into = ctx.to_host_f32(&dst_slice.contiguous(&ctx).unwrap()).unwrap();
        let exp_into = ctx.to_host_f32(&direct_swiglu).unwrap();
        let into_diff = exp_into
            .iter()
            .zip(got_into.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(into_diff < 1e-6, "strided swiglu_into max_diff={into_diff}");
    }

    #[test]
    fn prepared_int8_input_matches_separate_sibling_linears_on_cpu() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 99);
        let to_q = loader.linear_bias("attn.to_q", 16, 16).unwrap();
        let to_k = loader.linear("attn.to_k", 16, 8).unwrap();
        let to_v = loader.linear_bias("attn.to_v", 16, 8).unwrap();

        let ctx = StepCtx::new(1024 * 1024);
        ctx.begin_step();
        let x_f32: Vec<f32> = (0..(2 * 5 * 16))
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.06)
            .collect();
        let x = ctx.from_host_f32(&x_f32, [2, 5, 16]).unwrap();

        let prep = Linear::prepare_int8_input(&ctx, &x, &[&to_q, &to_k, &to_v]).unwrap();
        assert_eq!(prep.in_features(), 16);
        assert!(!prep.is_prequantized());

        let prep_direct = PreparedInt8Input::prepare(&ctx, &x).unwrap();
        assert_eq!(prep_direct.in_features(), 16);

        let q_ref = to_q.forward(&ctx, &x).unwrap();
        let k_ref = to_k.forward(&ctx, &x).unwrap();
        let v_ref = to_v.forward(&ctx, &x).unwrap();

        let q_prep = to_q.forward_prepared(&ctx, &prep).unwrap();
        let mut k_prep = ctx.alloc([2, 5, 8], DType::F32).unwrap();
        to_k.forward_prepared_into(&ctx, &prep, &mut k_prep).unwrap();
        let v_prep = to_v.forward_prepared(&ctx, &prep_direct).unwrap();

        for (name, r, g) in [
            ("to_q", &q_ref, &q_prep),
            ("to_k", &k_ref, &k_prep),
            ("to_v", &v_ref, &v_prep),
        ] {
            let rv = ctx.to_host_f32(r).unwrap();
            let gv = ctx.to_host_f32(g).unwrap();
            let max_diff = rv
                .iter()
                .zip(gv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "prepared {name} max_diff={max_diff}");
        }

        // Shape & dtype mismatch guards on forward_prepared_into
        let mut bad_out = ctx.alloc([2, 5, 16], DType::F32).unwrap();
        assert!(to_k.forward_prepared_into(&ctx, &prep, &mut bad_out).is_err());
        let mut bad_dtype_out = ctx.alloc([2, 5, 8], DType::Bf16).unwrap();
        assert!(to_k.forward_prepared_into(&ctx, &prep, &mut bad_dtype_out).is_err());
    }

    #[test]
    fn prepared_fp8_input_matches_separate_sibling_linears_on_cpu() {
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 107);
        let to_q = loader.linear_bias("attn.to_q", 16, 16).unwrap();
        let to_k = loader.linear("attn.to_k", 16, 8).unwrap();
        let to_v = loader.linear_bias("attn.to_v", 16, 8).unwrap();

        let ctx = StepCtx::new(1024 * 1024);
        ctx.begin_step();
        let x_f32: Vec<f32> = (0..(2 * 5 * 16))
            .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let x = ctx.from_host_f32(&x_f32, [2, 5, 16]).unwrap();

        let prep = Linear::prepare_fp8_input(&ctx, &x, &[&to_q, &to_k, &to_v]).unwrap();
        assert_eq!(prep.in_features(), 16);
        assert_eq!(prep.tensor().shape(), x.shape());
        assert!(!prep.is_prequantized());

        let prep_direct = PreparedFp8Input::prepare(&ctx, &x).unwrap();
        assert_eq!(prep_direct.in_features(), 16);

        let q_ref = to_q.forward(&ctx, &x).unwrap();
        let k_ref = to_k.forward(&ctx, &x).unwrap();
        let v_ref = to_v.forward(&ctx, &x).unwrap();

        let q_prep = to_q.forward_prepared_fp8(&ctx, &prep).unwrap();
        let mut k_prep = ctx.alloc([2, 5, 8], DType::F32).unwrap();
        to_k.forward_prepared_fp8_into(&ctx, &prep, &mut k_prep)
            .unwrap();
        let v_prep = to_v.forward_prepared_fp8(&ctx, &prep_direct).unwrap();

        for (name, r, g) in [
            ("to_q", &q_ref, &q_prep),
            ("to_k", &k_ref, &k_prep),
            ("to_v", &v_ref, &v_prep),
        ] {
            let rv = ctx.to_host_f32(r).unwrap();
            let gv = ctx.to_host_f32(g).unwrap();
            let max_diff = rv
                .iter()
                .zip(gv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "prepared fp8 {name} max_diff={max_diff}");
        }

        // Shape & dtype mismatch guards on forward_prepared_fp8_into
        let mut bad_out = ctx.alloc([2, 5, 16], DType::F32).unwrap();
        assert!(
            to_k.forward_prepared_fp8_into(&ctx, &prep, &mut bad_out)
                .is_err()
        );
        let mut bad_dtype_out = ctx.alloc([2, 5, 8], DType::Bf16).unwrap();
        assert!(
            to_k.forward_prepared_fp8_into(&ctx, &prep, &mut bad_dtype_out)
                .is_err()
        );
    }

    #[test]
    fn linear_concat_rows_matches_separate_linears_across_lanes_and_active_loras() {
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Nvfp4,
        ] {
            let loader_sep = WeightLoader::synthetic(lane, 211);
            let to_q = loader_sep.pp("blk.0.attn").linear("to_q", 16, 12).unwrap();
            let to_k = loader_sep.pp("blk.0.attn").linear("to_k", 16, 8).unwrap();
            let to_v = loader_sep.pp("blk.0.attn").linear("to_v", 16, 8).unwrap();

            let loader_cat = WeightLoader::synthetic(lane, 211);
            let to_qkv = loader_cat
                .pp("blk.0.attn")
                .linear_concat_rows(&[("to_q", 12), ("to_k", 8), ("to_v", 8)], 16)
                .unwrap();

            assert_eq!(
                to_qkv.lora_targets(),
                vec![
                    ("blk.0.attn.to_q", 12),
                    ("blk.0.attn.to_k", 8),
                    ("blk.0.attn.to_v", 8),
                ]
            );
            assert_eq!(
                loader_sep.finish_manifest().weights,
                loader_cat.finish_manifest().weights,
                "linear_concat_rows must preserve exact WeightManifest for lane {lane:?}"
            );

            // Attach runtime LoRAs targeting `to_q` and `to_v` (leaving `to_k` untouched)
            let d_q = LoraLayerDelta::new(
                "blk.0.attn.to_q",
                16,
                12,
                2,
                4.0,
                (0..(2 * 16)).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect(),
                (0..(12 * 2)).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect(),
                None,
                LoraFormat::StandardLora,
            )
            .unwrap();
            let d_v = LoraLayerDelta::new(
                "blk.0.attn.to_v",
                16,
                8,
                3,
                3.0,
                (0..(3 * 16)).map(|i| ((i % 9) as f32 - 4.0) * 0.03).collect(),
                (0..(8 * 3)).map(|i| ((i % 6) as f32 - 2.5) * 0.04).collect(),
                None,
                LoraFormat::StandardLora,
            )
            .unwrap();
            let adapter = LoraAdapter::from_layers(
                "qkv_lora",
                LoraFormat::StandardLora,
                0.75,
                vec![d_q, d_v],
            );
            let loras_active = Arc::new(LoraSet::empty().with_adapter(adapter));

            for (lora_label, loras) in [
                ("no_lora", LoraSet::empty_arc()),
                ("with_lora", loras_active),
            ] {
                let ctx = StepCtx::new(2 * 1024 * 1024).with_loras(loras);
                ctx.begin_step();
                let x_f32: Vec<f32> = (0..(2 * 5 * 16))
                    .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.06)
                    .collect();
                let x = ctx.from_host_f32_as_bf16(&x_f32, [2, 5, 16]).unwrap();

                let q_ref = to_q.forward(&ctx, &x).unwrap();
                let k_ref = to_k.forward(&ctx, &x).unwrap();
                let v_ref = to_v.forward(&ctx, &x).unwrap();
                let ref_cat = crate::v1::nn::ops::cat(&ctx, &[&q_ref, &k_ref, &v_ref], -1).unwrap();

                let got = to_qkv.forward(&ctx, &x).unwrap();
                assert_eq!(
                    ctx.to_host_f32(&ref_cat).unwrap(),
                    ctx.to_host_f32(&got).unwrap(),
                    "linear_concat_rows mismatch for lane={lane:?} ({lora_label})"
                );
            }
        }
    }

    #[test]
    fn w4a8_per_row_scale_and_concat_fallback_policy() {
        assert!(super::lane_needs_per_row_scale(QuantLane::Int8ConvRot));
        assert!(super::lane_needs_per_row_scale(QuantLane::Fp8Rowwise));
        assert!(super::lane_needs_per_row_scale(QuantLane::W4A8ConvRot));
        assert!(!super::lane_needs_per_row_scale(QuantLane::Bf16));
        assert!(!super::lane_needs_per_row_scale(QuantLane::Fp16));
        assert!(!super::lane_needs_per_row_scale(QuantLane::Nvfp4));

        #[cfg(feature = "cuda")]
        {
            use crate::kernels::SmArch;
            use crate::v1::adapter::QuantPolicy;

            let wl = WeightLoader::synthetic(QuantLane::W4A8ConvRot, 7);
            let (single, concat) = wl
                .pinned_group("blk", |g| {
                    let s = g.linear("single", 256, 32)?;
                    let c = g.linear_concat_rows(&[("q", 32), ("k", 32)], 256)?;
                    Ok((s, c))
                })
                .unwrap()
                .into_inner();
            let policy = QuantPolicy::auto();
            // Non-concat W4A8ConvRot resolves directly to W4A8ConvRot (uses prepared path + scale VA).
            assert_eq!(
                single.resolved_effective_lane(&policy, SmArch::Sm120),
                Some(QuantLane::W4A8ConvRot)
            );
            // Concat W4A8ConvRot is NOT row-concatenable -> resolves to None (per-member fallback).
            assert_eq!(concat.resolved_effective_lane(&policy, SmArch::Sm120), None);
        }
    }

    #[test]
    fn fp8_tensorwise_scalar_cublas_selector_invariants() {
        // Fits single-row per-tensor GPU quant (M*K <= 32768) with 16-aligned N/K and BF16 out.
        assert!(super::fp8_tensorwise_uses_scalar_cublas(
            8, 1024, 3072, true, true, true
        ));
        assert!(super::fp8_tensorwise_uses_scalar_cublas(
            1, 4096, 4096, true, true, true
        ));
        // Exceeds 32768 elements -> uses zero-sync GPU broadcast + linear_fp8 path.
        assert!(!super::fp8_tensorwise_uses_scalar_cublas(
            64, 3072, 3072, true, true, true
        ));
        // Non-16-aligned N or non-BF16 output -> uses broadcast + linear_fp8 path.
        assert!(!super::fp8_tensorwise_uses_scalar_cublas(
            4, 1000, 1024, true, true, true
        ));
        assert!(!super::fp8_tensorwise_uses_scalar_cublas(
            4, 1024, 1024, false, true, true
        ));
        assert!(!super::fp8_tensorwise_uses_scalar_cublas(
            4, 1024, 1024, true, true, false
        ));

        // Part validation: accepts E4M3 [n, k] + 1-element F32 scalar ([1] or []),
        // fails loudly on wrong stored lane, E5M2 weights, BF16/F16 scales, or rowwise [N] scales.
        assert!(
            super::validate_fp8_tensorwise_parts(
                "proj",
                QuantLane::Fp8Tensorwise,
                64,
                32,
                "F8_E4M3",
                &[64, 32],
                64 * 32,
                "F32",
                &[1],
                4,
            )
            .is_ok()
        );
        assert!(
            super::validate_fp8_tensorwise_parts(
                "proj",
                QuantLane::Fp8Tensorwise,
                64,
                32,
                "fp8_e4m3",
                &[64, 32],
                64 * 32,
                "f32",
                &[],
                4,
            )
            .is_ok()
        );
        assert!(
            super::validate_fp8_tensorwise_parts(
                "proj",
                QuantLane::Fp8Rowwise,
                64,
                32,
                "F8_E4M3",
                &[64, 32],
                64 * 32,
                "F32",
                &[1],
                4,
            )
            .is_err()
        );
        assert!(
            super::validate_fp8_tensorwise_parts(
                "proj",
                QuantLane::Fp8Tensorwise,
                64,
                32,
                "F8_E5M2",
                &[64, 32],
                64 * 32,
                "F32",
                &[1],
                4,
            )
            .is_err()
        );
        assert!(
            super::validate_fp8_tensorwise_parts(
                "proj",
                QuantLane::Fp8Tensorwise,
                64,
                32,
                "F8_E4M3",
                &[64, 32],
                64 * 32,
                "BF16",
                &[1],
                2,
            )
            .is_err()
        );
        assert!(
            super::validate_fp8_tensorwise_parts(
                "proj",
                QuantLane::Fp8Tensorwise,
                64,
                32,
                "F8_E4M3",
                &[64, 32],
                64 * 32,
                "F32",
                &[64],
                64 * 4,
            )
            .is_err()
        );
    }

    #[test]
    fn baked_lora_clears_has_active_loras_and_preserves_revert_rebake_safety() {
        let loader = WeightLoader::synthetic(QuantLane::Fp8Rowwise, 313);
        let single = loader.pp("blk.0.attn").linear("to_out", 16, 12).unwrap();
        let concat_qkv = loader
            .pp("blk.0.attn")
            .linear_concat_rows(&[("to_q", 12), ("to_k", 8), ("to_v", 8)], 16)
            .unwrap();

        let mk_delta = |target: &str, out_f: usize, scale: f32| {
            LoraLayerDelta::new(
                target,
                16,
                out_f,
                2,
                2.0 * scale,
                vec![0.05f32; 2 * 16],
                vec![0.04f32; out_f * 2],
                None,
                LoraFormat::StandardLora,
            )
            .unwrap()
        };

        let lora_a = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "style_a",
            LoraFormat::StandardLora,
            1.0,
            vec![
                mk_delta("blk.0.attn.to_out", 12, 1.0),
                mk_delta("blk.0.attn.to_q", 12, 1.0),
                mk_delta("blk.0.attn.to_v", 8, 1.0),
            ],
        ));
        // Before baking: both single and row-concatenated linears report active unbaked LoRAs.
        assert!(single.has_active_loras(&lora_a));
        assert!(concat_qkv.has_active_loras(&lora_a));

        // Partial baking on concat QKV: baking only `to_q` keeps `has_active_loras == true` until `to_v` is also baked.
        let partial_qkv = lora_a.clone().with_baked_modules(["blk.0.attn.to_q"]);
        assert!(concat_qkv.has_active_loras(&partial_qkv));
        assert!(single.has_active_loras(&partial_qkv));

        // Once all targeted modules are marked baked: `has_active_loras` returns `false` so fused
        // prequantized FP8 / INT8 and CUTLASS EVT paths remain 100% eligible!
        let fully_baked = lora_a.clone().with_all_baked();
        assert!(!single.has_active_loras(&fully_baked));
        assert!(!concat_qkv.has_active_loras(&fully_baked));

        // Forward pass with already-baked LoraSet must NOT double-apply the runtime delta:
        // output must match the untouched base forward pass bit-for-bit.
        let ctx_base = StepCtx::new(512 * 1024);
        ctx_base.begin_step();
        let x_vals: Vec<f32> = (0..(4 * 16)).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let x_base = ctx_base.from_host_f32(&x_vals, [4, 16]).unwrap();
        let y_base = single.forward(&ctx_base, &x_base).unwrap();
        let y_base_f32 = ctx_base.to_host_f32(&y_base).unwrap();

        let ctx_baked = StepCtx::new(512 * 1024).with_loras(Arc::new(fully_baked));
        ctx_baked.begin_step();
        let x_baked = ctx_baked.from_host_f32(&x_vals, [4, 16]).unwrap();
        let y_baked = single.forward(&ctx_baked, &x_baked).unwrap();
        assert_eq!(
            y_base_f32,
            ctx_baked.to_host_f32(&y_baked).unwrap(),
            "already-baked module must skip runtime delta to prevent double-application"
        );

        // Switching to a fresh unbaked LoRA B cleanly re-enables active deltas and leaves base
        // weights completely uncorrupted after clearing back to empty LoraSet.
        let lora_b = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "style_b",
            LoraFormat::StandardLora,
            0.5,
            vec![mk_delta("blk.0.attn.to_out", 12, -1.0)],
        )));
        assert!(single.has_active_loras(&lora_b));
        let mut ctx_switch = StepCtx::new(512 * 1024).with_loras(lora_b);
        ctx_switch.begin_step();
        let x_sw = ctx_switch.from_host_f32(&x_vals, [4, 16]).unwrap();
        let y_b = single.forward(&ctx_switch, &x_sw).unwrap();
        assert_ne!(y_base_f32, ctx_switch.to_host_f32(&y_b).unwrap());

        ctx_switch.set_loras(LoraSet::empty_arc());
        assert_eq!(ctx_switch.engine().clear_baked_quant_weights(), 0);
        assert!(!single.has_active_loras(ctx_switch.loras()));
        let y_reverted = single.forward(&ctx_switch, &x_sw).unwrap();
        assert_eq!(
            y_base_f32,
            ctx_switch.to_host_f32(&y_reverted).unwrap(),
            "clearing LoRAs must restore exact base output with zero drift"
        );
    }

    #[test]
    fn linear_quant_act_cache_reuses_siblings_invalidates_on_mutation_and_reset_scratch() {
        for lane in [QuantLane::Int8ConvRot, QuantLane::Fp8Rowwise, QuantLane::Nvfp4] {
            let loader = WeightLoader::synthetic(lane, 416);
            let (to_q, to_k, to_v) = (loader.linear("attn.to_q", 16, 16).unwrap(), loader.linear("attn.to_k", 16, 8).unwrap(), loader.linear("attn.to_v", 16, 8).unwrap());
            let ctx = StepCtx::with_engine(crate::v1::engine::Engine::cpu(crate::kernels::SmArch::Sm120), 1024 * 1024).unwrap();
            ctx.begin_step();
            let mut x = ctx.from_host_f32(&(0..64).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect::<Vec<_>>(), [4, 16]).unwrap();
            let delta = ctx.from_host_f32(&[0.25f32; 64], [4, 16]).unwrap();
            let v0 = x.write_version();

            // (a) Two Linear calls on identical x get 1 miss + 1 cache hit (no extra quant scratch).
            let _q = to_q.forward(&ctx, &x).unwrap();
            let s1 = ctx.quant_act_cache().stats();
            assert_eq!((s1.misses, s1.inserts, s1.hits), (1, 1, 0), "lane={lane:?}");
            let cursor_after_q = ctx.scratch().cursor();
            let k = to_k.forward(&ctx, &x).unwrap();
            let s2 = ctx.quant_act_cache().stats();
            assert_eq!((s2.misses, s2.inserts, s2.hits), (1, 1, 1), "lane={lane:?}");
            assert_eq!(ctx.scratch().cursor() - cursor_after_q, crate::v1::ctx::align_up_256(k.byte_len()));

            // (b) In-place mutation of x bumps write_version and forces fresh re-quantization.
            crate::v1::nn::ops::add_in_place(&ctx, &mut x, &delta).unwrap();
            assert!(x.write_version() > v0);
            let _v = to_v.forward(&ctx, &x).unwrap();
            let s3 = ctx.quant_act_cache().stats();
            assert_eq!((s3.misses, s3.inserts, s3.hits), (2, 2, 1), "lane={lane:?}");

            // (c) reset_scratch() and Scope drop invalidate stale scratch entries cleanly.
            ctx.reset_scratch();
            assert!(ctx.quant_act_cache().is_empty());
            let _q2 = to_q.forward(&ctx, &x).unwrap();
            let s4 = ctx.quant_act_cache().stats();
            assert_eq!((s4.misses, s4.inserts, s4.hits), (3, 3, 1), "lane={lane:?}");
            ctx.scope(|s| {
                let mut sx = s.alloc([4, 16], DType::F32)?;
                crate::v1::nn::ops::copy_into(s, &x, &mut sx)?;
                let sv0 = sx.write_version();
                let _ = (to_q.forward(s, &sx)?, to_k.forward(s, &sx)?);
                assert_eq!(s.quant_act_cache().stats().hits, 2);
                crate::v1::nn::ops::scale_in_place(s, &mut sx, 0.5)?;
                assert!(sx.write_version() > sv0);
                let _ = to_v.forward(s, &sx)?;
                assert_eq!(s.quant_act_cache().stats().hits, 2);
                Ok(())
            }).unwrap();
            assert_eq!(ctx.quant_act_cache().len(), 1);
        }
    }
}
