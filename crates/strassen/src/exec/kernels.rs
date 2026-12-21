//! Pure `const` kernel dispatch table and per-op precision/SM selection (`strassen::exec::kernels`).
//!
//! Implements D5/D10/D16/D17/D18:
//! - Declarative `pub const KERNEL_TABLE: &[KernelRow]` covering `Sm80`, `Sm86`, `Sm89`, `Sm90`,
//!   `Sm100`, `Sm120`, and `CpuRef` across every [`OpTag`] and [`WeightEncoding`].
//! - For consumer/GeForce & Blackwell targets (`sm_86`, `sm_89`, `sm_120`), precompiled zero-JIT
//!   native attention kernels (`strassen_attn_int8_mma`, `strassen_attn_block_sparse_int8_mma`,
//!   `strassen_flash_attn_d128_causal`, `strassen_flash_attn_d128`) strictly win priority over
//!   cuDNN runtime-compiled engines so variable prompt lengths never trigger NVRTC JIT stalls.
//!   cuDNN SDPA (`WorkspaceRule::VendorPrepared`, D18) is selected only when required (e.g.,
//!   exact BF16 non-128 head dim or Hopper `sm_90` FA3) and always prepared off the critical path.
//! - [`select_kernel`] refuses missing rows or unmet precision constraints with an explicit per-op
//!   diagnostic naming node index, op kind, concrete shapes, SM target, and exact mismatch.

#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::exec::graph::{
    Accumulation, Approximation, Determinism, NodeId, OpGraph, OpKind, OpNode, OpTag, OperandQuant,
    PrecisionEffects, PrecisionMismatch, PrecisionReq, Sparsity, TensorDesc, WeightEncoding,
    WeightFidelity,
};
use crate::kernels::SmArch;

/// Concrete execution target architecture for kernel table selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecTarget {
    Sm80,
    Sm86,
    Sm89,
    Sm90,
    Sm100,
    Sm120,
    CpuRef,
}

impl ExecTarget {
    /// All execution targets covered by [`KERNEL_TABLE`].
    pub const ALL: &'static [Self] = &[
        Self::Sm80,
        Self::Sm86,
        Self::Sm89,
        Self::Sm90,
        Self::Sm100,
        Self::Sm120,
        Self::CpuRef,
    ];

    /// Canonical string identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm80 => "sm80",
            Self::Sm86 => "sm86",
            Self::Sm89 => "sm89",
            Self::Sm90 => "sm90",
            Self::Sm100 => "sm100",
            Self::Sm120 => "sm120",
            Self::CpuRef => "cpu_ref",
        }
    }

    #[inline]
    pub const fn mask(self) -> SmMask {
        match self {
            Self::Sm80 => SmMask::SM80,
            Self::Sm86 => SmMask::SM86,
            Self::Sm89 => SmMask::SM89,
            Self::Sm90 => SmMask::SM90,
            Self::Sm100 => SmMask::SM100,
            Self::Sm120 => SmMask::SM120,
            Self::CpuRef => SmMask::CPU_REF,
        }
    }
}

impl From<SmArch> for ExecTarget {
    fn from(arch: SmArch) -> Self {
        match arch {
            SmArch::Sm80 => Self::Sm80,
            SmArch::Sm86 => Self::Sm86,
            SmArch::Sm89 => Self::Sm89,
            SmArch::Sm90 => Self::Sm90,
            SmArch::Sm100 | SmArch::Sm103 => Self::Sm100,
            SmArch::Sm120 | SmArch::Sm121 => Self::Sm120,
        }
    }
}

impl fmt::Display for ExecTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pure `const` bitmask of [`ExecTarget`] architectures supported by a [`KernelRow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SmMask(u16);

impl SmMask {
    pub const SM80: Self = Self(1 << 0);
    pub const SM86: Self = Self(1 << 1);
    pub const SM89: Self = Self(1 << 2);
    pub const SM90: Self = Self(1 << 3);
    pub const SM100: Self = Self(1 << 4);
    pub const SM120: Self = Self(1 << 5);
    pub const CPU_REF: Self = Self(1 << 6);

    pub const ALL_CUDA: Self = Self(
        Self::SM80.0
            | Self::SM86.0
            | Self::SM89.0
            | Self::SM90.0
            | Self::SM100.0
            | Self::SM120.0,
    );
    pub const ALL: Self = Self(Self::ALL_CUDA.0 | Self::CPU_REF.0);
    pub const SM80_SM86: Self = Self(Self::SM80.0 | Self::SM86.0);
    pub const SM89_PLUS: Self = Self(Self::SM89.0 | Self::SM90.0 | Self::SM100.0 | Self::SM120.0);
    pub const SM90_PLUS: Self = Self(Self::SM90.0 | Self::SM100.0 | Self::SM120.0);
    pub const PRE_BLACKWELL_CUDA: Self =
        Self(Self::SM80.0 | Self::SM86.0 | Self::SM89.0 | Self::SM90.0);
    /// Consumer / GeForce & Blackwell targets where precompiled native FA2 d=128 kernels
    /// strictly outrank cuDNN runtime-compiled engines to eliminate NVRTC JIT stalls.
    pub const CONSUMER_AND_SM120: Self =
        Self(Self::SM80.0 | Self::SM86.0 | Self::SM89.0 | Self::SM120.0);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, target: ExecTarget) -> bool {
        (self.0 & target.mask().0) != 0
    }
}

/// Weight encoding requirement on a [`KernelRow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingMatch {
    /// Matches weightless ops (e.g., `SiluMul`, `Attention`, `RoPE`, `Elementwise`).
    None,
    /// Matches ops whose primary weight has this exact [`WeightEncoding`].
    Exact(WeightEncoding),
    /// Matches any weight encoding (or weightless op), e.g., raw byte transfer `WeightH2D`.
    Any,
}

impl EncodingMatch {
    #[inline]
    pub const fn matches(self, encoding: Option<WeightEncoding>) -> bool {
        match (self, encoding) {
            (Self::Any, _) => true,
            (Self::None, None) => true,
            (Self::Exact(expected), Some(actual)) => (expected as u8) == (actual as u8),
            _ => false,
        }
    }
}

/// Optional head-dimension constraint for attention kernels (e.g., specialized `d=128` FA2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadDimConstraint {
    Any,
    Exact(usize),
}

impl HeadDimConstraint {
    #[inline]
    pub const fn matches(self, head_dim: Option<usize>) -> bool {
        match (self, head_dim) {
            (Self::Any, _) => true,
            (Self::Exact(expected), Some(actual)) => expected == actual,
            (Self::Exact(_), None) => false,
        }
    }
}

/// Exact workspace sizing rule for one [`KernelRow`] (D16/D18).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceRule {
    /// Zero extra workspace required.
    Zero,
    /// Fixed byte workspace.
    FixedBytes(u64),
    /// `bytes_per_row * leading_rows` of the primary input tensor.
    PerRowBytes(u64),
    /// Rational multiple `ceil(output_bytes * num / den)` of the primary output tensor.
    OutputMultiple { num: u64, den: u64 },
    /// D18: Vendor library (cuDNN / cuBLASLt) compiled/prepared off the critical path during
    /// preparation; exact workspace is known before admission and capped at `max_bytes`.
    VendorPrepared { default_bytes: u64, max_bytes: u64 },
}

impl WorkspaceRule {
    /// Evaluate the exact workspace bytes required for concrete input/output descriptors.
    pub fn evaluate(
        self,
        input_descs: &[&TensorDesc],
        output_descs: &[&TensorDesc],
    ) -> Result<u64, PlanError> {
        match self {
            Self::Zero => Ok(0),
            Self::FixedBytes(bytes) => Ok(bytes),
            Self::PerRowBytes(bytes_per_row) => {
                let rows = match input_descs.first() {
                    Some(desc) => desc
                        .leading_rows()
                        .map_err(|e| PlanError::InvalidGraph(e.to_string()))?,
                    None => 1,
                };
                rows.checked_mul(bytes_per_row)
                    .ok_or_else(|| PlanError::ArithmeticOverflow {
                        context: "workspace per-row calculation".to_owned(),
                    })
            }
            Self::OutputMultiple { num, den } => {
                if den == 0 {
                    return Err(PlanError::ArithmeticOverflow {
                        context: "workspace OutputMultiple denominator is 0".to_owned(),
                    });
                }
                let out_bytes = match output_descs.first() {
                    Some(desc) => desc
                        .byte_len()
                        .map_err(|e| PlanError::InvalidGraph(e.to_string()))?,
                    None => 0,
                };
                let prod = out_bytes
                    .checked_mul(num)
                    .ok_or_else(|| PlanError::ArithmeticOverflow {
                        context: "workspace OutputMultiple numerator overflow".to_owned(),
                    })?;
                Ok(prod.div_ceil(den))
            }
            Self::VendorPrepared {
                default_bytes,
                max_bytes,
            } => Ok(default_bytes.min(max_bytes)),
        }
    }

    #[inline]
    pub const fn is_vendor_prepared(self) -> bool {
        matches!(self, Self::VendorPrepared { .. })
    }
}

/// One static entry in [`KERNEL_TABLE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelRow {
    pub kernel_id: &'static str,
    pub op_tag: OpTag,
    pub sm_mask: SmMask,
    pub encoding: EncodingMatch,
    pub head_dim: HeadDimConstraint,
    pub effects: PrecisionEffects,
    pub workspace: WorkspaceRule,
    pub capture_safe: bool,
    /// Deterministic tie-breaker (lower wins among eligible candidates — D10).
    pub priority: u16,
}

/// Resolved kernel binding for one concrete [`OpNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelChoice {
    pub node_id: NodeId,
    pub kernel_id: String,
    pub op_tag: OpTag,
    pub target: ExecTarget,
    pub effects: PrecisionEffects,
    pub workspace_bytes: u64,
    pub capture_safe: bool,
    pub vendor_prepared: bool,
}

/// Per-candidate refusal detail explaining why an otherwise matching row was rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateRejection {
    pub kernel_id: String,
    pub mismatches: Vec<PrecisionMismatch>,
}

/// Unified planning error across kernel selection, liveness arena allocation, and residency planning.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error(
        "kernel selection refused at node {node_id} ('{node_name}', op={op_tag}, shapes={shapes:?}, target={target}, encoding={encoding:?}): {detail}"
    )]
    KernelSelectionRefused {
        node_id: NodeId,
        node_name: String,
        op_tag: OpTag,
        shapes: Vec<Vec<usize>>,
        target: ExecTarget,
        encoding: Option<WeightEncoding>,
        detail: String,
        rejections: Vec<CandidateRejection>,
    },
    #[error("checked arithmetic overflow in {context}")]
    ArithmeticOverflow { context: String },
    #[error("invalid alignment {align} (must be non-zero power of two)")]
    InvalidAlignment { align: u64 },
    #[error("invalid graph structure for planning: {0}")]
    InvalidGraph(String),
    #[error(
        "infeasible minimum memory floor: minimum floor {min_floor_bytes} B (min_activations={min_activation_bytes} B + largest_block={largest_block_bytes} B + pinned={pinned_bytes} B) exceeds cap {cap_bytes} B"
    )]
    InfeasibleFloor {
        min_floor_bytes: u64,
        cap_bytes: u64,
        min_activation_bytes: u64,
        largest_block_bytes: u64,
        pinned_bytes: u64,
    },
}

const fn exact_effects(
    accumulation: Accumulation,
    sparsity: Sparsity,
    determinism: Determinism,
) -> PrecisionEffects {
    PrecisionEffects {
        operand_quant: OperandQuant::Full,
        weight_fidelity: WeightFidelity::Exact,
        accumulation,
        approximation: Approximation::Exact,
        sparsity,
        determinism,
    }
}

const fn quant_effects(
    operand_quant: OperandQuant,
    weight_fidelity: WeightFidelity,
    accumulation: Accumulation,
    determinism: Determinism,
) -> PrecisionEffects {
    PrecisionEffects {
        operand_quant,
        weight_fidelity,
        accumulation,
        approximation: Approximation::Exact,
        sparsity: Sparsity::Dense,
        determinism,
    }
}

const fn row(
    kernel_id: &'static str,
    op_tag: OpTag,
    sm_mask: SmMask,
    encoding: EncodingMatch,
    effects: PrecisionEffects,
    workspace: WorkspaceRule,
    capture_safe: bool,
    priority: u16,
) -> KernelRow {
    KernelRow {
        kernel_id,
        op_tag,
        sm_mask,
        encoding,
        head_dim: HeadDimConstraint::Any,
        effects,
        workspace,
        capture_safe,
        priority,
    }
}

const fn attn_row(
    kernel_id: &'static str,
    sm_mask: SmMask,
    head_dim: HeadDimConstraint,
    effects: PrecisionEffects,
    workspace: WorkspaceRule,
    capture_safe: bool,
    priority: u16,
) -> KernelRow {
    KernelRow {
        kernel_id,
        op_tag: OpTag::Attention,
        sm_mask,
        encoding: EncodingMatch::None,
        head_dim,
        effects,
        workspace,
        capture_safe,
        priority,
    }
}

const CUBLASLT_WORKSPACE: WorkspaceRule = WorkspaceRule::VendorPrepared {
    default_bytes: 32 * 1024 * 1024,
    max_bytes: 64 * 1024 * 1024,
};

const CUDNN_SDPA_WORKSPACE: WorkspaceRule = WorkspaceRule::VendorPrepared {
    default_bytes: 16 * 1024 * 1024,
    max_bytes: 64 * 1024 * 1024,
};

const CONV_WORKSPACE: WorkspaceRule = WorkspaceRule::VendorPrepared {
    default_bytes: 16 * 1024 * 1024,
    max_bytes: 128 * 1024 * 1024,
};

/// Pure `const` kernel dispatch table covering `Sm80..Sm120` + `CpuRef` across every [`OpTag`]
/// and [`WeightEncoding`].
pub const KERNEL_TABLE: &[KernelRow] = &[
    // --- Norms (RmsNorm / LayerNorm / GroupNorm) ---
    row("strassen_rms_norm_cuda", OpTag::RmsNorm, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_rms_norm_bf16_cuda", OpTag::RmsNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_rms_norm_f16_cuda", OpTag::RmsNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_rms_norm_f32_cuda", OpTag::RmsNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_rms_norm", OpTag::RmsNorm, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_rms_norm_bf16", OpTag::RmsNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_rms_norm_f16", OpTag::RmsNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_rms_norm_f32", OpTag::RmsNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_layer_norm_cuda", OpTag::LayerNorm, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_layer_norm_bf16_cuda", OpTag::LayerNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_layer_norm_f16_cuda", OpTag::LayerNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_layer_norm_f32_cuda", OpTag::LayerNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_layer_norm", OpTag::LayerNorm, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_layer_norm_bf16", OpTag::LayerNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_layer_norm_f16", OpTag::LayerNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_layer_norm_f32", OpTag::LayerNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_group_norm_cuda", OpTag::GroupNorm, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::PerRowBytes(8), true, 10),
    row("strassen_group_norm_bf16_cuda", OpTag::GroupNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::PerRowBytes(8), true, 10),
    row("strassen_group_norm_f16_cuda", OpTag::GroupNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::PerRowBytes(8), true, 10),
    row("strassen_group_norm_f32_cuda", OpTag::GroupNorm, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::PerRowBytes(8), true, 10),
    row("cpu_ref_group_norm", OpTag::GroupNorm, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_group_norm_bf16", OpTag::GroupNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_group_norm_f16", OpTag::GroupNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_group_norm_f32", OpTag::GroupNorm, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    // --- Linear (all 8 weight encodings across SM80..SM120 + CpuRef) ---
    row("cublaslt_linear_bf16", OpTag::Linear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, CUBLASLT_WORKSPACE, true, 10),
    row("cublaslt_linear_f16", OpTag::Linear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, CUBLASLT_WORKSPACE, true, 10),
    row("cublaslt_linear_f32", OpTag::Linear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, CUBLASLT_WORKSPACE, true, 10),
    row("strassen_gemm_int8_tma", OpTag::Linear, SmMask::SM90_PLUS, EncodingMatch::Exact(WeightEncoding::Int8), quant_effects(OperandQuant::Int8, WeightFidelity::Int8, Accumulation::I32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),
    row("strassen_gemm_int8_mma", OpTag::Linear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Int8), quant_effects(OperandQuant::Int8, WeightFidelity::Int8, Accumulation::I32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 20),
    row("strassen_gemm_fp8_tcgen05", OpTag::Linear, SmMask::SM100, EncodingMatch::Exact(WeightEncoding::Fp8), quant_effects(OperandQuant::Fp8, WeightFidelity::Fp8, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),
    row("strassen_gemm_fp8_tma", OpTag::Linear, SmMask::SM90.union(SmMask::SM120), EncodingMatch::Exact(WeightEncoding::Fp8), quant_effects(OperandQuant::Fp8, WeightFidelity::Fp8, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),
    row("cublaslt_gemm_fp8", OpTag::Linear, SmMask::SM89_PLUS, EncodingMatch::Exact(WeightEncoding::Fp8), quant_effects(OperandQuant::Fp8, WeightFidelity::Fp8, Accumulation::F32, Determinism::Deterministic), CUBLASLT_WORKSPACE, true, 20),
    row("strassen_gemm_fp8_dequant_bf16", OpTag::Linear, SmMask::SM80_SM86, EncodingMatch::Exact(WeightEncoding::Fp8), quant_effects(OperandQuant::Full, WeightFidelity::Fp8, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 20),
    row("strassen_gemm_nvfp4_tcgen05", OpTag::Linear, SmMask::SM100, EncodingMatch::Exact(WeightEncoding::NvFp4), quant_effects(OperandQuant::NvFp4, WeightFidelity::NvFp4, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(32), true, 10),
    row("strassen_gemm_nvfp4_mma", OpTag::Linear, SmMask::SM120, EncodingMatch::Exact(WeightEncoding::NvFp4), quant_effects(OperandQuant::NvFp4, WeightFidelity::NvFp4, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(32), true, 10),
    row("strassen_gemm_nvfp4_dequant_bf16", OpTag::Linear, SmMask::PRE_BLACKWELL_CUDA, EncodingMatch::Exact(WeightEncoding::NvFp4), quant_effects(OperandQuant::Full, WeightFidelity::NvFp4, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 20),
    row("strassen_gemm_ggml_q8_0", OpTag::Linear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::GgmlQ8_0), quant_effects(OperandQuant::Int8, WeightFidelity::GgmlQ8_0, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),
    row("strassen_gemm_ggml_q4k", OpTag::Linear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::GgmlQ4K), quant_effects(OperandQuant::Int8, WeightFidelity::GgmlQ4K, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),

    row("cpu_ref_linear_bf16", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_f16", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_f32", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_int8", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::Int8), quant_effects(OperandQuant::Full, WeightFidelity::Int8, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_fp8", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::Fp8), quant_effects(OperandQuant::Full, WeightFidelity::Fp8, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_nvfp4", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::NvFp4), quant_effects(OperandQuant::Full, WeightFidelity::NvFp4, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_ggml_q8_0", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::GgmlQ8_0), quant_effects(OperandQuant::Full, WeightFidelity::GgmlQ8_0, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 10),
    row("cpu_ref_linear_ggml_q4k", OpTag::Linear, SmMask::CPU_REF, EncodingMatch::Exact(WeightEncoding::GgmlQ4K), quant_effects(OperandQuant::Full, WeightFidelity::GgmlQ4K, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::Zero, true, 10),

    // --- Attention ---
    // Precompiled zero-JIT kernels win FIRST on sm_80/sm_86/sm_89/sm_120 (and sm_100 where
    // applicable); cuDNN SDPA (VendorPrepared, D18) is used only for Hopper FA3 or when exact
    // BF16 non-128 head_dim requires vendor support, eliminating sm_120 NVRTC JIT stalls.
    attn_row(
        "strassen_attn_block_sparse_int8_mma",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Any,
        PrecisionEffects {
            operand_quant: OperandQuant::Int8,
            weight_fidelity: WeightFidelity::Exact,
            accumulation: Accumulation::F32,
            approximation: Approximation::Exact,
            sparsity: Sparsity::BlockSparse,
            determinism: Determinism::Deterministic,
        },
        WorkspaceRule::OutputMultiple { num: 1, den: 4 },
        true,
        5,
    ),
    attn_row(
        "strassen_attn_int8_mma",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Any,
        PrecisionEffects {
            operand_quant: OperandQuant::Int8,
            weight_fidelity: WeightFidelity::Exact,
            accumulation: Accumulation::F32,
            approximation: Approximation::Exact,
            sparsity: Sparsity::Dense,
            determinism: Determinism::Deterministic,
        },
        WorkspaceRule::OutputMultiple { num: 1, den: 4 },
        true,
        6,
    ),
    attn_row(
        "cudnn_sdpa_fa3_hopper",
        SmMask::SM90,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::Dense, Determinism::Deterministic),
        CUDNN_SDPA_WORKSPACE,
        true,
        8,
    ),
    attn_row(
        "cudnn_sdpa_fa3_hopper_causal",
        SmMask::SM90,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::Causal, Determinism::Deterministic),
        CUDNN_SDPA_WORKSPACE,
        true,
        8,
    ),
    attn_row(
        "strassen_flash_attn_d128_causal",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Exact(128),
        exact_effects(Accumulation::F32, Sparsity::Causal, Determinism::Deterministic),
        WorkspaceRule::OutputMultiple { num: 1, den: 4 },
        true,
        10,
    ),
    attn_row(
        "strassen_flash_attn_d128",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Exact(128),
        exact_effects(Accumulation::F32, Sparsity::Dense, Determinism::Deterministic),
        WorkspaceRule::OutputMultiple { num: 1, den: 4 },
        true,
        10,
    ),
    attn_row(
        "cudnn_sdpa_dense_prepared",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::Dense, Determinism::Deterministic),
        CUDNN_SDPA_WORKSPACE,
        true,
        25,
    ),
    attn_row(
        "cudnn_sdpa_causal_prepared",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::Causal, Determinism::Deterministic),
        CUDNN_SDPA_WORKSPACE,
        true,
        25,
    ),
    attn_row(
        "strassen_flash_attn_dense_fp16acc",
        SmMask::ALL_CUDA,
        HeadDimConstraint::Any,
        PrecisionEffects {
            operand_quant: OperandQuant::Full,
            weight_fidelity: WeightFidelity::Exact,
            accumulation: Accumulation::F16,
            approximation: Approximation::FastMath,
            sparsity: Sparsity::Dense,
            determinism: Determinism::Deterministic,
        },
        WorkspaceRule::OutputMultiple { num: 1, den: 4 },
        true,
        40,
    ),
    attn_row(
        "cpu_ref_attn_dense",
        SmMask::CPU_REF,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::Dense, Determinism::Deterministic),
        WorkspaceRule::Zero,
        true,
        10,
    ),
    attn_row(
        "cpu_ref_attn_causal",
        SmMask::CPU_REF,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::Causal, Determinism::Deterministic),
        WorkspaceRule::Zero,
        true,
        10,
    ),
    attn_row(
        "cpu_ref_attn_block_sparse",
        SmMask::CPU_REF,
        HeadDimConstraint::Any,
        exact_effects(Accumulation::F32, Sparsity::BlockSparse, Determinism::Deterministic),
        WorkspaceRule::Zero,
        true,
        10,
    ),

    // --- RoPE & Explicit Composites (D17) ---
    row("strassen_rope_cuda", OpTag::RoPE, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_rope", OpTag::RoPE, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_qk_norm_rope_bf16", OpTag::QkNormRope, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_qk_norm_rope_f16", OpTag::QkNormRope, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("strassen_qk_norm_rope_f32", OpTag::QkNormRope, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_qk_norm_rope", OpTag::QkNormRope, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_modulate_linear_bf16", OpTag::ModulateLinear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, CUBLASLT_WORKSPACE, true, 10),
    row("strassen_modulate_linear_f16", OpTag::ModulateLinear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, CUBLASLT_WORKSPACE, true, 10),
    row("strassen_modulate_linear_f32", OpTag::ModulateLinear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, CUBLASLT_WORKSPACE, true, 10),
    row("strassen_modulate_linear_int8", OpTag::ModulateLinear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Int8), quant_effects(OperandQuant::Int8, WeightFidelity::Int8, Accumulation::I32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),
    row("strassen_modulate_linear_fp8", OpTag::ModulateLinear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Fp8), quant_effects(OperandQuant::Fp8, WeightFidelity::Fp8, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(16), true, 10),
    row("strassen_modulate_linear_nvfp4", OpTag::ModulateLinear, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::NvFp4), quant_effects(OperandQuant::NvFp4, WeightFidelity::NvFp4, Accumulation::F32, Determinism::Deterministic), WorkspaceRule::PerRowBytes(32), true, 10),
    row("cpu_ref_modulate_linear", OpTag::ModulateLinear, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_silu_mul_cuda", OpTag::SiluMul, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_silu_mul", OpTag::SiluMul, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    // --- Convolutions ---
    row("cudnn_conv2d_bf16", OpTag::Conv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("cudnn_conv2d_f16", OpTag::Conv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("cudnn_conv2d_f32", OpTag::Conv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("strassen_conv2d_int8", OpTag::Conv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Int8), quant_effects(OperandQuant::Int8, WeightFidelity::Int8, Accumulation::I32, Determinism::Deterministic), WorkspaceRule::OutputMultiple { num: 1, den: 2 }, true, 10),
    row("cpu_ref_conv2d", OpTag::Conv2d, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_conv3d_bf16", OpTag::Conv3d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("strassen_conv3d_f16", OpTag::Conv3d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("strassen_conv3d_f32", OpTag::Conv3d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("strassen_conv3d_int8_mma", OpTag::Conv3d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Int8), quant_effects(OperandQuant::Int8, WeightFidelity::Int8, Accumulation::I32, Determinism::Deterministic), WorkspaceRule::OutputMultiple { num: 1, den: 2 }, true, 10),
    row("cpu_ref_conv3d", OpTag::Conv3d, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    // --- Elementwise / Cast / Layout / Collective / Transfer / Block Markers ---
    row("strassen_elementwise_cuda", OpTag::Elementwise, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_elementwise", OpTag::Elementwise, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_cast_cuda", OpTag::Cast, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_cast", OpTag::Cast, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_reshape_cuda", OpTag::Reshape, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_reshape", OpTag::Reshape, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_slice_cuda", OpTag::Slice, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_slice", OpTag::Slice, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_concat_cuda", OpTag::Concat, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_concat", OpTag::Concat, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("nccl_all_to_all", OpTag::AllToAll, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::OutputMultiple { num: 1, den: 1 }, false, 10),
    row("cpu_ref_all_to_all", OpTag::AllToAll, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("cuda_async_weight_h2d", OpTag::WeightH2D, SmMask::ALL_CUDA, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_weight_h2d", OpTag::WeightH2D, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("marker_block_enter", OpTag::BlockEnter, SmMask::ALL, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 0),
    row("marker_block_exit", OpTag::BlockExit, SmMask::ALL, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 0),

    // --- Vision / Spatial / Windowed Attention / Deformable Conv Ops (DAT2, BiRefNet, VAEs) ---
    row("strassen_weight_const_cuda", OpTag::WeightConst, SmMask::ALL_CUDA, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_weight_const", OpTag::WeightConst, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_permute_cuda", OpTag::Permute, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_permute", OpTag::Permute, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_pixel_shuffle_cuda", OpTag::PixelShuffle, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_pixel_shuffle", OpTag::PixelShuffle, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_pad_2d_cuda", OpTag::Pad2d, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_pad_2d", OpTag::Pad2d, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_batch_norm_2d_cuda", OpTag::BatchNorm2d, SmMask::ALL_CUDA, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_batch_norm_2d", OpTag::BatchNorm2d, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_adaptive_avg_pool_2d_cuda", OpTag::AdaptiveAvgPool2d, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_adaptive_avg_pool_2d", OpTag::AdaptiveAvgPool2d, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_interpolate_2d_bilinear_cuda", OpTag::Interpolate2dBilinear, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_interpolate_2d_bilinear", OpTag::Interpolate2dBilinear, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_window_partition_shift_cuda", OpTag::WindowPartitionShift, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_window_partition_shift", OpTag::WindowPartitionShift, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_window_attention_cuda", OpTag::WindowAttention, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_window_attention", OpTag::WindowAttention, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_window_unpartition_unshift_cuda", OpTag::WindowUnpartitionUnshift, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_window_unpartition_unshift", OpTag::WindowUnpartitionUnshift, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_deform_conv2d_bf16", OpTag::DeformConv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::Bf16), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("strassen_deform_conv2d_f16", OpTag::DeformConv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F16), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("strassen_deform_conv2d_f32", OpTag::DeformConv2d, SmMask::ALL_CUDA, EncodingMatch::Exact(WeightEncoding::F32), PrecisionEffects::EXACT_DENSE_F32, CONV_WORKSPACE, true, 10),
    row("cpu_ref_deform_conv2d", OpTag::DeformConv2d, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_mul_spatial_gate_cuda", OpTag::MulSpatialGate, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_mul_spatial_gate", OpTag::MulSpatialGate, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_l2_normalize_rows_cuda", OpTag::L2NormalizeRows, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_l2_normalize_rows", OpTag::L2NormalizeRows, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_bmm_nt_cuda", OpTag::BmmNT, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_bmm_nt", OpTag::BmmNT, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_scale_softmax_rows_cuda", OpTag::ScaleSoftmaxRows, SmMask::ALL_CUDA, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_scale_softmax_rows", OpTag::ScaleSoftmaxRows, SmMask::CPU_REF, EncodingMatch::Any, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),

    row("strassen_aim_gate_fuse_cuda", OpTag::AimGateFuse, SmMask::ALL_CUDA, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
    row("cpu_ref_aim_gate_fuse", OpTag::AimGateFuse, SmMask::CPU_REF, EncodingMatch::None, PrecisionEffects::EXACT_DENSE_F32, WorkspaceRule::Zero, true, 10),
];

/// Select one kernel from [`KERNEL_TABLE`] for `node` on `target`, enforcing every independent
/// field of `req` (plus attention mask sparsity and head-dim specialization).
pub fn select_kernel(
    node: &OpNode,
    input_descs: &[&TensorDesc],
    output_descs: &[&TensorDesc],
    target: ExecTarget,
    req: &PrecisionReq,
) -> Result<KernelChoice, PlanError> {
    select_kernel_from_table(KERNEL_TABLE, node, input_descs, output_descs, target, req)
}

/// Select one kernel from an explicit `table` slice (supports minimal tables in unit tests/1P).
pub fn select_kernel_from_table(
    table: &[KernelRow],
    node: &OpNode,
    input_descs: &[&TensorDesc],
    output_descs: &[&TensorDesc],
    target: ExecTarget,
    req: &PrecisionReq,
) -> Result<KernelChoice, PlanError> {
    let op_tag = node.op.tag();
    let encoding = node.op.weight_encoding();
    let head_dim = match &node.op {
        OpKind::Attention(params) => Some(params.head_dim),
        OpKind::RoPE { head_dim, .. } | OpKind::QkNormRope { head_dim, .. } => Some(*head_dim),
        _ => None,
    };

    // Enforce attention mask sparsity strictly alongside the site's precision requirement.
    let effective_req = match &node.op {
        OpKind::Attention(params) => {
            let mask_sparsity = params.mask.required_sparsity().mask();
            req.with_sparsity(req.allowed_sparsity.intersect(mask_sparsity))
        }
        // Raw H2D weight transfer moves encoded bytes verbatim; its fidelity matches the payload.
        OpKind::WeightH2D { .. } => PrecisionReq::permissive(),
        _ => *req,
    };

    let mut best: Option<&KernelRow> = None;
    let mut rejections = Vec::new();
    let mut structural_matches = 0usize;

    for candidate in table {
        if candidate.op_tag != op_tag {
            continue;
        }
        if !candidate.sm_mask.contains(target) {
            continue;
        }
        if !candidate.encoding.matches(encoding) {
            continue;
        }
        if !candidate.head_dim.matches(head_dim) {
            continue;
        }
        structural_matches += 1;

        match effective_req.check_effects(&candidate.effects) {
            Ok(()) => {
                let replace = match best {
                    None => true,
                    Some(prev) => {
                        (candidate.priority, candidate.kernel_id)
                            < (prev.priority, prev.kernel_id)
                    }
                };
                if replace {
                    best = Some(candidate);
                }
            }
            Err(mismatches) => {
                rejections.push(CandidateRejection {
                    kernel_id: candidate.kernel_id.to_owned(),
                    mismatches,
                });
            }
        }
    }

    let Some(chosen) = best else {
        let shapes: Vec<Vec<usize>> = input_descs
            .iter()
            .chain(output_descs.iter())
            .map(|d| d.shape.clone())
            .collect();
        let detail = if structural_matches == 0 {
            format!(
                "no kernel table row for op={op_tag}, target={target}, encoding={encoding:?}, head_dim={head_dim:?}"
            )
        } else {
            let reasons: Vec<String> = rejections
                .iter()
                .map(|r| {
                    let parts: Vec<String> = r.mismatches.iter().map(ToString::to_string).collect();
                    format!("{} [{}]", r.kernel_id, parts.join(", "))
                })
                .collect();
            format!(
                "all {structural_matches} matching row(s) violated precision contract: {}",
                reasons.join("; ")
            )
        };
        return Err(PlanError::KernelSelectionRefused {
            node_id: node.id,
            node_name: node.name.clone(),
            op_tag,
            shapes,
            target,
            encoding,
            detail,
            rejections,
        });
    };

    let workspace_bytes = chosen.workspace.evaluate(input_descs, output_descs)?;
    Ok(KernelChoice {
        node_id: node.id,
        kernel_id: chosen.kernel_id.to_owned(),
        op_tag,
        target,
        effects: chosen.effects,
        workspace_bytes,
        capture_safe: chosen.capture_safe,
        vendor_prepared: chosen.workspace.is_vendor_prepared(),
    })
}

/// Resolve kernels for every node in `graph` on `target` using [`KERNEL_TABLE`].
pub fn select_kernels_for_graph(
    graph: &OpGraph,
    target: ExecTarget,
) -> Result<Vec<KernelChoice>, PlanError> {
    select_kernels_for_graph_with_table(KERNEL_TABLE, graph, target)
}

/// Resolve kernels for every node in `graph` on `target` using a caller-supplied table.
pub fn select_kernels_for_graph_with_table(
    table: &[KernelRow],
    graph: &OpGraph,
    target: ExecTarget,
) -> Result<Vec<KernelChoice>, PlanError> {
    let mut choices = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let mut input_descs = Vec::with_capacity(node.inputs.len());
        for &val_id in &node.inputs {
            let desc = graph.value_desc(val_id).ok_or_else(|| {
                PlanError::InvalidGraph(format!(
                    "node {} references unknown input value {val_id}",
                    node.id
                ))
            })?;
            input_descs.push(desc);
        }
        let mut output_descs = Vec::with_capacity(node.outputs.len());
        for &val_id in &node.outputs {
            let desc = graph.value_desc(val_id).ok_or_else(|| {
                PlanError::InvalidGraph(format!(
                    "node {} references unknown output value {val_id}",
                    node.id
                ))
            })?;
            output_descs.push(desc);
        }
        choices.push(select_kernel_from_table(
            table,
            node,
            &input_descs,
            &output_descs,
            target,
            &node.precision,
        )?);
    }
    Ok(choices)
}
