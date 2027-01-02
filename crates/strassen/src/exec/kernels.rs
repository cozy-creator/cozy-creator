//! Pure `const` kernel dispatch table and per-op precision/SM selection (`strassen::exec::kernels`).
//!
//! Every CUDA row names a real slot in `crates/strassen-kernels/csrc/include/strassen_kernels_abi.h`
//! or cuBLASLt, with the SM list, activation dtypes, head dims and workspace arguments the header
//! declares (`every_kernel_row_matches_abi_header` cross-checks them), or is an explicit
//! `KernelSource::Backend` row for an op `CudaExecBackend` still lowers itself. Library workspaces
//! are never guessed: they stay unresolved until preparation runs the vendor query (D18), and
//! planning refuses while any workspace is unresolved.

#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::exec::graph::{
    Accumulation, DType, Layout, NodeId, OpGraph, OpKind, OpNode, OpTag, OperandQuant,
    PrecisionEffects, PrecisionMismatch, PrecisionReq, QUANT_PART_ALIGN, Sparsity, TensorDesc, WeightEncoding,
    WeightFidelity,
};
use crate::kernels::SmArch;
use crate::{Memory, OutOfMemory, ShortAt, Shortage};

/// Concrete execution target architecture for kernel table selection (one per [`SmArch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecTarget {
    Sm80,
    Sm86,
    Sm89,
    Sm90,
    Sm100,
    Sm103,
    Sm120,
    Sm121,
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
        Self::Sm103,
        Self::Sm120,
        Self::Sm121,
        Self::CpuRef,
    ];

    /// Canonical string identifier (matches the `sm` entries in `strassen_kernels_abi.h`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm80 => "sm80",
            Self::Sm86 => "sm86",
            Self::Sm89 => "sm89",
            Self::Sm90 => "sm90",
            Self::Sm100 => "sm100",
            Self::Sm103 => "sm103",
            Self::Sm120 => "sm120",
            Self::Sm121 => "sm121",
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
            Self::Sm103 => SmMask::SM103,
            Self::Sm120 => SmMask::SM120,
            Self::Sm121 => SmMask::SM121,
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
            SmArch::Sm100 => Self::Sm100,
            SmArch::Sm103 => Self::Sm103,
            SmArch::Sm120 => Self::Sm120,
            SmArch::Sm121 => Self::Sm121,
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
    pub const SM103: Self = Self(1 << 5);
    pub const SM120: Self = Self(1 << 6);
    pub const SM121: Self = Self(1 << 7);
    pub const CPU_REF: Self = Self(1 << 8);

    pub const ALL_CUDA: Self = Self(
        Self::SM80.0
            | Self::SM86.0
            | Self::SM89.0
            | Self::SM90.0
            | Self::SM100.0
            | Self::SM103.0
            | Self::SM120.0
            | Self::SM121.0,
    );
    pub const ALL: Self = Self(Self::ALL_CUDA.0 | Self::CPU_REF.0);
    /// `strassen_kernels_abi.h` SM list of the INT8 `mma.sync` kernels (no INT8 tensor cores on sm103).
    pub const INT8_MMA: Self = Self(Self::ALL_CUDA.0 & !Self::SM103.0);
    /// `kernels.toml` SM list of `gemm_fp8_tma`.
    pub const FP8_TMA: Self =
        Self(Self::SM90.0 | Self::SM100.0 | Self::SM103.0 | Self::SM120.0 | Self::SM121.0);
    /// `kernels.toml` SM list of `quantize_nvfp4` (Blackwell).
    pub const NVFP4: Self = Self(Self::SM100.0 | Self::SM103.0 | Self::SM120.0 | Self::SM121.0);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, target: ExecTarget) -> bool {
        (self.0 & target.mask().0) != 0
    }
}

/// Activation (non-weight input) dtypes a [`KernelRow`] accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DTypeMask(u16);

impl DTypeMask {
    pub const BF16: Self = Self(1 << 0);
    pub const F16: Self = Self(1 << 1);
    pub const F32: Self = Self(1 << 2);
    pub const FLOAT: Self = Self(Self::BF16.0 | Self::F16.0 | Self::F32.0);
    pub const ANY: Self = Self(u16::MAX);

    #[inline]
    pub const fn contains(self, dtype: DType) -> bool {
        let bit = match dtype {
            DType::Bf16 => Self::BF16.0,
            DType::Fp16 => Self::F16.0,
            DType::F32 => Self::F32.0,
            DType::I8 => 1 << 3,
            DType::U8 => 1 << 4,
            DType::Fp8E4m3 => 1 << 5,
            DType::I32 => 1 << 6,
            DType::I64 => 1 << 7,
        };
        (self.0 & bit) != 0
    }
}

/// Activation layouts a [`KernelRow`] accepts. No registry kernel reads [`Layout::Strided`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LayoutMask(u8);

impl LayoutMask {
    pub const CONTIGUOUS: Self = Self(1 << 0);
    pub const NCHW: Self = Self(Self::CONTIGUOUS.0 | (1 << 1));
    /// `[B, S, H, D]` (FA2 / cuDNN SDPA native).
    pub const BSHD: Self = Self(Self::CONTIGUOUS.0 | (1 << 3));
    pub const DENSE: Self = Self(0b0001_1111);

    #[inline]
    pub const fn contains(self, layout: Layout) -> bool {
        let bit = match layout {
            Layout::Contiguous => 1 << 0,
            Layout::Nchw => 1 << 1,
            Layout::Nhwc => 1 << 2,
            Layout::Bshd => 1 << 3,
            Layout::Bhsd => 1 << 4,
            Layout::Strided => 1 << 5,
        };
        (self.0 & bit) != 0
    }
}

/// Weight encoding requirement on a [`KernelRow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingMatch {
    /// Weightless ops only.
    None,
    /// Primary weight has exactly this [`WeightEncoding`].
    Exact(WeightEncoding),
    /// Weightless, or a dense float (`bf16`/`f16`/`f32`) primary weight.
    DenseFloat,
    /// Any encoding (raw byte transfer, `WeightH2D`).
    Any,
}

impl EncodingMatch {
    #[inline]
    pub const fn matches(self, encoding: Option<WeightEncoding>) -> bool {
        match (self, encoding) {
            (Self::Any, _) | (Self::None | Self::DenseFloat, None) => true,
            (Self::Exact(expected), Some(actual)) => (expected as u8) == (actual as u8),
            (
                Self::DenseFloat,
                Some(WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32),
            ) => true,
            _ => false,
        }
    }
}

/// Head-dimension constraint for attention kernels, taken from `strassen_kernels_abi.h` `head_dims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadDimConstraint {
    Any,
    OneOf(&'static [i32]),
    Max(i32),
    Range { min: i32, max: i32 },
}

impl HeadDimConstraint {
    #[inline]
    pub fn matches(self, head_dim: Option<usize>) -> bool {
        match (self, head_dim) {
            (Self::Any, _) => true,
            (Self::OneOf(dims), Some(actual)) => {
                i32::try_from(actual).is_ok_and(|d| dims.contains(&d))
            }
            (Self::Max(hi), Some(actual)) => i32::try_from(actual).is_ok_and(|d| d > 0 && d <= hi),
            (Self::Range { min, max }, Some(actual)) => {
                i32::try_from(actual).is_ok_and(|d| d >= min && d <= max)
            }
            (_, None) => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::Any, _) | (_, Self::Any) => true,
            (Self::OneOf(a), Self::OneOf(b)) => a.iter().any(|x| b.contains(x)),
            (Self::OneOf(xs), Self::Max(hi)) | (Self::Max(hi), Self::OneOf(xs)) => {
                xs.iter().any(|&x| x > 0 && x <= hi)
            }
            (Self::OneOf(xs), Self::Range { min, max })
            | (Self::Range { min, max }, Self::OneOf(xs)) => {
                xs.iter().any(|&x| x >= min && x <= max)
            }
            (Self::Max(a), Self::Max(b)) => a > 0 && b > 0,
            (Self::Max(hi), Self::Range { min, max })
            | (Self::Range { min, max }, Self::Max(hi)) => min <= hi && max >= 1,
            (Self::Range { min: a0, max: a1 }, Self::Range { min: b0, max: b1 }) => {
                a0 <= b1 && b0 <= a1
            }
        }
    }
}

/// Workspace rule for one [`KernelRow`] (D18).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkspaceRule {
    /// The kernel takes no workspace argument.
    Zero,
    /// Exact bytes come from `query` (a `strassen_kernels_abi.h` `*_workspace_bytes` slot or the cuBLASLt
    /// heuristic) run during preparation; unknown at selection time.
    Prepared { query: &'static str },
}

/// Where a [`KernelRow`]'s implementation lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelSource {
    /// `strassen_kernels_abi.h` sidecar slot named by `kernel_id`.
    Sidecar,
    /// cuBLASLt `cublasLtMatmul` from the system library.
    CublasLt,
    /// CPU reference implementation (`ExecTarget::CpuRef` only).
    CpuReference,
    /// Executor-level transfer or block marker; no kernel launch.
    Runtime,
    /// `CudaExecBackend` lowers the op itself (by `OpKind` and dtype) onto registry kernels; the
    /// row names that lowering (`cuda_backend::<op>`), not a kernel. Each should become `Sidecar`
    /// rows naming the slots it calls.
    Backend,
}

/// One static entry in [`KERNEL_TABLE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelRow {
    pub kernel_id: &'static str,
    pub source: KernelSource,
    pub op_tag: OpTag,
    pub sm_mask: SmMask,
    pub activation: DTypeMask,
    pub layouts: LayoutMask,
    pub encoding: EncodingMatch,
    pub head_dim: HeadDimConstraint,
    pub supports_gqa: bool,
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
    /// `None` until preparation answers `workspace_query` ([`resolve_workspaces`]).
    pub workspace_bytes: Option<u64>,
    pub workspace_query: Option<String>,
    pub capture_safe: bool,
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
    #[error("request canceled during planning")]
    Cancelled,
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
    #[error(
        "workspace of '{kernel_id}' at node {node_id} is unknown until preparation runs '{query}'"
    )]
    WorkspaceUnresolved {
        node_id: NodeId,
        kernel_id: String,
        query: String,
    },
    /// The kernel's library doesn't take these shapes on this card, and the type has no other kernel.
    #[error("'{kernel_id}' declines the shapes of '{node_name}'")]
    KernelDeclined { kernel_id: String, node_name: String },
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
    #[error(
        "residency search exhausted before finding a feasible plan (min_floor={min_floor_bytes} B <= cap={cap_bytes} B, evaluated {candidates_evaluated} candidate(s)): {detail}"
    )]
    SearchExhausted {
        min_floor_bytes: u64,
        cap_bytes: u64,
        candidates_evaluated: usize,
        detail: String,
    },
}

impl PlanError {
    /// What the GPU lacks for the smallest plan.
    pub fn out_of_memory(&self) -> Option<OutOfMemory> {
        let &Self::InfeasibleFloor { min_floor_bytes, cap_bytes, .. } = self else { return None };
        let short = Shortage { asked: Some(min_floor_bytes), limit: Some(cap_bytes), ..Shortage::of(Memory::Gpu, ShortAt::Prepare) };
        Some(OutOfMemory { short, detail: self.to_string() })
    }
}

const EXACT: PrecisionEffects = PrecisionEffects::EXACT_DENSE_F32;

const fn half_prob_attention(accumulation: Accumulation) -> PrecisionEffects {
    PrecisionEffects {
        accumulation,
        ..EXACT
    }
}

const fn exact_sparsity(sparsity: Sparsity) -> PrecisionEffects {
    PrecisionEffects { sparsity, ..EXACT }
}

const fn int8_attention(sparsity: Sparsity) -> PrecisionEffects {
    PrecisionEffects {
        operand_quant: OperandQuant::Int8,
        sparsity,
        ..EXACT
    }
}

/// A quantized-weight GEMM: `operand` is what it quantizes the activation to.
const fn quant_linear(
    operand_quant: OperandQuant,
    weight_fidelity: WeightFidelity,
    accumulation: Accumulation,
) -> PrecisionEffects {
    PrecisionEffects {
        operand_quant,
        weight_fidelity,
        accumulation,
        ..EXACT
    }
}

const CUBLASLT_WORKSPACE: WorkspaceRule = WorkspaceRule::Prepared {
    query: "cublasLtMatmulAlgoGetHeuristic",
};

const BASE: KernelRow = KernelRow {
    kernel_id: "",
    source: KernelSource::Sidecar,
    op_tag: OpTag::BlockEnter,
    sm_mask: SmMask::ALL_CUDA,
    activation: DTypeMask::ANY,
    layouts: LayoutMask::DENSE,
    encoding: EncodingMatch::None,
    head_dim: HeadDimConstraint::Any,
    supports_gqa: false,
    effects: EXACT,
    workspace: WorkspaceRule::Zero,
    capture_safe: true,
    priority: 10,
};

/// `strassen_kernels_abi.h` row for every CUDA SM, weight encoding matching its activation dtype.
#[rustfmt::skip]
const fn sidecar(kernel_id: &'static str, op_tag: OpTag, activation: DTypeMask, encoding: EncodingMatch, workspace: WorkspaceRule) -> KernelRow {
    KernelRow { kernel_id, op_tag, activation, encoding, workspace, ..BASE }
}

#[rustfmt::skip]
const fn attention(kernel_id: &'static str, sm_mask: SmMask, activation: DTypeMask, head_dim: HeadDimConstraint, effects: PrecisionEffects, workspace: WorkspaceRule, priority: u16) -> KernelRow {
    KernelRow { kernel_id, op_tag: OpTag::Attention, sm_mask, activation, layouts: LayoutMask::BSHD, head_dim, effects, workspace, priority, ..BASE }
}

#[rustfmt::skip]
const fn cublaslt(kernel_id: &'static str, activation: DTypeMask, w: WeightEncoding) -> KernelRow {
    KernelRow { kernel_id, source: KernelSource::CublasLt, op_tag: OpTag::Linear, activation, encoding: EncodingMatch::Exact(w), workspace: CUBLASLT_WORKSPACE, ..BASE }
}

/// Linear of a BF16 activation over a weight packed per [`WeightEncoding::quant_layout`].
#[rustfmt::skip]
const fn quant_gemm(kernel_id: &'static str, sm_mask: SmMask, w: WeightEncoding, effects: PrecisionEffects, workspace: WorkspaceRule) -> KernelRow {
    KernelRow { kernel_id, op_tag: OpTag::Linear, sm_mask, activation: DTypeMask::BF16, encoding: EncodingMatch::Exact(w), effects, workspace, ..BASE }
}

/// The registry kernel the CUDA backend runs first to quantize a quantized GEMM's activation into
/// the row's workspace (`Prepared { query }` names it).
pub fn input_quantizer(kernel_id: &str) -> Option<&'static str> {
    match kernel_id {
        "gemm_int8_mma" => Some("quantize_int8_hadamard"),
        "gemm_fp8_tma" => Some("quantize_fp8_rowwise"),
        "cublaslt_matmul_nvfp4" => Some("quantize_nvfp4"),
        _ => None,
    }
}

#[rustfmt::skip]
const fn cpu(kernel_id: &'static str, op_tag: OpTag, effects: PrecisionEffects) -> KernelRow {
    KernelRow { kernel_id, source: KernelSource::CpuReference, op_tag, sm_mask: SmMask::CPU_REF, activation: DTypeMask::FLOAT, encoding: EncodingMatch::DenseFloat, effects, ..BASE }
}

#[rustfmt::skip]
const fn runtime(kernel_id: &'static str, op_tag: OpTag, sm_mask: SmMask, encoding: EncodingMatch) -> KernelRow {
    KernelRow { kernel_id, source: KernelSource::Runtime, op_tag, sm_mask, encoding, priority: 0, ..BASE }
}

#[rustfmt::skip]
const fn backend(kernel_id: &'static str, op_tag: OpTag, encoding: EncodingMatch) -> KernelRow {
    KernelRow { kernel_id, source: KernelSource::Backend, op_tag, activation: DTypeMask::FLOAT, encoding, priority: 50, ..BASE }
}

#[rustfmt::skip]
const fn conv2d(kernel_id: &'static str, activation: DTypeMask, w: EncodingMatch, query: &'static str) -> KernelRow {
    KernelRow { layouts: LayoutMask::NCHW, ..sidecar(kernel_id, OpTag::Conv2d, activation, w, WorkspaceRule::Prepared { query }) }
}

const BF16: DTypeMask = DTypeMask::BF16;
const F16: DTypeMask = DTypeMask::F16;
const F32: DTypeMask = DTypeMask::F32;
const BF16_F32: DTypeMask = DTypeMask(DTypeMask::BF16.0 | DTypeMask::F32.0);
const HALF: DTypeMask = DTypeMask(DTypeMask::BF16.0 | DTypeMask::F16.0);
const W_BF16: EncodingMatch = EncodingMatch::Exact(WeightEncoding::Bf16);
const W_F16: EncodingMatch = EncodingMatch::Exact(WeightEncoding::F16);
const W_F32: EncodingMatch = EncodingMatch::Exact(WeightEncoding::F32);
const W_INT8: EncodingMatch = EncodingMatch::Exact(WeightEncoding::Int8);
const W_W4A8: EncodingMatch = EncodingMatch::Exact(WeightEncoding::W4a8);
const NO_W: EncodingMatch = EncodingMatch::None;
const ZERO: WorkspaceRule = WorkspaceRule::Zero;
const INT8_MOD_LINEAR_EFFECTS: PrecisionEffects = PrecisionEffects {
    operand_quant: OperandQuant::Int8,
    weight_fidelity: WeightFidelity::Int8,
    accumulation: Accumulation::I32,
    ..EXACT
};

/// The ggml kernels of the CUDA backend are named `cuda_backend::<encoding>_<linear|moe|embedding>`.
#[rustfmt::skip]
const fn ggml_linear(kernel_id: &'static str, w: WeightEncoding) -> KernelRow {
    let effects = quant_linear(OperandQuant::Int8, w.fidelity(), Accumulation::F32);
    KernelRow { effects, workspace: WorkspaceRule::Prepared { query: "ggml_linear_workspace_bytes" }, priority: 10, ..backend(kernel_id, OpTag::Linear, EncodingMatch::Exact(w)) }
}

/// The same product with its inputs as they are ([`OpGraph::keep_inputs_whole`](super::graph::OpGraph::keep_inputs_whole)): the weights are unpacked first.
/// It comes after ggml's own, so only a node that forbids rounding takes it.
#[rustfmt::skip]
const fn whole_linear(kernel_id: &'static str, w: WeightEncoding) -> KernelRow {
    let effects = PrecisionEffects { weight_fidelity: w.fidelity(), ..EXACT };
    KernelRow { activation: BF16_F32, effects, workspace: WorkspaceRule::Prepared { query: "whole_linear_workspace_bytes" }, priority: 20, ..backend(kernel_id, OpTag::Linear, EncodingMatch::Exact(w)) }
}

#[rustfmt::skip]
const fn ggml_moe(kernel_id: &'static str, w: WeightEncoding) -> KernelRow {
    let effects = quant_linear(OperandQuant::Int8, w.fidelity(), Accumulation::F32);
    KernelRow { effects, workspace: WorkspaceRule::Prepared { query: "moe_workspace_bytes" }, capture_safe: false, ..backend(kernel_id, OpTag::Moe, EncodingMatch::Exact(w)) }
}

/// Experts in 8 bits, or in 4 and unpacked first.
#[rustfmt::skip]
const fn int8_moe(w: WeightEncoding) -> KernelRow {
    let effects = quant_linear(OperandQuant::Int8, w.fidelity(), Accumulation::I32);
    KernelRow { sm_mask: SmMask::INT8_MMA, activation: DTypeMask::BF16, effects, workspace: WorkspaceRule::Prepared { query: "moe_workspace_bytes" }, ..backend("cuda_backend::int8_moe", OpTag::Moe, EncodingMatch::Exact(w)) }
}

#[rustfmt::skip]
const fn ggml_embedding(kernel_id: &'static str, w: WeightEncoding) -> KernelRow {
    let effects = PrecisionEffects { weight_fidelity: w.fidelity(), ..EXACT };
    KernelRow { activation: DTypeMask::ANY, effects, workspace: WorkspaceRule::Prepared { query: "ggml_embedding_workspace_bytes" }, priority: 10, ..backend(kernel_id, OpTag::Embedding, EncodingMatch::Exact(w)) }
}

#[rustfmt::skip]
const fn quantized_cpu(kernel_id: &'static str, op_tag: OpTag, activation: DTypeMask, w: WeightEncoding) -> KernelRow {
    let effects = PrecisionEffects { weight_fidelity: w.fidelity(), ..EXACT };
    KernelRow { activation, encoding: EncodingMatch::Exact(w), ..cpu(kernel_id, op_tag, effects) }
}

/// The encoding and the op of a CUDA ggml kernel, by its name.
pub(crate) fn ggml_kernel(kernel_id: &str) -> Option<(WeightEncoding, OpTag)> {
    let (encoding, op) = kernel_id.strip_prefix("cuda_backend::")?.rsplit_once('_')?;
    let op = match op {
        "linear" => OpTag::Linear,
        "moe" => OpTag::Moe,
        "embedding" => OpTag::Embedding,
        _ => return None,
    };
    let encoding = WeightEncoding::ALL.iter().find(|e| e.is_ggml() && e.as_str() == encoding)?;
    Some((*encoding, op))
}

/// The encoding of a linear over a ggml weight that leaves its inputs as they are.
pub(crate) fn whole_linear_kernel(kernel_id: &str) -> Option<WeightEncoding> {
    ggml_kernel(kernel_id.strip_suffix("_whole")?).map(|(encoding, _)| encoding)
}

/// Whether `kernel_id` is a CUDA linear over a ggml weight that rounds its inputs to 8 bits.
pub(crate) fn is_cuda_ggml_linear_kernel(kernel_id: &str) -> bool {
    matches!(ggml_kernel(kernel_id), Some((_, OpTag::Linear)))
}

/// Every row names a real implementation; see `every_kernel_row_matches_kernels_toml`.
#[rustfmt::skip]
pub const KERNEL_TABLE: &[KernelRow] = &[
    sidecar("rms_norm_bf16", OpTag::RmsNorm, BF16, EncodingMatch::DenseFloat, ZERO),
    sidecar("rms_norm_f16", OpTag::RmsNorm, F16, EncodingMatch::DenseFloat, ZERO),
    sidecar("rms_norm_f32", OpTag::RmsNorm, F32, EncodingMatch::DenseFloat, ZERO),
    sidecar("layer_norm_bf16", OpTag::LayerNorm, BF16, EncodingMatch::DenseFloat, ZERO),
    sidecar("layer_norm_f16", OpTag::LayerNorm, F16, EncodingMatch::DenseFloat, ZERO),
    sidecar("layer_norm_f32", OpTag::LayerNorm, F32, EncodingMatch::DenseFloat, ZERO),
    sidecar("group_norm_bf16", OpTag::GroupNorm, BF16, EncodingMatch::DenseFloat, ZERO),
    sidecar("group_norm_f16", OpTag::GroupNorm, F16, EncodingMatch::DenseFloat, ZERO),
    cublaslt("cublaslt_matmul_bf16", BF16, WeightEncoding::Bf16),
    cublaslt("cublaslt_matmul_f16", F16, WeightEncoding::F16),
    cublaslt("cublaslt_matmul_f32", F32, WeightEncoding::F32),
    // Quantized lanes, W8A8 and W4A4.
    quant_gemm("gemm_int8_mma", SmMask::INT8_MMA, WeightEncoding::Int8, quant_linear(OperandQuant::Int8, WeightFidelity::Int8, Accumulation::I32), WorkspaceRule::Prepared { query: "quantize_int8_hadamard" }),
    // Unpacked first, then the same product.
    quant_gemm("gemm_int8_mma", SmMask::INT8_MMA, WeightEncoding::W4a8, quant_linear(OperandQuant::Int8, WeightFidelity::W4a8, Accumulation::I32), WorkspaceRule::Prepared { query: "quantize_int8_hadamard" }),
    quant_gemm("gemm_fp8_tma", SmMask::FP8_TMA, WeightEncoding::Fp8, quant_linear(OperandQuant::Fp8, WeightFidelity::Fp8, Accumulation::F32), WorkspaceRule::Prepared { query: "quantize_fp8_rowwise" }),
    KernelRow { kernel_id: "cublaslt_matmul_fp8", source: KernelSource::CublasLt, op_tag: OpTag::Linear, sm_mask: SmMask::SM89, activation: BF16, encoding: EncodingMatch::Exact(WeightEncoding::Fp8), effects: quant_linear(OperandQuant::Fp8, WeightFidelity::Fp8, Accumulation::F32), workspace: CUBLASLT_WORKSPACE, priority: 20, ..BASE },
    KernelRow { source: KernelSource::CublasLt, ..quant_gemm("cublaslt_matmul_nvfp4", SmMask::NVFP4, WeightEncoding::NvFp4, quant_linear(OperandQuant::NvFp4, WeightFidelity::NvFp4, Accumulation::F32), WorkspaceRule::Prepared { query: "quantize_nvfp4" }) },
    // Native GGML block-quantized linears (`strassen_ggml_mmvq` for M <= 8 decode, `strassen_ggml_mmq` for M > 8 prefill).
    ggml_linear("cuda_backend::ggml_q8_0_linear", WeightEncoding::GgmlQ8_0),
    ggml_linear("cuda_backend::ggml_q4_0_linear", WeightEncoding::GgmlQ4_0),
    ggml_linear("cuda_backend::ggml_q4_1_linear", WeightEncoding::GgmlQ4_1),
    ggml_linear("cuda_backend::ggml_q5_0_linear", WeightEncoding::GgmlQ5_0),
    ggml_linear("cuda_backend::ggml_q5_1_linear", WeightEncoding::GgmlQ5_1),
    ggml_linear("cuda_backend::ggml_q4k_linear", WeightEncoding::GgmlQ4K),
    ggml_linear("cuda_backend::ggml_q5k_linear", WeightEncoding::GgmlQ5K),
    ggml_linear("cuda_backend::ggml_q6k_linear", WeightEncoding::GgmlQ6K),
    whole_linear("cuda_backend::ggml_q8_0_linear_whole", WeightEncoding::GgmlQ8_0),
    whole_linear("cuda_backend::ggml_q4_0_linear_whole", WeightEncoding::GgmlQ4_0),
    whole_linear("cuda_backend::ggml_q4_1_linear_whole", WeightEncoding::GgmlQ4_1),
    whole_linear("cuda_backend::ggml_q5_0_linear_whole", WeightEncoding::GgmlQ5_0),
    whole_linear("cuda_backend::ggml_q5_1_linear_whole", WeightEncoding::GgmlQ5_1),
    whole_linear("cuda_backend::ggml_q4k_linear_whole", WeightEncoding::GgmlQ4K),
    whole_linear("cuda_backend::ggml_q5k_linear_whole", WeightEncoding::GgmlQ5K),
    whole_linear("cuda_backend::ggml_q6k_linear_whole", WeightEncoding::GgmlQ6K),
    // Attention: exact kernels outrank lossy ones; cuDNN workspace comes from its own query.
    // The CUDA backend launches the FA2 kernels at head_dim 128 only (MHA); other head dims <= 256
    // and native GQA (`heads % kv_heads == 0`) route to cuDNN; single-head `head_dim > 256`
    // (such as VAE attention) routes to dedicated tiled rows (`single_head_sdpa_tiled_*`) that
    // compute scores/softmax in F32 then cast probabilities to BF16/F16 before `P @ V` (so their
    // declared `accumulation` is honestly `Bf16` / `F16`, NOT `EXACT`).
    attention("flash_attention_bf16", SmMask::ALL_CUDA, BF16, HeadDimConstraint::OneOf(&[128]), EXACT, ZERO, 10),
    attention("flash_attention_d128_causal", SmMask::ALL_CUDA, BF16, HeadDimConstraint::OneOf(&[128]), exact_sparsity(Sparsity::Causal), ZERO, 5),
    KernelRow { supports_gqa: true, ..attention("cudnn_sdpa_bf16", SmMask::ALL_CUDA, BF16, HeadDimConstraint::Max(256), EXACT, WorkspaceRule::Prepared { query: "cudnn_sdpa_workspace_bytes" }, 20) },
    KernelRow { supports_gqa: true, ..attention("cudnn_sdpa_f16", SmMask::ALL_CUDA, F16, HeadDimConstraint::Max(256), EXACT, WorkspaceRule::Prepared { query: "cudnn_sdpa_workspace_bytes" }, 20) },
    KernelRow { supports_gqa: true, ..attention("cudnn_sdpa_causal_bf16", SmMask::ALL_CUDA, BF16, HeadDimConstraint::Max(256), exact_sparsity(Sparsity::Causal), WorkspaceRule::Prepared { query: "cudnn_sdpa_workspace_bytes" }, 20) },
    KernelRow { supports_gqa: true, ..attention("cudnn_sdpa_causal_f16", SmMask::ALL_CUDA, F16, HeadDimConstraint::Max(256), exact_sparsity(Sparsity::Causal), WorkspaceRule::Prepared { query: "cudnn_sdpa_workspace_bytes" }, 20) },
    KernelRow { source: KernelSource::Backend, ..attention("cuda_backend::single_head_sdpa_tiled_bf16", SmMask::ALL_CUDA, BF16, HeadDimConstraint::Range { min: 257, max: 4096 }, half_prob_attention(Accumulation::Bf16), WorkspaceRule::Prepared { query: "single_head_sdpa_tiled_workspace_bytes" }, 25) },
    KernelRow { source: KernelSource::Backend, ..attention("cuda_backend::single_head_sdpa_tiled_f16", SmMask::ALL_CUDA, F16, HeadDimConstraint::Range { min: 257, max: 4096 }, half_prob_attention(Accumulation::F16), WorkspaceRule::Prepared { query: "single_head_sdpa_tiled_workspace_bytes" }, 25) },
    attention("attention_int8_mma", SmMask::INT8_MMA, BF16, HeadDimConstraint::OneOf(strassen_kernels::abi::ATTENTION_INT8_MMA_HEAD_DIMS), int8_attention(Sparsity::Dense), WorkspaceRule::Prepared { query: "attention_workspace_bytes" }, 40),
    KernelRow { supports_gqa: true, ..attention("block_sparse_attention_int8_mma", SmMask::INT8_MMA, BF16, HeadDimConstraint::OneOf(strassen_kernels::abi::BLOCK_SPARSE_ATTENTION_INT8_MMA_HEAD_DIMS), int8_attention(Sparsity::BlockSparse), WorkspaceRule::Prepared { query: "block_sparse_attention_workspace_bytes" }, 40) },
    sidecar("qk_norm_rope_bf16", OpTag::QkNormRope, BF16, W_BF16, ZERO),
    conv2d("cudnn_conv2d_bf16_ex", BF16, W_BF16, "cudnn_conv2d_workspace_bytes"),
    conv2d("cudnn_conv2d_f16_ex", F16, W_F16, "cudnn_conv2d_f16_workspace_bytes"),
    sidecar("cudnn_conv3d_bf16_ex", OpTag::Conv3d, BF16, W_BF16, WorkspaceRule::Prepared { query: "cudnn_conv3d_workspace_bytes" }),
    sidecar("cudnn_conv3d_f16_ex", OpTag::Conv3d, F16, W_F16, WorkspaceRule::Prepared { query: "cudnn_conv3d_workspace_bytes" }),
    sidecar("cudnn_conv3d_f32_ex", OpTag::Conv3d, F32, W_F32, WorkspaceRule::Prepared { query: "cudnn_conv3d_workspace_bytes" }),
    sidecar("cudnn_conv3d_ndhwc_bf16", OpTag::CausalConv3d, BF16, W_BF16, WorkspaceRule::Prepared { query: "cudnn_conv3d_workspace_bytes" }),
    sidecar("cudnn_conv3d_ndhwc_f16", OpTag::CausalConv3d, F16, W_F16, WorkspaceRule::Prepared { query: "cudnn_conv3d_workspace_bytes" }),
    sidecar("cast", OpTag::Cast, DTypeMask::FLOAT, NO_W, ZERO),
    sidecar("copy_strided", OpTag::Reshape, DTypeMask::ANY, NO_W, ZERO),
    sidecar("copy_strided", OpTag::Slice, DTypeMask::ANY, NO_W, ZERO),
    runtime("cuMemcpyHtoDAsync", OpTag::WeightH2D, SmMask::ALL_CUDA, EncodingMatch::Any),
    runtime("cpu_ref_weight_h2d", OpTag::WeightH2D, SmMask::CPU_REF, EncodingMatch::Any),
    runtime("block_enter", OpTag::BlockEnter, SmMask::ALL, NO_W),
    runtime("block_exit", OpTag::BlockExit, SmMask::ALL, NO_W),
    cpu("cpu_ref_rms_norm", OpTag::RmsNorm, EXACT),
    cpu("cpu_ref_layer_norm", OpTag::LayerNorm, EXACT),
    cpu("cpu_ref_group_norm", OpTag::GroupNorm, EXACT),
    cpu("cpu_ref_linear", OpTag::Linear, EXACT),
    quantized_cpu("cpu_ref_ggml_q8_0_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ8_0),
    quantized_cpu("cpu_ref_ggml_q4_0_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ4_0),
    quantized_cpu("cpu_ref_ggml_q4_1_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ4_1),
    quantized_cpu("cpu_ref_ggml_q5_0_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ5_0),
    quantized_cpu("cpu_ref_ggml_q5_1_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ5_1),
    quantized_cpu("cpu_ref_ggml_q4k_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ4K),
    quantized_cpu("cpu_ref_ggml_q5k_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ5K),
    quantized_cpu("cpu_ref_ggml_q6k_linear", OpTag::Linear, DTypeMask::FLOAT, WeightEncoding::GgmlQ6K),
    cpu("cpu_ref_modulate", OpTag::Modulate, EXACT),
    cpu("cpu_ref_modulate_linear", OpTag::ModulateLinear, EXACT),
    cpu("cpu_ref_gate_residual", OpTag::GateResidual, EXACT),
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_attention", OpTag::Attention, EXACT) },
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_attention_causal", OpTag::Attention, exact_sparsity(Sparsity::Causal)) },
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_attention_block_sparse", OpTag::Attention, exact_sparsity(Sparsity::BlockSparse)) },
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_masked_attention", OpTag::MaskedAttention, EXACT) },
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_masked_attention_causal", OpTag::MaskedAttention, exact_sparsity(Sparsity::Causal)) },
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_masked_attention_block_sparse", OpTag::MaskedAttention, exact_sparsity(Sparsity::BlockSparse)) },
    cpu("cpu_ref_rope", OpTag::RoPE, EXACT),
    cpu("cpu_ref_qk_norm_rope", OpTag::QkNormRope, EXACT),
    cpu("cpu_ref_silu_mul", OpTag::SiluMul, EXACT),
    cpu("cpu_ref_conv2d", OpTag::Conv2d, EXACT),
    cpu("cpu_ref_conv3d", OpTag::Conv3d, EXACT),
    cpu("cpu_ref_causal_conv3d", OpTag::CausalConv3d, EXACT),
    cpu("cpu_ref_elementwise", OpTag::Elementwise, EXACT),
    cpu("cpu_ref_cast", OpTag::Cast, EXACT),
    cpu("cpu_ref_reshape", OpTag::Reshape, EXACT),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_slice", OpTag::Slice, EXACT) },
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_slice_at", OpTag::SliceAt, EXACT) },
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_write_slice", OpTag::WriteSlice, EXACT) },
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_to_ram", OpTag::ToRam, EXACT) },
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_from_ram", OpTag::FromRam, EXACT) },
    cpu("cpu_ref_concat", OpTag::Concat, EXACT),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_pad", OpTag::Pad, EXACT) },
    KernelRow { activation: DTypeMask::ANY, layouts: LayoutMask::NCHW, ..cpu("cpu_ref_upsample_nearest_2x", OpTag::UpsampleNearest2x, EXACT) },
    // Ops `CudaExecBackend` lowers without a registry-named row yet.
    backend("cuda_backend::elementwise", OpTag::Elementwise, NO_W),
    KernelRow { workspace: WorkspaceRule::Prepared { query: "quick_gelu_workspace_bytes" }, ..backend("cuda_backend::quick_gelu", OpTag::QuickGelu, NO_W) },
    KernelRow { activation: DTypeMask::ANY, ..backend("cuda_backend::expand", OpTag::Expand, NO_W) },
    KernelRow { workspace: WorkspaceRule::Prepared { query: "scale_by_workspace_bytes" }, ..backend("cuda_backend::scale_by", OpTag::ScaleBy, NO_W) },
    KernelRow { activation: DTypeMask::ANY, ..backend("cuda_backend::shard_sequence", OpTag::ShardSequence, NO_W) },
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::gather_sequence", OpTag::GatherSequence, NO_W) },
    KernelRow { workspace: WorkspaceRule::Prepared { query: "moe_workspace_bytes" }, capture_safe: false, ..backend("cuda_backend::moe", OpTag::Moe, EncodingMatch::DenseFloat) },
    int8_moe(WeightEncoding::Int8),
    int8_moe(WeightEncoding::W4a8),
    ggml_moe("cuda_backend::ggml_q8_0_moe", WeightEncoding::GgmlQ8_0),
    ggml_moe("cuda_backend::ggml_q4_0_moe", WeightEncoding::GgmlQ4_0),
    ggml_moe("cuda_backend::ggml_q4_1_moe", WeightEncoding::GgmlQ4_1),
    ggml_moe("cuda_backend::ggml_q5_0_moe", WeightEncoding::GgmlQ5_0),
    ggml_moe("cuda_backend::ggml_q5_1_moe", WeightEncoding::GgmlQ5_1),
    ggml_moe("cuda_backend::ggml_q4k_moe", WeightEncoding::GgmlQ4K),
    ggml_moe("cuda_backend::ggml_q5k_moe", WeightEncoding::GgmlQ5K),
    ggml_moe("cuda_backend::ggml_q6k_moe", WeightEncoding::GgmlQ6K),
    KernelRow { source: KernelSource::Backend, op_tag: OpTag::MaskedAttention, supports_gqa: true, ..attention("cuda_backend::int8_block_sparse_attention_key_bias", SmMask::INT8_MMA, BF16, HeadDimConstraint::OneOf(&[128]), int8_attention(Sparsity::BlockSparse), WorkspaceRule::Prepared { query: "int8_attention_key_bias_workspace_bytes" }, 40) },
    KernelRow { source: KernelSource::Backend, op_tag: OpTag::MaskedAttention, supports_gqa: true, ..attention("cuda_backend::int8_attention_key_bias", SmMask::INT8_MMA, BF16, HeadDimConstraint::OneOf(strassen_kernels::abi::ATTENTION_INT8_MMA_HEAD_DIMS), int8_attention(Sparsity::Dense), WorkspaceRule::Prepared { query: "int8_attention_key_bias_workspace_bytes" }, 40) },
    KernelRow { kernel_id: "cuda_backend::masked_sdpa_dense", source: KernelSource::Backend, op_tag: OpTag::MaskedAttention, activation: DTypeMask::FLOAT, layouts: LayoutMask::BSHD, supports_gqa: true, capture_safe: false, effects: EXACT, workspace: WorkspaceRule::Prepared { query: "masked_sdpa_workspace_bytes" }, priority: 30, ..BASE },
    KernelRow { kernel_id: "cuda_backend::masked_sdpa_causal", source: KernelSource::Backend, op_tag: OpTag::MaskedAttention, activation: DTypeMask::FLOAT, layouts: LayoutMask::BSHD, supports_gqa: true, capture_safe: false, effects: exact_sparsity(Sparsity::Causal), workspace: WorkspaceRule::Prepared { query: "masked_sdpa_workspace_bytes" }, priority: 30, ..BASE },
    KernelRow { kernel_id: "cuda_backend::masked_sdpa_block", source: KernelSource::Backend, op_tag: OpTag::MaskedAttention, activation: DTypeMask::FLOAT, layouts: LayoutMask::BSHD, supports_gqa: true, capture_safe: false, effects: exact_sparsity(Sparsity::BlockSparse), workspace: WorkspaceRule::Prepared { query: "masked_sdpa_workspace_bytes" }, priority: 30, ..BASE },
    KernelRow { capture_safe: false, ..backend("cuda_backend::timestep_embedding", OpTag::TimestepEmbedding, NO_W) },
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::tap", OpTag::Tap, NO_W) },
    backend("cuda_backend::rope", OpTag::RoPE, NO_W),
    KernelRow { workspace: WorkspaceRule::Prepared { query: "modulate_workspace_bytes" }, ..backend("cuda_backend::modulate", OpTag::Modulate, EncodingMatch::DenseFloat) },
    KernelRow { workspace: CUBLASLT_WORKSPACE, ..backend("cuda_backend::modulate_linear", OpTag::ModulateLinear, EncodingMatch::DenseFloat) },
    KernelRow { sm_mask: SmMask::INT8_MMA, activation: BF16, effects: INT8_MOD_LINEAR_EFFECTS, workspace: WorkspaceRule::Prepared { query: "modulate_linear_int8_workspace_bytes" }, ..backend("cuda_backend::modulate_linear_int8", OpTag::ModulateLinear, W_INT8) },
    KernelRow { sm_mask: SmMask::INT8_MMA, activation: BF16, effects: PrecisionEffects { weight_fidelity: WeightFidelity::W4a8, ..INT8_MOD_LINEAR_EFFECTS }, workspace: WorkspaceRule::Prepared { query: "modulate_linear_int8_workspace_bytes" }, ..backend("cuda_backend::modulate_linear_int8", OpTag::ModulateLinear, W_W4A8) },
    KernelRow { workspace: WorkspaceRule::Prepared { query: "gate_residual_workspace_bytes" }, ..backend("cuda_backend::gate_residual", OpTag::GateResidual, NO_W) },
    KernelRow { activation: DTypeMask::ANY, ..backend("cuda_backend::concat", OpTag::Concat, NO_W) },
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::slice_at", OpTag::SliceAt, NO_W) },
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::write_slice", OpTag::WriteSlice, NO_W) },
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::to_ram", OpTag::ToRam, NO_W) },
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::from_ram", OpTag::FromRam, NO_W) },
    KernelRow { activation: DTypeMask::ANY, ..backend("cuda_backend::pad", OpTag::Pad, NO_W) },
    KernelRow { activation: DTypeMask::ANY, layouts: LayoutMask::NCHW, ..backend("cuda_backend::upsample_nearest_2x", OpTag::UpsampleNearest2x, NO_W) },
    backend("cuda_backend::silu_mul", OpTag::SiluMul, NO_W),
    // F32 conv2d has no cuDNN registry slot; the backend lowers it with a workspace.
    KernelRow { activation: F32, layouts: LayoutMask::NCHW, workspace: WorkspaceRule::Prepared { query: "cudnn_conv2d_workspace_bytes" }, ..backend("cuda_backend::conv2d_f32", OpTag::Conv2d, W_F32) },
    // Vision lowerings: activation and weight domains are what each kernel reads; `cuda_bind`
    // checks the operand shapes and the encodings these rows cannot express.
    backend("cuda_backend::weight_const", OpTag::WeightConst, EncodingMatch::DenseFloat),
    backend("cuda_backend::permute", OpTag::Permute, NO_W),
    backend("cuda_backend::pixel_shuffle", OpTag::PixelShuffle, NO_W),
    backend("cuda_backend::pad_2d", OpTag::Pad2d, NO_W),
    backend("cuda_backend::batch_norm_2d", OpTag::BatchNorm2d, W_F32),
    backend("cuda_backend::adaptive_avg_pool_2d", OpTag::AdaptiveAvgPool2d, NO_W),
    backend("cuda_backend::interpolate_2d_bilinear", OpTag::Interpolate2dBilinear, NO_W),
    backend("cuda_backend::interpolate_2d_bicubic", OpTag::Interpolate2dBicubic, NO_W),
    KernelRow { activation: BF16_F32, ..backend("cuda_backend::window_partition_shift", OpTag::WindowPartitionShift, NO_W) },
    KernelRow { activation: BF16_F32, ..backend("cuda_backend::window_attention", OpTag::WindowAttention, NO_W) },
    KernelRow { activation: HALF, supports_gqa: true, ..backend("cuda_backend::window_attention_3d", OpTag::WindowAttention3d, NO_W) },
    KernelRow { activation: BF16_F32, ..backend("cuda_backend::window_unpartition_unshift", OpTag::WindowUnpartitionUnshift, NO_W) },
    // Strip-tiled im2col + cuBLASLt: its im2col and output strips come from a planned workspace.
    KernelRow { activation: BF16_F32, layouts: LayoutMask::NCHW, workspace: WorkspaceRule::Prepared { query: "deform_conv2d_im2col_bytes" }, ..backend("cuda_backend::deform_conv2d", OpTag::DeformConv2d, EncodingMatch::DenseFloat) },
    backend("cuda_backend::mul_spatial_gate", OpTag::MulSpatialGate, NO_W),
    KernelRow { activation: F32, ..backend("cuda_backend::l2_normalize_rows", OpTag::L2NormalizeRows, NO_W) },
    KernelRow { activation: F32, ..backend("cuda_backend::bmm_nt", OpTag::BmmNT, NO_W) },
    KernelRow { activation: F32, ..backend("cuda_backend::scale_softmax_rows", OpTag::ScaleSoftmaxRows, EncodingMatch::DenseFloat) },
    KernelRow { activation: F32, workspace: WorkspaceRule::Prepared { query: "conv1d_workspace_bytes" }, ..backend("cuda_backend::conv1d_f32", OpTag::Conv1d, EncodingMatch::DenseFloat) },
    KernelRow { activation: F32, ..backend("cuda_backend::conv_transpose1d_f32", OpTag::ConvTranspose1d, W_F32) },
    KernelRow { activation: F32, ..backend("cuda_backend::snake1d_f32", OpTag::Snake1d, W_F32) },
    KernelRow { activation: F32, ..backend("cuda_backend::kaiser_sinc_resample1d_f32", OpTag::KaiserSincResample1d, W_F32) },
    cpu("cpu_ref_weight_const", OpTag::WeightConst, EXACT),
    cpu("cpu_ref_permute", OpTag::Permute, EXACT),
    cpu("cpu_ref_pixel_shuffle", OpTag::PixelShuffle, EXACT),
    cpu("cpu_ref_pad_2d", OpTag::Pad2d, EXACT),
    cpu("cpu_ref_batch_norm_2d", OpTag::BatchNorm2d, EXACT),
    cpu("cpu_ref_adaptive_avg_pool_2d", OpTag::AdaptiveAvgPool2d, EXACT),
    cpu("cpu_ref_interpolate_2d_bilinear", OpTag::Interpolate2dBilinear, EXACT),
    cpu("cpu_ref_interpolate_2d_bicubic", OpTag::Interpolate2dBicubic, EXACT),
    cpu("cpu_ref_window_partition_shift", OpTag::WindowPartitionShift, EXACT),
    cpu("cpu_ref_window_attention", OpTag::WindowAttention, EXACT),
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_window_attention_3d", OpTag::WindowAttention3d, EXACT) },
    cpu("cpu_ref_window_unpartition_unshift", OpTag::WindowUnpartitionUnshift, EXACT),
    cpu("cpu_ref_deform_conv2d", OpTag::DeformConv2d, EXACT),
    cpu("cpu_ref_mul_spatial_gate", OpTag::MulSpatialGate, EXACT),
    cpu("cpu_ref_l2_normalize_rows", OpTag::L2NormalizeRows, EXACT),
    cpu("cpu_ref_bmm_nt", OpTag::BmmNT, EXACT),
    cpu("cpu_ref_scale_softmax_rows", OpTag::ScaleSoftmaxRows, EXACT),
    cpu("cpu_ref_conv1d", OpTag::Conv1d, EXACT),
    cpu("cpu_ref_conv_transpose1d", OpTag::ConvTranspose1d, EXACT),
    cpu("cpu_ref_snake1d", OpTag::Snake1d, EXACT),
    cpu("cpu_ref_kaiser_sinc_resample1d", OpTag::KaiserSincResample1d, EXACT),
    cpu("cpu_ref_quick_gelu", OpTag::QuickGelu, EXACT),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_expand", OpTag::Expand, EXACT) },
    cpu("cpu_ref_scale_by", OpTag::ScaleBy, EXACT),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_shard_sequence", OpTag::ShardSequence, EXACT) },
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_gather_sequence", OpTag::GatherSequence, EXACT) },
    cpu("cpu_ref_moe", OpTag::Moe, EXACT),
    quantized_cpu("cpu_ref_int8_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::Int8),
    quantized_cpu("cpu_ref_w4a8_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::W4a8),
    quantized_cpu("cpu_ref_ggml_q8_0_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ8_0),
    quantized_cpu("cpu_ref_ggml_q4_0_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ4_0),
    quantized_cpu("cpu_ref_ggml_q4_1_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ4_1),
    quantized_cpu("cpu_ref_ggml_q5_0_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ5_0),
    quantized_cpu("cpu_ref_ggml_q5_1_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ5_1),
    quantized_cpu("cpu_ref_ggml_q4k_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ4K),
    quantized_cpu("cpu_ref_ggml_q5k_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ5K),
    quantized_cpu("cpu_ref_ggml_q6k_moe", OpTag::Moe, DTypeMask::FLOAT, WeightEncoding::GgmlQ6K),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_embedding", OpTag::Embedding, EXACT) },
    quantized_cpu("cpu_ref_ggml_q8_0_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ8_0),
    quantized_cpu("cpu_ref_ggml_q4_0_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ4_0),
    quantized_cpu("cpu_ref_ggml_q4_1_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ4_1),
    quantized_cpu("cpu_ref_ggml_q5_0_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ5_0),
    quantized_cpu("cpu_ref_ggml_q5_1_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ5_1),
    quantized_cpu("cpu_ref_ggml_q4k_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ4K),
    quantized_cpu("cpu_ref_ggml_q5k_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ5K),
    quantized_cpu("cpu_ref_ggml_q6k_embedding", OpTag::Embedding, DTypeMask::ANY, WeightEncoding::GgmlQ6K),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_gather_rows", OpTag::GatherRows, EXACT) },
    cpu("cpu_ref_argmax", OpTag::Argmax, EXACT),
    cpu("cpu_ref_rope_pos", OpTag::RopePos, EXACT),
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_kv_attention", OpTag::KvAttention, EXACT) },
    KernelRow { supports_gqa: true, ..cpu("cpu_ref_kv_attention_causal", OpTag::KvAttention, exact_sparsity(Sparsity::Causal)) },
    cpu("cpu_ref_delta_net", OpTag::DeltaNet, EXACT),
    cpu("cpu_ref_gdn_decay_gate", OpTag::GdnDecayGate, EXACT),
    cpu("cpu_ref_ple_gate_value", OpTag::PleGateValue, EXACT),
    cpu("cpu_ref_gated_stream_sum", OpTag::GatedStreamSum, EXACT),
    cpu("cpu_ref_gated_stream_add", OpTag::GatedStreamAdd, EXACT),
    cpu("cpu_ref_qsa_index_blocks", OpTag::QsaIndexBlocks, EXACT),
    KernelRow { activation: DTypeMask::ANY, ..backend("cuda_backend::embedding", OpTag::Embedding, EncodingMatch::DenseFloat) },
    ggml_embedding("cuda_backend::ggml_q8_0_embedding", WeightEncoding::GgmlQ8_0),
    ggml_embedding("cuda_backend::ggml_q4_0_embedding", WeightEncoding::GgmlQ4_0),
    ggml_embedding("cuda_backend::ggml_q4_1_embedding", WeightEncoding::GgmlQ4_1),
    ggml_embedding("cuda_backend::ggml_q5_0_embedding", WeightEncoding::GgmlQ5_0),
    ggml_embedding("cuda_backend::ggml_q5_1_embedding", WeightEncoding::GgmlQ5_1),
    ggml_embedding("cuda_backend::ggml_q4k_embedding", WeightEncoding::GgmlQ4K),
    ggml_embedding("cuda_backend::ggml_q5k_embedding", WeightEncoding::GgmlQ5K),
    ggml_embedding("cuda_backend::ggml_q6k_embedding", WeightEncoding::GgmlQ6K),
    KernelRow { activation: DTypeMask::ANY, capture_safe: false, ..backend("cuda_backend::gather_rows", OpTag::GatherRows, NO_W) },
    KernelRow { workspace: WorkspaceRule::Prepared { query: "argmax_workspace_bytes" }, ..backend("cuda_backend::argmax", OpTag::Argmax, NO_W) },
    backend("cuda_backend::rope_pos", OpTag::RopePos, NO_W),
    KernelRow { activation: HALF, layouts: LayoutMask::BSHD, supports_gqa: true, capture_safe: false, workspace: WorkspaceRule::Prepared { query: "kv_attention_workspace_bytes" }, ..backend("cuda_backend::kv_attention", OpTag::KvAttention, NO_W) },
    KernelRow { activation: HALF, layouts: LayoutMask::BSHD, supports_gqa: true, effects: exact_sparsity(Sparsity::Causal), capture_safe: false, workspace: WorkspaceRule::Prepared { query: "kv_attention_workspace_bytes" }, ..backend("cuda_backend::kv_attention_causal", OpTag::KvAttention, NO_W) },
    KernelRow { activation: DTypeMask::FLOAT, capture_safe: false, workspace: WorkspaceRule::Prepared { query: "delta_net_workspace_bytes" }, ..backend("cuda_backend::delta_net", OpTag::DeltaNet, NO_W) },
    KernelRow { activation: DTypeMask::FLOAT, workspace: WorkspaceRule::Prepared { query: "gdn_decay_gate_workspace_bytes" }, ..backend("cuda_backend::gdn_decay_gate", OpTag::GdnDecayGate, EncodingMatch::DenseFloat) },
    KernelRow { activation: DTypeMask::FLOAT, workspace: WorkspaceRule::Prepared { query: "ple_gate_value_workspace_bytes" }, ..backend("cuda_backend::ple_gate_value", OpTag::PleGateValue, NO_W) },
    KernelRow { activation: BF16_F32, ..backend("cuda_backend::gated_stream_sum", OpTag::GatedStreamSum, NO_W) },
    KernelRow { activation: BF16_F32, workspace: WorkspaceRule::Prepared { query: "gated_stream_add_workspace_bytes" }, ..backend("cuda_backend::gated_stream_add", OpTag::GatedStreamAdd, NO_W) },
    KernelRow { activation: DTypeMask::FLOAT, capture_safe: false, workspace: WorkspaceRule::Prepared { query: "qsa_index_blocks_workspace_bytes" }, ..backend("cuda_backend::qsa_index_blocks", OpTag::QsaIndexBlocks, EncodingMatch::DenseFloat) },
    cpu("cpu_ref_timestep_embedding", OpTag::TimestepEmbedding, EXACT),
    KernelRow { activation: DTypeMask::ANY, ..cpu("cpu_ref_tap", OpTag::Tap, EXACT) },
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
    // Dtype and layout come from the primary input; auxiliary inputs (RoPE cos/sin tables) differ.
    let primary = input_descs.first();
    let head_dim = match &node.op {
        OpKind::Attention(params) | OpKind::MaskedAttention { params, .. } => {
            Some(params.head_dim)
        }
        OpKind::KvAttention { head_dim, .. } => Some(*head_dim),
        OpKind::RoPE { head_dim, .. }
        | OpKind::QkNormRope { head_dim, .. }
        | OpKind::RopePos { head_dim, .. } => Some(*head_dim),
        _ => None,
    };
    let is_gqa = matches!(
        &node.op,
        OpKind::Attention(params) | OpKind::MaskedAttention { params, .. }
            if params.kv_heads != params.heads
    ) || matches!(
        &node.op,
        OpKind::KvAttention {
            heads, kv_heads, ..
        } if kv_heads != heads
    );

    // Enforce attention mask sparsity strictly alongside the site's precision requirement.
    let effective_req = match &node.op {
        OpKind::Attention(params) | OpKind::MaskedAttention { params, .. } => {
            let mask_sparsity = params.mask.required_sparsity().mask();
            req.with_sparsity(req.allowed_sparsity.intersect(mask_sparsity))
        }
        OpKind::KvAttention { mask, .. } => {
            let mask_sparsity = mask.required_sparsity().mask();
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
        if candidate.op_tag != op_tag
            || !candidate.sm_mask.contains(target)
            || !candidate.encoding.matches(encoding)
            || !candidate.head_dim.matches(head_dim)
            || (is_gqa && !candidate.supports_gqa)
            || !primary.is_none_or(|d| {
                candidate.activation.contains(d.dtype) && candidate.layouts.contains(d.layout)
            })
        {
            continue;
        }
        structural_matches += 1;

        match effective_req.check_effects(&candidate.effects) {
            Ok(()) => {
                let replace = match best {
                    None => true,
                    Some(prev) => {
                        (effective_priority(candidate, target), candidate.kernel_id)
                            < (effective_priority(prev, target), prev.kernel_id)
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
                "no kernel table row for op={op_tag}, target={target}, encoding={encoding:?}, head_dim={head_dim:?}, primary input={primary:?}"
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

    let (workspace_bytes, workspace_query) = match chosen.workspace {
        WorkspaceRule::Zero => (Some(0), None),
        WorkspaceRule::Prepared { query } => (None, Some(query.to_owned())),
    };
    let capture_safe = if chosen.kernel_id == "cuda_backend::gather_rows" {
        match (&node.op, input_descs.first(), input_descs.get(1)) {
            (OpKind::GatherRows { axis }, Some(x_d), Some(idx_d)) => {
                let outer: usize = x_d.shape[..*axis].iter().product();
                outer == 1
                    && idx_d.dtype == DType::I32
                    && matches!(x_d.dtype, DType::Bf16 | DType::Fp16 | DType::F32)
            }
            _ => false,
        }
    } else if matches!(
        chosen.kernel_id,
        "cuda_backend::kv_attention" | "cuda_backend::kv_attention_causal"
    ) {
        match (&node.op, input_descs.first(), input_descs.get(3)) {
            (
                OpKind::KvAttention {
                    head_dim,
                    sliding_window: None,
                    has_prefix: true,
                    has_new_kv: true,
                    has_kv_len: true,
                    scatter_into_prefix: true,
                    has_scatter_pos,
                    select_block_size,
                    ..
                },
                Some(q_d),
                Some(kp_d),
            ) => {
                q_d.shape.len() == 4
                    && kp_d.shape.len() == 4
                    && q_d.shape[0] == 1
                    && (q_d.shape[1] == 1 || (*has_scatter_pos && (1..=8).contains(&q_d.shape[1])))
                    && (*select_block_size > 0 || kp_d.shape[1].is_multiple_of(128))
                    && matches!(*head_dim, 64 | 128 | 256)
                    && matches!(q_d.dtype, DType::Bf16 | DType::Fp16)
            }
            _ => false,
        }
    } else if chosen.kernel_id == "cuda_backend::delta_net" {
        match (&node.op, input_descs.first()) {
            (
                OpKind::DeltaNet {
                    head_dim,
                    has_state_in: true,
                    in_place_state,
                    ..
                },
                Some(q_d),
            ) => {
                q_d.shape.len() == 4
                    && q_d.shape[0] == 1
                    && (q_d.shape[1] == 1 || (*in_place_state && (1..=8).contains(&q_d.shape[1])))
                    && matches!(*head_dim, 16 | 32 | 64 | 128)
            }
            _ => false,
        }
    } else if chosen.kernel_id != "cuda_backend::int8_moe" && chosen.kernel_id.ends_with("_moe") {
        match (&node.op, input_descs.first()) {
            (
                OpKind::Moe {
                    experts,
                    in_features,
                    packed_experts: Some(pe),
                    shared_weights,
                    ..
                },
                Some(x_d),
            ) => {
                let tokens = x_d.numel().ok().unwrap_or(0) / (*in_features).max(1);
                shared_weights.is_empty()
                    && matches!(
                        *experts,
                        1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 288 | 384 | 512 | 576
                    )
                    && pe.up_proj.encoding.is_ggml()
                    && pe.down_proj.encoding.is_ggml()
                    && pe.gate_proj.as_ref().is_none_or(|g| g.encoding.is_ggml())
                    && (1..=8).contains(&tokens)
            }
            _ => false,
        }
    } else if chosen.kernel_id == "cuda_backend::qsa_index_blocks" {
        match (&node.op, input_descs.first()) {
            (
                OpKind::QsaIndexBlocks {
                    has_cache: true,
                    in_place_cache: true,
                    has_scatter_pos: true,
                    ..
                },
                Some(iq_d),
            ) => {
                let seq_q = if iq_d.shape.len() == 4 {
                    iq_d.shape[1]
                } else if iq_d.shape.len() == 3 {
                    iq_d.shape[0]
                } else {
                    0
                };
                (1..=8).contains(&seq_q)
            }
            _ => false,
        }
    } else {
        chosen.capture_safe
    };
    Ok(KernelChoice {
        node_id: node.id,
        kernel_id: chosen.kernel_id.to_owned(),
        op_tag,
        target,
        effects: chosen.effects,
        workspace_bytes,
        workspace_query,
        capture_safe,
    })
}

/// D18: fill every unresolved workspace with the bytes preparation measured for this node's
/// concrete descriptors (`query(node, choice)` runs the cuDNN / cuBLASLt / sidecar query).
pub fn resolve_workspaces(
    graph: &OpGraph,
    choices: &mut [KernelChoice],
    mut query: impl FnMut(&OpNode, &KernelChoice) -> Result<u64, PlanError>,
) -> Result<(), PlanError> {
    for choice in choices.iter_mut().filter(|c| c.workspace_bytes.is_none()) {
        if super::cancel::requested() {
            return Err(PlanError::Cancelled);
        }
        let node = graph.node(choice.node_id).ok_or_else(|| {
            PlanError::InvalidGraph(format!("kernel choice for unknown node {}", choice.node_id))
        })?;
        let own = query(node, choice)?;
        choice.workspace_bytes = Some(match node.op.unpacks() {
            Some((_, _, unpacked)) => own.next_multiple_of(QUANT_PART_ALIGN) + unpacked,
            None => own,
        });
    }
    Ok(())
}

/// Target-aware priority tie-breaker for [`select_kernel_from_table`].
///
/// Hopper (`sm_90`) and datacenter Blackwell (`sm_100`/`sm_103`) execute `cudnn_sdpa_bf16` via
/// cuDNN 9 WGMMA FlashAttention-3 / `tcgen05` UMMA (~2.3x faster than SM80 `flash_attention_bf16`
/// on H100 SXM5), matching `minimax-h3` `AttentionTable::Cudnn`. Ampere, Ada, and GeForce Blackwell
/// (`sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`) retain `flash_attention_bf16` at priority 10.
#[inline]
fn effective_priority(row: &KernelRow, target: ExecTarget) -> u16 {
    if row.kernel_id == "cudnn_sdpa_bf16"
        && matches!(
            target,
            ExecTarget::Sm90 | ExecTarget::Sm100 | ExecTarget::Sm103
        )
    {
        5
    } else {
        row.priority
    }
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
        if super::cancel::requested() {
            return Err(PlanError::Cancelled);
        }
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::exec::graph::SparsityMask;
    use crate::exec::graph::{AttentionMask, AttentionParams, GraphBuilder, OperandQuantMask};
    use crate::exec::planner::{HardwareBudget, compile_plan_ladder, compile_plan_ladder_prepared};

    const KERNELS_ABI_HEADER: &str =
        include_str!("../../../strassen-kernels/csrc/include/strassen_kernels_abi.h");

    const ALL_CUDA_SMS: &[&str] = &[
        "sm80", "sm86", "sm89", "sm90", "sm100", "sm103", "sm120", "sm121",
    ];

    #[derive(Default)]
    struct Entry {
        sm: Vec<String>,
        domain: Vec<String>,
        head_dims: Vec<i32>,
        takes_workspace: bool,
        /// Source file under `crates/strassen-kernels/csrc/`.
        unit: String,
        /// C type of the first argument (the primary input pointer).
        first_arg: Option<String>,
    }

    fn attr_str<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
        let needle = format!("{key} = \"");
        let mut search_from = 0usize;
        while let Some(rel) = attrs[search_from..].find(&needle) {
            let pos = search_from + rel;
            let boundary_ok = pos == 0
                || attrs.as_bytes()[pos - 1].is_ascii_whitespace()
                || attrs.as_bytes()[pos - 1] == b',';
            if boundary_ok {
                let start = pos + needle.len();
                let end = attrs[start..].find('"')?;
                return Some(&attrs[start..start + end]);
            }
            search_from = pos + 1;
        }
        None
    }

    fn csv(raw: &str) -> Vec<String> {
        raw.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()
    }

    /// `STRASSEN_KERNEL(...)` + prototype entries of `strassen_kernels_abi.h` by name.
    fn registry() -> BTreeMap<String, Entry> {
        let mut out = BTreeMap::new();
        let mut lines = KERNELS_ABI_HEADER.lines().map(str::trim);
        while let Some(line) = lines.next() {
            let Some(rest) = line.strip_prefix("STRASSEN_KERNEL(") else {
                continue;
            };
            let attrs = rest.strip_suffix(')').unwrap_or(rest);
            let proto = lines
                .find(|l| !l.is_empty())
                .expect("STRASSEN_KERNEL must be followed by a prototype");
            let lp = proto.find('(').expect("prototype missing `(`");
            let rp = proto.rfind(')').expect("prototype missing `)`");
            let name = proto[..lp]
                .split_whitespace()
                .last()
                .expect("prototype missing function name")
                .to_owned();
            let params_raw = proto[lp + 1..rp].trim();
            let mut e = Entry {
                sm: match attr_str(attrs, "sm") {
                    None | Some("all") => ALL_CUDA_SMS.iter().map(|s| (*s).to_owned()).collect(),
                    Some(raw) => csv(raw),
                },
                domain: attr_str(attrs, "domain").map(csv).unwrap_or_default(),
                head_dims: attr_str(attrs, "head_dims")
                    .map(|raw| csv(raw).into_iter().map(|d| d.parse().unwrap()).collect())
                    .unwrap_or_default(),
                takes_workspace: false,
                unit: attr_str(attrs, "unit").unwrap_or_default().to_owned(),
                first_arg: None,
            };
            if !params_raw.is_empty() && params_raw != "void" {
                for (idx, param) in params_raw.split(',').enumerate() {
                    let p = param.trim();
                    let name_start = p
                        .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .map_or(0, |i| i + 1);
                    let pname = &p[name_start..];
                    let pty = p[..name_start].trim();
                    if pname == "workspace_bytes" {
                        e.takes_workspace = true;
                    }
                    if idx == 0 {
                        e.first_arg = Some(pty.to_owned());
                    }
                }
            }
            out.insert(name, e);
        }
        out
    }

    /// The loaders take every encoding of `GgmlQuant::ALL`, so each needs its kernels.
    #[test]
    fn every_ggml_encoding_that_loads_has_its_kernels() {
        for &quant in cozytensors::GgmlQuant::ALL {
            let encoding = WeightEncoding::from(quant);
            assert_eq!((encoding.ggml(), WeightEncoding::ALL.contains(&encoding)), (Some(quant), true));
            let mut found: Vec<(&str, OpTag)> =
                KERNEL_TABLE.iter().filter(|row| row.encoding == EncodingMatch::Exact(encoding)).map(|row| (row.kernel_id, row.op_tag)).collect();
            for (op, tag) in [("linear", OpTag::Linear), ("moe", OpTag::Moe), ("embedding", OpTag::Embedding)] {
                let cuda = format!("cuda_backend::{encoding}_{op}");
                assert_eq!(ggml_kernel(&cuda), Some((encoding, tag)));
                for name in [cuda, format!("cpu_ref_{encoding}_{op}")] {
                    let at = found.iter().position(|row| *row == (name.as_str(), tag));
                    found.remove(at.unwrap_or_else(|| panic!("no row {name}")));
                }
            }
            let whole = format!("cuda_backend::{encoding}_linear_whole");
            assert_eq!((ggml_kernel(&whole), whole_linear_kernel(&whole)), (None, Some(encoding)));
            found.retain(|row| *row != (whole.as_str(), OpTag::Linear));
            assert!(found.is_empty(), "{found:?}");
        }
        assert_eq!(ggml_kernel("cuda_backend::modulate_linear"), None);
    }

    #[test]
    fn every_kernel_row_matches_abi_header() {
        let reg = registry();
        assert!(reg.len() > 200, "strassen_kernels_abi.h parse");
        let dtypes = [
            DType::Bf16,
            DType::Fp16,
            DType::F32,
            DType::I8,
            DType::Fp8E4m3,
        ];
        let mut seen = BTreeSet::new();
        for row in KERNEL_TABLE {
            let id = row.kernel_id;
            assert!(seen.insert((id, row.op_tag, format!("{:?}", row.encoding))), "duplicate row {id}");
            match row.source {
                KernelSource::Sidecar => {
                    let e = reg
                        .get(id)
                        .unwrap_or_else(|| panic!("'{id}' is not in strassen_kernels_abi.h"));
                    for &t in ExecTarget::ALL.iter().filter(|&&t| row.sm_mask.contains(t)) {
                        assert!(e.sm.iter().any(|s| s == t.as_str()), "'{id}' claims {t}");
                    }
                    // `domain` names input dtypes (bf16/f16/f32) and/or the quantized format the
                    // kernel computes in. A quantizing kernel must say so in its effects. When the
                    // domain names no input dtype, the row declares exactly one, checked against
                    // the typed first argument or, behind `const void*`, the kernel source.
                    let has = |tag: &str| e.domain.iter().any(|d| d == tag);
                    let quantizes: Vec<OperandQuant> = [
                        ("int8", OperandQuant::Int8),
                        ("fp8_e4m3", OperandQuant::Fp8),
                        ("nvfp4_e2m1", OperandQuant::NvFp4),
                    ]
                    .into_iter()
                    .filter(|(tag, _)| has(tag))
                    .map(|(_, q)| q)
                    .collect();
                    let q = row.effects.operand_quant;
                    assert!(
                        quantizes.is_empty() || quantizes.contains(&q),
                        "'{id}' computes in {quantizes:?}, row says {q:?}"
                    );
                    let floats: Vec<DType> = [
                        ("bf16", DType::Bf16),
                        ("f16", DType::Fp16),
                        ("f32", DType::F32),
                    ]
                    .into_iter()
                    .filter(|(tag, _)| has(tag))
                    .map(|(_, dt)| dt)
                    .collect();
                    let inputs: Vec<DType> = dtypes
                        .into_iter()
                        .filter(|&dt| row.activation.contains(dt))
                        .collect();
                    // An int8/fp8 GEMM reads the activation its quantizer writes into the row's
                    // workspace, so the row's input is the quantizer's.
                    let input = match input_quantizer(id) {
                        Some(quantizer) => {
                            let query = WorkspaceRule::Prepared { query: quantizer };
                            assert_eq!(row.workspace, query, "'{id}' workspace");
                            &reg[quantizer]
                        }
                        None => e,
                    };
                    if !floats.is_empty() {
                        let ok = inputs.iter().all(|dt| floats.contains(dt));
                        assert!(ok, "'{id}' reads {inputs:?}, registry domain {floats:?}");
                    } else if !input.domain.is_empty() {
                        let [dt] = inputs[..] else {
                            panic!("'{id}' must declare one input dtype, got {inputs:?}");
                        };
                        match (input.first_arg.as_deref(), dt) {
                            (Some("const void*"), _) => {
                                let c_type = match dt {
                                    DType::Bf16 => "__nv_bfloat16",
                                    DType::Fp16 => "__half",
                                    other => panic!("'{id}': no C pointer check for {other}"),
                                };
                                let path = format!(
                                    "{}/../strassen-kernels/csrc/{}",
                                    env!("CARGO_MANIFEST_DIR"),
                                    input.unit
                                );
                                let src = std::fs::read_to_string(&path)
                                    .unwrap_or_else(|err| panic!("{path}: {err}"));
                                let reads = src.contains(&format!("const {c_type}*"));
                                assert!(reads, "'{id}': {path} never reads const {c_type}*");
                            }
                            (Some("const int8_t*"), DType::I8)
                            | (Some("const float*"), DType::F32) => {}
                            (arg, _) => panic!("'{id}' first argument {arg:?} does not take {dt}"),
                        }
                    }
                    if has("causal") {
                        assert_eq!(row.effects.sparsity, Sparsity::Causal, "'{id}' is causal");
                    }
                    let dims = if has("head_dim_128") {
                        vec![128]
                    } else {
                        e.head_dims.clone()
                    };
                    if !dims.is_empty() {
                        let HeadDimConstraint::OneOf(row_dims) = row.head_dim else {
                            panic!("'{id}' supports only head dims {dims:?}");
                        };
                        assert!(
                            row_dims.iter().all(|d| dims.contains(d)),
                            "'{id}' head dims"
                        );
                    }
                    match row.workspace {
                        WorkspaceRule::Zero => {
                            assert!(!e.takes_workspace, "'{id}' takes workspace")
                        }
                        WorkspaceRule::Prepared { query } => {
                            assert!(e.takes_workspace, "'{id}' takes no workspace");
                            assert!(
                                reg.contains_key(query),
                                "'{query}' is not in strassen_kernels_abi.h"
                            );
                        }
                    }
                }
                KernelSource::CublasLt => {
                    assert_eq!(row.op_tag, OpTag::Linear);
                    assert!(!row.sm_mask.contains(ExecTarget::CpuRef));
                    let query = input_quantizer(id).map(|query| WorkspaceRule::Prepared { query });
                    assert_eq!(row.workspace, query.unwrap_or(CUBLASLT_WORKSPACE), "'{id}' workspace");
                }
                KernelSource::CpuReference => {
                    assert_eq!(row.sm_mask, SmMask::CPU_REF, "'{id}' is CPU-only");
                    assert_eq!(row.workspace, WorkspaceRule::Zero);
                }
                KernelSource::Backend => {
                    assert!(
                        id.starts_with("cuda_backend::"),
                        "'{id}' must not look like a kernel"
                    );
                    let expected_sm = if matches!(row.encoding, W_INT8 | W_W4A8) || id.starts_with("cuda_backend::int8_") {
                        SmMask::INT8_MMA
                    } else {
                        SmMask::ALL_CUDA
                    };
                    assert_eq!(row.sm_mask, expected_sm, "'{id}' SM mask");
                    // A backend lowering must not shadow a registry row for the same op, encoding, dtype, and head_dim.
                    let encodings_overlap = |a: EncodingMatch, b: EncodingMatch| match (a, b) {
                        (EncodingMatch::Any, _) | (_, EncodingMatch::Any) => true,
                        (EncodingMatch::None, EncodingMatch::None)
                        | (EncodingMatch::None, EncodingMatch::DenseFloat)
                        | (EncodingMatch::DenseFloat, EncodingMatch::None)
                        | (EncodingMatch::DenseFloat, EncodingMatch::DenseFloat) => true,
                        (EncodingMatch::Exact(x), EncodingMatch::Exact(y)) => x == y,
                        (EncodingMatch::Exact(x), EncodingMatch::DenseFloat)
                        | (EncodingMatch::DenseFloat, EncodingMatch::Exact(x)) => x.is_dense(),
                        _ => false,
                    };
                    let shadows = |r: &&KernelRow| {
                        matches!(r.source, KernelSource::Sidecar | KernelSource::CublasLt)
                            && r.op_tag == row.op_tag
                            && encodings_overlap(r.encoding, row.encoding)
                            && r.head_dim.overlaps(row.head_dim)
                            && dtypes
                                .iter()
                                .any(|&d| r.activation.contains(d) && row.activation.contains(d))
                    };
                    assert!(
                        !KERNEL_TABLE.iter().any(|r| shadows(&r)),
                        "'{id}' shadows a registry row"
                    );
                }
                KernelSource::Runtime => {
                    let structural = [OpTag::WeightH2D, OpTag::BlockEnter, OpTag::BlockExit];
                    assert!(structural.contains(&row.op_tag), "'{id}' is not a kernel");
                }
            }
        }
    }

    fn attention_graph(
        dtype: DType,
        head_dim: usize,
        mask: AttentionMask,
        req: PrecisionReq,
    ) -> OpGraph {
        let mut gb = GraphBuilder::new();
        let desc = TensorDesc::contiguous(vec![1, 64, 8, head_dim], dtype);
        let (q, k, v) = (
            gb.input("q", desc.clone()),
            gb.input("k", desc.clone()),
            gb.input("v", desc),
        );
        let params = AttentionParams {
            heads: 8,
            kv_heads: 8,
            head_dim,
            mask,
            scale: None,
        };
        let out = gb.attention("attn", q, k, v, params, req, &[], &[]);
        gb.mark_output(out);
        gb.finish().expect("attention graph")
    }

    fn chosen(graph: &OpGraph, target: ExecTarget) -> Result<KernelChoice, PlanError> {
        select_kernels_for_graph(graph, target).map(|mut c| c.remove(0))
    }

    #[test]
    fn selection_follows_registry_sm_head_dim_and_dtype() {
        let int8 = PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8);
        let d128 = attention_graph(DType::Bf16, 128, AttentionMask::Dense, int8);
        let sm120 = chosen(&d128, ExecTarget::Sm120).expect("attention_int8_mma on sm120");
        assert_eq!(sm120.kernel_id, "attention_int8_mma");
        assert_eq!(sm120.workspace_bytes, None);
        assert_eq!(
            sm120.workspace_query.as_deref(),
            Some("attention_workspace_bytes")
        );
        // No sm103 build, and head dim 96 is not in ATTENTION_INT8_MMA_HEAD_DIMS.
        assert!(chosen(&d128, ExecTarget::Sm103).is_err());
        assert!(
            chosen(
                &attention_graph(DType::Bf16, 96, AttentionMask::Dense, int8),
                ExecTarget::Sm120
            )
            .is_err()
        );

        // A site that merely allows INT8 gets the exact kernel: FA2 on sm_120/sm_89/sm_86, and
        // cuDNN 9 FlashAttention-3 / UMMA on Hopper/datacenter Blackwell (`sm_90`/`sm_100`/`sm_103`).
        let either = PrecisionReq::exact_dense()
            .with_operand_quant(OperandQuantMask::FULL.union(OperandQuantMask::INT8));
        let g = attention_graph(DType::Bf16, 128, AttentionMask::Dense, either);
        assert_eq!(
            chosen(&g, ExecTarget::Sm120).unwrap().kernel_id,
            "flash_attention_bf16"
        );
        assert_eq!(
            chosen(&g, ExecTarget::Sm89).unwrap().kernel_id,
            "flash_attention_bf16"
        );
        for dc_target in [ExecTarget::Sm90, ExecTarget::Sm100, ExecTarget::Sm103] {
            assert_eq!(
                chosen(&g, dc_target).unwrap().kernel_id,
                "cudnn_sdpa_bf16",
                "expected cuDNN FA3/UMMA preference on {dc_target}"
            );
        }

        // flash_attention_d128_causal is bf16-only; F16 causal goes to cuDNN; no CUDA kernel reads F32.
        let causal = PrecisionReq::exact_dense().with_sparsity(SparsityMask::CAUSAL);
        let bf16 = attention_graph(DType::Bf16, 128, AttentionMask::Causal, causal);
        assert_eq!(
            chosen(&bf16, ExecTarget::Sm89).unwrap().kernel_id,
            "flash_attention_d128_causal"
        );
        let f16 = attention_graph(DType::Fp16, 128, AttentionMask::Causal, causal);
        assert_eq!(
            chosen(&f16, ExecTarget::Sm89).unwrap().kernel_id,
            "cudnn_sdpa_causal_f16"
        );
        let f32_graph = attention_graph(
            DType::F32,
            128,
            AttentionMask::Dense,
            PrecisionReq::exact_dense(),
        );
        assert!(matches!(
            chosen(&f32_graph, ExecTarget::Sm120),
            Err(PlanError::KernelSelectionRefused { .. })
        ));
    }

    #[test]
    fn planning_refuses_unresolved_workspace_until_preparation_answers() {
        let causal = PrecisionReq::exact_dense().with_sparsity(SparsityMask::CAUSAL);
        let graph = attention_graph(DType::Fp16, 128, AttentionMask::Causal, causal);
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 34,
            vram_cap_bytes: None,
            steps: 1,
        };
        match compile_plan_ladder(&graph, ExecTarget::Sm89, &budget) {
            Err(PlanError::WorkspaceUnresolved { query, .. }) => {
                assert_eq!(query, "cudnn_sdpa_workspace_bytes");
            }
            other => panic!("expected WorkspaceUnresolved, got {other:?}"),
        }
        const QUERIED: u64 = 40 << 20;
        let ladder = compile_plan_ladder_prepared(&graph, ExecTarget::Sm89, &budget, |node, c| {
            assert_eq!(node.id, c.node_id);
            Ok(QUERIED)
        })
        .expect("prepared plan");
        let arena = &ladder.primary().expect("tier 0").arena;
        assert_eq!(arena.kernel_choices[0].workspace_bytes, Some(QUERIED));
        assert_eq!(arena.workspace_slices[&graph.nodes[0].id].len, QUERIED);
    }

    #[test]
    fn single_head_sdpa_tiled_honestly_declares_half_probability_precision_not_exact() {
        use crate::exec::graph::AccumulationMask;

        let bf16_row = KERNEL_TABLE
            .iter()
            .find(|r| r.kernel_id == "cuda_backend::single_head_sdpa_tiled_bf16")
            .expect("single_head_sdpa_tiled_bf16 row");
        let f16_row = KERNEL_TABLE
            .iter()
            .find(|r| r.kernel_id == "cuda_backend::single_head_sdpa_tiled_f16")
            .expect("single_head_sdpa_tiled_f16 row");
        assert_ne!(bf16_row.effects, PrecisionEffects::EXACT_DENSE_F32);
        assert_ne!(f16_row.effects, PrecisionEffects::EXACT_DENSE_F32);
        assert_eq!(bf16_row.effects.accumulation, Accumulation::Bf16);
        assert_eq!(f16_row.effects.accumulation, Accumulation::F16);

        // Strict exact F32-accumulation contract MUST refuse half-cast probability rows!
        let exact_bf16 = attention_graph(DType::Bf16, 512, AttentionMask::Dense, PrecisionReq::exact_dense());
        assert!(matches!(
            select_kernels_for_graph(&exact_bf16, ExecTarget::Sm120),
            Err(PlanError::KernelSelectionRefused { .. })
        ));
        let exact_f16 = attention_graph(DType::Fp16, 512, AttentionMask::Dense, PrecisionReq::exact_dense());
        assert!(matches!(
            select_kernels_for_graph(&exact_f16, ExecTarget::Sm120),
            Err(PlanError::KernelSelectionRefused { .. })
        ));

        // Explicitly permitting BF16 / F16 probability precision selects the honest row.
        let allow_bf16 = PrecisionReq::exact_dense()
            .with_accumulation(AccumulationMask::F32.union(AccumulationMask::BF16));
        let g_bf16 = attention_graph(DType::Bf16, 512, AttentionMask::Dense, allow_bf16);
        let c_bf16 = select_kernels_for_graph(&g_bf16, ExecTarget::Sm120).unwrap();
        assert_eq!(c_bf16[0].kernel_id, "cuda_backend::single_head_sdpa_tiled_bf16");
        assert_eq!(c_bf16[0].effects.accumulation, Accumulation::Bf16);

        let allow_f16 = PrecisionReq::exact_dense()
            .with_accumulation(AccumulationMask::F32.union(AccumulationMask::F16));
        let g_f16 = attention_graph(DType::Fp16, 512, AttentionMask::Dense, allow_f16);
        let c_f16 = select_kernels_for_graph(&g_f16, ExecTarget::Sm120).unwrap();
        assert_eq!(c_f16[0].kernel_id, "cuda_backend::single_head_sdpa_tiled_f16");
        assert_eq!(c_f16[0].effects.accumulation, Accumulation::F16);
    }

    #[test]
    fn fp8_linear_selects_cublaslt_on_sm89_tma_on_sm90_plus_and_refuses_sm86() {
        use crate::exec::graph::WeightRef;

        let mut gb = GraphBuilder::new();
        let x = gb.input("x", TensorDesc::contiguous(vec![16, 256], DType::Bf16));
        let w = WeightRef::new(
            "model",
            "proj.weight",
            WeightEncoding::Fp8.device_bytes(&[64, 256]).unwrap(),
            WeightEncoding::Fp8,
        );
        let y = gb.linear(
            "fp8_lin",
            x,
            256,
            64,
            w,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::Fp8),
        );
        gb.mark_output(y);
        let g = gb.finish().expect("fp8 graph");

        assert_eq!(
            chosen(&g, ExecTarget::Sm89).unwrap().kernel_id,
            "cublaslt_matmul_fp8"
        );
        assert_eq!(
            chosen(&g, ExecTarget::Sm90).unwrap().kernel_id,
            "gemm_fp8_tma"
        );
        assert_eq!(
            chosen(&g, ExecTarget::Sm120).unwrap().kernel_id,
            "gemm_fp8_tma"
        );
        assert!(matches!(
            chosen(&g, ExecTarget::Sm86),
            Err(PlanError::KernelSelectionRefused { .. })
        ));
    }
}
