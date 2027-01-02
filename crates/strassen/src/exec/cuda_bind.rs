//! CUDA bind step for [`crate::exec::LiveExecBackend`]: before `Ready`, every planned node must
//! name a kernel id the CUDA backend implements, and its operands must lie inside that kernel's
//! domain (dtype, layout, groups, shapes, weight encoding and declared weight bytes). Anything
//! else is refused here with [`ExecError::KernelRefused`] instead of being launched.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use crate::exec::executor::ExecError;
use crate::exec::graph::{
    AttentionMask, AttentionParams, DType, ElementwiseOp, FramesBefore, GateMode, Layout, NormKind, OpGraph, OpKind, OpNode,
    OpTag, TensorDesc, ValId, WeightEncoding, WeightRef, causal_conv3d_shapes,
};
use crate::exec::kernels::{ggml_kernel, whole_linear_kernel};
use crate::exec::planner::{CompiledPlan, ScheduleOp};
use crate::exec::schedule_opt::{act_quant_layout, shares_quantized_input};
use crate::exec::ulysses::{UlyssesRankConfig, UlyssesShardPlan};

const BF16: &[DType] = &[DType::Bf16];
const FP16: &[DType] = &[DType::Fp16];
const F32: &[DType] = &[DType::F32];
const HALF: &[DType] = &[DType::Bf16, DType::Fp16];
const DENSE: &[DType] = &[DType::Bf16, DType::Fp16, DType::F32];
const BF16_F32: &[DType] = &[DType::Bf16, DType::F32];
/// Byte-moving kernels: any dtype.
const ANY: &[DType] = &[];

/// Op and activation dtypes each CUDA kernel id runs: one entry per CUDA `KERNEL_TABLE` row the
/// backend implements (`strassen_kernels_abi.h` names, cuBLASLt, or `cuda_backend::` lowerings). Every other
/// id (block-sparse attention) is refused.
fn kernel_domain(kernel_id: &str, tag: OpTag) -> Option<(OpTag, &'static [DType])> {
    if whole_linear_kernel(kernel_id).is_some() {
        return Some((OpTag::Linear, BF16_F32));
    }
    if let Some((_, op)) = ggml_kernel(kernel_id) {
        return Some((op, if op == OpTag::Embedding { ANY } else { DENSE }));
    }
    Some(match kernel_id {
        "rms_norm_bf16" => (OpTag::RmsNorm, BF16),
        "rms_norm_f16" => (OpTag::RmsNorm, FP16),
        "rms_norm_f32" => (OpTag::RmsNorm, F32),
        "layer_norm_bf16" => (OpTag::LayerNorm, BF16),
        "layer_norm_f16" => (OpTag::LayerNorm, FP16),
        "layer_norm_f32" => (OpTag::LayerNorm, F32),
        "group_norm_bf16" => (OpTag::GroupNorm, BF16),
        "group_norm_f16" => (OpTag::GroupNorm, FP16),
        "cublaslt_matmul_bf16" => (OpTag::Linear, BF16),
        "cublaslt_matmul_f16" => (OpTag::Linear, FP16),
        "cublaslt_matmul_f32" => (OpTag::Linear, F32),
        "cublaslt_matmul_fp8" => (OpTag::Linear, BF16),
        "gemm_int8_mma" | "gemm_fp8_tma" | "cublaslt_matmul_nvfp4" => (OpTag::Linear, BF16),
        "cuda_backend::modulate" => (OpTag::Modulate, DENSE),
        "cuda_backend::modulate_linear" => (OpTag::ModulateLinear, DENSE),
        "cuda_backend::modulate_linear_int8" => (OpTag::ModulateLinear, BF16),
        "cuda_backend::gate_residual" => (OpTag::GateResidual, DENSE),
        "flash_attention_bf16"
        | "flash_attention_d128_causal"
        | "attention_int8_mma"
        | "block_sparse_attention_int8_mma"
        | "cudnn_sdpa_bf16"
        | "cudnn_sdpa_causal_bf16"
        | "cuda_backend::single_head_sdpa_tiled_bf16" => (OpTag::Attention, BF16),
        "cudnn_sdpa_f16" | "cudnn_sdpa_causal_f16" | "cuda_backend::single_head_sdpa_tiled_f16" => {
            (OpTag::Attention, FP16)
        }
        "cuda_backend::rope" => (OpTag::RoPE, BF16),
        "qk_norm_rope_bf16" => (OpTag::QkNormRope, BF16),
        "cuda_backend::silu_mul" => (OpTag::SiluMul, DENSE),
        "cudnn_conv2d_bf16_ex" => (OpTag::Conv2d, BF16),
        "cudnn_conv2d_f16_ex" => (OpTag::Conv2d, FP16),
        "cuda_backend::conv2d_f32" => (OpTag::Conv2d, F32),
        "cudnn_conv3d_bf16_ex" | "conv3d_bf16" => (OpTag::Conv3d, BF16),
        "cudnn_conv3d_f16_ex" | "conv3d_f16" => (OpTag::Conv3d, FP16),
        "cudnn_conv3d_f32_ex" | "conv3d_f32" => (OpTag::Conv3d, F32),
        "cudnn_conv3d_ndhwc_bf16" => (OpTag::CausalConv3d, BF16),
        "cudnn_conv3d_ndhwc_f16" => (OpTag::CausalConv3d, FP16),
        "cuda_backend::elementwise" => (OpTag::Elementwise, DENSE),
        "cuda_backend::quick_gelu" => (OpTag::QuickGelu, DENSE),
        "cuda_backend::expand" => (OpTag::Expand, ANY),
        "cuda_backend::scale_by" => (OpTag::ScaleBy, DENSE),
        "cuda_backend::shard_sequence" => (OpTag::ShardSequence, ANY),
        "cuda_backend::gather_sequence" => (OpTag::GatherSequence, ANY),
        "cuda_backend::moe" => (OpTag::Moe, DENSE),
        "cuda_backend::int8_moe" => (OpTag::Moe, BF16),
        "cuda_backend::embedding" => (OpTag::Embedding, ANY),
        "cuda_backend::gather_rows" => (OpTag::GatherRows, ANY),
        "cuda_backend::argmax" => (OpTag::Argmax, DENSE),
        "cuda_backend::rope_pos" => (OpTag::RopePos, DENSE),
        "cuda_backend::kv_attention" | "cuda_backend::kv_attention_causal" => {
            (OpTag::KvAttention, HALF)
        }
        "cuda_backend::delta_net" => (OpTag::DeltaNet, DENSE),
        "cuda_backend::gdn_decay_gate" => (OpTag::GdnDecayGate, DENSE),
        "cuda_backend::ple_gate_value" => (OpTag::PleGateValue, DENSE),
        "cuda_backend::gated_stream_sum" => (OpTag::GatedStreamSum, BF16_F32),
        "cuda_backend::gated_stream_add" => (OpTag::GatedStreamAdd, BF16_F32),
        "cuda_backend::qsa_index_blocks" => (OpTag::QsaIndexBlocks, DENSE),
        "cuda_backend::int8_attention_key_bias" | "cuda_backend::int8_block_sparse_attention_key_bias" => (OpTag::MaskedAttention, BF16),
        "cuda_backend::masked_sdpa_dense"
        | "cuda_backend::masked_sdpa_causal"
        | "cuda_backend::masked_sdpa_block" => (OpTag::MaskedAttention, DENSE),
        "cuda_backend::timestep_embedding" => (OpTag::TimestepEmbedding, DENSE),
        "cuda_backend::tap" => (OpTag::Tap, ANY),
        "cast" => (OpTag::Cast, DENSE),
        "copy_strided" if matches!(tag, OpTag::Reshape | OpTag::Slice) => (tag, ANY),
        "cuda_backend::slice_at" => (OpTag::SliceAt, ANY),
        "cuda_backend::write_slice" => (OpTag::WriteSlice, ANY),
        "cuda_backend::to_ram" => (OpTag::ToRam, ANY),
        "cuda_backend::from_ram" => (OpTag::FromRam, ANY),
        "cuda_backend::concat" => (OpTag::Concat, ANY),
        "cuda_backend::pad" => (OpTag::Pad, ANY),
        "cuda_backend::upsample_nearest_2x" => (OpTag::UpsampleNearest2x, ANY),
        "cuMemcpyHtoDAsync" => (OpTag::WeightH2D, ANY),
        "block_enter" => (OpTag::BlockEnter, ANY),
        "block_exit" => (OpTag::BlockExit, ANY),
        "cuda_backend::weight_const" => (OpTag::WeightConst, DENSE),
        "cuda_backend::permute" => (OpTag::Permute, ANY),
        "cuda_backend::pixel_shuffle" => (OpTag::PixelShuffle, ANY),
        "cuda_backend::pad_2d" => (OpTag::Pad2d, ANY),
        "cuda_backend::batch_norm_2d" => (OpTag::BatchNorm2d, DENSE),
        "cuda_backend::adaptive_avg_pool_2d" => (OpTag::AdaptiveAvgPool2d, DENSE),
        "cuda_backend::interpolate_2d_bilinear" => (OpTag::Interpolate2dBilinear, DENSE),
        "cuda_backend::interpolate_2d_bicubic" => (OpTag::Interpolate2dBicubic, DENSE),
        "cuda_backend::window_partition_shift" => (OpTag::WindowPartitionShift, BF16_F32),
        "cuda_backend::window_attention" => (OpTag::WindowAttention, BF16_F32),
        "cuda_backend::window_attention_3d" => (OpTag::WindowAttention3d, HALF),
        "cuda_backend::window_unpartition_unshift" => (OpTag::WindowUnpartitionUnshift, BF16_F32),
        "cuda_backend::deform_conv2d" => (OpTag::DeformConv2d, BF16_F32),
        "cuda_backend::mul_spatial_gate" => (OpTag::MulSpatialGate, DENSE),
        // These launch F32 kernels that take no dtype argument.
        "cuda_backend::l2_normalize_rows" => (OpTag::L2NormalizeRows, F32),
        "cuda_backend::bmm_nt" => (OpTag::BmmNT, F32),
        "cuda_backend::scale_softmax_rows" => (OpTag::ScaleSoftmaxRows, F32),
        "cuda_backend::conv1d_f32" => (OpTag::Conv1d, F32),
        "cuda_backend::conv_transpose1d_f32" => (OpTag::ConvTranspose1d, F32),
        "cuda_backend::snake1d_f32" => (OpTag::Snake1d, F32),
        "cuda_backend::kaiser_sinc_resample1d_f32" => (OpTag::KaiserSincResample1d, F32),
        _ => return None,
    })
}

/// Bind every compute node of `plan` to the CUDA kernel it names, refusing before any
/// allocation or launch. Needs no GPU, so CPU tests can check a model's graph against it.
pub fn bind_cuda_plan(graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
    bind_cuda_plan_with_ulysses(graph, plan, graph.ulysses_rank)
}

/// Bind every compute node of `plan` against the unified prepared [`UlyssesRankConfig`], refusing
/// topology, dtype, GQA, and per-tensor-scale violations before `Ready` (`cr-444` P0-4, `A14`).
pub(crate) fn bind_cuda_plan_with_ulysses(
    graph: &OpGraph,
    plan: &CompiledPlan,
    prepared_rank: UlyssesRankConfig,
) -> Result<(), ExecError> {
    prepared_rank.validate().map_err(|e| ExecError::Backend {
        context: "bind_cuda_plan(ulysses)".to_owned(),
        detail: e.to_string(),
    })?;
    for op in &plan.schedule {
        let ScheduleOp::ComputeNode {
            node_id,
            kernel_id,
            workspace_slice,
            ..
        } = op
        else {
            continue;
        };
        let refuse = |node: String, detail: String| ExecError::KernelRefused {
            node,
            kernel_id: kernel_id.clone(),
            detail,
        };
        let node = graph
            .node(*node_id)
            .ok_or_else(|| refuse(format!("{node_id}"), "node missing from graph".to_owned()))?;
        let (Some(ins), Some(outs)) = (descs(graph, &node.inputs), descs(graph, &node.outputs))
        else {
            return Err(refuse(node.name.clone(), "operand has no desc".to_owned()));
        };
        bind_node(
            node,
            kernel_id,
            &ins,
            &outs,
            workspace_slice.is_some() || in_quant_act_scratch(node, kernel_id, &ins, plan.quant_act_scratch_bytes),
            prepared_rank,
        )
        .map_err(|detail| refuse(node.name.clone(), detail))?;
    }
    Ok(())
}

/// Whether a plan's `QuantActScratch` of `bytes` holds the quantized input of `node`.
fn in_quant_act_scratch(node: &OpNode, kernel_id: &str, inputs: &[&TensorDesc], bytes: u64) -> bool {
    let OpKind::Linear { in_features, weight, .. } = &node.op else { return false };
    if !shares_quantized_input(kernel_id) {
        return false;
    }
    let rows = inputs.first().and_then(|x| x.numel().ok()).map_or(0, |numel| numel / (*in_features).max(1));
    act_quant_layout(weight.encoding, rows, *in_features).is_some_and(|(_, need)| need <= bytes)
}

/// Strict compound-op parameter broadcast classification (`A16`, `review-5400-ulysses-kernels.md` S5):
/// accepts ONLY PerBatch (`[B, 1, ..., D]`, `[B, D]`, or `[D]` when `B == 1`), Full (`== x.shape`, or `[rows, D]` when `B == 1`),
/// or scalar `[1]` (only when `allow_scalar == true`). Cyclic `rows % mod_rows` broadcast is refused!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModBroadcast {
    Scalar,
    PerBatch { batch: usize, rows_per_batch: usize },
    Full { rows: usize },
}

pub(crate) fn validate_mod_param_shape(
    x_shape: &[usize],
    param_shape: &[usize],
    allow_scalar: bool,
) -> Result<ModBroadcast, String> {
    let dim = *x_shape
        .last()
        .ok_or_else(|| "compound op input must have rank >= 1".to_owned())?;
    if dim == 0 || x_shape.contains(&0) {
        return Err(format!(
            "compound op input {x_shape:?} has a zero dimension"
        ));
    }
    let x_numel = prod(x_shape).ok_or_else(|| "compound op input numel overflow".to_owned())?;
    let rows = x_numel / dim;
    let batch = if x_shape.len() >= 2 { x_shape[0] } else { 1 };
    if allow_scalar && param_shape == [1] {
        return Ok(ModBroadcast::Scalar);
    }
    // Without a batch, `[rows, D]` is the same rows: it's what `Rows::Full` lets a model pass.
    if param_shape == x_shape || (batch == 1 && param_shape == [rows, dim]) {
        return Ok(ModBroadcast::Full { rows });
    }
    let is_per_batch_2d =
        param_shape.len() == 2 && param_shape[0] == batch && param_shape[1] == dim;
    let is_per_batch_nd = param_shape.len() == x_shape.len()
        && param_shape[0] == batch
        && param_shape[param_shape.len() - 1] == dim
        && param_shape[1..param_shape.len() - 1]
            .iter()
            .all(|&d| d == 1);
    let is_per_batch_1d = batch == 1 && param_shape.len() == 1 && param_shape[0] == dim;
    if is_per_batch_2d || is_per_batch_nd || is_per_batch_1d {
        return Ok(ModBroadcast::PerBatch {
            batch,
            rows_per_batch: (rows / batch.max(1)).max(1),
        });
    }
    Err(format!(
        "parameter shape {param_shape:?} violates strict broadcast for x={x_shape:?} (expected PerBatch [{batch}, 1, {dim}]/[{batch}, {dim}] or Full {x_shape:?}{}; cyclic broadcast refused)",
        if allow_scalar { " or Scalar [1]" } else { "" }
    ))
}

#[inline]
pub(crate) fn valid_mod_param_dtype(x_dtype: DType, param_dtype: DType) -> bool {
    param_dtype == x_dtype
        || (param_dtype == DType::F32 && matches!(x_dtype, DType::Bf16 | DType::Fp16))
}

fn descs<'g>(graph: &'g OpGraph, ids: &[ValId]) -> Option<Vec<&'g TensorDesc>> {
    ids.iter().map(|&v| graph.value_desc(v)).collect()
}

/// What the kernels for one gate a stream and for mixed streams take.
fn four_streams(x: &TensorDesc) -> bool {
    x.shape[1] == 4 && x.shape[2].is_multiple_of(2) && x.dtype == DType::Bf16
}

/// What Sol-Attn takes beyond its blocks: single keys in 64s up to 256, in heads of 128, and a place among the keys for every query.
fn sol_fits(p: &AttentionParams, queries: usize, keys: usize) -> bool {
    let AttentionMask::SolBlockSparse { sink_tokens, sink_q_tokens, extra_tokens, exact_at_end, .. } = p.mask else { return false };
    let (sink_q, sink_k) = (sink_q_tokens.unwrap_or(sink_tokens), sink_tokens);
    // At the end, the rows before the exact ones end together, so the exact keys may outnumber the exact queries only by what's left over.
    let placed = !exact_at_end || sink_q <= queries && sink_k <= keys && (sink_q..=sink_q + keys.saturating_sub(queries)).contains(&sink_k);
    queries <= keys && placed && p.head_dim == 128 && extra_tokens <= 256 && extra_tokens.is_multiple_of(64)
}

/// From one batch's and one head's biases to the next's, in numbers; 0 where they share them.
pub(crate) fn key_bias_strides(bias: &[usize], batch: usize, heads: usize, keys: usize) -> Option<(i64, i64)> {
    let (b, h) = match *bias {
        [k] if k == keys => (1, 1),
        [b, k] if k == keys => (b, 1),
        [b, h, k] | [b, h, 1, k] if k == keys => (b, h),
        _ => return None,
    };
    let step = |n: usize, all: usize, step: usize| (n == 1 || n == all).then_some(if n == 1 { 0 } else { step as i64 });
    Some((step(b, batch, h * keys)?, step(h, heads, keys)?))
}

fn ensure(ok: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(why()) }
}

fn bind_node(
    node: &OpNode,
    kernel_id: &str,
    ins: &[&TensorDesc],
    outs: &[&TensorDesc],
    has_workspace: bool,
    ulysses_rank: UlyssesRankConfig,
) -> Result<(), String> {
    let (tag, dtypes) = kernel_domain(kernel_id, node.op.tag())
        .ok_or("kernel id is not implemented by the CUDA backend")?;
    ensure(tag == node.op.tag(), || {
        format!("kernel runs {tag}, node is {}", node.op.tag())
    })?;
    if let Some(d) = ins.first().or(outs.first()) {
        ensure(dtypes.is_empty() || dtypes.contains(&d.dtype), || {
            format!("kernel does not run {} activations", d.dtype)
        })?;
    }
    if let Some(d) = ins.iter().chain(outs).find(|d| d.layout == Layout::Strided) {
        return Err(format!("strided operand {:?} is not supported", d.shape));
    }
    // A14: forbid per-tensor/non-row-local activation scales on sequence-partitioned values.
    if node.sequence_partitioned
        && matches!(
            kernel_id,
            "cublaslt_matmul_nvfp4" | "attention_int8_mma" | "block_sparse_attention_int8_mma"
        )
    {
        return Err(format!(
            "kernel '{kernel_id}' uses per-tensor activation scaling which is forbidden on sequence-partitioned values"
        ));
    }
    check_operands(node, kernel_id, ins, outs, has_workspace, ulysses_rank)
}

fn arity(
    ins: &[&TensorDesc],
    outs: &[&TensorDesc],
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    ensure(ins.len() == n_in && outs.len() == n_out, || {
        format!(
            "expected {n_in} input(s) and {n_out} output(s), got {} and {}",
            ins.len(),
            outs.len()
        )
    })
}

/// Same element count, order and dtype. Layout labels other than `Strided` name the order of
/// the listed shape, so equal shapes share memory order.
fn same(a: &TensorDesc, b: &TensorDesc, what: &str) -> Result<(), String> {
    ensure(a.shape == b.shape && a.dtype == b.dtype, || {
        format!(
            "{what}: {:?} {} vs {:?} {}",
            a.shape, a.dtype, b.shape, b.dtype
        )
    })
}

fn numel(d: &TensorDesc) -> Result<u64, String> {
    d.numel().map(|n| n as u64).map_err(|e| e.to_string())
}

/// Dense CUDA kernels read weights in the activation dtype: a quantized or wider encoding would
/// be read past its buffer. `elements` is the weight's element count for this op.
fn check_weight(w: &WeightRef, act: DType, elements: usize) -> Result<(), String> {
    let elem = match (w.encoding, act) {
        (WeightEncoding::Bf16, DType::Bf16) | (WeightEncoding::F16, DType::Fp16) => 2,
        (WeightEncoding::F32, DType::F32) => 4,
        (enc, act) => {
            return Err(format!(
                "weight '{}' is {enc}; the kernel reads {act}",
                w.key
            ));
        }
    };
    let expected = (elements as u64).checked_mul(elem);
    ensure(expected == Some(w.bytes), || {
        format!(
            "weight '{}' declares {} B; its shape needs {expected:?} B",
            w.key, w.bytes
        )
    })
}

/// Dense weight element check allowing any dense float (`F32`/`F16`/`Bf16`) encoding (e.g.
/// F32 GGUF norm weights or biases consumed by BF16 activations).
fn check_dense_float_weight(w: &WeightRef, elements: usize) -> Result<(), String> {
    let elem: u64 = match w.encoding {
        WeightEncoding::Bf16 | WeightEncoding::F16 => 2,
        WeightEncoding::F32 => 4,
        enc => {
            return Err(format!(
                "weight '{}' is {enc}; expected dense float (f32/bf16/f16)",
                w.key
            ));
        }
    };
    let expected = (elements as u64).checked_mul(elem);
    ensure(expected == Some(w.bytes), || {
        format!(
            "weight '{}' declares {} B; its shape needs {expected:?} B",
            w.key, w.bytes
        )
    })
}

/// Validate any dense float weight (`F32` / `BF16` / `F16`) regardless of activation dtype.
fn check_weight_any_dense(w: &WeightRef, elements: usize) -> Result<(), String> {
    let elem = match w.encoding {
        WeightEncoding::Bf16 | WeightEncoding::F16 => 2u64,
        WeightEncoding::F32 => 4u64,
        other => {
            return Err(format!(
                "weight '{}' has non-dense encoding {other}; expected dense float",
                w.key
            ));
        }
    };
    let expected = (elements as u64).checked_mul(elem);
    ensure(expected == Some(w.bytes), || {
        format!(
            "weight '{}' declares {} B; its shape needs {expected:?} B",
            w.key, w.bytes
        )
    })
}

/// Validate a GGML block-quantized `[rows_w, cols_w]` weight tensor.
fn check_ggml_weight(
    kernel_id: &str,
    enc: WeightEncoding,
    w: &WeightRef,
    rows_w: usize,
    cols_w: usize,
) -> Result<(), String> {
    ensure(w.encoding == enc, || {
        format!(
            "weight '{}' is {}; {kernel_id} reads {enc}",
            w.key, w.encoding
        )
    })?;
    ensure(rows_w > 0 && cols_w > 0, || {
        format!("{kernel_id} requires non-zero weight shape, got [{rows_w}, {cols_w}]")
    })?;
    let block = enc.ggml().ok_or_else(|| format!("{kernel_id} unexpected GGML encoding {enc}"))?.block_size() as usize;
    ensure(cols_w.is_multiple_of(block), || {
        format!("{kernel_id} requires inner dim a multiple of {block}, got {cols_w}")
    })?;
    let expected = enc.device_bytes(&[rows_w, cols_w]);
    ensure(expected == Some(w.bytes), || {
        format!(
            "weight '{}' declares {} B; {enc} [{rows_w}, {cols_w}] needs {expected:?} B",
            w.key, w.bytes
        )
    })
}

/// The weight encoding a quantized GEMM reads.
fn quant_gemm_encoding(kernel_id: &str) -> Option<WeightEncoding> {
    match kernel_id {
        "gemm_int8_mma" => Some(WeightEncoding::Int8),
        "gemm_fp8_tma" | "cublaslt_matmul_fp8" => Some(WeightEncoding::Fp8),
        "cublaslt_matmul_nvfp4" => Some(WeightEncoding::NvFp4),
        _ => None,
    }
}

/// A quantized GEMM reads `w` (`[n, k]`) packed per [`WeightEncoding::quant_layout`]: its label
/// must be the kernel's encoding, its declared bytes that layout's, `(rows, n, k)` strictly
/// non-zero (avoiding host SIGFPE in `quantize_activations.cu`), `n % 8 == 0` for the
/// CUTLASS epilogues (`AlignC = 8` / `AlignmentD = 8`) and cuBLASLt, and `k` within the kernel's block size.
fn check_quant_weight(
    kernel_id: &str,
    enc: WeightEncoding,
    w: &WeightRef,
    rows: u64,
    n: usize,
    k: usize,
    has_workspace: bool,
) -> Result<(), String> {
    ensure(w.encoding.computed() == enc, || {
        format!(
            "weight '{}' is {}; {kernel_id} reads {enc}",
            w.key, w.encoding
        )
    })?;
    ensure(rows > 0 && n > 0 && k > 0, || {
        format!("{kernel_id} requires non-zero rows/n/k, got rows={rows}, n={n}, k={k}")
    })?;
    ensure(n.is_multiple_of(8), || {
        format!("{kernel_id} requires n a multiple of 8, got {n}")
    })?;
    let in_all = w.rows_in_all(n);
    let expected = w.encoding.device_bytes(&[in_all, k]);
    ensure(expected == Some(w.bytes), || {
        format!(
            "weight '{}' declares {} B; {} [{in_all}, {k}] with its scales needs {expected:?} B",
            w.key, w.bytes, w.encoding
        )
    })?;
    // int8 rotates the activation in 256-wide Hadamard blocks, fp8 reads 16-wide ones, and cuBLASLt takes NVFP4 by 16 bytes.
    let (align, max_k) = match enc {
        WeightEncoding::Int8 => (256, 32_768),
        WeightEncoding::Fp8 => (16, 32_768),
        _ => (32, i32::MAX as usize),
    };
    ensure(k.is_multiple_of(align) && k <= max_k, || {
        format!("{kernel_id} needs k a multiple of {align} up to {max_k}, got {k}")
    })?;
    ensure(has_workspace, || {
        format!("{kernel_id} needs a workspace for the quantized activation")
    })
}

fn check_weights(ws: &[Option<&WeightRef>], act: DType, elements: usize) -> Result<(), String> {
    ws.iter()
        .flatten()
        .try_for_each(|w| check_weight(w, act, elements))
}

fn conv_dim(input: usize, k: usize, s: usize, p: usize) -> Option<usize> {
    (input + 2 * p)
        .checked_sub(k)
        .and_then(|v| v.checked_div(s))
        .map(|v| v + 1)
}

fn bshd(d: &TensorDesc, what: &str) -> Result<[usize; 4], String> {
    match (d.shape.as_slice(), d.layout) {
        (&[b, s, h, hd], Layout::Contiguous | Layout::Bshd) => Ok([b, s, h, hd]),
        _ => Err(format!(
            "{what} must be BSHD [B, S, H, D], got {:?} {:?}",
            d.shape, d.layout
        )),
    }
}

/// RoPE tables are F32 `[S, R/2]` where `0 < R <= head_dim` is an even rotary width
/// (supports both full RoPE `R == head_dim` and partial RoPE such as MiniMax-H3 `96/128` or `48/64`).
fn check_rope_tables(tables: &[&TensorDesc], seq: usize, head_dim: usize) -> Result<(), String> {
    ensure(head_dim.is_multiple_of(2) && head_dim > 0, || {
        format!("head_dim {head_dim} must be positive and even")
    })?;
    let mut expected_half: Option<usize> = None;
    for t in tables {
        let half = match t.shape.as_slice() {
            [s, h] if *s == seq => *h,
            _ if seq > 0 && t.numel().ok().is_some_and(|n| n.is_multiple_of(seq)) => {
                t.numel().unwrap_or(0) / seq
            }
            _ => 0,
        };
        let valid_half = half > 0
            && half * 2 <= head_dim
            && expected_half.is_none_or(|prev| prev == half);
        ensure(
            t.dtype == DType::F32
                && valid_half
                && t.numel().ok() == Some(seq * half),
            || {
                format!(
                    "cos/sin must be F32 [{seq}, R/2] with 0 < R <= {head_dim}, got {:?} {}",
                    t.shape, t.dtype
                )
            },
        )?;
        expected_half = Some(half);
    }
    Ok(())
}

/// Packed byte length of an `int8.convrot` `[n, k]` weight (canonical [`WeightEncoding::device_bytes`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn int8_convrot_packed_bytes(out_features: usize, in_features: usize) -> Option<u64> {
    WeightEncoding::Int8.device_bytes(&[out_features, in_features])
}
fn dims<const N: usize>(d: &TensorDesc, what: &str) -> Result<[usize; N], String> {
    d.shape
        .as_slice()
        .try_into()
        .map_err(|_| format!("{what} must be rank {N}, got {:?}", d.shape))
}

/// Channel-first `[B, C, H, W]`: the vision kernels index NCHW and refuse channel-last data.
fn nchw(d: &TensorDesc, what: &str) -> Result<[usize; 4], String> {
    ensure(
        matches!(d.layout, Layout::Contiguous | Layout::Nchw),
        || format!("{what} must be NCHW, got {:?}", d.layout),
    )?;
    dims(d, what)
}

fn shaped(d: &TensorDesc, shape: Option<&[usize]>, dtype: DType, what: &str) -> Result<(), String> {
    ensure(
        shape.is_some_and(|s| d.shape == s) && d.dtype == dtype,
        || {
            let want = shape.unwrap_or(&[]);
            format!(
                "{what} must be {want:?} {dtype}, got {:?} {}",
                d.shape, d.dtype
            )
        },
    )
}

fn prod(dims: &[usize]) -> Option<usize> {
    dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

/// The F32 row kernels take signed 32-bit row and column counts; the same contract as
/// `Net::check_f32_rows` (#5339).
fn f32_rows(d: &TensorDesc, what: &str) -> Result<(), String> {
    let cols = d.shape.last().copied().unwrap_or(0);
    let rows = prod(&d.shape[..d.shape.len().saturating_sub(1)]);
    ensure(
        !d.shape.contains(&0)
            && i32::try_from(cols).is_ok_and(|c| c > 0)
            && rows.is_some_and(|r| i32::try_from(r).is_ok()),
        || {
            format!(
                "{what} {:?} needs nonempty rows and columns within i32",
                d.shape
            )
        },
    )
}

/// Padded window grid shared by window partition and unpartition; returns the window count.
#[allow(clippy::too_many_arguments)]
fn window_grid(
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    h_sp: usize,
    w_sp: usize,
    shift_h: usize,
    shift_w: usize,
) -> Result<usize, String> {
    ensure(
        h > 0
            && w > 0
            && h_sp > 0
            && w_sp > 0
            && hp >= h
            && wp >= w
            && hp.is_multiple_of(h_sp)
            && wp.is_multiple_of(w_sp)
            && shift_h < h_sp
            && shift_w < w_sp,
        || {
            format!(
                "window grid {h}x{w} padded to {hp}x{wp} with {h_sp}x{w_sp} windows and shift {shift_h}x{shift_w}"
            )
        },
    )?;
    prod(&[hp / h_sp, wp / w_sp]).ok_or_else(|| "window count overflows".to_owned())
}
fn check_operands(
    node: &OpNode,
    kernel_id: &str,
    ins: &[&TensorDesc],
    outs: &[&TensorDesc],
    has_workspace: bool,
    ulysses_rank: UlyssesRankConfig,
) -> Result<(), String> {
    match &node.op {
        OpKind::RmsNorm { weight, streams, .. } => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "norm output")?;
            let (&dim, rows) = ins[0].shape.split_last().ok_or("rank-0 input")?;
            let whole = *streams > 0 && rows.iter().product::<usize>().is_multiple_of(*streams);
            ensure(whole, || format!("rows {rows:?} aren't whole groups of {streams} streams"))?;
            if let Some(w) = weight {
                if matches!(ins[0].dtype, DType::Bf16 | DType::F32) {
                    check_dense_float_weight(w, dim * streams)?;
                } else if *streams != 1 {
                    return Err(format!("no kernel norms {} with a weight for each stream", ins[0].dtype));
                } else {
                    check_weight(w, ins[0].dtype, dim)?;
                }
            }
            Ok(())
        }
        OpKind::LayerNorm { weight, bias, .. } => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "norm output")?;
            let dim = *ins[0].shape.last().ok_or("rank-0 input")?;
            check_weights(&[weight.as_ref(), bias.as_ref()], ins[0].dtype, dim)
        }
        OpKind::GroupNorm {
            groups,
            weight,
            bias,
            ..
        } => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "group_norm output")?;
            let x = ins[0];
            ensure(x.shape.len() >= 2 && x.layout != Layout::Nhwc, || {
                format!(
                    "group_norm runs channel-first only, got {:?} {:?}",
                    x.shape, x.layout
                )
            })?;
            let channels = x.shape[1];
            ensure(*groups > 0 && channels % groups == 0, || {
                format!("{channels} channels do not split into {groups} groups")
            })?;
            check_weights(&[weight.as_ref(), bias.as_ref()], x.dtype, channels)
        }
        OpKind::Modulate {
            norm_kind,
            weight,
            bias,
            zero_centered,
            ..
        } => {
            ensure(matches!(ins.len(), 2 | 3) && outs.len() == 1, || {
                format!(
                    "modulate expects 2 ([x, scale]) or 3 ([x, shift, scale]) inputs and 1 output, got {} and {}",
                    ins.len(),
                    outs.len()
                )
            })?;
            same(ins[0], outs[0], "modulate output")?;
            let (shift_opt, scale) = if ins.len() == 3 {
                (Some(ins[1]), ins[2])
            } else {
                (None, ins[1])
            };
            if let Some(shift) = shift_opt {
                same(shift, scale, "modulate scale vs shift")?;
            }
            let dim = *ins[0].shape.last().ok_or("rank-0 input")?;
            ensure(dim > 0, || "modulate input has zero last dim".to_owned())?;
            ensure(valid_mod_param_dtype(ins[0].dtype, scale.dtype), || {
                format!(
                    "modulate parameter dtype {} incompatible with activation {}",
                    scale.dtype, ins[0].dtype
                )
            })?;
            validate_mod_param_shape(&ins[0].shape, &scale.shape, false)?;
            ensure(*norm_kind == NormKind::LayerNorm || bias.is_none(), || {
                "RmsNorm modulate does not accept a norm bias".to_owned()
            })?;
            let needs_f32_ws =
                scale.dtype != ins[0].dtype || *zero_centered || ins[0].dtype == DType::F32;
            ensure(!needs_f32_ws || has_workspace, || {
                "F32-parameter / zero-centered / F32 modulate needs a workspace".to_owned()
            })?;
            check_weights(&[weight.as_ref(), bias.as_ref()], ins[0].dtype, dim)
        }
        OpKind::Linear {
            in_features,
            out_features,
            weight,
            bias,
        } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let (k, n) = (*in_features as u64, *out_features as u64);
            let rows = x
                .shape
                .split_last()
                .ok_or_else(|| "linear input must be at least 1D".to_owned())?
                .1
                .iter()
                .try_fold(1u64, |acc, &d| {
                    acc.checked_mul(d as u64)
                        .ok_or_else(|| format!("shape overflow in {:?}", x.shape))
                })?;
            ensure(
                x.shape.last() == Some(in_features)
                    && y.shape.last() == Some(out_features)
                    && x.dtype == y.dtype
                    && numel(y)? == rows * n,
                || {
                    format!(
                        "linear {k}->{n} does not map {:?} to {:?}",
                        x.shape, y.shape
                    )
                },
            )?;
            if let Some(enc) = whole_linear_kernel(kernel_id) {
                check_ggml_weight(kernel_id, enc, weight, *out_features, *in_features)?;
                ensure(rows > 0 && has_workspace, || format!("{kernel_id} needs rows and a workspace for the unpacked weights"))?;
                return check_weights(&[bias.as_ref()], x.dtype, *out_features);
            }
            if let Some((enc, _)) = ggml_kernel(kernel_id) {
                ensure(rows > 0, || format!("{kernel_id} requires rows > 0"))?;
                check_ggml_weight(kernel_id, enc, weight, *out_features, *in_features)?;
                ensure(has_workspace, || {
                    format!("{kernel_id} needs a workspace for Q8_1 / MMQ scratch")
                })?;
                if let Some(b) = bias {
                    check_dense_float_weight(b, *out_features)?;
                }
                return Ok(());
            }
            match quant_gemm_encoding(kernel_id) {
                Some(enc) => check_quant_weight(
                    kernel_id,
                    enc,
                    weight,
                    rows,
                    *out_features,
                    *in_features,
                    has_workspace,
                )?,
                None => check_weight(weight, x.dtype, in_features * weight.rows_in_all(*out_features))?,
            }
            check_weights(&[bias.as_ref()], x.dtype, weight.rows_in_all(*out_features))
        }
        OpKind::SwiGluLinear {
            in_features,
            out_features,
            weight,
            bias,
            ..
        } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let (k, n) = (*in_features as u64, *out_features as u64);
            let rows = x
                .shape
                .split_last()
                .ok_or_else(|| "swiglu_linear input must be at least 1D".to_owned())?
                .1
                .iter()
                .try_fold(1u64, |acc, &d| {
                    acc.checked_mul(d as u64)
                        .ok_or_else(|| format!("shape overflow in {:?}", x.shape))
                })?;
            ensure(
                x.shape.last() == Some(&in_features.saturating_mul(2))
                    && y.shape.last() == Some(out_features)
                    && x.dtype == y.dtype
                    && numel(y)? == rows * n,
                || {
                    format!(
                        "swiglu_linear 2*{k}->{n} does not map {:?} to {:?}",
                        x.shape, y.shape
                    )
                },
            )?;
            match quant_gemm_encoding(kernel_id) {
                Some(enc) => {
                    ensure(x.dtype == DType::Bf16, || {
                        format!(
                            "{kernel_id} SwiGluLinear requires BF16 input, got {}",
                            x.dtype
                        )
                    })?;
                    ensure(has_workspace, || {
                        format!("{kernel_id} SwiGluLinear needs a scratch workspace")
                    })?;
                    check_quant_weight(
                        kernel_id,
                        enc,
                        weight,
                        rows,
                        *out_features,
                        *in_features,
                        has_workspace,
                    )?;
                }
                None => {
                    ensure(has_workspace, || {
                        format!("{kernel_id} SwiGluLinear needs a scratch workspace")
                    })?;
                    check_weight(weight, x.dtype, in_features * out_features)?;
                }
            }
            check_weights(&[bias.as_ref()], x.dtype, *out_features)
        }
        OpKind::ModulateLinear {
            in_features,
            out_features,
            norm_kind,
            norm_weight,
            zero_centered,
            weight,
            bias,
            ..
        } => {
            ensure(matches!(ins.len(), 2 | 3) && outs.len() == 1, || {
                format!(
                    "modulate_linear expects 2 or 3 inputs and 1 output, got {} and {}",
                    ins.len(),
                    outs.len()
                )
            })?;
            let (x, y) = (ins[0], outs[0]);
            let (k, n) = (*in_features as u64, *out_features as u64);
            let rows = x
                .shape
                .split_last()
                .ok_or_else(|| "modulate_linear input must be at least 1D".to_owned())?
                .1
                .iter()
                .try_fold(1u64, |acc, &d| {
                    acc.checked_mul(d as u64)
                        .ok_or_else(|| format!("shape overflow in {:?}", x.shape))
                })?;
            ensure(
                x.shape.last() == Some(in_features)
                    && y.shape.last() == Some(out_features)
                    && x.dtype == y.dtype
                    && numel(y)? == rows * n,
                || {
                    format!(
                        "modulate_linear {k}->{n} does not map {:?} to {:?}",
                        x.shape, y.shape
                    )
                },
            )?;
            let (shift_opt, scale) = if ins.len() == 3 {
                (Some(ins[1]), ins[2])
            } else {
                (None, ins[1])
            };
            if let Some(shift) = shift_opt {
                same(shift, scale, "modulate scale vs shift")?;
            }
            ensure(valid_mod_param_dtype(x.dtype, scale.dtype), || {
                format!(
                    "modulate_linear parameter dtype {} incompatible with activation {}",
                    scale.dtype, x.dtype
                )
            })?;
            validate_mod_param_shape(&x.shape, &scale.shape, false)?;
            ensure(has_workspace, || {
                "modulate_linear needs a workspace".to_owned()
            })?;
            check_weights(&[norm_weight.as_ref()], x.dtype, *in_features)?;
            if kernel_id == "cuda_backend::modulate_linear_int8" {
                ensure(*norm_kind == NormKind::RmsNorm, || {
                    "rms_norm_adaln_quantize_int8 requires NormKind::RmsNorm".to_owned()
                })?;
                ensure(
                    shift_opt.is_some() && !*zero_centered && scale.dtype == x.dtype,
                    || {
                        "modulate_linear_int8 fused path requires BF16 shift/scale and plain norm weight".to_owned()
                    },
                )?;
                check_quant_weight(
                    kernel_id,
                    WeightEncoding::Int8,
                    weight,
                    rows,
                    *out_features,
                    *in_features,
                    has_workspace,
                )?;
            } else {
                check_weight(weight, x.dtype, in_features * out_features)?;
            }
            check_weights(&[bias.as_ref()], x.dtype, *out_features)
        }
        OpKind::GateResidual { mode } => {
            arity(ins, outs, 3, 1)?;
            same(ins[0], ins[1], "gate_residual y vs x")?;
            same(ins[0], outs[0], "gate_residual output")?;
            let dim = *ins[0].shape.last().ok_or("rank-0 input")?;
            ensure(dim > 0, || {
                "gate_residual input has zero last dim".to_owned()
            })?;
            ensure(valid_mod_param_dtype(ins[0].dtype, ins[2].dtype), || {
                format!(
                    "gate_residual gate dtype {} incompatible with activation {}",
                    ins[2].dtype, ins[0].dtype
                )
            })?;
            let bcast = validate_mod_param_shape(&ins[0].shape, &ins[2].shape, true)?;
            let needs_ws = *mode == GateMode::Sigmoid
                || ins[2].dtype != ins[0].dtype
                || ins[0].dtype == DType::F32
                || bcast == ModBroadcast::Scalar;
            ensure(!needs_ws || has_workspace, || {
                "F32/scalar/sigmoid gate_residual needs an F32 workspace".to_owned()
            })
        }
        OpKind::Attention(p) => {
            ensure(matches!(ins.len(), 3 | 4) && outs.len() == 1, || {
                format!(
                    "attention expects 3 or 4 inputs and 1 output, got {} and {}",
                    ins.len(),
                    outs.len()
                )
            })?;
            if let Some(klen) = ins.get(3) {
                ensure(
                    klen.dtype == DType::I64 && klen.numel().ok() == Some(1),
                    || {
                        format!(
                            "attention key_len must be 1-element I64, got {:?} {}",
                            klen.shape, klen.dtype
                        )
                    },
                )?;
            }
            let [b, sq, h, hd] = bshd(ins[0], "q")?;
            let [kb, sk, kh, khd] = bshd(ins[1], "k")?;
            same(ins[1], ins[2], "v vs k")?;
            same(ins[0], outs[0], "attention output vs q")?;
            ensure(ins[1].dtype == ins[0].dtype, || {
                "q and k/v dtypes differ".to_owned()
            })?;
            ensure(
                p.heads > 0
                    && p.kv_heads > 0
                    && (h, kh, hd, kb, khd) == (p.heads, p.kv_heads, p.head_dim, b, hd),
                || {
                    format!(
                        "q {:?} / k {:?} disagree with {p:?}",
                        ins[0].shape, ins[1].shape
                    )
                },
            )?;
            let causal = kernel_id.contains("causal");
            let block_sparse = kernel_id == "block_sparse_attention_int8_mma";
            ensure(
                matches!(
                    (p.mask, causal, block_sparse),
                    (AttentionMask::Dense, false, false)
                        | (AttentionMask::Causal, true, false)
                        | (AttentionMask::SolBlockSparse { block_size: 64, .. }, false, true)
                ),
                || format!("mask {:?} does not match this kernel", p.mask),
            )?;
            if kernel_id.starts_with("cudnn_sdpa") {
                ensure(p.heads.is_multiple_of(p.kv_heads), || {
                    format!(
                        "heads {} not divisible by kv_heads {} (invalid GQA)",
                        p.heads, p.kv_heads
                    )
                })?;
                ensure(hd > 0 && hd <= 256, || {
                    format!("head_dim {hd} exceeds {kernel_id} limit 256")
                })?;
            } else if matches!(
                kernel_id,
                "cuda_backend::single_head_sdpa_tiled_bf16"
                    | "cuda_backend::single_head_sdpa_tiled_f16"
            ) {
                ensure(
                    p.heads == 1 && p.kv_heads == 1 && p.mask == AttentionMask::Dense,
                    || {
                        format!(
                            "{kernel_id} requires single-head dense attention (h=1, kv_h=1, Dense) for head_dim={hd}, got h={}, kv_h={}, mask={:?}",
                            p.heads, p.kv_heads, p.mask
                        )
                    },
                )?;
                ensure(hd > 256 && hd <= 4096, || {
                    format!("head_dim {hd} outside {kernel_id} range (256, 4096]")
                })?;
                ensure(has_workspace, || {
                    format!("{kernel_id} needs an F32 score-tile workspace")
                })?;
            } else {
                ensure(block_sparse && p.heads.is_multiple_of(p.kv_heads) || kh == p.heads && p.kv_heads == p.heads, || {
                    format!(
                        "kv_heads {kh} != heads {} (GQA) is not supported by {kernel_id}",
                        p.heads
                    )
                })?;
                ensure(
                    !kernel_id.starts_with("flash_attention") || hd == 128,
                    || format!("head_dim {hd} != 128"),
                )?;
                // `attention_int8_mma` & `block_sparse_attention_int8_mma` are built for head_dim 64, 128, 256.
                ensure(
                    !matches!(
                        kernel_id,
                        "attention_int8_mma" | "block_sparse_attention_int8_mma"
                    ) || (has_workspace && matches!(hd, 64 | 128 | 256)),
                    || {
                        format!(
                            "int8 attention needs a workspace and head_dim 64/128/256, got {hd}"
                        )
                    },
                )?;
            }
            if p.needs_more_than_sol() {
                ensure(sol_fits(p, sq, sk) && !node.sequence_parallel && !node.sequence_partitioned && node.ulysses_meta.is_none(), || {
                    format!("{kernel_id} takes single keys in 64s up to 256, shared key heads and exact rows at the end at head_dim 128, on one card, and no more queries than keys; got {sq} queries, {sk} keys, {p:?}")
                })?;
            }
            if node.sequence_parallel && ulysses_rank.is_distributed() {
                ensure(b == 1, || {
                    format!("Ulysses sequence-parallel attention requires batch=1, got {b}")
                })?;
                ensure(
                    ins[0].dtype.byte_size() == 2
                        && matches!(ins[0].dtype, DType::Bf16 | DType::Fp16),
                    || {
                        format!(
                            "Ulysses sequence-parallel attention requires BF16 or FP16, got {}",
                            ins[0].dtype
                        )
                    },
                )?;
                ensure(p.kv_heads == p.heads, || {
                    format!(
                        "Ulysses sequence-parallel attention does not support GQA (heads={}, kv_heads={})",
                        p.heads, p.kv_heads
                    )
                })?;
                let (gq, gkv) = node.ulysses_meta.map_or((None, None), |m| {
                    (Some(m.global_seq_q), Some(m.global_seq_kv))
                });
                UlyssesShardPlan::from_local_attention_with_global(
                    ulysses_rank,
                    ins[0].shape[1],
                    ins[1].shape[1],
                    gq,
                    gkv,
                    p.heads,
                    p.kv_heads,
                    p.head_dim,
                )
                .map_err(|e| e.to_string())?;
            }
            Ok(())
        }
        OpKind::MaskedAttention { params: p, extra } => {
            let expected_ins = 3
                + usize::from(extra.key_len_input.is_some())
                + usize::from(extra.bias_input.is_some());
            arity(ins, outs, expected_ins, 1)?;
            let [b, sq, h, hd] = bshd(ins[0], "q")?;
            let [kb, sk, kh, khd] = bshd(ins[1], "k")?;
            same(ins[1], ins[2], "v vs k")?;
            same(ins[0], outs[0], "masked_attention output vs q")?;
            ensure(ins[1].dtype == ins[0].dtype, || {
                "q and k/v dtypes differ".to_owned()
            })?;
            ensure(
                p.heads > 0
                    && p.kv_heads > 0
                    && p.heads.is_multiple_of(p.kv_heads)
                    && (h, kh, hd, kb, khd) == (p.heads, p.kv_heads, p.head_dim, b, hd),
                || {
                    format!(
                        "masked_attention q {:?} / k {:?} disagree with {p:?}",
                        ins[0].shape, ins[1].shape
                    )
                },
            )?;
            ensure(has_workspace, || {
                format!("{kernel_id} needs an F32 masked score workspace")
            })?;
            let sparse = kernel_id == "cuda_backend::int8_block_sparse_attention_key_bias";
            if sparse || kernel_id == "cuda_backend::int8_attention_key_bias" {
                let bias = extra.bias_input.filter(|(_, kind)| *kind == crate::exec::graph::AttnBiasKind::Key).and_then(|(at, _)| ins.get(at));
                let fits = bias.is_some_and(|bias| bias.dtype == DType::F32 && key_bias_strides(&bias.shape, b, h, sk).is_some());
                ensure(fits, || format!("{kernel_id} needs one F32 bias for each key, for all heads or for each"))?;
                let mask = if sparse { matches!(p.mask, AttentionMask::SolBlockSparse { block_size: 64, .. }) && sol_fits(p, sq, sk) } else { p.mask == AttentionMask::Dense };
                ensure(
                    mask && extra.key_len_input.is_none() && extra.q_segments.is_empty() && extra.k_segments.is_empty(),
                    || format!("{kernel_id} doesn't take {p:?} for {sq} queries and {sk} keys, or hide a key from a query"),
                )?;
                ensure(!node.sequence_parallel && !node.sequence_partitioned && node.ulysses_meta.is_none(), || format!("{kernel_id} runs on one card"))?;
            }
            if let Some(kl_idx) = extra.key_len_input {
                ensure(kl_idx < ins.len(), || {
                    format!(
                        "key_len_input index {kl_idx} out of bounds for {}",
                        ins.len()
                    )
                })?;
                let kl = ins[kl_idx];
                ensure(
                    matches!(kl.dtype, DType::I64 | DType::I32)
                        && (kl.shape.is_empty() || kl.shape == [1] || kl.shape == [b]),
                    || {
                        format!(
                            "masked_attention key_len must be I64/I32 with shape [], [1], or [{b}], got {:?} {}",
                            kl.shape, kl.dtype
                        )
                    },
                )?;
            }
            if let Some((b_idx, b_kind)) = extra.bias_input {
                ensure(b_idx < ins.len(), || {
                    format!("bias_input index {b_idx} out of bounds for {}", ins.len())
                })?;
                let bd = ins[b_idx];
                ensure(
                    matches!(bd.dtype, DType::F32 | DType::Bf16 | DType::Fp16),
                    || format!("masked_attention bias dtype {} must be float", bd.dtype),
                )?;
                match b_kind {
                    crate::exec::graph::AttnBiasKind::Key => {
                        let _ = (sq, sk);
                        ensure(!bd.shape.is_empty() && bd.shape.len() <= 4, || {
                            format!("Bias::Key rank must be 1..=4, got {:?}", bd.shape)
                        })?;
                    }
                    crate::exec::graph::AttnBiasKind::Segment => {
                        let nq = extra.q_segments.len();
                        let nk = extra.k_segments.len();
                        ensure(
                            nq > 0
                                && nk > 0
                                && bd.shape.len() >= 2
                                && bd.shape.len() <= 4
                                && bd.shape[bd.shape.len() - 2] == nq
                                && bd.shape[bd.shape.len() - 1] == nk,
                            || {
                                format!(
                                    "Bias::Segment expects trailing [{nq}, {nk}], got {:?}",
                                    bd.shape
                                )
                            },
                        )?;
                    }
                }
            }
            Ok(())
        }
        OpKind::TimestepEmbedding { dim, .. } => {
            arity(ins, outs, 1, 1)?;
            ensure(*dim > 0, || "timestep_embedding dim must be > 0".to_owned())?;
            ensure(
                matches!(ins[0].dtype, DType::F32 | DType::Bf16 | DType::Fp16)
                    && outs[0].dtype == ins[0].dtype
                    && outs[0].shape.last() == Some(dim),
                || {
                    format!(
                        "timestep_embedding {:?} ({}) -> {:?} ({}) incompatible with dim={dim}",
                        ins[0].shape, ins[0].dtype, outs[0].shape, outs[0].dtype
                    )
                },
            )
        }
        OpKind::Tap { .. } => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "tap output")
        }
        OpKind::RoPE { head_dim, .. } => {
            arity(ins, outs, 3, 1)?;
            let [_, s, _, hd] = bshd(ins[0], "x")?;
            same(ins[0], outs[0], "rope output")?;
            ensure(hd == *head_dim, || format!("x head_dim {hd} != {head_dim}"))?;
            check_rope_tables(&ins[1..], s, hd)
        }
        OpKind::QkNormRope {
            heads,
            kv_heads,
            head_dim,
            q_weight,
            k_weight,
            ..
        } => {
            arity(ins, outs, 4, 2)?;
            let [b, s, h, hd] = bshd(ins[0], "q")?;
            let [kb, ks, kh, khd] = bshd(ins[1], "k")?;
            same(ins[0], outs[0], "q output")?;
            same(ins[1], outs[1], "k output")?;
            ensure(
                (h, kh, hd, khd, kb, ks) == (*heads, *kv_heads, *head_dim, *head_dim, b, s)
                    && ins[1].dtype == ins[0].dtype,
                || {
                    format!(
                        "q {:?} / k {:?} disagree with the op",
                        ins[0].shape, ins[1].shape
                    )
                },
            )?;
            check_weights(&[Some(q_weight), Some(k_weight)], ins[0].dtype, hd)?;
            check_rope_tables(&ins[2..], s, hd)
        }
        OpKind::SiluMul => {
            arity(ins, outs, 2, 1)?;
            same(ins[0], ins[1], "up vs gate")?;
            same(ins[0], outs[0], "silu_mul output")
        }
        OpKind::SwiGluPacked { .. } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let rank = x.shape.len();
            ensure(
                rank >= 1
                    && y.shape.len() == rank
                    && x.dtype == y.dtype
                    && x.shape[..rank - 1] == y.shape[..rank - 1]
                    && x.shape[rank - 1] == y.shape[rank - 1].saturating_mul(2),
                || {
                    format!(
                        "swiglu_packed shape/dtype mismatch: in={:?}/{:?}, out={:?}/{:?}",
                        x.shape, x.dtype, y.shape, y.dtype
                    )
                },
            )
        }
        OpKind::Conv2d {
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            groups,
            weight,
            bias,
        } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            ensure(
                x.shape.len() == 4 && x.layout != Layout::Nhwc && y.layout != Layout::Nhwc,
                || format!("conv2d runs NCHW only, got {:?} {:?}", x.shape, x.layout),
            )?;
            let depthwise = groups == in_channels && groups == out_channels;
            ensure(*groups == 1 || depthwise, || {
                format!("grouped conv2d (groups={groups})")
            })?;
            let hw = |i: usize| conv_dim(x.shape[2 + i], kernel[i], stride[i], padding[i]);
            let expect = [Some(x.shape[0]), Some(*out_channels), hw(0), hw(1)];
            ensure(
                x.shape[1] == *in_channels
                    && x.dtype == y.dtype
                    && y.shape.iter().map(|&d| Some(d)).eq(expect),
                || {
                    format!(
                        "conv2d {:?} -> {:?} disagrees with its geometry",
                        x.shape, y.shape
                    )
                },
            )?;
            ensure(x.dtype != DType::F32 || depthwise || has_workspace, || {
                "F32 conv2d needs a workspace".to_owned()
            })?;
            let per_out = in_channels / groups * kernel[0] * kernel[1];
            check_weight(weight, x.dtype, out_channels * per_out)?;
            check_weights(&[bias.as_ref()], x.dtype, *out_channels)
        }
        OpKind::Conv3d {
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            groups,
            weight,
            bias,
        } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            ensure(
                x.shape.len() == 5 && x.layout == Layout::Contiguous && *groups == 1,
                || {
                    format!(
                        "conv3d runs ungrouped NCDHW only, got {:?} groups={groups}",
                        x.shape
                    )
                },
            )?;
            let dim = |i: usize| conv_dim(x.shape[2 + i], kernel[i], stride[i], padding[i]);
            let expect = [
                Some(x.shape[0]),
                Some(*out_channels),
                dim(0),
                dim(1),
                dim(2),
            ];
            ensure(
                x.shape[1] == *in_channels
                    && x.dtype == y.dtype
                    && y.shape.iter().map(|&d| Some(d)).eq(expect),
                || {
                    format!(
                        "conv3d {:?} -> {:?} disagrees with its geometry",
                        x.shape, y.shape
                    )
                },
            )?;
            let per_out = in_channels * kernel[0] * kernel[1] * kernel[2];
            check_weight(weight, x.dtype, out_channels * per_out)?;
            check_weights(&[bias.as_ref()], x.dtype, *out_channels)
        }
        OpKind::CausalConv3d { in_channels, out_channels, kernel, stride, padding, keep, norm, weight, bias } => {
            let given = usize::from(padding.before == FramesBefore::Given);
            ensure((1 + given..=2 + given).contains(&ins.len()) && outs.len() == 1 + usize::from(*keep > 0), || {
                format!("causal_conv3d with {:?} got {} inputs and {} outputs", padding.before, ins.len(), outs.len())
            })?;
            let (x, y) = (ins[0], outs[0]);
            let before = (given == 1).then(|| ins[1]);
            let expect = causal_conv3d_shapes(&x.shape, before.map(|b| b.shape.as_slice()), *out_channels, *kernel, *stride, *padding);
            let Some((read, _)) = expect.filter(|(read, out)| {
                x.layout == Layout::Contiguous && read[4] == *in_channels && x.dtype == y.dtype && *out == y.shape && *keep <= read[1]
            }) else {
                return Err(format!("causal_conv3d {:?} -> {:?} disagrees with its geometry", x.shape, y.shape));
            };
            let frames = |t: usize| TensorDesc::contiguous(vec![read[0], t, read[2], read[3], read[4]], x.dtype);
            if let Some(before) = before {
                same(before, &frames(before.shape[1]), "causal_conv3d's frames before")?;
            }
            if let Some(kept) = outs.get(1) {
                same(kept, &frames(*keep), "causal_conv3d's kept frames")?;
            }
            if let Some(sum) = ins.get(1 + given) {
                same(sum, y, "causal_conv3d's sum")?;
            }
            ensure(in_channels.is_multiple_of(8) || norm.is_none() && read[..] == x.shape, || {
                format!("{in_channels} channels can't be padded with channels last: not a multiple of 8")
            })?;
            if let Some(norm) = norm {
                ensure(norm.groups > 0 && in_channels.is_multiple_of(norm.groups), || {
                    format!("{in_channels} channels do not split into {} groups", norm.groups)
                })?;
                check_weights(&[Some(&norm.weight), Some(&norm.bias)], x.dtype, *in_channels)?;
            }
            check_weight(weight, x.dtype, out_channels * in_channels * kernel.iter().product::<usize>())?;
            check_weights(&[bias.as_ref()], x.dtype, *out_channels)
        }
        OpKind::Elementwise(ElementwiseOp::ScaleBy) => {
            arity(ins, outs, 2, 1)?;
            same(ins[0], outs[0], "scale_by output")?;
            let n = numel(ins[0])?;
            ensure(n > 0 && i32::try_from(n).is_ok(), || {
                format!("scale_by element count {n} must be in 1..=i32::MAX")
            })?;
            ensure(
                ins[1].numel().ok() == Some(1) && ins[1].dtype == ins[0].dtype,
                || {
                    format!(
                        "scale_by scalar must be 1-element {}, got {:?} {}",
                        ins[0].dtype, ins[1].shape, ins[1].dtype
                    )
                },
            )
        }
        OpKind::Elementwise(ElementwiseOp::Add | ElementwiseOp::Sub | ElementwiseOp::Mul) => {
            arity(ins, outs, 2, 1)?;
            // The kernels read both operands with the output's element count: no broadcast.
            same(ins[0], outs[0], "elementwise output")?;
            same(
                ins[1],
                outs[0],
                "elementwise operand b (broadcast is not supported)",
            )
        }
        OpKind::Elementwise(ElementwiseOp::Clamp { min, max }) => {
            arity(ins, outs, 1, 1)?;
            let (lo, hi) = (min.to_f32(), max.to_f32());
            ensure(lo.is_finite() && hi.is_finite() && lo <= hi, || {
                format!("clamp requires finite min <= max, got [{lo}, {hi}]")
            })?;
            same(ins[0], outs[0], "clamp output")
        }
        OpKind::Elementwise(_) => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "output")
        }
        OpKind::QuickGelu => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "quick_gelu output")?;
            ensure(has_workspace, || {
                "quick_gelu needs a gate workspace".to_owned()
            })
        }
        OpKind::Expand { target_shape } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            ensure(
                y.shape == *target_shape && y.dtype == x.dtype && x.shape.len() <= y.shape.len(),
                || format!("expand {:?} -> {:?} ({:?})", x.shape, y.shape, target_shape),
            )?;
            let pad = y.shape.len() - x.shape.len();
            for (idx, &xd) in x.shape.iter().enumerate() {
                let yd = y.shape[pad + idx];
                ensure(xd == yd || xd == 1, || {
                    format!("expand axis {idx}: dim {xd} cannot broadcast to {yd}")
                })?;
            }
            ensure(matches!(x.dtype.byte_size(), 1 | 2 | 4 | 8), || {
                format!("expand unsupported dtype {}", x.dtype)
            })
        }
        OpKind::ScaleBy => {
            arity(ins, outs, 2, 1)?;
            same(ins[0], outs[0], "scale_by output")?;
            ensure(
                ins[1].numel().ok() == Some(1)
                    && (ins[1].dtype == ins[0].dtype || ins[1].dtype == DType::F32),
                || {
                    format!(
                        "scale_by scalar must be 1-element float matching activation or F32, got {:?} {} for {}",
                        ins[1].shape, ins[1].dtype, ins[0].dtype
                    )
                },
            )?;
            ensure(has_workspace, || "scale_by needs a workspace".to_owned())
        }
        OpKind::ShardSequence { axis, global_len } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let non_axis_ok = x.dtype == y.dtype
                && x.shape.len() == y.shape.len()
                && *axis < x.shape.len()
                && x.shape
                    .iter()
                    .zip(&y.shape)
                    .enumerate()
                    .all(|(d, (&a, &b))| d == *axis || a == b);
            let ws = ulysses_rank.world_size.max(1);
            let expected_out = if ws > 1 {
                global_len.div_ceil(ws)
            } else {
                x.shape.get(*axis).copied().unwrap_or(0)
            };
            ensure(
                non_axis_ok
                    && *global_len > 0
                    && x.shape[*axis] >= *global_len
                    && y.shape[*axis] == expected_out,
                || {
                    format!(
                        "shard_sequence axis={axis} global_len={global_len} world_size={ws} incompatible with {:?} -> {:?}",
                        x.shape, y.shape
                    )
                },
            )
        }
        OpKind::GatherSequence { axis, global_len } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let non_axis_ok = x.dtype == y.dtype
                && x.shape.len() == y.shape.len()
                && *axis < x.shape.len()
                && x.shape
                    .iter()
                    .zip(&y.shape)
                    .enumerate()
                    .all(|(d, (&a, &b))| d == *axis || a == b);
            let ws = ulysses_rank.world_size.max(1);
            let expected_in = if ws > 1 {
                global_len.div_ceil(ws)
            } else {
                *global_len
            };
            ensure(
                non_axis_ok
                    && *global_len > 0
                    && x.shape[*axis] >= expected_in
                    && y.shape[*axis] == *global_len,
                || {
                    format!(
                        "gather_sequence axis={axis} global_len={global_len} world_size={ws} incompatible with {:?} -> {:?}",
                        x.shape, y.shape
                    )
                },
            )
        }
        OpKind::Moe {
            experts,
            top_k,
            shared,
            in_features,
            hidden,
            act,
            router_weight,
            router_bias,
            pick_bias,
            expert_weights,
            packed_experts,
            shared_weights,
            ..
        } => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "moe output")?;
            let dim = *ins[0].shape.last().ok_or("moe input rank 0")?;
            let experts_ok = match packed_experts {
                Some(_) => expert_weights.is_empty(),
                None => expert_weights.len() == *experts,
            };
            ensure(
                ins[0].shape.len() >= 2
                    && dim > 0
                    && *in_features == dim
                    && *experts > 0
                    && *top_k > 0
                    && *top_k <= *experts
                    && *hidden > 0
                    && experts_ok
                    && shared_weights.len() == *shared,
                || {
                    format!(
                        "invalid moe geometry experts={experts}, top_k={top_k}, in_features={in_features}, hidden={hidden}, dim={dim}"
                    )
                },
            )?;
            ensure(has_workspace, || "moe needs a workspace".to_owned())?;
            check_weight_any_dense(router_weight, experts * dim)?;
            for bias in router_bias.iter().chain(pick_bias) {
                check_weight_any_dense(bias, *experts)?;
            }
            let ggml = packed_experts.as_ref().is_some_and(|pe| pe.up_proj.encoding.is_ggml());
            let int8 = packed_experts.as_ref().filter(|pe| pe.is_int8());
            ensure(pick_bias.is_none() || ggml || int8.is_some(), || "a bias for the choice of experts needs them in 8 bits or fewer".to_owned())?;
            ensure(int8.is_some() == (*act == crate::exec::graph::FfnAct::SwiGlu7), || format!("{act:?} and these experts have no kernel together"))?;
            if let Some(pe) = int8 {
                let parts = [(pe.gate_proj.as_ref(), *hidden, dim), (Some(&pe.up_proj), *hidden, dim), (Some(&pe.down_proj), dim, *hidden)];
                for (weight, rows, cols) in parts {
                    let weight = weight.ok_or("the activation needs a gate")?;
                    let bytes = weight.encoding.quant_layout(&[*experts, rows, cols]).map(|l| l.bytes);
                    ensure(bytes == Some(weight.bytes) && cols % 256 == 0 && rows % 128 == 0, || {
                        format!("experts '{}' of {} B aren't [{experts}, {rows}, {cols}] with rows in 128 and columns in 256", weight.key, weight.bytes)
                    })?;
                }
                let picks = matches!(experts, 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 288 | 384 | 512 | 576);
                return ensure(picks && shared_weights.is_empty(), || format!("{experts} experts and {shared} shared ones have no kernel in 8 bits"));
            }
            // The biases are widened where the sum goes later.
            let biased = router_bias.is_some() || pick_bias.is_some();
            ensure(!(ggml && biased) || numel(ins[0])? >= *experts as u64, || "fewer numbers in the moe's input than experts".to_owned())?;
            if let Some(pe) = packed_experts {
                let check_packed_mat = |w: &WeightRef, rows_per_exp: usize, cols: usize| {
                    let total_rows = experts
                        .checked_mul(rows_per_exp)
                        .ok_or_else(|| "moe packed expert rows overflow".to_owned())?;
                    if w.encoding.is_ggml() {
                        check_ggml_weight(kernel_id, w.encoding, w, total_rows, cols)
                    } else {
                        check_weight(w, ins[0].dtype, total_rows * cols)
                    }
                };
                if let Some(g) = &pe.gate_proj {
                    check_packed_mat(g, *hidden, dim)?;
                }
                check_packed_mat(&pe.up_proj, *hidden, dim)?;
                check_packed_mat(&pe.down_proj, dim, *hidden)?;
            }
            for ew in expert_weights.iter().chain(shared_weights.iter()) {
                if let Some(g) = &ew.gate_proj {
                    check_weight(g, ins[0].dtype, hidden * dim)?;
                }
                check_weight(&ew.up_proj, ins[0].dtype, hidden * dim)?;
                check_weight(&ew.down_proj, ins[0].dtype, dim * hidden)?;
            }
            Ok(())
        }
        OpKind::Cast { target } => {
            arity(ins, outs, 1, 1)?;
            ensure(
                DENSE.contains(target)
                    && outs[0].dtype == *target
                    && ins[0].numel().ok() == outs[0].numel().ok(),
                || format!("cast {} -> {target} is not supported", ins[0].dtype),
            )
        }
        OpKind::Reshape { .. } => {
            arity(ins, outs, 1, 1)?;
            let bytes = ins[0].byte_len().ok();
            ensure(bytes.is_some() && bytes == outs[0].byte_len().ok(), || {
                format!(
                    "reshape {:?} -> {:?} changes byte length",
                    ins[0].shape, outs[0].shape
                )
            })
        }
        OpKind::Pad { pads } => {
            arity(ins, outs, 1, 1)?;
            ensure(!pads.is_empty() && pads.len() == ins[0].shape.len(), || {
                format!("pad {:?} does not match input {:?}", pads, ins[0].shape)
            })?;
            let expect: Option<Vec<usize>> = ins[0]
                .shape
                .iter()
                .zip(pads.iter())
                .map(|(&d, &(b, a))| d.checked_add(b)?.checked_add(a))
                .collect();
            shaped(outs[0], expect.as_deref(), ins[0].dtype, "pad output")
        }
        OpKind::UpsampleNearest2x => {
            arity(ins, outs, 1, 1)?;
            let [b, c, h, w] = nchw(ins[0], "upsample_nearest_2x input")?;
            nchw(outs[0], "upsample_nearest_2x output")?;
            ensure(
                b > 0
                    && c > 0
                    && h > 0
                    && w > 0
                    && matches!(ins[0].dtype.byte_size(), 1 | 2 | 4 | 8),
                || {
                    format!(
                        "upsample_nearest_2x invalid input {:?} {}",
                        ins[0].shape, ins[0].dtype
                    )
                },
            )?;
            let expect = h
                .checked_mul(2)
                .zip(w.checked_mul(2))
                .map(|(h2, w2)| [b, c, h2, w2]);
            shaped(
                outs[0],
                expect.as_ref().map(|e| &e[..]),
                ins[0].dtype,
                "upsample_nearest_2x output",
            )
        }
        OpKind::WeightConst { weight } => {
            arity(ins, outs, 0, 1)?;
            let numel = outs[0].numel().map_err(|e| e.to_string())?;
            let w_dt = match weight.encoding {
                WeightEncoding::F32 => Some(DType::F32),
                WeightEncoding::Bf16 => Some(DType::Bf16),
                WeightEncoding::F16 => Some(DType::Fp16),
                _ => None,
            };
            if let Some(src_dt) = w_dt
                && matches!(outs[0].dtype, DType::F32 | DType::Bf16 | DType::Fp16)
            {
                check_weight(weight, src_dt, numel)
            } else {
                check_weight(weight, outs[0].dtype, numel)
            }
        }
        OpKind::Permute { dims: order } => {
            arity(ins, outs, 1, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let rank = x.shape.len();
            let mut seen = [false; 6];
            ensure(
                rank <= 6
                    && order.len() == rank
                    && order
                        .iter()
                        .all(|&d| d < rank && !std::mem::replace(&mut seen[d], true)),
                || {
                    format!(
                        "permute {order:?} of a rank-{rank} input (copy_strided runs rank <= 6)"
                    )
                },
            )?;
            let expect: Vec<usize> = order.iter().map(|&d| x.shape[d]).collect();
            shaped(y, Some(&expect), x.dtype, "permute output")?;
            ensure(matches!(x.dtype.byte_size(), 1 | 2 | 4 | 8), || {
                format!("copy_strided does not move {}", x.dtype)
            })
        }
        OpKind::PixelShuffle { factor } => {
            arity(ins, outs, 1, 1)?;
            let [b, c, h, w] = nchw(ins[0], "pixel_shuffle input")?;
            nchw(outs[0], "pixel_shuffle output")?;
            let r = *factor;
            let expect = r
                .checked_mul(r)
                .filter(|&r2| r2 > 0 && c.is_multiple_of(r2))
                .and_then(|r2| Some([b, c / r2, h.checked_mul(r)?, w.checked_mul(r)?]));
            shaped(
                outs[0],
                expect.as_ref().map(|e| &e[..]),
                ins[0].dtype,
                "pixel_shuffle output",
            )
        }
        OpKind::Pad2d {
            pad_bottom,
            pad_right,
        } => {
            arity(ins, outs, 1, 1)?;
            let [b, c, h, w] = nchw(ins[0], "pad_2d input")?;
            nchw(outs[0], "pad_2d output")?;
            let expect = h
                .checked_add(*pad_bottom)
                .zip(w.checked_add(*pad_right))
                .map(|(h, w)| [b, c, h, w]);
            shaped(
                outs[0],
                expect.as_ref().map(|e| &e[..]),
                ins[0].dtype,
                "pad_2d output",
            )
        }
        OpKind::BatchNorm2d {
            weight,
            bias,
            running_mean,
            running_var,
            ..
        } => {
            arity(ins, outs, 1, 1)?;
            let [_, c, _, _] = nchw(ins[0], "batch_norm input")?;
            same(ins[0], outs[0], "batch_norm output")?;
            // The kernels read all four `[C]` parameters as `*const f32`.
            [weight, bias, running_mean, running_var]
                .into_iter()
                .try_for_each(|p| check_weight(p, DType::F32, c))
        }
        OpKind::AdaptiveAvgPool2d => {
            arity(ins, outs, 1, 1)?;
            let [b, c, _, _] = nchw(ins[0], "pool input")?;
            nchw(outs[0], "pool output")?;
            shaped(outs[0], Some(&[b, c, 1, 1]), ins[0].dtype, "pool output")
        }
        OpKind::Interpolate2dBilinear { out_h, out_w, .. }
        | OpKind::Interpolate2dBicubic { out_h, out_w, .. } => {
            arity(ins, outs, 1, 1)?;
            let [b, c, in_h, in_w] = nchw(ins[0], "interpolate input")?;
            nchw(outs[0], "interpolate output")?;
            let expect = [b, c, *out_h, *out_w];
            ensure(in_h > 0 && in_w > 0, || {
                "empty interpolate input".to_owned()
            })?;
            ensure(*out_h > 0 && *out_w > 0, || {
                "empty interpolate target".to_owned()
            })?;
            shaped(outs[0], Some(&expect), ins[0].dtype, "interpolate output")
        }
        OpKind::WindowPartitionShift {
            h,
            w,
            hp,
            wp,
            h_sp,
            w_sp,
            shift_h,
            shift_w,
        } => {
            arity(ins, outs, 1, 1)?;
            let [b, l, c] = dims::<3>(ins[0], "window_partition input")?;
            let nw = window_grid(*h, *w, *hp, *wp, *h_sp, *w_sp, *shift_h, *shift_w)?;
            ensure(Some(l) == h.checked_mul(*w), || {
                format!("window_partition input has {l} tokens, not {h}x{w}")
            })?;
            let expect = b
                .checked_mul(nw)
                .zip(h_sp.checked_mul(*w_sp))
                .map(|(bw, n)| [bw, n, c]);
            shaped(
                outs[0],
                expect.as_ref().map(|e| &e[..]),
                ins[0].dtype,
                "window_partition output",
            )
        }
        OpKind::WindowAttention {
            num_heads,
            h_sp,
            w_sp,
            hp,
            wp,
            shift_h,
            shift_w,
            ..
        } => {
            ensure(matches!(ins.len(), 1 | 2) && outs.len() == 1, || {
                format!(
                    "window_attention takes qkv and an optional bias table, got {} inputs",
                    ins.len()
                )
            })?;
            let [b_win, n, c3] = dims::<3>(ins[0], "window_attention qkv")?;
            let (heads, c) = (*num_heads, c3 / 3);
            ensure(
                *h_sp > 0
                    && *w_sp > 0
                    && hp >= h_sp
                    && wp >= w_sp
                    && hp.is_multiple_of(*h_sp)
                    && wp.is_multiple_of(*w_sp)
                    && Some(n) == h_sp.checked_mul(*w_sp),
                || {
                    format!(
                        "qkv {:?} does not hold {h_sp}x{w_sp} windows of a {hp}x{wp} grid",
                        ins[0].shape
                    )
                },
            )?;
            // The kernel keeps one head's row in registers: head_dim <= 256.
            ensure(
                c3.is_multiple_of(3)
                    && heads > 0
                    && c > 0
                    && c.is_multiple_of(heads)
                    && c / heads <= 256,
                || format!("qkv width {c3} does not split into 3 x {heads} heads of <= 256"),
            )?;
            let nw = (hp / h_sp) * (wp / w_sp);
            ensure(
                (*shift_h == 0 && *shift_w == 0) || b_win.is_multiple_of(nw),
                || format!("shifted window batch {b_win} is not a multiple of {nw} windows"),
            )?;
            if let Some(table) = ins.get(1) {
                let rows = (2 * h_sp - 1) * (2 * w_sp - 1);
                shaped(
                    table,
                    Some(&[rows, heads]),
                    DType::F32,
                    "relative position bias table",
                )?;
            }
            shaped(
                outs[0],
                Some(&[b_win, n, c]),
                ins[0].dtype,
                "window_attention output",
            )
        }
        OpKind::WindowAttention3d {
            tq,
            tk,
            height,
            width,
            windows,
            temporal_window,
            ..
        } => {
            arity(ins, outs, 3, 1)?;
            let [b, sq, num_heads, head_dim] = dims::<4>(ins[0], "window_attention_3d q")?;
            let [bk, sk, kv_heads, dk] = dims::<4>(ins[1], "window_attention_3d k")?;
            ensure(
                b > 0
                    && *tq > 0
                    && *tk >= *tq
                    && *height > 0
                    && *width > 0
                    && *temporal_window > 0
                    && num_heads > 0
                    && kv_heads > 0
                    && num_heads.is_multiple_of(kv_heads)
                    && matches!(head_dim, 16 | 32 | 48 | 64 | 128),
                || {
                    format!(
                        "window_attention_3d unsupported dims: q={:?}, k={:?}, tq={tq}, tk={tk}, grid=({height},{width}), tw={temporal_window}",
                        ins[0].shape, ins[1].shape
                    )
                },
            )?;
            let hw = height
                .checked_mul(*width)
                .ok_or_else(|| "window_attention_3d height * width overflow".to_owned())?;
            ensure(
                Some(sq) == tq.checked_mul(hw) && Some(sk) == tk.checked_mul(hw),
                || {
                    format!(
                        "window_attention_3d seq lens ({sq},{sk}) do not match ({tq},{tk})*{height}*{width}"
                    )
                },
            )?;
            ensure(
                bk == b && dk == head_dim && ins[1].dtype == ins[0].dtype,
                || format!("window_attention_3d k {:?} incompatible with q {:?}", ins[1], ins[0]),
            )?;
            same(ins[1], ins[2], "window_attention_3d v vs k")?;
            ensure(
                !windows.is_empty()
                    && windows.len() <= 8
                    && (windows.len() == 1 || windows.len() == *tk)
                    && windows.iter().all(|&[wh, ww]| wh > 0 && ww > 0),
                || format!("window_attention_3d invalid windows {windows:?} for tk={tk}"),
            )?;
            shaped(
                outs[0],
                Some(&[b, sq, num_heads, head_dim]),
                ins[0].dtype,
                "window_attention_3d output",
            )
        }
        OpKind::WindowUnpartitionUnshift {
            batch,
            h,
            w,
            hp,
            wp,
            h_sp,
            w_sp,
            shift_h,
            shift_w,
        } => {
            arity(ins, outs, 1, 1)?;
            let [bn, n, c] = dims::<3>(ins[0], "window_unpartition input")?;
            let nw = window_grid(*h, *w, *hp, *wp, *h_sp, *w_sp, *shift_h, *shift_w)?;
            ensure(
                Some(bn) == batch.checked_mul(nw) && n == h_sp * w_sp,
                || {
                    format!(
                        "window_unpartition input {:?} is not {batch} x {nw} windows of {h_sp}x{w_sp}",
                        ins[0].shape
                    )
                },
            )?;
            let expect = h.checked_mul(*w).map(|hw| [*batch, hw, c]);
            shaped(
                outs[0],
                expect.as_ref().map(|e| &e[..]),
                ins[0].dtype,
                "window_unpartition output",
            )
        }
        OpKind::DeformConv2d {
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            groups,
            has_mask,
            weight,
            bias,
        } => {
            arity(ins, outs, if *has_mask { 3 } else { 2 }, 1)?;
            ensure(*groups == 1, || {
                format!("grouped deform_conv2d (groups={groups})")
            })?;
            ensure(has_workspace, || {
                "deform_conv2d needs a workspace".to_owned()
            })?;
            let (x, off, y) = (ins[0], ins[1], outs[0]);
            let [b, c_in, h, w] = nchw(x, "deform_conv2d input")?;
            let [yb, c_out, h_out, w_out] = nchw(y, "deform_conv2d output")?;
            let out_dim = |i: usize, input: usize| {
                let span = dilation[i]
                    .checked_mul(kernel[i].checked_sub(1)?)?
                    .checked_add(1)?;
                (dilation[i] > 0).then(|| conv_dim(input, span, stride[i], padding[i]))?
            };
            ensure(
                (yb, c_in, c_out) == (b, *in_channels, *out_channels)
                    && y.dtype == x.dtype
                    && out_dim(0, h) == Some(h_out)
                    && out_dim(1, w) == Some(w_out),
                || {
                    format!(
                        "deform_conv2d {:?} -> {:?} disagrees with its geometry",
                        x.shape, y.shape
                    )
                },
            )?;
            nchw(off, "deform_conv2d offset")?;
            let k_area = kernel[0] * kernel[1];
            let groups_of = |ch: usize| (k_area > 0).then(|| ch / (2 * k_area));
            let og = groups_of(off.shape[1]).filter(|&og| og > 0 && c_in.is_multiple_of(og));
            let Some(og) = og else {
                return Err(format!(
                    "offset {:?} does not hold 2 x kh x kw per offset group",
                    off.shape
                ));
            };
            shaped(
                off,
                Some(&[b, 2 * og * k_area, h_out, w_out]),
                x.dtype,
                "deform_conv2d offset",
            )?;
            if *has_mask {
                nchw(ins[2], "deform_conv2d mask")?;
                shaped(
                    ins[2],
                    Some(&[b, og * k_area, h_out, w_out]),
                    x.dtype,
                    "deform_conv2d mask",
                )?;
            }
            check_weight(weight, x.dtype, c_out * c_in * k_area)?;
            check_weights(&[bias.as_ref()], x.dtype, c_out)
        }
        OpKind::MulSpatialGate => {
            arity(ins, outs, 2, 1)?;
            let [b, _, h, w] = nchw(ins[0], "spatial gate input")?;
            nchw(ins[1], "spatial gate")?;
            shaped(ins[1], Some(&[b, 1, h, w]), ins[0].dtype, "spatial gate")?;
            same(ins[0], outs[0], "spatial gate output")
        }
        OpKind::L2NormalizeRows { .. } => {
            arity(ins, outs, 1, 1)?;
            f32_rows(ins[0], "l2_normalize input")?;
            same(ins[0], outs[0], "l2_normalize output")
        }
        OpKind::BmmNT => {
            arity(ins, outs, 2, 1)?;
            let (a, b) = (ins[0], ins[1]);
            let r = a.shape.len();
            ensure(
                r >= 2
                    && b.shape.len() == r
                    && a.shape[..r - 2] == b.shape[..r - 2]
                    && a.shape[r - 1] == b.shape[r - 1]
                    && !a.shape.contains(&0)
                    && !b.shape.contains(&0)
                    && b.dtype == DType::F32,
                || {
                    format!(
                        "bmm_nt a {:?} {} / b {:?} {}",
                        a.shape, a.dtype, b.shape, b.dtype
                    )
                },
            )?;
            let mut expect = a.shape.clone();
            expect[r - 1] = b.shape[r - 2];
            shaped(outs[0], Some(&expect), DType::F32, "bmm_nt output")
        }
        OpKind::ScaleSoftmaxRows { scales } => {
            arity(ins, outs, 1, 1)?;
            let [_, heads, _, _] = dims::<4>(ins[0], "softmax input")?;
            ensure(
                matches!(ins[0].layout, Layout::Contiguous | Layout::Bhsd),
                || {
                    format!(
                        "softmax input must be [B, H, R, C], got {:?}",
                        ins[0].layout
                    )
                },
            )?;
            f32_rows(ins[0], "softmax input")?;
            same(ins[0], outs[0], "softmax output")?;
            // Per-head scales are read as `*const f32`.
            scales
                .as_ref()
                .map_or(Ok(()), |s| check_weight(s, DType::F32, heads))
        }
        OpKind::Conv1d {
            in_channels,
            out_channels,
            kernel,
            stride,
            pad_left,
            pad_right,
            dilation,
            groups,
            pad_mode,
            weight,
            bias,
        } => {
            arity(ins, outs, 1, 1)?;
            let [b, c_in, l_in] = dims::<3>(ins[0], "conv1d input")?;
            let [ob, c_out, l_out] = dims::<3>(outs[0], "conv1d output")?;
            ensure(
                ins[0].dtype == DType::F32
                    && outs[0].dtype == DType::F32
                    && *groups > 0
                    && in_channels.is_multiple_of(*groups)
                    && out_channels.is_multiple_of(*groups)
                    && *kernel > 0
                    && *stride > 0
                    && *dilation > 0
                    && *pad_mode <= 2
                    && b == ob
                    && c_in == *in_channels
                    && c_out == *out_channels,
                || format!("conv1d {:?} -> {:?} invalid geometry", ins[0].shape, outs[0].shape),
            )?;
            let eff_k = (*dilation) * (kernel.saturating_sub(1)) + 1;
            let padded = l_in + *pad_left + *pad_right;
            ensure(
                padded >= eff_k && (padded - eff_k) / *stride + 1 == l_out,
                || format!("conv1d output len {l_out} disagrees with padded={padded}, eff_k={eff_k}, stride={stride}"),
            )?;
            check_weight_any_dense(weight, out_channels * (in_channels / groups) * kernel)?;
            check_weights(&[bias.as_ref()], DType::F32, *out_channels)
        }
        OpKind::ConvTranspose1d {
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
            weight,
            bias,
        } => {
            arity(ins, outs, 1, 1)?;
            let [b, c_in, l_in] = dims::<3>(ins[0], "conv_transpose1d input")?;
            let [ob, c_out, l_out] = dims::<3>(outs[0], "conv_transpose1d output")?;
            ensure(
                ins[0].dtype == DType::F32
                    && outs[0].dtype == DType::F32
                    && *groups > 0
                    && in_channels.is_multiple_of(*groups)
                    && out_channels.is_multiple_of(*groups)
                    && *kernel > 0
                    && *stride > 0
                    && *dilation > 0
                    && b == ob
                    && c_in == *in_channels
                    && c_out == *out_channels,
                || format!("conv_transpose1d {:?} -> {:?} invalid geometry", ins[0].shape, outs[0].shape),
            )?;
            let eff_k = (*dilation) * (kernel.saturating_sub(1)) + 1;
            let expected = (l_in.saturating_sub(1)) * (*stride) + eff_k + *output_padding;
            ensure(
                expected >= 2 * (*padding) && expected - 2 * (*padding) == l_out,
                || format!("conv_transpose1d output len {l_out} disagrees with geometry"),
            )?;
            check_weight(weight, DType::F32, in_channels * (out_channels / groups) * kernel)?;
            check_weights(&[bias.as_ref()], DType::F32, *out_channels)
        }
        OpKind::Snake1d { alpha, beta, .. } => {
            arity(ins, outs, 1, 1)?;
            let [_, c, _] = dims::<3>(ins[0], "snake1d input")?;
            same(ins[0], outs[0], "snake1d output")?;
            ensure(ins[0].dtype == DType::F32, || "snake1d requires F32".to_owned())?;
            check_weights(&[Some(alpha), beta.as_ref()], DType::F32, c)
        }
        OpKind::KaiserSincResample1d {
            ratio,
            upsample,
            filter,
        } => {
            arity(ins, outs, 1, 1)?;
            let [b, c, l_in] = dims::<3>(ins[0], "kaiser_sinc_resample1d input")?;
            let [ob, oc, l_out] = dims::<3>(outs[0], "kaiser_sinc_resample1d output")?;
            let expected_l = if *upsample {
                l_in.checked_mul(*ratio)
            } else if *ratio > 0 {
                Some(l_in.div_ceil(*ratio))
            } else {
                None
            };
            ensure(
                ins[0].dtype == DType::F32
                    && outs[0].dtype == DType::F32
                    && *ratio > 0
                    && b == ob
                    && c == oc
                    && expected_l == Some(l_out),
                || format!("kaiser_sinc_resample1d {:?} -> {:?} ratio={ratio} up={upsample}", ins[0].shape, outs[0].shape),
            )?;
            ensure(
                filter.encoding == WeightEncoding::F32 && filter.bytes >= 4 && filter.bytes.is_multiple_of(4),
                || format!("kaiser_sinc_resample1d filter must be F32, got {} ({} B)", filter.encoding, filter.bytes),
            )
        }
        // `verify_schedule` has compared the shapes.
        OpKind::ToRam | OpKind::FromRam { .. } => arity(ins, outs, 1, 1),
        OpKind::SliceAt { axis, len } => {
            arity(ins, outs, 2, 1)?;
            ensure(
                ins[1].dtype == DType::I64 && ins[1].numel().ok() == Some(1),
                || {
                    format!(
                        "slice_at index must be 1-element I64, got {:?} {}",
                        ins[1].shape, ins[1].dtype
                    )
                },
            )?;
            ensure(
                *axis < ins[0].shape.len() && *len <= ins[0].shape[*axis],
                || {
                    format!(
                        "slice_at axis={axis} len={len} out of bounds for {:?}",
                        ins[0].shape
                    )
                },
            )?;
            let mut expect = ins[0].shape.clone();
            expect[*axis] = *len;
            shaped(outs[0], Some(&expect), ins[0].dtype, "slice_at output")
        }
        OpKind::WriteSlice { axes, const_starts } => {
            ensure(axes.len() == const_starts.len(), || {
                "write_slice axes/const_starts length mismatch".to_owned()
            })?;
            let bound_count = const_starts.iter().filter(|s| s.is_none()).count();
            arity(ins, outs, 2 + bound_count, 1)?;
            same(ins[0], outs[0], "write_slice output")?;
            let (base, update) = (ins[0], ins[1]);
            ensure(
                base.dtype == update.dtype && base.shape.len() == update.shape.len(),
                || {
                    format!(
                        "write_slice base {:?} {} incompatible with update {:?} {}",
                        base.shape, base.dtype, update.shape, update.dtype
                    )
                },
            )?;
            let rank = base.shape.len();
            let mut sliced = vec![false; rank];
            for (&ax, &st) in axes.iter().zip(const_starts.iter()) {
                ensure(
                    ax < rank && !std::mem::replace(&mut sliced[ax], true),
                    || format!("write_slice invalid or duplicate axis {ax} for rank {rank}"),
                )?;
                ensure(update.shape[ax] <= base.shape[ax], || {
                    format!(
                        "write_slice update axis {ax} len {} > base {}",
                        update.shape[ax], base.shape[ax]
                    )
                })?;
                if let Some(s) = st {
                    ensure(
                        s.checked_add(update.shape[ax])
                            .is_some_and(|end| end <= base.shape[ax]),
                        || {
                            format!(
                                "write_slice const range {s}..+{} exceeds base axis {ax} len {}",
                                update.shape[ax], base.shape[ax]
                            )
                        },
                    )?;
                }
            }
            for (ax, &is_sliced) in sliced.iter().enumerate() {
                if !is_sliced {
                    ensure(update.shape[ax] == base.shape[ax], || {
                        format!(
                            "write_slice unsliced axis {ax} mismatch: {} vs {}",
                            update.shape[ax], base.shape[ax]
                        )
                    })?;
                }
            }
            for bound in &ins[2..] {
                ensure(
                    bound.dtype == DType::I64 && bound.numel().ok() == Some(1),
                    || {
                        format!(
                            "write_slice bound index must be 1-element I64, got {:?} {}",
                            bound.shape, bound.dtype
                        )
                    },
                )?;
            }
            Ok(())
        }
        OpKind::Embedding {
            vocab_size,
            embed_dim,
            weight,
        } => {
            arity(ins, outs, 1, 1)?;
            ensure(ins[0].dtype == DType::I32, || {
                format!("embedding ids must be I32, got {}", ins[0].dtype)
            })?;
            let mut expect = ins[0].shape.clone();
            expect.push(*embed_dim);
            ensure(outs[0].shape == expect, || {
                format!(
                    "embedding output shape {:?} != expected {expect:?}",
                    outs[0].shape
                )
            })?;
            ensure(DENSE.contains(&outs[0].dtype), || {
                format!(
                    "embedding output dtype {} must be F32/BF16/FP16",
                    outs[0].dtype
                )
            })?;
            if let Some((enc, _)) = ggml_kernel(kernel_id) {
                check_ggml_weight(kernel_id, enc, weight, *vocab_size, *embed_dim)?;
                ensure(
                    outs[0].dtype == DType::F32 || ins[0].numel().ok() == Some(0) || has_workspace,
                    || {
                        format!(
                            "{kernel_id} needs an F32 gather workspace for {} output",
                            outs[0].dtype
                        )
                    },
                )?;
                return Ok(());
            }
            check_weight(weight, outs[0].dtype, vocab_size * embed_dim)
        }
        OpKind::GatherRows { axis } => {
            arity(ins, outs, 2, 1)?;
            ensure(*axis < ins[0].shape.len(), || {
                format!(
                    "gather_rows axis {axis} out of bounds for {:?}",
                    ins[0].shape
                )
            })?;
            ensure(
                ins[1].shape.len() == 1 && matches!(ins[1].dtype, DType::I32 | DType::I64),
                || {
                    format!(
                        "gather_rows indices must be 1D I32/I64, got {:?} {}",
                        ins[1].shape, ins[1].dtype
                    )
                },
            )?;
            let mut expect = ins[0].shape.clone();
            expect[*axis] = ins[1].shape[0];
            shaped(outs[0], Some(&expect), ins[0].dtype, "gather_rows output")
        }
        OpKind::Argmax => {
            arity(ins, outs, 1, 1)?;
            ensure(
                matches!(ins[0].dtype, DType::F32 | DType::Bf16 | DType::Fp16),
                || format!("argmax input must be F32/BF16/FP16, got {}", ins[0].dtype),
            )?;
            let cols = ins[0].shape.last().copied().unwrap_or(0);
            let numel = ins[0].numel().unwrap_or(0);
            let rows = if cols > 0 { numel / cols } else { 0 };
            ensure(
                cols > 0 && rows > 0 && cols <= i32::MAX as usize,
                || format!("argmax input shape {:?} has invalid dims", ins[0].shape),
            )?;
            shaped(outs[0], Some(&[rows]), DType::I32, "argmax output")
        }
        OpKind::RopePos {
            head_dim,
            rot_dim,
            vision,
            ..
        } => {
            arity(ins, outs, 2, 1)?;
            let [_, s, _, hd] = bshd(ins[0], "x")?;
            same(ins[0], outs[0], "rope_pos output")?;
            ensure(
                hd == *head_dim
                    && *rot_dim <= hd
                    && rot_dim % 2 == 0
                    && (!*vision || *rot_dim == hd / 2),
                || {
                    format!(
                        "rope_pos invalid head_dim={head_dim}, rot_dim={rot_dim}, vision={vision}, x_hd={hd}"
                    )
                },
            )?;
            ensure(
                ins[1].dtype == DType::I32 && (ins[1].shape == [s] || ins[1].shape == [4, s]),
                || {
                    format!(
                        "rope_pos pos must be I32 [{s}] or [4, {s}], got {:?} {}",
                        ins[1].shape, ins[1].dtype
                    )
                },
            )
        }
        OpKind::KvAttention {
            heads,
            kv_heads,
            head_dim,
            mask,
            sliding_window,
            has_prefix,
            has_new_kv,
            has_kv_len,
            has_scatter_pos,
            select_block_size,
            ..
        } => {
            ensure(sliding_window.is_none(), || {
                "CUDA kv_attention sliding_window is not yet supported on this backend".to_owned()
            })?;
            let base_ins = match (*has_prefix, *has_new_kv) {
                (false, true) => 4,
                (true, true) => 7,
                (true, false) => 5,
                (false, false) => {
                    return Err("kv_attention requires prefix KV or new KV".to_owned());
                }
            };
            let has_select = *select_block_size > 0;
            let expected_ins = base_ins
                + usize::from(*has_kv_len)
                + usize::from(*has_scatter_pos)
                + usize::from(has_select);
            arity(ins, outs, expected_ins, 1)?;
            let [b, seq_q, h, hd] = bshd(ins[0], "q")?;
            same(ins[0], outs[0], "kv_attention output vs q")?;
            ensure(
                *heads > 0
                    && *kv_heads > 0
                    && heads.is_multiple_of(*kv_heads)
                    && (h, hd) == (*heads, *head_dim)
                    && hd <= 256,
                || {
                    format!(
                        "kv_attention q {:?} disagrees with heads={heads}, kv_heads={kv_heads}, head_dim={head_dim}",
                        ins[0].shape
                    )
                },
            )?;
            let causal = kernel_id.contains("causal");
            ensure(
                matches!(
                    (*mask, causal),
                    (AttentionMask::Dense, false) | (AttentionMask::Causal, true)
                ),
                || format!("kv_attention mask {mask:?} does not match kernel '{kernel_id}'"),
            )?;
            if *has_new_kv {
                let [kb, _, kh, khd] = bshd(ins[1], "k_new")?;
                same(ins[1], ins[2], "v_new vs k_new")?;
                ensure(
                    (kb, kh, khd) == (b, *kv_heads, hd) && ins[1].dtype == ins[0].dtype,
                    || "kv_attention k_new incompatible with q".to_owned(),
                )?;
            }
            if *has_prefix {
                let off = if *has_new_kv { 3 } else { 1 };
                let [pb, _, ph, phd] = bshd(ins[off], "k_prefix")?;
                same(ins[off], ins[off + 1], "v_prefix vs k_prefix")?;
                ensure(
                    (pb, ph, phd) == (b, *kv_heads, hd) && ins[off].dtype == ins[0].dtype,
                    || "kv_attention k_prefix incompatible with q".to_owned(),
                )?;
                let plen = ins[off + 2];
                let qlen = ins[off + 3];
                ensure(
                    plen.dtype == DType::I64
                        && plen.numel().ok() == Some(1)
                        && qlen.dtype == DType::I64
                        && qlen.numel().ok() == Some(1),
                    || "kv_attention prefix_len and valid_q_len must be 1-element I64".to_owned(),
                )?;
            } else {
                let qlen = ins[3];
                ensure(
                    qlen.dtype == DType::I64 && qlen.numel().ok() == Some(1),
                    || "kv_attention valid_q_len must be 1-element I64".to_owned(),
                )?;
            }
            if *has_kv_len {
                let kvlen = ins[base_ins];
                ensure(
                    kvlen.dtype == DType::I32 && kvlen.numel().ok() == Some(1),
                    || "kv_attention kv_len must be 1-element I32".to_owned(),
                )?;
            }
            if *has_scatter_pos {
                let sp = ins[base_ins + usize::from(*has_kv_len)];
                ensure(
                    sp.dtype == DType::I32 && sp.numel().ok() == Some(seq_q),
                    || format!("kv_attention scatter_pos must be {seq_q}-element I32"),
                )?;
            }
            if has_select {
                let sel = ins[base_ins + usize::from(*has_kv_len) + usize::from(*has_scatter_pos)];
                ensure(
                    sel.shape.len() == 2
                        && sel.shape[0] == seq_q
                        && sel.shape[1] >= 3
                        && sel.dtype == DType::I32,
                    || {
                        format!(
                            "kv_attention select blocks must be 2D [{seq_q}, top_k_blocks + 2] I32, got {:?} {}",
                            sel.shape, sel.dtype
                        )
                    },
                )?;
                ensure(matches!(*head_dim, 64 | 128 | 256), || {
                    format!("CUDA sparse kv_attention requires head_dim in {{64, 128, 256}}, got {head_dim}")
                })?;
            }
            ensure(has_workspace, || {
                "kv_attention requires a prepared workspace".to_owned()
            })
        }
        OpKind::DeltaNet {
            num_k_heads,
            num_v_heads,
            head_dim,
            has_state_in,
            has_state_snap,
            ..
        } => {
            let expected_ins =
                (if *has_state_in { 7 } else { 6 }) + usize::from(*has_state_snap);
            arity(ins, outs, expected_ins, 2)?;
            let [b, s, hk, d] = bshd(ins[0], "q")?;
            same(ins[0], ins[1], "k vs q")?;
            let [vb, vs, hv, vd] = bshd(ins[2], "v")?;
            let ok_dt = |dt: DType| dt == ins[2].dtype || dt == DType::F32;
            ensure(
                (b, hk, d) == (1, *num_k_heads, *head_dim)
                    && (vb, vs, hv, vd) == (b, s, *num_v_heads, *head_dim)
                    && matches!(ins[2].dtype, DType::F32 | DType::Bf16 | DType::Fp16)
                    && *num_k_heads > 0
                    && *num_v_heads > 0
                    && num_v_heads.is_multiple_of(*num_k_heads)
                    && matches!(*head_dim, 16 | 32 | 64 | 128)
                    && ok_dt(ins[0].dtype)
                    && ins[3].shape == [b, s, hv]
                    && ins[4].shape == [b, s, hv]
                    && ok_dt(ins[3].dtype)
                    && ok_dt(ins[4].dtype),
                || {
                    format!(
                        "delta_net invalid inputs q={:?}({}) v={:?}({}) gate={:?}({}) beta={:?}({})",
                        ins[0].shape, ins[0].dtype, ins[2].shape, ins[2].dtype,
                        ins[3].shape, ins[3].dtype, ins[4].shape, ins[4].dtype
                    )
                },
            )?;
            let valid_idx = if *has_state_in {
                let st = ins[5];
                ensure(st.dtype == DType::F32 && st.shape == [b, hv, d, d], || {
                    format!(
                        "delta_net state_in must be F32 [{b}, {hv}, {d}, {d}], got {:?} {}",
                        st.shape, st.dtype
                    )
                })?;
                6
            } else {
                5
            };
            let vlen = ins[valid_idx];
            ensure(
                vlen.dtype == DType::I64 && vlen.numel().ok() == Some(1),
                || "delta_net valid_rows must be 1-element I64".to_owned(),
            )?;
            if *has_state_snap {
                let snap = ins[valid_idx + 1];
                ensure(
                    snap.dtype == DType::F32 && snap.shape == [s, hv, d, d],
                    || {
                        format!(
                            "delta_net state_snap must be F32 [{s}, {hv}, {d}, {d}], got {:?} {}",
                            snap.shape,
                            snap.dtype
                        )
                    },
                )?;
            }
            same(ins[2], outs[0], "delta_net output y vs v")?;
            shaped(
                outs[1],
                Some(&[b, hv, d, d]),
                DType::F32,
                "delta_net state_out",
            )
        }
        OpKind::GdnDecayGate {
            num_v_heads,
            a_log,
            dt_bias,
        } => {
            arity(ins, outs, 1, 1)?;
            ensure(
                outs[0].shape == ins[0].shape
                    && (outs[0].dtype == ins[0].dtype || outs[0].dtype == DType::F32),
                || {
                    format!(
                        "gdn_decay_gate output {:?} {} incompatible with input {:?} {}",
                        outs[0].shape, outs[0].dtype, ins[0].shape, ins[0].dtype
                    )
                },
            )?;
            ensure(ins[0].shape.last().copied() == Some(*num_v_heads), || {
                format!(
                    "gdn_decay_gate last dim {:?} != num_v_heads={num_v_heads}",
                    ins[0].shape
                )
            })?;
            ensure(
                a_log.encoding.is_dense() && dt_bias.encoding.is_dense(),
                || "gdn_decay_gate weights must be dense float".to_owned(),
            )?;
            ensure(
                a_log.bytes
                    == (*num_v_heads as u64) * a_log.encoding.device_bytes(&[1]).unwrap_or(0)
                    && dt_bias.bytes
                        == (*num_v_heads as u64) * dt_bias.encoding.device_bytes(&[1]).unwrap_or(0),
                || {
                    format!(
                        "gdn_decay_gate weight byte lengths do not match num_v_heads={num_v_heads}"
                    )
                },
            )
        }
        OpKind::PleGateValue => {
            arity(ins, outs, 3, 1)?;
            same(ins[0], ins[1], "ple_gate_value query vs key")?;
            same(ins[0], outs[0], "ple_gate_value output vs key")?;
            let [t, hc, d] = dims::<3>(ins[0], "ple_gate_value key")?;
            let [vt, vd] = dims::<2>(ins[2], "ple_gate_value value")?;
            ensure(
                t > 0 && hc > 0 && d > 0 && vt == t && vd == d && ins[2].dtype == ins[0].dtype,
                || {
                    format!(
                        "ple_gate_value incompatible shapes key={:?} value={:?}",
                        ins[0].shape, ins[2].shape
                    )
                },
            )?;
            ensure(has_workspace, || {
                "ple_gate_value requires prepared workspace".to_owned()
            })
        }
        OpKind::GatedStreamSum { .. } => {
            arity(ins, outs, 2, 1)?;
            let [t, s, d] = dims::<3>(ins[0], "gated_stream_sum input")?;
            if ins[1].shape.len() == 2 {
                ensure(four_streams(ins[0]), || format!("one gate a stream needs 4 streams in BF16, got {:?} {}", ins[0].shape, ins[0].dtype))?;
                shaped(ins[1], Some(&[t, s]), DType::F32, "gated_stream_sum gate")?;
            } else {
                same(ins[0], ins[1], "gated_stream_sum gate")?;
            }
            ensure(t > 0 && s > 0 && d > 0, || {
                format!("gated_stream_sum input is empty: {:?}", ins[0].shape)
            })?;
            shaped(
                outs[0],
                Some(&[t, d]),
                ins[0].dtype,
                "gated_stream_sum output",
            )
        }
        OpKind::GatedStreamAdd { mix_iterations, .. } => {
            arity(ins, outs, if mix_iterations.is_some() { 4 } else { 3 }, 1)?;
            same(ins[0], outs[0], "gated_stream_add output")?;
            let [t, s, d] = dims::<3>(ins[0], "gated_stream_add input")?;
            ensure(t > 0 && s > 0 && d > 0, || {
                format!("gated_stream_add input is empty: {:?}", ins[0].shape)
            })?;
            shaped(
                ins[1],
                Some(&[t, d]),
                ins[0].dtype,
                "gated_stream_add addend",
            )?;
            if mix_iterations.is_none() {
                return shaped(ins[2], Some(&[t, s]), ins[0].dtype, "gated_stream_add gate");
            }
            ensure(four_streams(ins[0]) && has_workspace, || format!("mixing needs 4 streams in BF16 and room for the matrices, got {:?} {}", ins[0].shape, ins[0].dtype))?;
            shaped(ins[2], Some(&[t, s]), DType::F32, "gated_stream_add gate")?;
            shaped(ins[3], Some(&[t, s, s]), DType::F32, "gated_stream_add matrices")
        }
        OpKind::QsaIndexBlocks {
            n_idx_heads,
            idx_dim,
            kpool,
            top_k_blocks,
            k_norm_weight,
            has_cache,
            in_place_cache,
            has_scatter_pos,
            ..
        } => {
            let expected_ins = if *has_cache {
                7 + usize::from(*has_scatter_pos)
            } else {
                4
            };
            let expected_outs = if *has_cache && !*in_place_cache { 3 } else { 1 };
            arity(ins, outs, expected_ins, expected_outs)?;
            let iq = ins[0];
            let seq_q = if iq.shape.len() == 4 && iq.shape[0] == 1 {
                ensure(iq.shape[2] == *n_idx_heads && iq.shape[3] == *idx_dim, || {
                    format!("qsa_index_blocks idx_q {:?} mismatch", iq.shape)
                })?;
                iq.shape[1]
            } else if iq.shape.len() == 3 {
                ensure(iq.shape[1] == *n_idx_heads && iq.shape[2] == *idx_dim, || {
                    format!("qsa_index_blocks idx_q {:?} mismatch", iq.shape)
                })?;
                iq.shape[0]
            } else {
                return Err(format!("qsa_index_blocks idx_q must be 3D or 4D, got {:?}", iq.shape));
            };
            ensure(
                seq_q > 0 && *n_idx_heads > 0 && *idx_dim > 0 && *kpool > 0 && *top_k_blocks > 0,
                || "qsa_index_blocks dimensions must be > 0".to_owned(),
            )?;
            let ik = ins[1];
            ensure(
                ik.shape == [seq_q, *idx_dim] && ik.dtype == iq.dtype,
                || format!("qsa_index_blocks idx_k_raw {:?} mismatch", ik.shape),
            )?;
            let pos = ins[2];
            ensure(
                pos.dtype == DType::I32
                    && (pos.shape == [seq_q] || pos.shape == [4, seq_q]),
                || format!("qsa_index_blocks pos_ids {:?} invalid", pos.shape),
            )?;
            let expected_out_shape = [seq_q, *top_k_blocks + 2];
            if *has_cache {
                ensure(
                    ins[3].dtype == DType::I64
                        && ins[3].numel().ok() == Some(1)
                        && ins[4].dtype == DType::I64
                        && ins[4].numel().ok() == Some(1),
                    || "qsa_index_blocks prefix_len/valid_q_len must be scalar I64".to_owned(),
                )?;
                let kc = ins[5];
                let pk = ins[6];
                ensure(
                    kc.dtype == DType::F32
                        && pk.dtype == DType::F32
                        && kc.shape.len() == 2
                        && pk.shape.len() == 2
                        && kc.shape[1] == *idx_dim
                        && pk.shape[1] == *idx_dim
                        && kc.shape[0] >= *kpool
                        && pk.shape[0] == kc.shape[0] / *kpool,
                    || {
                        format!(
                            "qsa_index_blocks caches invalid: key_cache={:?} pooled={:?}",
                            kc.shape, pk.shape
                        )
                    },
                )?;
                if *has_scatter_pos {
                    let sp = ins[7];
                    ensure(
                        sp.dtype == DType::I32 && sp.numel().ok() == Some(seq_q),
                        || format!("qsa_index_blocks scatter_pos must be {seq_q}-element I32"),
                    )?;
                }
                ensure(
                    outs[0].shape == expected_out_shape && outs[0].dtype == DType::I32,
                    || {
                        format!(
                            "qsa_index_blocks output {:?} {} invalid (expected {:?} I32)",
                            outs[0].shape, outs[0].dtype, expected_out_shape
                        )
                    },
                )?;
                if !*in_place_cache {
                    same(kc, outs[1], "qsa_index_blocks key_cache_out")?;
                    same(pk, outs[2], "qsa_index_blocks pooled_keys_out")?;
                }
            } else {
                ensure(
                    ins[3].dtype == DType::I64 && ins[3].numel().ok() == Some(1),
                    || "qsa_index_blocks valid_q_len must be scalar I64".to_owned(),
                )?;
                ensure(
                    outs[0].shape == expected_out_shape && outs[0].dtype == DType::I32,
                    || {
                        format!(
                            "qsa_index_blocks stateless output {:?} {} invalid (expected {:?} I32)",
                            outs[0].shape, outs[0].dtype, expected_out_shape
                        )
                    },
                )?;
            }
            check_weight_any_dense(k_norm_weight, *idx_dim)?;
            ensure(has_workspace, || {
                "qsa_index_blocks requires prepared workspace".to_owned()
            })
        }
        // Slice and concat bounds are refused at record time by `Net`; markers and transfers
        // touch no operands.
        OpKind::Slice { .. }
        | OpKind::Concat { .. }
        | OpKind::WeightH2D { .. }
        | OpKind::BlockEnter(_)
        | OpKind::BlockExit(_) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::{AuthorResult, BiasMode, MemoryWeightResolver, Net, Value};
    use crate::exec::graph::CanonicalF32;
    use crate::exec::kernels::{ExecTarget, PlanError};
    use crate::exec::planner::{HardwareBudget, PlanLadder, compile_plan_ladder_prepared};

    fn ladder_on(graph: &OpGraph, target: ExecTarget) -> Result<PlanLadder, PlanError> {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            steps: 1,
        };
        // The real workspace queries need a GPU; any resolved size exercises binding.
        compile_plan_ladder_prepared(graph, target, &budget, |_, _| Ok(1 << 20))
    }

    fn plan_on_sm120(graph: &OpGraph) -> Result<CompiledPlan, PlanError> {
        let ladder = ladder_on(graph, ExecTarget::Sm120)?;
        Ok(ladder.primary().expect("tier 0").clone())
    }

    fn bind_on_sm120(graph: &OpGraph) -> Result<(), ExecError> {
        bind_cuda_plan(graph, &plan_on_sm120(graph).expect("plans on sm_120"))
    }

    /// Refused at kernel selection: no `KERNEL_TABLE` row runs it.
    fn plan_refusal(graph: &OpGraph) -> String {
        match plan_on_sm120(graph) {
            Err(PlanError::KernelSelectionRefused { detail, .. }) => detail,
            other => panic!("expected KernelSelectionRefused, got {other:?}"),
        }
    }

    fn refusal(graph: &OpGraph) -> String {
        match bind_on_sm120(graph) {
            Err(ExecError::KernelRefused { detail, .. }) => detail,
            other => panic!("expected a KernelRefused, got {other:?}"),
        }
    }

    /// Refused before Ready: at kernel selection or at bind.
    fn refused(graph: &OpGraph) -> String {
        match plan_on_sm120(graph) {
            Err(PlanError::KernelSelectionRefused { detail, .. }) => detail,
            Ok(plan) => match bind_cuda_plan(graph, &plan) {
                Err(ExecError::KernelRefused { detail, .. }) => detail,
                other => panic!("expected a refusal, got {other:?}"),
            },
            Err(other) => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn bf16(shape: &[usize]) -> TensorDesc {
        TensorDesc::contiguous(shape.to_vec(), DType::Bf16)
    }

    fn f32_desc(shape: &[usize]) -> TensorDesc {
        TensorDesc::contiguous(shape.to_vec(), DType::F32)
    }

    fn attention<'p>(net: &Net<'p>, ins: &[Value<'p>], kv_heads: usize) -> AuthorResult<Value<'p>> {
        let params = AttentionParams {
            heads: 2,
            kv_heads,
            head_dim: 4,
            mask: AttentionMask::Dense,
            scale: None,
        };
        net.attention(ins[0], ins[1], ins[2], params)
    }

    /// 64 query heads over 8 key heads in 8 bits, with a score of its own for one key of each head, as MAGI-2 has it.
    #[test]
    fn eight_bit_attention_takes_a_bias_for_each_key_and_fewer_key_heads() {
        use crate::exec::graph::{AttnBiasKind, AttnExtraMeta, OperandQuantMask, PrecisionReq};
        let kernel_for = |mask: AttentionMask, bias: TensorDesc| {
            let mut b = crate::exec::GraphBuilder::new();
            let (q, kv) = (bf16(&[1, 300, 64, 128]), bf16(&[1, 301, 8, 128]));
            let inputs = vec![b.input("q", q.clone()), b.input("k", kv.clone()), b.input("v", kv), b.input("bias", bias)];
            let params = AttentionParams { heads: 64, kv_heads: 8, head_dim: 128, mask, scale: None };
            let extra = AttnExtraMeta { q_segments: vec![], k_segments: vec![], key_len_input: None, bias_input: Some((3, AttnBiasKind::Key)) };
            let precision = PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8).with_sparsity(mask.required_sparsity().mask());
            let out = b.push_op("attn", OpKind::MaskedAttention { params, extra }, inputs, vec![("out".into(), q)], precision, &[], &[]);
            b.mark_output(out[0]);
            let graph = b.finish().unwrap();
            let plan = plan_on_sm120(&graph).unwrap();
            let choice = &plan.arena.kernel_choices[0];
            assert!(choice.capture_safe);
            (choice.kernel_id.clone(), bind_cuda_plan(&graph, &plan).map(|_| ()))
        };
        let kernel = |bias| kernel_for(AttentionMask::Dense, bias);
        // The sparse kernel takes the same, and single keys in 64s up to 256.
        let sparse = |extra_tokens, exact_at_end, sink_tokens, sink_q_tokens| {
            let mask = AttentionMask::SolBlockSparse { block_size: 64, sink_tokens, sink_q_tokens, tau: CanonicalF32::new(1.0), extra_tokens, exact_at_end };
            let (id, bound) = kernel_for(mask, f32_desc(&[1, 64, 1, 301]));
            assert_eq!(id, "cuda_backend::int8_block_sparse_attention_key_bias");
            bound.is_ok()
        };
        for (extra_tokens, fits) in [(0, true), (64, true), (256, true), (100, false), (320, false)] {
            assert_eq!(sparse(extra_tokens, false, 128, None), fits, "{extra_tokens} single keys");
        }
        // 300 queries over 301 keys with the exact ones at the end: one key may be left over, no query, and there can't be more than all.
        for (keys, queries, fits) in [(41, Some(40), true), (40, Some(40), true), (40, None, true), (42, Some(40), false), (39, Some(40), false), (302, Some(301), false)] {
            assert_eq!(sparse(0, true, keys, queries), fits, "{keys} exact keys, {queries:?} exact queries at the end");
        }
        for shape in [vec![301], vec![1, 64, 1, 301], vec![1, 1, 301]] {
            let (id, bound) = kernel(f32_desc(&shape));
            assert_eq!(id, "cuda_backend::int8_attention_key_bias");
            bound.unwrap();
        }
        // Eight biases for 64 heads, a bias for another number of keys, one for each query too, and one in 16 bits.
        for bias in [f32_desc(&[1, 8, 1, 301]), f32_desc(&[300]), f32_desc(&[1, 64, 300, 301]), bf16(&[301])] {
            assert!(kernel(bias).1.is_err());
        }
        assert_eq!(key_bias_strides(&[1, 64, 1, 301], 2, 64, 301), Some((0, 301)));
        assert_eq!(key_bias_strides(&[2, 64, 301], 2, 64, 301), Some((64 * 301, 301)));
    }

    /// #5290 MF1/MF2: each of these plans on sm_120, and each used to launch a kernel that read
    /// or wrote outside its tensors or ran a BF16 kernel on other data.
    #[test]
    fn bind_refuses_cases_the_cuda_kernels_would_run_wrong() {
        let mut r = MemoryWeightResolver::new();
        r.insert_bf16("model", "conv.weight", vec![4, 4, 3, 3])
            .unwrap();
        r.insert_bf16("model", "g.weight", vec![4, 2, 3, 3])
            .unwrap();
        r.insert_shaped("model", "q4.weight", vec![16, 32], WeightEncoding::NvFp4)
            .unwrap();

        let nhwc = TensorDesc::new(vec![1, 8, 8, 4], DType::Bf16, Layout::Nhwc);
        let g = Net::record(&[("x", nhwc)], &r, |net, x| {
            net.conv2d("conv", x[0], 4, [3, 3], [1, 1], [1, 1])
        })
        .unwrap();
        assert!(plan_refusal(&g).contains("Nhwc"));

        let g = Net::record(&[("x", bf16(&[1, 4, 8, 8]))], &r, |net, x| {
            net.conv2d_grouped("g", x[0], 4, [3, 3], [1, 1], [1, 1], 2, BiasMode::None)
        })
        .unwrap();
        assert!(refusal(&g).contains("grouped"));

        // Net rejects implicit broadcasting. A lower-level graph must also
        // be refused independently at the CUDA binder.
        let shape = bf16(&[1, 4, 8]);
        let row = bf16(&[8]);
        assert!(Net::record(&[("a", shape.clone()), ("b", row.clone())], &r, |net, x| {
            net.add(x[0], x[1])
        }).is_err());
        let mut builder = crate::exec::GraphBuilder::new();
        let a = builder.input("a", shape.clone());
        let b = builder.input("b", row);
        let y = builder.push_op(
            "add",
            OpKind::Elementwise(crate::exec::ElementwiseOp::Add),
            vec![a, b],
            vec![("y".into(), shape)],
            crate::exec::PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        builder.mark_output(y[0]);
        let g = builder.finish().unwrap();
        assert!(refusal(&g).contains("broadcast"));

        // No NVFP4 kernel before Blackwell: refused at planning, before Ready.
        let g = Net::record(&[("x", bf16(&[2, 32]))], &r, |net, x| {
            net.linear("q4", x[0], 16)
        })
        .unwrap();
        assert!(matches!(
            ladder_on(&g, ExecTarget::Sm89),
            Err(PlanError::KernelSelectionRefused {
                encoding: Some(WeightEncoding::NvFp4),
                ..
            })
        ));

        let qkv = |v: TensorDesc| {
            [
                ("q", bf16(&[1, 4, 2, 4])),
                ("k", bf16(&[1, 4, 2, 4])),
                ("v", v),
            ]
        };
        let g = Net::record(&qkv(bf16(&[1, 4, 2, 8])), &r, |net, x| attention(net, x, 2)).unwrap();
        assert!(refusal(&g).contains("v vs k"));

        // Native GQA (`heads % kv_heads == 0`) now routes to cuDNN SDPA and binds cleanly;
        // non-divisible GQA (`heads=3, kv_heads=2`) is refused loudly.
        let valid_gqa = [
            ("q", bf16(&[1, 4, 2, 128])),
            ("k", bf16(&[1, 4, 1, 128])),
            ("v", bf16(&[1, 4, 1, 128])),
        ];
        let g = Net::record(&valid_gqa, &r, |net, x| {
            net.attention(
                x[0],
                x[1],
                x[2],
                AttentionParams {
                    heads: 2,
                    kv_heads: 1,
                    head_dim: 128,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )
        })
        .unwrap();
        let gqa_plan = plan_on_sm120(&g).unwrap();
        assert_eq!(
            gqa_plan.arena.kernel_choices[0].kernel_id,
            "cudnn_sdpa_bf16"
        );
        bind_cuda_plan(&g, &gqa_plan).expect("valid native GQA binds to cudnn_sdpa_bf16");

        let bad_gqa = [
            ("q", bf16(&[1, 4, 3, 4])),
            ("k", bf16(&[1, 4, 2, 4])),
            ("v", bf16(&[1, 4, 2, 4])),
        ];
        let g = Net::record(&bad_gqa, &r, |net, x| {
            net.attention(
                x[0],
                x[1],
                x[2],
                AttentionParams {
                    heads: 3,
                    kv_heads: 2,
                    head_dim: 4,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )
        })
        .unwrap();
        assert!(refusal(&g).contains("GQA"));

        // Single-head large head_dim SDPA (Hunyuan VAE d=1024) casts probabilities to BF16:
        // default strict F32-accumulation exact_dense() honestly refuses it at kernel selection,
        // explicitly permitting BF16 accumulation binds cleanly on GPU, while multi-head d=1024
        // is refused before launch (`review-5400-delta` §2 #8).
        let allow_bf16_prob = crate::exec::graph::PrecisionReq::exact_dense().with_accumulation(
            crate::exec::graph::AccumulationMask::F32
                .union(crate::exec::graph::AccumulationMask::BF16),
        );
        let vae_sdpa = [
            ("q", bf16(&[1, 16, 1, 1024])),
            ("k", bf16(&[1, 16, 1, 1024])),
            ("v", bf16(&[1, 16, 1, 1024])),
        ];
        let g_exact = Net::record(&vae_sdpa, &r, |net, x| {
            net.attention(
                x[0],
                x[1],
                x[2],
                AttentionParams {
                    heads: 1,
                    kv_heads: 1,
                    head_dim: 1024,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )
        })
        .unwrap();
        assert!(plan_refusal(&g_exact).contains("accumulation=Bf16"));
        let g = Net::record(&vae_sdpa, &r, |net, x| {
            net.with_precision(allow_bf16_prob).attention(
                x[0],
                x[1],
                x[2],
                AttentionParams {
                    heads: 1,
                    kv_heads: 1,
                    head_dim: 1024,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )
        })
        .unwrap();
        bind_on_sm120(&g).expect("single-head d=1024 VAE SDPA binds cleanly");

        let mh_1024 = [
            ("q", bf16(&[1, 16, 4, 1024])),
            ("k", bf16(&[1, 16, 4, 1024])),
            ("v", bf16(&[1, 16, 4, 1024])),
        ];
        let g = Net::record(&mh_1024, &r, |net, x| {
            net.with_precision(allow_bf16_prob).attention(
                x[0],
                x[1],
                x[2],
                AttentionParams {
                    heads: 4,
                    kv_heads: 4,
                    head_dim: 1024,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )
        })
        .unwrap();
        assert!(refusal(&g).contains("head_dim"));

        let f32 = TensorDesc::contiguous(vec![1, 4, 2, 4], DType::F32);
        let g = Net::record(
            &[("q", f32.clone()), ("k", f32.clone()), ("v", f32)],
            &r,
            |net, x| attention(net, x, 2),
        )
        .unwrap();
        assert!(plan_refusal(&g).contains("F32"));
    }

    /// Positive control: a BF16 DiT block (norm, projections, QK-norm + RoPE, attention, SwiGLU,
    /// residuals) binds cleanly, so the refusals above are not blanket refusals.
    #[test]
    fn bind_accepts_a_bf16_dit_block_on_sm120() {
        let (seq, heads, hd) = (4, 2, 4);
        let dim = heads * hd;
        let mut r = MemoryWeightResolver::new();
        for (key, shape) in [
            ("norm.weight", vec![dim]),
            ("to_q.weight", vec![dim, dim]),
            ("to_k.weight", vec![dim, dim]),
            ("to_v.weight", vec![dim, dim]),
            ("norm_q.weight", vec![hd]),
            ("norm_k.weight", vec![hd]),
            ("to_out.weight", vec![dim, dim]),
            ("gate.weight", vec![2 * dim, dim]),
            ("up.weight", vec![2 * dim, dim]),
            ("down.weight", vec![dim, 2 * dim]),
        ] {
            r.insert_bf16("model", key, shape).unwrap();
        }
        let table = TensorDesc::contiguous(vec![seq, hd / 2], DType::F32);
        let inputs = [
            ("x", bf16(&[1, seq, dim])),
            ("cos", table.clone()),
            ("sin", table),
        ];
        let g = Net::record(&inputs, &r, |net, x| {
            let h = net.rms_norm_weighted("norm", x[0], 1e-6)?;
            let split = |name: &str| net.reshape(net.linear(name, h, dim)?, [1, seq, heads, hd]);
            let (q, k) = net.qk_norm_rope(split("to_q")?, split("to_k")?, x[1], x[2], 1e-6)?;
            let o = attention(net, &[q, k, split("to_v")?], heads)?;
            let o = net.add(
                x[0],
                net.linear("to_out", net.reshape(o, [1, seq, dim])?, dim)?,
            )?;
            let act = net.silu_mul(
                net.linear("gate", o, 2 * dim)?,
                net.linear("up", o, 2 * dim)?,
            )?;
            net.add(o, net.linear("down", act, dim)?)
        })
        .unwrap();
        bind_on_sm120(&g).expect("a BF16 DiT block must bind on sm_120");
    }

    /// #5306: each graph records and, admitted unchecked, would make a vision kernel read or
    /// write outside its tensors. The real BiRefNet graph must still bind.
    #[test]
    fn bind_refuses_vision_operands_the_kernels_would_overrun() {
        let mut r = MemoryWeightResolver::new();
        for leaf in ["weight", "bias", "running_mean", "running_var"] {
            r.insert_bf16("model", format!("bn.{leaf}"), vec![4])
                .unwrap();
        }
        r.insert_bf16("model", "table", vec![225, 2]).unwrap();
        r.insert_bf16("model", "dcn.weight", vec![4, 4, 3, 3])
            .unwrap();

        // The batched matmul hard-codes 4-byte strides; `Net` refuses BF16 when recording (#5339).
        let pair = [("a", bf16(&[1, 2, 8, 16])), ("b", bf16(&[1, 2, 8, 16]))];
        assert!(Net::record(&pair, &r, |net, x| net.bmm_nt(x[0], x[1])).is_err());

        // BatchNorm parameters are read as F32 `[C]`.
        let g = Net::record(&[("x", bf16(&[1, 4, 8, 8]))], &r, |net, x| {
            net.batch_norm_2d("bn", x[0], 1e-5, false)
        })
        .unwrap();
        refused(&g);

        // A BF16 weight read as F32 is converted, not copied at twice its size.
        let g = Net::record(&[("x", f32_desc(&[225, 2]))], &r, |net, x| {
            net.add(x[0], net.weight_tensor("table", &[225, 2], DType::F32)?)
        })
        .unwrap();
        bind_on_sm120(&g).unwrap();

        // 2 x 4 windows of 8x8 on a 16x16 grid, but the input holds 4 windows.
        let g = Net::record(&[("x", bf16(&[4, 64, 8]))], &r, |net, x| {
            net.window_unpartition_unshift(x[0], 2, 16, 16, 16, 16, 8, 8, 0, 0)
        })
        .unwrap();
        assert!(refused(&g).contains("window_unpartition input"));

        // The bias table is indexed as F32 `[(2 h_sp - 1)(2 w_sp - 1), heads]`.
        let ins = [("qkv", bf16(&[4, 64, 24])), ("rpb", f32_desc(&[10, 2]))];
        let g = Net::record(&ins, &r, |net, x| {
            net.window_attention(x[0], Some(x[1]), 2, 8, 8, 16, 16, 0, 0, 0.0)
        })
        .unwrap();
        assert!(refused(&g).contains("bias table"));

        // 9 offset channels hold no whole 2 x 3 x 3 offset group.
        let ins = [("x", bf16(&[1, 4, 8, 8])), ("off", bf16(&[1, 9, 8, 8]))];
        let g = Net::record(&ins, &r, |net, x| {
            let (k, one) = ([3, 3], [1, 1]);
            net.deform_conv2d(
                "dcn",
                x[0],
                x[1],
                None,
                4,
                k,
                one,
                one,
                one,
                1,
                BiasMode::None,
            )
        })
        .unwrap();
        assert!(refused(&g).contains("offset"));
    }

    #[test]
    fn bind_accepts_compound_ops_encoding_dispatch_and_vision_binds() {
        let mut r = MemoryWeightResolver::new();
        r.insert_bf16("model", "bf16_proj.weight", vec![16, 256])
            .unwrap();
        r.insert(
            "model",
            "int8_proj.weight",
            int8_convrot_packed_bytes(16, 256).unwrap(),
            WeightEncoding::Int8,
        );
        r.insert_f32("model", "slope", vec![1, 4, 1, 1]).unwrap();
        for leaf in ["weight", "bias", "running_mean", "running_var"] {
            r.insert_f32("model", format!("bn.{leaf}"), vec![4])
                .unwrap();
        }
        r.insert_f32("model", "bad_bn.weight", vec![4]).unwrap();
        r.insert_bf16("model", "bad_bn.bias", vec![4]).unwrap();
        r.insert_f32("model", "bad_bn.running_mean", vec![4])
            .unwrap();
        r.insert_f32("model", "bad_bn.running_var", vec![4])
            .unwrap();
        r.insert_f32("model", "attn_scale", vec![2, 1, 1]).unwrap();

        // Compound F32 modulate + gate_residual + pad + upsample_nearest_2x + BF16/INT8 modulate_linear.
        let g = Net::record(
            &[
                ("x", bf16(&[2, 4, 256])),
                ("sh", bf16(&[2, 256])),
                ("sc", bf16(&[2, 256])),
                ("g", bf16(&[2, 256])),
                (
                    "img",
                    TensorDesc::new(vec![1, 4, 8, 8], DType::Bf16, Layout::Nchw),
                ),
            ],
            &r,
            |net, xs| {
                let m = net.modulate(xs[0], xs[1], xs[2], 1e-6, NormKind::RmsNorm)?;
                let g1 = net.gate_residual(xs[0], m, xs[3], GateMode::Tanh)?;
                let g2 = net.gate_residual(g1, m, xs[3], GateMode::Sigmoid)?;
                let p_bf16 = net.modulate_linear_with_norm(
                    g2,
                    xs[1],
                    xs[2],
                    "bf16_proj",
                    16,
                    1e-6,
                    NormKind::LayerNorm,
                )?;
                let p_int8 = net.modulate_linear_with_norm(
                    g2,
                    xs[1],
                    xs[2],
                    "int8_proj",
                    16,
                    1e-6,
                    NormKind::RmsNorm,
                )?;
                let _ = net.add(p_bf16, p_int8)?;
                let padded = net.pad(xs[4], &[(0, 0), (0, 0), (1, 1), (2, 2)])?;
                net.upsample_nearest_2x(padded)
            },
        )
        .unwrap();
        let plan = plan_on_sm120(&g).unwrap();
        let ids: Vec<&str> = plan
            .arena
            .kernel_choices
            .iter()
            .map(|c| c.kernel_id.as_str())
            .collect();
        assert!(ids.contains(&"cuda_backend::modulate"));
        assert!(ids.contains(&"cuda_backend::gate_residual"));
        assert!(ids.contains(&"cuda_backend::modulate_linear"));
        assert!(ids.contains(&"cuda_backend::modulate_linear_int8"));
        assert!(ids.contains(&"cuda_backend::pad"));
        assert!(ids.contains(&"cuda_backend::upsample_nearest_2x"));
        bind_cuda_plan(&g, &plan).expect("compound ops + INT8/BF16 modulate_linear bind cleanly");

        // INT8 modulate_linear with LayerNorm is refused at bind (rms_norm_adaln_quantize_int8 is RMSNorm-only).
        let bad_ln_int8 = Net::record(
            &[
                ("x", bf16(&[1, 4, 256])),
                ("sh", bf16(&[1, 256])),
                ("sc", bf16(&[1, 256])),
            ],
            &r,
            |net, xs| {
                net.modulate_linear_with_norm(
                    xs[0],
                    xs[1],
                    xs[2],
                    "int8_proj",
                    16,
                    1e-6,
                    NormKind::LayerNorm,
                )
            },
        )
        .unwrap();
        assert!(refusal(&bad_ln_int8).contains("RmsNorm"));

        // Vision & F32 attention ops bind cleanly when operands satisfy contracts.
        let f32_nchw = TensorDesc::new(vec![1, 4, 8, 8], DType::F32, Layout::Nchw);
        let f32_gate = TensorDesc::new(vec![1, 1, 8, 8], DType::F32, Layout::Nchw);
        let f32_q = TensorDesc::contiguous(vec![1, 2, 4, 8], DType::F32);
        let vis = Net::record(
            &[
                ("img", f32_nchw.clone()),
                ("gate", f32_gate),
                ("q", f32_q.clone()),
                ("k", f32_q),
            ],
            &r,
            |net, xs| {
                let _w = net.weight_tensor("slope", &[1, 4, 1, 1], DType::F32)?;
                let h = net.batch_norm_2d("bn", xs[0], 1e-5, false)?;
                let h = net.mul_spatial_gate(h, xs[1])?;
                let p = net.adaptive_avg_pool2d_1x1(h)?;
                let _n = net.l2_normalize_rows(net.reshape(p, [1, 4])?, 1e-6)?;
                let _up = net.interpolate_2d_bilinear(h, 16, 16, false)?;
                let scores = net.bmm_nt(xs[2], xs[3])?;
                net.scale_softmax_rows(scores, Some("attn_scale"))
            },
        )
        .unwrap();
        bind_on_sm120(&vis).expect("checked face-swap/vision/F32-attn ops bind cleanly");

        // BatchNorm2d with non-F32 bias is refused loudly at bind.
        let bad_bn = Net::record(&[("img", f32_nchw)], &r, |net, xs| {
            net.batch_norm_2d("bad_bn", xs[0], 1e-5, false)
        })
        .unwrap();
        assert!(refusal(&bad_bn).contains("bad_bn.bias"));
    }

    fn quant_resolver(enc: WeightEncoding, n: usize, k: usize) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new();
        r.insert_shaped("model", "w.weight", vec![n, k], enc)
            .unwrap();
        r
    }

    fn linear_graph(r: &MemoryWeightResolver, n: usize, k: usize) -> OpGraph {
        Net::record(&[("x", bf16(&[2, 8, k]))], r, |net, x| {
            net.linear("w", x[0], n)
        })
        .unwrap()
    }

    fn compute_kernel(plan: &CompiledPlan) -> &str {
        plan.schedule
            .iter()
            .find_map(|op| match op {
                ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.as_str()),
                _ => None,
            })
            .expect("a compute node")
    }

    /// Each quantized lane plans onto its own `kernels.toml` GEMM and binds with its packed
    /// weight. Before, planning refused every quantized linear on every GPU.
    #[test]
    fn quantized_linears_bind_on_their_own_kernel() {
        let (n, k) = (64, 256);
        for (enc, kernel) in [
            (WeightEncoding::Int8, "gemm_int8_mma"),
            (WeightEncoding::W4a8, "gemm_int8_mma"),
            (WeightEncoding::Fp8, "gemm_fp8_tma"),
            (WeightEncoding::NvFp4, "cublaslt_matmul_nvfp4"),
        ] {
            let g = linear_graph(&quant_resolver(enc, n, k), n, k);
            let plan = plan_on_sm120(&g).unwrap_or_else(|e| panic!("{enc} plans on sm_120: {e}"));
            assert_eq!(compute_kernel(&plan), kernel);
            bind_cuda_plan(&g, &plan).unwrap_or_else(|e| panic!("{enc} binds: {e}"));
        }
        // What cuBLASLt has no NVFP4 product for is refused beforehand.
        for (n, k) in [(12, 256), (16, 240)] {
            let odd = linear_graph(&quant_resolver(WeightEncoding::NvFp4, n, k), n, k);
            assert!(bind_on_sm120(&odd).unwrap_err().to_string().contains("multiple of"), "[{n}, {k}]");
        }
        // sm_103 has no INT8 tensor cores: refused at planning, before Ready.
        let int8 = linear_graph(&quant_resolver(WeightEncoding::Int8, n, k), n, k);
        assert!(matches!(
            ladder_on(&int8, ExecTarget::Sm103),
            Err(PlanError::KernelSelectionRefused { .. })
        ));
        // sm_89 (Ada RTX 4090) plans FP8 onto `cublaslt_matmul_fp8` and binds cleanly;
        // sm_86 (Ampere, no FP8 tensor cores) refuses pre-Ready.
        let fp8 = linear_graph(&quant_resolver(WeightEncoding::Fp8, n, k), n, k);
        let sm89_plan = ladder_on(&fp8, ExecTarget::Sm89)
            .expect("fp8 plans on sm_89")
            .primary()
            .expect("tier 0")
            .clone();
        assert_eq!(compute_kernel(&sm89_plan), "cublaslt_matmul_fp8");
        bind_cuda_plan(&fp8, &sm89_plan).expect("fp8 binds on sm_89");
        assert!(matches!(
            ladder_on(&fp8, ExecTarget::Sm86),
            Err(PlanError::KernelSelectionRefused { .. })
        ));
    }

    /// #5310 MF1 + #5365 Must-Fix #2: mislabelled quantized weights, `k = 0`, `n = 0`, and
    /// `n % 8 != 0` for INT8/FP8 CUTLASS GEMMs are refused at bind before Ready.
    #[test]
    fn bind_refuses_a_mislabelled_quantized_weight() {
        let (n, k) = (64, 256);
        let mut decoded = MemoryWeightResolver::new();
        decoded.insert(
            "model",
            "w.weight",
            (n * k * 2) as u64,
            WeightEncoding::Int8,
        );
        let detail = refusal(&linear_graph(&decoded, n, k));
        assert!(detail.contains("needs Some(16640) B"), "{detail}");

        let int8_plan = plan_on_sm120(&linear_graph(
            &quant_resolver(WeightEncoding::Int8, n, k),
            n,
            k,
        ))
        .expect("int8 plans on sm_120");
        let bf16_graph = linear_graph(&quant_resolver(WeightEncoding::Bf16, n, k), n, k);
        match bind_cuda_plan(&bf16_graph, &int8_plan) {
            Err(ExecError::KernelRefused { detail, .. }) => {
                assert!(detail.contains("gemm_int8_mma reads int8"), "{detail}")
            }
            other => panic!("expected KernelRefused, got {other:?}"),
        }

        // The int8 activation is rotated in 256-wide blocks.
        let detail = refusal(&linear_graph(
            &quant_resolver(WeightEncoding::Int8, n, 128),
            n,
            128,
        ));
        assert!(detail.contains("multiple of 256"), "{detail}");

        // #5365 Must-Fix #2: k == 0 must be refused before Ready (prevents host SIGFPE in
        // `quantize_activations.cu`), and n % 8 != 0 must be refused for INT8 & FP8 GEMMs.
        for enc in [
            WeightEncoding::Int8,
            WeightEncoding::Fp8,
            WeightEncoding::NvFp4,
        ] {
            let zero_k = refusal(&linear_graph(&quant_resolver(enc, 64, 0), 64, 0));
            assert!(zero_k.contains("non-zero"), "{enc} k=0: {zero_k}");
            let zero_n = refusal(&linear_graph(&quant_resolver(enc, 0, 256), 0, 256));
            assert!(zero_n.contains("non-zero"), "{enc} n=0: {zero_n}");
        }
        for enc in [WeightEncoding::Int8, WeightEncoding::Fp8] {
            let bad_n = refusal(&linear_graph(&quant_resolver(enc, 12, 256), 12, 256));
            assert!(bad_n.contains("multiple of 8"), "{enc} n=12: {bad_n}");
        }
    }

    /// The planner streams a quantized weight at its packed size, scales included; it used to
    /// count `n * k` bytes for int8.
    #[test]
    fn planner_streams_quantized_weights_at_their_packed_size() {
        let (n, k) = (256, 256);
        let packed: u64 = 256 * 256 + 256 * 4;
        assert_eq!(WeightEncoding::Int8.device_bytes(&[n, k]), Some(packed));
        let mut r = MemoryWeightResolver::new();
        for i in 0..3 {
            r.insert_shaped(
                "model",
                format!("blocks.{i}.lin.weight"),
                vec![n, k],
                WeightEncoding::Int8,
            )
            .unwrap();
        }
        let g = Net::record(&[("x", bf16(&[8, k]))], &r, |net, x| {
            let mut h = x[0];
            for i in 0..3 {
                h = net.block(i, "blocks", |b| b.linear("lin", h, n))?;
            }
            Ok(h)
        })
        .unwrap();
        assert_eq!(g.blocks.len(), 3);
        assert!(g.blocks.iter().all(|b| b.weight_bytes == packed));
        let ladder = ladder_on(&g, ExecTarget::Sm120).expect("plans on sm_120");
        let streamed = ladder
            .plans()
            .unwrap()
            .into_iter()
            .find(|p| p.bytes_moved_per_step > 0)
            .expect("a streaming tier");
        assert_eq!(streamed.bytes_moved_per_step, 3 * packed);
        for op in &streamed.schedule {
            if let ScheduleOp::WeightH2D { bytes, .. } = op {
                assert_eq!(*bytes, packed);
            }
        }
    }

    #[test]
    fn single_head_sdpa_tiled_selects_honest_kernel_row_not_cudnn() {
        use crate::exec::graph::{Accumulation, AccumulationMask, GraphBuilder, PrecisionReq};
        let params = AttentionParams {
            heads: 1,
            kv_heads: 1,
            head_dim: 512,
            mask: AttentionMask::Dense,
            scale: None,
        };

        // Strict F32-accumulation exact_dense() MUST refuse half-probability single-head SDPA.
        let mut b_exact = GraphBuilder::new();
        let qe = b_exact.input("q", bf16(&[1, 16, 1, 512]));
        let ke = b_exact.input("k", bf16(&[1, 16, 1, 512]));
        let ve = b_exact.input("v", bf16(&[1, 16, 1, 512]));
        let oe = b_exact.attention(
            "single_head_512_exact",
            qe,
            ke,
            ve,
            params.clone(),
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        b_exact.mark_output(oe);
        let g_exact = b_exact.finish().unwrap();
        assert!(
            plan_on_sm120(&g_exact).is_err(),
            "exact_dense() must refuse single_head_sdpa_tiled_bf16 when probabilities cast to BF16"
        );

        // Allowing BF16 accumulation explicitly selects the honest row and binds cleanly.
        let mut b = GraphBuilder::new();
        let q = b.input("q", bf16(&[1, 16, 1, 512]));
        let k = b.input("k", bf16(&[1, 16, 1, 512]));
        let v = b.input("v", bf16(&[1, 16, 1, 512]));
        let out = b.attention(
            "single_head_512",
            q,
            k,
            v,
            params,
            PrecisionReq::exact_dense()
                .with_accumulation(AccumulationMask::F32.union(AccumulationMask::BF16)),
            &[],
            &[],
        );
        b.mark_output(out);
        let g = b.finish().unwrap();
        let plan = plan_on_sm120(&g).expect("single-head D=512 plans on sm_120");
        assert_eq!(
            plan.arena.kernel_choices[0].kernel_id,
            "cuda_backend::single_head_sdpa_tiled_bf16"
        );
        assert_eq!(
            plan.arena.kernel_choices[0].effects.accumulation,
            Accumulation::Bf16
        );
        bind_cuda_plan(&g, &plan).expect("single_head_sdpa_tiled binds cleanly");
    }

    #[test]
    fn ulysses_bind_refuses_gqa_f32_and_per_tensor_scale_on_partitioned_values() {
        use crate::exec::graph::{GraphBuilder, PrecisionReq, WeightRef};
        // 1. GQA (`kv_heads != heads`) on distributed Ulysses refused at bind time before Ready.
        let rank2 = UlyssesRankConfig::new(0, 2).unwrap();
        let mut b = GraphBuilder::new();
        b.set_ulysses_rank(rank2);
        let q = b.input("q", bf16(&[1, 4, 4, 64]));
        let k = b.input("k", bf16(&[1, 4, 2, 64]));
        let v = b.input("v", bf16(&[1, 4, 2, 64]));
        let params = AttentionParams {
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            mask: AttentionMask::Dense,
            scale: None,
        };
        let out = b.attention_sequence_parallel(
            "sp_gqa",
            q,
            k,
            v,
            params,
            PrecisionReq::exact_dense(),
            &[],
            &[],
        );
        b.mark_output(out);
        let g = b.finish().unwrap();
        let plan = plan_on_sm120(&g).expect("GQA SP graph compiles before bind");
        let err = bind_cuda_plan_with_ulysses(&g, &plan, rank2)
            .expect_err("bind must refuse GQA under Ulysses before Ready");
        assert!(
            matches!(err, ExecError::KernelRefused { ref detail, .. } if detail.contains("does not support GQA")),
            "got {err:?}"
        );

        // 2. Per-tensor activation scale kernel (`cublaslt_matmul_nvfp4`) refused on sequence-partitioned tensor (`A14`).
        let mut b2 = GraphBuilder::new();
        b2.set_ulysses_rank(rank2);
        let x = b2.input("x", bf16(&[4, 256]));
        let w_bytes = WeightEncoding::NvFp4.device_bytes(&[256, 256]).unwrap();
        let w = WeightRef::new("model", "proj.weight", w_bytes, WeightEncoding::NvFp4);
        let y = b2.linear(
            "part_nvfp4",
            x,
            256,
            256,
            w,
            None,
            PrecisionReq::for_weight_encoding(WeightEncoding::NvFp4),
        );
        let nid = b2.last_node_id().unwrap();
        b2.set_node_sequence_partitioned(nid, true);
        b2.mark_output(y);
        let g2 = b2.finish().unwrap();
        let plan2 = plan_on_sm120(&g2).expect("NVFP4 linear plans on sm_120");
        let err2 = bind_cuda_plan_with_ulysses(&g2, &plan2, rank2)
            .expect_err("bind must refuse per-tensor scale kernel on sequence-partitioned value");
        assert!(
            matches!(err2, ExecError::KernelRefused { ref detail, .. } if detail.contains("per-tensor activation scaling")),
            "got {err2:?}"
        );
    }

    #[test]
    fn compound_ops_accept_f32_params_and_refuse_cyclic_row_broadcast() {
        use crate::exec::graph::{CanonicalF32, GraphBuilder, NormKind, PrecisionReq};
        // 1. Accept F32 shift & scale alongside BF16 x on Modulate, and F32 gate on GateResidual.
        let mut b = GraphBuilder::new();
        let x = b.input("x", bf16(&[2, 4, 8]));
        let shift = b.input("shift", f32_desc(&[2, 1, 8]));
        let scale = b.input("scale", f32_desc(&[2, 1, 8]));
        let gate = b.input("gate", f32_desc(&[2, 1, 8]));
        let m = b.push_op(
            "mod_f32",
            OpKind::Modulate {
                eps: CanonicalF32::new(1e-6),
                norm_kind: NormKind::RmsNorm,
                zero_centered: false,
                weight: None,
                bias: None,
            },
            vec![x, shift, scale],
            vec![("mod_f32.out".to_owned(), bf16(&[2, 4, 8]))],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        let g_out = b.push_op(
            "gate_f32",
            OpKind::GateResidual {
                mode: GateMode::Tanh,
            },
            vec![x, m, gate],
            vec![("gate_f32.out".to_owned(), bf16(&[2, 4, 8]))],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        b.mark_output(g_out);
        let g = b.finish().unwrap();
        bind_on_sm120(&g).expect("F32 shift/scale/gate with BF16 x must bind cleanly");

        // 2. Refuse cyclic broadcast `[4, 8]` on `x [2, 4, 8]` (`rows = 8`, `mod_rows = 4`, neither 1, B=2, nor rows=8).
        let mut b_bad = GraphBuilder::new();
        let x2 = b_bad.input("x", bf16(&[2, 4, 8]));
        let sh2 = b_bad.input("shift", f32_desc(&[4, 8]));
        let sc2 = b_bad.input("scale", f32_desc(&[4, 8]));
        let m2 = b_bad.push_op(
            "mod_cyclic",
            OpKind::Modulate {
                eps: CanonicalF32::new(1e-6),
                norm_kind: NormKind::RmsNorm,
                zero_centered: false,
                weight: None,
                bias: None,
            },
            vec![x2, sh2, sc2],
            vec![("mod_cyclic.out".to_owned(), bf16(&[2, 4, 8]))],
            PrecisionReq::exact_dense(),
            &[],
            &[],
        )[0];
        b_bad.mark_output(m2);
        let g_bad = b_bad.finish().unwrap();
        let detail = refusal(&g_bad);
        assert!(detail.contains("cyclic broadcast refused"), "{detail}");

        // 3. A row for each token without the batch dimension, for one batch only.
        assert_eq!(validate_mod_param_shape(&[1, 4, 8], &[4, 8], false), Ok(ModBroadcast::Full { rows: 4 }));
        assert!(validate_mod_param_shape(&[1, 4, 8], &[2, 8], false).is_err());
        assert!(validate_mod_param_shape(&[2, 4, 8], &[8, 8], false).is_err());
    }

    #[test]
    fn ggml_q8_0_q4k_linear_embedding_and_mixed_rmsnorm_bind_cleanly() {
        for (enc, lin_k, emb_k, k_valid, k_bad) in [
            (
                WeightEncoding::GgmlQ8_0,
                "cuda_backend::ggml_q8_0_linear",
                "cuda_backend::ggml_q8_0_embedding",
                64usize,
                48usize,
            ),
            (
                WeightEncoding::GgmlQ4K,
                "cuda_backend::ggml_q4k_linear",
                "cuda_backend::ggml_q4k_embedding",
                256usize,
                128usize,
            ),
        ] {
            let mut r = MemoryWeightResolver::new();
            r.insert_shaped("model", "token_embd.weight", vec![16, k_valid], enc)
                .unwrap();
            r.insert_f32("model", "attn_norm.weight", vec![k_valid])
                .unwrap();
            r.insert_shaped("model", "proj.weight", vec![32, k_valid], enc)
                .unwrap();
            r.insert_f32("model", "proj.bias", vec![32]).unwrap();

            let ids = TensorDesc::contiguous(vec![1, 4], DType::I32);
            let g = Net::record(&[("ids", ids)], &r, |net, xs| {
                let emb = net.embedding("token_embd", xs[0])?;
                let normed = net.rms_norm_weighted("attn_norm", emb, 1e-6)?;
                net.linear_bias("proj", normed, 32)
            })
            .unwrap();
            let plan = plan_on_sm120(&g).unwrap_or_else(|e| panic!("{enc} plans on sm_120: {e}"));
            let kernels: Vec<&str> = plan
                .arena
                .kernel_choices
                .iter()
                .map(|c| c.kernel_id.as_str())
                .collect();
            assert_eq!(kernels, vec![emb_k, "rms_norm_bf16", lin_k]);
            bind_cuda_plan(&g, &plan).unwrap_or_else(|e| panic!("{enc} binds on sm_120: {e}"));

            // Bad block divisibility (`k_bad`) must be refused before Ready.
            let mut bad_r = MemoryWeightResolver::new();
            bad_r.insert("model", "proj.weight", 4096, enc);
            let bad_g = Net::record(&[("x", bf16(&[2, k_bad]))], &bad_r, |net, xs| {
                net.linear("proj", xs[0], 16)
            })
            .unwrap();
            let detail = refusal(&bad_g);
            assert!(
                detail.contains("multiple of"),
                "{enc} bad alignment refusal: {detail}"
            );
        }
    }

    #[test]
    fn nvfp4_swiglu_linear_binds_with_workspace_and_refuses_zero_workspace() {
        let mut r = MemoryWeightResolver::new();
        r.insert_shaped("model", "ff.net.2.weight", vec![32, 64], WeightEncoding::NvFp4)
            .unwrap();
        let g = Net::record(&[("x", bf16(&[4, 128]))], &r, |net, xs| {
            net.sub("ff.net")
                .swiglu_linear("2", xs[0], false, 32, BiasMode::None)
        })
        .unwrap();

        let plan = plan_on_sm120(&g).expect("nvfp4 swiglu plans on sm_120");
        assert_eq!(plan.arena.kernel_choices[0].kernel_id, "cublaslt_matmul_nvfp4");
        assert_eq!(
            plan.arena.kernel_choices[0].workspace_query.as_deref(),
            Some("quantize_nvfp4")
        );
        bind_cuda_plan(&g, &plan).expect("nvfp4 swiglu binds with workspace");

        let zero_ws_budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            steps: 1,
        };
        let zero_plan =
            compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &zero_ws_budget, |_, _| Ok(0))
                .expect("zero-ws ladder")
                .primary()
                .expect("tier 0")
                .clone();
        let err = bind_cuda_plan(&g, &zero_plan).unwrap_err().to_string();
        assert!(err.contains("needs a scratch workspace"), "{err}");
    }

    #[test]
    fn interpolate_2d_bicubic_and_window_attention_3d_bind_on_sm120_and_match_cpu_reference() {
        let r = MemoryWeightResolver::new();
        let g = Net::record(
            &[
                ("img", TensorDesc::new(vec![1, 3, 4, 4], DType::Bf16, Layout::Nchw)),
                ("q_wan", TensorDesc::new(vec![1, 16, 4, 128], DType::Bf16, Layout::Bshd)),
                ("k_wan", TensorDesc::new(vec![1, 32, 4, 128], DType::Bf16, Layout::Bshd)),
                ("v_wan", TensorDesc::new(vec![1, 32, 4, 128], DType::Bf16, Layout::Bshd)),
                ("q_fl", TensorDesc::new(vec![1, 16, 8, 64], DType::Bf16, Layout::Bshd)),
                ("k_fl", TensorDesc::new(vec![1, 48, 2, 64], DType::Bf16, Layout::Bshd)),
                ("v_fl", TensorDesc::new(vec![1, 48, 2, 64], DType::Bf16, Layout::Bshd)),
            ],
            &r,
            |net, xs| {
                let _up = net.interpolate_2d_bicubic(xs[0], 16, 16, false)?;
                let _wan = net.window_attention_3d(
                    xs[1], xs[2], xs[3], 1, 2, 4, 4, &[[2, 2]], 2, true, None,
                )?;
                net.window_attention_3d(
                    xs[4],
                    xs[5],
                    xs[6],
                    1,
                    3,
                    4,
                    4,
                    &[[4, 4], [4, 4], [2, 2]],
                    3,
                    false,
                    None,
                )
            },
        )
        .unwrap();
        let plan = plan_on_sm120(&g).expect("bicubic + window_attention_3d plan on sm_120");
        let ids: Vec<&str> = plan
            .arena
            .kernel_choices
            .iter()
            .map(|c| c.kernel_id.as_str())
            .collect();
        assert!(ids.contains(&"cuda_backend::interpolate_2d_bicubic"));
        assert!(ids.contains(&"cuda_backend::window_attention_3d"));
        assert!(
            plan.arena.kernel_choices.iter().all(|c| c.capture_safe),
            "bicubic and window_attention_3d must stay CUDA-graph capture_safe"
        );
        bind_cuda_plan(&g, &plan).expect("bicubic + window_attention_3d bind cleanly on sm_120");

        // Also execute the CPU reference for:
        // 1. Causal temporal bounds (`tq = 2, tk = 4, tw = 2` -> qt=0 attends kt in [1,2], qt=1 attends kt in [2,3]),
        // 2. Keys (a = -0.75) bicubic interpolation for both `align_corners = false` and `true`.
        use crate::SmArch;
        use crate::author::HostTensor;
        use crate::engine::Engine;
        use crate::exec::cuda_backend::LiveExecBackend;
        use crate::exec::executor::execute_plan;
        use crate::exec::kernels::ExecTarget;
        use crate::exec::planner::{HardwareBudget, compile_plan_ladder};

        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            steps: 1,
        };
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));

        // Causal window_attention_3d: tq=2, tk=4, H=1, W=1, num_heads=1, kv_heads=1, D=16, tw=2.
        // With causal_t=true and t_offset = tk - tq = 2:
        //   qt=0 -> last=2, attends kt in [1, 2] -> mean v = 1.5
        //   qt=1 -> last=3, attends kt in [2, 3] -> mean v = 2.5
        let causal_g = Net::record(
            &[
                ("q", TensorDesc::new(vec![1, 2, 1, 16], DType::Bf16, Layout::Bshd)),
                ("k", TensorDesc::new(vec![1, 4, 1, 16], DType::Bf16, Layout::Bshd)),
                ("v", TensorDesc::new(vec![1, 4, 1, 16], DType::Bf16, Layout::Bshd)),
            ],
            &r,
            |net, xs| net.window_attention_3d(xs[0], xs[1], xs[2], 2, 4, 1, 1, &[[1, 1]], 2, true, None),
        )
        .unwrap();
        let q_t = HostTensor::from_f32_as(&vec![0.0_f32; 2 * 16], [1, 2, 1, 16], DType::Bf16).unwrap();
        let k_t = HostTensor::from_f32_as(&vec![0.0_f32; 4 * 16], [1, 4, 1, 16], DType::Bf16).unwrap();
        let mut v_vals = vec![0.0_f32; 4 * 16];
        for kt in 0..4 {
            for d in 0..16 {
                v_vals[kt * 16 + d] = kt as f32;
            }
        }
        let v_t = HostTensor::from_f32_as(&v_vals, [1, 4, 1, 16], DType::Bf16).unwrap();
        let ladder = compile_plan_ladder(&causal_g, ExecTarget::CpuRef, &budget).unwrap();
        let bound: std::collections::BTreeMap<_, _> = causal_g
            .inputs
            .iter()
            .copied()
            .zip([q_t.bytes().to_vec(), k_t.bytes().to_vec(), v_t.bytes().to_vec()])
            .collect();
        let done = execute_plan(&causal_g, ladder.primary().unwrap(), &mut backend, &bound).unwrap();
        let out_bytes = &done.outputs[&causal_g.outputs[0]];
        let out_ht = HostTensor::from_raw(
            TensorDesc::new(vec![1, 2, 1, 16], DType::Bf16, Layout::Bshd),
            out_bytes.clone(),
        )
        .unwrap();
        let causal_f32 = out_ht.to_f32().unwrap();
        assert!((causal_f32[0] - 1.5).abs() < 0.05, "qt=0 must attend kt in [1,2], got {}", causal_f32[0]);
        assert!((causal_f32[16] - 2.5).abs() < 0.05, "qt=1 must attend kt in [2,3], got {}", causal_f32[16]);

        // Bicubic identity on constant plane for both align_corners = false and true.
        for align in [false, true] {
            let bic_g = Net::record(
                &[("img", TensorDesc::new(vec![1, 1, 4, 4], DType::F32, Layout::Nchw))],
                &r,
                |net, xs| net.interpolate_2d_bicubic(xs[0], 8, 8, align),
            )
            .unwrap();
            let img_t = HostTensor::from_f32(&vec![0.75_f32; 16], [1, 1, 4, 4]).unwrap();
            let bic_ladder = compile_plan_ladder(&bic_g, ExecTarget::CpuRef, &budget).unwrap();
            let bic_bound: std::collections::BTreeMap<_, _> =
                [(bic_g.inputs[0], img_t.bytes().to_vec())].into_iter().collect();
            let bic_done = execute_plan(&bic_g, bic_ladder.primary().unwrap(), &mut backend, &bic_bound).unwrap();
            let bic_ht = HostTensor::from_raw(
                TensorDesc::new(vec![1, 1, 8, 8], DType::F32, Layout::Nchw),
                bic_done.outputs[&bic_g.outputs[0]].clone(),
            )
            .unwrap();
            let vals = bic_ht.to_f32().unwrap();
            assert_eq!(vals.len(), 64);
            assert!(
                vals.iter().all(|&v| (v - 0.75).abs() < 1e-5),
                "constant image must be preserved under bicubic(align={align})"
            );
        }
    }
}
