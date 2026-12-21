//! CUDA bind step for [`crate::exec::LiveExecBackend`]: before `Ready`, every planned node must
//! name a kernel id the CUDA backend implements, and its operands must lie inside that kernel's
//! domain (dtype, layout, groups, shapes, weight encoding and declared weight bytes). Anything
//! else is refused here with [`ExecError::KernelRefused`] instead of being launched.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use crate::exec::executor::ExecError;
use crate::exec::graph::{
    AttentionMask, DType, ElementwiseOp, Layout, OpGraph, OpKind, OpNode, OpTag, TensorDesc, ValId,
    WeightEncoding, WeightRef,
};
use crate::exec::planner::{CompiledPlan, ScheduleOp};

const BF16: &[DType] = &[DType::Bf16];
const FP16: &[DType] = &[DType::Fp16];
const F32: &[DType] = &[DType::F32];
const HALF: &[DType] = &[DType::Bf16, DType::Fp16];
const DENSE: &[DType] = &[DType::Bf16, DType::Fp16, DType::F32];
/// Byte-moving kernels: any dtype.
const ANY: &[DType] = &[];

/// Op and activation dtypes each CUDA kernel id runs: one entry per CUDA `KERNEL_TABLE` row the
/// backend implements (`kernels.toml` names, cuBLASLt, or `cuda_backend::` lowerings). Every other
/// id (block-sparse attention, the unbound `cuda_backend::` vision ops) is refused.
fn kernel_domain(kernel_id: &str, tag: OpTag) -> Option<(OpTag, &'static [DType])> {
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
        "gemm_int8_mma" | "gemm_fp8_tma" | "gemm_nvfp4" => (OpTag::Linear, BF16),
        "cuda_backend::modulate_linear" => (OpTag::ModulateLinear, HALF),
        "flash_attention_bf16"
        | "flash_attention_d128_causal"
        | "attention_int8_mma"
        | "cudnn_sdpa_bf16"
        | "cudnn_sdpa_causal_bf16" => (OpTag::Attention, BF16),
        "cudnn_sdpa_f16" | "cudnn_sdpa_causal_f16" => (OpTag::Attention, FP16),
        "cuda_backend::rope" => (OpTag::RoPE, BF16),
        "qk_norm_rope_bf16" => (OpTag::QkNormRope, BF16),
        "cuda_backend::silu_mul" => (OpTag::SiluMul, DENSE),
        "cudnn_conv2d_bf16" => (OpTag::Conv2d, BF16),
        "cudnn_conv2d_f16" => (OpTag::Conv2d, FP16),
        "cuda_backend::conv2d_f32" => (OpTag::Conv2d, F32),
        "conv3d_bf16" => (OpTag::Conv3d, BF16),
        "conv3d_f16" => (OpTag::Conv3d, FP16),
        "conv3d_f32" => (OpTag::Conv3d, F32),
        "cuda_backend::elementwise" => (OpTag::Elementwise, DENSE),
        "cast" => (OpTag::Cast, DENSE),
        "copy_strided" if matches!(tag, OpTag::Reshape | OpTag::Slice) => (tag, ANY),
        "cuda_backend::concat" => (OpTag::Concat, ANY),
        "cuMemcpyHtoDAsync" => (OpTag::WeightH2D, ANY),
        "block_enter" => (OpTag::BlockEnter, ANY),
        "block_exit" => (OpTag::BlockExit, ANY),
        _ => return None,
    })
}

/// Bind every compute node of `plan` to the CUDA kernel it names, refusing before any
/// allocation or launch.
pub(crate) fn bind_cuda_plan(graph: &OpGraph, plan: &CompiledPlan) -> Result<(), ExecError> {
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
        bind_node(node, kernel_id, &ins, &outs, workspace_slice.is_some())
            .map_err(|detail| refuse(node.name.clone(), detail))?;
    }
    Ok(())
}

fn descs<'g>(graph: &'g OpGraph, ids: &[ValId]) -> Option<Vec<&'g TensorDesc>> {
    ids.iter().map(|&v| graph.value_desc(v)).collect()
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
) -> Result<(), String> {
    let (tag, dtypes) =
        kernel_domain(kernel_id, node.op.tag()).ok_or("kernel id is not implemented by the CUDA backend")?;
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
    check_operands(node, kernel_id, ins, outs, has_workspace)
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

/// The weight encoding a quantized GEMM reads.
fn quant_gemm_encoding(kernel_id: &str) -> Option<WeightEncoding> {
    match kernel_id {
        "gemm_int8_mma" => Some(WeightEncoding::Int8),
        "gemm_fp8_tma" => Some(WeightEncoding::Fp8),
        "gemm_nvfp4" => Some(WeightEncoding::NvFp4),
        _ => None,
    }
}

/// A quantized GEMM reads `w` (`[n, k]`) packed per [`WeightEncoding::quant_layout`]: its label
/// must be the kernel's encoding, its declared bytes that layout's, and `k` within the kernel.
fn check_quant_weight(
    kernel_id: &str,
    enc: WeightEncoding,
    w: &WeightRef,
    n: usize,
    k: usize,
    has_workspace: bool,
) -> Result<(), String> {
    ensure(w.encoding == enc, || {
        format!(
            "weight '{}' is {}; {kernel_id} reads {enc}",
            w.key, w.encoding
        )
    })?;
    let expected = enc.device_bytes(&[n, k]);
    ensure(expected == Some(w.bytes), || {
        format!(
            "weight '{}' declares {} B; {enc} [{n}, {k}] with its scales needs {expected:?} B",
            w.key, w.bytes
        )
    })?;
    // int8 rotates the activation in 256-wide Hadamard blocks; fp8 and nvfp4 read 16-wide blocks.
    let (align, max_k) = match enc {
        WeightEncoding::Int8 => (256, 32_768),
        WeightEncoding::Fp8 => (16, 32_768),
        _ => (16, i32::MAX as usize),
    };
    ensure(k.is_multiple_of(align) && k <= max_k, || {
        format!("{kernel_id} needs k a multiple of {align} up to {max_k}, got {k}")
    })?;
    ensure(has_workspace || enc == WeightEncoding::NvFp4, || {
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

/// RoPE tables are F32 `[S, D/2]` (`cos_table[s * D/2 + pair]` in `rope.cu`).
fn check_rope_tables(tables: &[&TensorDesc], seq: usize, head_dim: usize) -> Result<(), String> {
    ensure(head_dim % 2 == 0, || {
        format!("head_dim {head_dim} must be even")
    })?;
    for t in tables {
        ensure(
            t.dtype == DType::F32 && t.numel().ok() == Some(seq * head_dim / 2),
            || {
                format!(
                    "cos/sin must be F32 [{seq}, {}], got {:?} {}",
                    head_dim / 2,
                    t.shape,
                    t.dtype
                )
            },
        )?;
    }
    Ok(())
}

fn check_operands(
    node: &OpNode,
    kernel_id: &str,
    ins: &[&TensorDesc],
    outs: &[&TensorDesc],
    has_workspace: bool,
) -> Result<(), String> {
    match &node.op {
        OpKind::RmsNorm { weight, .. } | OpKind::LayerNorm { weight, .. } => {
            arity(ins, outs, 1, 1)?;
            same(ins[0], outs[0], "norm output")?;
            let bias = match &node.op {
                OpKind::LayerNorm { bias, .. } => bias.as_ref(),
                _ => None,
            };
            let dim = *ins[0].shape.last().ok_or("rank-0 input")?;
            check_weights(&[weight.as_ref(), bias], ins[0].dtype, dim)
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
        OpKind::Linear {
            in_features,
            out_features,
            weight,
            bias,
        }
        | OpKind::ModulateLinear {
            in_features,
            out_features,
            weight,
            bias,
            ..
        } => {
            let modulate = matches!(node.op, OpKind::ModulateLinear { .. });
            arity(ins, outs, if modulate { 3 } else { 1 }, 1)?;
            let (x, y) = (ins[0], outs[0]);
            let (k, n) = (*in_features as u64, *out_features as u64);
            let rows = numel(x)? / k.max(1);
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
            if modulate {
                same(ins[1], ins[2], "modulate scale vs shift")?;
                let mod_rows = numel(ins[1])? / k.max(1);
                ensure(
                    ins[1].dtype == x.dtype
                        && numel(ins[1])? == mod_rows * k
                        && mod_rows > 0
                        && rows % mod_rows == 0,
                    || format!("shift {:?} does not tile {rows} rows of {k}", ins[1].shape),
                )?;
                ensure(has_workspace, || {
                    "modulate_linear needs a workspace".to_owned()
                })?;
            }
            match quant_gemm_encoding(kernel_id) {
                Some(enc) => check_quant_weight(
                    kernel_id,
                    enc,
                    weight,
                    *out_features,
                    *in_features,
                    has_workspace,
                )?,
                None => check_weight(weight, x.dtype, in_features * out_features)?,
            }
            check_weights(&[bias.as_ref()], x.dtype, *out_features)
        }
        OpKind::Attention(p) => {
            arity(ins, outs, 3, 1)?;
            let [b, _, h, hd] = bshd(ins[0], "q")?;
            let [kb, _, kh, khd] = bshd(ins[1], "k")?;
            same(ins[1], ins[2], "v vs k")?;
            same(ins[0], outs[0], "attention output vs q")?;
            ensure(ins[1].dtype == ins[0].dtype, || {
                "q and k/v dtypes differ".to_owned()
            })?;
            ensure((h, hd, kb, khd) == (p.heads, p.head_dim, b, hd), || {
                format!(
                    "q {:?} / k {:?} disagree with {p:?}",
                    ins[0].shape, ins[1].shape
                )
            })?;
            // The kernels take one head count and index K/V with it: no grouped-query attention.
            ensure(kh == p.heads && p.kv_heads == p.heads, || {
                format!("kv_heads {kh} != heads {} (GQA) is not supported", p.heads)
            })?;
            let causal = kernel_id.contains("causal");
            ensure(
                matches!(
                    (p.mask, causal),
                    (AttentionMask::Dense, false) | (AttentionMask::Causal, true)
                ),
                || format!("mask {:?} does not match this kernel", p.mask),
            )?;
            ensure(
                !kernel_id.starts_with("flash_attention") || hd == 128,
                || format!("head_dim {hd} != 128"),
            )?;
            // `attention_int8_mma` is built for head_dim 64, 128 and 256 only.
            ensure(
                kernel_id != "attention_int8_mma"
                    || (has_workspace && matches!(hd, 64 | 128 | 256)),
                || format!("int8 attention needs a workspace and head_dim 64/128/256, got {hd}"),
            )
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
        OpKind::Elementwise(_) | OpKind::AllToAll { .. } => {
            arity(ins, outs, 1, 1)?;
            if let OpKind::AllToAll { world_size, .. } = node.op {
                ensure(world_size <= 1, || {
                    format!("all_to_all over {world_size} GPUs")
                })?;
            }
            same(ins[0], outs[0], "output")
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
        // Slice and concat bounds are refused at record time by `Net`; markers and transfers
        // touch no operands. An op without a `kernel_domain` entry was refused before this.
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::{AuthorResult, BiasMode, MemoryWeightResolver, Net, Value};
    use crate::exec::graph::AttentionParams;
    use crate::exec::kernels::{ExecTarget, PlanError};
    use crate::exec::planner::{HardwareBudget, PlanLadder, compile_plan_ladder_prepared};

    fn ladder_on(graph: &OpGraph, target: ExecTarget) -> Result<PlanLadder, PlanError> {
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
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

    fn bf16(shape: &[usize]) -> TensorDesc {
        TensorDesc::contiguous(shape.to_vec(), DType::Bf16)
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

        let g = Net::record(
            &[("a", bf16(&[1, 4, 8])), ("b", bf16(&[8]))],
            &r,
            |net, x| net.add(x[0], x[1]),
        )
        .unwrap();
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

        let gqa = [
            ("q", bf16(&[1, 4, 2, 4])),
            ("k", bf16(&[1, 4, 1, 4])),
            ("v", bf16(&[1, 4, 1, 4])),
        ];
        let g = Net::record(&gqa, &r, |net, x| attention(net, x, 1)).unwrap();
        assert!(refusal(&g).contains("GQA"));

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
            (WeightEncoding::Fp8, "gemm_fp8_tma"),
            (WeightEncoding::NvFp4, "gemm_nvfp4"),
        ] {
            let g = linear_graph(&quant_resolver(enc, n, k), n, k);
            let plan = plan_on_sm120(&g).unwrap_or_else(|e| panic!("{enc} plans on sm_120: {e}"));
            assert_eq!(compute_kernel(&plan), kernel);
            bind_cuda_plan(&g, &plan).unwrap_or_else(|e| panic!("{enc} binds: {e}"));
        }
        // sm_103 has no INT8 tensor cores: refused at planning, before Ready.
        let int8 = linear_graph(&quant_resolver(WeightEncoding::Int8, n, k), n, k);
        assert!(matches!(
            ladder_on(&int8, ExecTarget::Sm103),
            Err(PlanError::KernelSelectionRefused { .. })
        ));
    }

    /// #5310 MF1: an int8 label over the decoded BF16 bytes, or a BF16 weight under the int8
    /// kernel, is refused at bind instead of being read past or misread.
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
            .plans
            .iter()
            .find(|p| p.bytes_moved_per_step > 0)
            .expect("a streaming tier");
        assert_eq!(streamed.bytes_moved_per_step, 3 * packed);
        for op in &streamed.schedule {
            if let ScheduleOp::WeightH2D { bytes, .. } = op {
                assert_eq!(*bytes, packed);
            }
        }
    }
}
