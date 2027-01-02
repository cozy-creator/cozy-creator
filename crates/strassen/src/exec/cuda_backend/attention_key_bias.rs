//! 8-bit attention in which each key's score gets a number of its own, one for all heads or one for each, and several query heads may
//! share a key head. comfy-kitchen's kernels do both, with every pair or with the pairs that count (`AttentionMask::SolBlockSparse`).
//!
//! MAGI-2's learned sinks are such a bias: one more key and value of zeros, whose score is the head's sink.

use super::*;
use crate::cuda_ffi::{BlockSparse, Int8Attention, StreamHandle};
use crate::exec::cuda_bind::key_bias_strides;
use crate::exec::graph::{AttentionParams, AttnExtraMeta};

pub(super) const KERNEL: &str = "cuda_backend::int8_attention_key_bias";
pub(super) const SPARSE: &str = "cuda_backend::int8_block_sparse_attention_key_bias";

fn int(n: usize) -> Result<i32, Error> {
    i32::try_from(n).map_err(|_| Error::Config(format!("{n} is too many for a 32-bit count")))
}

/// Everything but the addresses.
pub(super) fn attention(params: &AttentionParams, q: &TensorDesc, k: &TensorDesc) -> Result<Int8Attention, Error> {
    let sparse = match params.mask {
        AttentionMask::SolBlockSparse { sink_tokens, sink_q_tokens, tau, extra_tokens, exact_at_end, .. } => {
            let sink_q_tokens = sink_q_tokens.or(exact_at_end.then_some(sink_tokens));
            let (sink_q, sink_k) = sol_effective_sink_tokens(sink_tokens, sink_q_tokens, q.shape[1], k.shape[1]);
            Some(BlockSparse { tau: tau.to_f32(), sink_q_tokens: int(sink_q)?, sink_k_tokens: int(sink_k)?, extra_tokens: int(extra_tokens)?, exact_at_end })
        }
        _ => None,
    };
    Ok(Int8Attention {
        sparse,
        batch: int(q.shape[0])?,
        heads: int(params.heads)?,
        kv_heads: int(params.kv_heads)?,
        seq_q: int(q.shape[1])?,
        seq_k: int(k.shape[1])?,
        head_dim: int(params.head_dim)?,
        scale: params.scale.map_or_else(|| 1.0 / (params.head_dim as f32).sqrt(), |s| s.to_f32()),
        ..Int8Attention::default()
    })
}

pub(super) fn workspace_bytes(cuda: &CudaEngineInner, params: &AttentionParams, q: &TensorDesc, k: &TensorDesc, key_bias: bool) -> Result<u64, Error> {
    cuda.ops().int8_attention_workspace_bytes(&attention(params, q, k)?, key_bias)
}

/// `at` holds the addresses of q, k, v and the result.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    cuda: &CudaEngineInner,
    name: &str,
    params: &AttentionParams,
    extra: &AttnExtraMeta,
    descs: &[&TensorDesc],
    at: [CuDevicePtr; 4],
    bias: impl Fn(usize) -> Result<CuDevicePtr, ExecError>,
    workspace: (CuDevicePtr, u64),
    stream: StreamHandle,
) -> Result<(), ExecError> {
    let refuse = |detail: &str| ExecError::Backend { context: name.to_owned(), detail: detail.to_owned() };
    let failed = |e| map_strassen_err(name, 0, e);
    let (input, _) = extra.bias_input.ok_or_else(|| refuse("no bias for the keys"))?;
    let (q, k) = (descs[0], descs[1]);
    let bias_strides = key_bias_strides(&descs[input].shape, q.shape[0], params.heads, k.shape[1]).ok_or_else(|| refuse("the bias doesn't fit the keys"))?;
    let [q_at, k_at, v_at, out] = at;
    let attention = Int8Attention {
        q: q_at,
        k: k_at,
        v: v_at,
        out,
        key_bias: bias(input)?,
        bias_strides,
        workspace: workspace.0,
        workspace_bytes: workspace.1 as usize,
        ..attention(params, q, k).map_err(failed)?
    };
    cuda.ops().int8_attention(&attention, stream).map_err(failed)
}
