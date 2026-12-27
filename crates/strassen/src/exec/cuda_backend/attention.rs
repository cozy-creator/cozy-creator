//! Attention over a cached prefix runs at lengths that are a run's inputs, so no planner sees them, and cuDNN wants a plan for each
//! pair of them. These are built beside the planner; the run finds its plan in cuDNN's cache, or waits there for the build under way.
//! A prompt read in pieces builds each piece's during the piece before it. They end at multiples of a piece, so every prompt has the
//! same few, and `cudnn_fe.cpp` keeps them on disk.

use std::collections::{BTreeMap, BTreeSet};

use crate::engine::Engine;
use crate::exec::graph::{AttentionMask, DType, OpGraph, OpKind, OpNode, TensorDesc, ValId};
use crate::exec::tensor_store::ExecInput;

/// One cuDNN attention at a run's own lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CachedAttention {
    batch: i32,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    /// The rows a batch's queries take up, of which `seq_q` are real.
    rows_q: i32,
    seq_q: i32,
    seq_k: i32,
    causal: bool,
    is_f16: bool,
}

#[cfg(test)]
thread_local! {
    /// For each run on this thread: the attentions it had, and those it built plans for ahead.
    pub(crate) static ASKED: std::cell::RefCell<Vec<[BTreeSet<CachedAttention>; 2]>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Whether each of them read a text once.
    pub(crate) static READ_ONCE: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether `op` decodes a few tokens into its own prefix: `ggml`'s `fattn-vec` (dense) or
/// `strassen_qsa_sparse_attention` (sparse) runs it, its lengths read on the device.
pub(super) fn is_short_decode(op: &OpKind, q: &TensorDesc, prefix_cap: usize) -> bool {
    let OpKind::KvAttention {
        head_dim,
        has_prefix: true,
        has_new_kv: true,
        has_kv_len: true,
        scatter_into_prefix: true,
        has_scatter_pos,
        select_block_size,
        ..
    } = op
    else {
        return false;
    };
    q.shape[0] == 1
        && (q.shape[1] == 1 || (*has_scatter_pos && (1..=8).contains(&q.shape[1])))
        && (*select_block_size > 0 || prefix_cap.is_multiple_of(128))
        && matches!(*head_dim, 64 | 128 | 256)
        && matches!(q.dtype, DType::Bf16 | DType::Fp16)
}

/// The attentions over a cached prefix that `graph` runs through cuDNN, given `inputs`; with `next`, those of that many tokens
/// after these.
pub(crate) fn cached_attentions(
    graph: &OpGraph,
    inputs: &BTreeMap<ValId, ExecInput<'_>>,
    next: Option<usize>,
) -> BTreeSet<CachedAttention> {
    graph
        .nodes
        .iter()
        .filter_map(|node| cached_attention(graph, inputs, node, next))
        .collect()
}

fn cached_attention(
    graph: &OpGraph,
    inputs: &BTreeMap<ValId, ExecInput<'_>>,
    node: &OpNode,
    next: Option<usize>,
) -> Option<CachedAttention> {
    let OpKind::KvAttention {
        heads,
        kv_heads,
        head_dim,
        mask,
        has_prefix: true,
        has_new_kv,
        select_block_size,
        mask_dense_up_to,
        ..
    } = &node.op
    else {
        return None;
    };
    let length = |at: usize| match inputs.get(node.inputs.get(at)?)? {
        ExecInput::Host(raw) => usize::try_from(i64::from_le_bytes((*raw).try_into().ok()?)).ok(),
        _ => None,
    };
    let mut q = graph.value_desc(*node.inputs.first()?)?.clone();
    let (batch, mut rows_q) = (*q.shape.first()?, *q.shape.get(1)?);
    let (keys, lengths) = if *has_new_kv { (3, 5) } else { (1, 3) };
    let prefix_cap = *graph.value_desc(*node.inputs.get(keys)?)?.shape.get(1)?;
    let prefix = length(lengths)?.min(prefix_cap);
    let mut seq_q = length(lengths + 1)?.min(rows_q);
    let mut seq_k = prefix + if *has_new_kv { seq_q } else { 0 };
    if let Some(n) = next {
        (q.shape[1], rows_q, seq_q, seq_k) = (n, n, n, seq_k + n);
    }
    if is_short_decode(&node.op, &q, prefix_cap) {
        return None;
    }
    let causal = *mask == AttentionMask::Causal;
    let sparse = *select_block_size > 0 && !(causal && seq_k <= *mask_dense_up_to);
    if seq_q < 2 || seq_k == 0 || sparse {
        return None;
    }
    let int = |v: usize| i32::try_from(v).ok();
    Some(CachedAttention {
        batch: int(batch)?,
        heads: int(*heads)?,
        kv_heads: int(*kv_heads)?,
        head_dim: int(*head_dim)?,
        rows_q: int(rows_q)?,
        seq_q: int(seq_q)?,
        seq_k: int(seq_k)?,
        causal,
        is_f16: q.dtype == DType::Fp16,
    })
}

/// Builds the plans `attentions` need. One that can't be built is left to the run, which says why.
pub(crate) fn build_plans(engine: &Engine, attentions: &BTreeSet<CachedAttention>) {
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = engine.cuda_inner()
        && cuda.bind_thread_context().is_ok()
    {
        for a in attentions {
            let q = i64::from(a.heads) * i64::from(a.head_dim);
            let kv = i64::from(a.kv_heads) * i64::from(a.head_dim);
            let (q_batch, kv_batch) = (i64::from(a.rows_q) * q, i64::from(a.seq_k) * kv);
            let strides = [q_batch, q, kv_batch, kv, kv_batch, kv, q_batch, q];
            let _ = cuda.ops().sdpa_workspace_bytes(
                a.batch, a.heads, a.kv_heads, a.seq_q, a.seq_k, a.head_dim, strides, a.causal,
                None, a.is_f16,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (engine, attentions);
}
