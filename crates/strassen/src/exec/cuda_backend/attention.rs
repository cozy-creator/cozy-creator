//! Attention over a cached prefix runs at lengths that are a run's inputs, so no planner sees them, and cuDNN wants a plan for each
//! pair of them. These are built beside the planner; the run finds its plan in cuDNN's cache, or waits there for the build under way.
//! A prompt read in pieces builds each piece's during the piece before it. They end at multiples of a piece, so every prompt has the
//! same few, and `cudnn_fe.cpp` keeps them on disk.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::{CuDevicePtr, GgmlFattnVecLaunch, GgmlFattnVecWorkspace, StrassenGgmlFattnRowsDesc, StreamHandle};
use crate::engine::Engine;
#[cfg(feature = "cuda")]
use crate::engine::CudaEngineInner;
#[cfg(feature = "cuda")]
use crate::exec::ggml_types::GgmlType;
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
}

/// Whether `op` decodes a few tokens into its own prefix: `ggml`'s attention runs it, its lengths read on the device.
pub(super) fn is_short_decode(op: &OpKind, q: &TensorDesc, prefix_cap: usize) -> bool {
    let OpKind::KvAttention {
        head_dim,
        has_prefix: true,
        has_new_kv: true,
        has_kv_len: true,
        scatter_into_prefix: true,
        has_scatter_pos,
        ..
    } = op
    else {
        return false;
    };
    q.shape[0] == 1
        && (q.shape[1] == 1 || (*has_scatter_pos && (1..=8).contains(&q.shape[1])))
        && prefix_cap.is_multiple_of(128)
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
        has_rows: false,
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
    if seq_q < 2 || seq_k == 0 {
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

/// Attention over a cached prefix in which each group of tokens reads only the rows its list names, by ggml's kernels: for 8
/// tokens that share a list (`fattn-mma-f16`), or for a list each (`fattn-vec`). Keys and values are F16.
#[cfg(feature = "cuda")]
pub(super) struct RowsAttention {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    tokens: usize,
    /// Of the queries and the result.
    dtype: DType,
    tokens_a_list: usize,
    list_len: usize,
}

/// Where its operands lie.
#[cfg(feature = "cuda")]
#[derive(Default, Clone, Copy)]
pub(super) struct RowsAt {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub lists: CuDevicePtr,
    pub mask: CuDevicePtr,
    pub out: CuDevicePtr,
}

#[cfg(feature = "cuda")]
impl RowsAttention {
    /// For the first `tokens` of an operation with lists, whose operands `cuda_bind` has checked.
    pub(super) fn of(op: &OpKind, tokens: usize, [q, lists, mask]: [&TensorDesc; 3]) -> Self {
        let OpKind::KvAttention {
            heads,
            kv_heads,
            head_dim,
            scale,
            has_rows: true,
            ..
        } = *op
        else {
            unreachable!("only a cached attention reads rows by lists");
        };
        Self {
            heads,
            kv_heads,
            head_dim,
            scale: scale.map_or_else(|| 1.0 / (head_dim as f32).sqrt(), |s| s.to_f32()),
            tokens,
            dtype: q.dtype,
            tokens_a_list: mask.shape[0] / lists.shape[0],
            list_len: lists.shape[1],
        }
    }

    fn query_bytes(&self) -> usize {
        (self.tokens * self.heads * self.head_dim * 4).next_multiple_of(256)
    }

    /// For the queries and the result in F32, and what the kernel needs.
    pub(super) fn workspace_bytes(&self, cuda: &CudaEngineInner) -> crate::Result<usize> {
        let kernel = if self.tokens_a_list == 1 {
            self.one_token_workspace(cuda)?.workspace_bytes
        } else {
            cuda.ops()
                .ggml_fattn_rows_workspace_bytes(&self.eight_tokens(RowsAt::default()))?
        };
        Ok(2 * self.query_bytes() + kernel)
    }

    /// The plan and the run ask this same question, so they get the same number of blocks. The kernel depends on whether there
    /// are lists, not on where they lie.
    fn one_token_workspace(&self, cuda: &CudaEngineInner) -> crate::Result<GgmlFattnVecWorkspace> {
        let any = RowsAt { lists: 256, ..RowsAt::default() };
        cuda.ops().ggml_fattn_vec_workspace_bytes(&self.one_token(any))
    }

    pub(super) fn run(
        &self,
        cuda: &CudaEngineInner,
        at: RowsAt,
        (workspace, bytes): (CuDevicePtr, usize),
        stream: StreamHandle,
    ) -> crate::Result<()> {
        let (q, out) = (workspace, workspace + self.query_bytes() as u64);
        let own = out + self.query_bytes() as u64;
        let left = bytes.saturating_sub(2 * self.query_bytes());
        let values = (self.tokens * self.heads * self.head_dim) as i64;
        let (f32, own_type) = (0, if self.dtype == DType::Bf16 { 1 } else { 2 });
        cuda.ops().cast_dtype(at.q, q, values, own_type, f32, stream)?;
        let in_f32 = RowsAt { q, out, ..at };
        if self.tokens_a_list == 1 {
            let mut launch = self.one_token(in_f32);
            launch.parallel_blocks = self.one_token_workspace(cuda)?.parallel_blocks;
            launch.workspace = Some(own);
            launch.workspace_bytes = left;
            cuda.ops().ggml_fattn_vec(&launch, stream)?;
        } else {
            let mut desc = self.eight_tokens(in_f32);
            desc.workspace = own as _;
            desc.workspace_bytes = left;
            cuda.ops().ggml_fattn_rows(&desc, stream)?;
        }
        cuda.ops().cast_dtype(out, at.out, values, f32, own_type, stream)
    }

    fn one_token(&self, at: RowsAt) -> GgmlFattnVecLaunch {
        let head = self.head_dim as i64;
        let (token, row, list) = (self.heads as i64 * head * 4, self.kv_heads as i64 * head * 2, self.list_len as i64 * 2);
        GgmlFattnVecLaunch {
            q: at.q,
            k: at.k,
            v: at.v,
            mask: Some(at.mask),
            sinks: None,
            kv_max: None,
            rows: Some(at.lists),
            dst: at.out,
            workspace: None,
            workspace_bytes: 0,
            q_nb1: token,
            q_nb2: head * 4,
            q_nb3: token,
            k_nb1: row,
            k_nb2: head * 2,
            k_nb3: 0,
            v_nb1: row,
            v_nb2: head * 2,
            v_nb3: 0,
            mask_nb1: list,
            mask_nb2: 0,
            mask_nb3: list,
            scale: self.scale,
            max_bias: 0.0,
            logit_softcap: 0.0,
            head_dim: self.head_dim as i32,
            type_k: GgmlType::F16.as_raw(),
            type_v: GgmlType::F16.as_raw(),
            n_q: 1,
            n_head_q: self.heads as i32,
            n_head_kv: self.kv_heads as i32,
            n_seqs: self.tokens as i32,
            kv_capacity: self.list_len as i32,
            mask_ne1: 1,
            mask_ne2: 1,
            mask_ne3: self.tokens as i32,
            parallel_blocks: 0,
        }
    }

    fn eight_tokens(&self, at: RowsAt) -> StrassenGgmlFattnRowsDesc {
        let head = self.head_dim as i64 * 2;
        let row = self.kv_heads as i64 * head;
        StrassenGgmlFattnRowsDesc {
            q: at.q as _,
            k: at.k as _,
            v: at.v as _,
            rows: at.lists as _,
            mask: at.mask as _,
            dst: at.out as _,
            k_nb1: row,
            k_nb2: head,
            v_nb1: row,
            v_nb2: head,
            scale: self.scale,
            n_q: self.tokens as i32,
            n_head_q: self.heads as i32,
            n_head_kv: self.kv_heads as i32,
            n_rows: self.list_len as i32,
            ..Default::default()
        }
    }
}
