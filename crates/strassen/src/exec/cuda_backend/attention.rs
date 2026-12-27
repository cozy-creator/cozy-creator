//! Attention over a cached prefix runs at lengths that are a run's inputs, so no planner sees them, and cuDNN wants a plan for each
//! pair of them. These are built beside the planner; the run finds its plan in cuDNN's cache, or waits there for the build under way.
//! A prompt read in pieces builds each piece's during the piece before it. They end at multiples of a piece, so every prompt has the
//! same few, and `cudnn_fe.cpp` keeps them on disk.

use std::collections::{BTreeMap, BTreeSet};

use crate::engine::Engine;
use crate::exec::graph::{AttentionMask, DType, OpGraph, OpKind, OpNode, PadRows, TensorDesc, ValId};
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

/// Room for the two rows of `row_bytes` a batch that are put aside while a row after the text takes the last one's place.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn kept_for_pad_row(batch: usize, row_bytes: usize) -> u64 {
    (2 * batch * row_bytes).next_multiple_of(256) as u64
}

/// cuDNN's plans for a text of `text` tokens in `rows` rows that's read once: queries, keys, and whether each sees only what
/// comes before it. With padding the first takes all rows, so that every length up to there has the same one: what a real row
/// sees ends with itself. The rows after the text take a
/// second one. If they're alike, the first does it too, in another run.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn plans_of_text(causal: bool, pads: PadRows, text: usize, rows: usize) -> [Option<(usize, usize, bool)>; 2] {
    let each = Some((rows - text, text, false));
    match pads {
        _ if text == rows || text == 0 || pads == PadRows::Zero => [Some((text, text, causal && text > 1)), None],
        PadRows::Alike if causal => [Some((rows, rows, true)), None],
        _ if causal => [Some((rows, rows, true)), each],
        _ => [Some((text, text, false)), each],
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn plans(pads: PadRows, texts: &[usize], rows: usize) -> BTreeSet<(usize, usize, bool)> {
        texts.iter().flat_map(|&text| plans_of_text(true, pads, text, rows)).flatten().collect()
    }

    #[test]
    fn texts_padded_to_the_same_rows_share_one_plan() {
        let texts: Vec<usize> = (1..=80).collect();
        assert_eq!(plans(PadRows::Alike, &texts, 80), BTreeSet::from([(80, 80, true)]));
        // Rows that differ can't do without one of their own.
        assert_eq!(plans(PadRows::Each, &[61, 66], 80), BTreeSet::from([(80, 80, true), (19, 61, false), (14, 66, false)]));
        // Without padding a text has the plan of its length.
        assert_eq!(plans(PadRows::Zero, &[61, 66], 80), BTreeSet::from([(61, 61, true), (66, 66, true)]));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn rows_after_a_text_are_on_a_card_what_the_cpu_makes_of_them() {
        use super::super::{LiveBackendConfig, LiveExecBackend, WeightByteSource, cr444_runtime_safety_tests::CUDA_LIVE_TEST_LOCK};
        use crate::author::{net::Net, pipeline::compile_plan_for, weights::CheckpointWeightStore};
        use crate::exec::{graph::Layout, planner::HardwareBudget};
        use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
        use std::sync::Arc;
        let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(card) = Engine::cuda(crate::EngineConfig::default()) else {
            eprintln!("[skip] rows_after_a_text_are_on_a_card_what_the_cpu_makes_of_them: no CUDA GPU");
            return;
        };
        const ROWS: usize = 80;
        const HEADS: usize = 32;
        const KV_HEADS: usize = 8;
        const HEAD: usize = 128;
        let store = Arc::new(CheckpointWeightStore::new());
        let numbers = |count: usize, seed: u32| (0..count as u32).map(move |i| ((i + 1).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8) as f32 / (1 << 22) as f32 - 2.0);
        let bytes = |rows: &[f32]| rows.iter().flat_map(|&n| f32_to_bf16_bits(n).to_le_bytes()).collect::<Vec<u8>>();
        for (pads, text) in [PadRows::Alike, PadRows::Each].into_iter().flat_map(|pads| [1, 9, 61, 79].map(|text| (pads, text))) {
            let of = |heads| TensorDesc::new(vec![1, ROWS, heads, HEAD], DType::Bf16, Layout::Bshd);
            let inputs = [("q", of(HEADS)), ("k", of(KV_HEADS)), ("v", of(KV_HEADS)), ("text", TensorDesc::contiguous(vec![], DType::I64))];
            let graph = Net::record(&inputs, store.as_ref(), |net, xs| {
                net.kv_attention(
                    "attn", xs[0], Some(xs[1]), Some(xs[2]), None, None, None, xs[3], None, None, false, HEADS, KV_HEADS, HEAD, AttentionMask::Causal, None, None,
                    None, 0, 0, pads, None,
                )
            })
            .unwrap();
            let mut q: Vec<f32> = numbers(ROWS * HEADS * HEAD, 1).collect();
            if pads == PadRows::Alike {
                let row = HEADS * HEAD;
                let one = q[text * row..(text + 1) * row].to_vec();
                q[text * row..].chunks_mut(row).for_each(|pad| pad.copy_from_slice(&one));
            }
            let [k, v] = [2, 3].map(|seed| bytes(&numbers(ROWS * KV_HEADS * HEAD, seed).collect::<Vec<_>>()));
            let given = BTreeMap::from([(graph.inputs[0], bytes(&q)), (graph.inputs[1], k), (graph.inputs[2], v), (graph.inputs[3], (text as i64).to_le_bytes().to_vec())]);
            let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
            let [cpu, gpu] = [Engine::cpu(crate::SmArch::Sm89), Arc::clone(&card)].map(|engine| {
                let mut backend = LiveExecBackend::with_config(engine, LiveBackendConfig::default());
                backend.bind_weight_source(Arc::clone(&store) as Arc<dyn WeightByteSource>);
                let plan = compile_plan_for(&graph, &backend, &budget).unwrap().primary().unwrap().clone();
                let made = backend.execute_plan_with_graph_capture(&graph, &plan, &given).unwrap().outputs[&graph.outputs[0]].clone();
                made.as_chunks::<2>().0.iter().map(|&n| bf16_bits_to_f32(u16::from_le_bytes(n))).collect::<Vec<f32>>()
            });
            let far = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(far < 0.02, "{pads:?}, {text} of {ROWS} rows: {far} apart");
            let mut after = gpu[text * HEADS * HEAD..].chunks(HEADS * HEAD);
            let first = after.next().unwrap();
            assert!(pads == PadRows::Each || after.all(|row| row == first), "{text} of {ROWS} rows: the rows after it differ");
        }
    }
}
