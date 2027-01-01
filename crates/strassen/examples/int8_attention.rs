//! On the check branch only, built on the branch and on what it starts from: today's attention in 8 bits, its numbers and its time.
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use strassen::author::CheckpointWeightStore;
use strassen::author::pipeline::compile_plan_for;
use strassen::engine::EngineConfig;
use strassen::exec::graph::{AttentionMask, AttentionParams, OpKind, OperandQuantMask, PrecisionReq};
use strassen::exec::{GraphBuilder, LiveBackendConfig, LiveExecBackend};
use strassen::prelude::{DType, TensorDesc};
use strassen::{Engine, HardwareBudget};

fn main() {
    let card = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    if std::env::args().nth(1).is_some() {
        return println!("the card and its kernels are there");
    }
    let room = 28 << 30;
    let budget = HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 8 };
    for (rows, heads) in [(4096, 24), (16_384, 56), (30_000, 56), (61_000, 56)] {
        let mut b = GraphBuilder::new();
        let desc = TensorDesc::contiguous(vec![1, rows, heads, 128], DType::Bf16);
        let ins: Vec<_> = ["q", "k", "v"].iter().map(|n| b.input(*n, desc.clone())).collect();
        let params = AttentionParams { heads, kv_heads: heads, head_dim: 128, mask: AttentionMask::Dense, scale: None };
        let precision = PrecisionReq::exact_dense().with_operand_quant(OperandQuantMask::INT8);
        let mut out = ins[0];
        for layer in 0..3 {
            out = b.push_op(format!("a{layer}"), OpKind::Attention(params.clone()), vec![out, ins[1], ins[2]], vec![(format!("o{layer}"), desc.clone())], precision, &[], &[])[0];
        }
        b.mark_output(out);
        let g = b.finish().unwrap();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut some = |size: f32| -> Vec<u8> {
            (0..rows * heads * 128)
                .flat_map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((((seed % 20001) as f32 / 10000.0 - 1.0) * size).to_bits() >> 16).to_le_bytes()[..2].to_vec()
                })
                .collect()
        };
        let x: BTreeMap<_, _> = g.inputs.iter().copied().zip([some(1.7), some(1.7), some(1.0)]).collect();
        let mut be = LiveExecBackend::with_config(Arc::clone(&card), LiveBackendConfig { enable_cuda_graphs: true, ..LiveBackendConfig::default() });
        be.bind_weight_source(Arc::new(CheckpointWeightStore::new()));
        let plan = compile_plan_for(&g, &be, &budget).unwrap().primary().unwrap().clone();
        let (mut took, mut seen) = (Vec::new(), Vec::new());
        for _ in 0..8 {
            let begun = Instant::now();
            let made = be.execute_plan_with_graph_capture(&g, &plan, &x).unwrap().outputs.remove(&g.outputs[0]).unwrap();
            took.push(begun.elapsed().as_secs_f64() * 1e3);
            let mut h = DefaultHasher::new();
            made.hash(&mut h);
            seen.push(h.finish());
        }
        took.drain(..2);
        took.sort_by(f64::total_cmp);
        println!("INT8 {rows} rows, {heads} heads, {}: {:.2} ms for three with sending and fetching, {:016x}, the same in all runs: {}", plan.arena.kernel_choices[0].kernel_id, took[took.len() / 2], seen[0], seen.iter().all(|h| *h == seen[0]));
    }
}
