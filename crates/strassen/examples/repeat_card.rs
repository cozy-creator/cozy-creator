//! On this check branch only: repeating a last axis on a card, bit for bit beside the numbers themselves, and its time.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use strassen::author::pipeline::compile_plan_for;
use strassen::author::{CheckpointWeightStore, Ops};
use strassen::engine::EngineConfig;
use strassen::exec::{LiveBackendConfig, LiveExecBackend};
use strassen::prelude::{DType, TensorDesc};
use strassen::{Engine, HardwareBudget};

fn main() {
    let card = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let store = Arc::new(CheckpointWeightStore::new());
    let budget = HardwareBudget { usable_vram_bytes: 20 << 30, vram_cap_bytes: Some(20 << 30), steps: 8 };
    let mut good = true;
    // What it is, and what it becomes. The last ones take the other way: no whole 16 bytes, or something else spreads.
    for (from, to, dtype) in [
        (vec![1, 77, 24, 1], vec![1, 77, 24, 128], DType::Bf16),
        (vec![1, 57_980, 24, 1], vec![1, 57_980, 24, 128], DType::Bf16),
        (vec![1, 171_665, 64, 1], vec![1, 171_665, 64, 128], DType::Bf16),
        (vec![33, 1], vec![33, 12_288], DType::F32),
        (vec![5, 1], vec![5, 8], DType::Bf16),
        (vec![5, 1], vec![5, 7], DType::Bf16),
        (vec![1, 24], vec![1000, 24], DType::F32),
        (vec![3, 1, 4], vec![3, 9, 4], DType::F32),
    ] {
        let size = if dtype == DType::F32 { 4 } else { 2 };
        let numbers: usize = from.iter().product();
        let given: Vec<u8> = (0..numbers * size).map(|i| ((i * 2_654_435_761) >> 7) as u8 & 0x3f).collect();
        let desc = TensorDesc::contiguous(from.clone(), dtype);
        let graph = Ops::record_multi(&[("x", desc)], store.as_ref(), |b, v| Ok(vec![b.expand(v[0], &to)?])).unwrap();
        let config = LiveBackendConfig { enable_cuda_graphs: true, ..LiveBackendConfig::default() };
        let mut be = LiveExecBackend::with_config(Arc::clone(&card), config);
        be.bind_weight_source(store.clone());
        let plan = compile_plan_for(&graph, &be, &budget).unwrap().primary().unwrap().clone();
        let feed: BTreeMap<_, _> = graph.inputs.iter().copied().zip([given.clone()]).collect();
        // Where each number of the result comes from.
        let mut want = Vec::with_capacity(to.iter().product::<usize>() * size);
        for i in 0..to.iter().product::<usize>() {
            let (mut rest, mut at, mut step) = (i, 0, 1);
            for d in (0..to.len()).rev() {
                let c = rest % to[d];
                rest /= to[d];
                at += if from[d] == 1 { 0 } else { c * step };
                step *= from[d];
            }
            want.extend_from_slice(&given[at * size..][..size]);
        }
        let mut same = true;
        for _ in 0..3 {
            let out = be.execute_plan_with_graph_capture(&graph, &plan, &feed).unwrap().outputs;
            same &= out[&graph.outputs[0]] == want;
        }
        good &= same;
        // Sixteen in a row, so that sending and fetching don't count.
        let time = |times: usize| {
            let desc = TensorDesc::contiguous(from.clone(), dtype);
            let graph = Ops::record_multi(&[("x", desc)], store.as_ref(), |b, v| {
                let mut x = b.slice(v[0], 0, 0, from[0])?;
                for _ in 0..times {
                    let wide = b.expand(x, &to)?;
                    let axis = (0..to.len()).find(|d| from[*d] != to[*d]).unwrap();
                    x = b.reshape(b.slice(wide, axis, 0, 1)?, from.as_slice())?;
                }
                Ok(vec![x])
            })
            .unwrap();
            let mut be = LiveExecBackend::with_config(Arc::clone(&card), LiveBackendConfig::default());
            be.bind_weight_source(store.clone());
            let plan = compile_plan_for(&graph, &be, &budget).unwrap().primary().unwrap().clone();
            let feed: BTreeMap<_, _> = graph.inputs.iter().copied().zip([given.clone()]).collect();
            (0..5).map(|_| { let begun = Instant::now(); be.execute_plan_with_graph_capture(&graph, &plan, &feed).unwrap(); begun.elapsed().as_secs_f64() * 1e3 }).fold(f64::MAX, f64::min)
        };
        println!("REPEAT {from:?} -> {to:?} {dtype:?}: {}, {:.3} ms", if same { "the same bits" } else { "NOT THE SAME" }, (time(17) - time(1)) / 16.0);
    }
    println!("REPEAT {}", if good { "all good" } else { "SOMETHING IS WRONG" });
    std::process::exit(i32::from(!good));
}
