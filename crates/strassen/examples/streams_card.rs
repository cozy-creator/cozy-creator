//! On this check branch only: the kernels of the Preview's four streams on a card.
//!   streams_card parity    against the processor's reference, and the same bits from a recorded graph
//!   streams_card speed     one write into the streams at a film's rows
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use strassen::author::pipeline::compile_plan_for;
use strassen::author::{CheckpointWeightStore, Ops};
use strassen::engine::EngineConfig;
use strassen::exec::graph::{OpGraph, ValId};
use strassen::exec::{LiveBackendConfig, LiveExecBackend};
use strassen::prelude::{DType, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

const S: usize = 4;
const D: usize = 3072;
const WIDE: usize = 2560;

fn graph(store: &CheckpointWeightStore, rows: usize, writes: usize) -> OpGraph {
    let desc = |shape: &[usize], t: DType| TensorDesc::contiguous(shape.to_vec(), t);
    let inputs = [
        ("x", desc(&[rows, S, D], DType::Bf16)),
        ("gate", desc(&[rows, S], DType::F32)),
        ("mix", desc(&[rows, S, S], DType::F32)),
        ("up", desc(&[1, rows, WIDE], DType::Bf16)),
    ];
    Ops::record_multi(&inputs, store, |b, v| {
        let read = b.gated_stream_sum(v[0], v[1], 1.0)?;
        let mut x = v[0];
        for _ in 0..writes {
            x = b.mixed_stream_add(x, read, v[1], v[2], 2.0, 20)?;
        }
        Ok(vec![x, read, b.gated_stream_add(v[0], read, v[1], 2.0)?, b.clamped_swiglu_packed(v[3], true)?])
    })
    .unwrap()
}

fn feed(g: &OpGraph, rows: usize) -> BTreeMap<ValId, Vec<u8>> {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000.0 - 1.0
    };
    let half = |x: f32| ((x.to_bits() >> 16) as u16).to_le_bytes();
    // The clamp sits at 7, so the packed half goes past it on both sides.
    let x = (0..rows * S * D).flat_map(|_| half(2.0 * noise())).collect();
    let gate = (0..rows * S).flat_map(|_| (4.0 * noise()).to_le_bytes()).collect();
    let mix = (0..rows * S * S).flat_map(|_| (6.0 * noise()).to_le_bytes()).collect();
    let up = (0..rows * WIDE).flat_map(|_| half(12.0 * noise())).collect();
    g.inputs.iter().copied().zip([x, gate, mix, up]).collect()
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

fn run(engine: &Arc<Engine>, store: &Arc<CheckpointWeightStore>, g: &OpGraph, x: &BTreeMap<ValId, Vec<u8>>, times: usize) -> (Vec<Vec<Vec<u8>>>, Vec<f64>, u64) {
    let budget = HardwareBudget { usable_vram_bytes: 28 << 30, vram_cap_bytes: Some(28 << 30), steps: 8 };
    let config = LiveBackendConfig { enable_cuda_graphs: engine.is_cuda(), ..LiveBackendConfig::default() };
    let mut be = LiveExecBackend::with_config(Arc::clone(engine), config);
    be.bind_weight_source(store.clone());
    let plan = compile_plan_for(g, &be, &budget).unwrap().primary().unwrap().clone();
    println!("KERNEL {:?}", plan.arena.kernel_choices.iter().map(|k| k.kernel_id.as_str()).collect::<Vec<_>>());
    let (mut outs, mut took) = (Vec::new(), Vec::new());
    for _ in 0..times {
        let begun = Instant::now();
        let mut out = be.execute_plan_with_graph_capture(g, &plan, x).unwrap().outputs;
        took.push(begun.elapsed().as_secs_f64() * 1e3);
        outs.truncate(3);
        outs.push(g.outputs.iter().map(|o| out.remove(o).unwrap()).collect());
    }
    let s = be.stats();
    println!("GRAPHS {} recorded, {} replayed, {} in parts, {} declined", s.cuda_graph_captures, s.cuda_graph_replays, s.cuda_graphlet_replays, s.cuda_graph_fallbacks);
    (outs, took, s.cuda_graphlet_replays + s.cuda_graph_replays)
}

fn main() {
    // CARD_DRY=1: a walk through the program without a card.
    let dry = std::env::var_os("CARD_DRY").is_some();
    let card = if dry { Engine::cpu(SmArch::Sm120) } else { Engine::cuda(EngineConfig::default()).expect("a card with its kernels") };
    let store = Arc::new(CheckpointWeightStore::new());
    if std::env::args().nth(1).as_deref() == Some("parity") {
        let mut good = true;
        for rows in if dry { vec![3] } else { vec![1, 77, 1500] } {
            let g = graph(&store, rows, 1);
            let x = feed(&g, rows);
            let want = run(&Engine::cpu(SmArch::Sm89), &store, &g, &x, 1).0.remove(0);
            let (outs, _, replays) = run(&card, &store, &g, &x, 4);
            for (at, what) in ["mixed_stream_add", "gated_stream_sum", "gated_stream_add", "clamped_swiglu"].iter().enumerate() {
                let (off, all) = values(&outs[0][at]).iter().zip(values(&want[at])).fold((0.0_f64, 0.0_f64), |(d, n), (&a, b)| (d + f64::from(a - b).powi(2), n + f64::from(b).powi(2)));
                let error = (off / all).sqrt();
                let same = outs[1..].iter().all(|o| o[at] == outs[0][at]);
                let ok = error < 0.01 && same && (dry || replays > 0);
                good &= ok;
                println!("PARITY {what}, {rows} rows: {:.3} % from the reference, {replays} replays, the same bits: {same}, {}", 100.0 * error, if ok { "ok" } else { "WRONG" });
            }
        }
        println!("PARITY {}", if good { "ALL OK" } else { "WRONG" });
        std::process::exit(i32::from(!good));
    }
    let rows = if dry { 3 } else { 60_000 };
    let time = |writes: usize| {
        let g = graph(&store, rows, writes);
        let (_, mut took, _) = run(&card, &store, &g, &feed(&g, rows), if dry { 2 } else { 6 });
        took.remove(0);
        took.sort_by(f64::total_cmp);
        took[took.len() / 2]
    };
    // Sending and fetching take the same with one and with nine.
    println!("SPEED mixed_stream_add, {rows} rows: {:.2} ms", (time(9) - time(1)) / 8.0);
}
