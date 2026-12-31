//! On this check branch only: how fast one head of MAGI-2's experts goes through `Moe` with ggml's kernels as they are.
//!   moe_speed [cpu]    `cpu`: tiny shapes on the processor, to see that it runs
//! A layer's time is the difference between a graph with three layers and one with one, so that copies to and from the card count for nothing.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use strassen::author::pipeline::compile_plan_for;
use strassen::author::{CheckpointWeightStore, Net};
use strassen::engine::EngineConfig;
use strassen::exec::graph::{CanonicalF32, OpGraph, WeightEncoding};
use strassen::exec::{LiveExecBackend, execute_plan};
use strassen::prelude::{DType, FfnAct, Moe, MoeKeys, Router, RouterScore, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

const LAYERS: usize = 3;

struct Head {
    name: &'static str,
    experts: usize,
    dim: usize,
    wide: usize,
    picks: usize,
}

fn noise(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// (bytes a block, values a block, where its 16-bit scales are)
fn block(encoding: WeightEncoding) -> (usize, usize, &'static [usize]) {
    match encoding {
        WeightEncoding::GgmlQ8_0 => (34, 32, &[0]),
        WeightEncoding::GgmlQ4K => (144, 256, &[0, 2]),
        _ => unreachable!(),
    }
}

fn store(head: &Head, encoding: WeightEncoding) -> Arc<CheckpointWeightStore> {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let (e, d, w) = (head.experts, head.dim, head.wide);
    for layer in 0..LAYERS {
        let router: Vec<f32> = (0..e * d).map(|_| (noise(&mut seed) % 2001) as f32 / 8000.0 - 0.125).collect();
        store.insert_f32("model", format!("l{layer}.gate.weight"), [e, d], &router).unwrap();
        store.insert_f32("model", format!("l{layer}.expert_bias"), [e], &vec![0.0; e]).unwrap();
        for (name, rows, cols) in [("gated", w, d), ("up", w, d), ("down", d, w)] {
            let (bytes, values, scales) = block(encoding);
            let mut all = Vec::with_capacity(e * rows * cols / values * bytes);
            while all.len() < e * rows * cols / values * bytes {
                all.extend_from_slice(&noise(&mut seed).to_le_bytes());
            }
            all.truncate(e * rows * cols / values * bytes);
            for b in all.chunks_exact_mut(bytes) {
                for &at in scales {
                    b[at..at + 2].copy_from_slice(&0x1019_u16.to_le_bytes());
                }
            }
            store.insert_bytes("model", format!("l{layer}.{name}.weight"), vec![e, rows, cols], encoding, all).unwrap();
        }
    }
    store
}

fn graph(store: &CheckpointWeightStore, head: &Head, tokens: usize, layers: usize, act: FfnAct) -> OpGraph {
    let keys = MoeKeys {
        router: "gate".into(),
        expert_prefix: "experts".into(),
        shared_prefix: None,
        gate_proj: "gated".into(),
        up_proj: "up".into(),
        down_proj: "down".into(),
        packed_experts: true,
        pick_bias: Some("expert_bias".into()),
    };
    let router = Router { score: RouterScore::Sigmoid, scale: CanonicalF32::new(5.16), ..Router::default() };
    let moe = Moe { experts: head.experts, top_k: head.picks, shared: 0, hidden: head.wide, act, router, keys };
    let x = TensorDesc::contiguous(vec![1, tokens, head.dim], DType::Bf16);
    Net::record(&[("x", x)], store, |net, xs| {
        // Each layer reads the same rows, so that all pick as evenly; a few rows of the sum are read back.
        let mut sum = net.moe("l0", xs[0], &moe)?;
        for layer in 1..layers {
            sum = net.add(sum, net.moe(&format!("l{layer}"), xs[0], &moe)?)?;
        }
        net.slice(sum, 1, 0, 8)
    })
    .unwrap()
}

fn main() {
    let cpu = std::env::args().any(|a| a == "cpu");
    let heads = if cpu {
        vec![(Head { name: "tiny", experts: 16, dim: 256, wide: 256, picks: 2 }, vec![12])]
    } else {
        vec![
            (Head { name: "Flagship", experts: 256, dim: 512, wide: 2048, picks: 8 }, vec![28_664, 57_328, 114_656]),
            (Head { name: "Preview", experts: 256, dim: 256, wide: 1280, picks: 6 }, vec![29_333, 58_666, 117_333]),
        ]
    };
    let engine = if cpu { Engine::cpu(SmArch::Sm89) } else { Engine::cuda(EngineConfig::default()).expect("a card with its kernels") };
    let room = if cpu { 1 << 30 } else { 30 << 30 };
    let budget = HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), pcie_h2d_gbps: 25.0, steps: 8, block_compute_ms_hint: 1.0 };
    for (head, counts) in &heads {
        for encoding in [WeightEncoding::GgmlQ8_0, WeightEncoding::GgmlQ4K] {
            let store = store(head, encoding);
            // SwiGLU is part of ggml's product. MAGI-2's own activation isn't, so gate and up are two products and it comes after them, as GEGLU does here.
            for (&tokens, act) in counts.iter().flat_map(|n| [(n, FfnAct::GeGlu), (n, FfnAct::SwiGlu)]) {
                let mut seed = 77;
                let x: Vec<u8> = (0..tokens * head.dim)
                    .flat_map(|_| (((((noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0).to_bits()) >> 16) as u16).to_le_bytes())
                    .collect();
                let run = |layers: usize| -> Result<(f64, f64, f64), String> {
                    let g = graph(&store, head, tokens, layers, act);
                    let mut be = LiveExecBackend::new(Arc::clone(&engine));
                    be.bind_weight_source(store.clone());
                    let ladder = compile_plan_for(&g, &be, &budget).map_err(|e| e.to_string())?;
                    let plan = ladder.primary().map_err(|e| e.to_string())?.clone();
                    let inputs = BTreeMap::from([(g.inputs[0], x.clone())]);
                    let mut took = Vec::new();
                    for _ in 0..if cpu { 2 } else { 12 } {
                        let begun = Instant::now();
                        execute_plan(&g, &plan, &mut be, &inputs).map_err(|e| e.to_string())?;
                        took.push(begun.elapsed().as_secs_f64() * 1e3);
                    }
                    let mut later = took.split_off(took.len().min(4) / 2);
                    later.sort_by(f64::total_cmp);
                    Ok((later[later.len() / 2], later[0], plan.peak_total_vram_bytes as f64 / f64::from(1 << 30)))
                };
                match (run(1), run(LAYERS)) {
                    (Ok(one), Ok(all)) => {
                        let ms = (all.0 - one.0) / (LAYERS - 1) as f64;
                        let tera = 2.0 * (tokens * head.picks * 3 * head.dim * head.wide) as f64 / 1e12;
                        println!(
                            "SPEED {} {encoding:?} {act:?}, {tokens} tokens, {} rows an expert: {ms:.2} ms a layer, {:.0} TFLOP/s (one layer {:.2} ms, {LAYERS} layers {:.2}, fastest {:.2} and {:.2}; peak {:.1} and {:.1} GiB)",
                            head.name, tokens * head.picks / head.experts, tera / ms * 1e3, one.0, all.0, one.1, all.1, one.2, all.2
                        );
                    }
                    (one, all) => println!("SPEED {} {encoding:?} {act:?}, {tokens} tokens: no: {:?} {:?}", head.name, one.err(), all.err()),
                }
            }
        }
    }
    println!("SPEED THROUGH");
}
