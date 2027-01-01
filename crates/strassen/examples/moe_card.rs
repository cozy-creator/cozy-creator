//! On this check branch only: the product for experts in 8 and 4 bits on a card.
//!   moe_card parity    against the reference on the processor, and the same bits again from a recorded graph
//!   moe_card speed     one head of MAGI-2 with a whole film's rows; a layer's time is that of three layers less that of one, halved
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use strassen::author::pipeline::compile_plan_for;
use strassen::author::{CheckpointWeightStore, Net};
use strassen::engine::EngineConfig;
use strassen::exec::graph::{CanonicalF32, OpGraph, WeightEncoding};
use strassen::exec::{LiveBackendConfig, LiveExecBackend, execute_plan};
use strassen::prelude::{DType, FfnAct, Moe, MoeKeys, Router, RouterScore, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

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

const LEVELS: [f32; 16] = [
    -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720, 0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953,
    0.794876, 0.980671,
];

/// Random values in the format's own bytes; the reference reads the same.
fn weight(encoding: WeightEncoding, rows: usize, cols: usize, size: f32, seed: &mut u64) -> Vec<u8> {
    let layout = encoding.quant_layout(&[rows, cols]).unwrap();
    let mut out = vec![0_u8; layout.bytes as usize];
    let fill = |out: &mut [u8], seed: &mut u64| out.chunks_mut(8).for_each(|c| c.copy_from_slice(&noise(seed).to_le_bytes()[..c.len()]));
    for part in layout.parts() {
        let to = &mut out[part.offset as usize..(part.offset + part.bytes) as usize];
        match part.role {
            "scale" => to.chunks_exact_mut(4).for_each(|c| c.copy_from_slice(&(size / 127.0 * (0.5 + (noise(seed) % 100) as f32 / 100.0)).to_le_bytes())),
            // E4M3 of 32 to 120: with the levels, values within INT8.
            "group_scale" => to.iter_mut().for_each(|b| *b = 0x60 + (noise(seed) % 16) as u8),
            "codebook" => to.chunks_exact_mut(4).zip(LEVELS).for_each(|(c, l)| c.copy_from_slice(&l.to_le_bytes())),
            _ => fill(to, seed),
        }
    }
    // INT8 has no -128.
    if encoding == WeightEncoding::Int8 {
        out[..rows * cols].iter_mut().filter(|b| **b == 0x80).for_each(|b| *b = 0x81);
    }
    out
}

fn store(head: &Head, encoding: WeightEncoding, layers: usize) -> Arc<CheckpointWeightStore> {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let (e, d, w) = (head.experts, head.dim, head.wide);
    for layer in 0..layers {
        let router: Vec<f32> = (0..e * d).map(|_| (noise(&mut seed) % 2001) as f32 / 8000.0 - 0.125).collect();
        let bias: Vec<f32> = (0..e).map(|_| (noise(&mut seed) % 65) as f32 / 160.0 - 0.2).collect();
        store.insert_f32("model", format!("l{layer}.gate.weight"), [e, d], &router).unwrap();
        store.insert_f32("model", format!("l{layer}.expert_bias"), [e], &bias).unwrap();
        for (name, rows, cols) in [("gated", w, d), ("up", w, d), ("down", d, w)] {
            let bytes = weight(encoding, e * rows, cols, 0.15, &mut seed);
            store.insert_bytes("model", format!("l{layer}.{name}.weight"), vec![e, rows, cols], encoding, bytes).unwrap();
        }
    }
    store
}

fn graph(store: &CheckpointWeightStore, head: &Head, tokens: usize, layers: usize, read: usize) -> OpGraph {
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
    let moe = Moe { experts: head.experts, top_k: head.picks, shared: 0, hidden: head.wide, act: FfnAct::SwiGlu7, router, keys };
    Net::record(&[("x", TensorDesc::contiguous(vec![1, tokens, head.dim], DType::Bf16))], store, |net, xs| {
        let mut sum = net.moe("l0", xs[0], &moe)?;
        for layer in 1..layers {
            sum = net.add(sum, net.moe(&format!("l{layer}"), xs[0], &moe)?)?;
        }
        net.slice(sum, 1, 0, read)
    })
    .unwrap()
}

fn input(tokens: usize, dim: usize) -> Vec<u8> {
    let mut seed = 77;
    (0..tokens * dim).flat_map(|_| ((((noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn dry() -> bool {
    std::env::var_os("CARD_DRY").is_some()
}

fn budget(room: u64) -> HardwareBudget {
    HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 8 }
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

fn parity(card: &Arc<Engine>) -> bool {
    let cpu = Engine::cpu(SmArch::Sm89);
    let mut good = true;
    let heads = [
        Head { name: "Preview's shape, 64 experts", experts: 64, dim: 256, wide: 1280, picks: 6 },
        Head { name: "Flagship's shape, 16 experts", experts: 16, dim: 512, wide: 2048, picks: 8 },
        Head { name: "a Preview head, all 256 experts", experts: 256, dim: 256, wide: 1280, picks: 6 },
        Head { name: "a Flagship head, all 256 experts", experts: 256, dim: 512, wide: 2048, picks: 8 },
    ];
    for head in &heads {
        for encoding in [WeightEncoding::Int8, WeightEncoding::W4a8] {
            let store = store(head, encoding, 1);
            // A token alone, some, and more than go through in one part.
            for tokens in if head.experts == 256 { vec![if dry() { 9 } else { 1500 }] } else if encoding == WeightEncoding::Int8 { vec![77] } else { vec![1, head.experts * 896 / head.picks + 500] } {
                let g = graph(&store, head, tokens, 1, tokens);
                let x = BTreeMap::from([(g.inputs[0], input(tokens, head.dim))]);
                let run = |engine: &Arc<Engine>, times: usize| {
                    let config = LiveBackendConfig { enable_cuda_graphs: engine.is_cuda(), ..LiveBackendConfig::default() };
                    let mut be = LiveExecBackend::with_config(Arc::clone(engine), config);
                    be.bind_weight_source(store.clone());
                    let plan = compile_plan_for(&g, &be, &budget(6 << 30)).unwrap().primary().unwrap().clone();
                    let outs: Vec<Vec<u8>> = (0..times).map(|_| be.execute_plan_with_graph_capture(&g, &plan, &x).unwrap().outputs.remove(&g.outputs[0]).unwrap()).collect();
                    let s = be.stats();
                    if engine.is_cuda() {
                        println!("GRAPHS {} recorded, {} replayed, {} in parts, {} declined", s.cuda_graph_captures, s.cuda_graph_replays, s.cuda_graphlet_replays, s.cuda_graph_fallbacks);
                    }
                    (outs, s.cuda_graphlet_replays + s.cuda_graph_replays)
                };
                let want = values(&run(&cpu, 1).0[0]);
                let (outs, graphs) = run(card, 4);
                let (off, all) = values(&outs[0]).iter().zip(&want).fold((0.0_f64, 0.0_f64), |(d, n), (&a, &b)| (d + f64::from(a - b).powi(2), n + f64::from(b).powi(2)));
                let error = (off / all).sqrt();
                let replay = outs[1..].iter().flat_map(|o| values(o).into_iter().zip(values(&outs[0]))).fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
                let ok = error < 0.02 && replay == 0.0 && (graphs > 0 || dry());
                good &= ok;
                println!(
                    "PARITY {}, {encoding}, {tokens} tokens: {:.3} % from the reference, graph_max_abs_diff = {replay:?} in 3 more runs, {graphs} replays {}",
                    head.name, 100.0 * error, if ok { "ok" } else { "WRONG" }
                );
            }
        }
    }
    good
}

fn speed(card: &Arc<Engine>) {
    let heads = [
        (Head { name: "Flagship", experts: 256, dim: 512, wide: 2048, picks: 8 }, [28_664, 114_656]),
        (Head { name: "Preview", experts: 256, dim: 256, wide: 1280, picks: 6 }, [29_333, 117_333]),
    ];
    for (head, counts) in &heads {
        for encoding in [WeightEncoding::Int8, WeightEncoding::W4a8] {
            let store = store(head, encoding, 3);
            for &tokens in counts {
                let rows = if dry() { 9 } else { tokens };
                let run = |layers: usize| -> Result<(f64, f64), String> {
                    let g = graph(&store, head, rows, layers, 8);
                    let mut be = LiveExecBackend::new(Arc::clone(card));
                    be.bind_weight_source(store.clone());
                    let plan = compile_plan_for(&g, &be, &budget(28 << 30)).map_err(|e| e.to_string())?.primary().map_err(|e| e.to_string())?.clone();
                    let inputs = BTreeMap::from([(g.inputs[0], input(rows, head.dim))]);
                    let mut took = Vec::new();
                    for _ in 0..12 {
                        let begun = Instant::now();
                        execute_plan(&g, &plan, &mut be, &inputs).map_err(|e| e.to_string())?;
                        took.push(begun.elapsed().as_secs_f64() * 1e3);
                    }
                    let mut later = took.split_off(3);
                    later.sort_by(f64::total_cmp);
                    Ok((later[later.len() / 2], plan.peak_total_vram_bytes as f64 / f64::from(1 << 30)))
                };
                match (run(1), run(3)) {
                    (Ok(one), Ok(three)) => {
                        let ms = (three.0 - one.0) / 2.0;
                        let tera = 2.0 * (tokens * head.picks * 3 * head.dim * head.wide) as f64 / 1e12;
                        println!("SPEED {} {encoding}, {tokens} tokens: {ms:.2} ms a head, {:.0} TFLOP/s (peak {:.1} GiB with one, {:.1} with three)", head.name, tera / ms * 1e3, one.1, three.1);
                    }
                    (one, three) => println!("SPEED {} {encoding}, {tokens} tokens: no: {:?} {:?}", head.name, one.err(), three.err()),
                }
            }
        }
    }
}

/// Milliseconds of each launch in one head, waiting after each: `MOE_STAGES=1 moe_card stages`.
fn stages(card: &Arc<Engine>) {
    use strassen::exec::cuda_backend::moe_int8::LAPS;
    let heads = [
        (Head { name: "Flagship", experts: 256, dim: 512, wide: 2048, picks: 8 }, 114_656),
        (Head { name: "Preview", experts: 256, dim: 256, wide: 1280, picks: 6 }, 117_333),
    ];
    for (head, tokens) in &heads {
        let rows = if dry() { 9 } else { *tokens };
        let store = store(head, WeightEncoding::W4a8, 1);
        let g = graph(&store, head, rows, 1, 8);
        let mut be = LiveExecBackend::new(Arc::clone(card));
        be.bind_weight_source(store.clone());
        let plan = compile_plan_for(&g, &be, &budget(28 << 30)).unwrap().primary().unwrap().clone();
        let inputs = BTreeMap::from([(g.inputs[0], input(rows, head.dim))]);
        for i in 0..13 {
            if i == 3 {
                LAPS.lock().unwrap().clear();
            }
            execute_plan(&g, &plan, &mut be, &inputs).unwrap();
        }
        let laps = LAPS.lock().unwrap().clone();
        println!("STAGES {} w4a8, {tokens} tokens: {:.2} ms in all", head.name, laps.iter().map(|l| l.1).sum::<f64>() / 10.0);
        if dry() {
            println!("STAGES   gate and up: none without a card");
        }
        laps.iter().for_each(|(name, ms)| println!("STAGES   {name}: {:.2} ms", ms / 10.0));
    }
}

fn main() {
    // CARD_DRY=1: a walk through the program without a card.
    let card = if dry() { Engine::cpu(SmArch::Sm120) } else { Engine::cuda(EngineConfig::default()).expect("a card with its kernels") };
    match std::env::args().nth(1).as_deref() {
        Some("parity") => {
            let good = parity(&card);
            println!("PARITY {}", if good { "ALL OK" } else { "WRONG" });
            std::process::exit(i32::from(!good));
        }
        Some("speed") => speed(&card),
        Some("stages") => stages(&card),
        _ => println!("moe_card parity | speed"),
    }
}
