//! On this check branch only: one expert layer on the card against the reference on the processor, with a bias for the choice, a bias of the router and a factor.
use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::author::{CheckpointWeightStore, Net};
use strassen::engine::EngineConfig;
use strassen::exec::graph::{CanonicalF32, OpGraph, WeightEncoding};
use strassen::exec::{LiveExecBackend, execute_plan};
use strassen::author::pipeline::compile_plan_for;
use strassen::prelude::{DType, FfnAct, Moe, MoeKeys, Router, RouterScore, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

const EXPERTS: usize = 64;
const DIM: usize = 256;

fn noise(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn bf16(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

fn store(wide: bool) -> Arc<CheckpointWeightStore> {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let router: Vec<f32> = (0..EXPERTS * DIM).map(|_| (noise(&mut seed) % 2001) as f32 / 8000.0 - 0.125).collect();
    store.insert_f32("model", "gate.weight", [EXPERTS, DIM], &router).unwrap();
    for (name, most) in [("gate.bias", 0.5_f32), ("expert_bias", 0.4)] {
        // Numbers that 16 bits hold exactly, so both widths have to give the same.
        let bias: Vec<f32> = (0..EXPERTS).map(|_| (noise(&mut seed) % 65) as f32 / 64.0 * most - most / 2.0).map(|v| f32::from_bits(v.to_bits() & 0xffff_0000)).collect();
        if wide {
            store.insert_f32("model", name, [EXPERTS], &bias).unwrap();
        } else {
            store.insert_bytes("model", name, vec![EXPERTS], WeightEncoding::Bf16, bias.iter().flat_map(|&v| bf16(v)).collect()).unwrap();
        }
    }
    let (q4, q6) = ((WeightEncoding::GgmlQ4K, 144, &[0, 2][..]), (WeightEncoding::GgmlQ6K, 210, &[208][..]));
    for (name, (encoding, block, scales)) in [("up", q4), ("gated", q4), ("down", q6)] {
        let mut bytes: Vec<u8> = (0..EXPERTS * DIM * block).map(|_| noise(&mut seed) as u8).collect();
        for b in bytes.chunks_exact_mut(block) {
            for &at in scales {
                b[at..at + 2].copy_from_slice(&0x1019_u16.to_le_bytes());
            }
        }
        store.insert_bytes("model", format!("{name}.weight"), vec![EXPERTS, DIM, DIM], encoding, bytes).unwrap();
    }
    store
}

fn graph(store: &CheckpointWeightStore, tokens: usize, biased: bool, scale: f32) -> OpGraph {
    let keys = MoeKeys {
        router: "gate".into(),
        expert_prefix: "experts".into(),
        shared_prefix: None,
        gate_proj: "gated".into(),
        up_proj: "up".into(),
        down_proj: "down".into(),
        packed_experts: true,
        pick_bias: biased.then(|| "expert_bias".into()),
    };
    let router = Router { score: RouterScore::Sigmoid, scale: CanonicalF32::new(scale), ..Router::default() };
    let moe = Moe { experts: EXPERTS, top_k: 6, shared: 0, hidden: DIM, act: FfnAct::SwiGlu, router, keys };
    Net::record(&[("x", TensorDesc::contiguous(vec![1, tokens, DIM], DType::F32))], store, |net, xs| net.moe("", xs[0], &moe)).unwrap()
}

fn main() {
    let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: Some(1 << 30), pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    let card = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let mut wrong = 0;
    for tokens in [6, 300] {
        let mut seed = 77;
        let x: Vec<u8> = (0..tokens * DIM).flat_map(|_| ((noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
        let run = |engine: &Arc<Engine>, wide: bool, biased: bool, scale: f32| -> Vec<f32> {
            let store = store(wide);
            let g = graph(&store, tokens, biased, scale);
            let mut be = LiveExecBackend::new(Arc::clone(engine));
            be.bind_weight_source(store);
            let plan = compile_plan_for(&g, &be, &budget).unwrap().primary().unwrap().clone();
            let out = execute_plan(&g, &plan, &mut be, &BTreeMap::from([(g.inputs[0], x.clone())])).unwrap();
            out.outputs[&g.outputs[0]].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let cpu = Engine::cpu(SmArch::Sm89);
        let far = |a: &[f32], b: &[f32]| {
            let (d, n) = a.iter().zip(b).fold((0.0_f64, 0.0_f64), |(d, n), (&a, &b)| (d + f64::from(a - b).powi(2), n + f64::from(b).powi(2)));
            (d / n).sqrt()
        };
        for (biased, scale) in [(false, 1.0), (true, 1.0), (true, 5.16)] {
            let want = run(&cpu, true, biased, scale);
            for wide in [true, false] {
                let got = run(&card, wide, biased, scale);
                let error = far(&got, &want);
                // The products round their inputs to 8 bits, the reference doesn't: about 1 %. Another expert would be far more.
                let ok = error < 0.03;
                wrong += usize::from(!ok);
                println!("MOE {tokens} tokens, bias {biased}, factor {scale}, bias in {} bits: {:.3} % from the reference {}", if wide { 32 } else { 16 }, 100.0 * error, if ok { "ok" } else { "WRONG" });
            }
        }
        let (plain, biased, scaled) = (run(&cpu, true, false, 1.0), run(&cpu, true, true, 1.0), run(&card, true, true, 5.16));
        println!("MOE {tokens} tokens: the bias alone changes {:.1} %, the factor {:.1} %", 100.0 * far(&biased, &plain), 100.0 * far(&scaled, &biased));
    }
    println!("MOE {}", if wrong == 0 { "ALL OK" } else { "WRONG" });
    std::process::exit(i32::from(wrong > 0));
}
