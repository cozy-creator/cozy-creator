//! On this check branch only: 8-bit attention with a learned sink per head and fewer key heads, on a card.
//!   attention_card parity    against the processor's reference, and the same bits from a recorded graph
//!   attention_card speed     one layer of the Flagship's attention at a film's rows
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use strassen::author::CheckpointWeightStore;
use strassen::author::pipeline::compile_plan_for;
use strassen::engine::EngineConfig;
use strassen::exec::graph::{AttentionMask, AttentionParams, AttnBiasKind, AttnExtraMeta, OpGraph, OpKind, OperandQuantMask, PrecisionReq};
use strassen::exec::{GraphBuilder, LiveBackendConfig, LiveExecBackend};
use strassen::prelude::{DType, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

const DIM: usize = 128;

/// The sink: so many empty keys in front, each with an equal share of it. The kernel rounds the weights of 128 keys together, so in one
/// place it would take the precision from its neighbours.
const SINK: usize = 128;

fn keys(rows: usize) -> usize {
    SINK + rows
}

/// `layers` attentions one after another, each with the last one's result as its queries.
fn graph(rows: usize, heads: usize, kv_heads: usize, quantized: bool, layers: usize) -> OpGraph {
    let mut b = GraphBuilder::new();
    let bf16 = |shape: Vec<usize>| TensorDesc::contiguous(shape, DType::Bf16);
    let (q, kv) = (bf16(vec![1, rows, heads, DIM]), bf16(vec![1, keys(rows), kv_heads, DIM]));
    let bias = TensorDesc::contiguous(vec![1, heads, 1, keys(rows)], DType::F32);
    let inputs = vec![b.input("q", q.clone()), b.input("k", kv.clone()), b.input("v", kv), b.input("bias", bias)];
    let params = AttentionParams { heads, kv_heads, head_dim: DIM, mask: AttentionMask::Dense, scale: None };
    let extra = AttnExtraMeta { q_segments: vec![], k_segments: vec![], key_len_input: None, bias_input: Some((3, AttnBiasKind::Key)) };
    let exact = PrecisionReq::exact_dense();
    let precision = if quantized { exact.with_operand_quant(OperandQuantMask::INT8) } else { exact };
    let mut out = inputs[0];
    for layer in 0..layers {
        let op = OpKind::MaskedAttention { params: params.clone(), extra: extra.clone() };
        let ins = vec![out, inputs[1], inputs[2], inputs[3]];
        out = b.push_op(format!("attn{layer}"), op, ins, vec![(format!("out{layer}"), q.clone())], precision, &[], &[])[0];
    }
    b.mark_output(out);
    b.finish().unwrap()
}

fn noise(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed % 20001) as f32 / 10000.0 - 1.0
}

/// Queries and keys of length about 1 a number, values, and a sink that takes a fair share. The first keys and values are zeros.
fn feed(graph: &OpGraph, rows: usize, heads: usize, kv_heads: usize) -> BTreeMap<strassen::exec::graph::ValId, Vec<u8>> {
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let mut some = |n: usize, size: f32| -> Vec<u8> { (0..n).flat_map(|_| (((noise(&mut seed) * size).to_bits() >> 16) as u16).to_le_bytes()).collect() };
    let q = some(rows * heads * DIM, 1.7);
    let empty = vec![0; SINK * kv_heads * DIM * 2];
    let (k, v) = ([empty.clone(), some(rows * kv_heads * DIM, 1.7)].concat(), [empty, some(rows * kv_heads * DIM, 1.0)].concat());
    let bias = (0..heads).flat_map(|h| (0..keys(rows)).map(move |key| if key < SINK { (rows as f32 / SINK as f32).ln() - 1.0 + h as f32 / heads as f32 } else { 0.0 })).flat_map(f32::to_le_bytes).collect();
    graph.inputs.iter().copied().zip([q, k, v, bias]).collect()
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect()
}

fn budget() -> HardwareBudget {
    let room = 28 << 30;
    HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 8 }
}

fn run(engine: &Arc<Engine>, g: &OpGraph, x: &BTreeMap<strassen::exec::graph::ValId, Vec<u8>>, times: usize) -> (Vec<Vec<u8>>, Vec<f64>, u64) {
    let config = LiveBackendConfig { enable_cuda_graphs: engine.is_cuda(), ..LiveBackendConfig::default() };
    let mut be = LiveExecBackend::with_config(Arc::clone(engine), config);
    be.bind_weight_source(Arc::new(CheckpointWeightStore::new()));
    let plan = compile_plan_for(g, &be, &budget()).unwrap().primary().unwrap().clone();
    println!("KERNEL {} peak {:.2} GiB", plan.arena.kernel_choices[0].kernel_id, plan.peak_total_vram_bytes as f64 / f64::from(1 << 30));
    let (mut outs, mut took) = (Vec::new(), Vec::new());
    for _ in 0..times {
        let begun = Instant::now();
        outs.push(be.execute_plan_with_graph_capture(g, &plan, x).unwrap().outputs.remove(&g.outputs[0]).unwrap());
        took.push(begun.elapsed().as_secs_f64() * 1e3);
        if outs.len() > 4 {
            outs.pop();
        }
    }
    let s = be.stats();
    println!("GRAPHS {} recorded, {} replayed, {} in parts, {} declined", s.cuda_graph_captures, s.cuda_graph_replays, s.cuda_graphlet_replays, s.cuda_graph_fallbacks);
    (outs, took, s.cuda_graphlet_replays + s.cuda_graph_replays)
}

fn main() {
    // CARD_DRY=1: a walk through the program without a card.
    let dry = std::env::var_os("CARD_DRY").is_some();
    let card = if dry { Engine::cpu(SmArch::Sm120) } else { Engine::cuda(EngineConfig::default()).expect("a card with its kernels") };
    let what = std::env::args().nth(1).unwrap_or_default();
    if what == "parity" {
        let cpu = Engine::cpu(SmArch::Sm89);
        let mut good = true;
        // Fewer keys than the kernel packs a bias for, and more; heads as in the Flagship and all with keys of their own.
        for (rows, heads, kv_heads) in if dry { vec![(150, 4, 2)] } else { vec![(700, 16, 2), (1100, 8, 1), (1500, 8, 8)] } {
            let x = feed(&graph(rows, heads, kv_heads, true, 1), rows, heads, kv_heads);
            let want = values(&run(&cpu, &graph(rows, heads, kv_heads, false, 1), &x, 1).0[0]);
            let (outs, _, graphs) = run(&card, &graph(rows, heads, kv_heads, !dry, 1), &x, 4);
            let (off, all) = values(&outs[0]).iter().zip(&want).fold((0.0_f64, 0.0_f64), |(d, n), (&a, &b)| (d + f64::from(a - b).powi(2), n + f64::from(b).powi(2)));
            let replay = outs[1..].iter().flat_map(|o| values(o).into_iter().zip(values(&outs[0]))).fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
            let error = (off / all).sqrt();
            let ok = error < 0.05 && replay == 0.0 && (graphs > 0 || dry);
            good &= ok;
            println!("PARITY {rows} rows, {heads} on {kv_heads} heads: {:.2} % from the reference, graph_max_abs_diff = {replay:?}, {graphs} replays {}", 100.0 * error, if ok { "ok" } else { "WRONG" });
        }
        println!("PARITY {}", if good { "ALL OK" } else { "WRONG" });
        std::process::exit(i32::from(!good));
    }
    for rows in [32_583] {
        let time = |layers: usize| {
            let g = graph(rows, 64, 8, true, layers);
            let (_, mut took, _) = run(&card, &g, &feed(&g, rows, 64, 8), 6);
            took.drain(..2);
            took.sort_by(f64::total_cmp);
            took[took.len() / 2]
        };
        // Sending and fetching take the same with one and with three.
        let ms = (time(3) - time(1)) / 2.0;
        let tera = 4.0 * (rows * rows * 64 * DIM) as f64 / 1e12;
        println!("SPEED {rows} rows, 64 on 8 heads: {ms:.1} ms, {:.0} TFLOP/s, 40 layers {:.1} s", tera / ms * 1e3, ms * 0.04);
    }
}
