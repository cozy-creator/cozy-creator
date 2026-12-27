//! What an encoder makes of a text doesn't depend on the plan it got (`cr-699`): none of its plans merges steps, and on a
//! card each makes the same bits.
use std::sync::Arc;

use crate::author::net::Net;
use crate::author::weights::CheckpointWeightStore;
use crate::exec::adapter_cache::encode_int8_convrot_packed;
use crate::exec::check::verify_schedule;
use crate::exec::graph::{AttentionMask, DType, OpGraph, PadRows, PrecisionReq, TensorDesc, WeightEncoding};
use crate::exec::planner::{ResidencyMode, VmmHandleRole};
use crate::exec::schedule_opt::ScheduleOptPlan;
use crate::exec::schedule_opt::tests::compile_cuda_ladder;
use crate::toolkit::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

const WIDTH: usize = 512;
const INNER: usize = 1024;
const HEAD: usize = 64;
const HEADS: usize = 8;
const KV_HEADS: usize = 2;
const BLOCKS: usize = 6;
/// Rows, and how many of them hold text: the rest are padding. Up to 8 rows go through other kernels than more do.
const ROWS: [(usize, usize); 4] = [(6, 6), (61, 61), (204, 204), (80, 61)];

fn numbers(count: usize, seed: u32) -> Vec<f32> {
    (0..count as u32).map(|i| ((i + 1).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8) as f32 / (1 << 23) as f32 - 1.0).collect()
}

fn q8_0(weights: &[f32]) -> Vec<u8> {
    let blocks = weights.as_chunks::<32>().0.iter();
    blocks
        .flat_map(|block| {
            let scale = block.iter().fold(0.0_f32, |most, number| most.max(number.abs())) / 127.0;
            let rounded = block.map(|number| (number / scale).round() as i8 as u8);
            crate::adapter::f32_to_f16_bits(scale).to_le_bytes().into_iter().chain(rounded)
        })
        .collect()
}

fn weights(quantized: WeightEncoding, norms: WeightEncoding) -> Arc<CheckpointWeightStore> {
    let store = Arc::new(CheckpointWeightStore::new());
    let norm = |key: String, width: usize, seed: u32| {
        let weight: Vec<f32> = numbers(width, seed).iter().map(|number| bf16_bits_to_f32(f32_to_bf16_bits(1.0 + number / 2.0))).collect();
        match norms {
            WeightEncoding::F32 => store.insert_f32("llm", key, [width], &weight).unwrap(),
            _ => store.insert_bf16("llm", key, [width], &weight).unwrap(),
        };
    };
    for block in 0..BLOCKS {
        for (at, (name, width)) in [("attn_norm", WIDTH), ("ffn_norm", WIDTH), ("attn_q_norm", HEAD), ("attn_k_norm", HEAD)].into_iter().enumerate() {
            norm(format!("blk.{block}.{name}.weight"), width, (10 * block + at) as u32);
        }
        let linears = [
            ("attn_q", HEADS * HEAD, WIDTH), ("attn_k", KV_HEADS * HEAD, WIDTH), ("attn_v", KV_HEADS * HEAD, WIDTH), ("attn_output", WIDTH, HEADS * HEAD),
            ("ffn_gate", INNER, WIDTH), ("ffn_up", INNER, WIDTH), ("ffn_down", WIDTH, INNER),
        ];
        for (at, (name, outs, ins)) in linears.into_iter().enumerate() {
            let weight: Vec<f32> = numbers(outs * ins, (100 * block + at) as u32).iter().map(|number| number / 16.0).collect();
            let bytes = if quantized == WeightEncoding::Int8 { encode_int8_convrot_packed(&weight, outs, ins).unwrap() } else { q8_0(&weight) };
            store.insert_bytes("llm", format!("blk.{block}.{name}.weight"), [outs, ins], quantized, bytes).unwrap();
        }
    }
    norm("output_norm.weight".to_owned(), WIDTH, 7);
    store
}

fn encoder((rows, text): (usize, usize), weights: &CheckpointWeightStore) -> OpGraph {
    let of = |shape: &[usize], dtype| TensorDesc::contiguous(shape.to_vec(), dtype);
    let inputs = [("x", of(&[1, rows, WIDTH], DType::Bf16)), ("places", of(&[rows], DType::I32)), ("count", of(&[], DType::I64))];
    let pads = if text < rows { PadRows::Alike } else { PadRows::Zero };
    Net::record_with_slot("llm", &inputs, weights, |net, xs| {
        let mut x = xs[0];
        for block in 0..BLOCKS {
            x = net.block(block, "blk", |net| {
                let normed = net.rms_norm_weighted("attn_norm", x, 1e-6)?;
                let split = |name: &str, heads: usize| net.reshape(net.linear(name, normed, heads * HEAD)?, [1, rows, heads, HEAD]);
                let placed = |name: &str, x| net.rope_pos_sections(net.rms_norm_weighted(name, x, 1e-6)?, xs[1], HEAD, false, 1e6, [0; 4]);
                let (q, k, v) = (split("attn_q", HEADS)?, split("attn_k", KV_HEADS)?, split("attn_v", KV_HEADS)?);
                let (q, k) = (placed("attn_q_norm", q)?, placed("attn_k_norm", k)?);
                let seen = net.kv_attention(
                    "kv_attn", q, Some(k), Some(v), None, None, None, xs[2], None, None, false, HEADS, KV_HEADS, HEAD, AttentionMask::Causal, None, None, None, 0, 0, pads,
                    Some(PrecisionReq::exact_dense()),
                )?;
                let x = net.add(x, net.linear("attn_output", net.reshape(seen, [1, rows, HEADS * HEAD])?, WIDTH)?)?;
                let normed = net.rms_norm_weighted("ffn_norm", x, 1e-6)?;
                let inner = net.silu_mul(net.linear("ffn_gate", normed, INNER)?, net.linear("ffn_up", normed, INNER)?)?;
                net.add(x, net.linear("ffn_down", inner, WIDTH)?)
            })?;
        }
        net.rms_norm_weighted("output_norm", x, 1e-6)
    })
    .unwrap()
}

/// Every weight and norm in both types that encoders come in.
fn kinds() -> impl Iterator<Item = (WeightEncoding, WeightEncoding, (usize, usize))> {
    let weights = [WeightEncoding::Int8, WeightEncoding::GgmlQ8_0];
    weights.into_iter().flat_map(|quantized| [WeightEncoding::Bf16, WeightEncoding::F32].map(|norms| (quantized, norms))).flat_map(|(quantized, norms)| ROWS.map(|rows| (quantized, norms, rows)))
}

#[test]
fn no_plan_of_an_encoder_merges_steps() {
    for (quantized, norms, sizes) in kinds() {
        let graph = encoder(sizes, &weights(quantized, norms));
        let ladder = compile_cuda_ladder(&graph);
        let plans = ladder.plans().unwrap();
        for mode in [ResidencyMode::FullResident, ResidencyMode::FullDoubleBuffered { ring_slots: 2 }, ResidencyMode::SingleSlot] {
            assert!(plans.iter().any(|plan| plan.residency_mode == mode), "no {mode:?}");
        }
        for plan in plans {
            verify_schedule(&graph, plan).unwrap();
            let merged = plan.segment_opts.iter().find(|segment| segment.plan != ScheduleOptPlan::default());
            let scratch = plan.vmm_reservations.iter().find(|reserved| reserved.role == VmmHandleRole::DecodeScratch);
            assert!(merged.is_none() && scratch.is_none(), "{quantized}, norms in {norms}, {sizes:?}, {:?}: {merged:?} {scratch:?}", plan.residency_mode);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn every_plan_of_an_encoder_makes_the_same_bits_on_a_card() {
    use super::{LiveBackendConfig, LiveExecBackend, WeightByteSource, cr444_runtime_safety_tests::CUDA_LIVE_TEST_LOCK};
    use crate::exec::planner::HardwareBudget;
    use std::collections::BTreeMap;
    let _cuda = CUDA_LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(engine) = crate::Engine::cuda(crate::EngineConfig::default()) else {
        eprintln!("[skip] every_plan_of_an_encoder_makes_the_same_bits_on_a_card: no CUDA GPU");
        return;
    };
    let budget = HardwareBudget { usable_vram_bytes: 4 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    for (quantized, norms, sizes) in kinds() {
        let store = weights(quantized, norms);
        let (graph, (rows, text)) = (encoder(sizes, &store), sizes);
        let x = numbers(rows * WIDTH, 3).into_iter().flat_map(|number| f32_to_bf16_bits(number).to_le_bytes()).collect();
        let places = (0..rows).map(|row| if row < text { row as i32 } else { 1 }).flat_map(i32::to_le_bytes).collect();
        let inputs = BTreeMap::from([(graph.inputs[0], x), (graph.inputs[1], places), (graph.inputs[2], (text as i64).to_le_bytes().to_vec())]);
        let mut first: Option<Vec<u8>> = None;
        for enable_cuda_graphs in [false, true] {
            let backend = || {
                let mut backend = LiveExecBackend::with_config(Arc::clone(&engine), LiveBackendConfig { enable_cuda_graphs, ..LiveBackendConfig::default() });
                backend.bind_weight_source(Arc::clone(&store) as Arc<dyn WeightByteSource>);
                backend
            };
            let ladder = crate::author::pipeline::compile_plan_for(&graph, &backend(), &budget).unwrap();
            for plan in ladder.plans().unwrap() {
                let made = backend().execute_plan_with_graph_capture(&graph, plan, &inputs).unwrap().outputs[&graph.outputs[0]].clone();
                let mode = plan.residency_mode;
                assert!(*first.get_or_insert_with(|| made.clone()) == made, "{quantized}, norms in {norms}, {sizes:?}: {mode:?} makes other bits, graphs {enable_cuda_graphs}");
            }
        }
    }
}
