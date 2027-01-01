//! On the check branch only: a small Preview with random weights, beside the original's numbers.
//! toy <folder>: config.json, ours.safetensors, inputs.safetensors, original.safetensors, truth.safetensors
use std::collections::BTreeMap;

use magi_2::model::{Branch, transformer};
use magi_2::{TransformerConfig, positions::Rows};
use strassen::author::CheckpointWeightStore;
use strassen::exec::kernels::ExecTarget;
use strassen::exec::planner::compile_plan_ladder;
use strassen::exec::{LiveExecBackend, execute_plan};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget, SmArch};

type Held = BTreeMap<String, (String, Vec<usize>, Vec<u8>)>;

fn read(path: &str) -> Held {
    let all = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let n = u64::from_le_bytes(all[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&all[8..8 + n]).unwrap();
    let part = |v: &serde_json::Value| -> Vec<usize> { v.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect() };
    head.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__").map(|(k, v)| {
        let at = part(&v["data_offsets"]);
        (k.clone(), (v["dtype"].as_str().unwrap().to_owned(), part(&v["shape"]), all[8 + n + at[0]..8 + n + at[1]].to_vec()))
    }).collect()
}

fn floats(held: &Held, name: &str) -> Vec<f32> {
    held[name].2.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// `[channels, frames, lines, columns]` as rows.
fn rows_of(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    (0..n).flat_map(|i| (0..channels).map(move |c| x[c * n + i])).collect()
}

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let c: TransformerConfig = serde_json::from_slice(&std::fs::read(format!("{dir}/ours.json")).unwrap()).unwrap();
    println!("{c:?}");
    let held = read(&format!("{dir}/ours.safetensors"));
    // `packed`: the experts in 8 bits, as a card wants them.
    let store = |packed: bool| {
        let store = CheckpointWeightStore::new();
        for (name, (dtype, shape, bytes)) in &held {
            if packed && name.ends_with("_proj.weight") && name.starts_with("block.heads.") {
                let plain: Vec<f32> = bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect();
                let bytes = strassen::exec::adapter_cache::encode_int8_convrot_packed(&plain, shape[0] * shape[1], shape[2]).unwrap();
                store.insert_bytes("model", name.clone(), shape.clone(), WeightEncoding::Int8, bytes).unwrap();
            } else {
                let encoding = if dtype == "F32" { WeightEncoding::F32 } else { WeightEncoding::Bf16 };
                store.insert_bytes("model", name.clone(), shape.clone(), encoding, bytes.clone()).unwrap();
            }
        }
        std::sync::Arc::new(store)
    };
    let given = read(&format!("{dir}/inputs.safetensors"));
    let shape = given["video_latent"].1.clone();
    let bytes = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
    let mut inputs = vec![("noise".to_owned(), f32s(&[1]))];
    let mut feed = vec![given["t"].2.clone()];
    let mut clips = Vec::new();
    for text in ["prompt_embeds", "null_prompt_embeds"] {
        let rows = Rows { picture: [shape[1], shape[2], shape[3]], sound: given["audio_latent"].1[0], text: given[text].1[0] };
        let [cos, sin] = rows.turns(c.head_dim).unwrap();
        for (name, count, channels, x) in [
            ("video", rows.by_kind()[0], c.channels[0], bytes(&rows_of(&floats(&given, "video_latent"), c.channels[0]))),
            ("audio", rows.sound, c.channels[1], given["audio_latent"].2.clone()),
            ("text", rows.text, c.channels[2], given[text].2.clone()),
        ] {
            inputs.push((format!("{text}.{name}"), f32s(&[1, count, channels])));
            feed.push(x);
        }
        for (name, table) in [("cos", cos), ("sin", sin)] {
            inputs.push((format!("{text}.{name}"), table.desc().clone()));
            feed.push(table.bytes().to_vec());
        }
        clips.push(rows);
    }
    let named: Vec<(&str, TensorDesc)> = inputs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
    let feed = |graph: &strassen::exec::graph::OpGraph| -> BTreeMap<_, _> { graph.inputs.iter().copied().zip(feed.iter().cloned()).collect() };
    let graph = |store: &CheckpointWeightStore, precision: PrecisionReq| {
        Ops::record_multi(&named, store, |ops, v| {
            let branches: Vec<Branch<'_>> = clips.iter().enumerate().map(|(i, rows)| {
                let v = &v[1 + 5 * i..];
                Branch { given: [v[0], v[1], v[2]], turns: [v[3], v[4]], rows: *rows }
            }).collect();
            let heads = Attn::new(c.heads(), c.kv_heads, c.head_dim);
            let made = transformer(ops, &c, &branches, v[0], |b, q, kv, sinks| b.with_precision(precision).attention_with_sinks(q, kv, sinks, &heads))?;
            Ok(made.into_iter().flatten().collect())
        }).unwrap()
    };
    let budget = HardwareBudget { usable_vram_bytes: 28 << 30, vram_cap_bytes: Some(28 << 30), steps: 4 };
    let (original, truth) = (read(&format!("{dir}/original.safetensors")), read(&format!("{dir}/truth.safetensors")));
    let error = |a: &[f32], b: &[f32]| -> f32 { (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / b.iter().map(|b| b * b).sum::<f32>()).sqrt() * 100.0 };
    let compare = |way: &str, graph: &strassen::exec::graph::OpGraph, out: &BTreeMap<strassen::exec::graph::ValId, Vec<u8>>| {
        for (at, name) in ["cond_video", "cond_audio", "uncond_video", "uncond_audio"].iter().enumerate() {
            let ours: Vec<f32> = out[&graph.outputs[at]].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let wanted = |held: &Held| { let x = floats(held, name); if name.ends_with("video") { rows_of(&x, c.channels[0]) } else { x } };
            let (theirs, exact) = (wanted(&original), wanted(&truth));
            println!("TOY {way}, {name}: ours {:.2} % from 32 bits, the original's 16 bits {:.2} %, ours from the original's {:.2} %", error(&ours, &exact), error(&theirs, &exact), error(&ours, &theirs));
        }
    };
    if std::env::var_os("CARD").is_none() {
        let store = store(false);
        let graph = graph(&store, PrecisionReq::exact_dense());
        println!("{} operations", graph.nodes.len());
        let plan = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap().primary().unwrap().clone();
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        be.bind_weight_source(store);
        let begun = std::time::Instant::now();
        let out = execute_plan(&graph, &plan, &mut be, &feed(&graph)).unwrap();
        println!("computed in {:.0} s", begun.elapsed().as_secs_f32());
        return compare("processor", &graph, &out.outputs);
    }
    let engine = Engine::cuda(strassen::engine::EngineConfig::default()).expect("a card with its kernels");
    let store = store(true);
    for (way, precision) in [("card, attention in 16 bits", PrecisionReq::exact_dense()), ("card, attention in 8 bits", PrecisionReq::exact_dense().with_operand_quant(strassen::exec::graph::OperandQuantMask::INT8))] {
        let graph = graph(&store, precision);
        let mut be = LiveExecBackend::with_config(std::sync::Arc::clone(&engine), strassen::exec::LiveBackendConfig { enable_cuda_graphs: true, ..Default::default() });
        be.bind_weight_source(store.clone());
        let plan = match strassen::author::pipeline::compile_plan_for(&graph, &be, &budget).and_then(|ladder| ladder.primary().cloned()) {
            Ok(plan) => plan,
            Err(e) => {
                println!("TOY {way}: NO PLAN {e:?}");
                continue;
            }
        };
        let mut kernels = BTreeMap::new();
        plan.arena.kernel_choices.iter().for_each(|k| *kernels.entry(k.kernel_id.to_string()).or_insert(0) += 1);
        println!("CARD {way}: peak {:.2} GiB, {kernels:?}", plan.peak_total_vram_bytes as f64 / f64::from(1 << 30));
        let mut first = None;
        for run in 0..3 {
            let begun = std::time::Instant::now();
            match be.execute_plan_with_graph_capture(&graph, &plan, &feed(&graph)) {
                Ok(out) => {
                    let same = first.get_or_insert_with(|| out.outputs.clone()) == &out.outputs;
                    println!("TOY {way}, run {run}: {:.0} ms, the same as the first: {same}", begun.elapsed().as_secs_f64() * 1e3);
                }
                Err(e) => {
                    println!("TOY {way}, run {run}: FAILED {e:?}");
                    break;
                }
            }
        }
        let s = be.stats();
        println!("GRAPHS {} recorded, {} replayed, {} in parts, {} declined", s.cuda_graph_captures, s.cuda_graph_replays, s.cuda_graphlet_replays, s.cuda_graph_fallbacks);
        if let Some(out) = first {
            compare(way, &graph, &out);
        }
    }
}
