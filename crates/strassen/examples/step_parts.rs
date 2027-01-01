//! On this check branch only: what the parts of a Preview layer take at a film's rows, on a card. step_parts <rows>...
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use strassen::author::pipeline::compile_plan_for;
use strassen::author::{CheckpointWeightStore, Ops};
use strassen::engine::EngineConfig;
use strassen::exec::{LiveBackendConfig, LiveExecBackend};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget};

const WIDE: usize = 3072;
const HEADS: usize = 24;

fn main() {
    let card = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let weights = CheckpointWeightStore::new();
    let bf16 = |shape: &[usize]| vec![0x1c; 2 * shape.iter().product::<usize>()];
    // The layers between the experts of a layer with experts: name, out, in.
    let linears = [("qkv", 9216, WIDE), ("gate", 24, WIDE), ("proj", WIDE, WIDE), ("split", WIDE, WIDE), ("shared_up", 2560, WIDE), ("shared_down", WIDE, 1280), ("kind_up", 2560, WIDE), ("kind_down", WIDE, 1280), ("merge", WIDE, WIDE)];
    for (name, out, into) in linears {
        weights.insert_bytes("model", format!("{name}.weight"), vec![out, into], WeightEncoding::Bf16, bf16(&[out, into])).unwrap();
    }
    weights.insert_bytes("model", "norm.weight", vec![WIDE], WeightEncoding::F32, vec![0; 4 * WIDE]).unwrap();
    let weights = Arc::new(weights);
    let room = 27_u64 << 30;
    let budget = HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 8 };
    for rows in std::env::args().skip(1).map(|n| n.parse::<usize>().unwrap()) {
        let flat = TensorDesc::contiguous(vec![1, rows, WIDE], DType::Bf16);
        let split = TensorDesc::contiguous(vec![1, rows, HEADS, 128], DType::Bf16);
        let streams = TensorDesc::contiguous(vec![rows, 4, WIDE], DType::Bf16);
        for what in ["linears", "attention in 8 bits", "attention in 16 bits", "norms", "streams"] {
            let inputs: Vec<(&str, TensorDesc)> = match what {
                "linears" | "norms" => vec![("x", flat.clone())],
                "streams" => vec![("x", streams.clone()), ("gate", TensorDesc::contiguous(vec![rows, 4], DType::F32)), ("mix", TensorDesc::contiguous(vec![rows, 4, 4], DType::F32))],
                _ => vec![("q", split.clone()), ("k", split.clone()), ("v", split.clone()), ("sinks", TensorDesc::contiguous(vec![HEADS], DType::F32))],
            };
            let time = |times: usize| -> std::result::Result<f64, String> {
                let graph = Ops::record_multi(&inputs, weights.as_ref(), |b, v| {
                    let mut x = v[0];
                    for _ in 0..times {
                        x = match what {
                            "linears" => {
                                let narrow = |b: &Ops<'_>, x, n| b.slice(x, 2, 0, n);
                                let mut sum = x;
                                for (name, out, into) in linears {
                                    let made = b.linear(name, if into == WIDE { x } else { narrow(b, x, into)? }, out)?;
                                    if out >= WIDE { sum = b.add(sum, narrow(b, made, WIDE)?)?; } else { sum = b.add(sum, b.pad(made, &[(0, 0), (0, 0), (0, WIDE - out)])?)?; }
                                }
                                sum
                            }
                            "norms" => b.rms_norm_zero_centered("norm", x, 1e-6)?,
                            "streams" => b.mixed_stream_add(x, b.gated_stream_sum(x, v[1], 1.0)?, v[1], v[2], 2.0, 20)?,
                            _ => {
                                let approx = if what.contains("16") { Approx::Exact } else { Approx::Int8Dense };
                                b.attention_with_sinks(x, (v[1], v[2]), v[3], &Attn { approx, ..Attn::new(HEADS, HEADS, 128) })?
                            }
                        };
                    }
                    Ok(vec![b.slice(x, 1, 0, 1)?])
                }).map_err(|e| e.to_string())?;
                let mut be = LiveExecBackend::with_config(Arc::clone(&card), LiveBackendConfig::default());
                be.bind_weight_source(weights.clone());
                let plan = compile_plan_for(&graph, &be, &budget).map_err(|e| format!("{e:?}"))?.primary().map_err(|e| format!("{e:?}"))?.clone();
                let feed: BTreeMap<_, _> = graph.inputs.iter().zip(&inputs).map(|(id, (_, d))| (*id, vec![0x3c; d.byte_len().unwrap() as usize])).collect();
                let mut took = Vec::new();
                for _ in 0..5 {
                    let begun = Instant::now();
                    be.execute_plan_with_graph_capture(&graph, &plan, &feed).map_err(|e| format!("{e:?}"))?;
                    took.push(begun.elapsed().as_secs_f64() * 1e3);
                }
                took.remove(0);
                took.sort_by(f64::total_cmp);
                Ok(took[1])
            };
            // Sending takes the same with one and with four.
            match (time(1), time(4)) {
                (Ok(one), Ok(four)) => println!("PARTS {rows} rows, {what}: {:.2} ms a layer and branch", (four - one) / 3.0),
                (one, four) => println!("PARTS {rows} rows, {what}: no: {:?} {:?}", one.err(), four.err()),
            }
        }
    }
}
