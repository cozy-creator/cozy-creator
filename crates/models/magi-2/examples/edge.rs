//! On the check branch only: whether the dark first and last line of a film are in its latents. edge <store> <model> <latents.f32> <frames> <lines> <columns>
//! Decodes three latent frames whole, without the first and last latent line, and with both repeated outside. Lines that the decoder makes at an
//! edge stay at every edge; lines from the latents go with them.
use std::collections::BTreeMap;
use std::sync::Arc;

use magi_2::picture::{DecoderConfig, decode};
use strassen::author::CheckpointWeightStore;
use strassen::author::pipeline::compile_plan_for;
use strassen::engine::EngineConfig;
use strassen::exec::{LiveBackendConfig, LiveExecBackend};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let store = tensorfs::store::ReadOnlyStore::open(&args[1]).unwrap();
    let header = store.get_ref(&args[2]).unwrap().expect("no model of that name").checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let c: DecoderConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component("vae").unwrap().config).unwrap()).unwrap();
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, "vae").unwrap());
    let all: Vec<f32> = std::fs::read(&args[3]).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let [frames, lines, columns] = [4, 5, 6].map(|i| args[i].parse::<usize>().unwrap());
    let channels = all.len() / (frames * lines * columns);
    let engine = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let budget = HardwareBudget { usable_vram_bytes: 27 << 30, vram_cap_bytes: Some(27 << 30), steps: 1 };
    for start in [0, frames / 2] {
        for (what, rows) in [("whole", (0..lines).collect::<Vec<_>>()), ("without its edges", (1..lines - 1).collect()), ("edges repeated", [0].into_iter().chain(0..lines).chain([lines - 1]).collect())] {
            let mut x = Vec::new();
            for channel in 0..channels {
                for frame in start..start + 3 {
                    for row in &rows {
                        let at = ((channel * frames + frame) * lines + row) * columns;
                        x.extend(all[at..at + columns].iter().flat_map(|v| v.to_le_bytes()));
                    }
                }
            }
            let desc = TensorDesc::contiguous(vec![1, channels, 3, rows.len(), columns], DType::F32);
            let graph = Ops::record_multi(&[("x", desc)], weights.as_ref(), |ops, v| Ok(vec![decode(ops, &c, v[0])?])).unwrap();
            let mut be = LiveExecBackend::with_config(Arc::clone(&engine), LiveBackendConfig::default());
            be.bind_weight_source(weights.clone());
            let plan = compile_plan_for(&graph, &be, &budget).and_then(|ladder| ladder.primary().cloned()).unwrap();
            let fed: BTreeMap<_, _> = graph.inputs.iter().copied().zip([x]).collect();
            let made = be.execute_plan_with_graph_capture(&graph, &plan, &fed).unwrap();
            let bytes = &made.outputs[&graph.outputs[0]];
            let y: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            // [1, 3, pictures, height, width], from -1 to 1. Brightness of a line over all colours and pictures, 0 to 255.
            let (colours, height, width) = (3, rows.len() * 16, columns * 16);
            let pictures = y.len() / (colours * height * width);
            let line = |row: usize| {
                let mut sum = 0.0_f64;
                for plane in 0..colours * pictures {
                    let at = (plane * height + row) * width;
                    sum += y[at..at + width].iter().map(|v| f64::from((v.clamp(-1.0, 1.0) + 1.0) * 127.5)).sum::<f64>();
                }
                (sum / (colours * pictures * width) as f64 * 10.0).round() / 10.0
            };
            println!("EDGE from latent frame {start}, {what}, {pictures} pictures of {width} by {height}: first lines {:?}, at 14 to 19 {:?}, at the same from the end {:?}, last {:?}", [0, 1, 2, 3].map(line), [14, 15, 16, 17, 18].map(line), [18, 17, 16, 15, 14].map(|n| line(height - 1 - n)), [3, 2, 1, 0].map(|n| line(height - 1 - n)));
        }
    }
}
