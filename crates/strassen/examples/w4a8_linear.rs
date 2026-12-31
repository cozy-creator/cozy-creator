//! On this check branch only: a linear layer in W4A8, its output's hash and its time, to compare the unpacking before and after.
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use strassen::author::pipeline::compile_plan_for;
use strassen::author::{CheckpointWeightStore, Net};
use strassen::engine::EngineConfig;
use strassen::exec::graph::WeightEncoding;
use strassen::exec::{LiveExecBackend, execute_plan};
use strassen::prelude::{DType, TensorDesc};
use strassen::{Engine, HardwareBudget};

fn noise(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn main() {
    let card = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let room = 6 << 30;
    let budget = HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 8 };
    // H3's and Klein's widths. Few rows, so that most of the time is the unpacking's.
    for (out, dim) in [(5376_usize, 5376_usize), (16384, 4096), (4096, 1280)] {
        let layout = WeightEncoding::W4a8.quant_layout(&[out, dim]).unwrap();
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let mut bytes = vec![0_u8; layout.bytes as usize];
        for part in layout.parts() {
            let to = &mut bytes[part.offset as usize..(part.offset + part.bytes) as usize];
            match part.role {
                "scale" => to.chunks_exact_mut(4).for_each(|c| c.copy_from_slice(&(0.001 + (noise(&mut seed) % 100) as f32 / 1e5).to_le_bytes())),
                "group_scale" => to.iter_mut().for_each(|b| *b = 0x60 + (noise(&mut seed) % 16) as u8),
                "codebook" => to.chunks_exact_mut(4).enumerate().for_each(|(q, c)| c.copy_from_slice(&(q as f32 * 0.13 - 0.975).to_le_bytes())),
                _ => to.iter_mut().for_each(|b| *b = noise(&mut seed) as u8),
            }
        }
        let store = Arc::new(CheckpointWeightStore::new());
        const LAYERS: usize = 8;
        for layer in 0..LAYERS {
            store.insert_bytes("model", format!("l{layer}.weight"), vec![out, dim], WeightEncoding::W4a8, bytes.clone()).unwrap();
        }
        let x: Vec<u8> = (0..16 * dim).flat_map(|_| ((((noise(&mut seed) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).to_le_bytes()).collect();
        let g = Net::record(&[("x", TensorDesc::contiguous(vec![1, 16, dim], DType::Bf16))], store.as_ref(), |net, xs| {
            let mut sum = net.linear("l0", xs[0], out)?;
            for layer in 1..LAYERS {
                sum = net.add(sum, net.linear(&format!("l{layer}"), xs[0], out)?)?;
            }
            Ok(sum)
        })
        .unwrap();
        let mut be = LiveExecBackend::new(Arc::clone(&card));
        be.bind_weight_source(store);
        let plan = compile_plan_for(&g, &be, &budget).unwrap().primary().unwrap().clone();
        let inputs = BTreeMap::from([(g.inputs[0], x)]);
        let (mut took, mut hash) = (Vec::new(), 0);
        for _ in 0..60 {
            let begun = Instant::now();
            let got = execute_plan(&g, &plan, &mut be, &inputs).unwrap();
            took.push(begun.elapsed().as_secs_f64() * 1e3);
            let mut h = DefaultHasher::new();
            got.outputs[&g.outputs[0]].hash(&mut h);
            hash = h.finish();
        }
        let mut later = took.split_off(10);
        later.sort_by(f64::total_cmp);
        println!("LINEAR [{out}, {dim}] x {LAYERS}: output {hash:016x}, {:.3} ms (fastest {:.3})", later[later.len() / 2], later[0]);
    }
}
