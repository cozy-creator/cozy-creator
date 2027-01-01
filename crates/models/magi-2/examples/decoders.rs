//! On the check branch only: both decoders beside the maker's. decoders <folder of an export> <theirs.safetensors>
use std::collections::BTreeMap;

use magi_2::{picture, sound};
use strassen::author::CheckpointWeightStore;
use strassen::exec::kernels::ExecTarget;
use strassen::exec::planner::compile_plan_ladder;
use strassen::exec::{LiveExecBackend, execute_plan};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget, SmArch};

type Held = BTreeMap<String, (String, Vec<usize>, Vec<u8>)>;

fn read(path: &std::path::Path) -> Held {
    let all = std::fs::read(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let n = u64::from_le_bytes(all[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&all[8..8 + n]).unwrap();
    let part = |v: &serde_json::Value| -> Vec<usize> { v.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect() };
    head.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__").map(|(k, v)| {
        let at = part(&v["data_offsets"]);
        (k.clone(), (v["dtype"].as_str().unwrap().to_owned(), part(&v["shape"]), all[8 + n + at[0]..8 + n + at[1]].to_vec()))
    }).collect()
}

fn store(folder: &std::path::Path) -> std::sync::Arc<CheckpointWeightStore> {
    let store = CheckpointWeightStore::new();
    for file in std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == "safetensors")) {
        for (name, (dtype, shape, bytes)) in read(&file) {
            let encoding = match dtype.as_str() { "F32" => WeightEncoding::F32, "BF16" => WeightEncoding::Bf16, "F16" => WeightEncoding::Fp16, other => panic!("{name}: {other}") };
            store.insert_bytes("model", name, shape, encoding, bytes).unwrap();
        }
    }
    std::sync::Arc::new(store)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, theirs) = (std::path::Path::new(&args[1]), read(std::path::Path::new(&args[2])));
    let floats = |name: &str| -> Vec<f32> { theirs[name].2.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };
    let config: picture::DecoderConfig = serde_json::from_slice(&std::fs::read(&args[3]).unwrap()).unwrap();
    println!("DECODERS {config:?}");
    let budget = HardwareBudget { usable_vram_bytes: 28 << 30, vram_cap_bytes: Some(28 << 30), steps: 1 };
    for what in ["sound", "picture"] {
        let store = store(&dir.join(if what == "sound" { "audio_vae" } else { "vae" }));
        let (_, shape, x) = &theirs[&format!("{what}.in")];
        let desc = TensorDesc::contiguous(shape.clone(), DType::F32);
        let graph = Ops::record(&[("x", desc)], store.as_ref(), |b, x| if what == "sound" { sound::decode(b, x[0]) } else { picture::decode(b, &config, x[0]) }).unwrap();
        let plan = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap().primary().unwrap().clone();
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        be.bind_weight_source(store);
        let begun = std::time::Instant::now();
        let out = execute_plan(&graph, &plan, &mut be, &BTreeMap::from([(graph.inputs[0], x.clone())])).unwrap();
        let ours: Vec<f32> = out.outputs[&graph.outputs[0]].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let want = floats(&format!("{what}.out"));
        assert_eq!(ours.len(), want.len());
        let error = |a: &[f32]| (a.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / want.iter().map(|b| b * b).sum::<f32>()).sqrt() * 100.0;
        println!("DECODERS {what}: ours {:.4} % from theirs in 32 bits, in {:.0} s", error(&ours), begun.elapsed().as_secs_f32());
        if what == "picture" {
            println!("DECODERS picture: theirs in 16 bits {:.4} %", error(&floats("picture.half")));
        }
    }
}
