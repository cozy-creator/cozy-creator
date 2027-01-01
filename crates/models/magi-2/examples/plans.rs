//! On the check branch only: does every operation of the picture decoder have a kernel on each card, for a whole tile? plans <vae folder>
use magi_2::picture;
use strassen::author::CheckpointWeightStore;
use strassen::exec::kernels::{ExecTarget, select_kernels_for_graph};
use strassen::prelude::*;

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let c: picture::DecoderConfig = serde_json::from_slice(&std::fs::read(format!("{dir}/config.json")).unwrap()).unwrap();
    let all = std::fs::read(format!("{dir}/model.safetensors")).unwrap();
    let n = u64::from_le_bytes(all[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&all[8..8 + n]).unwrap();
    let store = CheckpointWeightStore::new();
    for (key, v) in head.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__") {
        let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
        store.insert_bytes("model", key.clone(), shape.clone(), WeightEncoding::Bf16, vec![0; 2 * shape.iter().product::<usize>()]).unwrap();
    }
    for latents in [1, 2, 11] {
        for side in [20, 32, 48] {
            let desc = TensorDesc::contiguous(vec![1, picture::CHANNELS, latents, side, side], DType::Bf16);
            let graph = match Ops::record(&[("x", desc)], &store, |b, x| picture::decode(b, &c, x[0])) {
                Ok(graph) => graph,
                Err(e) => { println!("PLANS {latents} x {side}: NOT RECORDED {e}"); continue }
            };
            for card in [ExecTarget::Sm86, ExecTarget::Sm89, ExecTarget::Sm120] {
                match select_kernels_for_graph(&graph, card) {
                    Ok(chosen) => {
                        let mut kinds = std::collections::BTreeMap::new();
                        chosen.iter().for_each(|k| *kinds.entry(k.kernel_id.to_string()).or_insert(0) += 1);
                        println!("PLANS {latents} x {side} {card:?}: {kinds:?}");
                    }
                    Err(e) => println!("PLANS {latents} x {side} {card:?}: REFUSED {e:?}"),
                }
            }
        }
    }
}
