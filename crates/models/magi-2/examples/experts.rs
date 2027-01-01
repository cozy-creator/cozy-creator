//! On the check branch only: a layer's experts by themselves. experts <store> <model> <layer> <in.f32> <out.f32>: `in` is [rows, experts' width] in F32, the maker's.
use std::collections::BTreeMap;
use std::sync::Arc;

use magi_2::TransformerConfig;
use magi_2::model::experts;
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
    let name = checkpoint.components()[0].name.clone();
    let c: TransformerConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component(&name).unwrap().config).unwrap()).unwrap();
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, &name).unwrap());
    let engine = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let layer: usize = args[3].parse().unwrap();
    let given = std::fs::read(&args[4]).unwrap();
    let (width, rows) = (c.experts_width(), given.len() / 4 / c.experts_width());
    let budget = HardwareBudget { usable_vram_bytes: 27 << 30, vram_cap_bytes: Some(27 << 30), steps: 1 };
    let desc = TensorDesc::contiguous(vec![1, rows, width], DType::F32);
    let graph = Ops::record_multi(&[("x", desc)], weights.as_ref(), |ops, v| {
        let x = ops.cast(v[0], DType::Bf16)?;
        let slice = width / c.experts.heads;
        let heads = (0..c.experts.heads).map(|head| ops.block(layer * c.experts.heads + head, "block.heads", |b| experts(b, &c, b.slice(x, 2, head * slice, slice)?)));
        let heads = heads.collect::<Result<Vec<_>>>()?;
        Ok(vec![ops.cast(ops.concat(&heads, 2)?, DType::F32)?])
    })
    .unwrap();
    let mut be = LiveExecBackend::with_config(engine, LiveBackendConfig::default());
    be.bind_weight_source(weights);
    let plan = compile_plan_for(&graph, &be, &budget).and_then(|ladder| ladder.primary().cloned()).unwrap();
    let fed: BTreeMap<_, _> = graph.inputs.iter().copied().zip([given]).collect();
    let out = be.execute_plan_with_graph_capture(&graph, &plan, &fed).unwrap().outputs;
    std::fs::write(&args[5], &out[&graph.outputs[0]]).unwrap();
    println!("EXPERTS layer {layer}, {rows} rows done");
}
