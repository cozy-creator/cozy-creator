//! On the check branch only: both makes, small and with made-up weights, on the processor: whole and in parts of the rows.
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use magi_2::model::{Branch, transformer};
use magi_2::{Experts, TransformerConfig, config::Make, positions::Rows};
use strassen::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver};
use strassen::author::weights::CheckpointWeightStore;
use strassen::engine::Engine;
use strassen::exec::cuda_backend::{LiveExecBackend, WeightByteSource};
use strassen::exec::executor::execute_plan;
use strassen::exec::graph::{OpGraph, OpKind, WeightEncoding};
use strassen::exec::kernels::ExecTarget;
use strassen::exec::planner::{PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
use strassen::prelude::*;
use strassen::{HardwareBudget, SmArch};

struct ByName(TransformerConfig, WeightEncoding);

impl WeightResolver for ByName {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        let c = &self.0;
        let (w, s, h, d, k, e) = (c.width, 4 * c.width, c.heads(), c.head_dim, c.kv_heads, &c.experts);
        let (slice, all) = (c.experts_width() / e.heads, c.experts_width());
        let flagship = c.make == Make::Flagship;
        let plain = key.replace(".video", "").replace(".audio", "").replace(".text", "");
        let channel = |key: &str| c.channels[if key.contains("video") { 0 } else if key.contains("audio") { 1 } else { 2 }];
        let (half, f32s, int8) = (WeightEncoding::Bf16, WeightEncoding::F32, self.1);
        let ends = |end: &str| plain.ends_with(end);
        let (shape, encoding) = if key.starts_with("pre_adapter.") {
            if key.ends_with("bias") { (vec![s], f32s) } else { (vec![s, channel(key)], f32s) }
        } else if key.starts_with("post_adapter.final_linear") {
            (vec![channel(key), s], f32s)
        } else if key.starts_with("post_adapter.final_norm") {
            (vec![s], f32s)
        } else if key.starts_with("block.heads.") {
            if ends("gate.weight") { (vec![e.count, slice], half) } else if ends("expert_bias") { (vec![e.count], f32s) } else if ends("down_proj.weight") { (vec![e.count, slice, e.hidden], int8) } else if ends("gate_proj.weight") || ends("up_proj.weight") { (vec![e.count, e.hidden, slice], int8) } else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) }
        } else if ends("merge_linear.weight") { (vec![w, all], half) }
        else if ends("split_linear.weight") { (vec![all, w], half) }
        else if plain.contains("mhc_phi_fused") { (vec![24, s], half) }
        else if ends("mhc_norm.weight") && !flagship { (vec![s], f32s) }
        else if plain.contains("mhc_alpha") && !flagship { (vec![1], f32s) }
        else if plain.contains("mhc_bias_res") { (vec![4, 4], f32s) }
        else if plain.contains("mhc_bias") { (vec![4], f32s) }
        else if ends("sinks") { (vec![1, h], f32s) }
        else if ends("q_norm.weight") || ends("k_norm.weight") { (vec![d], f32s) }
        else if ends("pre_norm.weight") { (vec![w], f32s) }
        else if ends("linear_qkv.weight") { (vec![(h + 2 * k) * d, w], half) }
        else if ends("linear_g.weight") { (vec![h, w], half) }
        else if ends("linear_proj.weight") { (vec![w, h * d], half) }
        else if ends("up_gate_proj.weight") { (vec![2 * c.dense_hidden, w], half) }
        else if ends("mlp.down_proj.weight") { (vec![w, c.dense_hidden], half) }
        else if ends("expert_fc1.weight") { (vec![2 * e.shared_hidden, w], half) }
        else if ends("expert_fc2.weight") { (vec![w, e.shared_hidden], half) }
        else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) };
        WeightMeta::from_shape(shape, encoding)
    }
}


struct Noted(ByName, RefCell<BTreeMap<String, WeightMeta>>);

impl WeightResolver for Noted {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        let meta = self.0.resolve(slot, key)?;
        self.1.borrow_mut().insert(key.into(), meta.clone());
        Ok(meta)
    }
}

fn numbers(count: usize, seed: u32, size: f32) -> Vec<f32> {
    (0..count as u32).map(|i| (((i + 1).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(7_919)) >> 8) as f32 / (1 << 23) as f32 - 1.0) * size).collect()
}

fn run(graph: &OpGraph, store: &Arc<CheckpointWeightStore>, tight: bool) -> Vec<Vec<u8>> {
    let budget = HardwareBudget { usable_vram_bytes: 1 << 32, vram_cap_bytes: None, steps: 1 };
    let policy = PlanSearchPolicy { tight, over_operands: tight, ..PlanSearchPolicy::default() };
    let ladder = compile_plan_ladder_prepared_with_policy(graph, ExecTarget::CpuRef, &budget, policy, |_, _| Ok(0)).unwrap();
    let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
    backend.bind_weight_source(Arc::clone(store) as Arc<dyn WeightByteSource>);
    let inputs = graph.inputs.iter().map(|&input| (input, numbers(graph.value_desc(input).unwrap().numel().unwrap(), input.0, 1.0).iter().flat_map(|n| n.to_le_bytes()).collect())).collect();
    let made = execute_plan(graph, ladder.primary().unwrap(), &mut backend, &inputs).unwrap().outputs;
    graph.outputs.iter().map(|output| made[output].clone()).collect()
}

fn main() {
    strassen::exec::heads::CUT_FROM.set(Some(40));
    let experts = |heads, top_k, scale, width| Experts { heads, count: 4, top_k, hidden: 32, shared_hidden: 32, scale, width };
    let preview = TransformerConfig {
        make: Make::Preview, layers: 4, width: 32, head_dim: 16, query_heads: None, kv_heads: 2, channels: [48, 64, 24], outer: 1, dense_hidden: 64,
        experts: experts(2, 2, 4.9, None), time_channels: 8,
    };
    let flagship = TransformerConfig { make: Make::Flagship, width: 64, query_heads: Some(4), kv_heads: 2, experts: experts(2, 3, 5.16, Some(96)), ..preview.clone() };
    let mut wrong = 0;
    for (name, c, clips) in [
        ("PREVIEW", preview, vec![Rows { picture: [3, 4, 7], sound: 11, text: 18 }, Rows { picture: [3, 4, 7], sound: 11, text: 5 }]),
        ("FLAGSHIP", flagship, vec![Rows { picture: [3, 4, 7], sound: 11, text: 18 }]),
    ] {
        let noted = Noted(ByName(c.clone(), WeightEncoding::Bf16), RefCell::default());
        let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
        let mut inputs = vec![("picture's noise".to_owned(), f32s(&[1])), ("sound's noise".to_owned(), f32s(&[1]))];
        for (i, rows) in clips.iter().enumerate() {
            for (what, shape) in [("video", [1, rows.by_kind()[0], c.channels[0]]), ("audio", [1, rows.sound, c.channels[1]]), ("text", [1, rows.text, c.channels[2]])] {
                inputs.push((format!("{i}.{what}"), f32s(&shape)));
            }
            for what in ["cos", "sin"] { inputs.push((format!("{i}.{what}"), f32s(&[rows.total(), c.head_dim * 3 / 8]))); }
        }
        let named: Vec<(&str, TensorDesc)> = inputs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
        let graph = Ops::record_multi(&named, &noted, |ops, v| {
            let branches: Vec<Branch<'_>> = clips.iter().enumerate().map(|(i, rows)| { let v = &v[2 + 5 * i..]; Branch { given: [v[0], v[1], v[2]], turns: [v[3], v[4]], rows: *rows } }).collect();
            let heads = Attn { approx: Approx::Exact, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
            Ok(transformer(ops, &c, &branches, [v[0], v[1]], |b, q, kv, _| { let shape = b.shape(q)?; b.reshape(b.attention(q, &[kv], &heads)?, shape.as_slice()) })?.into_iter().flatten().collect())
        }).unwrap();
        let store = Arc::new(CheckpointWeightStore::new());
        for (seed, (key, meta)) in noted.1.borrow().iter().enumerate() {
            let shape: Vec<usize> = meta.shape.clone().unwrap();
            let wide = if shape.len() > 1 { (*shape.last().unwrap() as f32).sqrt().recip() } else { 1.0 };
            let values = numbers(shape.iter().product(), seed as u32, wide);
            match meta.encoding {
                WeightEncoding::F32 => store.insert_f32("model", key, shape, &values).unwrap(),
                _ => store.insert_bf16("model", key, shape, &values).unwrap(),
            };
        }
        let whole = run(&graph, &store, false);
        assert!(whole == run(&graph, &store, false));
        let finite = whole.iter().flatten().collect::<Vec<_>>().len();
        let numbers: Vec<f32> = whole.iter().flat_map(|made| made.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>()).collect();
        let size = (numbers.iter().map(|n| f64::from(*n).powi(2)).sum::<f64>() / numbers.len() as f64).sqrt();
        println!("{name}: {} nodes, {finite} bytes, all finite {}, size {size:.3}", graph.nodes.len(), numbers.iter().all(|n| n.is_finite()));
        let rows = clips[0].total();
        for parts in [2, 3, 7, 8, rows - 1] {
            let Some(cut) = strassen::exec::parts::rows_in_parts(&graph, parts) else { println!("  {parts} parts: nothing cut"); wrong += 1; continue };
            let same = run(&cut, &store, true) == whole;
            wrong += i32::from(!same);
            let kinds: BTreeSet<String> = cut.nodes.iter().filter(|node| matches!(node.op, OpKind::WriteSlice { .. })).map(|node| node.name.trim_end_matches(|c: char| c.is_ascii_digit()).into()).collect();
            println!("  {parts} parts: {} nodes, the same bits: {same}; written in parts: {kinds:?}", cut.nodes.len());
        }
    }
    assert_eq!(wrong, 0);
}
