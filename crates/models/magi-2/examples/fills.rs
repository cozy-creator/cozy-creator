//! On the check branch only: what lies in a step's arena, moment by moment, for both models at their films' sizes. From shapes alone: no weights, no card.
use std::collections::BTreeMap;

use magi_2::model::{Branch, transformer};
use magi_2::{Experts, TransformerConfig, config::Make, positions::Rows};
use strassen::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver};
use strassen::exec::graph::{OpGraph, OpKind, WeightEncoding};
use strassen::exec::kernels::ExecTarget;
use strassen::exec::planner::{ArenaLayout, PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
use strassen::prelude::*;
use strassen::HardwareBudget;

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
        else if plain.contains("mhc_phi_fused") { (vec![24, s], f32s) }
        else if ends("mhc_norm.weight") && !flagship { (vec![s], f32s) }
        else if plain.contains("mhc_alpha") && !flagship { (vec![1], f32s) }
        else if plain.contains("mhc_bias_res") { (vec![4, 4], f32s) }
        else if plain.contains("mhc_bias") { (vec![4], f32s) }
        else if ends("sinks") { (vec![1, h], f32s) }
        else if ends("q_norm.weight") || ends("k_norm.weight") { (vec![d], f32s) }
        else if ends("pre_norm.weight") { (vec![w], f32s) }
        else if ends("linear_qkv.weight") { (vec![(h + 2 * k) * d, w], half) }
        else if ends("linear_g.weight") { (vec![h, w], if flagship { f32s } else { half }) }
        else if ends("linear_proj.weight") { (vec![w, h * d], half) }
        else if ends("up_gate_proj.weight") { (vec![2 * c.dense_hidden, w], half) }
        else if ends("mlp.down_proj.weight") { (vec![w, c.dense_hidden], half) }
        else if ends("expert_fc1.weight") { (vec![2 * e.shared_hidden, w], half) }
        else if ends("expert_fc2.weight") { (vec![w, e.shared_hidden], half) }
        else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) };
        WeightMeta::from_shape(shape, encoding)
    }
}

/// `(node, held, [(maker, bytes)])` for each moment.
fn moments(graph: &OpGraph, arena: &ArenaLayout) -> Vec<(usize, u64, BTreeMap<String, u64>)> {
    let plain = |name: &str| name.split('.').filter(|part| part.parse::<u32>().is_err()).collect::<Vec<_>>().join(".");
    let mut places: BTreeMap<u64, Vec<(usize, usize, u64, String)>> = BTreeMap::new();
    for (value, slice) in arena.value_slices.iter().filter(|(_, slice)| !slice.is_outside()) {
        let maker = graph.values[value.index()].producer.map_or("input".into(), |maker| plain(&graph.nodes[maker.index()].name));
        places.entry(slice.offset).or_default().push((slice.first_def, slice.last_use, slice.len, maker));
    }
    for (node, slice) in &arena.workspace_slices {
        places.entry(slice.offset).or_default().push((slice.first_def, slice.last_use, slice.len, format!("WORKSPACE of {}", plain(&graph.nodes[node.index()].name))));
    }
    (0..graph.nodes.len()).map(|at| {
        let mut held: BTreeMap<String, u64> = BTreeMap::new();
        for lies in places.values() {
            if let Some((_, _, len, maker)) = lies.iter().filter(|(from, to, ..)| (*from..=*to).contains(&at)).max_by_key(|lie| lie.2) {
                *held.entry(maker.clone()).or_default() += len;
            }
        }
        (at, held.values().sum(), held)
    }).collect()
}

fn main() {
    let preview = TransformerConfig {
        make: Make::Preview, layers: 40, width: 3072, head_dim: 128, query_heads: None, kv_heads: 24, channels: [48, 64, 5120], outer: 2, dense_hidden: 8192,
        experts: Experts { heads: 12, count: 256, top_k: 6, hidden: 1280, shared_hidden: 1280, scale: 4.9, width: None }, time_channels: 64,
    };
    let flagship = TransformerConfig {
        make: Make::Flagship, layers: 40, width: 6144, head_dim: 128, query_heads: Some(64), kv_heads: 8, channels: [48, 64, 5120], outer: 2, dense_hidden: 16384,
        experts: Experts { heads: 16, count: 256, top_k: 8, hidden: 2048, shared_hidden: 2048, scale: 5.16, width: Some(8192) }, time_channels: 64,
    };
    let cases = [
        ("PREVIEW 10 s", preview, vec![Rows { picture: [32, 32, 56], sound: 250, text: 1079 }, Rows { picture: [32, 32, 56], sound: 250, text: 429 }], WeightEncoding::Int8),
        ("FLAGSHIP 20 s", flagship.clone(), vec![Rows { picture: [64, 32, 56], sound: 872, text: 2457 }], WeightEncoding::W4a8),
        ("FLAGSHIP 30 s", flagship, vec![Rows { picture: [95, 32, 56], sound: 1293, text: 132 }], WeightEncoding::W4a8),
    ];
    for (name, c, clips, experts) in cases {
        let by_name = ByName(c.clone(), experts);
        let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
        let mut inputs = vec![("picture's noise".to_owned(), f32s(&[1])), ("sound's noise".to_owned(), f32s(&[1]))];
        for (i, rows) in clips.iter().enumerate() {
            let part = if c.make == Make::Flagship { 96 } else { c.head_dim * 3 / 4 };
            for (what, shape) in [("video", [1, rows.by_kind()[0], c.channels[0]]), ("audio", [1, rows.sound, c.channels[1]]), ("text", [1, rows.text, c.channels[2]])] {
                inputs.push((format!("{i}.{what}"), f32s(&shape)));
            }
            for what in ["cos", "sin"] { inputs.push((format!("{i}.{what}"), f32s(&[rows.total(), part / 2]))); }
        }
        let named: Vec<(&str, TensorDesc)> = inputs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
        let graph = Ops::record_multi(&named, &by_name, |ops, v| {
            let branches: Vec<Branch<'_>> = clips.iter().enumerate().map(|(i, rows)| { let v = &v[2 + 5 * i..]; Branch { given: [v[0], v[1], v[2]], turns: [v[3], v[4]], rows: *rows } }).collect();
            let heads = Attn { approx: Approx::Int8Dense, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
            Ok(transformer(ops, &c, &branches, [v[0], v[1]], |b, q, kv, sinks| b.attention_with_sinks(q, kv, sinks, &heads))?.into_iter().flatten().collect())
        }).unwrap();
        let rows: usize = clips.iter().map(Rows::total).sum();
        println!("== {name}: {rows} rows, {} nodes; goes in groups of heads: {}, sums by rows: {}", graph.nodes.len(), strassen::exec::heads::in_groups(&graph, 8).is_some(), strassen::exec::heads::sums_by_rows(&graph).is_some());
        // Attention in 8 bits keeps q, k and v once more, a byte a number; the experts go 16,384 rows at a time.
        let space = |node: &strassen::exec::graph::OpNode| match &node.op {
            OpKind::Attention(p) => { let rows = graph.value_desc(node.inputs[0]).unwrap().shape[1]; (rows * (p.heads + 2 * p.kv_heads) * p.head_dim + (16 << 20)) as u64 }
            OpKind::Moe { .. } => 250 << 20,
            _ => 0,
        };
        strassen::exec::finer::at_cards(name, &graph, ExecTarget::Sm120, |graph, node| match &node.op {
            OpKind::Attention(p) => { let rows = graph.value_desc(node.inputs[0]).unwrap().shape[1]; (rows * (p.heads + 2 * p.kv_heads) * p.head_dim + (16 << 20)) as u64 }
            OpKind::Moe { .. } => 250 << 20,
            _ => 0,
        });
        for parts in [2, 4, 8, 16] {
            let Some(cut) = strassen::exec::parts::rows_in_parts(&graph, parts) else { println!("PARTS {parts}: nothing"); continue };
            let budget = HardwareBudget { usable_vram_bytes: 1 << 41, vram_cap_bytes: None, steps: 8 };
            let policy = PlanSearchPolicy { tight: true, over_operands: true, ..PlanSearchPolicy::default() };
            let space = |node: &strassen::exec::graph::OpNode| match &node.op {
                OpKind::Attention(p) => { let rows = cut.value_desc(node.inputs[0]).unwrap().shape[1]; (rows * (p.heads + 2 * p.kv_heads) * p.head_dim + (16 << 20)) as u64 }
                OpKind::Moe { .. } => 250 << 20,
                _ => 0,
            };
            let ladder = compile_plan_ladder_prepared_with_policy(&cut, ExecTarget::Sm120, &budget, policy, |node, _| Ok(space(node))).unwrap();
            let plan = ladder.primary().unwrap();
            let checked = strassen::exec::check::verify_schedule(&cut, plan);
            let all = moments(&cut, &plan.arena);
            let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
            println!("PARTS {parts}: {} nodes, arena {:.0} MiB, least {:.0}, {checked:?}", cut.nodes.len(), mib(plan.arena.total_arena_bytes), mib(ladder.least_bytes().unwrap()));
            let plain = |name: &str| name.split('.').filter(|part| part.parse::<u32>().is_err()).collect::<Vec<_>>().join(".");
            let mut places: BTreeMap<String, (usize, u64)> = BTreeMap::new();
            for (at, held, _) in &all { let place = places.entry(plain(cut.nodes[*at].name.trim_end_matches(|c: char| c.is_ascii_digit()))).or_default(); if *held > place.1 { *place = (*at, *held); } }
            let mut places: Vec<_> = places.into_iter().collect();
            places.sort_by_key(|place| std::cmp::Reverse(place.1.1));
            for (place, (_, held)) in places.iter().take(8) { println!("   {:8.0} MiB at {place}", mib(*held)); }
            let top = all.iter().max_by_key(|moment| moment.1).unwrap();
            let mut held: Vec<_> = top.2.iter().collect();
            held.sort_by_key(|part| std::cmp::Reverse(part.1));
            for (what, bytes) in held.iter().take(10) { println!("            {:8.0} MiB {what}", mib(**bytes)); }
        }
        for (way, policy) in [("as it is", PlanSearchPolicy::default()), ("tight, results over operands", PlanSearchPolicy { tight: true, over_operands: true, ..PlanSearchPolicy::default() })] {
            let budget = HardwareBudget { usable_vram_bytes: 1 << 41, vram_cap_bytes: None, steps: 8 };
            let ladder = compile_plan_ladder_prepared_with_policy(&graph, ExecTarget::Sm120, &budget, policy, |node, _| Ok(space(node))).unwrap();
            let arena = &ladder.primary().unwrap().arena;
            let all = moments(&graph, arena);
            let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
            println!("-- {way}: arena {:.0} MiB, values {:.0}, least the plans need {:.0}", mib(arena.total_arena_bytes), mib(arena.peak_activation_bytes), mib(ladder.least_bytes().unwrap()));
            let top = all.iter().max_by_key(|moment| moment.1).unwrap();
            println!("widest at {} ({:?}): {:.0} MiB", graph.nodes[top.0].name, graph.nodes[top.0].op.tag(), mib(top.1));
            let mut parts: Vec<_> = top.2.iter().collect();
            parts.sort_by_key(|part| std::cmp::Reverse(part.1));
            for (what, bytes) in parts { println!("   {:8.0} MiB {:7.0} B a row  {what}", mib(*bytes), *bytes as f64 / rows as f64); }
            // The widest moment of each place: the ends, the outer layers, and a layer with experts, branch by branch.
            let of_place = |name: &str| -> String {
                let number = |after: &str| name.split(after).nth(1).and_then(|rest| rest.split('.').next()).and_then(|n| n.parse::<usize>().ok());
                match (number("block.layers."), name) {
                    (Some(layer), _) if !c.has_experts(layer) => format!("outer layers: {}", if name.contains("attention") { "attention" } else if name.contains(".mlp") { "mlp" } else { "streams" }),
                    (Some(_), _) => format!("layers with experts: {}", if name.contains("attention") { "attention" } else if name.contains(".mlp") { "mlp beside the experts" } else { "streams" }),
                    (_, name) if name.contains("block.heads") => "experts".into(),
                    (_, name) if name.contains("block.merges") => "merging the experts".into(),
                    (_, name) if name.contains("pre_adapter") => "the beginning".into(),
                    (_, name) if name.contains("post_adapter") => "the end".into(),
                    _ => "between".into(),
                }
            };
            let mut places: BTreeMap<String, (usize, u64)> = BTreeMap::new();
            for (at, held, _) in &all { let place = places.entry(of_place(&graph.nodes[*at].name)).or_default(); if *held > place.1 { *place = (*at, *held); } }
            for (place, (at, held)) in places {
                println!("   PLACE {:8.0} MiB  {place}, at {} ({:?})", mib(held), graph.nodes[at].name, graph.nodes[at].op.tag());
                let mut parts: Vec<_> = all[at].2.iter().filter(|part| *part.1 > held / 50).collect();
                parts.sort_by_key(|part| std::cmp::Reverse(part.1));
                for (what, bytes) in parts { println!("            {:8.0} MiB {:7.0} B a row  {what}", mib(*bytes), *bytes as f64 / rows as f64); }
            }
            if way == "as it is" { let blocks: Vec<u64> = graph.blocks.iter().map(|b| b.weight_bytes).collect(); println!("   blocks: {}, largest {:.0} MiB, all {:.0} MiB", blocks.len(), mib(*blocks.iter().max().unwrap()), mib(blocks.iter().sum())); }
        }
    }
}
