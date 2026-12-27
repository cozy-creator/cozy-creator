//! cr-541: merged steps read some values later than the graph does. Plans Qwen4's and Qwen3.5 9B's own graphs for passes of
//! many lengths and looks at where merged steps read and write. No device; what a kernel needs beside its values is a formula here.

use std::collections::{BTreeMap, BTreeSet};

use qwen_lm::{qwen3_5, qwen4};
use strassen::author::facade::SessionRequestHost;
use strassen::author::llm::{Lm, recorded_step};
use strassen::author::net::MemoryWeightResolver;
use strassen::author::{AuthorSession, OperationId, RequestSpec};
use strassen::exec::graph::{DType, OpGraph, OpKind, OpNode, WeightEncoding};
use strassen::exec::planner::{ArenaLayout, ArenaSlice, CompiledPlan, allocate_arena_without_late_reads};
use strassen::exec::{
    ExecTarget, allocate_arena, plan_residency_ladder, resolve_workspaces, select_kernels_for_graph, verify_schedule,
};
use strassen::{Engine, HardwareBudget, SmArch};

const LAYERS: usize = 40;
/// Every fourth layer is attention, the others are delta nets.
const DELTA_NETS: usize = 30;

/// Shapes and formats of the published Q4_K file.
fn weights() -> MemoryWeightResolver {
    use WeightEncoding::{Bf16, F32, GgmlQ4K, GgmlQ5_0, GgmlQ6K};
    let mut r = MemoryWeightResolver::new();
    let mut put = |key: String, encoding, shape: &[usize]| {
        r.insert_shaped("m", key, shape.to_vec(), encoding).unwrap();
    };
    for (key, encoding, shape) in [
        ("token_embd.weight", GgmlQ4K, &[248320, 2048][..]),
        ("per_layer_token_embd.weight", GgmlQ5_0, &[160003584, 128]),
        ("output.weight", GgmlQ6K, &[248320, 2048]),
        ("output_hc_down.weight", Bf16, &[256, 8192]),
        ("output_hc_norm.weight", F32, &[8192]),
        ("output_hc_up.weight", Bf16, &[8192, 256]),
        ("blk.1.ple_conv1d.weight", Bf16, &[8192, 4]),
        ("blk.1.ple_key.weight", GgmlQ4K, &[8192, 2048]),
        ("blk.1.ple_norm_conv.weight", F32, &[8192]),
        ("blk.1.ple_norm_key.weight", F32, &[8192]),
        ("blk.1.ple_norm_query.weight", F32, &[8192]),
        ("blk.1.ple_value.weight", GgmlQ4K, &[2048, 2048]),
    ] {
        put(key.to_owned(), encoding, shape);
    }
    let every: &[(&str, WeightEncoding, &[usize])] = &[
        ("ffn_down_exps.weight", GgmlQ4K, &[256, 2048, 512]),
        ("ffn_down_shexp.weight", GgmlQ4K, &[2048, 512]),
        ("ffn_gate_exps.weight", GgmlQ4K, &[256, 512, 2048]),
        ("ffn_gate_inp_shexp.weight", F32, &[2048]),
        ("ffn_gate_inp.weight", F32, &[256, 2048]),
        ("ffn_gate_shexp.weight", GgmlQ4K, &[512, 2048]),
        ("ffn_up_exps.weight", GgmlQ4K, &[256, 512, 2048]),
        ("ffn_up_shexp.weight", GgmlQ4K, &[512, 2048]),
        ("hc_attn_down_inject.weight", Bf16, &[260, 8192]),
        ("hc_attn_norm.weight", F32, &[8192]),
        ("hc_attn_up.weight", Bf16, &[8192, 256]),
        ("hc_ffn_down_inject.weight", Bf16, &[260, 8192]),
        ("hc_ffn_norm.weight", F32, &[8192]),
        ("hc_ffn_up.weight", Bf16, &[8192, 256]),
    ];
    let attention: &[(&str, WeightEncoding, &[usize])] = &[
        ("attn_q.weight", GgmlQ4K, &[8192, 2048]),
        ("attn_k.weight", GgmlQ4K, &[512, 2048]),
        ("attn_v.weight", GgmlQ4K, &[512, 2048]),
        ("attn_output.weight", GgmlQ4K, &[2048, 4096]),
        ("attn_q_norm.weight", F32, &[256]),
        ("attn_k_norm.weight", F32, &[256]),
        ("indexer.q_proj.weight", Bf16, &[512, 2048]),
        ("indexer.k_proj.weight", Bf16, &[128, 2048]),
        ("indexer.q_norm.weight", F32, &[128]),
        ("indexer.k_norm.weight", F32, &[128]),
    ];
    let delta_net: &[(&str, WeightEncoding, &[usize])] = &[
        ("attn_qkv_gate.weight", GgmlQ4K, &[12288, 2048]),
        ("ssm_beta_alpha.weight", Bf16, &[64, 2048]),
        ("ssm_conv1d.weight", F32, &[8192, 4]),
        ("ssm_a", F32, &[32]),
        ("ssm_dt.bias", F32, &[32]),
        ("ssm_norm.weight", F32, &[128]),
        ("ssm_out.weight", GgmlQ4K, &[2048, 4096]),
    ];
    for layer in 0..LAYERS {
        let own = if layer % 4 == 3 { attention } else { delta_net };
        for &(key, encoding, shape) in every.iter().chain(own) {
            put(format!("blk.{layer}.{key}"), encoding, shape);
        }
    }
    r
}

fn config() -> serde_json::Value {
    serde_json::json!({
        "vocab_size": 248320, "hidden_size": 2048, "trunk_layers": LAYERS, "heads": 16, "kv_heads": 2, "head_dim": 256,
        "partial_rotary_dim": 64, "delta_net_k_heads": 16, "delta_net_v_heads": 32, "delta_net_head_dim": 128,
        "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "ple": {"layer_multipliers": [23703573157769u64, 20109073645365u64, 8052911324071u64],
                "head_offsets": (0..16).map(|h| h * 10000100).collect::<Vec<u64>>(), "head_vocab_sizes": vec![10000019u64; 16]},
        "qsa": {}, "max_position_embeddings": 1048576,
    })
}

fn budget() -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 1 << 42,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

/// The kernels' own sizes, for the steps that need most.
fn workspace(g: &OpGraph, node: &OpNode) -> u64 {
    let desc = |i: usize| g.value_desc(node.inputs[i]).unwrap();
    let rows = |width: usize| desc(0).shape.iter().product::<usize>() / width;
    let part = |bytes: usize| bytes.next_multiple_of(256) as u64;
    let q8 = |width: usize| width.next_multiple_of(256) / 32 * 36;
    match &node.op {
        OpKind::Linear { in_features: k, out_features: n, weight, .. } if weight.encoding != WeightEncoding::Bf16 => {
            part(rows(*k) * q8(*k)) + if desc(0).dtype == DType::F32 { 0 } else { part(rows(*k) * n * 4) }
        }
        OpKind::Moe { experts, top_k, in_features: k, hidden, .. } => {
            let (t, picked) = (rows(*k), rows(*k) * top_k);
            let stage = |width: usize| 2 * part(picked * 4) + part((picked / 128 + 1 + experts) * 16) + part(picked * q8(width));
            2 * part(t * k * 4) + part(experts * k * 4) + 2 * part(t * experts * 4) + part(picked * 4)
                + 2 * part(picked * hidden * 4) + part(picked * k * 4) + stage(*k).max(stage(*hidden))
        }
        OpKind::DeltaNet { num_k_heads, num_v_heads, head_dim, .. } => {
            let t = desc(0).shape[1];
            let qk = part(t * num_k_heads * head_dim * 4);
            let v = part(t * num_v_heads * head_dim * 4);
            let gb = part(t * num_v_heads * 4);
            (if desc(0).dtype != DType::F32 { qk } else { 0 })
                + (if desc(1).dtype != DType::F32 { qk } else { 0 })
                + (if desc(2).dtype != DType::F32 { 2 * v } else { 0 })
                + (if desc(3).dtype != DType::F32 { gb } else { 0 })
                + (if desc(4).dtype != DType::F32 { gb } else { 0 })
        }
        _ => 0,
    }
}

fn planned(weights: &MemoryWeightResolver, rows: usize, room: usize, in_place: bool) -> (OpGraph, CompiledPlan, CompiledPlan) {
    planned_for(&qwen4::MODEL, weights, &config(), rows, room, in_place)
}

/// A pass over `rows` tokens with room for `room`: its graph, its plan, and the plan it would have without late reads.
/// With `in_place` the state stays in its own buffers, as on a card, otherwise the arena has room for it too.
fn planned_for(
    model: &'static Lm,
    weights: &MemoryWeightResolver,
    config: &serde_json::Value,
    rows: usize,
    room: usize,
    in_place: bool,
) -> (OpGraph, CompiledPlan, CompiledPlan) {
    let spec = RequestSpec::new(1, OperationId::new("test", "late_reads"), budget());
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(weights)
        .with_slot_config("m", config)
        .unwrap();
    let mut graph = recorded_step(&mut host, "m", model, rows, room).unwrap();
    assert!(!graph.in_place.is_empty());
    if !in_place {
        graph.in_place.clear();
    }
    let mut choices = select_kernels_for_graph(&graph, ExecTarget::Sm120).unwrap();
    resolve_workspaces(&graph, &mut choices, |node, _| Ok(workspace(&graph, node))).unwrap();
    let plan = |arena: ArenaLayout| {
        let plan = plan_residency_ladder(&graph, &arena, &budget()).unwrap().primary().unwrap().clone();
        verify_schedule(&graph, &plan).unwrap();
        plan
    };
    let kept = plan(allocate_arena(&graph, &choices).unwrap());
    let ended = plan(allocate_arena_without_late_reads(&graph, &choices).unwrap());
    (graph, kept, ended)
}

/// Whether the convolution's result begins where its rows do or later: then the pass or the next one reads what it wrote.
fn spoils(out: ArenaSlice, raw: ArenaSlice, rows: usize) -> bool {
    out.overlaps_bytes(&raw).unwrap() && out.offset + 3 * raw.len / rows as u64 > raw.offset
}

#[test]
fn no_pass_over_a_prompt_writes_over_rows_it_still_reads() {
    let weights = weights();
    let mut seed = 541u64;
    let mut next = |lo: usize, hi: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        lo + (seed >> 33) as usize % (hi - lo + 1)
    };
    let mut spoilt = Vec::new();
    // Short turns in long chats, and whole prompts.
    let turns: Vec<_> = (0..57).map(|_| { let rows = next(33, 1200); (rows, (rows + next(1000, 40000)).next_multiple_of(256)) }).collect();
    let shapes = turns.into_iter().chain([(123, 256), (510, 22528), (4096, 4096)]);
    for ((rows, room), in_place) in shapes.flat_map(|shape| [(shape, true), (shape, false)]) {
        let (graph, kept, ended) = planned(&weights, rows, room, in_place);
        let fused = &kept.segment_opts[0].plan.decode_fusions;
        let case = format!("{rows} tokens, room for {room}, state in place: {in_place}");
        let skipped = &kept.segment_opts[0].plan.skip_ops;
        let left = |at: &usize| !skipped.contains(at) && !fused.skip_ops.contains(at);
        let copied = graph.nodes.iter().enumerate().filter(|(at, n)| matches!(n.op, OpKind::Expand { .. }) && left(at)).count();
        assert_eq!(copied, 1, "{case}: only the embedding is copied out, to the streams (cr-540)");
        assert_eq!(fused.fused_ssm_conv.len(), DELTA_NETS, "{case}");
        assert_eq!(fused.fused_sigmoid_gate.len(), LAYERS, "{case}");
        assert_eq!(fused.fused_gdn_decay_beta.len(), DELTA_NETS, "{case}");
        assert!(fused.fused_gdn_decay_beta.values().all(|d| d.beta_in_val.is_some()), "{case}");
        assert_eq!(given_away(&graph, &kept, &kept), Vec::<String>::new(), "{case}");
        let mut before = 0;
        for (&at, conv) in &fused.fused_ssm_conv {
            let out = graph.nodes[at].outputs[0];
            let places = |plan: &CompiledPlan| (plan.arena.value_slices[&out], plan.arena.value_slices[&conv.raw_val]);
            let (o, r) = places(&kept);
            assert!(!o.overlaps_bytes(&r).unwrap(), "{case}: {o:?} over {r:?}");
            let (o, r) = places(&ended);
            before += usize::from(spoils(o, r, rows));
        }
        println!("{case}: {before} of {DELTA_NETS} layers without late reads; arena {} and {}", ended.arena.total_arena_bytes, kept.arena.total_arena_bytes);
        if before > 0 {
            assert!(!given_away(&graph, &kept, &ended).is_empty(), "{case}");
            spoilt.push((case, ended.segment_opts[0].plan.decode_fusions.fused_ssm_conv.len()));
        }
    }
    // Without the longer lives some of these shapes do lose rows (none with the state in place), and the planner doesn't merge there.
    assert!(!spoilt.is_empty());
    assert!(spoilt.iter().all(|(_, merged)| *merged < DELTA_NETS), "{spoilt:?}");
}

/// Values that a merged step of `merged` reads although the arena of `placed` gives their place to another node's result
/// first. That also counts nodes which a merge leaves out.
///
/// It only knows the reads listed here: whoever adds a kind of merge adds what it reads (cr-544 would check them all).
fn given_away(graph: &OpGraph, merged: &CompiledPlan, placed: &CompiledPlan) -> Vec<String> {
    let fused = &merged.segment_opts[0].plan.decode_fusions;
    let mut reads = Vec::new();
    for (&at, conv) in &fused.fused_ssm_conv {
        reads.push((at, conv.raw_val));
        reads.push((at, conv.hist_in_val));
    }
    for (&at, decay) in &fused.fused_gdn_decay_beta {
        reads.push((at, decay.alpha_val));
        reads.extend(decay.beta_in_val.map(|beta| (at, beta)));
    }
    for (&at, gated) in &fused.fused_sigmoid_gate {
        reads.extend([(at, gated.y_val), (at, gated.gate_val)]);
    }
    for (&at, swiglu) in &fused.fused_ggml_swiglu {
        reads.push((at, swiglu.x_val));
    }
    let (mut elsewhere, mut direct) = (BTreeSet::new(), BTreeSet::new());
    for layer in fused.f32_gdn_layers.values() {
        reads.push((layer.op_l2_anchor, layer.qk_l2.conv_act_val));
        reads.extend([layer.out_gate.y_val, layer.out_gate.z_val].map(|v| (layer.op_ymul, v)));
        reads.extend(graph.nodes[layer.op_gdn].inputs.iter().map(|&v| (layer.op_gdn, v)));
        elsewhere.extend(layer.f32_val_slots.iter().map(|&(v, _)| v));
    }
    direct.extend(fused.fused_ssm_conv.values().flat_map(|c| c.requires_direct_inputs.iter().copied()));
    direct.extend(fused.fused_gdn_decay_beta.values().flat_map(|d| d.requires_direct_inputs.iter().copied()));

    let made: BTreeMap<_, _> =
        graph.nodes.iter().enumerate().flat_map(|(at, n)| n.outputs.iter().map(move |&v| (v, at))).collect();
    let place = |v| *placed.segment_opts[0].plan.alias_slice.get(&v).unwrap_or(&placed.arena.value_slices[&v]);
    let mut lost = Vec::new();
    for (at, value) in reads {
        if elsewhere.contains(&value) || direct.contains(&value) {
            continue;
        }
        let (home, from) = (place(value), made.get(&value).map_or(0, |&m| m + 1));
        if home.is_outside() {
            continue; // In its owner's buffer, where the arena puts nothing.
        }
        for node in &graph.nodes[from..at] {
            let outputs = node.outputs.iter().filter(|&&v| !elsewhere.contains(&v)).map(|&v| placed.arena.value_slices[&v]);
            let same_value = |s: &ArenaSlice| matches!(node.op, OpKind::Reshape { .. }) && s.offset == home.offset;
            let scratch = placed.arena.workspace_slices.get(&node.id).copied();
            if outputs.filter(|s| !same_value(s)).chain(scratch).any(|s| s.overlaps_bytes(&home).unwrap()) {
                lost.push(format!("{} reads {value}, but {} had its place", graph.nodes[at].name, node.name));
            }
        }
    }
    lost
}

#[test]
fn short_steps_lose_no_merge_and_no_value() {
    let weights = weights();
    let mut lost_before = [0, 0];
    for (rows, in_place) in (1..=9).flat_map(|rows| [(rows, true), (rows, false)]) {
        let (graph, kept, ended) = planned(&weights, rows, 4096, in_place);
        let case = format!("{rows} rows, state in place: {in_place}");
        let merges = |plan: &CompiledPlan| {
            let fused = &plan.segment_opts[0].plan.decode_fusions;
            [
                fused.f32_gdn_layers.len(), fused.fused_ssm_conv.len(), fused.fused_gdn_decay_beta.len(),
                fused.fused_sigmoid_gate.len(), fused.fused_ggml_swiglu.len(), fused.fused_sibling_linear.len(),
                fused.fused_add_rmsnorm_bf16.len(),
            ]
        };
        let lost = given_away(&graph, &kept, &ended).len();
        println!("{case}: {:?}, without late reads {:?} and {lost} values lost", merges(&kept), merges(&ended));
        assert!(merges(&kept).iter().zip(merges(&ended)).all(|(kept, ended)| *kept >= ended), "{case}");
        assert_eq!(merges(&kept)[0], if rows <= 8 { DELTA_NETS } else { 0 }, "{case}");
        assert_eq!(given_away(&graph, &kept, &kept), Vec::<String>::new(), "{case}");
        lost_before[usize::from(in_place)] += lost;
    }
    // Without the longer lives it does find some, with the state in place too.
    assert!(lost_before.iter().all(|&lost| lost > 0), "{lost_before:?}");
}

/// Qwen3.5 9B in Q8_0.
fn weights_9b() -> MemoryWeightResolver {
    use WeightEncoding::{Bf16, F32, GgmlQ8_0};
    let mut r = MemoryWeightResolver::new();
    let mut put = |key: String, encoding, shape: &[usize]| {
        r.insert_shaped("m", key, shape.to_vec(), encoding).unwrap();
    };
    put("token_embd.weight".into(), GgmlQ8_0, &[248320, 4096]);
    put("output.weight".into(), GgmlQ8_0, &[248320, 4096]);
    put("output_norm.weight".into(), F32, &[4096]);
    let every: &[(&str, WeightEncoding, &[usize])] = &[
        ("attn_norm.weight", F32, &[4096]),
        ("ffn_norm.weight", F32, &[4096]),
        ("ffn_gate.weight", GgmlQ8_0, &[12288, 4096]),
        ("ffn_up.weight", GgmlQ8_0, &[12288, 4096]),
        ("ffn_down.weight", GgmlQ8_0, &[4096, 12288]),
    ];
    let attention: &[(&str, WeightEncoding, &[usize])] = &[
        ("attn_q.weight", GgmlQ8_0, &[8192, 4096]),
        ("attn_k.weight", GgmlQ8_0, &[1024, 4096]),
        ("attn_v.weight", GgmlQ8_0, &[1024, 4096]),
        ("attn_output.weight", GgmlQ8_0, &[4096, 4096]),
        ("attn_q_norm.weight", F32, &[256]),
        ("attn_k_norm.weight", F32, &[256]),
    ];
    let delta_net: &[(&str, WeightEncoding, &[usize])] = &[
        ("attn_qkv.weight", GgmlQ8_0, &[8192, 4096]),
        ("attn_gate.weight", GgmlQ8_0, &[4096, 4096]),
        ("ssm_beta_alpha.weight", Bf16, &[64, 4096]),
        ("ssm_conv1d.weight", F32, &[8192, 4]),
        ("ssm_a", F32, &[32]),
        ("ssm_dt.bias", F32, &[32]),
        ("ssm_norm.weight", F32, &[128]),
        ("ssm_out.weight", GgmlQ8_0, &[4096, 4096]),
    ];
    for layer in 0..32 {
        let own = if layer % 4 == 3 { attention } else { delta_net };
        for &(key, encoding, shape) in every.iter().chain(own) {
            put(format!("blk.{layer}.{key}"), encoding, shape);
        }
    }
    r
}

#[test]
fn every_sum_of_the_9b_runs_with_its_norm() {
    let config = serde_json::json!({
        "vocab_size": 248320, "hidden_size": 4096, "trunk_layers": 32, "heads": 16, "kv_heads": 4, "head_dim": 256,
        "partial_rotary_dim": 64, "intermediate_size": 12288, "delta_net_k_heads": 16, "delta_net_v_heads": 32,
        "delta_net_head_dim": 128, "max_position_embeddings": 262144,
    });
    let weights = weights_9b();
    for (rows, room) in [(1, 256), (2, 256), (3, 256), (45, 256), (327, 512), (2048, 2048)] {
        let (_, kept, ended) = planned_for(&qwen3_5::MODEL, &weights, &config, rows, room, true);
        let merged = |plan: &CompiledPlan| plan.segment_opts[0].plan.decode_fusions.fused_add_rmsnorm_bf16.len();
        let arena = |plan: &CompiledPlan| plan.arena.total_arena_bytes;
        println!("{rows} rows: {} merged in {}, without late reads {} in {}", merged(&kept), arena(&kept), merged(&ended), arena(&ended));
        assert_eq!(merged(&kept), 64, "{rows} rows");
    }
}

#[test]
fn a_plan_whose_convolution_writes_over_unread_rows_is_refused() {
    let (graph, mut plan, _) = planned(&weights(), 510, 22528, true);
    let (&at, _) = plan.segment_opts[0].plan.decode_fusions.fused_ssm_conv.first_key_value().unwrap();
    let place = plan.arena.value_slices[&graph.nodes[at].outputs[0]].offset;
    let fused = &mut plan.segment_opts[0].plan.decode_fusions.fused_ssm_conv;
    fused.get_mut(&at).unwrap().raw_slice.offset = place;
    let why = verify_schedule(&graph, &plan).unwrap_err().to_string();
    assert!(why.contains("rows it still reads"), "{why}");
}
