//! cr-541: merged steps read some values later than the graph does. Plans Qwen4's own graph for passes of many lengths and
//! looks at where the merged convolution reads and writes. No device; what a kernel needs beside its values is a formula here.

use qwen_lm::qwen4;
use strassen::author::facade::SessionRequestHost;
use strassen::author::llm::recorded_step;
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
        OpKind::DeltaNet { num_k_heads, num_v_heads, head_dim, .. } if desc(0).dtype != DType::F32 => {
            let t = desc(0).shape[1];
            2 * part(t * num_k_heads * head_dim * 4) + 2 * part(t * num_v_heads * head_dim * 4) + 2 * part(t * num_v_heads * 4)
        }
        _ => 0,
    }
}

/// A pass over `rows` tokens with room for `room`: its graph, its plan, and the plan it would have without late reads.
/// With `in_place` the state stays in its own buffers, as on a card, otherwise the arena has room for it too.
fn planned(weights: &MemoryWeightResolver, rows: usize, room: usize, in_place: bool) -> (OpGraph, CompiledPlan, CompiledPlan) {
    let spec = RequestSpec::new(1, OperationId::new("test", "late_reads"), budget());
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(weights)
        .with_slot_config("m", &config())
        .unwrap();
    let mut graph = recorded_step(&mut host, "m", &qwen4::MODEL, rows, room).unwrap();
    assert!(!graph.in_place.is_empty());
    if !in_place {
        graph.in_place.clear();
    }
    let mut choices = select_kernels_for_graph(&graph, ExecTarget::Sm120).unwrap();
    resolve_workspaces(&graph, &mut choices, |node, _| Ok(workspace(&graph, node))).unwrap();
    let plan = |arena: ArenaLayout| {
        let plan = plan_residency_ladder(&graph, &arena, &budget()).unwrap().plans.remove(0);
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
        assert_eq!(fused.fused_ssm_conv.len(), DELTA_NETS, "{case}");
        assert_eq!(fused.fused_sigmoid_gate.len(), LAYERS, "{case}");
        assert_eq!(fused.fused_gdn_decay_beta.len(), DELTA_NETS, "{case}");
        assert!(fused.fused_gdn_decay_beta.values().all(|d| d.beta_in_val.is_some()), "{case}");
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
            spoilt.push((case, ended.segment_opts[0].plan.decode_fusions.fused_ssm_conv.len()));
        }
    }
    // Without the longer lives some of these shapes do lose rows (none with the state in place), and the planner doesn't merge there.
    assert!(!spoilt.is_empty());
    assert!(spoilt.iter().all(|(_, merged)| *merged < DELTA_NETS), "{spoilt:?}");
}

#[test]
fn one_token_at_a_time_loses_no_merge() {
    let weights = weights();
    for rows in [1, 3, 5] {
        let (_, kept, ended) = planned(&weights, rows, 4096, false);
        let merges = |plan: &CompiledPlan| {
            let fused = &plan.segment_opts[0].plan.decode_fusions;
            let f32_values = fused.fused_gdn_decay_beta.values().filter(|d| d.act_dtype == DType::F32).count();
            [
                fused.skip_ops.len(), fused.fused_ssm_conv.len(), fused.fused_gdn_decay_beta.len(), f32_values,
                fused.fused_sigmoid_gate.len(), fused.fused_sibling_linear.len(), fused.fused_add_rmsnorm_bf16.len(),
            ]
        };
        println!("{rows} rows: {:?}, without late reads {:?}", merges(&kept), merges(&ended));
        assert!(merges(&kept).iter().zip(merges(&ended)).all(|(kept, ended)| *kept >= ended), "{rows} rows");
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
