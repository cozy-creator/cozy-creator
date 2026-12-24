//! Plans one gated delta-net layer for a one-token step. No device.
use crate::DType;
use crate::author::{BiasMode, MemoryWeightResolver, Net};
use crate::exec::{
    CompiledPlan, ExecTarget, HardwareBudget, OpGraph, TensorDesc, WeightEncoding,
    planner::compile_plan_ladder_prepared, verify_schedule,
};

const HIDDEN: usize = 512;
const HK: usize = 4;
const HV: usize = 8;
const D: usize = 64;
const KEY: usize = HK * D;
const VAL: usize = HV * D;
const QKV: usize = 2 * KEY + VAL;

/// Qwen3.5's layer. `copies`: the step can be taken back, so it leaves its history from before.
fn planned(copies: bool) -> (OpGraph, CompiledPlan) {
    let mut r = MemoryWeightResolver::new();
    for (key, shape, encoding) in [
        ("qkv.weight", vec![QKV, HIDDEN], WeightEncoding::GgmlQ4K),
        ("z.weight", vec![VAL, HIDDEN], WeightEncoding::GgmlQ4K),
        ("beta.weight", vec![HV, HIDDEN], WeightEncoding::GgmlQ4K),
        ("alpha.weight", vec![HV, HIDDEN], WeightEncoding::GgmlQ4K),
        ("out.weight", vec![HIDDEN, VAL], WeightEncoding::GgmlQ4K),
        ("conv.weight", vec![QKV, 1, 1, 4], WeightEncoding::F32),
        ("dt.bias", vec![HV], WeightEncoding::F32),
        ("ssm_a", vec![HV], WeightEncoding::F32),
        ("norm.weight", vec![D], WeightEncoding::F32),
    ] {
        r.insert_shaped("model", key, shape, encoding).unwrap();
    }
    let half = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::Bf16);
    let inputs = [
        ("x", half(&[1, 1, HIDDEN])),
        ("history", half(&[1, 3, QKV])),
        (
            "state",
            TensorDesc::contiguous(vec![1, HV, D, D], DType::F32),
        ),
        ("valid", TensorDesc::contiguous(Vec::new(), DType::I64)),
        ("copies", half(&[1, 4, QKV])),
    ];
    let graph = Net::record_multi(&inputs, &r, |n, i| {
        let (raw, z) = (n.linear("qkv", i[0], QKV)?, n.linear("z", i[0], VAL)?);
        let (beta, alpha) = (n.linear("beta", i[0], HV)?, n.linear("alpha", i[0], HV)?);
        let row = |key| {
            n.expand(
                n.reshape(n.weight_tensor(key, &[HV], DType::Bf16)?, [1, 1, HV])?,
                &[1, 1, HV],
            )
        };
        let bias = row("dt.bias")?;
        let beta = n.sigmoid(beta)?;
        let a = row("ssm_a")?;
        let gate = n.mul(a, n.softplus(n.add(alpha, bias)?)?)?;

        let all = n.concat_update_in0_tail(i[1], raw, 1, copies.then_some(i[4]))?;
        let c = n.reshape(n.permute(all, &[0, 2, 1])?, [1, QKV, 1, 4])?;
        let c = n.conv2d_grouped("conv", c, QKV, [1, 4], [1, 1], [0, 0], QKV, BiasMode::None)?;
        let c = n.silu(n.permute(n.reshape(c, [1, QKV, 1])?, &[0, 2, 1])?)?;
        let heads = |at, h: usize| n.reshape(n.slice(c, 2, at, h * D)?, [1, 1, h, D]);
        let unit = |name, x| {
            n.scale(
                n.rms_norm(name, x, 1e-6 / D as f32)?,
                (D as f32).sqrt().recip(),
            )
        };
        let (q, k) = (unit("q", heads(0, HK)?)?, unit("k", heads(KEY, HK)?)?);
        let v = heads(2 * KEY, HV)?;
        let (y, state) =
            n.delta_net_op("net", q, k, v, gate, beta, Some(i[2]), i[3], false, None)?;

        let w = n.reshape(
            n.weight_tensor("norm.weight", &[D], DType::Bf16)?,
            [1, 1, 1, D],
        )?;
        let y = n.mul(n.rms_norm("norm", y, 1e-6)?, n.expand(w, &[1, 1, HV, D])?)?;
        let y = n.mul(y, n.silu(n.reshape(z, [1, 1, HV, D])?)?)?;
        let out = n.linear("out", n.reshape(y, [1, 1, VAL])?, HIDDEN)?;
        Ok(vec![out, state])
    })
    .unwrap();
    // Read and written where a language model keeps them.
    let kept = [graph.inputs[1], graph.inputs[4]];
    let graph = graph.with_in_place(kept.into_iter().collect());
    let budget = HardwareBudget {
        usable_vram_bytes: 512 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let plan = compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &budget, |_, _| Ok(0))
        .unwrap()
        .plans
        .remove(0);
    verify_schedule(&graph, &plan).unwrap();
    (graph, plan)
}

#[test]
fn a_layer_that_leaves_a_copy_of_its_history_is_not_kept_in_f32() {
    let (_, plain) = planned(false);
    let fused = &plain.segment_opts[0].plan.decode_fusions;
    let layer = fused
        .f32_gdn_layers
        .values()
        .next()
        .expect("the layer stays in F32");

    let (graph, mut copying) = planned(true);
    let fused = &mut copying.segment_opts[0].plan.decode_fusions;
    let conv = &fused.fused_ssm_conv[&layer.op_conv_silu];
    assert!(conv.snap_out.is_some() && fused.f32_gdn_layers.is_empty());

    // Kept in F32 all the same, the copy would hold whatever was there before.
    let launch = fused.fused_sibling_linear.get_mut(&layer.op_sib);
    launch.expect("one launch for all four").keep_f32 = true;
    fused.f32_gdn_layers.insert(layer.op_gdn, layer.clone());
    let refused = verify_schedule(&graph, &copying).unwrap_err().to_string();
    assert!(refused.contains("must leave a copy"), "{refused}");
}
