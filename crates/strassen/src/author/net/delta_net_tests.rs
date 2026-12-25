//! Plans one gated delta-net layer for a one-token step. No device.
use crate::DType;
use crate::author::{AuthorError, BiasMode, MemoryWeightResolver, Net};
use crate::exec::{
    CompiledPlan, ElementwiseOp, ExecTarget, F32DecodeSlot, F32GdnLayerPlan, HardwareBudget,
    OpGraph, TensorDesc, ValId, WeightEncoding, planner::compile_plan_ladder_prepared,
    verify_schedule,
};

const HIDDEN: usize = 512;
const HK: usize = 4;
const HV: usize = 8;
const D: usize = 64;
const KEY: usize = HK * D;
const VAL: usize = HV * D;
const QKV: usize = 2 * KEY + VAL;

/// Which projections a layer has, and in what order.
#[derive(Clone, Copy)]
enum Layer {
    /// Qwen3.5's: queries, gate, beta and alpha each by its own, a SiLU gate.
    Four,
    /// Qwen4's: queries with the gate, beta with alpha in this encoding, a sigmoid gate.
    Two(WeightEncoding),
    /// The same two, beta and alpha first.
    BetaFirst,
}

/// `copies`: the step can be taken back, so it leaves its history from before.
fn planned(layer: Layer, copies: bool) -> (OpGraph, CompiledPlan) {
    let beta_alpha = match layer {
        Layer::Two(encoding) => encoding,
        _ => WeightEncoding::GgmlQ4K,
    };
    let mut r = MemoryWeightResolver::new();
    for (key, shape, encoding) in [
        (
            "qkv_gate.weight",
            vec![QKV + VAL, HIDDEN],
            WeightEncoding::GgmlQ4K,
        ),
        ("beta_alpha.weight", vec![2 * HV, HIDDEN], beta_alpha),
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
        let project = |name, wide| n.linear(name, i[0], wide);
        let halves =
            |x, at, rest| Ok::<_, AuthorError>((n.slice(x, 2, 0, at)?, n.slice(x, 2, at, rest)?));
        let ((raw, z), (beta, alpha)) = match layer {
            Layer::Four => (
                (project("qkv", QKV)?, project("z", VAL)?),
                (project("beta", HV)?, project("alpha", HV)?),
            ),
            Layer::Two(_) => (
                halves(project("qkv_gate", QKV + VAL)?, QKV, VAL)?,
                halves(project("beta_alpha", 2 * HV)?, HV, HV)?,
            ),
            Layer::BetaFirst => {
                let beta_alpha = halves(project("beta_alpha", 2 * HV)?, HV, HV)?;
                (
                    halves(project("qkv_gate", QKV + VAL)?, QKV, VAL)?,
                    beta_alpha,
                )
            }
        };
        let row = |key| {
            n.expand(
                n.reshape(n.weight_tensor(key, &[HV], DType::Bf16)?, [1, 1, HV])?,
                &[1, 1, HV],
            )
        };
        let bias = row("dt.bias")?;
        // Read this late, beta can't be a view of `beta_alpha`, whose place is taken by now.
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
        let z = n.reshape(z, [1, 1, HV, D])?;
        let z = match layer {
            Layer::Four => n.silu(z)?,
            _ => n.sigmoid(z)?,
        };
        let y = n.mul(y, z)?;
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

/// Keeps `layer`, as another plan has it, in F32 here too, and says why the check refuses it.
fn refused(graph: &OpGraph, plan: &mut CompiledPlan, layer: &F32GdnLayerPlan) -> String {
    let fused = &mut plan.segment_opts[0].plan.decode_fusions;
    assert!(fused.f32_gdn_layers.is_empty());
    if let Some(launch) = fused.fused_sibling_linear.get_mut(&layer.op_sib) {
        launch.keep_f32 = true;
    }
    fused.f32_gdn_layers.insert(layer.op_gdn, layer.clone());
    verify_schedule(graph, plan).unwrap_err().to_string()
}

fn in_f32(plan: &CompiledPlan) -> &F32GdnLayerPlan {
    let fused = &plan.segment_opts[0].plan.decode_fusions;
    let layer = fused.f32_gdn_layers.values().next();
    layer.expect("the layer stays in F32")
}

#[test]
fn only_a_layer_whose_projections_have_their_own_launch_is_kept_in_f32() {
    // Whether the second projection joins the first one's launch depends on where the arena puts them.
    for layer in [
        Layer::Two(WeightEncoding::GgmlQ8_0),
        Layer::Two(WeightEncoding::GgmlQ4K),
        Layer::BetaFirst,
    ] {
        let (_, plan) = planned(layer, false);
        let fused = &plan.segment_opts[0].plan.decode_fusions;
        assert_eq!(fused.fused_sibling_linear.len() + fused.f32_gdn_layers.len(), 1);
    }
    let (_, alone) = planned(Layer::Two(WeightEncoding::GgmlQ8_0), false);
    assert_eq!(in_f32(&alone).out_gate.gate, ElementwiseOp::Sigmoid);
}

#[test]
fn a_projection_kept_in_f32_without_a_launch_or_a_place_is_refused() {
    // One launch for four projections; `change` gets the second one.
    let refusal = |change: fn(&mut F32GdnLayerPlan, usize, ValId)| {
        let (graph, mut plan) = planned(Layer::Four, false);
        let fused = &mut plan.segment_opts[0].plan.decode_fusions;
        let layer = fused.f32_gdn_layers.values_mut().next().unwrap();
        let second = &fused.fused_sibling_linear[&layer.op_sib].members[1];
        change(layer, second.op_idx, second.out_val);
        verify_schedule(&graph, &plan).unwrap_err().to_string()
    };
    let why = refusal(|layer, op, _| layer.op_sib = op);
    assert!(why.contains("another launch"), "{why}");
    let why = refusal(|layer, _, out| layer.f32_val_slots.retain(|&(v, _)| v != out));
    assert!(why.contains("kept in F32 but has no slot"), "{why}");
}

#[test]
fn a_layer_that_leaves_a_copy_of_its_history_is_not_kept_in_f32() {
    let (_, plain) = planned(Layer::Four, false);
    let (graph, mut copying) = planned(Layer::Four, true);
    let why = refused(&graph, &mut copying, in_f32(&plain));
    assert!(why.contains("must leave a copy"), "{why}");
}
