//! Plans one gated delta-net layer for a step of one to eight tokens. No device.
use crate::DType;
use crate::author::{AuthorError, BiasMode, MemoryWeightResolver, Net};
use crate::exec::{
    CompiledPlan, ElementwiseOp, ExecTarget, F32DecodeSlot, F32GdnLayerPlan, HardwareBudget,
    OpGraph, OpKind, ScheduleOp, TensorDesc, ValId, WeightEncoding,
    planner::compile_plan_ladder_prepared, verify_schedule,
};
use std::ops::Range;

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

/// `copies`: the step's `rows` tokens can be taken back, so it leaves copies of its history and state.
fn planned(layer: Layer, rows: usize, copies: bool) -> (OpGraph, CompiledPlan) {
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
        ("x", half(&[1, rows, HIDDEN])),
        ("history", half(&[1, 3, QKV])),
        (
            "state",
            TensorDesc::contiguous(vec![1, HV, D, D], DType::F32),
        ),
        ("valid", TensorDesc::contiguous(Vec::new(), DType::I64)),
        ("histories", half(&[1, 3 + rows, QKV])),
        (
            "states",
            TensorDesc::contiguous(vec![rows, HV, D, D], DType::F32),
        ),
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
                &[1, rows, HV],
            )
        };
        let bias = row("dt.bias")?;
        // Read this late, beta can't be a view of `beta_alpha`, whose place is taken by now.
        let beta = n.sigmoid(beta)?;
        let a = row("ssm_a")?;
        let gate = n.mul(a, n.softplus(n.add(alpha, bias)?)?)?;

        let all = n.concat_update_in0_tail(i[1], raw, 1, copies.then_some(i[4]))?;
        let c = n.reshape(n.permute(all, &[0, 2, 1])?, [1, QKV, 1, 3 + rows])?;
        let c = n.conv2d_grouped("conv", c, QKV, [1, 4], [1, 1], [0, 0], QKV, BiasMode::None)?;
        let c = n.silu(n.permute(n.reshape(c, [1, QKV, rows])?, &[0, 2, 1])?)?;
        let heads = |at, h: usize| n.reshape(n.slice(c, 2, at, h * D)?, [1, rows, h, D]);
        let unit = |name, x| {
            n.scale(
                n.rms_norm(name, x, 1e-6 / D as f32)?,
                (D as f32).sqrt().recip(),
            )
        };
        let (q, k) = (unit("q", heads(0, HK)?)?, unit("k", heads(KEY, HK)?)?);
        let v = heads(2 * KEY, HV)?;
        let states = copies.then_some(i[5]);
        let (y, state) =
            n.delta_net_op("net", q, k, v, gate, beta, Some(i[2]), i[3], copies, states)?;

        let w = n.reshape(
            n.weight_tensor("norm.weight", &[D], DType::Bf16)?,
            [1, 1, 1, D],
        )?;
        let y = n.mul(
            n.rms_norm("norm", y, 1e-6)?,
            n.expand(w, &[1, rows, HV, D])?,
        )?;
        let z = n.reshape(z, [1, rows, HV, D])?;
        let z = match layer {
            Layer::Four => n.silu(z)?,
            _ => n.sigmoid(z)?,
        };
        let y = n.mul(y, z)?;
        let out = n.linear("out", n.reshape(y, [1, rows, VAL])?, HIDDEN)?;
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
        .primary()
        .unwrap()
        .clone();
    verify_schedule(&graph, &plan).unwrap();
    (graph, plan)
}

fn in_f32(plan: &CompiledPlan) -> &F32GdnLayerPlan {
    let fused = &plan.segment_opts[0].plan.decode_fusions;
    let layer = fused.f32_gdn_layers.values().next();
    layer.expect("the layer stays in F32")
}

#[test]
fn projections_that_cannot_share_a_launch_each_have_their_own() {
    let (_, plan) = planned(Layer::Two(WeightEncoding::GgmlQ8_0), 1, false);
    let fused = &plan.segment_opts[0].plan.decode_fusions;
    assert!(fused.fused_sibling_linear.is_empty());
    let layer = in_f32(&plan);
    assert_eq!(layer.out_gate.gate, ElementwiseOp::Sigmoid);
    assert_eq!(layer.projections.len(), 2);
}

#[test]
fn a_value_kept_in_f32_without_a_launch_or_a_place_is_refused() {
    // One launch for four projections; `change` gets the second one.
    let refusal = |change: fn(&mut F32GdnLayerPlan, usize, ValId)| {
        let (graph, mut plan) = planned(Layer::Four, 1, false);
        let fused = &mut plan.segment_opts[0].plan.decode_fusions;
        let layer = fused.f32_gdn_layers.values_mut().next().unwrap();
        let second = &fused.fused_sibling_linear[&layer.projections[0]].members[1];
        change(layer, second.op_idx, second.out_val);
        verify_schedule(&graph, &plan).unwrap_err().to_string()
    };
    let why = refusal(|layer, op, _| layer.projections[0] = op);
    assert!(why.contains("another launch"), "{why}");
    let why = refusal(|layer, _, out| layer.f32_val_slots.retain(|&(v, _)| v != out));
    assert!(why.contains("kept in F32 but has no slot"), "{why}");
}

/// The values a layer keeps in F32: piece of the scratch, bytes, launch that writes and last that reads.
fn lives(graph: &OpGraph, plan: &CompiledPlan) -> Vec<(bool, Range<u64>, usize, usize)> {
    let opts = &plan.segment_opts[0].plan;
    let layer = in_f32(plan);
    let ops = |idx: usize| match &plan.schedule[idx] {
        ScheduleOp::ComputeNode {
            node_id,
            input_slices,
            output_slices,
            ..
        } => Some((
            &graph.node(*node_id).unwrap().op,
            input_slices,
            output_slices,
        )),
        _ => None,
    };
    let skipped =
        |idx: usize| opts.skip_ops.contains(&idx) || opts.decode_fusions.skip_ops.contains(&idx);
    let mut launches = [
        layer.op_decay,
        layer.op_conv_silu,
        layer.op_l2_anchor,
        layer.op_gdn,
        layer.op_ymul,
        layer.op_ssm_out,
    ];
    launches.sort_unstable();
    let launched = |idx: usize| match skipped(idx) {
        true => *launches.iter().find(|&&launch| launch > idx).unwrap(),
        false => idx,
    };
    let view = |idx: usize| {
        let op = ops(idx).unwrap().0;
        skipped(idx) && matches!(op, OpKind::Slice { .. } | OpKind::Reshape { .. })
    };
    let written = |mut v: ValId| loop {
        let by = |idx: &usize| ops(*idx).is_some_and(|(_, _, outs)| outs.iter().any(|o| o.0 == v));
        let idx = (0..plan.schedule.len()).find(by).unwrap();
        if !view(idx) {
            return launched(idx);
        }
        v = ops(idx).unwrap().1[0].0;
    };
    let read = |v: ValId| {
        (0..plan.schedule.len())
            .filter(|&idx| ops(idx).is_some_and(|(_, ins, _)| ins.iter().any(|i| i.0 == v)))
            .filter(|&idx| !view(idx))
            .map(launched)
            .max()
    };
    let mut lives = Vec::new();
    for &(v, slot) in &layer.f32_val_slots {
        let numel = graph.value_desc(v).unwrap().numel().unwrap();
        let stride = layer.f32_strides.iter().find(|s| s.0 == v);
        let elems = stride.map_or(numel, |s| (layer.rows - 1) * s.1 + numel / layer.rows);
        let (attn, at) = match slot {
            F32DecodeSlot::Lin(at) => (false, at),
            F32DecodeSlot::Attn(at) => (true, at),
            F32DecodeSlot::Res => unreachable!(),
        };
        let from = written(v);
        lives.push((
            attn,
            at..at + 4 * elems as u64,
            from,
            read(v).unwrap_or(from),
        ));
    }
    let history = layer.hist_tmp_attn_off..layer.hist_tmp_attn_off + 4 * 3 * QKV as u64;
    lives.push((true, history, layer.op_conv_silu, layer.op_conv_silu));
    lives
}

#[test]
fn nothing_kept_in_f32_is_overwritten_before_it_is_read() {
    let layers = [
        Layer::Four,
        Layer::Two(WeightEncoding::GgmlQ8_0),
        Layer::Two(WeightEncoding::Bf16),
        Layer::Two(WeightEncoding::GgmlQ4K),
        Layer::BetaFirst,
    ];
    for (layer, rows, copies) in layers
        .into_iter()
        .flat_map(|l| [1, 2, 3, 8].map(|rows| (l, rows)))
        .flat_map(|(l, rows)| [false, true].map(|copies| (l, rows, copies)))
    {
        let (graph, plan) = planned(layer, rows, copies);
        assert_eq!(in_f32(&plan).rows, rows);
        let lives = lives(&graph, &plan);
        for (attn, bytes, from, to) in &lives {
            for (other_attn, other, at, _) in &lives {
                let overlap = bytes.start < other.end && other.start < bytes.end;
                let in_place = at == to && bytes.start == other.start;
                assert!(
                    attn != other_attn || !overlap || at <= from || at > to || in_place,
                    "{rows} tokens: {bytes:?} of launch {from} is read by {to}, but {at} writes {other:?}"
                );
            }
        }
    }
}
