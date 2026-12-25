//! Merged steps read some values later than the graph does. Plans recurrent layers for prompt passes of many
//! lengths and looks at where those values lie. No device.
use crate::DType;
use crate::author::{BiasMode, MemoryWeightResolver, Net};
use crate::exec::{
    ArenaSlice, CompiledPlan, ExecTarget, HardwareBudget, OpGraph, OpKind, PlanError, ScheduleOp,
    TensorDesc, WeightEncoding, planner::compile_plan_ladder_prepared, verify_schedule,
};

/// A model's recurrent layers: hidden size, key heads, value heads, head size.
struct Model {
    hidden: usize,
    hk: usize,
    hv: usize,
    d: usize,
    /// One projection for queries, keys, values and gate, one for beta and alpha, and a sigmoid gate.
    joined: bool,
}

const QWEN4: Model = Model { hidden: 2048, hk: 16, hv: 32, d: 128, joined: true };
const QWEN35_9B: Model = Model { hidden: 4096, hk: 16, hv: 32, d: 128, joined: false };
const LAYERS: usize = 4;

fn planned(m: &Model, rows: usize) -> (OpGraph, CompiledPlan) {
    let (key, val) = (m.hk * m.d, m.hv * m.d);
    let qkv = 2 * key + val;
    let q4 = WeightEncoding::GgmlQ4K;
    let mut r = MemoryWeightResolver::new();
    for (name, shape, encoding) in [
        ("both.weight", vec![qkv + val, m.hidden], q4),
        ("beta_alpha.weight", vec![2 * m.hv, m.hidden], q4),
        ("qkv.weight", vec![qkv, m.hidden], q4),
        ("z.weight", vec![val, m.hidden], q4),
        ("beta.weight", vec![m.hv, m.hidden], q4),
        ("alpha.weight", vec![m.hv, m.hidden], q4),
        ("out.weight", vec![m.hidden, val], q4),
        ("conv.weight", vec![qkv, 1, 1, 4], WeightEncoding::F32),
        ("dt.bias", vec![m.hv], WeightEncoding::F32),
        ("ssm_a", vec![m.hv], WeightEncoding::F32),
        ("norm.weight", vec![m.d], WeightEncoding::F32),
    ] {
        r.insert_shaped("model", name, shape, encoding).unwrap();
    }
    let half = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::Bf16);
    let state = TensorDesc::contiguous(vec![1, m.hv, m.d, m.d], DType::F32);
    let names: Vec<_> = (0..LAYERS)
        .map(|l| (format!("history{l}"), format!("state{l}")))
        .collect();
    let mut inputs = vec![
        ("x", half(&[1, rows, m.hidden])),
        ("valid", TensorDesc::contiguous(Vec::new(), DType::I64)),
    ];
    for (history, kept) in &names {
        inputs.push((history, half(&[1, 3, qkv])));
        inputs.push((kept, state.clone()));
    }
    let graph = Net::record_multi(&inputs, &r, |n, i| {
        // The residual stream isn't a graph input, as in a model.
        let mut x = n.add(i[0], i[0])?;
        let mut outputs = Vec::new();
        for layer in 0..LAYERS {
            let (history, state) = (i[2 + 2 * layer], i[3 + 2 * layer]);
            let normed = n.rms_norm("in", x, 1e-6)?;
            let project = |name, wide| n.linear(name, normed, wide);
            let (raw, z, beta, alpha) = if m.joined {
                let (both, ba) = (project("both", qkv + val)?, project("beta_alpha", 2 * m.hv)?);
                (
                    n.slice(both, 2, 0, qkv)?,
                    n.slice(both, 2, qkv, val)?,
                    n.slice(ba, 2, 0, m.hv)?,
                    n.slice(ba, 2, m.hv, m.hv)?,
                )
            } else {
                (project("qkv", qkv)?, project("z", val)?, project("beta", m.hv)?, project("alpha", m.hv)?)
            };
            let row = |key| {
                let one = n.reshape(n.weight_tensor(key, &[m.hv], DType::Bf16)?, [1, 1, m.hv])?;
                n.expand(one, &[1, rows, m.hv])
            };
            let gate = n.mul(row("ssm_a")?, n.softplus(n.add(alpha, row("dt.bias")?)?)?)?;
            let beta = n.sigmoid(beta)?;

            let all = n.concat_update_in0_tail(history, raw, 1, None)?;
            let c = n.reshape(n.permute(all, &[0, 2, 1])?, [1, qkv, 1, 3 + rows])?;
            let c = n.conv2d_grouped("conv", c, qkv, [1, 4], [1, 1], [0, 0], qkv, BiasMode::None)?;
            let c = n.silu(n.permute(n.reshape(c, [1, qkv, rows])?, &[0, 2, 1])?)?;
            let heads = |at, h: usize| n.reshape(n.slice(c, 2, at, h * m.d)?, [1, rows, h, m.d]);
            let unit = |name, x| {
                n.scale(n.rms_norm(name, x, 1e-6 / m.d as f32)?, (m.d as f32).sqrt().recip())
            };
            let (q, k) = (unit("q", heads(0, m.hk)?)?, unit("k", heads(key, m.hk)?)?);
            let v = heads(2 * key, m.hv)?;
            let (y, kept) = n.delta_net_op("net", q, k, v, gate, beta, Some(state), i[1], false, None)?;
            outputs.push(kept);

            let w = n.reshape(n.weight_tensor("norm.weight", &[m.d], DType::Bf16)?, [1, 1, 1, m.d])?;
            let y = n.mul(n.rms_norm("norm", y, 1e-6)?, n.expand(w, &[1, rows, m.hv, m.d])?)?;
            let z = n.reshape(z, [1, rows, m.hv, m.d])?;
            let y = n.mul(y, if m.joined { n.sigmoid(z)? } else { n.silu(z)? })?;
            x = n.add(x, n.linear("out", n.reshape(y, [1, rows, val])?, m.hidden)?)?;
        }
        outputs.push(x);
        Ok(outputs)
    })
    .unwrap();
    let budget = HardwareBudget {
        usable_vram_bytes: 16 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    // A quantised product keeps its input in 8 bits and its result in F32, the net its values in F32.
    let plan = compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &budget, |node, _| {
        let bytes = match &node.op {
            OpKind::Linear { in_features, out_features, .. } => {
                let padded = rows.next_multiple_of(128).max(rows + 32);
                (padded * in_features * 9 / 8).next_multiple_of(256) + rows * out_features * 4
            }
            OpKind::DeltaNet { .. } => rows * (2 * key + 2 * val) * 4,
            _ => 0,
        };
        Ok::<_, PlanError>(bytes as u64)
    })
    .unwrap()
    .plans
    .remove(0);
    verify_schedule(&graph, &plan).unwrap();
    (graph, plan)
}

/// The place of what step `at` writes.
fn result(plan: &CompiledPlan, at: usize) -> ArenaSlice {
    let ScheduleOp::ComputeNode { output_slices, .. } = &plan.schedule[at] else {
        panic!("step {at} computes nothing");
    };
    output_slices[0].1
}

#[test]
fn every_length_keeps_what_a_merged_step_still_reads() {
    for (name, model) in [("Qwen4", &QWEN4), ("Qwen3.5 9B", &QWEN35_9B)] {
        for rows in (33..512).step_by(53).chain([488, 510, 512, 2048, 4096]) {
            let (_, plan) = planned(model, rows);
            let fused = &plan.segment_opts[0].plan.decode_fusions;
            let case = format!("{name}, {rows} tokens");
            assert_eq!(fused.fused_ssm_conv.len(), LAYERS, "{case}");
            assert_eq!(fused.fused_gdn_decay_beta.len(), LAYERS, "{case}");
            assert_eq!(fused.fused_sigmoid_gate.len(), if model.joined { LAYERS } else { 0 }, "{case}");
            for (&at, conv) in &fused.fused_ssm_conv {
                let (out, raw) = (result(&plan, at), conv.raw_slice);
                assert!(!out.overlaps_bytes(&raw).unwrap(), "{case}: {out:?} over {raw:?}");
            }
        }
    }
}

#[test]
fn a_plan_whose_convolution_writes_over_unread_rows_is_refused() {
    let (graph, mut plan) = planned(&QWEN4, 510);
    let at = *plan.segment_opts[0].plan.decode_fusions.fused_ssm_conv.keys().next().unwrap();
    let out = result(&plan, at);
    let fused = &mut plan.segment_opts[0].plan.decode_fusions.fused_ssm_conv;
    fused.get_mut(&at).unwrap().raw_slice.offset = out.offset;
    let why = verify_schedule(&graph, &plan).unwrap_err().to_string();
    assert!(why.contains("rows it still reads"), "{why}");
}
