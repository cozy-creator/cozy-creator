//! Exercise the public recorder contract without a model or device.
use std::collections::BTreeMap;

use crate::author::{AuthorError, MemoryWeightResolver, Net, decode_f32_slice, encode_f32_slice};
use crate::exec::{
    ElementwiseOp, ExecBackend, HardwareBudget, LiveExecBackend, OpKind, TensorDesc,
    compile_plan_ladder, execute_plan,
};
use crate::{DType, Engine, SmArch};

fn budget() -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 64 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

fn desc(shape: &[usize]) -> TensorDesc {
    TensorDesc::contiguous(shape.to_vec(), DType::F32)
}

#[test]
fn implicit_broadcast_is_rejected_while_recording_all_binary_ops() {
    // [2,1] used to pass because two divides six. Repeating its flat bytes
    // alternates rows' values instead of applying a single value to each row.
    let rhs_shapes: &[&[usize]] = &[&[2, 1], &[1, 3], &[3], &[], &[3, 2], &[6]];
    for &rhs in rhs_shapes {
        for op in ["add", "sub", "mul"] {
            for (a, b) in [(&[2, 3][..], rhs), (rhs, &[2, 3][..])] {
                let result = Net::record(
                    &[("a", desc(a)), ("b", desc(b))],
                    &MemoryWeightResolver::new(),
                    |net, inputs| match op {
                        "add" => net.add(inputs[0], inputs[1]),
                        "sub" => net.subtract(inputs[0], inputs[1]),
                        _ => net.mul(inputs[0], inputs[1]),
                    },
                );
                let Err(AuthorError::InvalidShape { detail, .. }) = result else {
                    panic!("{op} must reject {a:?} and {b:?} before planning");
                };
                assert!(detail.contains(&format!("{a:?}")) && detail.contains(&format!("{b:?}")));
                assert!(detail.contains("expand") && detail.contains(&DType::F32.to_string()));
            }
        }
    }
}

#[test]
fn mismatch_reports_both_operand_types_and_shapes() {
    let rhs = TensorDesc::contiguous(vec![2, 3], DType::Bf16);
    let result = Net::record(
        &[("a", desc(&[2, 3])), ("b", rhs)],
        &MemoryWeightResolver::new(),
        |net, inputs| net.add(inputs[0], inputs[1]),
    );
    let Err(AuthorError::InvalidShape { detail, .. }) = result else {
        panic!("implicit type conversion should fail");
    };
    assert_eq!(detail.matches("[2, 3]").count(), 2);
    assert!(detail.contains(&DType::F32.to_string()));
    assert!(detail.contains(&DType::Bf16.to_string()));
}

#[test]
fn explicit_rows_and_scalar_scale_use_matching_operands_on_cpu() {
    let graph = Net::record(
        &[("x", desc(&[2, 3])), ("row", desc(&[1, 3]))],
        &MemoryWeightResolver::new(),
        |net, inputs| {
            let expanded = net.concat(&[inputs[1], inputs[1]], 0)?;
            let x = net.scale(inputs[0], 2.0)?;
            let sum = net.add(x, expanded)?;
            let difference = net.subtract(sum, inputs[0])?;
            net.mul(difference, expanded)
        },
    )
    .unwrap();
    assert_eq!(graph.nodes.len(), 5);
    assert!(matches!(graph.nodes[0].op, OpKind::Concat { axis: 0, .. }));
    assert!(matches!(
        graph.nodes[1].op,
        OpKind::Elementwise(ElementwiseOp::Scale(_))
    ));
    for node in &graph.nodes[2..] {
        assert_eq!(node.inputs.len(), 2);
        for &id in node.inputs.iter().chain(&node.outputs) {
            assert_eq!(graph.value_desc(id), Some(&desc(&[2, 3])));
        }
    }
    let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm89));

    let ladder = compile_plan_ladder(&graph, backend.target(), &budget()).unwrap();
    let bytes = |data: &[f32]| encode_f32_slice(data, DType::F32).unwrap();
    let inputs = BTreeMap::from([
        (graph.inputs[0], bytes(&[1., 2., 3., 4., 5., 6.])),
        (graph.inputs[1], bytes(&[2., 3., 4.])),
    ]);
    let out = execute_plan(&graph, ladder.primary().unwrap(), &mut backend, &inputs).unwrap();
    let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();
    assert_eq!(got, [6., 15., 28., 12., 24., 40.]);
    assert_eq!(out.allocations_during_run, 0);
}

#[test]
fn identical_scalar_and_vector_operands_record_one_op() {
    for shape in [&[][..], &[3][..], &[1, 3][..], &[2, 3][..]] {
        let graph = Net::record(
            &[("a", desc(shape)), ("b", desc(shape))],
            &MemoryWeightResolver::new(),
            |net, inputs| net.subtract(inputs[0], inputs[1]),
        )
        .unwrap();
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(graph.value_desc(graph.outputs[0]), Some(&desc(shape)));
    }
}

// GraphBuilder bypasses Net. Both CPU backends must refuse malformed operand
// descriptors before reading adjacent arena data or implicitly cycling input B.
fn lower_binary<B: ExecBackend>(
    backend: &mut B,
    op: ElementwiseOp,
    operands: &[TensorDesc],
    output: TensorDesc,
) -> Result<Vec<f32>, crate::exec::ExecError> {
    use crate::exec::{GraphBuilder, PrecisionReq};
    let mut g = GraphBuilder::new();
    let mut input_data = BTreeMap::new();
    let inputs = operands
        .iter()
        .enumerate()
        .map(|(i, descriptor)| {
            let id = g.input(format!("x{i}"), descriptor.clone());
            let values: Vec<_> = (1..=descriptor.numel().unwrap())
                .map(|x| x as f32 + 2.0 * i as f32)
                .collect();
            input_data.insert(id, encode_f32_slice(&values, descriptor.dtype).unwrap());
            id
        })
        .collect();
    let y = g.push_op(
        "binary",
        OpKind::Elementwise(op),
        inputs,
        vec![("y".into(), output)],
        PrecisionReq::exact_dense(),
        &[],
        &[],
    )[0];
    g.mark_output(y);
    let graph = g.finish().unwrap();

    let ladder = compile_plan_ladder(&graph, backend.target(), &budget()).unwrap();
    let out = execute_plan(&graph, ladder.primary().unwrap(), backend, &input_data)?;
    Ok(decode_f32_slice(&out.outputs[&y], DType::F32).unwrap())
}

fn check_lower_binary(backend: &mut impl ExecBackend) {
    use crate::exec::{CheckError, ExecError};
    let full = desc(&[2, 3]);
    for (op, expected) in [
        (ElementwiseOp::Add, [4., 6., 8., 10., 12., 14.]),
        (ElementwiseOp::Sub, [-2.; 6]),
        (ElementwiseOp::Mul, [3., 8., 15., 24., 35., 48.]),
    ] {
        let both = [full.clone(), full.clone()];
        for (inputs, output) in [
            (vec![full.clone(), desc(&[2, 1])], full.clone()),
            (vec![desc(&[3]), full.clone()], full.clone()),
            (vec![full.clone(), desc(&[3, 2])], full.clone()),
            (vec![full.clone(), desc(&[1, 2, 3])], full.clone()),
            (
                vec![full.clone(), TensorDesc::contiguous([2, 3], DType::Bf16)],
                full.clone(),
            ),
            (both.to_vec(), desc(&[6])),
            (vec![full.clone()], full.clone()),
            (vec![full.clone(); 3], full.clone()),
        ] {
            let got = lower_binary(backend, op, &inputs, output.clone());
            assert!(
                matches!(&got,Err(ExecError::CheckFailed(CheckError::InvalidNodeBinding{detail,..})) if detail.contains("elementwise")),
                "{op:?} accepted {inputs:?} -> {output:?} or returned the wrong error: {got:?}"
            );
        }
        assert_eq!(
            lower_binary(backend, op, &both, full.clone()).unwrap(),
            expected
        );
    }
}

#[test]
fn cpu_reference_rejects_bad_elementwise_graphs_below_net() {
    check_lower_binary(&mut crate::exec::CpuRefBackend::new());
}

#[test]
fn cpu_live_rejects_bad_elementwise_graphs_below_net() {
    check_lower_binary(&mut LiveExecBackend::new(Engine::cpu(SmArch::Sm89)));
}

#[test]
fn direct_cpu_dispatch_refuses_mismatched_views_before_reading() {
    fn check(backend: &mut impl ExecBackend) {
        use crate::exec::{CheckError, ExecError};
        let d = desc(&[2, 3]);
        let graph = Net::record(
            &[("a", d.clone()), ("b", d.clone())],
            &MemoryWeightResolver::new(),
            |net, x| net.add(x[0], x[1]),
        )
        .unwrap();
        let ladder = compile_plan_ladder(&graph, backend.target(), &budget()).unwrap();
        let plan = ladder.primary().unwrap();
        backend.prepare(&graph, plan, 0).unwrap();
        let slice = |id| (id, plan.arena.value_slices[&id]);
        let a = slice(graph.inputs[0]);
        let b = slice(graph.inputs[1]);
        let y = slice(graph.outputs[0]);
        let mut run = |rhs: &TensorDesc, binding| {
            backend.execute_node(
                &graph.nodes[0],
                "cpu_ref_elementwise",
                &[&d, rhs],
                &[a, binding],
                &[&d],
                &[y],
                None,
                None,
            )
        };
        assert!(matches!(
            run(&desc(&[3, 2]), b),
            Err(ExecError::CheckFailed(
                CheckError::InvalidNodeBinding { .. }
            ))
        ));
        let mut short = b;
        short.1.len -= 4;
        assert!(
            matches!(run(&d,short),Err(ExecError::Backend{detail,..}) if detail.contains("slice"))
        );
        assert!(run(&d, a).is_err());
        run(&d, b).unwrap();
    }
    check(&mut crate::exec::CpuRefBackend::new());
    check(&mut LiveExecBackend::new(Engine::cpu(SmArch::Sm89)));
}

#[test]
fn scale_by_accepts_one_element_scalar_and_rejects_malformed_operands() {
    use crate::exec::{CheckError, ExecError};

    fn check_backend(backend: &mut impl ExecBackend) {
        let full = desc(&[2, 3]);
        // High-level Net::scale_by (matching F32 dtype and Bf16 x F32 scalar).
        let graph = Net::record(
            &[("x", full.clone()), ("s", desc(&[1]))],
            &MemoryWeightResolver::new(),
            |net, inputs| net.scale_by(inputs[0], inputs[1]),
        )
        .unwrap();
        let ladder = compile_plan_ladder(&graph, backend.target(), &budget()).unwrap();
        let inputs = BTreeMap::from([
            (
                graph.inputs[0],
                encode_f32_slice(&[1., 2., 3., 4., 5., 6.], DType::F32).unwrap(),
            ),
            (graph.inputs[1], encode_f32_slice(&[2.5], DType::F32).unwrap()),
        ]);
        let out = execute_plan(&graph, ladder.primary().unwrap(), backend, &inputs).unwrap();
        let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();
        assert_eq!(got, [2.5, 5.0, 7.5, 10.0, 12.5, 15.0]);

        // Lower-level ScaleBy accepts 1-element scalars ([1] and []) of matching dtype.
        for scalar_shape in [&[1][..], &[][..]] {
            assert_eq!(
                lower_binary(
                    backend,
                    ElementwiseOp::ScaleBy,
                    &[full.clone(), desc(scalar_shape)],
                    full.clone(),
                )
                .unwrap(),
                [3., 6., 9., 12., 15., 18.]
            );
        }

        // Rejects non-scalar RHS, mismatched scalar dtype, wrong output shape, and wrong arity.
        for (bad_inputs, bad_output) in [
            (vec![full.clone(), desc(&[2])], full.clone()),
            (vec![full.clone(), desc(&[2, 1])], full.clone()),
            (vec![full.clone(), full.clone()], full.clone()),
            (
                vec![full.clone(), TensorDesc::contiguous([1], DType::Bf16)],
                full.clone(),
            ),
            (vec![full.clone(), desc(&[1])], desc(&[6])),
            (vec![full.clone()], full.clone()),
            (vec![full.clone(), desc(&[1]), desc(&[1])], full.clone()),
        ] {
            let got = lower_binary(backend, ElementwiseOp::ScaleBy, &bad_inputs, bad_output.clone());
            assert!(
                matches!(
                    &got,
                    Err(ExecError::CheckFailed(CheckError::InvalidNodeBinding { detail, .. }))
                    if detail.contains("ScaleBy")
                ),
                "ScaleBy accepted {bad_inputs:?} -> {bad_output:?} or returned wrong error: {got:?}"
            );
        }

        // Direct CPU dispatch checks the scalar's 1-element slice bounds separately from x's slice.
        let plan = ladder.primary().unwrap();
        backend.prepare(&graph, plan, 0).unwrap();
        let x_slice = (graph.inputs[0], plan.arena.value_slices[&graph.inputs[0]]);
        let s_slice = (graph.inputs[1], plan.arena.value_slices[&graph.inputs[1]]);
        let y_slice = (graph.outputs[0], plan.arena.value_slices[&graph.outputs[0]]);
        let scalar_desc = desc(&[1]);
        let mut short_s = s_slice;
        short_s.1.len -= 1;
        assert!(matches!(
            backend.execute_node(
                &graph.nodes[0],
                "cpu_ref_elementwise",
                &[&full, &scalar_desc],
                &[x_slice, short_s],
                &[&full],
                &[y_slice],
                None,
                None,
            ),
            Err(ExecError::Backend { detail, .. }) if detail.contains("slice")
        ));
        backend
            .execute_node(
                &graph.nodes[0],
                "cpu_ref_elementwise",
                &[&full, &scalar_desc],
                &[x_slice, s_slice],
                &[&full],
                &[y_slice],
                None,
                None,
            )
            .unwrap();
    }

    check_backend(&mut crate::exec::CpuRefBackend::new());
    check_backend(&mut LiveExecBackend::new(Engine::cpu(SmArch::Sm89)));
}
