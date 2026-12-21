//! Exercise the public recorder contract without a model or device.
use std::collections::BTreeMap;

use crate::author::{AuthorError, MemoryWeightResolver, Net, decode_f32_slice, encode_f32_slice};
use crate::exec::{
    ElementwiseOp, ExecBackend, HardwareBudget, LiveExecBackend, OpKind, TensorDesc,
    compile_plan_ladder, execute_plan,
};
use crate::{DType, Engine, SmArch};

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
    assert!(matches!(graph.nodes[0].op, OpKind::Concat { axis: 0 }));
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
    let budget = HardwareBudget {
        usable_vram_bytes: 64 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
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
