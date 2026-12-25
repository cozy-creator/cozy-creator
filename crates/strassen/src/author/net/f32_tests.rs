use std::collections::BTreeMap;

use crate::author::{AuthorError, MemoryWeightResolver, Net, decode_f32_slice, encode_f32_slice};
use crate::exec::planner::op_is_physically_row_stripeable;
use crate::exec::{
    ExecBackend, HardwareBudget, LiveExecBackend, TensorDesc, WeightEncoding, compile_plan_ladder,
    execute_plan,
};
use crate::{DType, Engine, Layout, SmArch};

fn dense(dims: &[usize]) -> TensorDesc {
    TensorDesc::contiguous(dims.to_vec(), DType::F32)
}

#[test]
fn row_ops_reject_non_f32_or_strided_operands_before_planning() {
    let resolver = MemoryWeightResolver::new();
    let valid = dense(&[1, 2, 3, 4]);
    for (dtype, layout) in [
        (DType::Bf16, Layout::Contiguous),
        (DType::Fp16, Layout::Contiguous),
        (DType::F32, Layout::Strided),
    ] {
        let bad = TensorDesc::new(valid.shape.clone(), dtype, layout);
        let args = [("bad", bad), ("valid", valid.clone())];
        for result in [
            Net::record(&args, &resolver, |n, x| n.l2_normalize_rows(x[0], 1e-12)),
            Net::record(&args, &resolver, |n, x| n.bmm_nt(x[0], x[1])),
            Net::record(&args, &resolver, |n, x| n.bmm_nt(x[1], x[0])),
            Net::record(&args, &resolver, |n, x| n.scale_softmax_rows(x[0], None)),
        ] {
            assert!(
                matches!(result, Err(AuthorError::InvalidShape { .. })),
                "accepted {dtype} {layout:?}"
            );
        }
    }
}

#[test]
fn inconsistent_row_geometry_is_rejected() {
    let resolver = MemoryWeightResolver::new();
    for bad in [
        dense(&[1, 2, 3]),
        dense(&[1, 2, 3, 0]),
        dense(&[1, 65536, 65536, 1]),
        TensorDesc::new([1, 2, 3, 4], DType::F32, Layout::Bshd),
    ] {
        assert!(
            Net::record(&[("x", bad)], &resolver, |n, x| n
                .scale_softmax_rows(x[0], None))
            .is_err()
        );
    }
    for bad in [
        dense(&[]),
        dense(&[2, 0]),
        dense(&[1, i32::MAX as usize + 1]),
    ] {
        assert!(
            Net::record(&[("x", bad)], &resolver, |n, x| n
                .l2_normalize_rows(x[0], 1e-12))
            .is_err()
        );
    }
    for (a, b) in [
        ([1, 2, 0], [1, 3, 0]),
        ([1, 2, 4], [2, 3, 4]),
        ([1, 2, 4], [1, 3, 5]),
    ] {
        assert!(
            Net::record(&[("a", dense(&a)), ("b", dense(&b))], &resolver, |n, x| n
                .bmm_nt(x[0], x[1]))
            .is_err()
        );
    }
}

#[test]
fn temperature_requires_a_full_f32_value_per_head() {
    let inputs = [("scores", dense(&[1, 2, 3, 4]))];
    let record = |resolver: &MemoryWeightResolver| {
        Net::record(&inputs, resolver, |net, x| {
            net.sub("attn")
                .scale_softmax_rows(x[0], Some("temperature"))
        })
    };
    let mut weights = MemoryWeightResolver::new();
    weights
        .insert_bf16("model", "attn.temperature", [2, 1, 1])
        .unwrap();
    assert!(record(&weights).is_err());
    weights
        .insert_f32("model", "attn.temperature", [1, 2, 1])
        .unwrap();
    assert!(matches!(
        record(&weights),
        Err(AuthorError::WeightShapeMismatch { .. })
    ));
    weights.insert("model", "attn.temperature", 8, WeightEncoding::F16);
    let err = record(&weights).unwrap_err().to_string();
    assert!(err.contains("model:attn.temperature") && err.contains("F32"));
    for bytes in [0, 4, 12] {
        weights.insert("model", "attn.temperature", bytes, WeightEncoding::F32);
        assert!(record(&weights).is_err());
    }
    // A resolver may know the flat byte count before it learns the dimensions.
    weights.insert("model", "attn.temperature", 8, WeightEncoding::F32);
    assert!(record(&weights).is_ok());
    let scores = TensorDesc::new([1, 2, 3, 4], DType::F32, Layout::Bhsd);
    let graph = Net::record(&[("x", scores.clone())], &weights, |n, x| {
        n.scale_softmax_rows(x[0], Some("attn.temperature"))
    })
    .unwrap();
    assert_eq!(graph.value_desc(graph.outputs[0]), Some(&scores));
}

#[test]
fn dense_f32_rows_execute_per_head_with_and_without_temperature() {
    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_f32("model", "temperature", [2, 1, 1])
        .unwrap();
    let inputs = [("a", dense(&[1, 2, 1, 2])), ("b", dense(&[1, 2, 2, 2]))];
    let graph = Net::record_multi(&inputs, &resolver, |n, x| {
        let a = n.l2_normalize_rows(x[0], 1e-12)?;
        let scores = n.bmm_nt(a, x[1])?;
        Ok(vec![
            scores,
            n.scale_softmax_rows(scores, Some("temperature"))?,
            n.scale_softmax_rows(scores, None)?,
        ])
    })
    .unwrap();
    let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm89));
    backend.insert_weight_f32("model", "temperature", &[2.0, 0.5]);
    let budget = HardwareBudget {
        usable_vram_bytes: 64 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
    let encode = |x: &[f32]| encode_f32_slice(x, DType::F32).unwrap();
    let data = BTreeMap::from([
        (graph.inputs[0], encode(&[3., 4., 0., 5.])),
        (graph.inputs[1], encode(&[1., 0., 0., 1., 0., 2., 1., 0.])),
    ]);
    let out = execute_plan(&graph, ladder.primary().unwrap(), &mut backend, &data).unwrap();
    let read = |i: usize| decode_f32_slice(&out.outputs[&graph.outputs[i]], DType::F32).unwrap();
    assert_eq!(read(0), [0.6, 0.8, 2.0, 0.0]);
    for (i, differences) in [(1, [0.4_f32, -1.0]), (2, [0.2, -2.0])] {
        let probabilities = read(i);
        for (head, diff) in differences.iter().enumerate() {
            let p = 1.0 / (1.0 + diff.exp());
            assert!((probabilities[2 * head] - p).abs() < 1e-6);
            assert!((probabilities[2 * head + 1] - (1.0 - p)).abs() < 1e-6);
        }
    }
}

#[test]
fn a_norm_takes_a_weight_for_each_stream() {
    const W: [f32; 6] = [1., 2., 4., -0.5, 0.25, 8.];
    let mut weights = MemoryWeightResolver::new();
    weights.insert_f32("model", "norm.weight", [6]).unwrap();
    let inputs = [("x", dense(&[2, 3, 2]))];
    let record = |shape: &[usize]| {
        Net::record_multi(&inputs, &weights, |n, x| {
            let plain = n.rms_norm("plain", x[0], 1e-6)?;
            let shared = |zero_centered| n.rms_norm_with_weight("norm", "norm.weight", shape, x[0], 1e-6, zero_centered);
            Ok(vec![plain, shared(false)?, shared(true)?])
        })
    };
    assert!(record(&[4]).is_err());
    let graph = record(&[6]).unwrap();
    // A tile of rows could begin at another stream than the weight does.
    assert_eq!(graph.nodes.iter().map(|n| op_is_physically_row_stripeable(&n.op)).collect::<Vec<_>>(), [true, false, false]);
    let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm89));
    backend.insert_weight_f32("model", "norm.weight", &W);
    let budget = HardwareBudget { usable_vram_bytes: 64 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
    let x: Vec<f32> = (0..12).map(|i| (i * 7 % 5) as f32 - 1.5).collect();
    let data = BTreeMap::from([(graph.inputs[0], encode_f32_slice(&x, DType::F32).unwrap())]);
    let out = execute_plan(&graph, ladder.primary().unwrap(), &mut backend, &data).unwrap();
    let read = |i: usize| decode_f32_slice(&out.outputs[&graph.outputs[i]], DType::F32).unwrap();
    let plain = read(0);
    for (i, own) in [(1, 0.0), (2, 1.0)] {
        for (at, got) in read(i).into_iter().enumerate() {
            let expected = plain[at] * (own + W[at % 6]);
            assert!((got - expected).abs() < 1e-5, "{at}: {got}, not {expected}");
        }
    }
}
