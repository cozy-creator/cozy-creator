//! Launch on an isolated GPU with a matching Strassen CUDA sidecar.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
use std::{collections::BTreeMap, sync::Arc};
use strassen::{
    ComputeHost, DType, Engine, EngineConfig, HardwareBudget, LiveExecBackend, LocalComputeHost,
    MemoryWeightResolver, Net, RequestSpec,
    author::{OperationId, encode_f32_slice},
    exec::{TensorDesc, WeightEncoding},
};
use strassen_model::{
    TapRecorder,
    oracle::linear::{LinearCapture, LinearTap, LinearUse},
};
use tensorfs::format::ObjectRef;

#[test]
#[ignore = "requires a live isolated CUDA device and matching sidecar"]
fn capture_and_replay_live_linear() {
    let engine = Engine::cuda(EngineConfig::new().with_device(0)).expect("open CUDA device 0");
    assert!(engine.is_cuda());
    for (dtype, encoding) in [
        (DType::F32, WeightEncoding::F32),
        (DType::Bf16, WeightEncoding::Bf16),
    ] {
        run(&engine, dtype, encoding);
    }
    // Keep the primary context alive through all backend drops.
    drop(engine);
}

fn run(engine: &Arc<Engine>, dtype: DType, encoding: WeightEncoding) {
    const N: usize = 16;
    let mut resolver = MemoryWeightResolver::new();
    for name in ["proj.weight", "head.weight"] {
        resolver
            .insert_shaped("model", name, [N, N], encoding)
            .unwrap();
    }
    let graph = Net::record(
        &[("x", TensorDesc::contiguous([N, N], dtype))],
        &resolver,
        |net, t| {
            let y = net.linear("proj", t[0], N)?;
            net.linear("head", y, N)
        },
    )
    .unwrap();
    let mut x = [0.; N * N];
    let mut eye = [0.; N * N];
    for i in 0..N {
        x[i * N + 1] = 128.;
        eye[i * N + i] = 1.;
    }
    let encode = |v: &[f32]| encode_f32_slice(v, dtype).unwrap();
    let inputs = BTreeMap::from([(graph.inputs[0], encode(&x))]);
    let host_and_tap = |w: &[f32]| {
        let mut backend = LiveExecBackend::new(Arc::clone(engine));
        backend.insert_weight_bytes("model", "proj.weight", encode(w));
        backend.insert_weight_bytes("model", "head.weight", encode(&eye));
        let spec = RequestSpec::new(
            1,
            OperationId::new("probe", "run"),
            HardwareBudget {
                usable_vram_bytes: 1 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 8.,
                steps: 1,
                block_compute_ms_hint: 0.1,
            },
        );
        let tap = LinearTap {
            usage: LinearUse {
                model_id: "probe".into(),
                request: ObjectRef::of(&inputs[&graph.inputs[0]]),
                adapters: vec![],
                seed: 42,
                step: 0,
                site: "proj".into(),
                role: "fixture".into(),
                occurrence: 0,
                rank: 0,
                world_size: 1,
            },
            weights: ObjectRef::of(&[encode(w), encode(&eye)].concat()),
            lane: dtype.to_string(),
        };
        (LocalComputeHost::new(spec, backend), tap)
    };
    let reference = {
        let (mut host, tap) = host_and_tap(&eye);
        let baseline = host
            .run_graph(&graph, &inputs)
            .expect("ordinary CUDA forward");
        assert_eq!(
            baseline.exec.outputs[&graph.outputs[0]],
            inputs[&graph.inputs[0]]
        );
        let (out, capture) = TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, 2048)
            .expect("CUDA capture");
        assert_eq!(out.exec.outputs, baseline.exec.outputs);
        assert_eq!(out.exec.allocations_during_run, 0);
        assert_eq!(capture.input().1, inputs[&graph.inputs[0]]);
        assert_eq!(capture.report().taps[1].sketch, x);
        let bytes = capture.to_safetensors().unwrap();
        LinearCapture::from_safetensors(&graph, &tap, &ObjectRef::of(&bytes), &bytes).unwrap()
    };
    for col in [0, 1] {
        let mut changed = eye;
        changed[col] += 1. / 64.;
        let (mut host, tap) = host_and_tap(&changed);
        let d = reference
            .replay(&mut host, &graph, &tap, 2048)
            .expect("CUDA linear replay");
        // Each active row adds 128/64 = 2 to channel zero, so 16 rows give L2 = 8.
        let active = col == 1;
        eprintln!("ev-032 dtype={dtype} col={col} error={d:?}");
        assert_eq!(d.elements, N * N);
        assert_eq!(d.p99_abs, if active { 2. } else { 0. });
        assert_eq!(d.max_abs, d.p99_abs);
        assert_eq!(d.absolute_l2, if active { 8. } else { 0. });
        assert_eq!(d.relative_l2, Some(if active { 1. / 64. } else { 0. }));
    }
}
