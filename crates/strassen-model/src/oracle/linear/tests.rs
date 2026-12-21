use super::*;
use strassen::author::{
    LocalComputeHost, MemoryWeightResolver, Net, OperationId, RequestSpec, encode_f32_slice,
};
use strassen::exec::{CpuRefBackend, HardwareBudget};

type Host = LocalComputeHost<CpuRefBackend>;
type Inputs = BTreeMap<ValId, Vec<u8>>;

fn fixture(weights: [f32; 2], bf16: bool, x: &[f32]) -> (Host, OpGraph, Inputs, LinearTap) {
    let mut backend = CpuRefBackend::new();
    let mut resolver = MemoryWeightResolver::new();
    if bf16 {
        backend.insert_weight_bf16("model", "proj.weight", &weights);
        resolver
            .insert_bf16("model", "proj.weight", [1, 2])
            .unwrap();
    } else {
        backend.insert_weight_f32("model", "proj.weight", &weights);
        resolver.insert_f32("model", "proj.weight", [1, 2]).unwrap();
    }
    let graph = Net::record(
        &[(
            "tokens",
            TensorDesc::contiguous([x.len() / 2, 2], DType::F32),
        )],
        &resolver,
        |net, t| net.linear("proj", t[0], 1),
    )
    .unwrap();
    let spec = RequestSpec::new(
        1,
        OperationId::new("fixture", "generate"),
        HardwareBudget {
            usable_vram_bytes: 1 << 28,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 8.,
            steps: 1,
            block_compute_ms_hint: 0.1,
        },
    );
    let map = BTreeMap::from([(graph.inputs[0], encode_f32_slice(x, DType::F32).unwrap())]);
    let request = LinearTap {
        usage: LinearUse {
            model_id: "fixture".into(),
            request: ObjectRef::of(b"prompt & conditioning"),
            adapters: vec![ObjectRef::of(b"A"), ObjectRef::of(b"B")],
            seed: 42,
            step: 2,
            role: "text".into(),
            site: "proj".into(),
            occurrence: 0,
            rank: 0,
            world_size: 1,
        },
        weights: ObjectRef::of(
            &encode_f32_slice(&weights, if bf16 { DType::Bf16 } else { DType::F32 }).unwrap(),
        ),
        lane: if bf16 { "bf16" } else { "f32" }.into(),
    };
    (LocalComputeHost::new(spec, backend), graph, map, request)
}

fn observe(weights: [f32; 2], bf16: bool, x: &[f32]) -> Result<LinearCapture> {
    let (mut host, graph, inputs, tap) = fixture(weights, bf16, x);
    TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, MAX_PAYLOAD)
        .map(|(_, capture)| capture)
}

#[test]
fn equal_bf16_weight_errors_have_unequal_activation_impact() {
    // Both perturbations round the same one weight down by 1/512.
    let score = |w| {
        let x = [0., 128.];
        let reference = observe(w, false, &x).unwrap();
        let (mut host, candidate, _, tap) = fixture(w, true, &[17., 23.]);
        let replay = reference.replay(&mut host, &candidate, &tap, 12).unwrap();
        assert_eq!(
            replay,
            reference.compare(&observe(w, true, &x).unwrap()).unwrap()
        );
        replay
    };
    let delta = 1. / 512.;
    let silent = score([1. + delta, 1.]);
    let active = score([1., 1. + delta]);
    assert_eq!(silent.relative_l2, Some(0.));
    // 128 * (1 + 1/512) = 128.25. The BF16 result is 128.
    assert_eq!(active.absolute_l2, 0.25);
    assert_eq!(active.p99_abs, 0.25);
    assert_eq!(active.relative_l2, Some(1. / 513.));
}

#[test]
fn full_capture_finds_error_between_sketch_samples() {
    let mut x = [0.; 2048];
    for pair in x.chunks_exact_mut(2) {
        pair[0] = 1.;
    }
    x[3] = 2.;
    let a = observe([1., 0.], false, &x).unwrap();
    let b = observe([1., 1.], false, &x).unwrap();
    let r = a.report();
    let c = b.report();
    assert_eq!(r.taps[1].sketch, c.taps[1].sketch);
    let d = a.compare(&b).unwrap();
    assert_eq!(d.elements, 1024);
    assert_eq!(d.p99_abs, 0.);
    assert_eq!(d.max_abs, 2.);
    assert_eq!(d.relative_l2, Some(2. / 32.));
}

#[test]
fn observer_keeps_both_uses_distinct_and_preserves_the_ordinary_output() {
    let (mut host, _, _, mut tap) = fixture([1., 2.], false, &[0., 0.]);
    let mut resolver = MemoryWeightResolver::new();
    resolver.insert_f32("model", "proj.weight", [2, 2]).unwrap();
    tap.weights = ObjectRef::of(&encode_f32_slice(&[1., 2., 3., 4.], DType::F32).unwrap());
    host.backend_mut()
        .insert_weight_f32("model", "proj.weight", &[1., 2., 3., 4.]);
    let graph = Net::record(
        &[("x", TensorDesc::contiguous([1, 2], DType::F32))],
        &resolver,
        |net, t| {
            let y = net.linear("proj", t[0], 2)?;
            let z = net.linear("proj", y, 2)?;
            net.linear("proj", z, 2)
        },
    )
    .unwrap();
    let inputs = BTreeMap::from([(
        graph.inputs[0],
        encode_f32_slice(&[2., 3.], DType::F32).unwrap(),
    )]);
    let ordinary = host.run_graph(&graph, &inputs).unwrap();
    let mut capture = |occurrence| {
        tap.usage.occurrence = occurrence;
        let (out, cap) = TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, 16).unwrap();
        assert_eq!(out.exec.outputs, ordinary.exec.outputs);
        cap
    };
    let a = capture(0);
    let b = capture(1);
    assert_eq!(a.weight(), b.weight());
    assert_eq!(b.report().taps[0].sketch, vec![8., 18.]);
    assert_eq!(b.report().taps[1].sketch, vec![44., 96.]);
    assert!(a.compare(&b).is_err());
    assert_eq!(host.cached_plan_count(), 3);
    assert_eq!(
        b.replay(&mut host, &graph, &tap, 16).unwrap().relative_l2,
        Some(0.)
    );
    assert_eq!(
        host.run_graph(&graph, &inputs).unwrap().exec.outputs,
        ordinary.exec.outputs
    );
}

#[test]
fn archive_requires_a_trusted_receipt_and_fresh_identity() {
    let (mut host, graph, inputs, tap) = fixture([1., 2.], false, &[3., 4.]);
    let (_, capture) = TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, 12).unwrap();
    let bytes = capture.to_safetensors().unwrap();
    let trusted = ObjectRef::of(&bytes);
    let read = |t: &LinearTap| LinearCapture::from_safetensors(&graph, t, &trusted, &bytes);
    let restored = read(&tap).unwrap();
    assert_eq!(restored.report(), capture.report());
    assert_eq!(restored.report().taps[1].sketch, vec![11.]);
    let mutations: [fn(&mut LinearTap); 9] = [
        |t| t.usage.seed += 1,
        |t| t.usage.request = ObjectRef::of(b"other prompt"),
        |t| t.usage.adapters.reverse(),
        |t| t.usage.site = "other".into(),
        |t| t.weights = ObjectRef::of(b"rebound"),
        |t| t.usage.step += 1,
        |t| t.usage.role = "image".into(),
        |t| t.lane = "int8".into(),
        |t| t.usage.occurrence += 1,
    ];
    for mutate in mutations {
        let mut other = tap.clone();
        mutate(&mut other);
        assert!(read(&other).is_err());
    }
    let mut layout = graph.clone();
    layout.values[graph.inputs[0].index()].desc.layout = Layout::Nchw;
    layout.fingerprint = layout.compute_fingerprint();
    assert!(LinearCapture::from_safetensors(&layout, &tap, &trusted, &bytes).is_err());
    let (mut poisoned, nan_graph, _, nan_tap) = fixture([f32::NAN, 1.], false, &[3., 4.]);
    assert!(
        restored
            .replay(&mut poisoned, &nan_graph, &nan_tap, 12)
            .is_err()
    );
    let mut corrupt = bytes;
    *corrupt.last_mut().unwrap() ^= 1;
    assert!(LinearCapture::from_safetensors(&graph, &tap, &trusted, &corrupt).is_err());
}

#[test]
fn over_budget_and_partial_rank_capture_fail_before_planning() {
    let (mut host, graph, inputs, mut tap) = fixture([1., 2.], false, &[3., 4.]);
    assert!(TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, 11).is_err());
    tap.usage.world_size = 2;
    assert!(TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, 12).is_err());
    assert_eq!(host.cached_plan_count(), 0);
}

#[test]
fn zero_energy_nonfinite_and_changed_inputs_remain_visible() {
    let zero = observe([0., 0.], false, &[1., 0.]).unwrap();
    assert_eq!(zero.compare(&zero).unwrap().relative_l2, Some(0.));
    let a = observe([2., 1.], false, &[1., 0.]).unwrap();
    let d = zero.compare(&a).unwrap();
    assert_eq!(d.absolute_l2, 2.);
    assert_eq!(d.relative_l2, None);
    assert!(observe([f32::NAN, 1.], false, &[1., 0.]).is_err());
    assert!(observe([2., 1.], false, &[1., f32::INFINITY]).is_err());
    assert!(
        zero.compare(&observe([0., 0.], false, &[0., 1.]).unwrap())
            .is_err()
    );
}

#[test]
fn bf16_payload_preserves_raw_values_and_refuses_truncation() {
    let (mut host, _, _, tap) = fixture([1., 2.], true, &[3., 4.]);
    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_bf16("model", "proj.weight", [1, 2])
        .unwrap();
    let graph = Net::record(
        &[("x", TensorDesc::contiguous([1, 2], DType::Bf16))],
        &resolver,
        |net, t| net.linear("proj", t[0], 1),
    )
    .unwrap();
    let inputs = BTreeMap::from([(graph.inputs[0], vec![0x40, 0x40, 0x80, 0x40])]);
    let (_, capture) = TapRecorder::capture_linear(&mut host, &graph, &inputs, &tap, 6).unwrap();
    let mut bytes = capture.to_safetensors().unwrap();
    let archive = SafetensorsArchive::from_bytes(&bytes).unwrap();
    assert_eq!(
        archive.tensor("input").unwrap().data,
        &[0x40, 0x40, 0x80, 0x40]
    );
    // 3 * 1 + 4 * 2 = 11.0 in BF16.
    assert_eq!(archive.tensor("output").unwrap().data, &[0x30, 0x41]);
    drop(archive);
    bytes.pop();
    assert!(LinearCapture::from_safetensors(&graph, &tap, &ObjectRef::of(&bytes), &bytes).is_err());
}
