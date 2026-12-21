//! Regression for the first 26-token Qwen 2.1 INT8 Q projection on SM86.
//! Synthetic ConvRot256 checkpoint, with analytical expected outputs.
#![forbid(unsafe_code)]

use strassen::author::read_checkpoint_weight;
use tensorfs::format::{
    Body, ClassRef, Component, Dtype, Encoding, Header, Metadata, Part, Tensor,
};
use tensorfs::store::Store;

const N: usize = 4096;
const K: usize = 4096;
const KEY: &str = "transformer_blocks.0.attn.to_q.weight";
const COL: [usize; 4] = [0, 3, 12, 255];
const W: [i8; 4] = [1, -1, 0, 2];
const S: [f32; 4] = [1., 0.5, 0.25, 2.];

fn packed(scales: usize) -> Result<Vec<u8>, String> {
    // One nonzero in the first 256-wide group of each row, with independent
    // row scales. Distinct coefficient positions catch wrong byte ordering.
    let mut chunk = vec![0_u8; N * K];
    for n in 0..N {
        chunk[n * K + COL[n % 4]] = W[(n / 4) % 4] as u8;
    }
    for n in 0..scales {
        chunk.extend(S[(n / 16) % 4].to_le_bytes());
    }
    let part = |role: &str, dtype, shape, offset, length| Part {
        role: role.into(),
        dtype,
        shape,
        chunk: 0,
        offset,
        length,
    };
    let parts = vec![
        part(
            "weight",
            Dtype::I8,
            vec![N as u64, K as u64],
            0,
            (N * K) as u64,
        ),
        part(
            "scale",
            Dtype::F32,
            vec![scales as u64],
            (N * K) as u64,
            (4 * scales) as u64,
        ),
    ];
    let t = Tensor {
        key: KEY.into(),
        dtype: Dtype::BF16,
        shape: vec![N as u64, K as u64],
        body: Body::Encoded {
            encoding: Encoding::int8_convrot(256),
            parts,
        },
    };
    let dir = tempfile::tempdir().unwrap();
    let store = Store::shared(dir.path()).unwrap();
    let chunks = vec![store.put_bytes(&chunk).unwrap()];
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("fixture", "1", "projection"),
        tensors: vec![t],
        ..Default::default()
    };
    let header =
        Header::new(chunks, None, vec![comp], Metadata::new()).map_err(|e| e.to_string())?;
    let stored = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
    let ck = store
        .checkpoint_by_digest(&stored.sha256)
        .map_err(|e| e.to_string())?;
    read_checkpoint_weight(&ck, "transformer", KEY).map_err(|e| e.to_string())
}

#[test]
fn int8_projection_refuses_missing_scale_before_cuda() {
    let data = packed(N).unwrap();
    assert_eq!(data.len(), N * K + 4 * N);
    assert_eq!(data[K * 4], 255);
    assert_eq!(&data[N * K + 64..N * K + 68], &[0, 0, 0, 63]);
    let error = packed(N - 1).unwrap_err();
    assert!(error.contains("scale"), "{error}");
    eprintln!("rejected 4095 scales for 4096 rows: {error}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a live CUDA worker with the matching kernel library"]
fn int8_projection_real_cuda() {
    use std::collections::BTreeMap;
    use strassen::author::{
        MemoryWeightResolver, Net, compile_plan_for, decode_f32_slice, encode_f32_slice,
    };
    use strassen::exec::{
        Accumulation, HardwareBudget, LiveExecBackend, OomStepDownRunner, OperandQuant, TensorDesc,
        WeightEncoding, WeightFidelity,
    };
    use strassen::{DType, Engine, EngineConfig};
    const M: usize = 26;

    let engine = Engine::cuda(EngineConfig::new()).unwrap();
    let mut backend = LiveExecBackend::new(engine.clone());
    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_shaped("model", KEY, [N, K], WeightEncoding::Int8)
        .unwrap();
    backend.insert_weight_bytes("model", KEY, packed(N).unwrap());
    let graph = Net::record(
        &[("x", TensorDesc::contiguous([1, M, K], DType::Bf16))],
        &resolver,
        |net, v| net.linear("transformer_blocks.0.attn.to_q", v[0], N),
    )
    .unwrap();
    let hw = HardwareBudget {
        usable_vram_bytes: 256 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 12.0,
        steps: 2,
        block_compute_ms_hint: 0.1,
    };
    let ladder = compile_plan_for(&graph, &backend, &hw).unwrap();
    let plan = ladder.primary().unwrap();
    let kernel = plan
        .arena
        .kernel_choices
        .iter()
        .find(|c| c.kernel_id == "gemm_int8_mma")
        .expect("native INT8 dispatch");
    assert_eq!(kernel.effects.operand_quant, OperandQuant::Int8);
    assert_eq!(kernel.effects.weight_fidelity, WeightFidelity::Int8);
    assert_eq!(kernel.effects.accumulation, Accumulation::I32);
    eprintln!("selected {kernel:?}");

    for step in 0..2 {
        let mut x = vec![0.0; M * K];
        let mut y = vec![0.0; M * N];
        for m in 0..M {
            let value = [0.0, 1.0, -1.0, 2.0, -0.5][(m + step) % 5];
            let impulse = m % 2 == 1;
            if impulse {
                x[m * K] = value;
            } else {
                x[m * K..(m + 1) * K].fill(value);
            }
            for n in 0..N {
                // H4^⊗4 / 16 fixes constants. For e0, columns [0,3,12,255]
                // have signs [+,-,-,+]. The max-normalized activation is
                // exactly representable at either 0 or ±127 in both cases.
                let coeff = if impulse {
                    [1., -1., -1., 1.][n % 4] / 16.0
                } else {
                    1.0
                };
                y[m * N + n] = value * coeff * W[(n / 4) % 4] as f32 * S[(n / 16) % 4];
            }
        }
        let input = BTreeMap::from([(graph.inputs[0], encode_f32_slice(&x, DType::Bf16).unwrap())]);
        let (out, receipt) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &input).unwrap();
        let actual = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16).unwrap();
        assert_eq!(actual.len(), M * N);
        for (i, (got, want)) in actual.iter().zip(&y).enumerate() {
            assert_eq!(got, want, "step={step} row={} col={}", i / N, i % N);
        }
        let stats = backend.stats();
        eprintln!(
            "step={step} exact={} receipt={receipt:?} stats={stats:?}",
            actual.len()
        );
        assert_eq!(receipt.step_downs, 0);
        assert_eq!(out.allocations_during_run, 0);
        assert_eq!(
            stats.pinned_bytes_uploaded_last_run,
            if step == 0 { (N * K + 4 * N) as u64 } else { 0 }
        );
    }
}
