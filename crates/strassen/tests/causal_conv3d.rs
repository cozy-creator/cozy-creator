//! [`Net::causal_conv3d`] against the ops it stands for, and its binding to the kernels of a card.

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::author::{
    AuthorResult, BiasMode, CheckpointWeightStore, HostNet, HostTensor, MemoryWeightResolver, Net, OperationId, PreNorm, Value,
};
use strassen::engine::Engine;
use strassen::exec::{ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared};
use strassen::{DType, SmArch};

#[derive(Clone, Copy, Debug)]
struct Case {
    x: [usize; 5],
    out: usize,
    kernel: [usize; 3],
    stride: [usize; 3],
    edges: [usize; 4],
    norm: bool,
    sum: bool,
}

const AROUND: [usize; 4] = [1, 1, 1, 1];
const CASES: [Case; 5] = [
    Case { x: [2, 5, 6, 7, 8], out: 8, kernel: [3, 3, 3], stride: [1, 1, 1], edges: AROUND, norm: true, sum: true },
    Case { x: [1, 1, 4, 5, 8], out: 16, kernel: [3, 3, 3], stride: [1, 1, 1], edges: AROUND, norm: true, sum: false },
    Case { x: [1, 5, 6, 8, 8], out: 8, kernel: [3, 3, 3], stride: [2, 2, 2], edges: [0, 1, 0, 1], norm: false, sum: false },
    Case { x: [3, 1, 6, 6, 8], out: 8, kernel: [3, 3, 3], stride: [2, 2, 2], edges: [0, 1, 0, 1], norm: false, sum: false },
    Case { x: [1, 2, 3, 4, 8], out: 16, kernel: [1, 1, 1], stride: [1, 1, 1], edges: [0; 4], norm: false, sum: false },
];
const GROUPS: usize = 4;
const EPS: f32 = 1e-6;

impl Case {
    fn weights(self) -> Vec<(&'static str, Vec<usize>)> {
        let [kt, kh, kw] = self.kernel;
        let c = self.x[4];
        vec![
            ("conv.weight", vec![self.out, c, kt, kh, kw]),
            ("conv.bias", vec![self.out]),
            ("norm.weight", vec![c]),
            ("norm.bias", vec![c]),
        ]
    }

    fn fused<'p>(self, net: &Net<'p>, x: Value<'p>, sum: Option<Value<'p>>) -> AuthorResult<Value<'p>> {
        let norm = self.norm.then_some(PreNorm { name: "norm", groups: GROUPS, eps: EPS });
        net.causal_conv3d("conv", x, self.out, self.kernel, self.stride, self.kernel[0] - 1, self.edges, norm, sum)
    }

    /// The same, one op at a time.
    fn apart<'p>(self, net: &Net<'p>, x: Value<'p>, sum: Option<Value<'p>>) -> AuthorResult<Value<'p>> {
        let [n, t, h, w, c] = self.x;
        let mut x = if self.norm {
            let frames = net.reshape(net.permute(x, &[0, 1, 4, 2, 3])?, [n * t, c, h, w])?;
            let frames = net.silu(net.group_norm("norm", frames, GROUPS, EPS)?)?;
            net.permute(net.reshape(frames, [n, t, c, h, w])?, &[0, 2, 1, 3, 4])?
        } else {
            net.permute(x, &[0, 4, 1, 2, 3])?
        };
        if self.kernel[0] > 1 {
            x = net.pad(x, &[(0, 0), (0, 0), (self.kernel[0] - 1, 0), (0, 0), (0, 0)])?;
        }
        let [left, right, top, bottom] = self.edges;
        for (axis, size, before, after) in [(4, w, left, right), (3, h, top, bottom)] {
            let mut parts = vec![x];
            if before == 1 {
                parts.insert(0, net.slice(x, axis, 1, 1)?);
            }
            if after == 1 {
                parts.push(net.slice(x, axis, size - 2, 1)?);
            }
            if parts.len() > 1 {
                x = net.concat(&parts, axis)?;
            }
        }
        let y = net.conv3d_grouped("conv", x, self.out, self.kernel, self.stride, [0, 0, 0], 1, BiasMode::Required)?;
        let y = net.permute(y, &[0, 2, 3, 4, 1])?;
        sum.map_or(Ok(y), |sum| net.add(sum, y))
    }
}

/// Numbers in -1..1 that repeat in no axis.
fn numbers(count: usize, seed: u32) -> Vec<f32> {
    (0..count as u32).map(|i| ((i * 37 + seed * 101) % 1009) as f32 / 504.5 - 1.0).collect()
}

#[test]
fn causal_conv3d_is_the_chain_it_stands_for() {
    for case in CASES {
        let store = Arc::new(CheckpointWeightStore::new());
        for (seed, (key, shape)) in (1..).zip(case.weights()) {
            store.insert_f32("model", key, shape.clone(), &numbers(shape.iter().product(), seed)).unwrap();
        }
        let net = HostNet::new(Engine::cpu(SmArch::Sm89), store, OperationId::new("test", "causal_conv3d"));
        let x = HostTensor::from_f32(&numbers(case.x.iter().product(), 7), case.x.to_vec()).unwrap();
        let mut inputs = vec![("x", &x)];
        // The sum takes the output's shape, which is the input's in the one case that has it.
        if case.sum {
            inputs.push(("sum", &x));
        }
        let (out, _) = net
            .run(&inputs, None, |net, v| Ok(vec![case.fused(net, v[0], v.get(1).copied())?, case.apart(net, v[0], v.get(1).copied())?]))
            .unwrap_or_else(|e| panic!("{case:?}: {e}"));
        assert_eq!(out[0].shape(), out[1].shape(), "{case:?}");
        let (fused, apart) = (out[0].to_f32().unwrap(), out[1].to_f32().unwrap());
        assert!(apart.iter().any(|v| v.abs() > 0.1), "{case:?} makes nothing");
        for (i, (a, b)) in fused.iter().zip(&apart).enumerate() {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{case:?} differs at {i}: {a} against {b}");
        }
    }
}

#[test]
fn causal_conv3d_binds_to_the_cards_kernels() {
    let budget = HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    for case in CASES {
        for (dtype, kernel) in [(DType::Bf16, "cudnn_conv3d_ndhwc_bf16"), (DType::Fp16, "cudnn_conv3d_ndhwc_f16")] {
            let mut weights = MemoryWeightResolver::new();
            for (key, shape) in case.weights() {
                match dtype {
                    DType::Bf16 => weights.insert_bf16("model", key, shape).unwrap(),
                    _ => weights.insert_f16("model", key, shape).unwrap(),
                };
            }
            let x = TensorDesc::contiguous(case.x.to_vec(), dtype);
            let mut inputs = vec![("x", x.clone())];
            if case.sum {
                inputs.push(("sum", x));
            }
            let graph = Net::record_multi(&inputs, &weights, |net, v| Ok(vec![case.fused(net, v[0], v.get(1).copied())?])).unwrap();
            for target in [ExecTarget::Sm86, ExecTarget::Sm89, ExecTarget::Sm120] {
                let ladder = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(4 << 20)).unwrap();
                for plan in ladder.plans().unwrap() {
                    assert!(format!("{plan:?}").contains(kernel), "{case:?} on {target} doesn't run {kernel}");
                    bind_cuda_plan(&graph, plan).unwrap_or_else(|e| panic!("{case:?} on {target}: {e}"));
                }
            }
        }
    }
}

/// An input that begins with its own frames ahead and has its own edges is only convolved, in any number of channels.
#[test]
fn an_input_with_its_own_padding_is_only_convolved() {
    let store = Arc::new(CheckpointWeightStore::new());
    for (seed, key, shape) in [(1, "conv.weight", vec![8, 3, 3, 3, 3]), (2, "conv.bias", vec![8])] {
        store.insert_f32("model", key, shape.clone(), &numbers(shape.iter().product(), seed)).unwrap();
    }
    let net = HostNet::new(Engine::cpu(SmArch::Sm89), store, OperationId::new("test", "causal_conv3d"));
    let x = HostTensor::from_f32(&numbers(5 * 6 * 7 * 3, 7), vec![1, 5, 6, 7, 3]).unwrap();
    let (out, _) = net
        .run(&[("x", &x)], None, |net, v| {
            let apart = net.permute(v[0], &[0, 4, 1, 2, 3])?;
            let apart = net.conv3d_grouped("conv", apart, 8, [3, 3, 3], [1, 1, 1], [0, 0, 0], 1, BiasMode::Required)?;
            let fused = net.causal_conv3d("conv", v[0], 8, [3, 3, 3], [1, 1, 1], 0, [0; 4], None, None)?;
            Ok(vec![fused, net.permute(apart, &[0, 2, 3, 4, 1])?])
        })
        .unwrap();
    assert_eq!(out[0].shape(), [1, 3, 4, 5, 8]);
    for (a, b) in out[0].to_f32().unwrap().iter().zip(out[1].to_f32().unwrap()) {
        assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{a} against {b}");
    }
}
