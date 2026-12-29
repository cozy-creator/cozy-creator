//! [`Net::causal_conv3d`] against the ops it stands for, and its binding to the kernels of a card.

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::author::{
    AuthorResult, Before, BiasMode, CausalConv3d, CheckpointWeightStore, HostNet, HostTensor, MemoryWeightResolver, Net, OperationId, PreNorm,
    Value,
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
    /// Mirrored edges and zero frames before, as in H3's encoder; else zero edges and the first frame again, as in SeedVR2's VAE.
    mirror: bool,
    norm: bool,
    sum: bool,
}

const AROUND: [usize; 4] = [1, 1, 1, 1];
const CASES: [Case; 8] = [
    Case { x: [2, 5, 6, 7, 8], out: 8, kernel: [3, 3, 3], stride: [1, 1, 1], edges: AROUND, mirror: true, norm: true, sum: true },
    Case { x: [1, 1, 4, 5, 8], out: 16, kernel: [3, 3, 3], stride: [1, 1, 1], edges: AROUND, mirror: true, norm: true, sum: false },
    Case { x: [1, 5, 6, 8, 8], out: 8, kernel: [3, 3, 3], stride: [2, 2, 2], edges: [0, 1, 0, 1], mirror: true, norm: false, sum: false },
    Case { x: [3, 1, 6, 6, 8], out: 8, kernel: [3, 3, 3], stride: [2, 2, 2], edges: [0, 1, 0, 1], mirror: true, norm: false, sum: false },
    Case { x: [1, 2, 3, 4, 8], out: 16, kernel: [1, 1, 1], stride: [1, 1, 1], edges: [0; 4], mirror: true, norm: false, sum: false },
    Case { x: [2, 5, 6, 7, 8], out: 8, kernel: [3, 3, 3], stride: [1, 1, 1], edges: AROUND, mirror: false, norm: true, sum: true },
    Case { x: [1, 1, 4, 5, 8], out: 3, kernel: [3, 3, 3], stride: [1, 1, 1], edges: AROUND, mirror: false, norm: true, sum: false },
    Case { x: [1, 5, 6, 8, 8], out: 8, kernel: [1, 3, 3], stride: [1, 2, 2], edges: [0, 1, 0, 1], mirror: false, norm: false, sum: false },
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
        let before = if self.mirror { Before::Zeros } else { Before::First };
        Ok(self.piece(net, x, before, 0, sum)?.0)
    }

    fn piece<'p>(self, net: &Net<'p>, x: Value<'p>, before: Before<'p>, keep: usize, residual: Option<Value<'p>>) -> AuthorResult<(Value<'p>, Option<Value<'p>>)> {
        let pre_norm = self.norm.then_some(PreNorm { name: "norm", groups: GROUPS, eps: EPS });
        let with = CausalConv3d { stride: self.stride, edges: self.edges, mirror: self.mirror, before, keep, pre_norm, residual };
        net.causal_conv3d("conv", x, self.out, self.kernel, with)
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
        if self.kernel[0] > 1 && !self.mirror {
            let first = net.slice(x, 2, 0, 1)?;
            x = net.concat(&[first, first, x], 2)?;
        } else if self.kernel[0] > 1 {
            x = net.pad(x, &[(0, 0), (0, 0), (self.kernel[0] - 1, 0), (0, 0), (0, 0)])?;
        }
        let [left, right, top, bottom] = self.edges;
        if !self.mirror {
            x = net.pad(x, &[(0, 0), (0, 0), (0, 0), (top, bottom), (left, right)])?;
        }
        for (axis, size, before, after) in [(4, w, left, right), (3, h, top, bottom)] {
            let mut parts = vec![x];
            if before == 1 && self.mirror {
                parts.insert(0, net.slice(x, axis, 1, 1)?);
            }
            if after == 1 && self.mirror {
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

fn close(case: Case, a: &HostTensor, b: &HostTensor) {
    assert_eq!(a.shape(), b.shape(), "{case:?}");
    let (a, b) = (a.to_f32().unwrap(), b.to_f32().unwrap());
    assert!(b.iter().any(|v| v.abs() > 0.1), "{case:?} makes nothing");
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{case:?} differs at {i}: {a} against {b}");
    }
}

fn on_the_cpu(case: Case) -> HostNet {
    let store = Arc::new(CheckpointWeightStore::new());
    for (seed, (key, shape)) in (1..).zip(case.weights()) {
        store.insert_f32("model", key, shape.clone(), &numbers(shape.iter().product(), seed)).unwrap();
    }
    HostNet::new(Engine::cpu(SmArch::Sm89), store, OperationId::new("test", "causal_conv3d"))
}

/// Cut in time, with the frames that one piece keeps for the next, a clip comes out as in one piece.
#[test]
fn pieces_with_kept_frames_are_the_whole() {
    for stride in [1, 2] {
        let case = Case { x: [2, 7, 5, 6, 8], out: 8, kernel: [3, 3, 3], stride: [stride, 1, 1], edges: AROUND, mirror: false, norm: true, sum: false };
        let x = HostTensor::from_f32(&numbers(case.x.iter().product(), 7), case.x.to_vec()).unwrap();
        let (out, _) = on_the_cpu(case)
            .run(&[("x", &x)], None, |net, v| {
                let keep = 3 - stride;
                let (one, kept) = case.piece(net, net.slice(v[0], 1, 0, 3)?, Before::First, keep, None)?;
                let (two, kept) = case.piece(net, net.slice(v[0], 1, 3, 2)?, Before::Given(kept.expect("kept")), keep, None)?;
                let (three, _) = case.piece(net, net.slice(v[0], 1, 5, 2)?, Before::Given(kept.expect("kept")), 0, None)?;
                Ok(vec![net.concat(&[one, two, three], 1)?, case.piece(net, v[0], Before::First, 0, None)?.0])
            })
            .unwrap_or_else(|e| panic!("{case:?}: {e}"));
        close(case, &out[0], &out[1]);
    }
}

#[test]
fn causal_conv3d_is_the_chain_it_stands_for() {
    for case in CASES {
        let net = on_the_cpu(case);
        let x = HostTensor::from_f32(&numbers(case.x.iter().product(), 7), case.x.to_vec()).unwrap();
        let mut inputs = vec![("x", &x)];
        // The sum takes the output's shape, which is the input's in the one case that has it.
        if case.sum {
            inputs.push(("sum", &x));
        }
        let (out, _) = net
            .run(&inputs, None, |net, v| Ok(vec![case.fused(net, v[0], v.get(1).copied())?, case.apart(net, v[0], v.get(1).copied())?]))
            .unwrap_or_else(|e| panic!("{case:?}: {e}"));
        close(case, &out[0], &out[1]);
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
                inputs.push(("sum", x.clone()));
            }
            let mut graphs = vec![Net::record_multi(&inputs, &weights, |net, v| Ok(vec![case.fused(net, v[0], v.get(1).copied())?])).unwrap()];
            // Two pieces, the second behind the frames the first one kept.
            if case.kernel[0] > 1 && !case.mirror {
                graphs.push(
                    Net::record_multi(&[("x", x)], &weights, |net, v| {
                        let (one, kept) = case.piece(net, v[0], Before::First, 2, None)?;
                        let (two, kept) = case.piece(net, v[0], Before::Given(kept.expect("kept")), 2, None)?;
                        Ok(vec![one, two, kept.expect("kept")])
                    })
                    .unwrap(),
                );
            }
            for (graph, target) in graphs.iter().flat_map(|graph| [ExecTarget::Sm86, ExecTarget::Sm89, ExecTarget::Sm120].map(|target| (graph, target))) {
                let ladder = compile_plan_ladder_prepared(graph, target, &budget, |_, _| Ok(4 << 20)).unwrap();
                for plan in ladder.plans().unwrap() {
                    assert!(format!("{plan:?}").contains(kernel), "{case:?} on {target} doesn't run {kernel}");
                    bind_cuda_plan(graph, plan).unwrap_or_else(|e| panic!("{case:?} on {target}: {e}"));
                }
            }
        }
    }
}

/// An input that begins with its own frames before and has its own edges is only convolved, in any number of channels.
#[test]
fn an_input_with_its_own_padding_is_only_convolved() {
    let case = Case { x: [1, 5, 6, 7, 3], out: 8, kernel: [3, 3, 3], stride: [1, 1, 1], edges: [0; 4], mirror: false, norm: false, sum: false };
    let x = HostTensor::from_f32(&numbers(case.x.iter().product(), 7), case.x.to_vec()).unwrap();
    let (out, _) = on_the_cpu(case)
        .run(&[("x", &x)], None, |net, v| {
            let apart = net.permute(v[0], &[0, 4, 1, 2, 3])?;
            let apart = net.conv3d_grouped("conv", apart, 8, [3, 3, 3], [1, 1, 1], [0, 0, 0], 1, BiasMode::Required)?;
            Ok(vec![case.piece(net, v[0], Before::Included, 0, None)?.0, net.permute(apart, &[0, 2, 3, 4, 1])?])
        })
        .unwrap();
    assert_eq!(out[0].shape(), [1, 3, 4, 5, 8]);
    close(case, &out[0], &out[1]);
}

/// A picture's checkpoint holds its kernels without the axis of time. The op takes them as they are, and gives what the
/// 2D ops give with channels first.
#[test]
fn a_pictures_kernel_needs_no_axis_of_time() {
    let case = Case { x: [2, 1, 6, 7, 8], out: 8, kernel: [1, 3, 3], stride: [1, 1, 1], edges: AROUND, mirror: false, norm: true, sum: true };
    let store = Arc::new(CheckpointWeightStore::new());
    for (seed, (key, mut shape)) in (1..).zip(case.weights()) {
        if key == "conv.weight" {
            shape.remove(2);
        }
        store.insert_f32("model", key, shape.clone(), &numbers(shape.iter().product(), seed)).unwrap();
    }
    let x = HostTensor::from_f32(&numbers(case.x.iter().product(), 7), case.x.to_vec()).unwrap();
    let (out, _) = HostNet::new(Engine::cpu(SmArch::Sm89), store, OperationId::new("test", "causal_conv3d"))
        .run(&[("x", &x)], None, |net, v| {
            let first = net.permute(net.reshape(v[0], [2, 6, 7, 8])?, &[0, 3, 1, 2])?;
            let apart = net.silu(net.group_norm("norm", first, GROUPS, EPS)?)?;
            let apart = net.add(net.conv2d("conv", apart, 8, [3, 3], [1, 1], [1, 1])?, first)?;
            let apart = net.reshape(net.permute(apart, &[0, 2, 3, 1])?, [2, 1, 6, 7, 8])?;
            Ok(vec![case.piece(net, v[0], Before::Zeros, 0, Some(v[0]))?.0, apart])
        })
        .unwrap();
    close(case, &out[0], &out[1]);
}
