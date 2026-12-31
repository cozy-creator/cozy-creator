//! [`OpKind::Moe`] on the processor, in 32 bits: what the card's kernels are compared with.

use crate::exec::adapter_cache::{decode_int8_convrot_packed, decode_w4a8_packed};
use crate::exec::cuda_backend::{dequantize_ggml_row_f32_pub, ggml_cpu_row_bytes_pub};
use crate::exec::executor::{ExecError, gelu_erf};
use crate::exec::graph::{DType, FfnAct, MoeExpertWeights, OpKind, WeightEncoding, WeightRef};

/// `[rows, cols]` of any format.
fn plain(weight: &WeightRef, bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, ExecError> {
    let dense = |dtype| {
        crate::author::pipeline::decode_f32_slice(bytes, dtype)
            .map_err(|e| ExecError::Backend { context: format!("weight '{}'", weight.key), detail: e.to_string() })
    };
    match weight.encoding {
        WeightEncoding::F32 => dense(DType::F32),
        WeightEncoding::Bf16 => dense(DType::Bf16),
        WeightEncoding::F16 => dense(DType::Fp16),
        WeightEncoding::Int8 => decode_int8_convrot_packed(bytes, rows, cols),
        WeightEncoding::W4a8 => decode_w4a8_packed(bytes, rows, cols),
        ggml => {
            let mut out = vec![0.0; rows * cols];
            for (row, from) in out.chunks_exact_mut(cols).zip(bytes.chunks_exact(ggml_cpu_row_bytes_pub(ggml, cols)?)) {
                dequantize_ggml_row_f32_pub(ggml, from, cols, row)?;
            }
            Ok(out)
        }
    }
}

pub(crate) fn activation(act: FfnAct, gate: f32, up: f32) -> f32 {
    let silu = |v: f32| v / (1.0 + (-v).exp());
    match act {
        FfnAct::SwiGlu => silu(gate) * up,
        FfnAct::GeGlu => gelu_erf(gate) * up,
        FfnAct::SwiGlu7 => {
            let (gate, up) = (gate.min(7.0), up.clamp(-7.0, 7.0));
            gate / (1.0 + (-1.702 * gate).exp()) * (up + 1.0)
        }
        FfnAct::Silu => silu(up),
        FfnAct::Gelu => 0.5 * up * (1.0 + ((2.0_f32 / std::f32::consts::PI).sqrt() * (up + 0.044_715 * up * up * up)).tanh()),
        FfnAct::GeluErf => gelu_erf(up),
        FfnAct::Relu2 => up.max(0.0).powi(2),
    }
}

/// The output for the rows of `x`; `bytes` gives a weight as it is stored.
pub(crate) fn moe<'b>(
    op: &OpKind,
    context: &str,
    x: &[f32],
    bytes: impl Fn(&WeightRef) -> Result<&'b [u8], ExecError>,
) -> Result<Vec<f32>, ExecError> {
    let OpKind::Moe {
        experts,
        top_k,
        in_features,
        hidden,
        act,
        router,
        router_weight,
        router_bias,
        pick_bias,
        expert_weights,
        packed_experts,
        shared_weights,
        ..
    } = op
    else {
        return Err(ExecError::Backend { context: context.to_owned(), detail: "not a mixture of experts".to_owned() });
    };
    let (n, dim) = (*experts, *in_features);
    let read = |w: &WeightRef, rows, cols| plain(w, bytes(w)?, rows, cols);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0.0_f32, |sum, (a, b)| sum + a * b);
    // `many` experts one behind the other.
    let ffn = |w: &MoeExpertWeights, many: usize| -> Result<_, ExecError> {
        let gate = w.gate_proj.as_ref().map(|g| read(g, many * hidden, dim)).transpose()?;
        if gate.is_none() && matches!(act, FfnAct::SwiGlu | FfnAct::GeGlu | FfnAct::SwiGlu7) {
            return Err(ExecError::Backend { context: context.to_owned(), detail: "the activation needs a gate".to_owned() });
        }
        let (up, down) = (read(&w.up_proj, many * hidden, dim)?, read(&w.down_proj, many * dim, *hidden)?);
        Ok(move |expert: usize, x: &[f32], weight: f32, sum: &mut [f32]| {
            let row = |rows: usize, cols: usize, r: usize| (expert * rows + r) * cols;
            let mid: Vec<f32> = (0..*hidden)
                .map(|h| {
                    let of = |m: &[f32]| dot(x, &m[row(*hidden, dim, h)..][..dim]);
                    activation(*act, gate.as_deref().map_or(0.0, of), of(&up))
                })
                .collect();
            for (o, sum) in sum.iter_mut().enumerate() {
                *sum += weight * dot(&mid, &down[row(dim, *hidden, o)..][..*hidden]);
            }
        })
    };
    let router_weight = read(router_weight, n, dim)?;
    let bias = router_bias.as_ref().map(|b| read(b, 1, n)).transpose()?;
    let pick_bias = pick_bias.as_ref().map(|b| read(b, 1, n)).transpose()?;
    let packed = packed_experts.as_ref().map(|w| ffn(w, n)).transpose()?;
    let single = expert_weights.iter().map(|w| ffn(w, 1)).collect::<Result<Vec<_>, _>>()?;
    let shared = shared_weights.iter().map(|w| ffn(w, 1)).collect::<Result<Vec<_>, _>>()?;
    let mut out = vec![0.0; x.len()];
    for (x, out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let logits: Vec<f32> =
            (0..n).map(|e| router_weight[e * dim..][..dim].iter().zip(x).fold(bias.as_ref().map_or(0.0, |b| b[e]), |sum, (w, x)| sum + x * w)).collect();
        for (e, weight) in router.picks(&logits, pick_bias.as_deref(), *top_k) {
            match &packed {
                Some(all) => all(e, x, weight, out),
                None => single[e](0, x, weight, out),
            }
        }
        for one in &shared {
            one(0, x, 1.0, out);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::{CheckpointWeightStore, Net};
    use crate::exec::adapter_cache::encode_int8_convrot_packed;
    use crate::exec::adapter_cache::tests::encode_w4a8_packed;
    use crate::exec::cuda_backend::WeightByteSource as _;
    use crate::exec::graph::{CanonicalF32, Moe, MoeKeys, OpGraph, Router, RouterScore, TensorDesc};
    use crate::exec::kernels::ExecTarget;
    use crate::exec::planner::compile_plan_ladder_prepared;

    const EXPERTS: usize = 8;
    const DIM: usize = 256;

    /// Numbers by the original's own lines (`magi2.py`).
    #[test]
    fn swiglu7_is_magi_2s_activation() {
        for (gate, up, want) in [(-3.0, 2.0, -0.054_213_934), (0.5, -9.0, -2.102_330_7), (9.0, 0.25, 8.749_942), (-8.0, 7.5, -7.813_142e-5)] {
            let got = activation(FfnAct::SwiGlu7, gate, up);
            assert!((got - want).abs() <= want.abs() * 1e-5, "{got} for {want}");
        }
    }

    fn mixture(encoding: WeightEncoding, act: FfnAct) -> (CheckpointWeightStore, Result<OpGraph, crate::author::AuthorError>) {
        let store = CheckpointWeightStore::new();
        let mut state = 7_u64;
        let mut some = |n: usize, size: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 40) as f32 / (1_u64 << 24) as f32 - 0.5) * size
                })
                .collect()
        };
        store.insert_f32("model", "gate.weight", [EXPERTS, DIM], &some(EXPERTS * DIM, 0.4)).unwrap();
        store.insert_f32("model", "expert_bias", [EXPERTS], &some(EXPERTS, 0.6)).unwrap();
        for name in ["gated", "up", "down"] {
            let plain = some(EXPERTS * DIM * DIM, 0.2);
            let bytes = match encoding {
                WeightEncoding::Int8 => encode_int8_convrot_packed(&plain, EXPERTS * DIM, DIM).unwrap(),
                WeightEncoding::W4a8 => encode_w4a8_packed(&plain, EXPERTS * DIM, DIM).unwrap(),
                _ => plain.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            store.insert_bytes("model", format!("{name}.weight"), vec![EXPERTS, DIM, DIM], encoding, bytes).unwrap();
        }
        let keys = MoeKeys {
            router: "gate".into(),
            expert_prefix: "experts".into(),
            shared_prefix: None,
            gate_proj: "gated".into(),
            up_proj: "up".into(),
            down_proj: "down".into(),
            packed_experts: true,
            pick_bias: Some("expert_bias".into()),
        };
        let router = Router { score: RouterScore::Sigmoid, scale: CanonicalF32::new(5.16), ..Router::default() };
        let moe = Moe { experts: EXPERTS, top_k: 3, shared: 0, hidden: DIM, act, router, keys };
        let graph = Net::record(&[("x", TensorDesc::contiguous(vec![1, 40, DIM], DType::Bf16))], &store, |net, xs| net.moe("", xs[0], &moe));
        (store, graph)
    }

    #[test]
    fn experts_in_8_and_4_bits_come_close_to_those_in_32() {
        let x: Vec<f32> = (0..5 * DIM).map(|i| ((i * 37 % 101) as f32 / 50.0 - 1.0) * 0.5).collect();
        let run = |encoding| {
            let (store, graph) = mixture(encoding, FfnAct::SwiGlu7);
            let graph = graph.unwrap();
            let bytes: std::collections::BTreeMap<String, Vec<u8>> =
                graph.nodes[0].op.weight_refs().into_iter().map(|w| (w.key.clone(), store.load_weight_bytes_for_ref(w).unwrap())).collect();
            moe(&graph.nodes[0].op, "moe", &x, |w| Ok(bytes[&w.key].as_slice())).unwrap()
        };
        let exact = run(WeightEncoding::F32);
        for (encoding, most) in [(WeightEncoding::Int8, 0.02), (WeightEncoding::W4a8, 0.2)] {
            let (off, all) = run(encoding).iter().zip(&exact).fold((0.0, 0.0), |(d, n), (a, b)| (d + (a - b).powi(2), n + b * b));
            let error = (off / all).sqrt();
            assert!(error < most && error > 0.0, "{encoding}: {error}");
        }
    }

    /// One launch for all experts: it can be recorded, whatever the number of rows.
    #[test]
    fn experts_in_8_bits_have_a_kernel_that_can_be_recorded_and_another_activation_has_none() {
        for encoding in [WeightEncoding::Int8, WeightEncoding::W4a8] {
            let plan = |act| {
                let graph = mixture(encoding, act).1.unwrap();
                let ladder = compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &crate::exec::expert_slots::tests::budget(), |_, _| Ok(1 << 20)).unwrap();
                let plan = ladder.primary().unwrap().clone();
                let bound = crate::exec::bind_cuda_plan(&graph, &plan).map(|_| ());
                (plan.arena.kernel_choices[0].clone(), bound)
            };
            let (choice, bound) = plan(FfnAct::SwiGlu7);
            assert_eq!((choice.kernel_id.as_str(), choice.capture_safe), ("cuda_backend::int8_moe", true));
            bound.unwrap();
            assert!(plan(FfnAct::SwiGlu).1.is_err(), "{encoding}");
            let graph = mixture(encoding, FfnAct::SwiGlu7).1.unwrap();
            let here = compile_plan_ladder_prepared(&graph, ExecTarget::CpuRef, &crate::exec::expert_slots::tests::budget(), |_, _| Ok(0)).unwrap();
            assert!(here.primary().unwrap().arena.kernel_choices[0].kernel_id.starts_with("cpu_ref_"));
        }
    }
}
