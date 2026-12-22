//! Standalone `cr-434` §11 GPU API Conformance Runner (`crates/strassen/examples/cr434_gpu_conformance.rs`).
//!
//! Exercises the unified Strassen Developer API (`Ops<'g>`, `Request<'r>`, `Tensor<'r>`,
//! `State<'r, S>`, `Sampler`, `Children`) and live CUDA execution engine (`DeviceTensorStore`,
//! plan-scoped weight residency, per-block streaming CUDA graphlets `#5395`, `PinnedDmaRing` `#5396`,
//! compound F32 `modulate`/`gate_residual` `#5393`, native cuDNN GQA + tiled single-head SDPA +
//! BF16 cuDNN Conv2d `#5371`, async `Request::spawn` + `PermitReleaseGuard` `#5390`, and `#5369`
//! stream-safe teardown) with zero multi-GB checkpoint dependencies.
//!
//! Run on a live CUDA GPU:
//!   `cargo run --release -p strassen --features cuda --example cr434_gpu_conformance -- --require-cuda`
//! Run CPU smoke mode (no GPU required):
//!   `cargo run -p strassen --example cr434_gpu_conformance -- --cpu`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Instant;

use serde::Serialize;

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::pipeline::{compile_plan_for, decode_f32_slice, encode_f32_slice};
use strassen::author::{
    AuthorError, AuthorResult, AuthorSession, CancelToken, CheckpointWeightStore, ChildDispatcher,
    ChildWaitPermit, HostTensor, MemoryWeightResolver, OperationId, PendingChild,
    PermitReleaseGuard, RequestSpec,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::exec::graph::{GateMode, WeightEncoding};
use strassen::exec::{
    CompiledPlan, ExecBackend, ExecError, ExecTarget, LiveBackendConfig, LiveExecBackend,
    MAX_PINNED_DMA_STAGE_BYTES, PinnedDmaConfig, ResidencyMode, ScheduleOp, VmmHandleRole,
    WeightByteSource, bind_cuda_plan, compile_plan_ladder_prepared,
};
use strassen::prelude::{
    Attn, Children, DType, Grid, Guidance, Guided, Image, Layout, Mod, Norm, Operation, Ops,
    Prediction, Preds, Rows, Sampler, SamplerKind, TensorDesc,
};
use strassen::{Engine, HardwareBudget, SmArch};

struct ThreadWake(std::thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: std::future::IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut.into_future());
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

#[derive(Debug, Serialize)]
struct CheckReport {
    name: &'static str,
    passed: bool,
    detail: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct ConformanceReport {
    mode: &'static str,
    cuda_feature_enabled: bool,
    all_passed: bool,
    checks: Vec<CheckReport>,
}

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn bf16_roundtrip(vals: &[f32]) -> Vec<f32> {
    let raw = encode_f32_slice(vals, DType::Bf16).expect("encode bf16");
    decode_f32_slice(&raw, DType::Bf16).expect("decode bf16")
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn open_engine(force_cpu: bool, require_cuda: bool) -> Result<(Arc<Engine>, bool), String> {
    if force_cpu {
        return Ok((Engine::cpu(SmArch::Sm120), false));
    }
    #[cfg(feature = "cuda")]
    {
        match Engine::cuda(EngineConfig::default()) {
            Ok(eng) => return Ok((eng, true)),
            Err(err) if require_cuda => {
                return Err(format!("--require-cuda failed to open CUDA Engine: {err}"));
            }
            Err(_) => {}
        }
    }
    #[cfg(not(feature = "cuda"))]
    if require_cuda {
        return Err("--require-cuda requested but binary was built without --features cuda".into());
    }
    Ok((Engine::cpu(SmArch::Sm120), false))
}

fn default_budget(vram_bytes: u64) -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: vram_bytes,
        vram_cap_bytes: Some(vram_bytes),
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 1.0,
    }
}

// ============================================================================
// Check 1: Eager vs single-graph capture vs replay
// ============================================================================

fn check_1_eager_vs_graph_capture_replay(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<serde_json::Value, String> {
    let (batch, seq, dim) = (1usize, 64usize, 256usize);
    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_bf16("model", "norm.weight", vec![dim])
        .map_err(|e| e.to_string())?;
    resolver
        .insert_bf16("model", "proj.weight", vec![dim, dim])
        .map_err(|e| e.to_string())?;

    let x_desc = TensorDesc::contiguous(vec![batch, seq, dim], DType::Bf16);
    let graph = Ops::record(&[("x", x_desc)], &resolver, |ops, xs| {
        let h = ops.rms_norm("norm", xs[0], 1e-6)?;
        let h = ops.linear("proj", h, dim)?;
        let h = ops.silu(h)?;
        ops.add(xs[0], h)
    })
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            ..Default::default()
        },
    );
    backend.insert_weight_bf16("model", "norm.weight", &vec![1.0_f32; dim]);
    backend.insert_weight_bf16("model", "proj.weight", &det_f32(dim * dim, 101, 0.05));

    let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty plan ladder")?
        .clone();

    let x_bytes = encode_f32_slice(&det_f32(batch * seq * dim, 7, 0.5), DType::Bf16)
        .map_err(|e| e.to_string())?;
    let inputs = BTreeMap::from([(graph.inputs[0], x_bytes)]);

    let out_eager = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let eager_vals = decode_f32_slice(&out_eager.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    backend.config_mut().enable_cuda_graphs = true;
    let out_capture = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let cap_vals = decode_f32_slice(&out_capture.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    let out_replay = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let rep_vals = decode_f32_slice(&out_replay.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    let diff_cap = max_abs_diff_f32(&eager_vals, &cap_vals);
    let diff_rep = max_abs_diff_f32(&eager_vals, &rep_vals);
    let st = backend.stats().clone();

    if diff_cap != 0.0 || diff_rep != 0.0 {
        return Err(format!(
            "eager vs capture/replay mismatch: cap={diff_cap}, rep={diff_rep}"
        ));
    }
    if out_capture.allocations_during_run != 0 || out_replay.allocations_during_run != 0 {
        return Err(format!(
            "unexpected allocations during run: cap={}, rep={}",
            out_capture.allocations_during_run, out_replay.allocations_during_run
        ));
    }
    if is_cuda && (st.cuda_graph_captures == 0 || st.cuda_graph_replays == 0) {
        return Err(format!(
            "expected CUDA graph capture & replay > 0, got captures={} replays={} fallbacks={}",
            st.cuda_graph_captures, st.cuda_graph_replays, st.cuda_graph_fallbacks
        ));
    }

    Ok(serde_json::json!({
        "residency_mode": format!("{:?}", plan.residency_mode),
        "max_abs_diff_eager_vs_capture": diff_cap,
        "max_abs_diff_eager_vs_replay": diff_rep,
        "allocations_since_ready_capture": out_capture.allocations_during_run,
        "allocations_since_ready_replay": out_replay.allocations_during_run,
        "cuda_graph_captures": st.cuda_graph_captures,
        "cuda_graph_replays": st.cuda_graph_replays,
    }))
}

// ============================================================================
// Check 2: Compound F32 modulate (scale = 0.003 sub-BF16-ULP) & gate_residual
// ============================================================================

fn check_2_compound_f32_modulate_and_gate_residual(
    engine: &Arc<Engine>,
) -> Result<serde_json::Value, String> {
    let (batch, seq, dim) = (2usize, 4usize, 64usize);
    let n = batch * seq * dim;
    let eps = 1e-6_f32;

    // Craft x where channel 0 has norm_x = 4.0 and canceling shift = -4.0 with scale = 0.003:
    // Exact F32: 4.0 * (1.0 + 0.003) - 4.0 = +0.012 (BF16 preserves ~0.01196).
    // Naive BF16 (bf16(1 + 0.003) = 1.0): 4.0 * 1.0 - 4.0 = 0.0 (100% signal loss!).
    let mut x_raw = vec![0.0_f32; n];
    for row in 0..(batch * seq) {
        x_raw[row * dim] = 2.0;
        for c in 1..16 {
            x_raw[row * dim + c] = 0.5 * if c % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let x_bf16 = bf16_roundtrip(&x_raw);

    // Compute exact F64 RMSNorm of x_bf16 for row 0 to craft canceling shift.
    let rms0 = (x_bf16[..dim]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / (dim as f64)
        + f64::from(eps))
    .sqrt();
    let norm0: Vec<f32> = x_bf16[..dim]
        .iter()
        .map(|&v| (f64::from(v) / rms0) as f32)
        .collect();
    let shift_raw: Vec<f32> = (0..batch).flat_map(|_| norm0.iter().map(|&v| -v)).collect();
    let scale_raw = vec![0.003_f32; batch * dim];
    let shift_bf16 = bf16_roundtrip(&shift_raw);
    let scale_bf16 = bf16_roundtrip(&scale_raw);

    // Exact F64 reference for modulate.
    let mut ref_mod = vec![0.0_f32; n];
    for b in 0..batch {
        for s in 0..seq {
            let r_off = (b * seq + s) * dim;
            let rms = (x_bf16[r_off..r_off + dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (dim as f64)
                + f64::from(eps))
            .sqrt();
            for c in 0..dim {
                let xn = f64::from(x_bf16[r_off + c]) / rms;
                let sc = f64::from(scale_bf16[b * dim + c]);
                let sh = f64::from(shift_bf16[b * dim + c]);
                ref_mod[r_off + c] = (xn * (1.0 + sc) + sh) as f32;
            }
        }
    }

    // Gate inputs including Ideogram sub-ULP ±0.003 test!
    let mut gate_raw = vec![0.0_f32; batch * dim];
    for i in 0..(batch * dim) {
        gate_raw[i] = match i % 4 {
            0 => 0.003,
            1 => -0.003,
            2 => 0.25,
            _ => -0.4,
        };
    }
    let gate_bf16 = bf16_roundtrip(&gate_raw);
    let y_bf16 = bf16_roundtrip(&det_f32(n, 22, 1.0));
    let x_zero = vec![0.0_f32; n];

    let resolver = MemoryWeightResolver::new();
    let desc_x = TensorDesc::contiguous(vec![batch, seq, dim], DType::Bf16);
    let desc_p = TensorDesc::contiguous(vec![batch, dim], DType::Bf16);
    let graph = Ops::record_multi(
        &[
            ("x", desc_x.clone()),
            ("shift", desc_p.clone()),
            ("scale", desc_p.clone()),
            ("x_zero", desc_x.clone()),
            ("y", desc_x),
            ("gate", desc_p),
        ],
        &resolver,
        |ops, ins| {
            let m = ops.modulate(
                ins[0],
                &Mod {
                    shift: Some(ins[1]),
                    scale: ins[2],
                    rows: Rows::PerBatch,
                },
                Norm::RMS,
                eps,
            )?;
            let gl = ops.gate_residual(ins[3], ins[4], ins[5], Rows::PerBatch, GateMode::Linear)?;
            let gt = ops.gate_residual(ins[3], ins[4], ins[5], Rows::PerBatch, GateMode::Tanh)?;
            let gs =
                ops.gate_residual(ins[3], ins[4], ins[5], Rows::PerBatch, GateMode::Sigmoid)?;
            Ok(vec![m, gl, gt, gs])
        },
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::new(Arc::clone(engine));
    let plan = compile_plan_for(&graph, &backend, &default_budget(128 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty plan")?
        .clone();
    let inputs = BTreeMap::from([
        (
            graph.inputs[0],
            encode_f32_slice(&x_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[1],
            encode_f32_slice(&shift_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[2],
            encode_f32_slice(&scale_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[3],
            encode_f32_slice(&x_zero, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[4],
            encode_f32_slice(&y_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
        (
            graph.inputs[5],
            encode_f32_slice(&gate_bf16, DType::Bf16).map_err(|e| e.to_string())?,
        ),
    ]);
    let out = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;

    let got_mod = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got_lin = decode_f32_slice(&out.outputs[&graph.outputs[1]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got_tanh = decode_f32_slice(&out.outputs[&graph.outputs[2]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got_sig = decode_f32_slice(&out.outputs[&graph.outputs[3]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    let mut ref_lin = vec![0.0_f32; n];
    let mut ref_tanh = vec![0.0_f32; n];
    let mut ref_sig = vec![0.0_f32; n];
    for b in 0..batch {
        for s in 0..seq {
            for c in 0..dim {
                let idx = (b * seq + s) * dim + c;
                let g = f64::from(gate_bf16[b * dim + c]);
                let y = f64::from(y_bf16[idx]);
                ref_lin[idx] = (g * y) as f32;
                ref_tanh[idx] = (g.tanh() * y) as f32;
                let sig = 1.0 / (1.0 + (-g).exp());
                ref_sig[idx] = (sig * y) as f32;
            }
        }
    }

    let mod_diff = max_abs_diff_f32(&got_mod, &ref_mod);
    let lin_diff = max_abs_diff_f32(&got_lin, &ref_lin);
    let tanh_diff = max_abs_diff_f32(&got_tanh, &ref_tanh);
    let sig_diff = max_abs_diff_f32(&got_sig, &ref_sig);

    // Verify sub-BF16-ULP channel 0 is strictly non-zero and matches F64 reference!
    if got_mod[0].abs() < 0.005 || mod_diff > 5e-3 {
        return Err(format!(
            "modulate sub-BF16-ULP check failed: got[0]={} ref[0]={} max_diff={mod_diff}",
            got_mod[0], ref_mod[0]
        ));
    }
    if lin_diff > 5e-3 || tanh_diff > 5e-3 || sig_diff > 5e-3 {
        return Err(format!(
            "gate_residual parity failed: lin={lin_diff} tanh={tanh_diff} sig={sig_diff}"
        ));
    }
    // Check both signs of g = ±0.003 in GateMode::Tanh didn't collapse to 0.0!
    if got_tanh[0].signum() != ref_tanh[0].signum()
        || got_tanh[1].signum() != ref_tanh[1].signum()
        || got_tanh[0] == 0.0
        || got_tanh[1] == 0.0
    {
        return Err(format!(
            "GateMode::Tanh collapsed at g=±0.003: got=({}, {}), ref=({}, {})",
            got_tanh[0], got_tanh[1], ref_tanh[0], ref_tanh[1]
        ));
    }

    Ok(serde_json::json!({
        "modulate_scale_0_003_got0": got_mod[0],
        "modulate_scale_0_003_ref0": ref_mod[0],
        "modulate_max_abs_diff": mod_diff,
        "gate_linear_max_abs_diff": lin_diff,
        "gate_tanh_max_abs_diff": tanh_diff,
        "gate_sigmoid_max_abs_diff": sig_diff,
        "gate_tanh_pm_0_003_preserved": true,
    }))
}

// ============================================================================
// Check 3: Native cuDNN GQA (8/2), Tiled Single-Head SDPA (D=1024), BF16 Conv2d
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn sdpa_f64_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    sq: usize,
    sk: usize,
    h: usize,
    h_kv: usize,
    d: usize,
) -> Vec<f32> {
    let scale = 1.0_f64 / (d as f64).sqrt();
    let ratio = h / h_kv;
    let mut out = vec![0.0_f32; b * sq * h * d];
    for bi in 0..b {
        for hi in 0..h {
            let kvh = hi / ratio;
            for qi in 0..sq {
                let mut scores = vec![0.0_f64; sk];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..sk {
                    let mut dot = 0.0_f64;
                    for di in 0..d {
                        let qv = f64::from(q[((bi * sq + qi) * h + hi) * d + di]);
                        let kv = f64::from(k[((bi * sk + ki) * h_kv + kvh) * d + di]);
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..sk {
                        let p = scores[ki] / denom;
                        let vv = f64::from(v[((bi * sk + ki) * h_kv + kvh) * d + di]);
                        acc += p * vv;
                    }
                    out[((bi * sq + qi) * h + hi) * d + di] = acc as f32;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv2d_f64_ref(
    x: &[f32],
    w: &[f32],
    b: usize,
    ci: usize,
    h: usize,
    wi: usize,
    co: usize,
    kh: usize,
    kw: usize,
    pad: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; b * co * h * wi];
    for bi in 0..b {
        for oc in 0..co {
            for oh in 0..h {
                for ow in 0..wi {
                    let mut acc = 0.0_f64;
                    for ic in 0..ci {
                        for fy in 0..kh {
                            let iy = oh as isize + fy as isize - pad as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for fx in 0..kw {
                                let ix = ow as isize + fx as isize - pad as isize;
                                if ix < 0 || ix >= wi as isize {
                                    continue;
                                }
                                let xv = f64::from(
                                    x[((bi * ci + ic) * h + iy as usize) * wi + ix as usize],
                                );
                                let wv = f64::from(w[((oc * ci + ic) * kh + fy) * kw + fx]);
                                acc += xv * wv;
                            }
                        }
                    }
                    out[((bi * co + oc) * h + oh) * wi + ow] = acc as f32;
                }
            }
        }
    }
    out
}

fn check_3_gqa_single_head_sdpa_and_bf16_conv2d(
    engine: &Arc<Engine>,
) -> Result<serde_json::Value, String> {
    let mut backend = LiveExecBackend::new(Arc::clone(engine));
    let budget = default_budget(256 << 20);

    // 3a. Native cuDNN GQA (heads=8, kv_heads=2, head_dim=64).
    let (b, sq, sk, h, h_kv, hd) = (1, 32, 32, 8, 2, 64);
    let q_gqa = bf16_roundtrip(&det_f32(b * sq * h * hd, 301, 0.3));
    let k_gqa = bf16_roundtrip(&det_f32(b * sk * h_kv * hd, 302, 0.3));
    let v_gqa = bf16_roundtrip(&det_f32(b * sk * h_kv * hd, 303, 0.3));
    let g_gqa = Ops::record(
        &[
            (
                "q",
                TensorDesc::new(vec![b, sq, h, hd], DType::Bf16, Layout::Bshd),
            ),
            (
                "k",
                TensorDesc::new(vec![b, sk, h_kv, hd], DType::Bf16, Layout::Bshd),
            ),
            (
                "v",
                TensorDesc::new(vec![b, sk, h_kv, hd], DType::Bf16, Layout::Bshd),
            ),
        ],
        &MemoryWeightResolver::new(),
        |ops, ins| {
            ops.attention(ins[0], &[(ins[1], ins[2])], &Attn::new(h, h_kv, hd))
        },
    )
    .map_err(|e| e.to_string())?;
    let plan_gqa = compile_plan_for(&g_gqa, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty GQA plan")?
        .clone();
    let out_gqa = backend
        .execute_plan_with_graph_capture(
            &g_gqa,
            &plan_gqa,
            &BTreeMap::from([
                (
                    g_gqa.inputs[0],
                    encode_f32_slice(&q_gqa, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_gqa.inputs[1],
                    encode_f32_slice(&k_gqa, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_gqa.inputs[2],
                    encode_f32_slice(&v_gqa, DType::Bf16).map_err(|e| e.to_string())?,
                ),
            ]),
        )
        .map_err(|e| e.to_string())?;
    let got_gqa = decode_f32_slice(&out_gqa.outputs[&g_gqa.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let ref_gqa = sdpa_f64_ref(&q_gqa, &k_gqa, &v_gqa, b, sq, sk, h, h_kv, hd);
    let gqa_diff = max_abs_diff_f32(&got_gqa, &ref_gqa);

    // 3b. Tiled GPU single-head SDPA (heads=1, kv_heads=1, head_dim=1024).
    let (sh_s, sh_hd) = (16usize, 1024usize);
    let q_sh = bf16_roundtrip(&det_f32(sh_s * sh_hd, 311, 0.2));
    let k_sh = bf16_roundtrip(&det_f32(sh_s * sh_hd, 312, 0.2));
    let v_sh = bf16_roundtrip(&det_f32(sh_s * sh_hd, 313, 0.2));
    let g_sh = Ops::record(
        &[
            (
                "q",
                TensorDesc::new(vec![1, sh_s, 1, sh_hd], DType::Bf16, Layout::Bshd),
            ),
            (
                "k",
                TensorDesc::new(vec![1, sh_s, 1, sh_hd], DType::Bf16, Layout::Bshd),
            ),
            (
                "v",
                TensorDesc::new(vec![1, sh_s, 1, sh_hd], DType::Bf16, Layout::Bshd),
            ),
        ],
        &MemoryWeightResolver::new(),
        |ops, ins| {
            ops.attention(ins[0], &[(ins[1], ins[2])], &Attn::new(1, 1, sh_hd))
        },
    )
    .map_err(|e| e.to_string())?;
    let plan_sh = compile_plan_for(&g_sh, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty single-head SDPA plan")?
        .clone();
    let out_sh = backend
        .execute_plan_with_graph_capture(
            &g_sh,
            &plan_sh,
            &BTreeMap::from([
                (
                    g_sh.inputs[0],
                    encode_f32_slice(&q_sh, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_sh.inputs[1],
                    encode_f32_slice(&k_sh, DType::Bf16).map_err(|e| e.to_string())?,
                ),
                (
                    g_sh.inputs[2],
                    encode_f32_slice(&v_sh, DType::Bf16).map_err(|e| e.to_string())?,
                ),
            ]),
        )
        .map_err(|e| e.to_string())?;
    let got_sh = decode_f32_slice(&out_sh.outputs[&g_sh.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let ref_sh = sdpa_f64_ref(&q_sh, &k_sh, &v_sh, 1, sh_s, sh_s, 1, 1, sh_hd);
    let sh_diff = max_abs_diff_f32(&got_sh, &ref_sh);

    // 3c. #5371 cuDNN BF16 Conv2d planned workspace (`[1, 16, 16, 16] -> [1, 32, 16, 16]`, 3x3).
    let (cb, ci, co, ch, cw) = (1usize, 16usize, 32usize, 16usize, 16usize);
    let x_conv = bf16_roundtrip(&det_f32(cb * ci * ch * cw, 321, 0.3));
    let w_conv = bf16_roundtrip(&det_f32(co * ci * 3 * 3, 322, 0.1));
    let mut conv_res = MemoryWeightResolver::new();
    conv_res
        .insert_bf16("model", "conv.weight", vec![co, ci, 3, 3])
        .map_err(|e| e.to_string())?;
    let g_conv = Ops::record(
        &[(
            "x",
            TensorDesc::new(vec![cb, ci, ch, cw], DType::Bf16, Layout::Nchw),
        )],
        &conv_res,
        |ops, ins| ops.conv2d("conv", ins[0], co, [3, 3], [1, 1], [1, 1]),
    )
    .map_err(|e| e.to_string())?;
    backend.insert_weight_bf16("model", "conv.weight", &w_conv);
    let plan_conv = compile_plan_for(&g_conv, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty conv2d plan")?
        .clone();
    let out_conv = backend
        .execute_plan_with_graph_capture(
            &g_conv,
            &plan_conv,
            &BTreeMap::from([(
                g_conv.inputs[0],
                encode_f32_slice(&x_conv, DType::Bf16).map_err(|e| e.to_string())?,
            )]),
        )
        .map_err(|e| e.to_string())?;
    let got_conv = decode_f32_slice(&out_conv.outputs[&g_conv.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let ref_conv = conv2d_f64_ref(&x_conv, &w_conv, cb, ci, ch, cw, co, 3, 3, 1);
    let conv_diff = max_abs_diff_f32(&got_conv, &ref_conv);

    if gqa_diff > 2e-2 || sh_diff > 2e-2 || conv_diff > 5e-2 {
        return Err(format!(
            "numerical parity failure: gqa={gqa_diff} single_head_d1024={sh_diff} bf16_conv2d={conv_diff}"
        ));
    }
    if out_conv.allocations_during_run != 0 {
        return Err(format!(
            "bf16 conv2d performed {} unplanned allocations after Ready",
            out_conv.allocations_during_run
        ));
    }

    Ok(serde_json::json!({
        "gqa_8_2_max_abs_diff": gqa_diff,
        "single_head_d1024_max_abs_diff": sh_diff,
        "bf16_conv2d_max_abs_diff": conv_diff,
        "bf16_conv2d_allocations_during_run": out_conv.allocations_during_run,
    }))
}

// ============================================================================
// Check 4: Multi-step compute_many (ref K/V) + sample + explicit advance
// ============================================================================

fn check_4_resident_request_loop_spill_and_state(
    engine: &Arc<Engine>,
) -> Result<serde_json::Value, String> {
    let dim = 64usize;
    let store = Arc::new(CheckpointWeightStore::new());
    let mut eye = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        eye[i * dim + i] = 1.0;
    }
    let w_eye = HostTensor::from_f32(&eye, [dim, dim]).map_err(|e| e.to_string())?;
    for key in [
        "ref_k.weight",
        "ref_v.weight",
        "alias.weight",
        "step.weight",
    ] {
        store
            .insert_tensor("model", key, &w_eye)
            .map_err(|e| e.to_string())?;
    }

    let mut session = AuthorSession::new(
        Arc::clone(engine),
        RequestSpec::new(
            1,
            OperationId::new("conformance", "resident"),
            default_budget(256 << 20),
        ),
    );
    session.rebind_weights(store);

    let mut host = SessionRequestHost::new(&mut session);

    // 4a. `[y, y]` alias refcount == 2 (charged once).
    with_request(&mut host, |req| {
        block_on(async {
            let x = req
                .import(HostTensor::from_f32(&det_f32(dim, 41, 1.0), [1, dim])?)
                .await?;
            let _refs = req
                .compute_many(&x, |ops, v| {
                    let y = ops.linear("alias", v, dim)?;
                    Ok(vec![y, y])
                })
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .map_err(|e| e.to_string())?;
    let alias_backings = host.last_graph_output_backings().to_vec();
    if alias_backings.len() != 2 {
        return Err(format!(
            "expected 2 alias output backings, got {}",
            alias_backings.len()
        ));
    }
    let (alias_b0, alias_dev) = alias_backings[0].clone();
    let alias_b1 = alias_backings[1].0;
    let alias_refcount = host
        .session()
        .tensor_store()
        .refcount(&alias_dev)
        .map_err(|e| e.to_string())?;
    if alias_b0 != alias_b1 || alias_refcount != 2 {
        return Err(format!(
            "[y, y] alias invariant failed: b0={alias_b0} b1={alias_b1} refcount={alias_refcount}"
        ));
    }

    // 4b. Multi-step `compute_many` (ref K/V `[k, v]`) + `req.sample` (unguided Euler + joint
    //     guided Heun) -> 0 B H2D & 0 B D2H!
    host.clear_run_io_history();
    with_request(&mut host, |req| {
        block_on(async {
            let ref_in = req
                .import(HostTensor::from_f32(&det_f32(dim, 42, 0.5), [1, dim])?)
                .await?;
            let kv = req
                .compute_many(&ref_in, |ops, r| {
                    let k = ops.linear("ref_k", r, dim)?;
                    let v = ops.linear("ref_v", r, dim)?;
                    Ok(vec![k, v])
                })
                .await?;
            let x0 = req
                .import(HostTensor::from_f32(&vec![1.0_f32; dim], [1, dim])?)
                .await?;
            let sampler = Sampler::new(SamplerKind::Euler, Grid::flow_match_shifted(4, 1.0)?)?;
            let _out = req
                .sample(x0, &sampler, &kv, |ops, x, _st, kv_vals| {
                    let h = ops.linear("step", x, dim)?;
                    ops.add(h, kv_vals[0])
                })
                .await?;
            // Also verify 2-step Heun dual-slope joint CFG executes on-device with 0 B H2D/D2H!
            let heun_x0 = req
                .import(HostTensor::from_f32(&vec![1.0_f32; dim], [1, dim])?)
                .await?;
            let heun_sampler = Sampler::new(SamplerKind::Heun, Grid::sigmas(vec![1.0, 0.5, 0.0])?)?;
            let guided_kv = Guided::new(kv[0].clone(), kv[1].clone(), Guidance::Cfg { scale: 2.0 });
            let _heun_out = req
                .sample(heun_x0, &heun_sampler, &guided_kv, |ops, x, _st, br| {
                    Ok(Preds::joint(ops.add(x, br.cond)?, ops.add(x, br.uncond)?))
                })
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .map_err(|e| e.to_string())?;
    let sample_dev = host
        .last_graph_output_backings()
        .first()
        .ok_or("missing sample dev handle")?
        .1
        .clone();
    let sample_runs = host.run_io_history().len();
    let sample_h2d: u64 = host.run_io_history().iter().map(|&(h, _)| h).sum();
    let sample_d2h: u64 = host.run_io_history().iter().map(|&(_, d)| d).sum();
    if sample_runs == 0 || sample_h2d != 0 || sample_d2h != 0 {
        return Err(format!(
            "req.sample transferred host bytes across {sample_runs} runs: h2d={sample_h2d} d2h={sample_d2h}"
        ));
    }

    // 4c. Explicit `for step in sampler.steps()` `req.advance` loop: verify H2D == 0 & D2H == 0
    //     across all resident steps, plus aborted `State<'r>` rollback preserving committed version.
    host.clear_run_io_history();
    let (final_bytes_resident, version_after_abort) = {
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(4, 1.0).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        with_request(&mut host, |req| {
            block_on(async {
                let r = req
                    .import(HostTensor::from_f32(&vec![0.25_f32; dim], [1, dim])?)
                    .await?;
                let cond_kv = req
                    .compute_many(&r, |ops, v| {
                        Ok(vec![
                            ops.linear("ref_k", v, dim)?,
                            ops.linear("ref_v", v, dim)?,
                        ])
                    })
                    .await?;
                let x0 = req
                    .import(HostTensor::from_f32(&vec![2.0_f32; dim], [1, dim])?)
                    .await?;
                let mut state = req.state(x0).await?;

                for step in sampler.steps() {
                    req.advance(
                        &mut state,
                        &(step, cond_kv.clone()),
                        |ops, lat, (st, kv_vals)| {
                            let pred = ops.add(lat, kv_vals[1])?;
                            let (next, _) =
                                sampler.step_op(ops, &st, lat, Prediction::Velocity(pred), &[])?;
                            Ok(next)
                        },
                    )
                    .await?;
                }

                let bad = req
                    .advance(&mut state, &(), |ops, lat, ()| ops.reshape(lat, [dim]))
                    .await;
                if bad.is_ok() {
                    return Err(AuthorError::InvalidOp {
                        op: "conformance_4c".into(),
                        detail: "expected mismatched state shape advance to abort".into(),
                    });
                }
                let v_after = state.version();
                let finished = state.finish();
                let bytes = req.readback(&finished).await?.into_bytes();
                Ok::<_, AuthorError>((bytes, v_after))
            })
        })
        .map_err(|e| e.to_string())?
    };
    if version_after_abort != 4 {
        return Err(format!(
            "aborted advance corrupted state version: expected 4, got {version_after_abort}"
        ));
    }
    let io_history = host.run_io_history();
    if io_history.len() != 5 {
        return Err(format!(
            "expected 5 graph runs in 4c (1 compute_many + 4 advance), got {}",
            io_history.len()
        ));
    }
    let step_io: Vec<(usize, u64, u64)> = io_history[1..]
        .iter()
        .enumerate()
        .map(|(idx, &(h2d, d2h))| (idx, h2d, d2h))
        .collect();
    for &(idx, h2d, d2h) in &step_io {
        if h2d != 0 || d2h != 0 {
            return Err(format!(
                "explicit advance step {idx} transferred host bytes: h2d={h2d} d2h={d2h}"
            ));
        }
    }

    // 4d. Resident handle readback verification (public host spill tier removed per cr-444).
    let finished_dev = host
        .last_graph_output_backings()
        .first()
        .ok_or("missing finished device handle")?
        .1
        .clone();
    let resident_bytes = host
        .session_mut()
        .readback_tensor(&finished_dev)
        .map_err(|e| e.to_string())?;
    if resident_bytes.is_empty() {
        return Err("empty resident sample tensor bytes".into());
    }

    // 4e. Stale generation returns `ExecError::ValueLost`.
    let new_gen = host.session_mut().invalidate_tensor_generation();
    let stale = host.session_mut().readback_tensor(&finished_dev);
    let value_lost_ok = matches!(stale, Err(AuthorError::Exec(ExecError::ValueLost { .. })));
    if !value_lost_ok {
        return Err(format!("expected ValueLost on stale handle, got {stale:?}"));
    }

    Ok(serde_json::json!({
        "alias_refcount": alias_refcount,
        "sample_graph_runs": sample_runs,
        "sample_total_h2d_bytes": sample_h2d,
        "sample_total_d2h_bytes": sample_d2h,
        "explicit_advance_steps_io": step_io,
        "version_after_aborted_advance": version_after_abort,
        "stale_generation_value_lost": value_lost_ok,
        "invalidated_generation": new_gen,
        "final_state_bytes_len": final_bytes_resident.len(),
    }))
}

// ============================================================================
// Check 5: Each plan holds exactly its reservations (Graph A 20 MiB -> Graph B 4 MiB, B1)
// ============================================================================

fn check_5_plan_scoped_residency(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<serde_json::Value, String> {
    // Graph A: [2048, 5120] BF16 = 20 MiB weights.
    // Graph B: [1024, 2048] BF16 = 4 MiB weights.
    let (in_a, out_a) = (5120usize, 2048usize);
    let (in_b, out_b) = (2048usize, 1024usize);

    let mut res_a = MemoryWeightResolver::new();
    res_a
        .insert_bf16("model", "a.weight", vec![out_a, in_a])
        .map_err(|e| e.to_string())?;
    let mut res_b = MemoryWeightResolver::new();
    res_b
        .insert_bf16("model", "b.weight", vec![out_b, in_b])
        .map_err(|e| e.to_string())?;

    let g_a = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, 4, in_a], DType::Bf16))],
        &res_a,
        |ops, xs| ops.linear("a", xs[0], out_a),
    )
    .map_err(|e| e.to_string())?;
    let g_b = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, 4, in_b], DType::Bf16))],
        &res_b,
        |ops, xs| ops.linear("b", xs[0], out_b),
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: true,
            ..Default::default()
        },
    );
    backend.insert_weight_bytes("model", "a.weight", vec![0u8; out_a * in_a * 2]);
    backend.insert_weight_bytes("model", "b.weight", vec![0u8; out_b * in_b * 2]);

    let budget = default_budget(256 << 20);
    let plan_a = compile_plan_for(&g_a, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty plan A")?
        .clone();
    let plan_b = compile_plan_for(&g_b, &backend, &budget)
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty plan B")?
        .clone();

    let inp_a = BTreeMap::from([(g_a.inputs[0], vec![0u8; 4 * in_a * 2])]);
    let inp_b = BTreeMap::from([(g_b.inputs[0], vec![0u8; 4 * in_b * 2])]);
    let arena_reservation = |plan: &CompiledPlan| -> usize {
        let bytes = if is_cuda {
            plan.vmm_reservations
                .iter()
                .find(|r| r.role == VmmHandleRole::ActivationArena)
                .map_or(0, |r| r.aligned_bytes)
        } else {
            plan.arena.total_arena_bytes
        };
        bytes as usize
    };

    backend
        .execute_plan_with_graph_capture(&g_a, &plan_a, &inp_a)
        .map_err(|e| e.to_string())?;
    let a1_uploaded = backend.stats().pinned_bytes_uploaded_last_run;
    backend
        .execute_plan_with_graph_capture(&g_a, &plan_a, &inp_a)
        .map_err(|e| e.to_string())?;
    let a2_uploaded = backend.stats().pinned_bytes_uploaded_last_run;
    let a2_replays = backend.stats().cuda_graph_replays;

    // B1: switching plans keeps only plan B's reservations resident (#5331).
    backend
        .execute_plan_with_graph_capture(&g_b, &plan_b, &inp_b)
        .map_err(|e| e.to_string())?;
    let b_resident = (
        backend.resident_pinned_weight_count(),
        backend.resident_pinned_bytes(),
        backend.allocated_arena_bytes(),
    );
    let b_expected = (1, (out_b * in_b * 2) as u64, arena_reservation(&plan_b));

    backend
        .execute_plan_with_graph_capture(&g_a, &plan_a, &inp_a)
        .map_err(|e| e.to_string())?;
    let a3_uploaded = backend.stats().pinned_bytes_uploaded_last_run;
    let a3_arena = backend.allocated_arena_bytes();

    if a2_uploaded != 0 {
        return Err(format!("repeating Graph A re-uploaded {a2_uploaded} B"));
    }
    if is_cuda && a2_replays == 0 {
        return Err("repeating Graph A did not replay its captured graph".to_owned());
    }
    if b_resident != b_expected {
        return Err(format!(
            "Graph B holds (weights, pinned bytes, arena bytes) = {b_resident:?}; its plan reserves {b_expected:?}"
        ));
    }
    if a3_uploaded != a1_uploaded || a3_arena != arena_reservation(&plan_a) {
        return Err(format!(
            "returning to Graph A: uploaded {a3_uploaded} B (first run {a1_uploaded} B), arena {a3_arena} B"
        ));
    }

    let st = backend.stats().clone();
    Ok(serde_json::json!({
        "graph_a_first_upload_bytes": a1_uploaded,
        "graph_a_repeat_upload_bytes": a2_uploaded,
        "graph_b_resident": b_resident,
        "graph_a_return_upload_bytes": a3_uploaded,
        "pinned_bytes_evicted_total": st.pinned_bytes_evicted_total,
        "cuda_graph_replays": st.cuda_graph_replays,
    }))
}

// ============================================================================
// Check 6: Per-block CUDA Graphlets while streaming (#5395)
// ============================================================================

fn check_6_streaming_cuda_graphlets(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<serde_json::Value, String> {
    // 8 transformer-like blocks, each with ~4 MiB weights (32 MiB total raw weights).
    // Tight 20 MiB budget forces PartialResidentPin (or FullDoubleBuffered) streaming with 2 ring slots!
    let (num_blocks, seq, dim) = (8usize, 16usize, 1024usize);
    let mut resolver = MemoryWeightResolver::new();
    for i in 0..num_blocks {
        resolver
            .insert_bf16("model", format!("blocks.{i}.norm.weight"), vec![dim])
            .map_err(|e| e.to_string())?;
        resolver
            .insert_bf16("model", format!("blocks.{i}.fc1.weight"), vec![dim, dim])
            .map_err(|e| e.to_string())?;
        resolver
            .insert_bf16("model", format!("blocks.{i}.fc2.weight"), vec![dim, dim])
            .map_err(|e| e.to_string())?;
    }

    let graph = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, seq, dim], DType::Bf16))],
        &resolver,
        |ops, xs| {
            let mut h = xs[0];
            for i in 0..num_blocks {
                h = ops.block(i, "blocks", |b| {
                    let y = b.rms_norm("norm", h, 1e-6)?;
                    let y = b.linear("fc1", y, dim)?;
                    let y = b.silu(y)?;
                    let y = b.linear("fc2", y, dim)?;
                    b.add(h, y)
                })?;
            }
            Ok(h)
        },
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            ..Default::default()
        },
    );
    let w_norm = vec![1.0_f32; dim];
    let w_fc = det_f32(dim * dim, 601, 0.02);
    for i in 0..num_blocks {
        backend.insert_weight_bf16("model", format!("blocks.{i}.norm.weight"), &w_norm);
        backend.insert_weight_bf16("model", format!("blocks.{i}.fc1.weight"), &w_fc);
        backend.insert_weight_bf16("model", format!("blocks.{i}.fc2.weight"), &w_fc);
    }

    // Tight 20 MiB budget forces streaming (FullResident needs >= 26 MiB VMM).
    let tight_budget = default_budget(20 << 20);
    let plan = compile_plan_for(&graph, &backend, &tight_budget)
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty streaming plan")?
        .clone();
    if !matches!(
        plan.residency_mode,
        ResidencyMode::PartialResidentPin { .. } | ResidencyMode::FullDoubleBuffered { .. }
    ) {
        return Err(format!(
            "expected streaming residency mode under 20 MiB cap, got {:?}",
            plan.residency_mode
        ));
    }

    let inputs = BTreeMap::from([(
        graph.inputs[0],
        encode_f32_slice(&det_f32(seq * dim, 602, 0.25), DType::Bf16).map_err(|e| e.to_string())?,
    )]);

    let out_eager = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let eager_vals = decode_f32_slice(&out_eager.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    backend.config_mut().enable_cuda_graphs = true;
    let out_g1 = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let g1_vals = decode_f32_slice(&out_g1.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    let out_g2 = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let g2_vals = decode_f32_slice(&out_g2.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;

    let diff_g1 = max_abs_diff_f32(&eager_vals, &g1_vals);
    let diff_g2 = max_abs_diff_f32(&eager_vals, &g2_vals);
    let st = backend.stats().clone();

    if diff_g1 != 0.0 || diff_g2 != 0.0 {
        return Err(format!(
            "eager vs streaming graphlet mismatch: run1={diff_g1} run2={diff_g2}"
        ));
    }
    if out_g1.allocations_during_run != 0 || out_g2.allocations_during_run != 0 {
        return Err(format!(
            "streaming graphlets allocated after Ready: run1={} run2={}",
            out_g1.allocations_during_run, out_g2.allocations_during_run
        ));
    }
    if is_cuda && (st.cuda_graphlet_captures == 0 || st.cuda_graphlet_replays == 0) {
        return Err(format!(
            "expected streaming graphlet captures & replays > 0, got captures={} replays={} fallbacks={}",
            st.cuda_graphlet_captures, st.cuda_graphlet_replays, st.cuda_graphlet_fallbacks
        ));
    }

    Ok(serde_json::json!({
        "residency_mode": format!("{:?}", plan.residency_mode),
        "max_abs_diff_eager_vs_graphlet_capture": diff_g1,
        "max_abs_diff_eager_vs_graphlet_replay": diff_g2,
        "allocations_since_ready_run1": out_g1.allocations_during_run,
        "allocations_since_ready_run2": out_g2.allocations_during_run,
        "cuda_graphlet_captures": st.cuda_graphlet_captures,
        "cuda_graphlet_replays": st.cuda_graphlet_replays,
        "streamed_bytes_h2d_last_run": st.streamed_bytes_h2d_last_run,
    }))
}

// ============================================================================
// Check 7: Direct Pinned-Host DMA throughput (256 MiB via PinnedDmaRing #5396)
// ============================================================================

struct PreloadedDmaSource {
    chunk: Arc<Vec<u8>>,
}

impl WeightByteSource for PreloadedDmaSource {
    fn load_weight_bytes(&self, _slot: &str, _key: &str) -> Result<Vec<u8>, ExecError> {
        Ok((*self.chunk).clone())
    }

    fn load_weight_readonly_arc(
        &self,
        _slot: &str,
        _key: &str,
    ) -> Result<Option<Arc<dyn AsRef<[u8]> + Send + Sync>>, ExecError> {
        Ok(Some(
            Arc::clone(&self.chunk) as Arc<dyn AsRef<[u8]> + Send + Sync>
        ))
    }
}

fn check_7_pinned_dma_throughput(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<serde_json::Value, String> {
    // 4 pinned weights of 64 MiB each ([4096, 8192] BF16) = 256 MiB total upload through PinnedDmaRing.
    let (in_f, out_f) = (8192usize, 4096usize);
    let chunk_bytes = out_f * in_f * 2; // 64 MiB
    let total_bytes = (chunk_bytes * 4) as u64; // 256 MiB

    let mut resolver = MemoryWeightResolver::new();
    for i in 0..4 {
        resolver
            .insert_bf16("model", format!("w{i}.weight"), vec![out_f, in_f])
            .map_err(|e| e.to_string())?;
    }
    let graph = Ops::record(
        &[("x", TensorDesc::contiguous(vec![1, 1, in_f], DType::Bf16))],
        &resolver,
        |ops, xs| {
            let mut acc = ops.linear("w0", xs[0], out_f)?;
            for i in 1..4 {
                let h = ops.linear(&format!("w{i}"), xs[0], out_f)?;
                acc = ops.add(acc, h)?;
            }
            Ok(acc)
        },
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::new(Arc::clone(engine));
    backend.set_pinned_dma_config(PinnedDmaConfig::default());
    let shared_chunk = Arc::new(vec![0u8; chunk_bytes]);
    backend.bind_weight_source(Arc::new(PreloadedDmaSource {
        chunk: shared_chunk,
    }));

    let plan = compile_plan_for(&graph, &backend, &default_budget(512 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty DMA plan")?
        .clone();

    let t0 = Instant::now();
    backend.prepare(&graph, &plan).map_err(|e| e.to_string())?;
    #[cfg(feature = "cuda")]
    if is_cuda {
        let _ = engine.sync_copy();
        let _ = engine.sync_compute();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let st = backend.stats().clone();
    let gbps = (total_bytes as f64) / (elapsed_s * 1e9);

    if st.pinned_stage_peak_bytes > MAX_PINNED_DMA_STAGE_BYTES as u64 {
        return Err(format!(
            "pinned_stage_peak_bytes {} > 128 MiB cap",
            st.pinned_stage_peak_bytes
        ));
    }
    if is_cuda && st.pinned_dma_bytes_total < total_bytes {
        return Err(format!(
            "expected >= {total_bytes} B via PinnedDmaRing, got {} B (fallback={} B)",
            st.pinned_dma_bytes_total, st.pinned_dma_fallback_bytes_total
        ));
    }

    Ok(serde_json::json!({
        "uploaded_bytes": total_bytes,
        "elapsed_ms": elapsed_s * 1e3,
        "pinned_dma_gbps": gbps,
        "pinned_dma_bytes_total": st.pinned_dma_bytes_total,
        "pinned_dma_zero_copy_bytes_total": st.pinned_dma_zero_copy_bytes_total,
        "pinned_dma_fallback_bytes_total": st.pinned_dma_fallback_bytes_total,
        "pinned_stage_peak_bytes": st.pinned_stage_peak_bytes,
        "stage_cap_128mib_honored": st.pinned_stage_peak_bytes <= MAX_PINNED_DMA_STAGE_BYTES as u64,
    }))
}

// ============================================================================
// Check 8: Async Request::spawn + Children + PermitReleaseGuard + #5369 drop
// ============================================================================

struct GpuPermit {
    held: Mutex<bool>,
    cv: Condvar,
    releases: AtomicUsize,
}

impl GpuPermit {
    fn acquire(&self) {
        let mut g = self.held.lock().unwrap();
        while *g {
            g = self.cv.wait(g).unwrap();
        }
        *g = true;
    }

    fn release(&self) {
        *self.held.lock().unwrap() = false;
        self.releases.fetch_add(1, Ordering::Relaxed);
        self.cv.notify_one();
    }
}

struct PermitHook(Arc<GpuPermit>);

impl ChildWaitPermit for PermitHook {
    fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
        self.0.release();
        let p = Arc::clone(&self.0);
        Ok(PermitReleaseGuard::new(move || p.acquire()))
    }
}

struct AsyncPermitDispatcher {
    permit: Arc<GpuPermit>,
    hook: Arc<dyn ChildWaitPermit>,
}

impl ChildDispatcher for AsyncPermitDispatcher {
    fn submit(
        &self,
        call_index: u64,
        _op_module: &str,
        _op_export: &str,
        payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        let (pending, completer) = PendingChild::channel(call_index, child_cancel.clone(), || {});
        let permit = Arc::clone(&self.permit);
        std::thread::spawn(move || {
            // Brief yield so parent parks & exercises PermitReleaseGuard + cancel_slot.
            std::thread::sleep(std::time::Duration::from_millis(5));
            if child_cancel.is_cancelled() {
                completer.complete(Err(AuthorError::Cancelled));
                return;
            }
            permit.acquire();
            let img: Image = serde_json::from_str(&payload_json).expect("decode Image");
            permit.release();
            if child_cancel.is_cancelled() {
                completer.complete(Err(AuthorError::Cancelled));
            } else {
                let out = serde_json::to_string(&img).expect("encode Image");
                completer.complete(Ok(out));
            }
        });
        Ok(pending)
    }

    fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        Some(Arc::clone(&self.hook))
    }
}

const ECHO_IMAGE: Operation<Image, Image> = Operation::new("conformance", "echo_image");

fn check_8_async_spawn_permit_and_clean_teardown(
    is_cuda: bool,
) -> Result<serde_json::Value, String> {
    let permit = Arc::new(GpuPermit {
        held: Mutex::new(false),
        cv: Condvar::new(),
        releases: AtomicUsize::new(0),
    });
    let hook: Arc<dyn ChildWaitPermit> = Arc::new(PermitHook(Arc::clone(&permit)));
    let disp: Arc<dyn ChildDispatcher> = Arc::new(AsyncPermitDispatcher {
        permit: Arc::clone(&permit),
        hook: Arc::clone(&hook),
    });

    let mut session = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(
            8,
            OperationId::new("conformance", "spawn"),
            default_budget(64 << 20),
        ),
    );
    let mut host = SessionRequestHost::new(&mut session)
        .with_child_dispatcher(disp)
        .with_wait_permit(hook);
    let img_handles: Vec<Image> = {
        let mut store = host.artifact_store().lock().unwrap();
        [10u8, 20, 30, 40]
            .into_iter()
            .map(|v| store.register_image_rgb8(1, 1, vec![v, v, v]).unwrap())
            .collect()
    };

    // Parent holds permit -> nested child MUST deadlock unless PermitReleaseGuard releases it!
    permit.acquire();
    let (outcomes, parent_ok) = with_request(&mut host, |req| {
        let outcomes = block_on(async {
            let mut jobs = Children::from([
                req.spawn(ECHO_IMAGE, img_handles[0].clone()),
                req.spawn(ECHO_IMAGE, img_handles[1].clone()),
                req.spawn(ECHO_IMAGE, img_handles[2].clone()),
                req.spawn(ECHO_IMAGE, img_handles[3].clone()),
            ]);
            jobs.cancel_slot(1);
            let mut seen = BTreeMap::new();
            while let Some((slot, res)) = jobs.next_completed().await {
                seen.insert(slot, res.is_ok());
            }
            seen
        });
        (outcomes, req.check_cancelled().is_ok())
    });
    let permit_held_after = *permit.held.lock().unwrap();
    let permit_releases = permit.releases.load(Ordering::Relaxed);
    permit.release();
    drop(host);

    if outcomes.get(&0) != Some(&true)
        || outcomes.get(&1) != Some(&false)
        || outcomes.get(&2) != Some(&true)
        || outcomes.get(&3) != Some(&true)
    {
        return Err(format!("unexpected Children slot outcomes: {outcomes:?}"));
    }
    if !parent_ok || !permit_held_after || permit_releases < 2 {
        return Err(format!(
            "permit/cancel invariant failed: parent_ok={parent_ok} held_after={permit_held_after} releases={permit_releases}"
        ));
    }

    // #5369 clean backend teardown & reopen without CUresult 709!
    let mut teardown_rounds = 0usize;
    for round in 1..=2 {
        let (eng, _) = open_engine(!is_cuda, is_cuda)?;
        let mut backend = LiveExecBackend::with_config(
            eng,
            LiveBackendConfig {
                enable_cuda_graphs: true,
                ..Default::default()
            },
        );
        let desc = TensorDesc::contiguous(vec![1, 16], DType::F32);
        let graph = Ops::record(
            &[("x", desc.clone())],
            &MemoryWeightResolver::new(),
            |ops, xs| ops.add(xs[0], xs[0]),
        )
        .map_err(|e| format!("teardown round {round} record: {e}"))?;
        let plan = compile_plan_for(&graph, &backend, &default_budget(64 << 20))
            .map_err(|e| format!("teardown round {round} plan: {e}"))?
            .primary()
            .ok_or("empty teardown plan")?
            .clone();
        let x_bytes = encode_f32_slice(&[1.5_f32; 16], DType::F32).map_err(|e| e.to_string())?;
        let _dev = backend
            .import_tensor(desc, &x_bytes)
            .map_err(|e| format!("teardown round {round} import_tensor: {e}"))?;
        let out = backend
            .execute_plan_with_graph_capture(
                &graph,
                &plan,
                &BTreeMap::from([(graph.inputs[0], x_bytes)]),
            )
            .map_err(|e| format!("teardown round {round} exec: {e}"))?;
        let vals = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32)
            .map_err(|e| e.to_string())?;
        if (vals[0] - 3.0).abs() > 1e-5 {
            return Err(format!("teardown round {round} wrong result {}", vals[0]));
        }
        // Drop the sole owner of `backend` and `engine` here before round 2 opens a fresh Engine!
        drop(backend);
        teardown_rounds += 1;
    }

    Ok(serde_json::json!({
        "children_slot_outcomes": outcomes,
        "parent_unscathed_after_slot_cancel": parent_ok,
        "permit_reacquired_after_wait": permit_held_after,
        "permit_release_count": permit_releases,
        "clean_teardown_reopen_rounds": teardown_rounds,
    }))
}

// ============================================================================
// Check 9: Native INT8 / FP8 / NVFP4 quantized linears (gemm_int8_mma on CUDA)
// ============================================================================

/// Exact regular Hadamard `H4 ⊗ H4 ⊗ H4 ⊗ H4 / 16` matching `quantize_int8_hadamard`
/// (`crates/strassen-kernels/csrc/custom/quantize_activations.cu`): symmetric and orthogonal
/// (`R^T = R`, `R * R^T = I_256`).
fn hadamard256_regular_inplace(v: &mut [f32]) {
    assert!(v.len().is_multiple_of(256));
    for group in v.chunks_exact_mut(256) {
        for stride in [1usize, 4, 16, 64] {
            let span = stride * 4;
            for block in (0..256).step_by(span) {
                for offset in 0..stride {
                    let i0 = block + offset;
                    let i1 = i0 + stride;
                    let i2 = i0 + 2 * stride;
                    let i3 = i0 + 3 * stride;
                    let (a, b, c, d) = (group[i0], group[i1], group[i2], group[i3]);
                    let s = (a + b) + (c + d);
                    group[i0] = s - 2.0 * d;
                    group[i1] = s - 2.0 * c;
                    group[i2] = s - 2.0 * b;
                    group[i3] = s - 2.0 * a;
                }
            }
        }
        for x in group.iter_mut() {
            *x *= 0.0625;
        }
    }
}

fn check_9_native_int8_fp8_nvfp4_linears(
    engine: &Arc<Engine>,
    is_cuda: bool,
) -> Result<serde_json::Value, String> {
    let (m, n, k) = (16usize, 256usize, 256usize);

    // 1. Verify all 3 native quantized linear lanes plan & bind on sm_120 (before Ready).
    let mut bound_kernels = Vec::new();
    for (enc, expected_kernel) in [
        (WeightEncoding::Int8, "gemm_int8_mma"),
        (WeightEncoding::Fp8, "gemm_fp8_tma"),
        (WeightEncoding::NvFp4, "gemm_nvfp4"),
    ] {
        let mut r = MemoryWeightResolver::new();
        r.insert_shaped("model", "proj.weight", vec![n, k], enc)
            .map_err(|e| e.to_string())?;
        let g = Ops::record(
            &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
            &r,
            |ops, xs| ops.linear("proj", xs[0], n),
        )
        .map_err(|e| e.to_string())?;
        let plan = compile_plan_ladder_prepared(
            &g,
            ExecTarget::Sm120,
            &default_budget(256 << 20),
            |_, _| Ok(1 << 20),
        )
        .map_err(|e| format!("{enc} plan failed: {e}"))?
        .primary()
        .ok_or_else(|| format!("{enc} empty plan ladder"))?
        .clone();
        let chosen = plan
            .schedule
            .iter()
            .find_map(|op| match op {
                ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.as_str()),
                _ => None,
            })
            .ok_or_else(|| format!("{enc} missing compute node"))?;
        if chosen != expected_kernel {
            return Err(format!(
                "{enc} planned {chosen}, expected {expected_kernel}"
            ));
        }
        bind_cuda_plan(&g, &plan).map_err(|e| format!("{enc} bind failed: {e}"))?;
        bound_kernels.push(chosen.to_owned());
    }

    if !is_cuda {
        return Ok(serde_json::json!({
            "cuda_executed": false,
            "bound_kernels": bound_kernels,
        }));
    }

    // 2. Construct packed INT8 ConvRot weight [n=256, k=256] matching `WeightEncoding::quant_layout`.
    let w_logical = det_f32(n * k, 901, 0.25);
    let mut w_q = vec![0i8; n * k];
    let mut w_scale = vec![0.0_f32; n];
    for row in 0..n {
        let mut w_rot = w_logical[row * k..(row + 1) * k].to_vec();
        hadamard256_regular_inplace(&mut w_rot);
        let amax = w_rot.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = (amax / 127.0).max(1e-12);
        w_scale[row] = scale;
        let inv = 1.0_f32 / scale;
        for col in 0..k {
            w_q[row * k + col] = (w_rot[col] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }

    let layout = WeightEncoding::Int8
        .quant_layout(&[n, k])
        .ok_or("missing Int8 quant_layout")?;
    let w_off = layout.offset("weight").ok_or("missing weight part")? as usize;
    let s_off = layout.offset("scale").ok_or("missing scale part")? as usize;
    let mut packed = vec![0u8; layout.bytes as usize];
    for (i, &q) in w_q.iter().enumerate() {
        packed[w_off + i] = q as u8;
    }
    for (i, &s) in w_scale.iter().enumerate() {
        packed[s_off + i * 4..s_off + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
    }

    // Serve packed INT8 weight natively via CheckpointWeightStore (zero CPU dequantization).
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_bytes("model", "proj.weight", [n, k], WeightEncoding::Int8, packed)
        .map_err(|e| e.to_string())?;

    let graph = Ops::record(
        &[("x", TensorDesc::contiguous(vec![m, k], DType::Bf16))],
        store.as_ref(),
        |ops, xs| ops.linear("proj", xs[0], n),
    )
    .map_err(|e| e.to_string())?;

    let mut backend = LiveExecBackend::with_config_cuda(
        Arc::clone(engine),
        LiveBackendConfig {
            enable_cuda_graphs: true,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())?;
    backend.bind_weight_source(store);

    let plan = compile_plan_for(&graph, &backend, &default_budget(256 << 20))
        .map_err(|e| e.to_string())?
        .primary()
        .ok_or("empty INT8 plan ladder")?
        .clone();
    let chosen_kernel = plan
        .schedule
        .iter()
        .find_map(|op| match op {
            ScheduleOp::ComputeNode { kernel_id, .. } => Some(kernel_id.as_str()),
            _ => None,
        })
        .ok_or("missing INT8 compute node")?;
    if chosen_kernel != "gemm_int8_mma" {
        return Err(format!(
            "expected gemm_int8_mma on CUDA, planned {chosen_kernel}"
        ));
    }

    let x_bf16 = bf16_roundtrip(&det_f32(m * k, 902, 0.5));
    let x_bytes = encode_f32_slice(&x_bf16, DType::Bf16).map_err(|e| e.to_string())?;
    let inputs = BTreeMap::from([(graph.inputs[0], x_bytes)]);

    let out1 = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    let out2 = backend
        .execute_plan_with_graph_capture(&graph, &plan, &inputs)
        .map_err(|e| e.to_string())?;
    if out1.allocations_during_run != 0 || out2.allocations_during_run != 0 {
        return Err(format!(
            "INT8 linear performed unplanned allocations after Ready: run1={}, run2={}",
            out1.allocations_during_run, out2.allocations_during_run
        ));
    }

    let got1 = decode_f32_slice(&out1.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let got2 = decode_f32_slice(&out2.outputs[&graph.outputs[0]], DType::Bf16)
        .map_err(|e| e.to_string())?;
    let replay_diff = max_abs_diff_f32(&got1, &got2);
    if replay_diff != 0.0 {
        return Err(format!(
            "INT8 linear capture vs replay mismatch: {replay_diff}"
        ));
    }

    // 3. Analytical INT8 ConvRot reference (exact quantized activation + i32 dot + row scales)
    //    and logical FP32 `x @ W^T` reference (verifying Hadamard cancellation R * R^T = I).
    let mut ref_int8 = vec![0.0_f32; m * n];
    let mut ref_logical = vec![0.0_f32; m * n];
    for row in 0..m {
        let mut x_rot = x_bf16[row * k..(row + 1) * k].to_vec();
        hadamard256_regular_inplace(&mut x_rot);
        let amax = x_rot.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let x_scale = (amax / 127.0).max(1e-12);
        let inv = 1.0_f32 / x_scale;
        let x_q: Vec<i8> = x_rot
            .iter()
            .map(|&v| (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8)
            .collect();
        for col in 0..n {
            let mut acc_i32 = 0i32;
            let mut acc_f64 = 0.0_f64;
            for t in 0..k {
                acc_i32 += i32::from(x_q[t]) * i32::from(w_q[col * k + t]);
                acc_f64 += f64::from(x_bf16[row * k + t]) * f64::from(w_logical[col * k + t]);
            }
            ref_int8[row * n + col] = (acc_i32 as f32) * x_scale * w_scale[col];
            ref_logical[row * n + col] = acc_f64 as f32;
        }
    }

    let max_diff_int8 = max_abs_diff_f32(&got1, &ref_int8);
    let max_diff_logical = max_abs_diff_f32(&got1, &ref_logical);
    if max_diff_int8 > 0.05 || max_diff_logical > 0.25 {
        return Err(format!(
            "INT8 ConvRot GEMM numerical mismatch: vs_analytical_int8={max_diff_int8}, vs_logical_fp32={max_diff_logical}"
        ));
    }

    Ok(serde_json::json!({
        "cuda_executed": true,
        "kernel_id": chosen_kernel,
        "bound_kernels": bound_kernels,
        "allocations_since_ready_run1": out1.allocations_during_run,
        "allocations_since_ready_run2": out2.allocations_during_run,
        "max_abs_diff_vs_analytical_int8": max_diff_int8,
        "max_abs_diff_vs_logical_fp32": max_diff_logical,
        "max_abs_diff_capture_vs_replay": replay_diff,
    }))
}

fn run_check(
    name: &'static str,
    f: impl FnOnce() -> Result<serde_json::Value, String>,
) -> CheckReport {
    match f() {
        Ok(detail) => CheckReport {
            name,
            passed: true,
            detail,
            error: None,
        },
        Err(err) => CheckReport {
            name,
            passed: false,
            detail: serde_json::json!({}),
            error: Some(err),
        },
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let force_cpu = args.iter().any(|a| a == "--cpu");
    let require_cuda = args.iter().any(|a| a == "--require-cuda");

    let (engine, is_cuda) = match open_engine(force_cpu, require_cuda) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("conformance init error: {err}");
            std::process::exit(2);
        }
    };

    let mut checks = vec![
        run_check("1_eager_vs_graph_capture_replay", || {
            check_1_eager_vs_graph_capture_replay(&engine, is_cuda)
        }),
        run_check("2_compound_f32_modulate_and_gate_residual", || {
            check_2_compound_f32_modulate_and_gate_residual(&engine)
        }),
        run_check("3_gqa_single_head_sdpa_and_bf16_conv2d", || {
            check_3_gqa_single_head_sdpa_and_bf16_conv2d(&engine)
        }),
        run_check("4_resident_request_loop_spill_and_state", || {
            check_4_resident_request_loop_spill_and_state(&engine)
        }),
        run_check("5_plan_scoped_residency", || {
            check_5_plan_scoped_residency(&engine, is_cuda)
        }),
        run_check("6_streaming_cuda_graphlets", || {
            check_6_streaming_cuda_graphlets(&engine, is_cuda)
        }),
        run_check("7_pinned_dma_throughput", || {
            check_7_pinned_dma_throughput(&engine, is_cuda)
        }),
        run_check("9_native_int8_fp8_nvfp4_linears", || {
            check_9_native_int8_fp8_nvfp4_linears(&engine, is_cuda)
        }),
    ];
    // Release the primary Engine before Check 8 so #5369 teardown drops the sole Arc<Engine>.
    drop(engine);
    checks.push(run_check("8_async_spawn_permit_and_clean_teardown", || {
        check_8_async_spawn_permit_and_clean_teardown(is_cuda)
    }));

    let all_passed = checks.iter().all(|c| c.passed);
    let report = ConformanceReport {
        mode: if is_cuda { "cuda" } else { "cpu_smoke" },
        cuda_feature_enabled: cfg!(feature = "cuda"),
        all_passed,
        checks,
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("serialize report")
    );
    if !all_passed {
        std::process::exit(1);
    }
}
