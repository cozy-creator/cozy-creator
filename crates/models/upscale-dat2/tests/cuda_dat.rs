//! Opt-in live CUDA-vs-CPU parity & warm zero-movement integration test for `upscale-dat2`
//! (`cr-479`, `#5381`).
//!
//! Run on a live CUDA GPU host with:
//! `cargo test --locked -p upscale-dat2 --features cuda --test cuda_dat -- --ignored --nocapture`

#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::author::{CheckpointWeightStore, WeightSlot};
use strassen::engine::{Engine, EngineConfig};
use strassen::prelude::{HostTensor, Layout};
use strassen::SmArch;
use strassen_model::{HostAuthorSession, LocalRunHarness};
use upscale_dat2::{
    Dat2Config, dat2_forward, dat2_tile_plan, populate_synthetic_dat2_weights,
};

fn run_single_and_tiled(
    engine: Arc<Engine>,
    host: &mut HostAuthorSession,
    cfg: &Dat2Config,
    x_vals: &[f32],
    h: usize,
    w: usize,
    tile: usize,
    overlap: usize,
) -> (Vec<f32>, Vec<f32>) {
    let plan = dat2_tile_plan(h, w, tile, overlap, cfg.scale).expect("build DAT2 tile plan");
    let mut harness = LocalRunHarness::new().with_engine(engine);
    let mut ctx = harness.ctx().expect("harness ctx");
    host.run_request(&mut ctx, 1, |req| {
        let cfg_c = cfg.clone();
        let plan_c = plan.clone();
        let x_c = x_vals.to_vec();
        Box::pin(async move {
            let ht = HostTensor::from_f32(&x_c, vec![1, 3, h, w])?.with_layout(Layout::Nchw);
            let x_dev = req.import(ht).await?;
            let y_single = req
                .compute(&x_dev, |ops, v| dat2_forward(ops, v, &cfg_c, true))
                .await?;
            let y_tiled = req
                .tile_map(&x_dev, &plan_c, |ops, tv| dat2_forward(ops, tv, &cfg_c, true))
                .await?;
            let s_out = req.readback(&y_single).await?.to_f32()?;
            let t_out = req.readback(&y_tiled).await?.to_f32()?;
            Ok((s_out, t_out))
        })
    })
    .expect("execute DAT2 single + tiled forward")
}

#[test]
#[ignore = "requires a live CUDA GPU and matching Strassen kernel sidecar"]
fn cuda_vs_cpu_cold_and_warm_single_and_multitile_dat2_parity() {
    let cfg = Dat2Config::tiny_test();
    let (h, w) = (24usize, 20usize);
    let x_vals: Vec<f32> = (0..(3 * h * w))
        .map(|i| ((i as f32) * 0.037).sin() * 0.4 + 0.5)
        .collect();

    // 1. CPU reference (`Engine::cpu`)
    let cpu_engine = Engine::cpu(SmArch::Sm120);
    let cpu_store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_dat2_weights(&cpu_store, WeightSlot::DEFAULT, &cfg, 42)
        .expect("populate CPU DAT2 weights");
    let mut cpu_host =
        HostAuthorSession::open_for_cpu_test(Arc::clone(&cpu_engine), None, cpu_store)
            .expect("open CPU HostAuthorSession");
    let (cpu_single, cpu_tiled) =
        run_single_and_tiled(cpu_engine, &mut cpu_host, &cfg, &x_vals, h, w, 16, 4);

    // 2. Live CUDA cold + warm pass (`Engine::cuda`)
    let cuda_engine =
        Engine::cuda(EngineConfig::default()).expect("open live CUDA engine");
    let cuda_store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_dat2_weights(&cuda_store, WeightSlot::DEFAULT, &cfg, 42)
        .expect("populate CUDA DAT2 weights");
    let mut cuda_host =
        HostAuthorSession::open_for_engine(Arc::clone(&cuda_engine), None, cuda_store)
            .expect("open CUDA HostAuthorSession");

    // Cold pass (single-tile + multi-tile `req.tile_map` with Accum::F64 & edge=overlap*scale)
    let (cuda_single_cold, cuda_tiled_cold) = run_single_and_tiled(
        Arc::clone(&cuda_engine),
        &mut cuda_host,
        &cfg,
        &x_vals,
        h,
        w,
        16,
        4,
    );
    let stats_after_cold = cuda_host.backend_stats();
    assert!(
        stats_after_cold.pinned_bytes_uploaded_total > 0,
        "cold CUDA pass must upload pinned DAT2 weights"
    );

    // Warm pass: must match cold pass, upload 0 B pinned weights, reuse prepared plan/arena, and
    // perform no arena/weight reallocations beyond transient request-scoped I/O tensors.
    let (cuda_single_warm, cuda_tiled_warm) = run_single_and_tiled(
        Arc::clone(&cuda_engine),
        &mut cuda_host,
        &cfg,
        &x_vals,
        h,
        w,
        16,
        4,
    );
    let stats_after_warm = cuda_host.backend_stats();
    assert_eq!(
        stats_after_warm.pinned_bytes_uploaded_last_run, 0,
        "warm CUDA DAT2 pass must upload 0 B pinned weights"
    );
    assert_eq!(
        stats_after_warm.pinned_bytes_uploaded_total,
        stats_after_cold.pinned_bytes_uploaded_total,
        "cumulative pinned upload must not grow on warm pass"
    );
    assert!(
        stats_after_warm.warm_prepare_hits > stats_after_cold.warm_prepare_hits,
        "warm CUDA DAT2 pass must reuse prepared plan/arena (cold={}, warm={})",
        stats_after_cold.warm_prepare_hits,
        stats_after_warm.warm_prepare_hits
    );
    // Transient request-scoped I/O buffers (1 input + 1 single output + N tile outputs + 1 tiled
    // output) account for at most `plan.tiles.len() + 3` allocations; any arena resize or weight
    // reallocation would exceed this bound.
    let tile_count = dat2_tile_plan(h, w, 16, 4, cfg.scale)
        .expect("build tile plan")
        .tiles
        .len();
    let max_io_allocs = (tile_count + 3) as u64;
    let warm_alloc_delta = stats_after_warm
        .total_device_allocations
        .saturating_sub(stats_after_cold.total_device_allocations);
    assert!(
        warm_alloc_delta <= max_io_allocs,
        "warm CUDA DAT2 pass performed unexpected non-I/O device allocations: delta={warm_alloc_delta} > max_io_allocs={max_io_allocs} (cold={}, warm={})",
        stats_after_cold.total_device_allocations,
        stats_after_warm.total_device_allocations
    );

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    let diff_single = max_diff(&cpu_single, &cuda_single_cold);
    let diff_tiled = max_diff(&cpu_tiled, &cuda_tiled_cold);
    let diff_warm_single = max_diff(&cuda_single_cold, &cuda_single_warm);
    let diff_warm_tiled = max_diff(&cuda_tiled_cold, &cuda_tiled_warm);

    assert!(
        diff_single < 1e-3,
        "single-tile CUDA-vs-CPU max_abs_diff={diff_single} exceeded 1e-3"
    );
    assert!(
        diff_tiled < 1e-3,
        "multi-tile CUDA-vs-CPU max_abs_diff={diff_tiled} exceeded 1e-3"
    );
    assert!(
        diff_warm_single < 1e-5,
        "warm single-tile CUDA drift max_abs_diff={diff_warm_single}"
    );
    assert!(
        diff_warm_tiled < 1e-5,
        "warm multi-tile CUDA drift max_abs_diff={diff_warm_tiled}"
    );
}
