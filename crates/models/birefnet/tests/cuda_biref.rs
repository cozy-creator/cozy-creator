//! Cold + warm live-CUDA vs CPU numerical parity test for full-graph `birefnet_alpha_forward`.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::sync::Arc;

use birefnet::{
    BiRefNetConfig, RgbImage, birefnet_alpha_forward, populate_synthetic_birefnet_weights,
    preprocess_rgb_imagenet,
};
use strassen::SmArch;
use strassen::author::{CheckpointWeightStore, WeightSlot, encode_f32_slice};
use strassen::engine::{Engine, EngineConfig};
use strassen::exec::TensorDesc;
use strassen::prelude::{DType, HostTensor, Layout};
use strassen_model::{HostAuthorSession, LocalRunHarness};

#[test]
#[ignore = "requires a live CUDA GPU and matching Strassen kernel sidecar"]
fn cuda_biref_cold_warm_parity_and_zero_warm_upload() {
    let cfg = BiRefNetConfig::tiny_test();
    let (width, height) = (24usize, 18usize);
    let mut rgb_bytes = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            rgb_bytes.push(((x * 11 + y * 5) % 256) as u8);
            rgb_bytes.push(((x * 3 + y * 13) % 256) as u8);
            rgb_bytes.push(((x * 7 + y * 7) % 256) as u8);
        }
    }
    let img = RgbImage::new(width, height, rgb_bytes).expect("construct RGB test image");
    let nchw = preprocess_rgb_imagenet(&img, cfg.input_size, cfg.imagenet_mean, cfg.imagenet_std)
        .expect("preprocess ImageNet RGB");
    let nchw_bf16 = encode_f32_slice(&nchw, DType::Bf16).expect("encode BF16 input");

    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_birefnet_weights(&store, WeightSlot::DEFAULT, &cfg, 42)
        .expect("populate synthetic BiRefNet weights");

    let run_alpha =
        |engine: &Arc<Engine>, host: &mut HostAuthorSession, bytes: &[u8]| -> Vec<f32> {
            let mut harness = LocalRunHarness::new().with_engine(Arc::clone(engine));
            let mut ctx = harness.ctx().expect("build LocalRunHarness ctx");
            let cfg_run = cfg.clone();
            let input_bytes = bytes.to_vec();
            host.run_request(&mut ctx, 1, move |req| {
                Box::pin(async move {
                    let ht = HostTensor::from_raw(
                        TensorDesc::new(
                            vec![1, 3, cfg_run.input_size, cfg_run.input_size],
                            DType::Bf16,
                            Layout::Nchw,
                        ),
                        input_bytes,
                    )?;
                    let x = req.import(ht).await?;
                    let y = req
                        .compute(&x, |ops, v| birefnet_alpha_forward(ops, v, &cfg_run, false))
                        .await?;
                    req.readback(&y).await
                })
            })
            .expect("run birefnet_alpha_forward")
            .to_f32()
            .expect("decode f32 alpha output")
        };

    // CPU reference pass on identical synthetic weights and input.
    let cpu_engine = Engine::cpu(SmArch::Sm120);
    let mut cpu_host = HostAuthorSession::open_for_cpu_test(
        Arc::clone(&cpu_engine),
        None,
        Arc::clone(&store),
    )
    .expect("open CPU HostAuthorSession");
    let alpha_cpu = run_alpha(&cpu_engine, &mut cpu_host, &nchw_bf16);
    assert_eq!(alpha_cpu.len(), cfg.input_size * cfg.input_size);
    assert!(alpha_cpu.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    // Live CUDA pass 1 (cold): uploads pinned weights once and matches CPU reference within BF16
    // numerical parity bounds.
    let cuda_engine = Engine::cuda(EngineConfig::default())
        .expect("open live CUDA Engine (requires GPU + kernel sidecar)");
    let mut cuda_host =
        HostAuthorSession::open_for_engine(Arc::clone(&cuda_engine), None, Arc::clone(&store))
            .expect("open CUDA HostAuthorSession");

    let alpha_cold = run_alpha(&cuda_engine, &mut cuda_host, &nchw_bf16);
    assert_eq!(alpha_cold.len(), alpha_cpu.len());
    assert!(
        alpha_cold
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "cold CUDA BiRefNet alpha must be finite in [0, 1]"
    );
    let cold_stats = cuda_host.backend_stats();
    assert!(
        cold_stats.pinned_bytes_uploaded_total > 0,
        "cold CUDA pass must upload pinned weights"
    );
    assert!(
        !cuda_host.executed_kernels().is_empty(),
        "cold CUDA pass must execute live CUDA kernels"
    );

    let (max_diff, sum_diff) = alpha_cold.iter().zip(&alpha_cpu).fold(
        (0.0_f32, 0.0_f64),
        |(max_d, sum_d), (&c, &r)| {
            let d = (c - r).abs();
            (max_d.max(d), sum_d + f64::from(d))
        },
    );
    let mean_diff = (sum_diff / alpha_cpu.len() as f64) as f32;
    assert!(
        max_diff <= 0.05 && mean_diff <= 0.01,
        "cold CUDA vs CPU BiRefNet alpha parity exceeded BF16 tolerance: max_diff={max_diff}, mean_diff={mean_diff}"
    );

    // Live CUDA pass 2 (warm): 0 B pinned upload, deterministic repeated execution, and 0 runtime
    // allocations (`Ready -> Running` enforced via `StreamAllocWitness`).
    let (alpha_warm, alpha_warm_repeat) = {
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&cuda_engine));
        let mut ctx = harness.ctx().expect("build warm LocalRunHarness ctx");
        let cfg_run = cfg.clone();
        let input_bytes = nchw_bf16.clone();
        cuda_host
            .run_request(&mut ctx, 1, move |req| {
                Box::pin(async move {
                    let ht = HostTensor::from_raw(
                        TensorDesc::new(
                            vec![1, 3, cfg_run.input_size, cfg_run.input_size],
                            DType::Bf16,
                            Layout::Nchw,
                        ),
                        input_bytes,
                    )?;
                    let x = req.import(ht).await?;
                    let y1 = req
                        .compute(&x, |ops, v| birefnet_alpha_forward(ops, v, &cfg_run, false))
                        .await?;
                    let y2 = req
                        .compute(&x, |ops, v| birefnet_alpha_forward(ops, v, &cfg_run, false))
                        .await?;
                    let rb1 = req.readback(&y1).await?;
                    let rb2 = req.readback(&y2).await?;
                    Ok((rb1.to_f32()?, rb2.to_f32()?))
                })
            })
            .expect("warm CUDA BiRefNet request")
    };
    let warm_stats = cuda_host.backend_stats();
    assert_eq!(
        warm_stats.pinned_bytes_uploaded_last_run, 0,
        "warm CUDA BiRefNet pass must upload 0 B of pinned weights"
    );
    assert_eq!(
        warm_stats.pinned_bytes_uploaded_total, cold_stats.pinned_bytes_uploaded_total,
        "warm CUDA BiRefNet pass must not re-upload pinned weights"
    );
    assert!(
        warm_stats.warm_prepare_hits >= 1,
        "expected warm_prepare_hits >= 1, got {}",
        warm_stats.warm_prepare_hits
    );
    let warm_vs_cold_max = alpha_warm
        .iter()
        .zip(&alpha_cold)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let repeat_vs_warm_max = alpha_warm_repeat
        .iter()
        .zip(&alpha_warm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        warm_vs_cold_max <= 1e-4 && repeat_vs_warm_max <= 1e-4,
        "warm CUDA BiRefNet outputs diverged: warm_vs_cold={warm_vs_cold_max}, repeat_vs_warm={repeat_vs_warm_max}"
    );
}
