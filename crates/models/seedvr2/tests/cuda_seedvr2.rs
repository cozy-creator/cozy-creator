//! Opt-in live CUDA-vs-CPU parity and real `bytedance-seed/seedvr2-7b@0.1.1` qualification tests.
//!
//! Run on a live CUDA GPU host with:
//! `cargo test --locked --release -p seedvr2 --features cuda --test cuda_seedvr2 -- --ignored --nocapture`

#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
use seedvr2::color::ColorCorrection;
use seedvr2::config::SeedVr2Config;
use seedvr2::dit::dit_precompute_static;
use seedvr2::entrypoints::{package, populate_synthetic_seedvr2_weights};
use seedvr2::pipeline::{RestoreOptions, RgbFrame, restore_window};
use serde::Deserialize;
use strassen::SmArch;
use strassen::author::{CheckpointWeightStore, OperationRegistry};
use strassen::engine::{Engine, EngineConfig};
use strassen::prelude::{DType, DenseAttention};
use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta, WeightSlots};

fn run_tiny_seedvr2(
    engine: Arc<Engine>,
    host: &mut HostAuthorSession,
    cfg: &SeedVr2Config,
    frames: &[RgbFrame],
) -> Vec<RgbFrame> {
    let mut harness = LocalRunHarness::new().with_engine(engine);
    let mut env = harness.env();
    let cfg_c = cfg.clone();
    let frames_c = frames.to_vec();
    host.run_request(&mut env, 1, move |req| {
        Box::pin(async move {
            let st = dit_precompute_static(req, &cfg_c.dit, DType::Bf16).await?;
            restore_window(
                req,
                &cfg_c,
                &st,
                &frames_c,
                16,
                16,
                RestoreOptions {
                    seed: 42,
                    color_correction: ColorCorrection::Adain,
                    input_noise_scale: 0.0,
                    latent_noise_scale: 0.0,
                },
                DType::Bf16,
            )
            .await
        })
    })
    .expect("execute tiny SeedVR2 restore_window")
}

#[test]
#[ignore = "requires a live CUDA GPU and matching Strassen kernel sidecar"]
fn cuda_vs_cpu_cold_and_warm_seedvr2_parity() {
    let cfg = SeedVr2Config::tiny_test();
    // 5 frames exercises multi-frame 3D causal convs + shifted/unshifted NaSwinAttention + RoPE.
    let frames: Vec<RgbFrame> = (0..5usize)
        .map(|f| {
            RgbFrame::new(
                16,
                16,
                (0..(16 * 16 * 3))
                    .map(|i| ((i * 17 + f * 37) % 256) as u8)
                    .collect(),
            )
            .unwrap()
        })
        .collect();

    let cpu_engine = Engine::cpu(SmArch::Sm120);
    let cpu_store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_seedvr2_weights(&cpu_store, &cfg, 42).unwrap();
    let mut cpu_host =
        HostAuthorSession::open_for_cpu_test(Arc::clone(&cpu_engine), None, cpu_store).unwrap();
    let cpu_out = run_tiny_seedvr2(cpu_engine, &mut cpu_host, &cfg, &frames);

    let cuda_engine = Engine::cuda(EngineConfig::default()).expect("open live CUDA engine");
    let cuda_store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_seedvr2_weights(&cuda_store, &cfg, 42).unwrap();
    let mut cuda_host =
        HostAuthorSession::open_for_engine(Arc::clone(&cuda_engine), None, cuda_store).unwrap();

    let cuda_cold = run_tiny_seedvr2(Arc::clone(&cuda_engine), &mut cuda_host, &cfg, &frames);
    let stats_cold = cuda_host.backend_stats();
    let cuda_warm = run_tiny_seedvr2(Arc::clone(&cuda_engine), &mut cuda_host, &cfg, &frames);
    let stats_warm = cuda_host.backend_stats();

    let max_u8_diff = |a: &[RgbFrame], b: &[RgbFrame]| -> u8 {
        a.iter()
            .zip(b.iter())
            .flat_map(|(fa, fb)| fa.rgb.iter().zip(fb.rgb.iter()).map(|(&x, &y)| x.abs_diff(y)))
            .max()
            .unwrap_or(0)
    };
    let d_cpu_cuda = max_u8_diff(&cpu_out, &cuda_cold);
    let d_cold_warm = max_u8_diff(&cuda_cold, &cuda_warm);
    eprintln!(
        "SeedVR2 CUDA vs CPU parity: max_u8_diff={d_cpu_cuda}, warm_u8_diff={d_cold_warm}, \
         cold_pinned={} B, warm_pinned={} B, warm_hits={} -> {}",
        stats_cold.pinned_bytes_uploaded_total,
        stats_warm.pinned_bytes_uploaded_last_run,
        stats_cold.warm_prepare_hits,
        stats_warm.warm_prepare_hits,
    );
    assert!(d_cpu_cuda <= 4, "CUDA vs CPU pixel diff too large: {d_cpu_cuda}");
    assert_eq!(d_cold_warm, 0, "warm drift: {d_cold_warm}");
    assert_eq!(stats_warm.pinned_bytes_uploaded_last_run, 0);
}

#[derive(Debug, Deserialize)]
struct QualConfig {
    store_root: String,
    checkpoint_sha: String,
    entrypoint: String, // "upscale" or "upscale_image"
    input_path: String,
    output_path: String,
    resolution: String,
    seed: u64,
    color_correction: String,
    vram_cap_gib: Option<f64>,
    #[serde(default)]
    batch_size: Option<i64>,
    #[serde(default)]
    run_warm: bool,
}

#[test]
#[ignore = "requires a live CUDA GPU and /tmp/seedvr2_qual.json"]
fn cuda_real_checkpoint_seedvr2_qual() {
    let raw = std::fs::read_to_string("/tmp/seedvr2_qual.json")
        .expect("read /tmp/seedvr2_qual.json");
    let qcfg: QualConfig = serde_json::from_str(&raw).expect("parse /tmp/seedvr2_qual.json");

    let ro = tensorfs::store::ReadOnlyStore::open(&qcfg.store_root).expect("open ReadOnlyStore");
    let ckpt = Arc::new(
        ro.checkpoint_by_digest(&qcfg.checkpoint_sha)
            .expect("open SeedVR2 checkpoint by digest"),
    );

    let vram_budget_bytes = qcfg
        .vram_cap_gib
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);
    let engine = Engine::cuda(
        EngineConfig::default().with_optional_vram_budget_bytes(vram_budget_bytes),
    )
    .expect("open live CUDA engine");

    let pkg = package();
    let mut registry = OperationRegistry::new();
    for entry in &pkg.entrypoints {
        registry.register(entry).expect("register entrypoint");
    }

    let mut weights = WeightSlots::new();
    weights.insert_checkpoint("model", Arc::clone(&ckpt), Some("dit".into()));

    let is_image = qcfg.entrypoint == "upscale_image";
    let staged = StagedInputs::new().with(ResolvedStagedMedia::from_path(
        "media0",
        if is_image { MediaKind::Image } else { MediaKind::Video },
        PathBuf::from(&qcfg.input_path),
    ));
    let payload = if is_image {
        serde_json::json!({
            "image": "media0",
            "resolution": qcfg.resolution,
            "seed": qcfg.seed,
            "color_correction": qcfg.color_correction,
        })
    } else {
        let mut obj = serde_json::json!({
            "video": "media0",
            "resolution": qcfg.resolution,
            "seed": qcfg.seed,
            "color_correction": qcfg.color_correction,
        });
        if let Some(bs) = qcfg.batch_size {
            obj["batch_size"] = serde_json::json!(bs);
        }
        obj
    };
    let meta = PrepareMeta::default();
    let hints = pkg
        .prepare_invocation(&qcfg.entrypoint, payload.clone(), &meta, Some(&staged))
        .expect("prepare_invocation");
    let mount_plan = pkg
        .build_mount_plan(&weights, &hints)
        .expect("build_mount_plan")
        .expect("SeedVR2 mount plan");

    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    let mut host = HostAuthorSession::open_for_engine(Arc::clone(&engine), None, store)
        .expect("open HostAuthorSession");
    let t_mount = Instant::now();
    host.mount_plan(&weights, &mount_plan).expect("mount_plan");
    let mount_s = t_mount.elapsed().as_secs_f64();

    let run_once = |host: &mut HostAuthorSession, label: &str| {
        let hints_run = pkg
            .prepare_invocation(&qcfg.entrypoint, payload.clone(), &meta, Some(&staged))
            .expect("prepare_invocation");
        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone());
        let mut env = harness.env();
        let t0 = Instant::now();
        let outcome = host
            .run_entrypoint(
                &mut env,
                &registry,
                "_/seedvr2",
                &qcfg.entrypoint,
                None,
                &hints_run,
                DenseAttention::default(),
            )
            .expect("run_entrypoint");
        let elapsed_s = t0.elapsed().as_secs_f64();
        let peak_vram = outcome.peak_vram_bytes;
        let stats = host.backend_stats();
        if is_image {
            let imgs = outcome.emitted_images;
            assert_eq!(imgs.len(), 1, "expected 1 emitted image");
            let im = &imgs[0];
            std::fs::write(&qcfg.output_path, &im.bytes).expect("write output image");
            eprintln!(
                "SEEDVR2_QUAL[{label}/image]: mount={mount_s:.2}s run={elapsed_s:.2}s \
                 out={}x{} bytes={} peak_vram={:.2} MiB pinned_last={} B warm_hits={}",
                im.artifact.width,
                im.artifact.height,
                im.bytes.len(),
                peak_vram as f64 / (1024.0 * 1024.0),
                stats.pinned_bytes_uploaded_last_run,
                stats.warm_prepare_hits,
            );
        } else {
            let vids = outcome.emitted_videos;
            assert_eq!(vids.len(), 1, "expected 1 emitted video");
            let v = &vids[0];
            std::fs::write(&qcfg.output_path, &v.bytes).expect("write output mp4");
            eprintln!(
                "SEEDVR2_QUAL[{label}/video]: mount={mount_s:.2}s run={elapsed_s:.2}s \
                 out={}x{} frames={} fps={:.2} audio={} bytes={} peak_vram={:.2} MiB \
                 pinned_last={} B warm_hits={} extra={:?}",
                v.artifact.width,
                v.artifact.height,
                v.artifact.frame_count,
                v.artifact.fps,
                v.artifact.has_audio,
                v.bytes.len(),
                peak_vram as f64 / (1024.0 * 1024.0),
                stats.pinned_bytes_uploaded_last_run,
                stats.warm_prepare_hits,
                outcome.meta.extra_doc_fields,
            );
        }
    };

    run_once(&mut host, "cold");
    if qcfg.run_warm {
        run_once(&mut host, "warm");
    }
}
