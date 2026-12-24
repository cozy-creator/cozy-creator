//! Opt-in live CUDA-vs-CPU parity, warm zero-movement, and real-checkpoint qualification tests
//! for `relayvsr`.
//!
//! Run on a live CUDA GPU host with:
//! `cargo test --locked -p relayvsr --features cuda --test cuda_relayvsr -- --ignored --nocapture`

#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
use relayvsr::config::RelayVsrConfig;
use relayvsr::entrypoints::{package, populate_synthetic_relayvsr_weights};
use relayvsr::flash_vsr::{
    FlashDecodeOutputMode, FlashHistory, FlashRopeCache, flash_condition_forward,
    flash_decode_forward,
};
use relayvsr::pipeline::{
    DeterministicNoiseRng, RgbFrame, frame_rgb8_to_padded_host_tensor,
};
use relayvsr::wan_vsr::{
    WanKvRing, WanKvRingStorageMode, wan_keyframe_forward, wan_precompute_static_prompt,
};
use serde::Deserialize;
use strassen::SmArch;
use strassen::author::CheckpointWeightStore;
use strassen::engine::{Engine, EngineConfig};
use strassen::prelude::{DType, DenseAttention, HostTensor, Layout};
use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta, WeightSlots};

fn run_tiny_relayvsr(
    engine: Arc<Engine>,
    host: &mut HostAuthorSession,
    cfg: &RelayVsrConfig,
    frames: &[RgbFrame],
    mode: WanKvRingStorageMode,
) -> (Vec<f32>, Vec<f32>) {
    let mut harness = LocalRunHarness::new().with_engine(engine);
    let mut ctx = harness.ctx().expect("harness ctx");
    let cfg_c = cfg.clone();
    let frames_c = frames.to_vec();
    let h = frames[0].height;
    let w = frames[0].width;
    host.run_request(&mut ctx, 1, move |req| {
        Box::pin(async move {
            let static_state =
                wan_precompute_static_prompt(req, &cfg_c.wan, 1, DType::Bf16).await?;
            let mut ring = WanKvRing::new(cfg_c.wan.ring_keyframes, mode)?;
            let mut flash_rope = FlashRopeCache::new();
            let mut rng = DeterministicNoiseRng::new(42);
            let mut conds = Vec::new();
            let mut last_lat = Vec::new();
            for f in &frames_c {
                let padded = req
                    .import(frame_rgb8_to_padded_host_tensor(f, DType::Bf16)?)
                    .await?;
                let up4x = req
                    .compute(&padded, |ops, v| {
                        ops.interpolate_2d_bilinear(v, h * 4, w * 4, false)
                    })
                    .await?;
                let noise_vals =
                    rng.next_gaussian_vec(cfg_c.wan.in_channels * (h / 4) * (w / 4));
                let noise = req
                    .import(
                        HostTensor::from_f32_as(
                            &noise_vals,
                            [1, cfg_c.wan.in_channels, h / 4, w / 4],
                            DType::Bf16,
                        )?
                        .with_layout(Layout::Nchw),
                    )
                    .await?;
                let lat = wan_keyframe_forward(
                    req,
                    &cfg_c.wan,
                    &static_state,
                    &up4x,
                    &noise,
                    &mut ring,
                )
                .await?;
                last_lat = req.readback(&lat).await?.to_f32()?;
                if conds.len() < 2 {
                    conds.push(
                        flash_condition_forward(req, &cfg_c.flash, &lat, &mut flash_rope).await?,
                    );
                }
            }
            let mut history = FlashHistory::empty();
            let mut last_dec = Vec::new();
            for f in &frames_c[..2] {
                let padded = req
                    .import(frame_rgb8_to_padded_host_tensor(f, DType::Bf16)?)
                    .await?;
                let (out_t, next_h) = flash_decode_forward(
                    req,
                    &cfg_c.flash,
                    &padded,
                    &conds[0],
                    &conds[1],
                    &history,
                    FlashDecodeOutputMode::Raw4xNchw,
                    &mut flash_rope,
                )
                .await?;
                history = next_h;
                last_dec = req
                    .readback(&out_t.expect("Raw4xNchw output"))
                    .await?
                    .to_f32()?;
            }
            Ok((last_lat, last_dec))
        })
    })
    .expect("execute tiny RelayVSR forward")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
#[ignore = "requires a live CUDA GPU and matching Strassen kernel sidecar"]
fn cuda_vs_cpu_cold_and_warm_relayvsr_parity() {
    let cfg = RelayVsrConfig::tiny_test();
    // 32x32 -> WanVSR ph=4, pw=4 (> window [2,2], exercises shifted-inward NA3D!) and
    // FlashVSR th=8, tw=8 (> cond [4,4] and video [2,2], exercises GQA NA3D + Keys bicubic!).
    let (w, h) = (32usize, 32usize);
    let frames: Vec<RgbFrame> = (0..5usize)
        .map(|f| {
            RgbFrame::new(
                w,
                h,
                (0..(w * h * 3))
                    .map(|i| ((i * 19 + f * 41) % 256) as u8)
                    .collect(),
            )
            .unwrap()
        })
        .collect();

    let cpu_engine = Engine::cpu(SmArch::Sm120);
    let cpu_store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_relayvsr_weights(&cpu_store, &cfg, DType::Bf16, 42).unwrap();
    let mut cpu_host =
        HostAuthorSession::open_for_cpu_test(Arc::clone(&cpu_engine), None, cpu_store).unwrap();
    let (cpu_lat, cpu_dec) = run_tiny_relayvsr(
        cpu_engine,
        &mut cpu_host,
        &cfg,
        &frames,
        WanKvRingStorageMode::GpuResident,
    );

    let cuda_engine = Engine::cuda(EngineConfig::default()).expect("open live CUDA engine");
    let cuda_store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_relayvsr_weights(&cuda_store, &cfg, DType::Bf16, 42).unwrap();
    let mut cuda_host =
        HostAuthorSession::open_for_engine(Arc::clone(&cuda_engine), None, cuda_store).unwrap();

    let (cuda_lat_cold, cuda_dec_cold) = run_tiny_relayvsr(
        Arc::clone(&cuda_engine),
        &mut cuda_host,
        &cfg,
        &frames,
        WanKvRingStorageMode::GpuResident,
    );
    let stats_cold = cuda_host.backend_stats();
    assert!(
        stats_cold.pinned_bytes_uploaded_total > 0,
        "cold pass must upload RelayVSR weights"
    );

    let (cuda_lat_warm, cuda_dec_warm) = run_tiny_relayvsr(
        Arc::clone(&cuda_engine),
        &mut cuda_host,
        &cfg,
        &frames,
        WanKvRingStorageMode::GpuResident,
    );
    let stats_warm = cuda_host.backend_stats();
    assert_eq!(
        stats_warm.pinned_bytes_uploaded_last_run, 0,
        "warm pass must upload 0 B pinned weights"
    );
    assert!(
        stats_warm.warm_prepare_hits > stats_cold.warm_prepare_hits,
        "warm pass must reuse compiled CUDA plans/graphs"
    );

    let (cuda_lat_host, cuda_dec_host) = run_tiny_relayvsr(
        Arc::clone(&cuda_engine),
        &mut cuda_host,
        &cfg,
        &frames,
        WanKvRingStorageMode::HostStreamed,
    );

    let d_lat = max_abs_diff(&cpu_lat, &cuda_lat_cold);
    let d_dec = max_abs_diff(&cpu_dec, &cuda_dec_cold);
    let d_warm_lat = max_abs_diff(&cuda_lat_cold, &cuda_lat_warm);
    let d_warm_dec = max_abs_diff(&cuda_dec_cold, &cuda_dec_warm);
    let d_host_lat = max_abs_diff(&cuda_lat_cold, &cuda_lat_host);
    let d_host_dec = max_abs_diff(&cuda_dec_cold, &cuda_dec_host);

    eprintln!(
        "CUDA vs CPU parity: wan_latent_max_diff={d_lat:.5}, flash_dec_max_diff={d_dec:.5}, \
         warm_lat_diff={d_warm_lat:.6}, warm_dec_diff={d_warm_dec:.6}, \
         gpu_vs_host_ring_lat_diff={d_host_lat:.6}, gpu_vs_host_ring_dec_diff={d_host_dec:.6}, \
         cold_pinned={} B, warm_hits={} -> {}",
        stats_cold.pinned_bytes_uploaded_total,
        stats_cold.warm_prepare_hits,
        stats_warm.warm_prepare_hits,
    );

    assert!(d_lat < 0.05, "WanVSR CUDA vs CPU latent diff too large: {d_lat}");
    assert!(d_dec < 0.05, "FlashVSR CUDA vs CPU decode diff too large: {d_dec}");
    assert!(d_warm_lat < 1e-4, "WanVSR warm drift: {d_warm_lat}");
    assert!(d_warm_dec < 1e-4, "FlashVSR warm drift: {d_warm_dec}");
    assert!(d_host_lat < 1e-4, "WanVSR GpuResident vs HostStreamed diff: {d_host_lat}");
    assert!(d_host_dec < 1e-4, "FlashVSR GpuResident vs HostStreamed diff: {d_host_dec}");
}

#[derive(Debug, Deserialize)]
struct QualConfig {
    store_root: String,
    checkpoint_sha: String,
    input_mp4: String,
    output_mp4: String,
    resolution: String,
    seed: u64,
    vram_cap_gib: Option<f64>,
    #[serde(default)]
    run_warm: bool,
}

#[test]
#[ignore = "requires a live CUDA GPU and /tmp/relayvsr_qual.json"]
fn cuda_real_checkpoint_relayvsr_qual() {
    let raw = std::fs::read_to_string("/tmp/relayvsr_qual.json")
        .expect("read /tmp/relayvsr_qual.json");
    let qcfg: QualConfig = serde_json::from_str(&raw).expect("parse /tmp/relayvsr_qual.json");

    let ro = tensorfs::store::ReadOnlyStore::open(&qcfg.store_root)
        .expect("open ReadOnlyStore");
    let ckpt = Arc::new(
        ro.checkpoint_by_digest(&qcfg.checkpoint_sha)
            .expect("open RelayVSR checkpoint by digest"),
    );

    let vram_budget_bytes = qcfg
        .vram_cap_gib
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64);
    let engine = Engine::cuda(
        EngineConfig::default().with_optional_vram_budget_bytes(vram_budget_bytes),
    )
    .expect("open live CUDA engine");

    let pkg = package();
    let mut registry = strassen::author::OperationRegistry::new();
    for entry in &pkg.entrypoints {
        registry.register(entry).expect("register entrypoint");
    }

    let mut weights = WeightSlots::new();
    weights.insert_checkpoint("model", Arc::clone(&ckpt), Some("wan".into()));

    let staged = StagedInputs::new().with(ResolvedStagedMedia::from_path(
        "vid0",
        MediaKind::Video,
        PathBuf::from(&qcfg.input_mp4),
    ));
    let payload = serde_json::json!({
        "video": "vid0",
        "resolution": qcfg.resolution,
        "seed": qcfg.seed,
    });
    let meta = PrepareMeta::default();
    let hints = pkg
        .prepare_invocation("upscale", payload.clone(), &meta, Some(&staged))
        .expect("prepare_invocation");
    let mount_plan = pkg
        .build_mount_plan(&weights, &hints)
        .expect("build_mount_plan")
        .expect("RelayVSR mount plan");

    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    let mut host = HostAuthorSession::open_for_engine(Arc::clone(&engine), None, store)
        .expect("open HostAuthorSession");
    let t_mount = Instant::now();
    host.mount_plan(&weights, &mount_plan).expect("mount_plan");
    let mount_s = t_mount.elapsed().as_secs_f64();

    let run_once = |host: &mut HostAuthorSession, label: &str| -> (f64, u64, usize) {
        let hints_run = pkg
            .prepare_invocation("upscale", payload.clone(), &meta, Some(&staged))
            .expect("prepare_invocation");
        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_staged_inputs(staged.clone());
        let mut ctx = harness.ctx().expect("harness ctx");
        let t0 = Instant::now();
        let (_out_json, peak_vram) = host
            .run_entrypoint(
                &mut ctx,
                &registry,
                "_/relayvsr",
                "upscale",
                None,
                &hints_run,
                DenseAttention::default(),
            )
            .expect("run_entrypoint upscale");
        let elapsed_s = t0.elapsed().as_secs_f64();
        let vids = ctx.take_emitted_videos();
        assert_eq!(vids.len(), 1, "expected 1 emitted video");
        let v = &vids[0];
        std::fs::write(&qcfg.output_mp4, &v.bytes).expect("write output mp4");
        let stats = host.backend_stats();
        eprintln!(
            "QUAL[{label}]: mount={mount_s:.2}s run={elapsed_s:.2}s \
             out={}x{} frames={} fps={:.2} audio={} bytes={} \
             peak_vram={:.2} MiB pinned_last={} B pinned_total={:.2} MiB warm_hits={} \
             extra={:?}",
            v.artifact.width,
            v.artifact.height,
            v.artifact.frame_count,
            v.artifact.fps,
            v.artifact.has_audio,
            v.bytes.len(),
            peak_vram as f64 / (1024.0 * 1024.0),
            stats.pinned_bytes_uploaded_last_run,
            stats.pinned_bytes_uploaded_total as f64 / (1024.0 * 1024.0),
            stats.warm_prepare_hits,
            ctx.run_meta().extra_doc_fields,
        );
        (elapsed_s, peak_vram, v.bytes.len())
    };

    run_once(&mut host, "cold");
    if qcfg.run_warm {
        run_once(&mut host, "warm");
    }
}
