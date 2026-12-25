//! Opt-in live CUDA real `bytedance-seed/seedvr2-7b@0.1.1` qualification test.
//!
//! Run on a live CUDA GPU host with:
//! `cargo test --locked --release -p seedvr2 --features cuda --test cuda_seedvr2 -- --ignored --nocapture`

#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
use seedvr2::entrypoints::package;
use serde::Deserialize;
use strassen::author::{CheckpointWeightStore, OperationRegistry};
use strassen::engine::{Engine, EngineConfig};
use strassen::prelude::DenseAttention;
use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta, WeightSlots};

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
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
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
