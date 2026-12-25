//! Opt-in live CUDA real-checkpoint qualification test for `relayvsr`.
//!
//! Run on a live CUDA GPU host with:
//! `cargo test --locked -p relayvsr --features cuda --test cuda_relayvsr -- --ignored --nocapture`

#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
use relayvsr::entrypoints::package;
use serde::Deserialize;
use strassen::author::CheckpointWeightStore;
use strassen::engine::{Engine, EngineConfig};
use strassen::prelude::DenseAttention;
use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta, WeightSlots};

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
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
        let mut env = harness.env();
        let t0 = Instant::now();
        let outcome = host
            .run_entrypoint(
                &mut env,
                &registry,
                "_/relayvsr",
                "upscale",
                None,
                &hints_run,
                DenseAttention::default(),
            )
            .expect("run_entrypoint upscale");
        let elapsed_s = t0.elapsed().as_secs_f64();
        let peak_vram = outcome.peak_vram_bytes;
        let vids = outcome.emitted_videos;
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
            outcome.meta.extra_doc_fields,
        );
        (elapsed_s, peak_vram, v.bytes.len())
    };

    run_once(&mut host, "cold");
    if qcfg.run_warm {
        run_once(&mut host, "warm");
    }
}
