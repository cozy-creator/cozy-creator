//! Targeted invariants for RelayVSR on Strassen v2:
//! - Exact 834-tensor (`WanVSR`) and 200-tensor (`FlashVSR`) canonical weight-spec bijection.
//! - End-to-end streaming CPU execution (`GpuResident` vs `HostStreamed` ring equivalence across
//!   4-slot KV ring wraparound, plus `FlashVSR` condition & decode with 1-frame history).
//! - Resolution bypass & aspect-ratio geometry invariants.

use std::sync::Arc;

use strassen::SmArch;
use strassen::author::CheckpointWeightStore;
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen_model::{HostAuthorSession, LocalRunHarness};

use crate::config::{
    FLASH_VSR_EXPECTED_TENSOR_COUNT, RelayVsrConfig, WAN_VSR_EXPECTED_TENSOR_COUNT,
};
use crate::entrypoints::{package, populate_synthetic_relayvsr_weights};
use crate::flash_vsr::{
    FlashDecodeOutputMode, FlashHistory, FlashRopeCache, flash_condition_forward,
    flash_decode_forward,
};
use crate::pipeline::{
    AspectRatio, DeterministicNoiseRng, Resolution, RgbFrame, UpscaleOptions,
    frame_rgb8_to_padded_host_tensor, output_sizes, upscale_rgb_frames,
};
use crate::wan_vsr::{
    WanKvRing, WanKvRingStorageMode, select_wan_kv_ring_storage_mode, wan_keyframe_forward,
    wan_keyframe_gpu_ring_bytes, wan_precompute_static_prompt,
};

#[test]
fn canonical_weight_specs_match_exact_834_and_200_counts() {
    let cfg = RelayVsrConfig::canonical();
    cfg.validate().unwrap();
    let wan_specs = cfg.wan.weight_specs(DType::Bf16).unwrap();
    let flash_specs = cfg.flash.weight_specs(DType::Bf16).unwrap();
    assert_eq!(wan_specs.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);
    assert_eq!(flash_specs.len(), FLASH_VSR_EXPECTED_TENSOR_COUNT);

    let wan_unique: std::collections::BTreeSet<&str> =
        wan_specs.iter().map(|(k, _, _)| k.as_str()).collect();
    let flash_unique: std::collections::BTreeSet<&str> =
        flash_specs.iter().map(|(k, _, _)| k.as_str()).collect();
    assert_eq!(wan_unique.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);
    assert_eq!(flash_unique.len(), FLASH_VSR_EXPECTED_TENSOR_COUNT);
}

#[test]
fn output_sizes_and_ring_storage_policy_invariants() {
    assert_eq!(
        output_sizes(480, 270, Resolution::Hd1080p, None).unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    assert_eq!(
        output_sizes(480, 480, Resolution::Hd1080p, Some(AspectRatio::Ratio16x9)).unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    let cfg = RelayVsrConfig::canonical();
    let gib = 1u64 << 30;
    assert!(wan_keyframe_gpu_ring_bytes(&cfg.wan, 4, 1, 96, 168, DType::Bf16) > 20 * gib);
    assert_eq!(
        select_wan_kv_ring_storage_mode(&cfg.wan, 4, 1, 96, 168, DType::Bf16, 6 * gib),
        WanKvRingStorageMode::HostStreamed
    );
    assert_eq!(
        select_wan_kv_ring_storage_mode(&cfg.wan, 4, 1, 96, 168, DType::Bf16, 32 * gib),
        WanKvRingStorageMode::HostStreamed
    );
    assert_eq!(
        select_wan_kv_ring_storage_mode(&cfg.wan, 4, 1, 16, 16, DType::Bf16, 24 * gib),
        WanKvRingStorageMode::GpuResident
    );
}

#[test]
fn package_metadata_registers_upscale_entrypoint() {
    let pkg = package();
    assert_eq!(pkg.spec().id, "_/relayvsr");
    assert!(pkg.spec().aliases.contains(&"_/relay-vsr"));
}

#[test]
fn bypass_returns_input_frames_unchanged_with_warning() {
    let cfg = RelayVsrConfig::tiny_test();
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    let eng = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_for_cpu_test(Arc::clone(&eng), None, store).unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
    let mut ctx = harness.ctx().unwrap();
    let frame = RgbFrame::new(1920, 1080, vec![128u8; 1920 * 1080 * 3]).unwrap();
    let opts = UpscaleOptions::default();
    let res = host
        .run_request(&mut ctx, 1, move |req| {
            Box::pin(async move { upscale_rgb_frames(req, &cfg, &[frame], &opts, DType::Bf16).await })
        })
        .unwrap();
    assert_eq!(res.keyframes_generated, 0);
    assert_eq!(res.frames.len(), 1);
    assert_eq!(res.warnings.len(), 1);
}

#[test]
fn end_to_end_wan_and_flash_gpu_resident_matches_host_streamed_across_ring_wrap() {
    let cfg = RelayVsrConfig::tiny_test();
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_relayvsr_weights(&store, &cfg, DType::Bf16, 42).unwrap();

    let (w, h) = (16usize, 16usize);
    let frames: Vec<RgbFrame> = (0..6usize)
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

    let run_mode = |mode: WanKvRingStorageMode| -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let eng = Engine::cpu(SmArch::Sm120);
        let mut host =
            HostAuthorSession::open_for_cpu_test(Arc::clone(&eng), None, Arc::clone(&store))
                .expect("open CPU HostAuthorSession");
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
        let mut ctx = harness.ctx().unwrap();
        let cfg_c = cfg.clone();
        let frames_c = frames.clone();
        host.run_request(&mut ctx, 1, move |req| {
            Box::pin(async move {
                let static_state =
                    wan_precompute_static_prompt(req, &cfg_c.wan, 1, DType::Bf16).await?;
                let mut ring = WanKvRing::new(cfg_c.wan.ring_keyframes, mode)?;
                let mut flash_rope = FlashRopeCache::new();
                let mut rng = DeterministicNoiseRng::new(42);
                let mut latent_bytes = Vec::new();
                let mut conds = Vec::new();
                for f in &frames_c {
                    let padded = req
                        .import(frame_rgb8_to_padded_host_tensor(f, DType::Bf16)?)
                        .await?;
                    let up4x = req
                        .reusable()
                        .compute(&padded, |ops, v| ops.interpolate_2d_bilinear(v, h * 4, w * 4, false))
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
                    latent_bytes.push(req.readback(&lat).await?.bytes().to_vec());
                    if conds.len() < 2 {
                        conds.push(
                            flash_condition_forward(req, &cfg_c.flash, &lat, &mut flash_rope)
                                .await?,
                        );
                    }
                }
                assert_eq!(ring.count(), 6);
                // Decode two frames through FlashVSR (hist_frames = 0 then hist_frames = 1).
                let mut decoded_bytes = Vec::new();
                let mut history = FlashHistory::empty();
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
                    let t = out_t.expect("Raw4xNchw output");
                    assert_eq!(t.shape(), &[1, 3, h * 4, w * 4]);
                    decoded_bytes.push(req.readback(&t).await?.bytes().to_vec());
                }
                Ok((latent_bytes, decoded_bytes))
            })
        })
        .expect("run_mode")
    };

    let (lat_gpu, dec_gpu) = run_mode(WanKvRingStorageMode::GpuResident);
    let (lat_host, dec_host) = run_mode(WanKvRingStorageMode::HostStreamed);
    assert_eq!(lat_gpu.len(), 6);
    assert_eq!(lat_gpu, lat_host);
    assert_eq!(dec_gpu, dec_host);
}
