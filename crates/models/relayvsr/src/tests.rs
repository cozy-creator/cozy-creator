//! Targeted invariants for RelayVSR on Strassen v2:
//! - Exact 834-tensor (`WanVSR`) and 200-tensor (`FlashVSR`) canonical weight-spec bijection.
//! - Resolution bypass, aspect-ratio geometry, and KV ring storage policy invariants.
//! - `sm_89` / `sm_120` CUDA plan & kernel bind capture-safety invariants.

use std::sync::Arc;

use strassen::SmArch;
use strassen::author::CheckpointWeightStore;
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen_media::aspect::{CanvasOrientation, ResolutionTier, fit_video_canvas};
use strassen_media::image::RgbImage;
use strassen_model::{HostAuthorSession, LocalRunHarness};

use crate::config::{
    FLASH_VSR_EXPECTED_TENSOR_COUNT, RelayVsrConfig, WAN_VSR_EXPECTED_TENSOR_COUNT,
};
use crate::entrypoints::package;
use crate::pipeline::{UpscaleOptions, upscale_rgb_frames};
use crate::wan_vsr::{
    WanKvRingStorageMode, select_wan_kv_ring_storage_mode, wan_keyframe_gpu_ring_bytes,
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
        fit_video_canvas(
            480,
            270,
            ResolutionTier::R1080p,
            None,
            CanvasOrientation::AutoRotate
        )
        .unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    assert_eq!(
        fit_video_canvas(
            480,
            480,
            ResolutionTier::R1080p,
            Some((16, 9)),
            CanvasOrientation::AutoRotate
        )
        .unwrap(),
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
    let mut env = harness.env();
    let frame = RgbImage::new(1920, 1080, vec![128u8; 1920 * 1080 * 3]).unwrap();
    let opts = UpscaleOptions::default();
    let res = host
        .run_request(&mut env, 1, move |req| {
            Box::pin(async move { upscale_rgb_frames(req, &cfg, &[frame], &opts, DType::Bf16).await })
        })
        .unwrap();
    assert_eq!(res.keyframes_generated, 0);
    assert_eq!(res.frames.len(), 1);
    assert_eq!(res.warnings.len(), 1);
}

#[test]
fn sm89_and_sm120_plan_and_bind_covers_wan_and_flash_na3d_and_bicubic() {
    use strassen::exec::{
        ExecTarget, HardwareBudget, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    // Verify `sm_89` and `sm_120` planning & kernel binding for BOTH `WanVSR` (shifted-inward
    // `clamp=true` `window_attention_3d`) and `FlashVSR` (GQA `clamp=false` `window_attention_3d`
    // + Keys `interpolate_2d_bicubic`), confirming CUDA-graph capture safety.
    let store = CheckpointWeightStore::new();
    let g = Ops::record(
        &[
            ("frame", TensorDesc::new(vec![1, 3, 32, 32], DType::Bf16, Layout::Nchw)),
            ("q_wan", TensorDesc::new(vec![1, 16, 2, 16], DType::Bf16, Layout::Bshd)),
            ("k_wan", TensorDesc::new(vec![1, 64, 2, 16], DType::Bf16, Layout::Bshd)),
            ("v_wan", TensorDesc::new(vec![1, 64, 2, 16], DType::Bf16, Layout::Bshd)),
            ("q_fl", TensorDesc::new(vec![1, 64, 4, 16], DType::Bf16, Layout::Bshd)),
            ("k_fl", TensorDesc::new(vec![1, 256, 2, 16], DType::Bf16, Layout::Bshd)),
            ("v_fl", TensorDesc::new(vec![1, 256, 2, 16], DType::Bf16, Layout::Bshd)),
        ],
        &store,
        |ops, xs| {
            let _bic = ops.interpolate_2d_bicubic(xs[0], 128, 128, false)?;
            let _wan = ops.window_attention_3d(
                xs[1], xs[2], xs[3], 1, 4, 4, 4, &[[2, 2]], 4, true, None,
            )?;
            ops.window_attention_3d(
                xs[4],
                xs[5],
                xs[6],
                1,
                4,
                8,
                8,
                &[[4, 4], [4, 4], [2, 2], [2, 2]],
                4,
                false,
                None,
            )
        },
    )
    .expect("record sm_89/sm_120 RelayVSR kernel graph");

    let budget = HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
        let ladder = compile_plan_ladder_prepared(&g, target, &budget, |_, _| Ok(4 << 20))
            .unwrap_or_else(|e| panic!("plan RelayVSR NA3D + bicubic graph on {target}: {e}"));
        assert!(!ladder.plans.is_empty());
        for plan in &ladder.plans {
            assert!(plan.arena.kernel_choices.iter().all(|c| c.capture_safe));
            bind_cuda_plan(&g, plan)
                .unwrap_or_else(|e| panic!("bind RelayVSR NA3D + bicubic graph on {target}: {e}"));
        }
    }
}

#[test]
fn v2_header_config_deserializes_and_refuses_legacy_v1_loudly() {
    use std::collections::BTreeMap;
    use tensorfs::format::{
        COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN, ClassRef, Component, ComponentV2, Header,
        Metadata, V2_REQUIRED_ERROR,
    };

    let wan_cfg = crate::config::WanVsrConfig::canonical();
    let flash_cfg = crate::config::FlashVsrConfig::canonical();
    let wan_comp = Component {
        name: crate::config::WAN_COMPONENT_NAME.into(),
        class: ClassRef::default(),
        config: serde_json::to_value(&wan_cfg)
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    let flash_comp = Component {
        name: crate::config::FLASH_COMPONENT_NAME.into(),
        class: ClassRef::default(),
        config: serde_json::to_value(&flash_cfg)
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };

    let v1 = Header::new(
        Vec::new(),
        None,
        vec![wan_comp.clone(), flash_comp.clone()],
        Metadata::new(),
    )
    .unwrap();
    let wan_err = crate::config::WanVsrConfig::from_v2_header(&v1)
        .unwrap_err()
        .to_string();
    assert!(wan_err.contains(V2_REQUIRED_ERROR), "{wan_err}");
    let flash_err = crate::config::FlashVsrConfig::from_v2_header(&v1)
        .unwrap_err()
        .to_string();
    assert!(flash_err.contains(V2_REQUIRED_ERROR), "{flash_err}");

    let v2 = Header::new_v2(
        Vec::new(),
        None,
        vec![
            ComponentV2 {
                component: wan_comp,
                arch: COZY_ARCH_RELAYVSR_WAN.into(),
                groups: BTreeMap::new(),
                tensor_groups: Vec::new(),
            },
            ComponentV2 {
                component: flash_comp,
                arch: COZY_ARCH_RELAYVSR_FLASH.into(),
                groups: BTreeMap::new(),
                tensor_groups: Vec::new(),
            },
        ],
        Metadata::new(),
    )
    .unwrap();
    let (wan_name, parsed_wan) = crate::config::WanVsrConfig::from_v2_header(&v2).unwrap();
    assert_eq!(wan_name, crate::config::WAN_COMPONENT_NAME);
    assert_eq!(parsed_wan, wan_cfg);
    let (flash_name, parsed_flash) = crate::config::FlashVsrConfig::from_v2_header(&v2).unwrap();
    assert_eq!(flash_name, crate::config::FLASH_COMPONENT_NAME);
    assert_eq!(parsed_flash, flash_cfg);
}
