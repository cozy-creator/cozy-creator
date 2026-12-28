//! Targeted invariants for RelayVSR on Strassen v2:
//! - Exact 834-tensor (`WanVSR`) and 200-tensor (`FlashVSR`) canonical weight-spec bijection.
//! - Resolution bypass, aspect-ratio geometry, and KV ring storage policy invariants.
//! - `sm_89` / `sm_120` CUDA plan & kernel bind capture-safety invariants.

use std::sync::Arc;

use strassen::{SmArch, WeightResolver};
use strassen::author::CheckpointWeightStore;
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen_media::aspect::{ResolutionTier, fit_video_canvas};
use strassen_media::image::RgbImage;
use strassen_model::{HostAuthorSession, LocalRunHarness};

use crate::config::RelayVsrConfig;
use crate::entrypoints::package;
use crate::pipeline::{UpscaleOptions, upscale_rgb_frames};
use crate::config::{WAN_COMPONENT_NAME, WanVsrConfig};
use crate::wan_vsr::{
    WanKvRing, WanKvRingStorageMode, select_wan_kv_ring_storage_mode, wan_block_ops,
    wan_input_embed_ops, wan_keyframe_forward, wan_keyframe_gpu_ring_bytes, wan_output_head_ops,
    wan_precompute_static_prompt, wan_static_prompt_ops,
};

#[test]
fn output_sizes_and_ring_storage_policy_invariants() {
    assert_eq!(
        fit_video_canvas(480, 270, ResolutionTier::R1080p, None).unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    assert_eq!(
        fit_video_canvas(480, 480, ResolutionTier::R1080p, Some((16, 9))).unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    let cfg = RelayVsrConfig::default();
    cfg.validate().unwrap();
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
    let cfg = RelayVsrConfig::default();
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
        for plan in ladder.plans().unwrap() {
            assert!(plan.arena.kernel_choices.iter().all(|c| c.capture_safe));
            bind_cuda_plan(&g, plan)
                .unwrap_or_else(|e| panic!("bind RelayVSR NA3D + bicubic graph on {target}: {e}"));
        }
    }
}

#[test]
fn v2_mount_plan_config_deserializes_and_refuses_legacy_v1_and_wrong_arch_loudly() {
    use std::collections::BTreeMap;
    use serde_json::json;
    use strassen_model::{PrepareMeta, WeightSlots};
    use tensorfs::format::{
        COZY_ARCH_RELAYVSR_FLASH, COZY_ARCH_RELAYVSR_WAN, ClassRef, Component, ComponentV2, Header,
        Metadata, V2_REQUIRED_ERROR,
    };

    use crate::config::{
        FLASH_COMPONENT_NAME, FlashVariant, FlashVsrConfig, WAN_COMPONENT_NAME, WanVsrConfig,
    };

    let wan_cfg = WanVsrConfig::default();
    let flash_cfg = FlashVsrConfig::default();
    let wan_comp = Component {
        name: WAN_COMPONENT_NAME.into(),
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
        name: FLASH_COMPONENT_NAME.into(),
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

    // Empty component config refuses loudly via `from_config`.
    let mut empty_wan = wan_comp.clone();
    empty_wan.config.clear();
    let wan_empty_err = WanVsrConfig::from_config(&empty_wan).unwrap_err().to_string();
    assert!(wan_empty_err.contains(V2_REQUIRED_ERROR), "{wan_empty_err}");
    let mut empty_flash = flash_comp.clone();
    empty_flash.config.clear();
    let flash_empty_err = FlashVsrConfig::from_config(&empty_flash)
        .unwrap_err()
        .to_string();
    assert!(
        flash_empty_err.contains(V2_REQUIRED_ERROR),
        "{flash_empty_err}"
    );

    // Direct `from_config` parses canonical configs and normalizes `FlashVariant` from dimensions.
    assert_eq!(WanVsrConfig::from_config(&wan_comp).unwrap(), wan_cfg);
    assert_eq!(FlashVsrConfig::from_config(&flash_comp).unwrap(), flash_cfg);
    let mut variant_m = FlashVsrConfig {
        variant: FlashVariant::Custom,
        depth: 11,
        dim: 640,
        heads: 10,
        kv_heads: 2,
        ..FlashVsrConfig::default()
    };
    let variant_m_comp = Component {
        name: FLASH_COMPONENT_NAME.into(),
        class: ClassRef::default(),
        config: serde_json::to_value(&variant_m)
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    variant_m.variant = FlashVariant::M;
    assert_eq!(
        FlashVsrConfig::from_config(&variant_m_comp).unwrap(),
        variant_m
    );

    let tmp = tempfile::tempdir().unwrap();
    let tfs_store = tensorfs::store::Store::shared(tmp.path()).unwrap();
    let view = |hdr: &Header| {
        Arc::new(
            tfs_store
                .view(&hdr.to_cbor().unwrap(), &[])
                .expect("view checkpoint"),
        )
    };
    let make_v2 = |wan_arch: &str, flash_arch: &str| {
        Header::new_v2(
            Vec::new(),
            None,
            vec![
                ComponentV2 {
                    component: wan_comp.clone(),
                    arch: wan_arch.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
                ComponentV2 {
                    component: flash_comp.clone(),
                    arch: flash_arch.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
            ],
            Metadata::new(),
        )
        .unwrap()
    };

    let v1_ckpt = view(
        &Header::new(
            Vec::new(),
            None,
            vec![wan_comp.clone(), flash_comp.clone()],
            Metadata::new(),
        )
        .unwrap(),
    );
    let wrong_wan_ckpt = view(&make_v2("cozy.wrong/1", COZY_ARCH_RELAYVSR_FLASH));
    let wrong_flash_ckpt = view(&make_v2(COZY_ARCH_RELAYVSR_WAN, "cozy.wrong/1"));
    let v2_ckpt = view(&make_v2(COZY_ARCH_RELAYVSR_WAN, COZY_ARCH_RELAYVSR_FLASH));

    let pkg = package();
    let hints = pkg
        .prepare_invocation(
            "upscale",
            json!({ "video": "vid0" }),
            &PrepareMeta::default(),
            None,
        )
        .unwrap();

    // Legacy cozytensors/1 checkpoint is refused loudly by the declarative mount plan.
    let mut v1_slots = WeightSlots::new();
    v1_slots.insert_checkpoint("model", v1_ckpt, None);
    let v1_plan = pkg.build_mount_plan(&v1_slots, &hints).unwrap().unwrap();
    let mut v1_host = HostAuthorSession::open_cpu(
        Engine::cpu(SmArch::Sm120),
        Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
    )
    .unwrap();
    let v1_err = v1_host.mount_plan(&v1_slots, &v1_plan).unwrap_err().to_string();
    assert!(v1_err.contains(V2_REQUIRED_ERROR), "{v1_err}");

    // Wrong-arch cozytensors/2 checkpoints are refused loudly for both `wan` and `flash`.
    for (ckpt, expected_arch) in [
        (wrong_wan_ckpt, COZY_ARCH_RELAYVSR_WAN),
        (wrong_flash_ckpt, COZY_ARCH_RELAYVSR_FLASH),
    ] {
        let mut slots = WeightSlots::new();
        slots.insert_checkpoint("model", ckpt, None);
        let plan = pkg.build_mount_plan(&slots, &hints).unwrap().unwrap();
        let mut host = HostAuthorSession::open_cpu(
            Engine::cpu(SmArch::Sm120),
            Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
        )
        .unwrap();
        let err = host.mount_plan(&slots, &plan).unwrap_err().to_string();
        assert!(
            err.contains(expected_arch),
            "expected arch refusal mentioning `{expected_arch}`, got: {err}"
        );
    }

    // Valid cozytensors/2 checkpoint mounts cleanly and populates both typed slot configs.
    let mut slots = WeightSlots::new();
    slots.insert_checkpoint("model", v2_ckpt, None);
    let plan = pkg.build_mount_plan(&slots, &hints).unwrap().unwrap();
    let eng = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_cpu(
        Arc::clone(&eng),
        Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
    )
    .unwrap();
    host.mount_plan(&slots, &plan).unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
    let mut env = harness.env();
    let (mounted_wan, mounted_flash): (WanVsrConfig, FlashVsrConfig) = host
        .run_request(&mut env, 1, |req| {
            Box::pin(async move {
                Ok((
                    req.config(WAN_COMPONENT_NAME)?,
                    req.config(FLASH_COMPONENT_NAME)?,
                ))
            })
        })
        .unwrap();
    assert_eq!(mounted_wan, wan_cfg);
    assert_eq!(mounted_flash, flash_cfg);
}

#[test]
fn streaming_window_schedule_exact_across_single_tail_and_boundary_lengths() {
    use crate::pipeline::{DEFAULT_WINDOW_SIZE, StreamWindow, plan_stream_windows};

    // At window_size = 16, stride = 15 (overlap by 1 endpoint keyframe).
    assert_eq!(DEFAULT_WINDOW_SIZE, 16);

    // 1 frame: single degenerate window, 1 keyframe (no end keyframe), frame 0 emitted, no yield.
    let w1 = plan_stream_windows(1, DEFAULT_WINDOW_SIZE);
    assert_eq!(
        w1,
        vec![StreamWindow {
            start_idx: 0,
            end_idx: 0,
            is_first: true,
            is_full: false,
        }]
    );
    assert!(!w1[0].needs_end_keyframe());
    assert_eq!(w1[0].frame_steps().collect::<Vec<_>>(), vec![(0, true)]);

    // 17 frames: 1 full window [0..=15] + trailing window [15..=16].
    // Keyframes: [0, 15, 16] (3 total); frame 15 re-decoded as HistoryOnly on window 1.
    let w17 = plan_stream_windows(17, DEFAULT_WINDOW_SIZE);
    assert_eq!(
        w17,
        vec![
            StreamWindow {
                start_idx: 0,
                end_idx: 15,
                is_first: true,
                is_full: true,
            },
            StreamWindow {
                start_idx: 15,
                end_idx: 16,
                is_first: false,
                is_full: false,
            },
        ]
    );
    let mut keyframes_17 = vec![0usize];
    let mut emitted_17 = Vec::new();
    for &w in &w17 {
        if w.needs_end_keyframe() {
            keyframes_17.push(w.end_idx);
        }
        for (f_idx, should_emit) in w.frame_steps() {
            if should_emit {
                emitted_17.push(f_idx);
            }
        }
    }
    assert_eq!(keyframes_17, vec![0, 15, 16]);
    assert_eq!(emitted_17, (0..17).collect::<Vec<_>>());
    assert_eq!(
        w17[1].frame_steps().collect::<Vec<_>>(),
        vec![(15, false), (16, true)]
    );

    // 31 frames: exact 2-window boundary ([0..=15], [15..=30]), NO trailing window.
    // Keyframes: [0, 15, 30] (3 total); both windows full; frame 15 HistoryOnly on window 1.
    let w31 = plan_stream_windows(31, DEFAULT_WINDOW_SIZE);
    assert_eq!(
        w31,
        vec![
            StreamWindow {
                start_idx: 0,
                end_idx: 15,
                is_first: true,
                is_full: true,
            },
            StreamWindow {
                start_idx: 15,
                end_idx: 30,
                is_first: false,
                is_full: true,
            },
        ]
    );
    let mut keyframes_31 = vec![0usize];
    let mut emitted_31 = Vec::new();
    for &w in &w31 {
        if w.needs_end_keyframe() {
            keyframes_31.push(w.end_idx);
        }
        for (f_idx, should_emit) in w.frame_steps() {
            if should_emit {
                emitted_31.push(f_idx);
            }
        }
    }
    assert_eq!(keyframes_31, vec![0, 15, 30]);
    assert_eq!(emitted_31, (0..31).collect::<Vec<_>>());
    assert_eq!(w31[1].frame_steps().next(), Some((15, false)));
    assert_eq!(w31[1].frame_steps().nth(1), Some((16, true)));
}

#[test]
fn non_square_padded_input_edge_replicate_and_letterbox_crop_bit_exact() {
    use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

    use crate::flash_vsr::FlashDecodeOutputMode;
    use crate::pipeline::{finish_frame_to_rgb8, frame_rgb8_to_padded_host_tensor};

    // Non-square 11x5 input -> padded to 16x8 (pad_w = 5, pad_h = 3).
    let (w, h) = (11usize, 5usize);
    let (out_w, out_h) = (16usize, 8usize);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            rgb.push(((x * 19 + y * 37) % 256) as u8);
            rgb.push(((x * 23 + y * 41 + 7) % 256) as u8);
            rgb.push(((x * 29 + y * 43 + 13) % 256) as u8);
        }
    }
    let frame = RgbImage::new(w, h, rgb.clone()).unwrap();

    // Verify F32 edge-replicate padding bit-for-bit.
    let f32_ht = frame_rgb8_to_padded_host_tensor(&frame, DType::F32).unwrap();
    assert_eq!(f32_ht.desc().shape, vec![1, 3, out_h, out_w]);
    assert_eq!(f32_ht.desc().layout, Layout::Nchw);
    let f32_vals = f32_ht.to_f32().unwrap();
    for c in 0..3 {
        for y in 0..out_h {
            let sy = y.min(h - 1);
            for x in 0..out_w {
                let sx = x.min(w - 1);
                let expected = (rgb[(sy * w + sx) * 3 + c] as f32) / 127.5 - 1.0;
                let got = f32_vals[(c * out_h + y) * out_w + x];
                assert_eq!(got.to_bits(), expected.to_bits(), "F32 mismatch at ({c},{y},{x})");
            }
        }
    }

    // Verify BF16 edge-replicate padding bit-for-bit.
    let bf16_ht = frame_rgb8_to_padded_host_tensor(&frame, DType::Bf16).unwrap();
    assert_eq!(bf16_ht.desc().shape, vec![1, 3, out_h, out_w]);
    assert_eq!(bf16_ht.desc().layout, Layout::Nchw);
    let bf16_raw = bf16_ht.bytes();
    for c in 0..3 {
        for y in 0..out_h {
            let sy = y.min(h - 1);
            for x in 0..out_w {
                let sx = x.min(w - 1);
                let expected_bits = f32_to_bf16_bits((rgb[(sy * w + sx) * 3 + c] as f32) / 127.5 - 1.0);
                let idx = ((c * out_h + y) * out_w + x) * 2;
                let got_bits = u16::from_le_bytes([bf16_raw[idx], bf16_raw[idx + 1]]);
                assert_eq!(got_bits, expected_bits, "BF16 mismatch at ({c},{y},{x})");
            }
        }
    }

    // Verify `finish_frame_to_rgb8` letterbox packing across CropBicubicHwc (BF16 & F32) and
    // CropOnlyNchw (BF16 & F32 with exact 2x2 constant-block area downscale) on non-square
    // fitted (10x6) inside canvas (16x10) -> left = 3, top = 2.
    let fitted = (10usize, 6usize);
    let canvas = (16usize, 10usize);
    let (left, top) = (3usize, 2usize);
    let mut hwc_f32 = Vec::with_capacity(fitted.1 * fitted.0 * 3);
    let mut hwc_bf16_bytes = Vec::with_capacity(fitted.1 * fitted.0 * 3 * 2);
    let mut expected_f32_px = Vec::with_capacity(fitted.1 * fitted.0 * 3);
    let mut expected_bf16_px = Vec::with_capacity(fitted.1 * fitted.0 * 3);
    for y in 0..fitted.1 {
        for x in 0..fitted.0 {
            for c in 0..3 {
                let byte = ((x * 17 + y * 31 + c * 53) % 256) as u8;
                let v = (byte as f32) / 127.5 - 1.0;
                hwc_f32.push(v);
                expected_f32_px.push(((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
                let bits = f32_to_bf16_bits(v);
                hwc_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                let v_q = bf16_bits_to_f32(bits);
                expected_bf16_px.push(((v_q + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
            }
        }
    }

    // Build 20x12 NCHW where each 2x2 block repeats the exact 10x6 pixel value so area downscale
    // matches analytically.
    let (crop_w, crop_h) = (20usize, 12usize);
    let mut nchw_f32 = vec![0.0f32; 3 * crop_h * crop_w];
    let mut nchw_bf16_bytes = vec![0u8; 3 * crop_h * crop_w * 2];
    for c in 0..3 {
        for y in 0..crop_h {
            let fy = y / 2;
            for x in 0..crop_w {
                let fx = x / 2;
                let v = hwc_f32[(fy * fitted.0 + fx) * 3 + c];
                let idx = (c * crop_h + y) * crop_w + x;
                nchw_f32[idx] = v;
                let bits = f32_to_bf16_bits(v).to_le_bytes();
                nchw_bf16_bytes[idx * 2] = bits[0];
                nchw_bf16_bytes[idx * 2 + 1] = bits[1];
            }
        }
    }

    let assert_letterboxed = |img: &RgbImage, expected_inner: &[u8], label: &str| {
        assert_eq!((img.width, img.height), canvas, "{label} canvas size");
        for y in 0..canvas.1 {
            for x in 0..canvas.0 {
                let off = (y * canvas.0 + x) * 3;
                let got = &img.data[off..off + 3];
                if y >= top && y < top + fitted.1 && x >= left && x < left + fitted.0 {
                    let ioff = ((y - top) * fitted.0 + (x - left)) * 3;
                    assert_eq!(
                        got,
                        &expected_inner[ioff..ioff + 3],
                        "{label} interior mismatch at ({x},{y})"
                    );
                } else {
                    assert_eq!(got, &[0, 0, 0], "{label} border non-black at ({x},{y})");
                }
            }
        }
    };

    let eng = Engine::cpu(SmArch::Sm120);
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    let mut host = HostAuthorSession::open_for_cpu_test(Arc::clone(&eng), None, store).unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
    let mut env = harness.env();

    let (hwc_bf16_img, hwc_f32_img, nchw_bf16_img, nchw_f32_img) = host
        .run_request(&mut env, 1, move |req| {
            Box::pin(async move {
                let t_hwc_bf16 = req
                    .import(HostTensor::from_raw(
                        TensorDesc::contiguous(vec![1, fitted.1, fitted.0, 3], DType::Bf16),
                        hwc_bf16_bytes,
                    )?)
                    .await?;
                let img1 = finish_frame_to_rgb8(
                    req,
                    &t_hwc_bf16,
                    FlashDecodeOutputMode::CropBicubicHwc {
                        crop_h: fitted.1,
                        crop_w: fitted.0,
                        fit_h: fitted.1,
                        fit_w: fitted.0,
                    },
                    fitted,
                    canvas,
                )
                .await?;

                let t_hwc_f32 = req
                    .import(HostTensor::from_f32(
                        &hwc_f32,
                        vec![1, fitted.1, fitted.0, 3],
                    )?)
                    .await?;
                let img2 = finish_frame_to_rgb8(
                    req,
                    &t_hwc_f32,
                    FlashDecodeOutputMode::CropBicubicHwc {
                        crop_h: fitted.1,
                        crop_w: fitted.0,
                        fit_h: fitted.1,
                        fit_w: fitted.0,
                    },
                    fitted,
                    canvas,
                )
                .await?;

                let t_nchw_bf16 = req
                    .import(HostTensor::from_raw(
                        TensorDesc::new(vec![1, 3, crop_h, crop_w], DType::Bf16, Layout::Nchw),
                        nchw_bf16_bytes,
                    )?)
                    .await?;
                let img3 = finish_frame_to_rgb8(
                    req,
                    &t_nchw_bf16,
                    FlashDecodeOutputMode::CropOnlyNchw { crop_h, crop_w },
                    fitted,
                    canvas,
                )
                .await?;

                let t_nchw_f32 = req
                    .import(
                        HostTensor::from_f32(&nchw_f32, vec![1, 3, crop_h, crop_w])?
                            .with_layout(Layout::Nchw),
                    )
                    .await?;
                let img4 = finish_frame_to_rgb8(
                    req,
                    &t_nchw_f32,
                    FlashDecodeOutputMode::CropOnlyNchw { crop_h, crop_w },
                    fitted,
                    canvas,
                )
                .await?;

                Ok((img1, img2, img3, img4))
            })
        })
        .unwrap();

    assert_letterboxed(&hwc_bf16_img, &expected_bf16_px, "CropBicubicHwc BF16");
    assert_letterboxed(&hwc_f32_img, &expected_f32_px, "CropBicubicHwc F32");
    assert_letterboxed(&nchw_bf16_img, &expected_bf16_px, "CropOnlyNchw BF16");
    assert_letterboxed(&nchw_f32_img, &expected_f32_px, "CropOnlyNchw F32");
}

/// Tiny WanVSR matching all real layers (time_embedder, time_proj, text_embedder, scale_shift_table,
/// patch_embedding, lq_proj, block attn1/attn2/ffn, proj_out, FP32 noise - velocity).
fn small_wan(num_layers: usize) -> WanVsrConfig {
    let cfg = WanVsrConfig {
        dim: 64,
        num_heads: 2,
        head_dim: 32,
        ffn_dim: 128,
        num_layers,
        in_channels: 8,
        out_channels: 8,
        text_dim: 64,
        text_tokens: 4,
        freq_dim: 16,
        patch_size: [1, 2, 2],
        eps: 1e-6,
        lq_proj_hidden_dim1: 32,
        lq_proj_hidden_dim2: 64,
        rope_spans: [12, 10, 10],
        window_size: [4, 4],
        ring_keyframes: 4,
        temporal_rope_training_frames: 8,
        fixed_timestep: 1000.0,
    };
    cfg.validate().unwrap();
    cfg
}

/// Its static prompt, and one keyframe of 64 x 64 that has none before it.
fn small_wan_graphs(cfg: &WanVsrConfig, weights: &dyn WeightResolver) -> [strassen::OpGraph; 2] {
    let (batch, lh, lw, ph, pw) = (1usize, 4usize, 4usize, 2usize, 2usize);
    let seq = ph * pw;
    let static_inputs = [(
        "steps",
        TensorDesc::contiguous(vec![1, 1, cfg.freq_dim], DType::F32),
    )];
    let step_inputs = [
        ("upsampled", TensorDesc::new(vec![batch, 3, lh * 16, lw * 16], DType::Bf16, Layout::Nchw)),
        ("noise", TensorDesc::new(vec![batch, cfg.in_channels, lh, lw], DType::F32, Layout::Nchw)),
        ("out_mod2", TensorDesc::contiguous(vec![1, 2, cfg.dim], DType::F32)),
        ("mod6", TensorDesc::contiguous(vec![1, 6, cfg.dim], DType::F32)),
        ("cross_k", TensorDesc::new(vec![batch, cfg.text_tokens, cfg.num_heads, cfg.head_dim], DType::Bf16, Layout::Bshd)),
        ("cross_v", TensorDesc::new(vec![batch, cfg.text_tokens, cfg.num_heads, cfg.head_dim], DType::Bf16, Layout::Bshd)),
        ("cos", TensorDesc::contiguous(vec![seq, cfg.head_dim / 2], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![seq, cfg.head_dim / 2], DType::F32)),
    ];
    let prompt = Ops::record_multi(&static_inputs, weights, |ops, xs| {
        wan_static_prompt_ops(ops, xs[0], cfg, batch, DType::Bf16)
    });
    let step = Ops::record(&step_inputs, weights, |ops, xs| {
        let mut x = wan_input_embed_ops(ops, xs[0], xs[1], cfg, batch, lh, lw, ph, pw)?;
        for i in 0..cfg.num_layers {
            (x, _, _) = wan_block_ops(
                ops, i, x, xs[3], xs[4], xs[5], &[], 1, 0, xs[6], xs[7], xs[6], xs[7], cfg, batch, ph, pw,
            )?;
        }
        wan_output_head_ops(ops, x, xs[2], xs[1], cfg, batch, lh, lw, ph, pw)
    });
    [prompt.expect("static prompt graph"), step.expect("step graph")]
}

/// The key, shape and dtype of each of its weights.
fn small_wan_weights(cfg: &WanVsrConfig) -> Vec<(String, Vec<usize>, DType)> {
    use strassen::author::{ProbeWeightResolver, derive_manifest_from_graph};
    let mut all = Vec::new();
    for graph in small_wan_graphs(cfg, &ProbeWeightResolver) {
        for w in derive_manifest_from_graph(&graph, |_| false).unwrap().weights {
            let shape = match w.key.as_str() {
                "lq_proj.norm1.weight" | "lq_proj.norm2.weight" => vec![w.shape[0], 1, 1],
                _ => w.shape.as_slice().to_vec(),
            };
            let dtype = WanVsrConfig::dense_weight_dtype(&w.key);
            all.push((w.key, shape, dtype));
        }
    }
    all
}

#[test]
fn a_keyframe_is_the_same_wherever_the_earlier_ones_lie() {
    let cfg = small_wan(2);
    let wave = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * 7 + seed * 13) % 23) as f32 * 0.04 - 0.44).collect()
    };
    let store = CheckpointWeightStore::new();
    for (i, (key, shape, dtype)) in small_wan_weights(&cfg).into_iter().enumerate() {
        let values = HostTensor::from_f32_as(&wave(shape.iter().product(), i), shape, dtype).unwrap();
        store.insert_tensor(WAN_COMPONENT_NAME, key, &values).unwrap();
    }
    let store = Arc::new(store);
    // Two more than are kept, so that each block's oldest is written over twice. `in_ram` layers have room in RAM.
    let made = |mode, in_ram: Option<usize>| {
        let mut host = HostAuthorSession::open_for_cpu_test(Engine::cpu(SmArch::Sm120), None, Arc::clone(&store)).unwrap();
        let mut harness = LocalRunHarness::new();
        let cfg = cfg.clone();
        let made: (Vec<Vec<f32>>, (usize, usize)) = host
            .run_request(&mut harness.env(), 1, move |req| {
                Box::pin(async move {
                    let prompt = wan_precompute_static_prompt(req, &cfg, 1, DType::Bf16).await?;
                    let mut ring = WanKvRing::new(req, &cfg, mode)?;
                    if let Some(layers) = in_ram {
                        let bytes = (layers * 4 * cfg.dim * 2) as u64;
                        ring.in_ram = Some(req.create_kv_cache(WanKvRing::places(&cfg).with_host_budget(bytes))?);
                    }
                    let mut made = Vec::new();
                    for f in 0..6 {
                        let frame = HostTensor::from_f32_as(&wave(3 * 64 * 64, f), [1, 3, 64, 64], DType::Bf16)?;
                        let noise = HostTensor::from_f32(&wave(8 * 4 * 4, f + 6), [1, 8, 4, 4])?;
                        let frame = req.import(frame.with_layout(Layout::Nchw)).await?;
                        let noise = req.import(noise.with_layout(Layout::Nchw)).await?;
                        let latent = wan_keyframe_forward(req, &cfg, &prompt, &frame, &noise, &mut ring).await?;
                        made.push(req.readback(&latent).await?.to_f32()?);
                    }
                    let in_ram = ring.in_ram.as_ref().map_or(Ok(0), |cache| cache.stats().map(|s| s.host_layers))?;
                    Ok((made, (in_ram, ring.on_card.len())))
                })
            })
            .unwrap();
        made
    };
    let (on_card, _) = made(WanKvRingStorageMode::GpuResident, None);
    assert!(on_card.iter().flatten().all(|x| x.is_finite()) && on_card[4] != on_card[5]);
    for (in_ram, places) in [(None, (6, 0)), (Some(4), (4, 2)), (Some(0), (0, 6))] {
        let (streamed, lay) = made(WanKvRingStorageMode::HostStreamed, in_ram);
        assert_eq!(lay, places);
        assert_eq!(streamed, on_card, "{places:?} in RAM and on the card");
    }
}

#[test]
fn wan_fp32_time_embedder_scale_shift_table_and_noise_sub_bind_on_sm89_and_sm120() {
    use strassen::author::{MemoryWeightResolver, WeightSlot};
    use strassen::exec::{
        ExecTarget, HardwareBudget, WeightEncoding, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    let cfg = small_wan(1);

    // Verify dense_weight_dtype protects time_embedder, time_proj, and scale_shift_table in F32.
    for f32_key in [
        "condition_embedder.time_embedder.linear_1.weight",
        "condition_embedder.time_embedder.linear_2.bias",
        "condition_embedder.time_proj.weight",
        "scale_shift_table",
        "blocks.0.scale_shift_table",
    ] {
        assert_eq!(WanVsrConfig::dense_weight_dtype(f32_key), DType::F32, "{f32_key}");
    }
    for bf16_key in [
        "blocks.0.attn1.to_q.weight",
        "blocks.0.ffn.net.0.proj.weight",
        "condition_embedder.text_embedder.linear_1.weight",
        "proj_out.weight",
    ] {
        assert_eq!(WanVsrConfig::dense_weight_dtype(bf16_key), DType::Bf16, "{bf16_key}");
    }

    let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
    for (key, shape, dtype) in small_wan_weights(&cfg) {
        let enc = if dtype == DType::F32 { WeightEncoding::F32 } else { WeightEncoding::Bf16 };
        resolver.insert_shaped(WeightSlot::DEFAULT, key, shape, enc).unwrap();
    }

    let [g_static, g_step] = small_wan_graphs(&cfg, &resolver);
    // Outputs: [out_mod2 (F32), ck (BF16), cv (BF16), mod6 (F32)].
    assert_eq!(g_static.value_desc(g_static.outputs[0]).unwrap().dtype, DType::F32);
    assert_eq!(g_static.value_desc(g_static.outputs[3]).unwrap().dtype, DType::F32);
    assert_eq!(g_step.value_desc(g_step.outputs[0]).unwrap().dtype, DType::Bf16);

    let budget = HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    for (label, g) in [("wan_static_fp32", &g_static), ("wan_step_fp32", &g_step)] {
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let ladder = compile_plan_ladder_prepared(g, target, &budget, |_, _| Ok(4 << 20))
                .unwrap_or_else(|e| panic!("plan {label} on {target}: {e}"));
            let plans = ladder.plans().unwrap();
            assert!(!plans.is_empty());
            for plan in plans {
                bind_cuda_plan(g, plan)
                    .unwrap_or_else(|e| panic!("bind {label} on {target}: {e}"));
            }
        }
    }
}

#[test]
fn mp4_ftyp_header_and_odd_bypass_padding_guards() {
    use crate::entrypoints::{has_mp4_ftyp_header, pad_odd_bypass_rgb8};

    // Standard MP4 headers (`isom`, `mp42`, `M4V `, and compatible-brand `mp41`) pass.
    let ftyp = |major: &[u8; 4], compat: &[u8; 4]| -> Vec<u8> {
        let mut h = Vec::with_capacity(24);
        h.extend_from_slice(&24u32.to_be_bytes());
        h.extend_from_slice(b"ftyp");
        h.extend_from_slice(major);
        h.extend_from_slice(&0u32.to_be_bytes());
        h.extend_from_slice(compat);
        h.extend_from_slice(b"avc1");
        h
    };
    assert!(has_mp4_ftyp_header(&ftyp(b"isom", b"iso2")));
    assert!(has_mp4_ftyp_header(&ftyp(b"mp42", b"isom")));
    assert!(has_mp4_ftyp_header(&ftyp(b"M4V ", b"mp42")));
    assert!(has_mp4_ftyp_header(&ftyp(b"dash", b"mp41")));

    // Non-MP4 containers (EBML WebM/MKV, QuickTime `qt  `, RIFF/AVI, truncated) are rejected.
    assert!(!has_mp4_ftyp_header(&[0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81, 0, 0, 0, 0, 0, 0, 0, 0]));
    assert!(!has_mp4_ftyp_header(&ftyp(b"qt  ", b"qt  ")));
    assert!(!has_mp4_ftyp_header(&ftyp(b"qt  ", b"isom")));
    assert!(!has_mp4_ftyp_header(b"RIFF\x24\x00\x00\x00AVI LIST\x00\x00\x00\x00"));
    assert!(!has_mp4_ftyp_header(b"short"));

    // Odd-dimension re-encode fallback pads symmetrically to even H.264 dimensions.
    let odd_rgb = vec![
        10, 20, 30, 40, 50, 60, 70, 80, 90,
        11, 21, 31, 41, 51, 61, 71, 81, 91,
        12, 22, 32, 42, 52, 62, 72, 82, 92,
    ];
    let padded = pad_odd_bypass_rgb8(odd_rgb, 3, 3, 4, 4).unwrap();
    assert_eq!(padded.len(), 4 * 4 * 3);
    // Rightmost column replicates x=2, bottom row replicates y=2.
    let px = |x: usize, y: usize| &padded[(y * 4 + x) * 3..(y * 4 + x + 1) * 3];
    assert_eq!(px(3, 0), &[70, 80, 90]);
    assert_eq!(px(3, 3), &[72, 82, 92]);
}

#[test]
fn bypass_streams_staged_container_untouched_including_odd_dimensions() {
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs, StagedMedia};
    use crate::entrypoints::try_bypass_staged_video;

    if !strassen_media::mux::ffmpeg_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();

    // Generate even 1920x1080 MP4, odd 1921x1080 yuv444p MP4, below-target 640x360 MP4,
    // and non-MP4 1920x1080 containers (QuickTime `.mov` + MKV/EBML) to verify container gating.
    let even_mp4 = dir.path().join("even_1080p.mp4");
    let odd_mp4 = dir.path().join("odd_1921x1080.mp4");
    let small_mp4 = dir.path().join("small_480p.mp4");
    let qt_mov = dir.path().join("quicktime_1080p.mov");
    let ebml_mkv = dir.path().join("ebml_1080p.mkv");
    for (path, size, pix_fmt) in [
        (&even_mp4, "1920x1080", "yuv420p"),
        (&odd_mp4, "1921x1080", "yuv444p"),
        (&small_mp4, "640x360", "yuv420p"),
        (&qt_mov, "1920x1080", "yuv420p"),
        (&ebml_mkv, "1920x1080", "yuv420p"),
    ] {
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v", "error", "-y", "-f", "lavfi", "-i",
                &format!("testsrc=s={size}:r=24:d=0.125"),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", pix_fmt,
            ])
            .arg(path)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg failed generating {}", path.display());
    }

    let make_staged = |id: &str, path: &std::path::Path| -> StagedMedia {
        let mut media = StagedMedia::new(id).unwrap();
        let mut inputs = StagedInputs::new();
        inputs.insert(ResolvedStagedMedia::from_path(
            id,
            MediaKind::Video,
            path.to_path_buf(),
        ));
        media.resolve(id, MediaKind::Video, &inputs).unwrap();
        media
    };

    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    let eng = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_for_cpu_test(Arc::clone(&eng), None, store).unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
    let mut env = harness.env();

    // 1. Even 1920x1080 and odd 1921x1080 both bypass losslessly with byte-identical container output.
    for (label, path, expected_w, expected_h) in [
        ("even_1080p", &even_mp4, 1920u32, 1080u32),
        ("odd_1921x1080", &odd_mp4, 1921u32, 1080u32),
    ] {
        let orig_bytes = std::fs::read(path).unwrap();
        let staged = make_staged(label, path);
        let opts = UpscaleOptions {
            resolution: ResolutionTier::R1080p,
            aspect_ratio: None,
            ..UpscaleOptions::default()
        };
        let vid = host
            .run_request(&mut env, 1, move |req| {
                Box::pin(async move { try_bypass_staged_video(req, &staged, &opts, 42) })
            })
            .unwrap()
            .unwrap_or_else(|| panic!("{label} should trigger lossless bypass"));
        assert_eq!(vid.width(), expected_w, "{label} width");
        assert_eq!(vid.height(), expected_h, "{label} height");
        assert!(vid.frame_count() >= 1, "{label} frame_count");
        let emitted = host
            .artifact_store()
            .lock()
            .unwrap()
            .resolve_video_encoded_bytes(&vid)
            .unwrap()
            .to_vec();
        assert_eq!(
            emitted, orig_bytes,
            "{label} bypass output must be byte-for-byte identical to staged input"
        );
    }

    // 2. Below-target 640x360 returns None so normal RelayVSR upscaling runs.
    let small_staged = make_staged("small", &small_mp4);
    let opts = UpscaleOptions::default();
    let non_bypass = host
        .run_request(&mut env, 1, move |req| {
            Box::pin(async move { try_bypass_staged_video(req, &small_staged, &opts, 42) })
        })
        .unwrap();
    assert!(non_bypass.is_none(), "640x360 must not bypass 1080p upscale");

    // 3. Non-MP4 containers (QuickTime `.mov` `qt  ` and EBML `.mkv`) MUST NOT raw-bypass under
    //    `media_type = "video/mp4"` — they return `None` so the caller transcodes cleanly to MP4.
    for (label, path) in [("quicktime_mov", &qt_mov), ("ebml_mkv", &ebml_mkv)] {
        let staged = make_staged(label, path);
        let opts = UpscaleOptions::default();
        let res = host
            .run_request(&mut env, 1, move |req| {
                Box::pin(async move { try_bypass_staged_video(req, &staged, &opts, 42) })
            })
            .unwrap();
        assert!(
            res.is_none(),
            "{label} must not raw-bypass as video/mp4"
        );
    }
}
