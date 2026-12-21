use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use strassen::DType;
use strassen::author::encode_f32_slice;
use strassen::engine::Engine;
use strassen::exec::{ExecBackend, HardwareBudget};
use strassen::{DitArchitecture, QuantLane, SmArch};
use tensorfs::format::{Body, ClassRef, Component, Dtype, Location, Tensor as TfsTensor};

use crate::camera::{
    CameraExtrinsics, CameraPreset, CameraTrajectory, WasdCameraInput, normalize_camera_extrinsics,
    pack_extrinsics_to_latent_frames, scale_so3_rotation_matrix, so3_log,
};
use crate::config::{
    DecoderKind, HY_NOMAS_CACHE_NOISE_SIGMA, HY_NOMAS_DEFAULT_FRAMES, HY_NOMAS_DEFAULT_HEIGHT,
    HY_NOMAS_DEFAULT_WIDTH, HY_NOMAS_EXPECTED_DCAE_V_DECODER_TENSORS,
    HY_NOMAS_EXPECTED_DCAE_V_ENCODER_TENSORS, HY_NOMAS_EXPECTED_DCAE_V_TENSORS,
    HY_NOMAS_EXPECTED_DIT_TENSORS, HY_NOMAS_EXPECTED_PIXELUMM_TENSORS, HY_NOMAS_FLOW_SHIFT,
    HY_NOMAS_PAST_FRAMES, HY_NOMAS_ROTATION_SCALE, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA,
    HyNomasActionSpan, HyNomasConfig, HyNomasModel, HyNomasPromptSpec, HyNomasTurnMemoryRequest,
    estimate_hy_nomas_memory_breakdown, estimate_hy_nomas_resident_weight_floor_bytes,
    hy_nomas_distilled_sigmas, hy_nomas_format_json_prompt, hy_nomas_format_qwen_prompt,
    hy_nomas_persistent_kv_gpu_bytes, hy_nomas_persistent_kv_host_bytes,
    looks_like_hy_nomas_component, plan_hy_nomas_kv_admission,
};
use crate::dcae_v::{DcaeV, DcaeVConfig, DcaeVTileConfig, derive_dcae_v_manifest};
use crate::dit::{HyNomasDiT, HyNomasForwardInput, default_hw_budget};
use crate::kv_cache::{
    HyNomasKvCache, Int8QuantizedKv, KvCacheConfig, KvStorageDtype, apply_cache_noise_f32,
    temporal_context_frame_indices,
};
use crate::pipeline::{
    HyNomasCallback, HyNomasConditioning, HyNomasPipeline, HyNomasTurnParams, HyNomasVideoDecoder,
};
use crate::pixelumm::{
    PixelUmmConfig, PixelUmmDecoder, PixelUmmTileLayout, apply_split_fp32_qk_norm_and_mrope_cpu_ref,
    compute_sensenova_mrope_tables, derive_pixelumm_manifest, pixelumm_cosine_blend_weight,
    pixelumm_patchify_f32, pixelumm_unpatchify_f32,
};

const HY_NOMAS_FAMILY_JSON: &str = include_str!("../../../tensorfs-tools/families/hy-nomas.json");

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn manifest_bijection_2268_dit_340_dcaev_and_476_pixelumm() {
    let fam: serde_json::Value = serde_json::from_str(HY_NOMAS_FAMILY_JSON).unwrap();

    // 1. DiT 2,268-tensor exact bijection against hy-nomas.json.
    let model = HyNomasModel::canonical();
    assert_eq!(model.family(), "hy-nomas");
    assert_eq!(model.config.decoder_kind, DecoderKind::PixelUmm);
    assert!(DecoderKind::DcAeV.is_commercial_clean());
    assert!(!DecoderKind::PixelUmm.is_commercial_clean());

    let dit_expected = model.expected_tensors();
    assert_eq!(dit_expected.len(), HY_NOMAS_EXPECTED_DIT_TENSORS);
    assert_eq!(model.block_groups().len(), 1 + 54);

    let fam_dit: BTreeMap<String, Vec<u64>> = fam["components"]["transformer"]["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let k = entry[0].as_str().unwrap().to_owned();
            let s: Vec<u64> = entry[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap())
                .collect();
            (k, s)
        })
        .collect();
    assert_eq!(fam_dit.len(), HY_NOMAS_EXPECTED_DIT_TENSORS);
    let our_dit: BTreeMap<String, Vec<u64>> = dit_expected
        .iter()
        .map(|t| (t.key.clone(), t.shape.clone()))
        .collect();
    assert_eq!(our_dit, fam_dit, "HyNomasDiT manifest must match hy-nomas.json 2,268/2,268");

    // Verify component detection & config inference.
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.42.0.dev0", "HyNomasTransformer3DModel"),
        config: serde_json::Map::new(),
        tensors: dit_expected
            .into_iter()
            .map(|t| TfsTensor {
                key: t.key,
                dtype: Dtype::BF16,
                shape: t.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 16,
                }),
            })
            .collect(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert!(looks_like_hy_nomas_component(&comp));
    assert_eq!(
        HyNomasModel::from_component(&comp).unwrap().config,
        HyNomasConfig::canonical()
    );

    // 2. DC-AE-V 340-tensor exact bijection (169 encoder + 171 decoder).
    let our_vae: BTreeMap<String, Vec<u64>> = derive_dcae_v_manifest(&DcaeVConfig::f32t4c32())
        .unwrap()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    let fam_vae: BTreeMap<String, Vec<u64>> = fam["components"]["vae"]["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let k = entry[0].as_str().unwrap().to_owned();
            let s: Vec<u64> = entry[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap())
                .collect();
            (k, s)
        })
        .collect();
    assert_eq!(our_vae.len(), HY_NOMAS_EXPECTED_DCAE_V_TENSORS);
    assert_eq!(
        our_vae.keys().filter(|k| k.starts_with("encoder.")).count(),
        HY_NOMAS_EXPECTED_DCAE_V_ENCODER_TENSORS
    );
    assert_eq!(
        our_vae.keys().filter(|k| k.starts_with("decoder.")).count(),
        HY_NOMAS_EXPECTED_DCAE_V_DECODER_TENSORS
    );
    assert_eq!(our_vae, fam_vae, "DC-AE-V manifest must match hy-nomas.json 340/340");

    // 3. Default PixelUMM 476-tensor exact bijection.
    let our_px: BTreeMap<String, Vec<u64>> = derive_pixelumm_manifest(&PixelUmmConfig::qwen3_8b())
        .unwrap()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    let fam_px: BTreeMap<String, Vec<u64>> = fam["components"]["decoder"]["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let k = entry[0].as_str().unwrap().to_owned();
            let s: Vec<u64> = entry[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap())
                .collect();
            (k, s)
        })
        .collect();
    assert_eq!(our_px.len(), HY_NOMAS_EXPECTED_PIXELUMM_TENSORS);
    assert_eq!(our_px, fam_px, "PixelUMM manifest must match hy-nomas.json 476/476");

    // 4. Distilled 8-step Euler schedule (`shift = 5.0`).
    let sigmas = hy_nomas_distilled_sigmas(8, HY_NOMAS_FLOW_SHIFT);
    assert_eq!(sigmas.len(), 9);
    assert!((sigmas[0] - 1.0).abs() < 1e-6);
    assert!((sigmas[1] - 0.9722222).abs() < 1e-4);
    assert!((sigmas[4] - 0.8333333).abs() < 1e-4);
    assert!((sigmas[7] - 0.4166667).abs() < 1e-4);
    assert_eq!(sigmas[8], 0.0);
}

#[test]
fn prompt_json_and_qwen_template_multi_turn() {
    let spec = HyNomasPromptSpec {
        style: Some("cinematic 35mm".into()),
        perspective_view: Some("first-person".into()),
        subject_list: vec!["cyberpunk alley".into()],
        description: "Walking through a neon-lit rain alley.".into(),
        contained_actions: vec![HyNomasActionSpan {
            start_time: 0.0,
            end_time: 5.0,
            action_description: "Camera moves forward steadily.".into(),
        }],
    };
    let t0 = hy_nomas_format_json_prompt(&spec, 0, true);
    assert!(t0.contains("visual_description_long"));
    assert!(t0.contains("\"Style\":\"cinematic 35mm\""));
    assert!(t0.contains("contained_actions"));

    let t1 = hy_nomas_format_json_prompt(&spec, 1, true);
    assert!(t1.contains("description_change"));
    assert!(!t1.contains("\"Style\""));

    let qwen = hy_nomas_format_qwen_prompt("A coastal road at sunset", 0, true);
    assert!(qwen.starts_with("<|im_start|>system\n"));
    assert!(qwen.contains("<|im_start|>user\n"));
    assert!(qwen.contains("visual_description_long"));
}

#[test]
fn se3_camera_normalization_rotation_scale_2_5x_and_packing() {
    let theta_deg = 10.0_f64;
    let pose = CameraExtrinsics::from_euler_xyz_t(0.0, theta_deg.to_radians(), 0.0, [0.0; 3]);
    let scaled_r = scale_so3_rotation_matrix(pose.rotation(), HY_NOMAS_ROTATION_SCALE);
    let rv = so3_log(scaled_r);
    let angle = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
    assert!(
        (angle - (theta_deg * 2.5).to_radians()).abs() < 1e-9,
        "SO(3) angle should scale by 2.5x: got {angle} rad",
    );

    let raw = vec![
        CameraExtrinsics::from_euler_xyz_t(0.0, 0.2, 0.0, [5.0, 1.0, -2.0]),
        CameraExtrinsics::from_euler_xyz_t(0.0, 0.25, 0.0, [5.0, 1.0, 0.0]),
        CameraExtrinsics::from_euler_xyz_t(0.0, 0.30, 0.0, [5.0, 1.0, 4.0]),
    ];
    let norm = normalize_camera_extrinsics(&raw, 1.0, HY_NOMAS_ROTATION_SCALE).unwrap();
    assert_eq!(norm.len(), 3);
    assert_eq!(norm[0], CameraExtrinsics::identity());
    let max_disp = norm
        .iter()
        .map(|p| {
            let t = p.translation();
            (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
        })
        .fold(0.0_f64, f64::max);
    assert!((max_disp - 1.0).abs() < 1e-9);
    let rv1 = so3_log(norm[1].rotation());
    let ang1 = (rv1[0] * rv1[0] + rv1[1] * rv1[1] + rv1[2] * rv1[2]).sqrt();
    assert!((ang1 - 0.125).abs() < 1e-6, "expected 0.125 rad, got {ang1}");

    let poses5 = CameraPreset::OrbitLeft.generate_poses(5, 24.0);
    let norm5 = normalize_camera_extrinsics(&poses5, 1.0, HY_NOMAS_ROTATION_SCALE).unwrap();
    let (packed, t_lat) = pack_extrinsics_to_latent_frames(&norm5).unwrap();
    assert_eq!(t_lat, 2);
    assert_eq!(packed.len(), 128);
    for pad_i in 0..3 {
        assert_eq!(&packed[pad_i * 16..(pad_i + 1) * 16], &norm5[0].m.map(|v| v as f32));
    }

    for preset in [
        CameraPreset::Static,
        CameraPreset::PanLeft,
        CameraPreset::PanRight,
        CameraPreset::TiltUp,
        CameraPreset::TiltDown,
        CameraPreset::DollyIn,
        CameraPreset::DollyOut,
        CameraPreset::TruckLeft,
        CameraPreset::TruckRight,
        CameraPreset::OrbitLeft,
        CameraPreset::OrbitRight,
    ] {
        let traj = CameraTrajectory::Preset { preset };
        assert_eq!(traj.resolve_poses(12, 24.0).unwrap().unwrap().len(), 12);
    }
    let wasd = CameraTrajectory::Wasd {
        input: WasdCameraInput {
            forward: 0.5,
            right: -0.2,
            up: 0.1,
            yaw_deg_per_sec: 15.0,
            pitch_deg_per_sec: -5.0,
        },
    };
    assert_eq!(wasd.resolve_poses(12, 24.0).unwrap().unwrap().len(), 12);
}

#[test]
fn kv_cache_int8_quant_temporal_context_swa_rollback_and_action_tail_hiding() {
    let small = temporal_context_frame_indices(10, HY_NOMAS_PAST_FRAMES, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA);
    assert_eq!(small, (0..10).collect::<Vec<_>>());

    let ev = temporal_context_frame_indices(60, HY_NOMAS_PAST_FRAMES, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA);
    assert_eq!(ev.len(), 18);
    assert_eq!(ev[0], 0, "must retain anchor frame 0");
    assert_eq!(*ev.last().unwrap(), 59, "must retain newest frame T-1");
    for w in ev.windows(2) {
        assert!(w[0] < w[1], "selected frame indices must be strictly increasing");
    }
    let early_gap = ev[1] - ev[0];
    let late_gap = ev[17] - ev[16];
    assert!(late_gap <= early_gap, "gamma=2.0 must concentrate density on recent frames");

    let vals = deterministic_vec(6 * 4 * 16, 123, 2.0);
    let q = Int8QuantizedKv::quantize(&vals, 1, 6, 4, 16).unwrap();
    let dq = q.dequantize();
    let max_err = vals
        .iter()
        .zip(dq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 0.02, "INT8 KV max dequant error too large: {max_err}");
    assert!(q.byte_size() < vals.len() * 2, "INT8 KV must be smaller than BF16");

    for storage in [KvStorageDtype::Float, KvStorageDtype::Int8] {
        let kv_cfg = KvCacheConfig {
            num_layers: 2,
            num_heads: 2,
            head_dim: 8,
            past_frames: 4,
            temporal_context_gamma: 2.0,
            storage,
            cross_segment_text_head_only: true,
            cache_noise_sigma: HY_NOMAS_CACHE_NOISE_SIGMA,
        };
        let mut cache = HyNomasKvCache::new(kv_cfg, 1).unwrap();

        for turn in 0..3 {
            let seq_len = 2 * 4 + 5;
            for l in 0..2 {
                let kv_data = deterministic_vec(seq_len * 2 * 8, 1000 + (turn * 10 + l) as u64, 1.0);
                cache
                    .stage_layer_kv_f32(l, kv_data.clone(), kv_data, [1, seq_len, 2, 8])
                    .unwrap();
            }
            cache
                .commit_staged_segment(2, 4, 5, 3, None, DType::F32)
                .unwrap();
        }
        assert_eq!(cache.global_frame_counter(), 6);
        assert_eq!(cache.committed_turns(), 3);
        assert_eq!(cache.active_frame_ids().len(), 4);
        assert_eq!(cache.active_frame_ids()[0], 0);
        assert_eq!(*cache.active_frame_ids().last().unwrap(), 5);

        let retained_segs: BTreeSet<usize> = cache
            .active_frame_ids()
            .iter()
            .map(|&f| f / 2)
            .collect();
        let expected_active_tokens = 4 * 4 + retained_segs.len() * 3;
        assert_eq!(cache.active_token_len(), expected_active_tokens);

        let (kh, vh) = cache
            .read_layer_history_bytes(0, DType::F32)
            .unwrap()
            .unwrap();
        assert_eq!(kh.len(), expected_active_tokens * 2 * 8 * 4);
        assert_eq!(vh.len(), expected_active_tokens * 2 * 8 * 4);

        assert!(cache.rollback_last_turn(DType::F32).unwrap());
        assert_eq!(cache.committed_turns(), 2);
        assert_eq!(cache.global_frame_counter(), 4);
        assert_eq!(cache.active_token_len(), 4 * 4 + 2 * 3);
    }

    let x0 = vec![1.0_f32; 8];
    let eps = vec![0.0_f32; 8];
    let noised = apply_cache_noise_f32(&x0, &eps, HY_NOMAS_CACHE_NOISE_SIGMA).unwrap();
    assert!((noised[0] - (1.0 - HY_NOMAS_CACHE_NOISE_SIGMA)).abs() < 1e-6);
}

#[test]
fn dit_forward_camera_rope_shift_warm_plan_cache_and_oom_stepdown() {
    let cfg = HyNomasConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm80);
    let budget = default_hw_budget(&engine, None, None);
    let mut dit = HyNomasDiT::synthetic(Arc::clone(&engine), cfg.clone(), 777, DType::F32, budget).unwrap();

    let lat = deterministic_vec(4 * 2 * 2 * 2, 11, 0.5);
    let txt = deterministic_vec(5 * cfg.text_embed_dim, 22, 0.5);
    let cam = deterministic_vec(2 * 64, 33, 0.5);

    // 1. Forward without camera vs with camera must differ (proves ActionModule runs cleanly).
    let out_no_cam = dit
        .forward(
            &HyNomasForwardInput {
                latents_f32: &lat,
                latent_shape: [1, 4, 2, 2, 2],
                text_hidden_states_f32: &txt,
                text_shape: [1, 5, cfg.text_embed_dim],
                timesteps: &[500.0],
                camera_extrinsics_f32: None,
                global_frame_counter: 0,
                update_cache: false,
                step_idx: 0,
                total_steps: 2,
            },
            None,
        )
        .unwrap();
    assert_eq!(out_no_cam.len(), 4 * 2 * 2 * 2);

    let out_with_cam = dit
        .forward(
            &HyNomasForwardInput {
                latents_f32: &lat,
                latent_shape: [1, 4, 2, 2, 2],
                text_hidden_states_f32: &txt,
                text_shape: [1, 5, cfg.text_embed_dim],
                timesteps: &[500.0],
                camera_extrinsics_f32: Some(&cam),
                global_frame_counter: 0,
                update_cache: false,
                step_idx: 0,
                total_steps: 2,
            },
            None,
        )
        .unwrap();

    // 2. Warm repeat with identical inputs is bit-identical and reuses the cached plan!
    let out_warm = dit
        .forward(
            &HyNomasForwardInput {
                latents_f32: &lat,
                latent_shape: [1, 4, 2, 2, 2],
                text_hidden_states_f32: &txt,
                text_shape: [1, 5, cfg.text_embed_dim],
                timesteps: &[500.0],
                camera_extrinsics_f32: Some(&cam),
                global_frame_counter: 0,
                update_cache: false,
                step_idx: 1,
                total_steps: 2,
            },
            None,
        )
        .unwrap();
    assert_eq!(out_with_cam, out_warm, "warm plan reuse must be bit-identical");

    // 3. Shifted `global_frame_counter = 10` changes 3D RoPE positions.
    let out_shifted = dit
        .forward(
            &HyNomasForwardInput {
                latents_f32: &lat,
                latent_shape: [1, 4, 2, 2, 2],
                text_hidden_states_f32: &txt,
                text_shape: [1, 5, cfg.text_embed_dim],
                timesteps: &[500.0],
                camera_extrinsics_f32: Some(&cam),
                global_frame_counter: 10,
                update_cache: false,
                step_idx: 1,
                total_steps: 2,
            },
            None,
        )
        .unwrap();

    assert!(out_with_cam.iter().all(|v| v.is_finite()));
    let cam_diff = out_no_cam
        .iter()
        .zip(out_with_cam.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let shift_diff = out_with_cam
        .iter()
        .zip(out_shifted.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(cam_diff > 1e-6, "ActionModule must affect output (diff={cam_diff})");
    assert!(shift_diff > 1e-6, "global_frame_counter RoPE shift must affect output (diff={shift_diff})");

    // 4. OOM step-down parity: tight cap stepping down residency tier matches unrestricted tier 0 bit-exact!
    let tight_budget = HardwareBudget {
        usable_vram_bytes: 512 * 1024,
        vram_cap_bytes: Some(256 * 1024),
        pcie_h2d_gbps: 25.0,
        steps: 8,
        block_compute_ms_hint: 5.0,
    };
    let mut dit_tight = HyNomasDiT::synthetic(Arc::clone(&engine), cfg.clone(), 777, DType::F32, tight_budget).unwrap();
    let out_tight = dit_tight
        .forward(
            &HyNomasForwardInput {
                latents_f32: &lat,
                latent_shape: [1, 4, 2, 2, 2],
                text_hidden_states_f32: &txt,
                text_shape: [1, 5, cfg.text_embed_dim],
                timesteps: &[500.0],
                camera_extrinsics_f32: Some(&cam),
                global_frame_counter: 0,
                update_cache: false,
                step_idx: 0,
                total_steps: 2,
            },
            None,
        )
        .unwrap();
    assert_eq!(
        out_with_cam, out_tight,
        "tight residency tier must produce bit-identical output"
    );
    assert_eq!(dit_tight.backend().target(), strassen::exec::ExecTarget::CpuRef);
}

#[test]
fn dcae_v_encode_decode_temporal_and_spatial_tiling() {
    let cfg = DcaeVConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm80);
    let budget = default_hw_budget(&engine, None, None);
    let vae = DcaeV::synthetic_full(Arc::clone(&engine), cfg, 321, DType::F32, budget).unwrap();
    let mut enc = vae.encoder.unwrap();
    let mut dec = vae.decoder.unwrap();

    let vid = deterministic_vec(3 * 4 * 16 * 16, 44, 0.5);
    let (lat, lat_shape) = enc
        .encode_tiled_f32(&vid, [1, 3, 4, 16, 16], DcaeVTileConfig::default())
        .unwrap();
    assert_eq!(lat_shape, [1, 4, 2, 4, 4]);

    let (recon_full, full_shape) = dec
        .decode_f32(&lat, lat_shape, DcaeVTileConfig::default())
        .unwrap();
    assert_eq!(full_shape, [1, 3, 4, 16, 16]);
    assert_eq!(recon_full.len(), 3 * 4 * 16 * 16);

    let (recon_tiled, tiled_shape) = dec
        .decode_f32(
            &lat,
            lat_shape,
            DcaeVTileConfig {
                temporal_tile_latents: 1,
                spatial_tile_latents: Some(2),
                spatial_overlap_latents: 1,
            },
        )
        .unwrap();
    assert_eq!(tiled_shape, [1, 3, 4, 16, 16]);
    assert!(recon_tiled.iter().all(|v| v.is_finite()));

    let ref_img = deterministic_vec(3 * 8 * 8, 55, 0.5);
    let (_, ref_shape) = enc
        .encode_repeated_reference_image_f32(&ref_img, [1, 3, 1, 8, 8], 4, DcaeVTileConfig::default())
        .unwrap();
    assert_eq!(ref_shape, [1, 4, 2, 2, 2]);
}

#[test]
fn pixelumm_split_norm_mrope_3x3_local_attn_and_cosine_temporal_overlap() {
    let cfg = PixelUmmConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm80);
    let budget = default_hw_budget(&engine, None, None);

    // 1. Tubelet patchify/unpatchify exact round-trip.
    let vid_vals = deterministic_vec(3 * 4 * 8 * 8, 99, 1.0);
    let patches = pixelumm_patchify_f32(&vid_vals, [1, 3, 4, 8, 8], cfg.tubelet).unwrap();
    let back = pixelumm_unpatchify_f32(&patches, 1, (2, 4, 4), cfg.tubelet).unwrap();
    assert_eq!(vid_vals, back);

    // 2. Split FP32 QK-norm + SenseNova split-half 3D MRoPE preserves split RMS norm magnitude.
    let (cos, sin) = compute_sensenova_mrope_tables(
        (2, 2, 2),
        cfg.rope_sections(),
        cfg.rope_theta_t,
        cfg.rope_theta_hw,
    );
    let mut q = deterministic_vec(8 * 2 * cfg.head_dim, 501, 2.0);
    let ones = vec![1.0_f32; cfg.head_dim / 2];
    apply_split_fp32_qk_norm_and_mrope_cpu_ref(
        &mut q,
        1,
        8,
        2,
        cfg.head_dim,
        &ones,
        &ones,
        1e-6,
        &cos,
        &sin,
        cfg.rope_sections(),
    );
    let half = cfg.head_dim / 2;
    let rms_t = (q[0..half].iter().map(|v| v * v).sum::<f32>() / (half as f32)).sqrt();
    let rms_hw = (q[half..cfg.head_dim].iter().map(|v| v * v).sum::<f32>() / (half as f32)).sqrt();
    assert!((rms_t - 1.0).abs() < 1e-4, "split t RMSNorm violated: {rms_t}");
    assert!((rms_hw - 1.0).abs() < 1e-4, "split hw RMSNorm violated: {rms_hw}");

    // 3. 3×3 sliding-tile local attention triggers when tiles > 3 and clamps border centers inward.
    let small_layout = PixelUmmTileLayout::build((2, 6, 6), 2);
    assert!(!small_layout.use_local);
    let large_layout = PixelUmmTileLayout::build((2, 8, 8), 2);
    assert!(large_layout.use_local);
    assert_eq!(large_layout.tiles_h, 4);
    assert_eq!(large_layout.tiles_w, 4);
    assert_eq!(large_layout.neighborhood_token_indices[0].len(), 9 * 2 * 4);

    // 4. Cosine temporal overlap blend symmetry.
    let w1 = pixelumm_cosine_blend_weight(1, 5);
    let w3 = pixelumm_cosine_blend_weight(3, 5);
    let w5 = pixelumm_cosine_blend_weight(5, 5);
    assert!((w3 - 0.5).abs() < 1e-6);
    assert!((w1 + w5 - 1.0).abs() < 1e-6);
    assert!(w1 > 0.0 && w1 < w3 && w3 < w5 && w5 < 1.0);

    // 5. End-to-end PixelUMM decode exercising BOTH 3x3 local attention (4x4 tiles) AND cosine overlap!
    let mut decoder =
        PixelUmmDecoder::synthetic(Arc::clone(&engine), cfg, 888, DType::F32, budget).unwrap();
    let lat = deterministic_vec(4 * 6 * 4 * 4, 701, 0.5);
    let out = decoder.decode_f32(&lat, [1, 4, 6, 4, 4]).unwrap();
    assert_eq!(out.len(), 3 * 12 * 16 * 16);
    assert!(out.iter().all(|v| v.is_finite()));
}

struct CountingCallback {
    steps: Vec<(usize, usize)>,
}

impl HyNomasCallback for CountingCallback {
    fn on_step(&mut self, step: usize, total_steps: usize) {
        self.steps.push((step, total_steps));
    }
}

#[test]
fn e2e_multi_turn_t2v_i2v_continuation_default_dcaev_and_optin_pixelumm() {
    let dit_cfg = HyNomasConfig::tiny_test();
    let dcae_cfg = DcaeVConfig::tiny_test();
    let px_cfg = PixelUmmConfig::tiny_test();

    let engine = Engine::cpu(SmArch::Sm80);
    let budget = default_hw_budget(&engine, None, None);

    let dit = HyNomasDiT::synthetic(Arc::clone(&engine), dit_cfg.clone(), 101, DType::F32, budget.clone()).unwrap();
    let dcae = DcaeV::synthetic_full(Arc::clone(&engine), dcae_cfg, 202, DType::F32, budget.clone()).unwrap();

    let mut pipe = HyNomasPipeline::new(
        Arc::clone(&engine),
        dit,
        HyNomasVideoDecoder::DcAeV(dcae.decoder.unwrap()),
        dcae.encoder,
    )
    .with_kv_storage(KvStorageDtype::Int8);

    let mut session = pipe.new_session().unwrap();
    let cond1 = HyNomasConditioning::new(
        deterministic_vec(4 * dit_cfg.text_embed_dim, 1, 0.5),
        4,
        dit_cfg.text_embed_dim,
    )
    .unwrap()
    .with_text_head_len(2);

    let mut cb = CountingCallback { steps: Vec::new() };
    let turn1 = pipe
        .generate_turn(
            &mut session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 2,
                flow_shift: 5.0,
                seed: 42,
                camera: CameraTrajectory::Preset {
                    preset: CameraPreset::DollyIn,
                },
                update_kv_cache: true,
            },
            &cond1,
            Some(&mut cb),
        )
        .unwrap();

    assert_eq!(cb.steps, vec![(1, 2), (2, 2)]);
    assert_eq!(turn1.decoder_kind, DecoderKind::DcAeV);
    assert_eq!(turn1.turn_index, 0);
    assert_eq!(turn1.global_frame_start, 0);
    assert_eq!(turn1.global_frame_end, 2);
    assert_eq!(turn1.rgb_frames.len(), 4 * 8 * 8 * 3);
    assert_eq!(session.committed_turns(), 1);
    assert_eq!(session.global_frame_counter(), 2);

    let cond2 = HyNomasConditioning::new(
        deterministic_vec(3 * dit_cfg.text_embed_dim, 2, 0.5),
        3,
        dit_cfg.text_embed_dim,
    )
    .unwrap();
    let turn2 = pipe
        .generate_turn(
            &mut session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 2,
                flow_shift: 5.0,
                seed: 43,
                camera: CameraTrajectory::Preset {
                    preset: CameraPreset::PanRight,
                },
                update_kv_cache: true,
            },
            &cond2,
            None,
        )
        .unwrap();
    assert_eq!(turn2.turn_index, 1);
    assert_eq!(turn2.global_frame_start, 2);
    assert_eq!(turn2.global_frame_end, 4);
    assert_eq!(session.committed_turns(), 2);
    assert_eq!(session.global_frame_counter(), 4);

    assert!(pipe.rollback_last_turn(&mut session).unwrap());
    assert_eq!(session.committed_turns(), 1);
    assert_eq!(session.global_frame_counter(), 2);

    // 2. I2V reference image seeding -> Turn 1 continuation!
    let mut i2v_session = pipe.new_session().unwrap();
    let ref_rgb = vec![128u8; 8 * 8 * 3];
    let seeded_shape = pipe
        .seed_reference_image(&mut i2v_session, &ref_rgb, 8, 8, 4, &cond1, 99)
        .unwrap();
    assert_eq!(seeded_shape, [1, 4, 2, 2, 2]);
    assert_eq!(i2v_session.committed_turns(), 1);
    assert_eq!(i2v_session.global_frame_counter(), 2);

    let i2v_next = pipe
        .generate_turn(
            &mut i2v_session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 2,
                flow_shift: 5.0,
                seed: 100,
                camera: CameraTrajectory::Preset {
                    preset: CameraPreset::OrbitLeft,
                },
                update_kv_cache: true,
            },
            &cond2,
            None,
        )
        .unwrap();
    assert_eq!(i2v_next.turn_index, 1);
    assert_eq!(i2v_next.global_frame_start, 2);
    assert_eq!(i2v_next.global_frame_end, 4);

    // 3. Default PixelUMM pipeline E2E check.
    let dit2 = HyNomasDiT::synthetic(Arc::clone(&engine), dit_cfg, 101, DType::F32, budget.clone()).unwrap();
    let px_dec = PixelUmmDecoder::synthetic(Arc::clone(&engine), px_cfg, 303, DType::F32, budget).unwrap();
    let mut px_pipe = HyNomasPipeline::new(
        Arc::clone(&engine),
        dit2,
        HyNomasVideoDecoder::PixelUmm(px_dec),
        None,
    );
    let mut px_session = px_pipe.new_session().unwrap();
    let px_res = px_pipe
        .generate_turn(
            &mut px_session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 2,
                flow_shift: 5.0,
                seed: 7,
                camera: CameraTrajectory::None,
                update_kv_cache: true,
            },
            &cond1,
            None,
        )
        .unwrap();
    assert_eq!(px_res.decoder_kind, DecoderKind::PixelUmm);
    assert_eq!(px_res.rgb_frames.len(), 4 * 8 * 8 * 3);
}

#[test]
fn rollback_and_release_gpu_active_bump_generation_and_regenerate_cleanly() {
    let dit_cfg = HyNomasConfig::tiny_test();
    let dcae_cfg = DcaeVConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm80);
    let budget = default_hw_budget(&engine, None, None);

    let dit = HyNomasDiT::synthetic(Arc::clone(&engine), dit_cfg.clone(), 555, DType::F32, budget.clone()).unwrap();
    let mut dcae = DcaeV::synthetic_full(Arc::clone(&engine), dcae_cfg, 666, DType::F32, budget).unwrap();

    let def_tile = DcaeVTileConfig::default();
    assert!(def_tile.temporal_tile_latents <= 4);
    assert!(def_tile.spatial_tile_latents.is_some());

    // Verify DC-AE-V RmsNorm3d handles batch > 1 cleanly.
    {
        let enc = dcae.encoder.as_mut().unwrap();
        let dec = dcae.decoder.as_mut().unwrap();
        let vid_b2 = deterministic_vec(2 * 3 * 4 * 8 * 8, 909, 0.5);
        let (lat_b2, lat_b2_sh) = enc.encode_tiled_f32(&vid_b2, [2, 3, 4, 8, 8], def_tile).unwrap();
        assert_eq!(lat_b2_sh, [2, 4, 2, 2, 2]);
        let (_, dec_b2_sh) = dec.decode_f32(&lat_b2, lat_b2_sh, def_tile).unwrap();
        assert_eq!(dec_b2_sh, [2, 3, 4, 8, 8]);
    }

    let mut pipe = HyNomasPipeline::new(
        Arc::clone(&engine),
        dit,
        HyNomasVideoDecoder::DcAeV(dcae.decoder.unwrap()),
        dcae.encoder,
    )
    .with_kv_storage(KvStorageDtype::Float);

    let mut session = pipe.new_session().unwrap();
    let gen0 = session.kv_cache.buffer_generation();

    let cond1 = HyNomasConditioning::new(
        deterministic_vec(4 * dit_cfg.text_embed_dim, 11, 0.5),
        4,
        dit_cfg.text_embed_dim,
    )
    .unwrap();
    let cond2 = HyNomasConditioning::new(
        deterministic_vec(4 * dit_cfg.text_embed_dim, 22, 0.5),
        4,
        dit_cfg.text_embed_dim,
    )
    .unwrap();

    let _ = pipe
        .generate_turn(
            &mut session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 3,
                flow_shift: 5.0,
                seed: 10,
                camera: CameraTrajectory::Preset {
                    preset: CameraPreset::DollyIn,
                },
                update_kv_cache: true,
            },
            &cond1,
            None,
        )
        .unwrap();
    let gen1 = session.kv_cache.buffer_generation();
    assert!(gen1 > gen0);
    assert!(session.kv_cache.active_storage_bytes() > 0);

    let _ = pipe
        .generate_turn(
            &mut session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 3,
                flow_shift: 5.0,
                seed: 20,
                camera: CameraTrajectory::Preset {
                    preset: CameraPreset::PanLeft,
                },
                update_kv_cache: true,
            },
            &cond2,
            None,
        )
        .unwrap();
    let gen2 = session.kv_cache.buffer_generation();
    assert!(gen2 > gen1);

    assert!(pipe.rollback_last_turn(&mut session).unwrap());
    let gen_rb = session.kv_cache.buffer_generation();
    assert!(gen_rb > gen2);
    assert_eq!(session.committed_turns(), 1);

    let turn2_regen = pipe
        .generate_turn(
            &mut session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 3,
                flow_shift: 5.0,
                seed: 21,
                camera: CameraTrajectory::Preset {
                    preset: CameraPreset::PanRight,
                },
                update_kv_cache: true,
            },
            &cond2,
            None,
        )
        .unwrap();
    assert_eq!(turn2_regen.turn_index, 1);
    assert_eq!(session.committed_turns(), 2);

    let gen_before_rel = session.kv_cache.buffer_generation();
    session.kv_cache.release_gpu_active();
    assert_eq!(session.kv_cache.active_storage_bytes(), 0);
    assert_eq!(session.committed_turns(), 2);
    assert!(session.kv_cache.buffer_generation() > gen_before_rel);

    let turn3 = pipe
        .generate_turn(
            &mut session,
            &HyNomasTurnParams {
                width: 8,
                height: 8,
                num_frames: 4,
                fps: 24.0,
                steps: 3,
                flow_shift: 5.0,
                seed: 30,
                camera: CameraTrajectory::None,
                update_kv_cache: true,
            },
            &cond1,
            None,
        )
        .unwrap();
    assert_eq!(turn3.turn_index, 2);
    assert_eq!(session.committed_turns(), 3);
    assert!(session.kv_cache.active_storage_bytes() > 0);
}

#[test]
fn generate_turn_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};

    let dit_cfg = HyNomasConfig::tiny_test();
    let dcae_cfg = DcaeVConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm80);
    let budget = default_hw_budget(&engine, None, None);

    let dit = HyNomasDiT::synthetic(Arc::clone(&engine), dit_cfg.clone(), 555, DType::F32, budget.clone()).unwrap();
    let dcae = DcaeV::synthetic_full(Arc::clone(&engine), dcae_cfg, 666, DType::F32, budget).unwrap();

    let mut pipe = HyNomasPipeline::new(
        Arc::clone(&engine),
        dit,
        HyNomasVideoDecoder::DcAeV(dcae.decoder.unwrap()),
        dcae.encoder,
    )
    .with_kv_storage(KvStorageDtype::Float);

    let cond = HyNomasConditioning::new(
        deterministic_vec(4 * dit_cfg.text_embed_dim, 11, 0.5),
        4,
        dit_cfg.text_embed_dim,
    )
    .unwrap();
    let params = HyNomasTurnParams {
        width: 8,
        height: 8,
        num_frames: 4,
        fps: 24.0,
        steps: 3,
        flow_shift: 5.0,
        seed: 10,
        camera: CameraTrajectory::None,
        update_kv_cache: true,
    };

    let mut base_session = pipe.new_session().unwrap();
    let base = pipe
        .generate_turn(&mut base_session, &params, &cond, None)
        .unwrap();

    struct YieldTriggerCallback {
        gate: Arc<StepYieldGate>,
        cancel: Arc<AtomicBool>,
        cancel_while_yielded: bool,
        steps_seen: Arc<AtomicUsize>,
        waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>>,
    }

    impl HyNomasCallback for YieldTriggerCallback {
        fn on_step(&mut self, step: usize, _total_steps: usize) {
            self.steps_seen.fetch_add(1, Ordering::Relaxed);
            if step == 1 {
                let handle = self.gate.request_yield();
                let gate = Arc::clone(&self.gate);
                let cancel = Arc::clone(&self.cancel);
                let do_cancel = self.cancel_while_yielded;
                self.waiter = Some(std::thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    if do_cancel {
                        cancel.store(true, Ordering::Release);
                        gate.cancel();
                    }
                    handle.release_yield();
                    outcome
                }));
            }
        }

        fn is_cancelled(&self) -> bool {
            self.cancel.load(Ordering::Acquire)
        }

        fn cancel_token(&self) -> Option<Arc<AtomicBool>> {
            Some(Arc::clone(&self.cancel))
        }

        fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
            Some(Arc::clone(&self.gate))
        }
    }

    let gate = StepYieldGate::new_arc();
    let steps_seen = Arc::new(AtomicUsize::new(0));
    let mut cb_yield = YieldTriggerCallback {
        gate: Arc::clone(&gate),
        cancel: Arc::new(AtomicBool::new(false)),
        cancel_while_yielded: false,
        steps_seen: Arc::clone(&steps_seen),
        waiter: None,
    };
    let mut yield_session = pipe.new_session().unwrap();
    let yielded = pipe
        .generate_turn(&mut yield_session, &params, &cond, Some(&mut cb_yield))
        .unwrap();
    let outcome = cb_yield
        .waiter
        .take()
        .expect("step 1 must spawn yield waiter")
        .join()
        .unwrap();
    assert_eq!(
        outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert_eq!(steps_seen.load(Ordering::Relaxed), 3);
    assert_eq!(gate.stats().yield_count, 1);
    assert_eq!(yielded.latents_f32, base.latents_f32);
    assert_eq!(yielded.rgb_frames, base.rgb_frames);

    let cancel_gate = StepYieldGate::new_arc();
    let cancel_steps = Arc::new(AtomicUsize::new(0));
    let mut cb_cancel = YieldTriggerCallback {
        gate: Arc::clone(&cancel_gate),
        cancel: Arc::new(AtomicBool::new(false)),
        cancel_while_yielded: true,
        steps_seen: Arc::clone(&cancel_steps),
        waiter: None,
    };
    let mut cancel_session = pipe.new_session().unwrap();
    let res = pipe.generate_turn(&mut cancel_session, &params, &cond, Some(&mut cb_cancel));
    assert!(matches!(res, Err(strassen::Error::Cancelled)));
    let cancel_outcome = cb_cancel
        .waiter
        .take()
        .expect("step 1 must spawn cancel waiter")
        .join()
        .unwrap();
    assert_eq!(
        cancel_outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
}

#[test]
fn hy_nomas_54_layer_kv_accounting_first_turn_subsequent_turn_and_decoder_overlap_bf16_vs_int8() {
    let gib = 1024u64 * 1024 * 1024;
    let model = HyNomasModel::canonical();
    let cfg = &model.config;

    let expected_float_kv: u64 = 18 * 22 * 40 * 16 * 128 * 4 * 54;
    let expected_int8_host_kv: u64 = 2 * (18 * 22 * 40) * 16 * (128 + 4) * 54;
    assert_eq!((expected_float_kv, expected_int8_host_kv), (7_007_109_120, 3_613_040_640));
    assert_eq!(hy_nomas_persistent_kv_gpu_bytes(cfg, 1, 18, 704, 1280, 0, KvStorageDtype::Float, DType::Bf16), expected_float_kv);
    assert_eq!(hy_nomas_persistent_kv_gpu_bytes(cfg, 1, 18, 704, 1280, 0, KvStorageDtype::Int8, DType::Bf16), 0);
    assert_eq!(hy_nomas_persistent_kv_host_bytes(cfg, 1, 18, 704, 1280, 0, KvStorageDtype::Int8), expected_int8_host_kv);

    let turn0_float = HyNomasTurnMemoryRequest {
        batch: 1, frames: HY_NOMAS_DEFAULT_FRAMES, height: HY_NOMAS_DEFAULT_HEIGHT, width: HY_NOMAS_DEFAULT_WIDTH,
        text_tokens: 256, committed_history_frames: 0, retained_text_tokens: 0, commit_text_head_tokens: 0,
        kv_storage: KvStorageDtype::Float, decoder: DecoderKind::PixelUmm, active_dtype: DType::Bf16, update_kv_cache: true,
    };
    let bd0 = estimate_hy_nomas_memory_breakdown(cfg, &turn0_float);
    assert_eq!((bd0.persistent_kv_gpu_bytes, bd0.single_layer_kv_staging_bytes), (0, 0));
    assert_eq!(bd0.post_commit_persistent_kv_gpu_bytes, expected_float_kv);
    assert!(bd0.single_layer_scratch_bytes >= gib && bd0.single_layer_scratch_bytes <= 2 * gib);
    assert_eq!(bd0.decode_overlap_peak_gpu_bytes, expected_float_kv + bd0.decoder_working_bytes);
    assert_eq!(bd0.decode_offloaded_peak_gpu_bytes, bd0.decoder_working_bytes);

    let turn1_float = HyNomasTurnMemoryRequest { committed_history_frames: 30, ..turn0_float };
    let bd1_f = estimate_hy_nomas_memory_breakdown(cfg, &turn1_float);
    assert_eq!(bd1_f.persistent_kv_gpu_bytes, expected_float_kv);
    assert_eq!(bd1_f.denoise_peak_gpu_bytes, bd1_f.single_layer_scratch_bytes + expected_float_kv);
    assert!(bd1_f.single_layer_scratch_bytes <= 2 * gib);

    let bd1_i8 = estimate_hy_nomas_memory_breakdown(cfg, &HyNomasTurnMemoryRequest { kv_storage: KvStorageDtype::Int8, ..turn1_float });
    let expected_1layer_hist: u64 = 18 * 22 * 40 * 16 * 128 * 4;
    assert_eq!((bd1_i8.persistent_kv_gpu_bytes, bd1_i8.post_commit_persistent_kv_gpu_bytes), (0, 0));
    assert_eq!((bd1_i8.persistent_kv_host_bytes, bd1_i8.single_layer_kv_staging_bytes), (expected_int8_host_kv, expected_1layer_hist));
    assert!(bd1_i8.denoise_peak_gpu_bytes < 2 * gib && bd1_i8.decode_overlap_peak_gpu_bytes == bd1_i8.decoder_working_bytes);

    let (df, decf) = estimate_hy_nomas_resident_weight_floor_bytes(cfg, DecoderKind::PixelUmm, QuantLane::Int8ConvRot, true);
    let a24 = plan_hy_nomas_kv_admission(cfg, &turn1_float, 24 * gib, df, decf).unwrap();
    assert_eq!((a24.effective_storage, a24.downgraded_to_int8, a24.release_gpu_kv_before_decode), (KvStorageDtype::Float, false, false));
    let a10 = plan_hy_nomas_kv_admission(cfg, &turn1_float, 10 * gib, df, decf).unwrap();
    assert_eq!((a10.effective_storage, a10.downgraded_to_int8, a10.release_gpu_kv_before_decode), (KvStorageDtype::Float, false, true));
    let a8 = plan_hy_nomas_kv_admission(cfg, &turn1_float, 8 * gib, df, decf).unwrap();
    assert_eq!((a8.effective_storage, a8.downgraded_to_int8, a8.release_gpu_kv_before_decode), (KvStorageDtype::Int8, true, false));
    assert!(plan_hy_nomas_kv_admission(cfg, &turn1_float, 2 * gib, df, decf).unwrap_err().is_oom());

    let mut kv = HyNomasKvCache::new(KvCacheConfig::canonical(2, 2, 8), 1).unwrap();
    let gen0 = kv.buffer_generation();
    kv.set_storage(KvStorageDtype::Int8);
    assert_eq!(kv.config().storage, KvStorageDtype::Int8);
    assert!(kv.buffer_generation() > gen0);

    // Unused import guard check via encode_f32_slice round-trip sanity.
    let raw = encode_f32_slice(&[1.0_f32, -0.5], DType::Bf16).unwrap();
    assert_eq!(raw.len(), 4);
}
