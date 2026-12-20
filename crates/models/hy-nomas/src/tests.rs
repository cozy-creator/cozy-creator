use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use strassen::engine::Engine;
use strassen::{QuantLane, SmArch};
use strassen::graph::VmmBudget;
use strassen::weights::CheckpointResolver;
use strassen::plan::DynamicBound;
use strassen::{DenoiseGeometry, DitArchitecture};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::ctx::StepCtx;
use strassen::graph::StepGraph;
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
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
    HY_NOMAS_PAST_FRAMES, HY_NOMAS_ROTATION_SCALE, HY_NOMAS_SPATIAL_COMPRESSION,
    HY_NOMAS_TEMPORAL_COMPRESSION, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA, HyNomasActionSpan,
    HyNomasConfig, HyNomasModel, HyNomasPromptSpec, HyNomasTurnMemoryRequest,
    build_hy_nomas_step_tape, estimate_hy_nomas_memory_breakdown,
    estimate_hy_nomas_resident_weight_floor_bytes, hy_nomas_distilled_sigmas,
    hy_nomas_format_json_prompt, hy_nomas_format_qwen_prompt, hy_nomas_persistent_kv_gpu_bytes,
    hy_nomas_persistent_kv_host_bytes, looks_like_hy_nomas_component, plan_hy_nomas_kv_admission,
};
use crate::dcae_v::{DcaeV, DcaeVConfig, DcaeVTileConfig};
use crate::dit::{HyNomasDiT, HyNomasForwardInput};
use crate::kv_cache::{
    HyNomasKvCache, Int8QuantizedKv, KvCacheConfig, KvStorageDtype, apply_cache_noise_f32,
    temporal_context_frame_indices,
};
use crate::pipeline::{
    HyNomasCallback, HyNomasConditioning, HyNomasPipeline, HyNomasTurnParams, HyNomasVideoDecoder,
};
use crate::pixelumm::{
    PixelUmmConfig, PixelUmmDecoder, PixelUmmTileLayout, apply_split_fp32_qk_norm_and_mrope_cpu_ref,
    compute_sensenova_mrope_tables, pixelumm_cosine_blend_weight, pixelumm_patchify,
    pixelumm_unpatchify,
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

fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn build_synthetic_weights_from_manifest(
    dry: WeightLoader,
    seed: u64,
) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    for (idx, t) in dry.finish_manifest().to_expected_tensors().iter().enumerate() {
        let numel: usize = t.shape.iter().map(|&d| d as usize).product();
        let vals = if t.key.contains("norm") && t.key.ends_with(".weight") {
            vec![1.0_f32; numel]
        } else if t.key.ends_with(".bias") {
            vec![0.0_f32; numel]
        } else {
            deterministic_vec(numel, seed.wrapping_add(idx as u64 * 17), 0.04)
        };
        map.insert(t.key.clone(), make_bf16_bytes(&vals));
    }
    map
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
    let dcae_dry = WeightLoader::manifest();
    let _ = DcaeV::load_full(&DcaeVConfig::f32t4c32(), &dcae_dry).unwrap();
    let our_vae: BTreeMap<String, Vec<u64>> = dcae_dry
        .finish_manifest()
        .to_expected_tensors()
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
    let px_dry = WeightLoader::manifest();
    let _ = PixelUmmDecoder::load(&PixelUmmConfig::qwen3_8b(), &px_dry).unwrap();
    let our_px: BTreeMap<String, Vec<u64>> = px_dry
        .finish_manifest()
        .to_expected_tensors()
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

    // 4. Distilled 8-step Euler schedule (`shift = 5.0`) + block_graph_spec.
    let sigmas = hy_nomas_distilled_sigmas(8, HY_NOMAS_FLOW_SHIFT);
    assert_eq!(sigmas.len(), 9);
    assert!((sigmas[0] - 1.0).abs() < 1e-6);
    assert!((sigmas[1] - 0.9722222).abs() < 1e-4);
    assert!((sigmas[4] - 0.8333333).abs() < 1e-4);
    assert!((sigmas[7] - 0.4166667).abs() < 1e-4);
    assert_eq!(sigmas[8], 0.0);

    let geom = DenoiseGeometry::video(1280, 704, 120);
    let spec = model.block_graph_spec(0, &geom, QuantLane::Int8ConvRot);
    assert_eq!(spec.name, "double_blocks.0");
    assert!(spec.region_bytes > 0);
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
    // 1. Verify SO(3) rotation scaling by 2.5x via Rodrigues log/exp.
    let theta_deg = 10.0_f64;
    let pose = CameraExtrinsics::from_euler_xyz_t(0.0, theta_deg.to_radians(), 0.0, [0.0; 3]);
    let scaled_r = scale_so3_rotation_matrix(pose.rotation(), HY_NOMAS_ROTATION_SCALE);
    let rv = so3_log(scaled_r);
    let angle = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
    assert!(
        (angle - (theta_deg * 2.5).to_radians()).abs() < 1e-9,
        "SO(3) angle should scale by 2.5x: got {} rad",
        angle
    );

    // 2. Verify relative-to-first-frame, framewise, displacement normalization, and 2.5x rotation.
    let raw = vec![
        CameraExtrinsics::from_euler_xyz_t(0.0, 0.2, 0.0, [5.0, 1.0, -2.0]),
        CameraExtrinsics::from_euler_xyz_t(0.0, 0.25, 0.0, [5.0, 1.0, 0.0]),
        CameraExtrinsics::from_euler_xyz_t(0.0, 0.30, 0.0, [5.0, 1.0, 4.0]),
    ];
    let norm = normalize_camera_extrinsics(&raw, 1.0, HY_NOMAS_ROTATION_SCALE).unwrap();
    assert_eq!(norm.len(), 3);
    // Frame 0 must be identity!
    assert_eq!(norm[0], CameraExtrinsics::identity());
    // Max displacement L2 norm across frames must equal 1.0!
    let max_disp = norm
        .iter()
        .map(|p| {
            let t = p.translation();
            (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
        })
        .fold(0.0_f64, f64::max);
    assert!((max_disp - 1.0).abs() < 1e-9);
    // Frame 1 delta yaw was 0.05 rad -> scaled by 2.5x -> 0.125 rad!
    let rv1 = so3_log(norm[1].rotation());
    let ang1 = (rv1[0] * rv1[0] + rv1[1] * rv1[1] + rv1[2] * rv1[2]).sqrt();
    assert!((ang1 - 0.125).abs() < 1e-6, "expected 0.125 rad, got {ang1}");

    // 3. Front-padding and 4-frame packing (`[T_lat, 64]`): 5 poses -> pad 3 -> 8 -> T_lat = 2.
    let poses5 = CameraPreset::OrbitLeft.generate_poses(5, 24.0);
    let norm5 = normalize_camera_extrinsics(&poses5, 1.0, HY_NOMAS_ROTATION_SCALE).unwrap();
    let (packed, t_lat) = pack_extrinsics_to_latent_frames(&norm5).unwrap();
    assert_eq!(t_lat, 2);
    assert_eq!(packed.len(), 128);
    // First 3 padded frames equal frame 0 (identity).
    for pad_i in 0..3 {
        assert_eq!(&packed[pad_i * 16..(pad_i + 1) * 16], &norm5[0].m.map(|v| v as f32));
    }

    // 4. All presets + WASD resolve cleanly.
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
    // 1. Verify `temporal_context(past_frames=18, gamma=2.0)` SWA eviction formula.
    let small = temporal_context_frame_indices(10, HY_NOMAS_PAST_FRAMES, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA);
    assert_eq!(small, (0..10).collect::<Vec<_>>());

    let ev = temporal_context_frame_indices(60, HY_NOMAS_PAST_FRAMES, HY_NOMAS_TEMPORAL_CONTEXT_GAMMA);
    assert_eq!(ev.len(), 18);
    assert_eq!(ev[0], 0, "must retain anchor frame 0");
    assert_eq!(*ev.last().unwrap(), 59, "must retain newest frame T-1");
    for w in ev.windows(2) {
        assert!(w[0] < w[1], "selected frame indices must be strictly increasing");
    }
    // With gamma=2.0, gap near newest frames must be much smaller than gap near frame 0.
    let early_gap = ev[1] - ev[0];
    let late_gap = ev[17] - ev[16];
    assert!(late_gap <= early_gap, "gamma=2.0 must concentrate density on recent frames");

    // 2. Verify INT8 per-(batch, token, head) quantization accuracy & byte reduction.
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

    // 3. Full multi-segment commit, SWA eviction, cross-segment action-tail hiding, and CPU rollback!
    let engine = Arc::new(Engine::cpu(SmArch::Sm80));
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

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

        // Commit 3 turns, each with 2 latent frames (4 tokens/frame = 8 img) + 5 txt (head=3, tail=2).
        for turn in 0..3 {
            let seq_len = 2 * 4 + 5;
            for l in 0..2 {
                let kv_data = deterministic_vec(seq_len * 2 * 8, 1000 + (turn * 10 + l) as u64, 1.0);
                let k = ctx.from_host_f32(&kv_data, [1, seq_len, 2, 8]).unwrap();
                let v = ctx.from_host_f32(&kv_data, [1, seq_len, 2, 8]).unwrap();
                cache.stage_layer_kv(&ctx, l, &k, &v).unwrap();
            }
            cache
                .commit_staged_segment(&ctx, 2, 4, 5, 3, None, DType::F32)
                .unwrap();
        }
        // Total frames = 6 > past_frames = 4 -> SWA retains exactly 4 frames!
        assert_eq!(cache.global_frame_counter(), 6);
        assert_eq!(cache.committed_turns(), 3);
        assert_eq!(cache.active_frame_ids().len(), 4);
        assert_eq!(cache.active_frame_ids()[0], 0);
        assert_eq!(*cache.active_frame_ids().last().unwrap(), 5);

        // Verify cross-segment action-tail hiding: each retained segment contributes ONLY 3 text
        // head tokens (NOT all 5!).
        let retained_segs: BTreeSet<usize> = cache
            .active_frame_ids()
            .iter()
            .map(|&f| f / 2)
            .collect();
        let expected_active_tokens = 4 * 4 + retained_segs.len() * 3;
        assert_eq!(cache.active_token_len(), expected_active_tokens);

        let (kh, vh) = cache
            .read_layer_history(&ctx, 0, DType::F32)
            .unwrap()
            .unwrap();
        assert_eq!(kh.shape(), &[1, expected_active_tokens, 2, 8]);
        assert_eq!(vh.shape(), &[1, expected_active_tokens, 2, 8]);

        // Rollback last turn (turn 2) -> back to 2 turns, 4 frames (all 4 kept: 4*4 + 2*3 = 22).
        assert!(cache.rollback_last_turn(&ctx, DType::F32).unwrap());
        assert_eq!(cache.committed_turns(), 2);
        assert_eq!(cache.global_frame_counter(), 4);
        assert_eq!(cache.active_token_len(), 4 * 4 + 2 * 3);
    }

    // 4. Verify post-segment noised KV write math (`sigma = 0.206897`).
    let x0 = vec![1.0_f32; 8];
    let eps = vec![0.0_f32; 8];
    let noised = apply_cache_noise_f32(&x0, &eps, HY_NOMAS_CACHE_NOISE_SIGMA).unwrap();
    assert!((noised[0] - (1.0 - HY_NOMAS_CACHE_NOISE_SIGMA)).abs() < 1e-6);
}

#[test]
fn dit_forward_camera_rope_shift_and_step_graph() {
    let cfg = HyNomasConfig::tiny_test();
    let dry = WeightLoader::manifest();
    let _ = HyNomasDiT::load(&cfg, &dry).unwrap();
    let weights = build_synthetic_weights_from_manifest(dry, 777);

    let engine = Arc::new(Engine::cpu(SmArch::Sm80));
    let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), weights, 0);
    let mut dit = HyNomasDiT::load(&cfg, &loader).unwrap();

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
    let lat = ctx
        .from_host_f32(&deterministic_vec(4 * 2 * 2 * 2, 11, 0.5), [1, 4, 2, 2, 2])
        .unwrap();
    let txt = ctx
        .from_host_f32(&deterministic_vec(5 * cfg.text_embed_dim, 22, 0.5), [1, 5, cfg.text_embed_dim])
        .unwrap();
    let cam = ctx
        .from_host_f32(&deterministic_vec(2 * 64, 33, 0.5), [1, 2, 64])
        .unwrap();

    let mut graph = StepGraph::with_slot_namespace(true, 0x484E);

    // 1. Forward without camera vs with camera must differ (proves ActionModule runs cleanly).
    let out_no_cam = dit
        .forward(
            &mut ctx,
            &HyNomasForwardInput {
                latents: &lat,
                text_hidden_states: &txt,
                timesteps: &[500.0],
                camera_extrinsics: None,
                global_frame_counter: 0,
                update_cache: false,
                step_idx: 0,
                total_steps: 2,
            },
            None,
            Some(&mut graph),
        )
        .unwrap();
    assert_eq!(out_no_cam.shape(), &[1, 4, 2, 2, 2]);

    let out_with_cam = dit
        .forward(
            &mut ctx,
            &HyNomasForwardInput {
                latents: &lat,
                text_hidden_states: &txt,
                timesteps: &[500.0],
                camera_extrinsics: Some(&cam),
                global_frame_counter: 0,
                update_cache: false,
                step_idx: 0,
                total_steps: 2,
            },
            None,
            Some(&mut graph),
        )
        .unwrap();

    // 2. Shifted `global_frame_counter = 10` changes 3D RoPE positions.
    let out_shifted = dit
        .forward(
            &mut ctx,
            &HyNomasForwardInput {
                latents: &lat,
                text_hidden_states: &txt,
                timesteps: &[500.0],
                camera_extrinsics: Some(&cam),
                global_frame_counter: 10,
                update_cache: false,
                step_idx: 1,
                total_steps: 2,
            },
            None,
            Some(&mut graph),
        )
        .unwrap();

    let v_no = ctx.to_host_f32(&out_no_cam).unwrap();
    let v_cam = ctx.to_host_f32(&out_with_cam).unwrap();
    let v_shift = ctx.to_host_f32(&out_shifted).unwrap();
    assert!(v_cam.iter().all(|v| v.is_finite()));
    let cam_diff = v_no
        .iter()
        .zip(v_cam.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let shift_diff = v_cam
        .iter()
        .zip(v_shift.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(cam_diff > 1e-6, "ActionModule must affect output (diff={cam_diff})");
    assert!(shift_diff > 1e-6, "global_frame_counter RoPE shift must affect output (diff={shift_diff})");
}

#[test]
fn dcae_v_encode_decode_temporal_and_spatial_tiling() {
    let cfg = DcaeVConfig::tiny_test();
    let dry = WeightLoader::manifest();
    let _ = DcaeV::load_full(&cfg, &dry).unwrap();
    let weights = build_synthetic_weights_from_manifest(dry, 321);

    let engine = Arc::new(Engine::cpu(SmArch::Sm80));
    let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), weights, 0);
    let vae = DcaeV::load_full(&cfg, &loader).unwrap();
    let enc = vae.encoder.unwrap();
    let dec = vae.decoder.unwrap();

    let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
    // Video: [1, 3, 4 frames, 16x16] -> latent [1, 4, 2, 4, 4] (temporal=2, spatial=4)
    let vid = ctx
        .from_host_f32(&deterministic_vec(3 * 4 * 16 * 16, 44, 0.5), [1, 3, 4, 16, 16])
        .unwrap();
    let lat = enc.encode_tiled(&ctx, &vid, DcaeVTileConfig::default()).unwrap();
    assert_eq!(lat.shape(), &[1, 4, 2, 4, 4]);

    // Decode untiled + spatially tiled (`spatial_tile_latents = Some(2), overlap = 1`).
    let recon_full = dec.decode(&ctx, &lat, DcaeVTileConfig::default()).unwrap();
    assert_eq!(recon_full.shape(), &[1, 3, 4, 16, 16]);
    let recon_tiled = dec
        .decode(
            &ctx,
            &lat,
            DcaeVTileConfig {
                temporal_tile_latents: 1,
                spatial_tile_latents: Some(2),
                spatial_overlap_latents: 1,
            },
        )
        .unwrap();
    assert_eq!(recon_tiled.shape(), &[1, 3, 4, 16, 16]);
    assert!(ctx
        .to_host_f32(&recon_tiled)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    // I2V repeated reference image seeding: single frame [1, 3, 1, 8, 8] repeated 4x -> [1, 4, 2, 2, 2].
    let ref_img = ctx
        .from_host_f32(&deterministic_vec(3 * 8 * 8, 55, 0.5), [1, 3, 1, 8, 8])
        .unwrap();
    let ref_lat = enc
        .encode_repeated_reference_image(&ctx, &ref_img, 4, DcaeVTileConfig::default())
        .unwrap();
    assert_eq!(ref_lat.shape(), &[1, 4, 2, 2, 2]);
}

#[test]
fn pixelumm_split_norm_mrope_3x3_local_attn_and_cosine_temporal_overlap() {
    let cfg = PixelUmmConfig::tiny_test();
    let engine = Arc::new(Engine::cpu(SmArch::Sm80));
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

    // 1. Tubelet patchify/unpatchify exact round-trip.
    let vid_vals = deterministic_vec(3 * 4 * 8 * 8, 99, 1.0);
    let vid = ctx.from_host_f32(&vid_vals, [1, 3, 4, 8, 8]).unwrap();
    let patches = pixelumm_patchify(&ctx, &vid, cfg.tubelet).unwrap();
    let unpatched = pixelumm_unpatchify(&ctx, &patches, (2, 4, 4), cfg.tubelet).unwrap();
    let back = ctx.to_host_f32(&unpatched).unwrap();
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
    // Rotation is orthogonal so RMS of each half must remain ~1.0!
    let half = cfg.head_dim / 2;
    let rms_t = (q[0..half].iter().map(|v| v * v).sum::<f32>() / (half as f32)).sqrt();
    let rms_hw = (q[half..cfg.head_dim].iter().map(|v| v * v).sum::<f32>() / (half as f32)).sqrt();
    assert!((rms_t - 1.0).abs() < 1e-4, "split t RMSNorm violated: {rms_t}");
    assert!((rms_hw - 1.0).abs() < 1e-4, "split hw RMSNorm violated: {rms_hw}");

    // 3. 3×3 sliding-tile local attention triggers when tiles > 3 and clamps border centers inward.
    let small_layout = PixelUmmTileLayout::build((2, 6, 6), 2); // 3x3 tiles -> full attn
    assert!(!small_layout.use_local);
    let large_layout = PixelUmmTileLayout::build((2, 8, 8), 2); // 4x4 tiles -> 3x3 local attn
    assert!(large_layout.use_local);
    assert_eq!(large_layout.tiles_h, 4);
    assert_eq!(large_layout.tiles_w, 4);
    // Corner tile (0,0) clamps center to (1,1) -> 3x3 neighborhood = 9 tiles * (2 frames * 2*2) = 72 tokens!
    assert_eq!(large_layout.neighborhood_token_indices[0].len(), 9 * 2 * 4);

    // 4. Cosine temporal overlap blend symmetry.
    let w1 = pixelumm_cosine_blend_weight(1, 5);
    let w3 = pixelumm_cosine_blend_weight(3, 5);
    let w5 = pixelumm_cosine_blend_weight(5, 5);
    assert!((w3 - 0.5).abs() < 1e-6);
    assert!((w1 + w5 - 1.0).abs() < 1e-6);
    assert!(w1 > 0.0 && w1 < w3 && w3 < w5 && w5 < 1.0);

    // 5. End-to-end PixelUMM decode exercising BOTH 3x3 local attention (4x4 tiles -> lh=4,lw=4)
    //    AND multi-window cosine temporal overlap (total_t = 6 > window = 4, overlap = 2)!
    let dry = WeightLoader::manifest();
    let _ = PixelUmmDecoder::load(&cfg, &dry).unwrap();
    let weights = build_synthetic_weights_from_manifest(dry, 888);
    let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), weights, 0);
    let mut decoder = PixelUmmDecoder::load(&cfg, &loader).unwrap();

    // latent [1, 4, 6, 4, 4] -> token grid (6, 8, 8) -> 4x4 tiles (triggers 3x3 local attn!)
    // and 6 > window 4 (triggers cosine overlap temporal windowing!).
    let lat = ctx
        .from_host_f32(&deterministic_vec(4 * 6 * 4 * 4, 701, 0.5), [1, 4, 6, 4, 4])
        .unwrap();
    let out = decoder.decode(&mut ctx, &lat).unwrap();
    assert_eq!(out.shape(), &[1, 3, 12, 16, 16]);
    assert!(ctx
        .to_host_f32(&out)
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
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

    let engine = Arc::new(Engine::cpu(SmArch::Sm80));

    let dit_dry = WeightLoader::manifest();
    let _ = HyNomasDiT::load(&dit_cfg, &dit_dry).unwrap();
    let dit_weights = build_synthetic_weights_from_manifest(dit_dry, 101);

    let dcae_dry = WeightLoader::manifest();
    let _ = DcaeV::load_full(&dcae_cfg, &dcae_dry).unwrap();
    let dcae_weights = build_synthetic_weights_from_manifest(dcae_dry, 202);

    let dit = HyNomasDiT::load(
        &dit_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dit_weights.clone(), 0),
    )
    .unwrap();
    let dcae = DcaeV::load_full(
        &dcae_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dcae_weights, 0),
    )
    .unwrap();

    // 1. Optional Apache/MIT-clean DC-AE-V pipeline with INT8 KV cache.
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

    // Turn 2 continuation with new camera trajectory (`PanRight`) + new prompt!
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

    // Rollback Turn 2 cleanly -> back to Turn 1 state.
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
    let px_dry = WeightLoader::manifest();
    let _ = PixelUmmDecoder::load(&px_cfg, &px_dry).unwrap();
    let px_weights = build_synthetic_weights_from_manifest(px_dry, 303);
    let dit2 = HyNomasDiT::load(
        &dit_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dit_weights, 0),
    )
    .unwrap();
    let px_dec = PixelUmmDecoder::load(
        &px_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), px_weights, 0),
    )
    .unwrap();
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
fn rollback_and_release_gpu_active_bump_generation_and_regenerate_cleanly_with_step_graph() {
    // Regression test for review fixes #2, #3, #4, #5, #7:
    // - Multi-step (3 steps -> warmup + capture + replay) with `ctx.begin_step()` per step
    // - Float KV cache `buffer_generation` strictly monotonic across commit / rollback / release_gpu_active / restore
    // - `release_gpu_active()` drops GPU active KV buffers while CPU archive transparently restores them
    // - `StepGraph` enabled across Turn 1 -> Turn 2 -> rollback Turn 2 -> regenerate Turn 2 -> release_gpu_active -> Turn 3
    let dit_cfg = HyNomasConfig::tiny_test();
    let dcae_cfg = DcaeVConfig::tiny_test();
    let engine = Arc::new(Engine::cpu(SmArch::Sm80));

    let dit_dry = WeightLoader::manifest();
    let _ = HyNomasDiT::load(&dit_cfg, &dit_dry).unwrap();
    let dit_weights = build_synthetic_weights_from_manifest(dit_dry, 555);

    let dcae_dry = WeightLoader::manifest();
    let _ = DcaeV::load_full(&dcae_cfg, &dcae_dry).unwrap();
    let dcae_weights = build_synthetic_weights_from_manifest(dcae_dry, 666);

    let dit = HyNomasDiT::load(
        &dit_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dit_weights, 0),
    )
    .unwrap();
    let dcae = DcaeV::load_full(
        &dcae_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dcae_weights, 0),
    )
    .unwrap();

    // Verify safe default DC-AE-V tiling config.
    let def_tile = DcaeVTileConfig::default();
    assert!(def_tile.temporal_tile_latents <= 4);
    assert!(def_tile.spatial_tile_latents.is_some());

    // Verify DC-AE-V RmsNorm3d handles batch > 1 cleanly.
    {
        let enc = dcae.encoder.as_ref().unwrap();
        let dec = dcae.decoder.as_ref().unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let vid_b2 = ctx
            .from_host_f32(&deterministic_vec(2 * 3 * 4 * 8 * 8, 909, 0.5), [2, 3, 4, 8, 8])
            .unwrap();
        let lat_b2 = enc.encode_tiled(&ctx, &vid_b2, def_tile).unwrap();
        assert_eq!(lat_b2.shape(), &[2, 4, 2, 2, 2]);
        let dec_b2 = dec.decode(&ctx, &lat_b2, def_tile).unwrap();
        assert_eq!(dec_b2.shape(), &[2, 3, 4, 8, 8]);
    }

    let mut pipe = HyNomasPipeline::new(
        Arc::clone(&engine),
        dit,
        HyNomasVideoDecoder::DcAeV(dcae.decoder.unwrap()),
        dcae.encoder,
    )
    .with_kv_storage(KvStorageDtype::Float);
    // Explicitly enable StepGraph on CPU dry-run to exercise warmup -> capture -> replay + invalidation!
    pipe.graph = StepGraph::with_slot_namespace(true, crate::pipeline::HY_NOMAS_GRAPH_SLOT_NAMESPACE);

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

    // Turn 1 (3 steps -> warmup + capture + replay).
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

    // Turn 2 (3 steps).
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

    // Rollback Turn 2 -> bumps buffer_generation -> regenerate Turn 2 with StepGraph active!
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

    // Simulate `Map(Level::Ram)` / `release_gpu_ephemera`: release GPU active KV buffers while
    // keeping CPU archive intact, then continue Turn 3 seamlessly!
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

    let dit_dry = WeightLoader::manifest();
    let _ = HyNomasDiT::load(&dit_cfg, &dit_dry).unwrap();
    let dit_weights = build_synthetic_weights_from_manifest(dit_dry, 555);

    let dcae_dry = WeightLoader::manifest();
    let _ = DcaeV::load_full(&dcae_cfg, &dcae_dry).unwrap();
    let dcae_weights = build_synthetic_weights_from_manifest(dcae_dry, 666);

    let dit = HyNomasDiT::load(
        &dit_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dit_weights, 0),
    )
    .unwrap();
    let dcae = DcaeV::load_full(
        &dcae_cfg,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dcae_weights, 0),
    )
    .unwrap();

    let mut pipe = HyNomasPipeline::new(
        Arc::clone(&engine),
        dit,
        HyNomasVideoDecoder::DcAeV(dcae.decoder.unwrap()),
        dcae.encoder,
    )
    .with_kv_storage(KvStorageDtype::Float);
    pipe.graph =
        StepGraph::with_slot_namespace(true, crate::pipeline::HY_NOMAS_GRAPH_SLOT_NAMESPACE);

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

    // 1. Baseline unpreempted turn.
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

    // 2. Preempted run between step 0 and step 1 must produce bit-identical latents & pixels.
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

    // 3. Cancellation while yielded returns `Error::Cancelled` without running steps 2..3.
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
fn hy_nomas_default_video_activation_estimate_fits_16gib_vmm_budget() {
    let gib = 1024u64 * 1024 * 1024;
    let cap_16gib = 16 * gib;

    let model = HyNomasModel::canonical();
    let cfg = &model.config;
    let geom = DenoiseGeometry::video(
        HY_NOMAS_DEFAULT_WIDTH,
        HY_NOMAS_DEFAULT_HEIGHT,
        HY_NOMAS_DEFAULT_FRAMES,
    );

    // 1. KvGrowthBound prices K/V per single active layer (NOT ×54 layers simultaneously).
    let tape = build_hy_nomas_step_tape(
        cfg,
        geom.batch,
        geom.frames,
        geom.height,
        geom.width,
        geom.text_tokens,
    );
    let lat_h = (geom.height / HY_NOMAS_SPATIAL_COMPRESSION) as usize;
    let lat_w = (geom.width / HY_NOMAS_SPATIAL_COMPRESSION) as usize;
    let lat_t = (geom.frames / HY_NOMAS_TEMPORAL_COMPRESSION) as usize;
    let total_tokens = lat_t * lat_h * lat_w + (geom.text_tokens as usize);
    let hist_tokens = cfg.past_frames * lat_h * lat_w;
    let single_layer_kv_bpt = (cfg.num_heads as u64) * (cfg.head_dim as u64) * 4;
    match tape.ops.iter().find_map(|op| op.dynamic_bound.as_ref()) {
        Some(DynamicBound::KvGrowthBound {
            initial_tokens,
            max_tokens,
            bytes_per_token,
        }) => {
            assert_eq!(*initial_tokens, total_tokens);
            assert_eq!(*max_tokens, hist_tokens + total_tokens);
            assert_eq!(*bytes_per_token, single_layer_kv_bpt);
        }
        other => panic!("expected DynamicBound::KvGrowthBound, got {other:?}"),
    }

    // 2. Default 1280x704x120 separates 1-layer scratch (~1.35 GiB, NOT 17.5 GiB) from the
    //    honest persistent 54-layer BF16 Float KV cache (18*22*40*16*128*4*54 = 7,007,109,120 B =
    //    6.526 GiB), totaling ~7.88 GiB and fitting 16 GiB VmmBudget with honest stream headroom.
    let expected_54_layer_bf16_kv: u64 = 18 * 22 * 40 * 16 * 128 * 4 * 54;
    assert_eq!(expected_54_layer_bf16_kv, 7_007_109_120);
    let tape = <crate::HyNomasPlugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &crate::HyNomasPlugin::new(),
        SmArch::Sm89,
        1,
        0,
        &geom,
        &strassen_model::WeightSlots::new(),
    )
    .expect("hy-nomas dry-run tape");
    let act_bytes = strassen::plan::DevicePrepPlan::prepare(
        &tape,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(
        act_bytes >= expected_54_layer_bf16_kv + gib
            && act_bytes <= expected_54_layer_bf16_kv + 2560 * 1024 * 1024,
        "default 1280x704x120 estimate ({act_bytes} B = {:.3} GiB) must equal ~1.35 GiB 1-layer scratch + 6.526 GiB 54-layer persistent Float KV",
        act_bytes as f64 / gib as f64
    );
    let weights = CheckpointResolver::synthetic_bf16(&model).unwrap();
    let max_block_bytes = weights.blocks.iter().map(|b| b.aligned_bytes).max().unwrap();
    let budget = VmmBudget::new(cap_16gib, weights.pinned.aligned_bytes, act_bytes)
        .expect("default 1280x704x120 Hy-Nomas must fit 16 GiB VmmBudget");
    assert!(budget.stream_window_bytes >= max_block_bytes);
}

#[test]
fn hy_nomas_54_layer_kv_accounting_first_turn_subsequent_turn_and_decoder_overlap_bf16_vs_int8() {
    let gib = 1024u64 * 1024 * 1024;
    let model = HyNomasModel::canonical();
    let cfg = &model.config;

    // Exact 54-layer BF16 Float KV: 18*22*40*16*128*4*54 = 7,007,109,120 B (~6.526 GiB).
    let expected_float_kv: u64 = 18 * 22 * 40 * 16 * 128 * 4 * 54;
    let expected_int8_host_kv: u64 = 2 * (18 * 22 * 40) * 16 * (128 + 4) * 54;
    assert_eq!((expected_float_kv, expected_int8_host_kv), (7_007_109_120, 3_613_040_640));
    assert_eq!(hy_nomas_persistent_kv_gpu_bytes(cfg, 1, 18, 704, 1280, 0, KvStorageDtype::Float, DType::Bf16), expected_float_kv);
    assert_eq!(hy_nomas_persistent_kv_gpu_bytes(cfg, 1, 18, 704, 1280, 0, KvStorageDtype::Int8, DType::Bf16), 0);
    assert_eq!(hy_nomas_persistent_kv_host_bytes(cfg, 1, 18, 704, 1280, 0, KvStorageDtype::Int8), expected_int8_host_kv);

    // 1. Turn 0 (BF16 Float): 0 pre-denoise KV, full 6.526 GiB post-commit KV overlapping decode.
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

    // 2. Subsequent turn (30 latent frames -> 18 retained): BF16 Float vs INT8 KV.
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

    // 3. Admission: 24 GiB keeps Float; 10 GiB offloads GPU KV before decode; 8 GiB -> INT8; 2 GiB -> OOM.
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
}
