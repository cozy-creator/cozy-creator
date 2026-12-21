//! Comprehensive unit, parity, warm-cache, OOM step-down, cancellation, and SM120 `cuda_bind`
//! domain tests for `relayvsr` (ported cleanly onto `strassen::author`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use strassen::author::{MemoryWeightResolver, WeightResolver, WeightSlot, encode_f32_slice};
use strassen::diffusion::bf16_bits_to_f32;
use strassen::engine::Engine;
use strassen::exec::{
    ExecTarget, HardwareBudget, ScheduleOp, WeightEncoding, compile_plan_ladder_prepared,
};
use strassen::tensor::DType;
use strassen::weights::CheckpointSpec;
use strassen::{DitArchitecture, Error, QuantLane, SmArch};
use tensorfs::format::{
    Body, ClassRef, Component, Config as TfsConfig, Dtype as TfsDtype, Encoding, Header, Location,
    ObjectRef, Part, Tensor as TfsTensor,
};

use crate::attention::{SpatialWindow, local_attention, window_attention};
use crate::config::{
    FLASH_VSR_EXPECTED_TENSOR_COUNT, FlashVsrConfig, RelayVsrConfig, RelayVsrModel,
    WAN_VSR_EXPECTED_TENSOR_COUNT, WanVsrConfig, looks_like_flash_vsr_component,
    looks_like_wan_vsr_component,
};
use crate::flash_vsr::{
    FlashVsr, derive_flash_manifest_from_author_forward, record_flash_cond_conv_graph,
    record_flash_condition_blocks_graph, record_flash_decode_blocks_and_head_graph,
    record_flash_lr_conv_graph,
};
use crate::pipeline::{
    AspectRatio, DeterministicNoiseRng, RelayVsrPipeline, Resolution, RgbFrame, UpscaleOptions,
    bf16_to_rgb8_lut, bilinear_upsample_2d_f32, finish_frame_to_rgb8,
    frame_rgb8_to_padded_bf16_bytes, frame_rgb8_to_padded_f32, output_sizes,
};
use crate::wan_vsr::{
    KvRingCache, WanVsr, derive_wan_manifest_from_author_forward,
    record_wan_all_blocks_and_head_graph, record_wan_block_cross_kv_graph, record_wan_block_graph,
    record_wan_condition_embedder_graph, record_wan_head_graph, record_wan_lq_conv1_graph,
    record_wan_lq_conv2_graph, record_wan_lq_norm1_silu_graph, record_wan_lq_norm2_out_graph,
    record_wan_patch_embedding_graph,
};

/// Parse a binary safetensors `.header` vector (`[u64 LE len][json]`) into `key -> shape`.
fn read_safetensors_header(path: &PathBuf) -> BTreeMap<String, Vec<u64>> {
    let bytes = fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read safetensors header {}: {e}", path.display()));
    assert!(bytes.len() >= 8, "header {} too short", path.display());
    let json_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let json_slice = &bytes[8..8 + json_len];
    let parsed: serde_json::Value =
        serde_json::from_slice(json_slice).expect("valid safetensors header JSON");
    let obj = parsed.as_object().expect("header JSON object");
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let shape = v
            .get("shape")
            .and_then(|s| s.as_array())
            .expect("tensor shape array")
            .iter()
            .map(|d| d.as_u64().expect("u64 dim"))
            .collect::<Vec<u64>>();
        out.insert(k.clone(), shape);
    }
    out
}

fn component_from_shapes(name: &str, class: &str, shapes: &BTreeMap<String, Vec<u64>>) -> Component {
    let tensors = shapes
        .iter()
        .map(|(k, sh)| TfsTensor {
            key: k.clone(),
            dtype: TfsDtype::BF16,
            shape: sh.clone(),
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        })
        .collect();
    Component {
        name: name.to_owned(),
        class: ClassRef::new("relayvsr", "0.2.0", class),
        config: TfsConfig::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    }
}

/// Independent brute-force dense masked F32 reference for shifted-inward 2D `window_attention`.
#[allow(clippy::too_many_arguments)]
fn dense_window_attention_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    frames: usize,
    height: usize,
    width: usize,
    heads: usize,
    head_dim: usize,
    window: SpatialWindow,
) -> Vec<f32> {
    let hw = height * width;
    let eff_wh = window[0].min(height);
    let eff_ww = window[1].min(width);
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0_f32; batch * hw * heads * head_dim];

    for b in 0..batch {
        for qy in 0..height {
            let top = qy.saturating_sub(eff_wh / 2).min(height - eff_wh);
            for qx in 0..width {
                let left = qx.saturating_sub(eff_ww / 2).min(width - eff_ww);
                let qi = qy * width + qx;
                for h in 0..heads {
                    let q_off = ((b * hw + qi) * heads + h) * head_dim;
                    let mut scores: Vec<(usize, f64)> = Vec::with_capacity(frames * eff_wh * eff_ww);
                    let mut max_s = f64::NEG_INFINITY;
                    for kt in 0..frames {
                        for ky in top..(top + eff_wh) {
                            for kx in left..(left + eff_ww) {
                                let ki = (kt * height + ky) * width + kx;
                                let k_off = ((b * frames * hw + ki) * heads + h) * head_dim;
                                let mut dot = 0.0_f64;
                                for d in 0..head_dim {
                                    dot += (q[q_off + d] as f64) * (k[k_off + d] as f64);
                                }
                                let s = dot * scale;
                                if s > max_s {
                                    max_s = s;
                                }
                                scores.push((ki, s));
                            }
                        }
                    }
                    let mut denom = 0.0_f64;
                    let mut acc = vec![0.0_f64; head_dim];
                    for (ki, s) in scores {
                        let w = (s - max_s).exp();
                        denom += w;
                        let v_off = ((b * frames * hw + ki) * heads + h) * head_dim;
                        for d in 0..head_dim {
                            acc[d] += w * (v[v_off + d] as f64);
                        }
                    }
                    for d in 0..head_dim {
                        out[q_off + d] = (acc[d] / denom) as f32;
                    }
                }
            }
        }
    }
    out
}

/// Independent brute-force dense masked F32 reference for half-open truncated 2D GQA `local_attention`.
#[allow(clippy::too_many_arguments)]
fn dense_local_attention_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    height: usize,
    width: usize,
    hq: usize,
    hk: usize,
    head_dim: usize,
    windows: &[SpatialWindow],
) -> Vec<f32> {
    let hw = height * width;
    let planes = windows.len();
    let group_size = hq / hk;
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0_f32; batch * hw * hq * head_dim];

    for b in 0..batch {
        for qy in 0..height {
            for qx in 0..width {
                let qi = qy * width + qx;
                for h in 0..hq {
                    let kvh = h / group_size;
                    let q_off = ((b * hw + qi) * hq + h) * head_dim;
                    let mut scores: Vec<(usize, f64)> = Vec::new();
                    let mut max_s = f64::NEG_INFINITY;
                    for (p, &[wh, ww]) in windows.iter().enumerate() {
                        let y_lo = qy.saturating_sub(wh / 2);
                        let y_hi = (qy + wh / 2).min(height);
                        let x_lo = qx.saturating_sub(ww / 2);
                        let x_hi = (qx + ww / 2).min(width);
                        for ky in y_lo..y_hi {
                            for kx in x_lo..x_hi {
                                let ki = (p * height + ky) * width + kx;
                                let k_off = ((b * planes * hw + ki) * hk + kvh) * head_dim;
                                let mut dot = 0.0_f64;
                                for d in 0..head_dim {
                                    dot += (q[q_off + d] as f64) * (k[k_off + d] as f64);
                                }
                                let s = dot * scale;
                                if s > max_s {
                                    max_s = s;
                                }
                                scores.push((ki, s));
                            }
                        }
                    }
                    let mut denom = 0.0_f64;
                    let mut acc = vec![0.0_f64; head_dim];
                    for (ki, s) in scores {
                        let w = (s - max_s).exp();
                        denom += w;
                        let v_off = ((b * planes * hw + ki) * hk + kvh) * head_dim;
                        for d in 0..head_dim {
                            acc[d] += w * (v[v_off + d] as f64);
                        }
                    }
                    for d in 0..head_dim {
                        out[q_off + d] = (acc[d] / denom) as f32;
                    }
                }
            }
        }
    }
    out
}

#[test]
fn wan_834_and_flash_200_manifests_biject_100_percent_against_relayvsr_headers() {
    let headers_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tensorfs-tools/vectors/relayvsr-headers");
    let wan_hdr = read_safetensors_header(&headers_dir.join("wan.safetensors.header"));
    let flash_hdr = read_safetensors_header(&headers_dir.join("flash.safetensors.header"));

    assert_eq!(wan_hdr.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);
    assert_eq!(flash_hdr.len(), FLASH_VSR_EXPECTED_TENSOR_COUNT);

    let model = RelayVsrModel::canonical();
    assert_eq!(model.family(), "relay-vsr");
    assert_eq!(model.component_name(), "wan");

    // 1. Exact 834/834 WanVSR bijection (key names + exact shapes + BF16 CUDA compatibility).
    let wan_manifest = model.wan_manifest().expect("build canonical WanVSR manifest");
    assert_eq!(wan_manifest.weights.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);
    assert!(
        wan_manifest.weights.iter().all(|w| w.dtype == DType::Bf16),
        "all WanVSR weights must be BF16-compatible for CUDA"
    );
    let wan_rust: BTreeMap<String, Vec<u64>> = model
        .expected_tensors()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    assert_eq!(wan_rust.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);
    assert_eq!(wan_rust, wan_hdr);

    // Block grouping: 1 pinned shared group + 30 streamed transformer blocks.
    let groups = model.block_groups();
    assert_eq!(groups.len(), 31);
    assert_eq!(groups[0].name, "wan_shared");
    assert_eq!(groups[0].tensor_keys.len(), 24);
    for i in 0..30 {
        assert_eq!(groups[i + 1].name, format!("blocks.{i}"));
        assert_eq!(groups[i + 1].tensor_keys.len(), 27);
    }

    // 2. Exact 200/200 FlashVSR bijection (key names + exact shapes + BF16 CUDA compatibility).
    let flash_manifest = model
        .flash_manifest()
        .expect("build canonical FlashVSR manifest");
    assert_eq!(flash_manifest.weights.len(), FLASH_VSR_EXPECTED_TENSOR_COUNT);
    assert!(
        flash_manifest.weights.iter().all(|w| w.dtype == DType::Bf16),
        "all FlashVSR weights must be BF16-compatible for CUDA"
    );
    let flash_rust: BTreeMap<String, Vec<u64>> = model
        .flash_expected_tensors()
        .expect("flash expected tensors")
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    assert_eq!(flash_rust.len(), FLASH_VSR_EXPECTED_TENSOR_COUNT);
    assert_eq!(flash_rust, flash_hdr);

    assert_eq!(flash_manifest.groups.len(), 11);
    assert_eq!(flash_manifest.groups[0].name, "flash_shared");
    assert_eq!(flash_manifest.groups[0].weights.len(), 20);
    for i in 0..10 {
        assert_eq!(flash_manifest.groups[i + 1].name, format!("backbone.blocks.{i}"));
        assert_eq!(flash_manifest.groups[i + 1].weights.len(), 18);
    }

    // 3. Component detection and config inference from real header shapes.
    let wan_comp = component_from_shapes("wan", "WanVSR", &wan_hdr);
    let flash_comp = component_from_shapes("flash", "FlashVSR", &flash_hdr);
    assert!(looks_like_wan_vsr_component(&wan_comp));
    assert!(!looks_like_wan_vsr_component(&flash_comp));
    assert!(looks_like_flash_vsr_component(&flash_comp));
    assert!(!looks_like_flash_vsr_component(&wan_comp));

    assert_eq!(
        WanVsrConfig::from_component(&wan_comp).unwrap(),
        WanVsrConfig::canonical()
    );
    assert_eq!(
        FlashVsrConfig::from_component(&flash_comp).unwrap(),
        FlashVsrConfig::canonical()
    );
}

#[test]
fn window_attention_shifted_inward_matches_dense_masked_reference() {
    let mut rng = DeterministicNoiseRng::new(1337);

    let (batch, frames, height, width, heads, head_dim) = (2, 3, 7, 9, 2, 16);
    let hw = height * width;
    let q_vals = rng.next_gaussian_vec(batch * hw * heads * head_dim);
    let k_vals = rng.next_gaussian_vec(batch * frames * hw * heads * head_dim);
    let v_vals = rng.next_gaussian_vec(batch * frames * hw * heads * head_dim);

    let q_sh = [batch, hw, heads, head_dim];
    let k_sh = [batch, frames * hw, heads, head_dim];

    for window in [[4, 6], [3, 5], [7, 4], [10, 12]] {
        let got_vals =
            window_attention(&q_vals, &k_vals, &v_vals, q_sh, k_sh, height, width, window, DType::F32)
                .unwrap();
        let expected = dense_window_attention_ref(
            &q_vals, &k_vals, &v_vals, batch, frames, height, width, heads, head_dim, window,
        );
        let max_err = got_vals
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "window_attention parity failed for window={window:?}: max_err={max_err}"
        );
    }

    // BF16 parity check.
    let got_bf = window_attention(
        &q_vals,
        &k_vals,
        &v_vals,
        q_sh,
        k_sh,
        height,
        width,
        [4, 6],
        DType::Bf16,
    )
    .unwrap();
    let expected = dense_window_attention_ref(
        &q_vals, &k_vals, &v_vals, batch, frames, height, width, heads, head_dim, [4, 6],
    );
    let max_bf_err = got_bf
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_bf_err < 3e-2, "BF16 window_attention max_err={max_bf_err}");
}

#[test]
fn local_attention_half_open_gqa_matches_dense_masked_reference() {
    let mut rng = DeterministicNoiseRng::new(2026);

    // FlashVSR-like GQA (8Q / 2KV) across 2 condition planes ([6, 6]) + 2 video planes ([4, 4]).
    let (batch, height, width, hq, hk, head_dim) = (2, 6, 7, 8, 2, 16);
    let hw = height * width;
    let windows: Vec<SpatialWindow> = vec![[6, 6], [6, 6], [4, 4], [4, 4]];
    let planes = windows.len();

    let q_vals = rng.next_gaussian_vec(batch * hw * hq * head_dim);
    let k_vals = rng.next_gaussian_vec(batch * planes * hw * hk * head_dim);
    let v_vals = rng.next_gaussian_vec(batch * planes * hw * hk * head_dim);

    let q_sh = [batch, hw, hq, head_dim];
    let k_sh = [batch, planes * hw, hk, head_dim];

    let got_vals =
        local_attention(&q_vals, &k_vals, &v_vals, q_sh, k_sh, height, width, &windows, DType::F32)
            .unwrap();
    let expected = dense_local_attention_ref(
        &q_vals, &k_vals, &v_vals, batch, height, width, hq, hk, head_dim, &windows,
    );
    let max_err = got_vals
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-4, "local_attention GQA parity failed: max_err={max_err}");

    // Single-plane condition self-attention fast path (window/2 >= max(H, W)).
    let k1_vals = rng.next_gaussian_vec(batch * hw * hk * head_dim);
    let v1_vals = rng.next_gaussian_vec(batch * hw * hk * head_dim);
    let got_full = local_attention(
        &q_vals,
        &k1_vals,
        &v1_vals,
        q_sh,
        [batch, hw, hk, head_dim],
        height,
        width,
        &[[16, 16]],
        DType::F32,
    )
    .unwrap();
    let expected_full = dense_local_attention_ref(
        &q_vals, &k1_vals, &v1_vals, batch, height, width, hq, hk, head_dim, &[[16, 16]],
    );
    let max_full_err = got_full
        .iter()
        .zip(expected_full.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_full_err < 1e-4,
        "full-plane local_attention max_err={max_full_err}"
    );

    // BF16 GQA parity check.
    let got_bf = local_attention(
        &q_vals,
        &k_vals,
        &v_vals,
        q_sh,
        k_sh,
        height,
        width,
        &windows,
        DType::Bf16,
    )
    .unwrap();
    let max_bf_err = got_bf
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_bf_err < 3e-2, "BF16 local_attention max_err={max_bf_err}");
}

#[test]
fn kv_ring_cache_slot_order_and_eviction_match_upstream() {
    let mut ring = KvRingCache::new(4).unwrap();

    let expected_slots: &[&[usize]] = &[
        &[0],
        &[0, 1],
        &[0, 1, 2],
        &[0, 1, 2, 3],
        &[4, 1, 2, 3],
        &[4, 5, 2, 3],
        &[4, 5, 6, 3],
    ];
    for (step, &exp) in expected_slots.iter().enumerate() {
        assert_eq!(ring.count(), step);
        assert_eq!(ring.slots().as_slice(), exp);
        for &slot_frame in exp {
            if slot_frame != step {
                assert!(ring.kv(slot_frame, 0).is_ok());
            }
        }
        ring.keep(vec![(vec![step as u8; 4], vec![step as u8; 4])]);
        assert!(ring.stored_frames() <= 4);
    }
    assert_eq!(ring.stored_frames(), 4);
    assert!(ring.kv(2, 0).is_err());
    assert!(ring.kv(3, 0).is_ok());
    assert!(ring.kv(6, 0).is_ok());
}

#[test]
fn output_sizes_padding_and_finishing_match_relayvsr_presets() {
    assert_eq!(
        output_sizes(640, 360, Resolution::Hd1080p, None).unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    assert_eq!(
        output_sizes(640, 360, Resolution::Qhd1440p, None).unwrap(),
        ((2560, 1440), (2560, 1440))
    );
    assert_eq!(
        output_sizes(640, 360, Resolution::Uhd2160p, None).unwrap(),
        ((3840, 2160), (3840, 2160))
    );
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, None).unwrap(),
        ((1080, 1080), (1080, 1080))
    );
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, Some(AspectRatio::Ratio16x9)).unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    assert_eq!(
        output_sizes(360, 640, Resolution::Hd1080p, None).unwrap(),
        ((1080, 1920), (1080, 1920))
    );
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, Some(AspectRatio::Custom(9, 16))).unwrap(),
        ((1080, 1080), (1080, 1920))
    );
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, Some(AspectRatio::Custom(4, 3))).unwrap(),
        ((1080, 1080), (1440, 1080))
    );

    let src = RgbFrame::new(10, 6, vec![255u8; 10 * 6 * 3]).unwrap();
    let (padded, ph, pw) = frame_rgb8_to_padded_f32(&src).unwrap();
    assert_eq!((ph, pw), (8, 16));
    let up4 = bilinear_upsample_2d_f32(&padded, [1, 3, ph, pw], 32, 64).unwrap();
    assert_eq!(up4.len(), 3 * 32 * 64);
    let finished = finish_frame_to_rgb8(&up4, 32, 64, 10, 6, (20, 12), (24, 16)).unwrap();
    assert_eq!((finished.width, finished.height), (24, 16));
    assert_eq!(&finished.rgb[0..3], &[0, 0, 0]);
    let center = (8 * 24 + 12) * 3;
    assert_eq!(&finished.rgb[center..center + 3], &[255, 255, 255]);
}

#[test]
fn invalid_configs_windows_and_shapes_fail_loudly_with_error_config() {
    // 1. WanVsrConfig negative cases.
    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.dim = 0;
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.dim = 40;
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.rope_spans = [6, 4, 4];
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.rope_spans = [7, 5, 4];
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.window_size = [0, 4];
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.ring_keyframes = 0;
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.ring_keyframes = 9;
    bad_wan.temporal_rope_training_frames = 8;
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    // 2. FlashVsrConfig negative cases.
    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.depth = 0;
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.kv_heads = 3;
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.cond_window = [3, 4];
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.video_window = [0, 2];
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.rope_spans = [2, 2, 2];
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    // 3. Cross-component channel mismatch.
    let mut bad_pair = RelayVsrConfig::tiny_test();
    bad_pair.flash.condition_channels = 12;
    assert!(matches!(bad_pair.validate(), Err(Error::Config(_))));

    // 4. UpscaleOptions invalid window_size.
    let bad_opts = UpscaleOptions {
        window_size: 1,
        ..UpscaleOptions::default()
    };
    assert!(matches!(bad_opts.validate(), Err(Error::Config(_))));
    let bad_opts2 = UpscaleOptions {
        window_size: 65,
        ..UpscaleOptions::default()
    };
    assert!(matches!(bad_opts2.validate(), Err(Error::Config(_))));

    // 5. Attention & ring-cache negative tests.
    let z = vec![0.0_f32; 16];
    let sh = [1, 4, 2, 2];
    assert!(matches!(
        window_attention(&z, &z, &z, sh, sh, 2, 2, [0, 2], DType::F32),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        window_attention(&z, &z, &z, sh, sh, 3, 2, [2, 2], DType::F32),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        local_attention(&z, &z, &z, sh, sh, 2, 2, &[], DType::F32),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        local_attention(&z, &z, &z, sh, sh, 2, 2, &[[3, 2]], DType::F32),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        local_attention(&z, &z, &z, sh, sh, 2, 2, &[[2, 2], [2, 2]], DType::F32),
        Err(Error::Config(_))
    ));
    assert!(matches!(KvRingCache::new(0), Err(Error::Config(_))));

    // 6. Malformed RgbFrame & malformed component tensor ranks return Error::Config.
    let zero_rgb = RgbFrame {
        width: 0,
        height: 4,
        rgb: Vec::new(),
    };
    assert!(matches!(
        frame_rgb8_to_padded_f32(&zero_rgb),
        Err(Error::Config(_))
    ));
    let truncated_rgb = RgbFrame {
        width: 4,
        height: 4,
        rgb: vec![0u8; 5],
    };
    assert!(matches!(
        frame_rgb8_to_padded_f32(&truncated_rgb),
        Err(Error::Config(_))
    ));

    let mut bad_wan_shapes: BTreeMap<String, Vec<u64>> = WanVsrConfig::canonical()
        .expected_tensors()
        .unwrap()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    bad_wan_shapes.insert("lq_proj.conv1.weight".into(), vec![]);
    let bad_wan_comp = component_from_shapes("wan", "WanVSR", &bad_wan_shapes);
    assert!(matches!(
        WanVsrConfig::from_component(&bad_wan_comp),
        Err(Error::Config(_))
    ));

    let mut bad_flash_shapes: BTreeMap<String, Vec<u64>> = FlashVsrConfig::canonical()
        .expected_tensors()
        .unwrap()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    bad_flash_shapes.insert("backbone.blocks.0.attention.key_norm.weight".into(), vec![]);
    let bad_flash_comp = component_from_shapes("flash", "FlashVSR", &bad_flash_shapes);
    assert!(matches!(
        FlashVsrConfig::from_component(&bad_flash_comp),
        Err(Error::Config(_))
    ));
}

#[test]
fn relayvsr_cuda_spatial_macro_tiling_bounds_launches_and_covers_all_queries() {
    use crate::attention::{coalesce_shifted_axis_groups, coalesce_truncated_axis_groups};

    let y_trunc = coalesce_truncated_axis_groups(64, &[48, 24]);
    let x_trunc = coalesce_truncated_axis_groups(96, &[48, 24]);
    assert!(
        y_trunc.len() * x_trunc.len() <= 96,
        "expected <= 96 FlashVSR tiles on 64x96, got {}x{}={}",
        y_trunc.len(),
        x_trunc.len(),
        y_trunc.len() * x_trunc.len()
    );
    let mut cursor = 0usize;
    for g in &y_trunc {
        assert_eq!(g.q_start, cursor);
        assert!(g.q_len > 0);
        for &(k_start, k_len) in &g.run_ranges {
            assert!(k_start <= g.q_start);
            assert!(k_start + k_len >= g.q_start + g.q_len);
            assert!(k_start + k_len <= 64);
        }
        cursor += g.q_len;
    }
    assert_eq!(cursor, 64);

    let y_4k = coalesce_truncated_axis_groups(136, &[48, 24]);
    let x_4k = coalesce_truncated_axis_groups(240, &[48, 24]);
    assert!(y_4k.len() <= 16 && x_4k.len() <= 16);

    let y_shift = coalesce_shifted_axis_groups(32, 22);
    let x_shift = coalesce_shifted_axis_groups(48, 40);
    assert!(y_shift.len() * x_shift.len() <= 32);
    let mut sc = 0usize;
    for g in &y_shift {
        assert_eq!(g.q_start, sc);
        assert!(g.k_start <= g.q_start);
        assert!(g.k_start + g.k_len >= g.q_start + g.q_len);
        assert!(g.k_start + g.k_len <= 32);
        sc += g.q_len;
    }
    assert_eq!(sc, 32);
}

fn is_wan_block_linear_weight(key: &str) -> bool {
    if !key.starts_with("blocks.") {
        return false;
    }
    const SUFFIXES: &[&str] = &[
        ".attn1.to_q.weight",
        ".attn1.to_k.weight",
        ".attn1.to_v.weight",
        ".attn1.to_out.0.weight",
        ".attn2.to_q.weight",
        ".attn2.to_k.weight",
        ".attn2.to_v.weight",
        ".attn2.to_out.0.weight",
        ".ffn.net.0.proj.weight",
        ".ffn.net.2.weight",
    ];
    SUFFIXES.iter().any(|suffix| key.ends_with(suffix))
}

#[test]
fn relayvsr_int8_convrot_header_spec_and_resolver_encodings() {
    let headers_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tensorfs-tools/vectors/relayvsr-headers");
    let wan_hdr = read_safetensors_header(&headers_dir.join("wan.safetensors.header"));
    assert_eq!(wan_hdr.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);

    let mut int8_keys = Vec::new();
    let mut plain_keys = Vec::new();
    let mut tensors = Vec::with_capacity(wan_hdr.len());
    let mut max_len = 0u64;

    for (key, shape) in &wan_hdr {
        if is_wan_block_linear_weight(key) {
            assert_eq!(shape.len(), 2, "{key} expected rank-2 shape, got {shape:?}");
            let (rows, cols) = (shape[0], shape[1]);
            assert_eq!(
                cols % 256,
                0,
                "{key} shape {shape:?} must be 256-aligned for int8.convrot(256)"
            );
            let weight_len = rows * cols;
            let scale_len = rows * 4;
            max_len = max_len.max(weight_len).max(scale_len);
            tensors.push(TfsTensor {
                key: key.clone(),
                dtype: TfsDtype::BF16,
                shape: shape.clone(),
                body: Body::Encoded {
                    encoding: Encoding::int8_convrot(256),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: TfsDtype::I8,
                            shape: vec![rows, cols],
                            chunk: 0,
                            offset: 0,
                            length: weight_len,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: TfsDtype::F32,
                            shape: vec![rows],
                            chunk: 0,
                            offset: 0,
                            length: scale_len,
                        },
                    ],
                },
            });
            int8_keys.push(key.clone());
        } else {
            let len = TfsDtype::BF16
                .byte_len(shape)
                .expect("valid BF16 tensor byte_len");
            max_len = max_len.max(len);
            tensors.push(TfsTensor {
                key: key.clone(),
                dtype: TfsDtype::BF16,
                shape: shape.clone(),
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: len,
                }),
            });
            plain_keys.push(key.clone());
        }
    }

    assert_eq!(int8_keys.len(), 300);
    assert_eq!(plain_keys.len(), 534);

    let wan_comp = Component {
        name: "wan".into(),
        class: ClassRef::new("relayvsr", "0.2.0", "WanVSR"),
        config: TfsConfig::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let header = Header::new(
        vec![ObjectRef {
            sha256: "0".repeat(64),
            length: max_len,
        }],
        None,
        vec![wan_comp],
        BTreeMap::new(),
    )
    .expect("construct synthetic RelayVSR int8.convrot header");

    let comp = header.component("wan").expect("wan component");
    assert!(looks_like_wan_vsr_component(comp));
    assert_eq!(
        WanVsrConfig::from_component(comp).expect("infer WanVsrConfig from int8 header"),
        WanVsrConfig::canonical()
    );

    let spec = CheckpointSpec::from_header(&header, "wan").expect("CheckpointSpec::from_header");
    assert!(spec.unsupported_keys.is_empty());
    assert_eq!(spec.available_keys.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);

    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_from_header(WeightSlot::DEFAULT, &header, "wan")
        .expect("MemoryWeightResolver::insert_from_header");
    assert_eq!(resolver.len(), WAN_VSR_EXPECTED_TENSOR_COUNT);

    for key in &int8_keys {
        assert_eq!(spec.lane_for(key), QuantLane::Int8ConvRot);
        assert_eq!(
            resolver.resolve(WeightSlot::DEFAULT, key).unwrap().encoding,
            WeightEncoding::Int8
        );
    }
    for key in &plain_keys {
        assert_eq!(spec.lane_for(key), QuantLane::Bf16);
        assert_eq!(
            resolver.resolve(WeightSlot::DEFAULT, key).unwrap().encoding,
            WeightEncoding::Bf16
        );
    }
}

#[test]
fn relayvsr_finish_frame_to_rgb8_and_lut_match_reference_formula() {
    // 1. Verify all 65,536 BF16 bit patterns in `bf16_to_rgb8_lut`.
    let lut = bf16_to_rgb8_lut();
    for bits in 0u32..65536 {
        let v = bf16_bits_to_f32(bits as u16);
        let exp = ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
        assert_eq!(lut[bits as usize], exp);
    }

    // 2. Verify `frame_rgb8_to_padded_f32` and `frame_rgb8_to_padded_bf16_bytes` LUT parity
    //    across all 256 u8 values + non-multiple-of-8 replicate padding (`13x11 -> 16x16`).
    let (w, h) = (13, 11);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for i in 0..(w * h * 3) {
        rgb.push((i % 256) as u8);
    }
    let frame = RgbFrame::new(w, h, rgb.clone()).unwrap();

    let (out_w, out_h) = (16, 16);
    let plane = out_w * out_h;
    let mut ref_f32 = vec![0.0_f32; 3 * plane];
    for y in 0..out_h {
        let sy = y.min(h - 1);
        for x in 0..out_w {
            let sx = x.min(w - 1);
            let src = (sy * w + sx) * 3;
            for c in 0..3 {
                ref_f32[c * plane + y * out_w + x] = (rgb[src + c] as f32) / 127.5 - 1.0;
            }
        }
    }

    let (got_f32, gh, gw) = frame_rgb8_to_padded_f32(&frame).unwrap();
    assert_eq!((gh, gw), (out_h, out_w));
    assert_eq!(got_f32, ref_f32);

    let (got_bf16, bh, bw) = frame_rgb8_to_padded_bf16_bytes(&frame).unwrap();
    assert_eq!((bh, bw), (out_h, out_w));
    let ref_bf16 = encode_f32_slice(&ref_f32, DType::Bf16).unwrap();
    assert_eq!(got_bf16, ref_bf16);

    // 3. Verify `finish_frame_to_rgb8` exact-fit, letterboxed, area-downscale, and bicubic-upscale.
    let (src_w, src_h) = (7, 5);
    let (crop_w, crop_h) = (src_w * 4, src_h * 4);
    let (pad_w, pad_h) = (32, 32);
    let mut pad_vals = vec![0.0_f32; 3 * pad_h * pad_w];
    for c in 0..3 {
        for y in 0..pad_h {
            for x in 0..pad_w {
                let idx = (c * pad_h + y) * pad_w + x;
                let t = ((idx * 37 + c * 101) % 509) as f32 / 508.0;
                pad_vals[idx] = -1.25 + 2.5 * t;
            }
        }
    }
    let exact = finish_frame_to_rgb8(&pad_vals, pad_h, pad_w, src_w, src_h, (crop_w, crop_h), (crop_w, crop_h)).unwrap();
    assert_eq!((exact.width, exact.height), (crop_w, crop_h));
    let lb = finish_frame_to_rgb8(&pad_vals, pad_h, pad_w, src_w, src_h, (crop_w, crop_h), (36, 26)).unwrap();
    assert_eq!((lb.width, lb.height), (36, 26));
    assert_eq!(&lb.rgb[0..3], &[0, 0, 0]);
    let down = finish_frame_to_rgb8(&pad_vals, pad_h, pad_w, src_w, src_h, (14, 10), (16, 12)).unwrap();
    assert_eq!((down.width, down.height), (16, 12));
    let up = finish_frame_to_rgb8(&pad_vals, pad_h, pad_w, src_w, src_h, (42, 30), (48, 32)).unwrap();
    assert_eq!((up.width, up.height), (48, 32));
}

// Author-platform proof test: multi-window streaming across KV-ring wrap, warm plan-cache reuse
// (0 B pinned weight movement across warm invokes), and deterministic OOM step-down parity for
// BOTH `WanVSR` and `FlashVSR`!
#[test]
fn author_warm_plan_cache_zero_pinned_movement_and_oom_stepdown_parity() {
    let cfg = RelayVsrConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm120);
    let (w, h) = (16, 16);
    let frames: Vec<RgbFrame> = (0..10usize)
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
    let opts = UpscaleOptions {
        resolution: Resolution::Hd1080p,
        aspect_ratio: None,
        window_size: 3, // 6 keyframes across 10 frames -> wraps 4-slot KV ring
        seed: 42,
    };

    // 1. Cold & warm multi-window streaming runs in F32 + BF16.
    for dtype in [DType::F32, DType::Bf16] {
        let mut pipe = RelayVsrPipeline::synthetic(Arc::clone(&engine), &cfg, 101, 202, dtype).unwrap();
        let cold = pipe.upscale_rgb_frames(&frames, &opts).unwrap();
        assert_eq!(cold.frames.len(), frames.len());
        assert!(cold.keyframes_generated >= 5);
        let wan_misses_after_cold = pipe.wan.plan_cache_misses();
        let flash_misses_after_cold = pipe.flash.plan_cache_misses();

        // Warm second invoke must be bit-identical with 0 plan cache misses & 0 B pinned uploads!
        let warm = pipe.upscale_rgb_frames(&frames, &opts).unwrap();
        assert_eq!(warm.frames, cold.frames, "warm run must be bit-identical ({dtype})");
        assert_eq!(pipe.wan.plan_cache_misses(), wan_misses_after_cold);
        assert_eq!(pipe.flash.plan_cache_misses(), flash_misses_after_cold);
        assert!(pipe.wan.plan_cache_hits() > 0);
        assert!(pipe.flash.plan_cache_hits() > 0);
        assert_eq!(pipe.wan.backend_stats().pinned_bytes_uploaded_last_run, 0);
        assert_eq!(pipe.flash.backend_stats().pinned_bytes_uploaded_last_run, 0);
    }

    // 2. OOM step-down parity on `WanVSR` (`AllBlocksAndHead` 2-block ladder).
    let (h_img, w_img) = (64, 64);
    let (lh, lw) = (4, 4);
    let up_vals: Vec<f32> = (0..(3 * h_img * w_img))
        .map(|i| ((i % 101) as f32) / 50.0 - 1.0)
        .collect();
    let noise_vals: Vec<f32> = (0..(cfg.wan.in_channels * lh * lw))
        .map(|i| (((i * 13) % 89) as f32) / 44.0 - 1.0)
        .collect();
    let mut wan_ref = WanVsr::synthetic(Arc::clone(&engine), &cfg.wan, 77, DType::F32).unwrap();
    let mut ring_ref = wan_ref.new_ring().unwrap();
    let ref_lat = wan_ref
        .keyframe(&up_vals, [1, 3, h_img, w_img], &noise_vals, [1, cfg.wan.in_channels, lh, lw], &mut ring_ref)
        .unwrap();

    let wan_graph = record_wan_all_blocks_and_head_graph(
        &cfg.wan,
        1,
        2,
        2,
        1,
        0,
        DType::F32,
        false,
        &wan_ref.build_resolver(),
    )
    .unwrap();
    let wan_ladder = compile_plan_ladder_prepared(
        &wan_graph,
        ExecTarget::CpuFallback,
        &HardwareBudget {
            usable_vram_bytes: 512 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        },
        |_, _| Ok(0),
    )
    .unwrap();
    assert!(wan_ladder.plans.len() >= 2);
    let wan_tier0 = wan_ladder.plans[0].peak_total_vram_bytes;
    let wan_tight = wan_ladder.plans.last().unwrap().peak_total_vram_bytes;
    assert!(wan_tight < wan_tier0);

    let mut wan_oom = WanVsr::synthetic(Arc::clone(&engine), &cfg.wan, 77, DType::F32).unwrap();
    wan_oom.set_oom_limit_bytes(Some(wan_tier0.saturating_sub(1)));
    let mut ring_oom = wan_oom.new_ring().unwrap();
    let oom_lat = wan_oom
        .keyframe(&up_vals, [1, 3, h_img, w_img], &noise_vals, [1, cfg.wan.in_channels, lh, lw], &mut ring_oom)
        .unwrap();
    assert!(wan_oom.last_step_downs() >= 1, "WanVSR must step down on tight oom_limit_bytes");
    let max_wan_err: f32 = ref_lat
        .iter()
        .zip(oom_lat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(max_wan_err < 1e-6, "WanVSR OOM step-down parity max_err={max_wan_err}");

    // 3. OOM step-down parity on `FlashVSR` (`DecodeAll` 2-block ladder).
    let mut flash_ref = FlashVsr::synthetic(Arc::clone(&engine), &cfg.flash, 88, DType::F32).unwrap();
    let cond = flash_ref.condition(&ref_lat, [1, cfg.flash.condition_channels, lh, lw]).unwrap();
    let lr_frame = vec![0.25_f32; 3 * 16 * 16];
    let (dec_ref, _) = flash_ref
        .decode(&lr_frame, [1, 3, 16, 16], &cond, &cond, &crate::FlashHistory::empty())
        .unwrap();

    let flash_graph = record_flash_decode_blocks_and_head_graph(
        &cfg.flash,
        1,
        lh,
        lw,
        0,
        DType::F32,
        false,
        &flash_ref.build_resolver(),
    )
    .unwrap();
    let flash_ladder = compile_plan_ladder_prepared(
        &flash_graph,
        ExecTarget::CpuFallback,
        &HardwareBudget {
            usable_vram_bytes: 512 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        },
        |_, _| Ok(0),
    )
    .unwrap();
    assert!(flash_ladder.plans.len() >= 2);
    let flash_tier0 = flash_ladder.plans[0].peak_total_vram_bytes;
    let flash_tight = flash_ladder.plans.last().unwrap().peak_total_vram_bytes;
    assert!(flash_tight < flash_tier0);

    let mut flash_oom = FlashVsr::synthetic(Arc::clone(&engine), &cfg.flash, 88, DType::F32).unwrap();
    let cond_oom = flash_oom.condition(&ref_lat, [1, cfg.flash.condition_channels, lh, lw]).unwrap();
    flash_oom.set_oom_limit_bytes(Some(flash_tier0.saturating_sub(1)));
    let (dec_oom, _) = flash_oom
        .decode(&lr_frame, [1, 3, 16, 16], &cond_oom, &cond_oom, &crate::FlashHistory::empty())
        .unwrap();
    assert!(flash_oom.last_step_downs() >= 1, "FlashVSR must step down on tight oom_limit_bytes");
    let max_flash_err: f32 = dec_ref
        .iter()
        .zip(dec_oom.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(max_flash_err < 1e-6, "FlashVSR OOM step-down parity max_err={max_flash_err}");
}

// Verify cooperative cancellation in streaming mode AND strict SM120 `cuda_bind` kernel-domain
// compliance across EVERY recorded canonical BF16 `WanVSR` AND `FlashVSR` subgraph!
#[test]
fn author_cancellation_and_sm120_cuda_bind_domain() {
    let cfg = RelayVsrConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm120);
    let mut pipe = RelayVsrPipeline::synthetic(engine, &cfg, 11, 22, DType::F32).unwrap();
    let frames = vec![RgbFrame::new(8, 8, vec![80u8; 8 * 8 * 3]).unwrap(); 5];
    let opts = UpscaleOptions {
        resolution: Resolution::Hd1080p,
        aspect_ratio: None,
        window_size: 3,
        seed: 7,
    };
    let cancel = AtomicBool::new(false);
    let mut emitted = 0usize;
    let err = pipe
        .upscale_rgb_frames_streaming(&frames, &opts, Some(&cancel), |_f| {
            emitted += 1;
            cancel.store(true, Ordering::Release);
            Ok(())
        })
        .expect_err("cancelled streaming upscale must return Err(Cancelled)");
    assert!(matches!(err, Error::Cancelled), "expected Cancelled, got {err:?}");
    assert_eq!(emitted, 1);

    // Exact `crates/strassen/src/exec/cuda_bind.rs` kernel_domain allowlist.
    const CUDA_BIND_ALLOWLIST: &[&str] = &[
        "rms_norm_bf16",
        "rms_norm_f16",
        "rms_norm_f32",
        "layer_norm_bf16",
        "layer_norm_f16",
        "layer_norm_f32",
        "group_norm_bf16",
        "group_norm_f16",
        "cublaslt_matmul_bf16",
        "cublaslt_matmul_f16",
        "cublaslt_matmul_f32",
        "cuda_backend::modulate_linear",
        "flash_attention_bf16",
        "flash_attention_d128_causal",
        "attention_int8_mma",
        "cudnn_sdpa_bf16",
        "cudnn_sdpa_causal_bf16",
        "cudnn_sdpa_f16",
        "cudnn_sdpa_causal_f16",
        "cuda_backend::rope",
        "qk_norm_rope_bf16",
        "cuda_backend::silu_mul",
        "cudnn_conv2d_bf16",
        "cudnn_conv2d_f16",
        "cuda_backend::conv2d_f32",
        "conv3d_bf16",
        "conv3d_f16",
        "conv3d_f32",
        "cuda_backend::elementwise",
        "cast",
        "copy_strided",
        "cuda_backend::concat",
        "cuMemcpyHtoDAsync",
        "block_enter",
        "block_exit",
    ];
    let allow: BTreeSet<&str> = CUDA_BIND_ALLOWLIST.iter().copied().collect();
    let gpu_budget = HardwareBudget {
        usable_vram_bytes: 24 * 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    };

    // Build canonical BF16 resolvers straight from the manifest derivations (0 weight allocs!).
    let wan_cfg = WanVsrConfig::canonical();
    let (wan_shared, wan_blocks) = derive_wan_manifest_from_author_forward(&wan_cfg).unwrap();
    let mut wan_res = MemoryWeightResolver::new();
    for (k, sh) in wan_shared.into_iter().chain(wan_blocks.into_iter().flatten()) {
        let rsh = if k == "lq_proj.norm1.weight" {
            vec![wan_cfg.lq_proj_hidden_dim1]
        } else if k == "lq_proj.norm2.weight" {
            vec![wan_cfg.lq_proj_hidden_dim2]
        } else {
            sh
        };
        wan_res.insert_bf16(WeightSlot::DEFAULT, &k, rsh).unwrap();
    }

    let flash_cfg = FlashVsrConfig::canonical();
    let (flash_shared, flash_blocks) = derive_flash_manifest_from_author_forward(&flash_cfg).unwrap();
    let mut flash_res = MemoryWeightResolver::new();
    for (k, sh) in flash_shared.into_iter().chain(flash_blocks.into_iter().flatten()) {
        flash_res.insert_bf16(WeightSlot::DEFAULT, &k, sh).unwrap();
    }

    let graphs = [
        ("wan_cond_embedder", record_wan_condition_embedder_graph(&wan_cfg, DType::Bf16, &wan_res).unwrap()),
        ("wan_cross_kv", record_wan_block_cross_kv_graph(&wan_cfg, 0, 1, DType::Bf16, &wan_res).unwrap()),
        ("wan_patch_emb", record_wan_patch_embedding_graph(&wan_cfg, 1, 4, 4, DType::Bf16, &wan_res).unwrap()),
        ("wan_lq_conv1", record_wan_lq_conv1_graph(&wan_cfg, 1, 4, 4, DType::Bf16, &wan_res).unwrap()),
        ("wan_lq_norm1", record_wan_lq_norm1_silu_graph(&wan_cfg, 1, 16, DType::Bf16, &wan_res).unwrap()),
        ("wan_lq_conv2", record_wan_lq_conv2_graph(&wan_cfg, 1, 4, 4, DType::Bf16, &wan_res).unwrap()),
        ("wan_lq_norm2", record_wan_lq_norm2_out_graph(&wan_cfg, 1, 4, DType::Bf16, &wan_res).unwrap()),
        ("wan_block_windowed", record_wan_block_graph(&wan_cfg, 0, 1, 4, 4, 2, 1, DType::Bf16, true, &wan_res).unwrap()),
        ("wan_head", record_wan_head_graph(&wan_cfg, 1, 4, DType::Bf16, &wan_res).unwrap()),
        ("flash_lr_conv", record_flash_lr_conv_graph(&flash_cfg, 1, 16, 16, DType::Bf16, &flash_res).unwrap()),
        ("flash_cond_conv", record_flash_cond_conv_graph(&flash_cfg, 1, 4, 4, DType::Bf16, &flash_res).unwrap()),
        ("flash_cond_10blocks", record_flash_condition_blocks_graph(&flash_cfg, 1, 4, 4, DType::Bf16, true, &flash_res).unwrap()),
        ("flash_decode_10blocks_hist1", record_flash_decode_blocks_and_head_graph(&flash_cfg, 1, 4, 4, 1, DType::Bf16, true, &flash_res).unwrap()),
    ];

    for (name, g) in &graphs {
        let ladder = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &gpu_budget, |_, choice| {
            Ok(if choice.workspace_query.is_some() { 4096 } else { 0 })
        })
        .unwrap_or_else(|e| panic!("SM120 plan compilation failed for RelayVSR graph `{name}`: {e}"));
        let primary = ladder.plans.first().expect("at least one plan");
        for op in &primary.schedule {
            if let ScheduleOp::ComputeNode { kernel_id, .. } = op {
                assert!(
                    allow.contains(kernel_id.as_str()),
                    "RelayVSR graph `{name}` scheduled `{kernel_id}` which is NOT in cuda_bind.rs!"
                );
            }
        }
    }
}
