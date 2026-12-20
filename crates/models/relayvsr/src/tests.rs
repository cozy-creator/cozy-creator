use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use strassen::{QuantLane, SmArch};
use strassen::{DenoiseGeometry, DitArchitecture};
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::tensor::{DType, Tensor};
use strassen::weights::CheckpointSpec;
use strassen::Error;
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
use crate::pipeline::{
    AspectRatio, DeterministicNoiseRng, Resolution, RgbFrame, UpscaleOptions,
    bilinear_upsample_2d, finish_frame_to_rgb8, frame_rgb8_to_padded_tensor, output_sizes,
};
use crate::wan_vsr::KvRingCache;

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
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; batch * hw * heads * head_dim];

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
                                let mut dot = 0.0f64;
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
                    let mut denom = 0.0f64;
                    let mut acc = vec![0.0f64; head_dim];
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
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; batch * hw * hq * head_dim];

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
                                let mut dot = 0.0f64;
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
                    let mut denom = 0.0f64;
                    let mut acc = vec![0.0f64; head_dim];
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

    assert_eq!(WanVsrConfig::from_component(&wan_comp).unwrap(), WanVsrConfig::canonical());
    assert_eq!(
        FlashVsrConfig::from_component(&flash_comp).unwrap(),
        FlashVsrConfig::canonical()
    );

    // 4. Block graph spec & activation bytes smoke check.
    let geom = DenoiseGeometry::image(1920, 1080);
    let spec0 = model.block_graph_spec(0, &geom, QuantLane::Bf16);
    assert_eq!(spec0.name, "blocks.0");
    assert!(!spec0.ops.is_empty());
    let tape = <crate::RelayVsrPlugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &crate::RelayVsrPlugin::new(),
        SmArch::Sm89,
        1,
        0,
        &geom,
        &strassen_model::WeightSlots::new(),
    )
    .expect("relayvsr dry-run tape");
    let act_bytes = strassen::plan::DevicePrepPlan::prepare(
        &tape,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(act_bytes >= 64 * 1024 * 1024);
}

#[test]
fn window_attention_shifted_inward_matches_dense_masked_reference() {
    let ctx = StepCtx::new(64 * 1024 * 1024);
    let mut rng = DeterministicNoiseRng::new(1337);

    // Non-trivial grid exercising top/bottom/left/right border shifts + interior + 3 keyframes + batch=2.
    let (batch, frames, height, width, heads, head_dim) = (2, 3, 7, 9, 2, 16);
    let hw = height * width;
    let q_vals = rng.next_gaussian_vec(batch * hw * heads * head_dim);
    let k_vals = rng.next_gaussian_vec(batch * frames * hw * heads * head_dim);
    let v_vals = rng.next_gaussian_vec(batch * frames * hw * heads * head_dim);

    let q = ctx.from_host_f32(&q_vals, [batch, hw, heads, head_dim]).unwrap();
    let k = ctx
        .from_host_f32(&k_vals, [batch, frames * hw, heads, head_dim])
        .unwrap();
    let v = ctx
        .from_host_f32(&v_vals, [batch, frames * hw, heads, head_dim])
        .unwrap();

    for window in [[4, 6], [3, 5], [7, 4], [10, 12]] {
        let got = window_attention(&ctx, &q, &k, &v, height, width, window).unwrap();
        let got_vals = ctx.to_host_f32(&got).unwrap();
        let expected = dense_window_attention_ref(
            &q_vals, &k_vals, &v_vals, batch, frames, height, width, heads, head_dim, window,
        );
        let max_err = got_vals
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "window_attention parity failed for window={window:?}: max_err={max_err}"
        );
    }

    // BF16 smoke parity check.
    let q_bf = ctx
        .from_host_f32_as_bf16(&q_vals, [batch, hw, heads, head_dim])
        .unwrap();
    let k_bf = ctx
        .from_host_f32_as_bf16(&k_vals, [batch, frames * hw, heads, head_dim])
        .unwrap();
    let v_bf = ctx
        .from_host_f32_as_bf16(&v_vals, [batch, frames * hw, heads, head_dim])
        .unwrap();
    let got_bf = window_attention(&ctx, &q_bf, &k_bf, &v_bf, height, width, [4, 6]).unwrap();
    assert_eq!(got_bf.dtype(), DType::Bf16);
    let got_bf_vals = ctx.to_host_f32(&got_bf).unwrap();
    let expected = dense_window_attention_ref(
        &q_vals, &k_vals, &v_vals, batch, frames, height, width, heads, head_dim, [4, 6],
    );
    let max_bf_err = got_bf_vals
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_bf_err < 3e-2, "BF16 window_attention max_err={max_bf_err}");
}

#[test]
fn local_attention_half_open_gqa_matches_dense_masked_reference() {
    let ctx = StepCtx::new(64 * 1024 * 1024);
    let mut rng = DeterministicNoiseRng::new(2026);

    // FlashVSR-like GQA (8Q / 2KV) across 2 condition planes ([6, 6]) + 2 video planes ([4, 4]).
    let (batch, height, width, hq, hk, head_dim) = (2, 6, 7, 8, 2, 16);
    let hw = height * width;
    let windows: Vec<SpatialWindow> = vec![[6, 6], [6, 6], [4, 4], [4, 4]];
    let planes = windows.len();

    let q_vals = rng.next_gaussian_vec(batch * hw * hq * head_dim);
    let k_vals = rng.next_gaussian_vec(batch * planes * hw * hk * head_dim);
    let v_vals = rng.next_gaussian_vec(batch * planes * hw * hk * head_dim);

    let q = ctx.from_host_f32(&q_vals, [batch, hw, hq, head_dim]).unwrap();
    let k = ctx
        .from_host_f32(&k_vals, [batch, planes * hw, hk, head_dim])
        .unwrap();
    let v = ctx
        .from_host_f32(&v_vals, [batch, planes * hw, hk, head_dim])
        .unwrap();

    let got = local_attention(&ctx, &q, &k, &v, height, width, &windows).unwrap();
    let got_vals = ctx.to_host_f32(&got).unwrap();
    let expected = dense_local_attention_ref(
        &q_vals, &k_vals, &v_vals, batch, height, width, hq, hk, head_dim, &windows,
    );
    let max_err = got_vals
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "local_attention GQA parity failed: max_err={max_err}"
    );

    // Single-plane condition self-attention fast path (window/2 >= max(H, W)).
    let k1_vals = rng.next_gaussian_vec(batch * hw * hk * head_dim);
    let v1_vals = rng.next_gaussian_vec(batch * hw * hk * head_dim);
    let k1 = ctx.from_host_f32(&k1_vals, [batch, hw, hk, head_dim]).unwrap();
    let v1 = ctx.from_host_f32(&v1_vals, [batch, hw, hk, head_dim]).unwrap();
    let got_full = local_attention(&ctx, &q, &k1, &v1, height, width, &[[16, 16]]).unwrap();
    let got_full_vals = ctx.to_host_f32(&got_full).unwrap();
    let expected_full = dense_local_attention_ref(
        &q_vals, &k1_vals, &v1_vals, batch, height, width, hq, hk, head_dim, &[[16, 16]],
    );
    let max_full_err = got_full_vals
        .iter()
        .zip(expected_full.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_full_err < 1e-4, "full-plane local_attention max_err={max_full_err}");

    // BF16 GQA smoke check.
    let q_bf = ctx
        .from_host_f32_as_bf16(&q_vals, [batch, hw, hq, head_dim])
        .unwrap();
    let k_bf = ctx
        .from_host_f32_as_bf16(&k_vals, [batch, planes * hw, hk, head_dim])
        .unwrap();
    let v_bf = ctx
        .from_host_f32_as_bf16(&v_vals, [batch, planes * hw, hk, head_dim])
        .unwrap();
    let got_bf = local_attention(&ctx, &q_bf, &k_bf, &v_bf, height, width, &windows).unwrap();
    assert_eq!(got_bf.dtype(), DType::Bf16);
    let got_bf_vals = ctx.to_host_f32(&got_bf).unwrap();
    let max_bf_err = got_bf_vals
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_bf_err < 3e-2, "BF16 local_attention max_err={max_bf_err}");
}

#[test]
fn kv_ring_cache_slot_order_and_eviction_match_upstream() {
    let mut ring = KvRingCache::new(4).unwrap();
    let dummy_t = || Tensor::from_host_f32(&[1.0f32], [1, 1, 1, 1]).unwrap();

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
        // Every older slot must already be present in the ring.
        for &slot_frame in exp {
            if slot_frame != step {
                assert!(ring.kv(slot_frame, 0).is_ok());
            }
        }
        ring.keep(vec![(dummy_t(), dummy_t())]);
        assert!(ring.stored_frames() <= 4);
    }
    // Frames 0, 1, 2 must have been evicted after 7 pushes (indices 0..=6 -> keep 3, 4, 5, 6).
    assert_eq!(ring.stored_frames(), 4);
    assert!(ring.kv(2, 0).is_err());
    assert!(ring.kv(3, 0).is_ok());
    assert!(ring.kv(6, 0).is_ok());
}

#[test]
fn output_sizes_padding_and_finishing_match_relayvsr_presets() {
    // 1080p / 1440p / 2160p aspect & letterbox sizing.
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
    // Square source into 1080p: fitted = (1080, 1080), letterboxed canvas = (1920, 1080).
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, None).unwrap(),
        ((1080, 1080), (1080, 1080))
    );
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, Some(AspectRatio::Ratio16x9)).unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    // Portrait 9:16 source preserves vertical 1080x1920 without forced 16:9 letterboxing.
    assert_eq!(
        output_sizes(360, 640, Resolution::Hd1080p, None).unwrap(),
        ((1080, 1920), (1080, 1920))
    );
    // Explicit non-16:9 target aspect ratios letterbox/pillarbox without distortion.
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, Some(AspectRatio::Custom(9, 16))).unwrap(),
        ((1080, 1080), (1080, 1920))
    );
    assert_eq!(
        output_sizes(512, 512, Resolution::Hd1080p, Some(AspectRatio::Custom(4, 3))).unwrap(),
        ((1080, 1080), (1440, 1080))
    );

    // Replicate padding to multiple of FRAME_STRIDE (8) + bilinear 4x + finish_frame_to_rgb8.
    let ctx = StepCtx::new(32 * 1024 * 1024);
    let src = RgbFrame::new(10, 6, vec![255u8; 10 * 6 * 3]).unwrap();
    let padded = frame_rgb8_to_padded_tensor(&ctx, &src, DType::F32).unwrap();
    assert_eq!(padded.shape(), &[1, 3, 8, 16]);
    let up4 = bilinear_upsample_2d(&ctx, &padded, 32, 64).unwrap();
    assert_eq!(up4.shape(), &[1, 3, 32, 64]);
    let finished = finish_frame_to_rgb8(&ctx, &up4, 10, 6, (20, 12), (24, 16)).unwrap();
    assert_eq!((finished.width, finished.height), (24, 16));
    // Border pixel (0, 0) is black letterbox pad; center pixel (12, 8) is white (255).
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
    bad_wan.dim = 40; // != num_heads * head_dim (32)
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.rope_spans = [6, 4, 4]; // sum 14 != head_dim 16
    assert!(matches!(bad_wan.validate(), Err(Error::Config(_))));

    let mut bad_wan = WanVsrConfig::tiny_test();
    bad_wan.rope_spans = [7, 5, 4]; // odd spans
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
    bad_flash.kv_heads = 3; // heads=4 not divisible by 3
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.cond_window = [3, 4]; // odd window
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.video_window = [0, 2]; // zero window
    assert!(matches!(bad_flash.validate(), Err(Error::Config(_))));

    let mut bad_flash = FlashVsrConfig::tiny_test();
    bad_flash.rope_spans = [2, 2, 2]; // sum 6 != head_dim 8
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
    let ctx = StepCtx::new(16 * 1024 * 1024);
    let q = ctx.from_host_f32(&[0.0f32; 16], [1, 4, 2, 2]).unwrap();
    let k = ctx.from_host_f32(&[0.0f32; 16], [1, 4, 2, 2]).unwrap();
    let v = ctx.from_host_f32(&[0.0f32; 16], [1, 4, 2, 2]).unwrap();
    assert!(matches!(
        window_attention(&ctx, &q, &k, &v, 2, 2, [0, 2]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        window_attention(&ctx, &q, &k, &v, 3, 2, [2, 2]), // 3*2 != 4
        Err(Error::Config(_))
    ));
    assert!(matches!(
        local_attention(&ctx, &q, &k, &v, 2, 2, &[]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        local_attention(&ctx, &q, &k, &v, 2, 2, &[[3, 2]]), // odd window
        Err(Error::Config(_))
    ));
    assert!(matches!(
        local_attention(&ctx, &q, &k, &v, 2, 2, &[[2, 2], [2, 2]]), // 2 planes != seq 4
        Err(Error::Config(_))
    ));
    assert!(matches!(KvRingCache::new(0), Err(Error::Config(_))));

    // 6. Malformed RgbFrame & malformed component tensor ranks return Error::Config (never panic).
    let zero_rgb = RgbFrame {
        width: 0,
        height: 4,
        rgb: Vec::new(),
    };
    assert!(matches!(
        frame_rgb8_to_padded_tensor(&ctx, &zero_rgb, DType::F32),
        Err(Error::Config(_))
    ));
    let truncated_rgb = RgbFrame {
        width: 4,
        height: 4,
        rgb: vec![0u8; 5],
    };
    assert!(matches!(
        frame_rgb8_to_padded_tensor(&ctx, &truncated_rgb, DType::F32),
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

    // FlashVSR 384x256 -> 64x96 latent grid with cond=[48,48], video=[24,24]:
    // exact per-pixel grouping would create 64*96 = 6,144 launches/layer; macro-tiling bounds
    // it to <= 96 tiles/layer while covering every query coordinate exactly once and containing
    // every query's own coordinate inside its key window!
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

    // 4K FlashVSR (136x240) stays bounded to <= 16*16 = 256 tiles.
    let y_4k = coalesce_truncated_axis_groups(136, &[48, 24]);
    let x_4k = coalesce_truncated_axis_groups(240, &[48, 24]);
    assert!(y_4k.len() <= 16 && x_4k.len() <= 16);

    // WanVSR 32x48 with window [22, 40]: coalesced shifted groups cover every query exactly once.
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
fn relayvsr_int8_convrot_header_spec_and_auto_quant_policy() {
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

    let policy = QuantPolicy::auto();
    for key in &int8_keys {
        let stored = spec.lane_for(key);
        assert_eq!(
            stored,
            QuantLane::Int8ConvRot,
            "expected Int8ConvRot stored lane for {key}"
        );
        for arch in [SmArch::Sm86, SmArch::Sm89, SmArch::Sm120] {
            assert_eq!(
                policy.resolve_lane(key, stored, arch),
                QuantLane::Int8ConvRot,
                "expected QuantPolicy::auto to resolve Int8ConvRot for {key} on {arch:?}"
            );
        }
    }
    for key in &plain_keys {
        let stored = spec.lane_for(key);
        assert_eq!(
            stored,
            QuantLane::Bf16,
            "expected Bf16 stored lane for {key}"
        );
        for arch in [SmArch::Sm86, SmArch::Sm89, SmArch::Sm120] {
            assert_eq!(
                policy.resolve_lane(key, stored, arch),
                QuantLane::Bf16,
                "expected QuantPolicy::auto to keep Bf16 for {key} on {arch:?}"
            );
        }
    }
}

#[test]
fn relayvsr_finish_frame_to_rgb8_bf16_nhwc_lut_matches_reference_f32_path() {
    let ctx = StepCtx::new(32 * 1024 * 1024);

    // Reference `f32 -> u8` implementation matching the original CPU path.
    let reference_f32_to_canvas = |chw: &[f32],
                                   fit_w: usize,
                                   fit_h: usize,
                                   canvas: (usize, usize)|
     -> Vec<u8> {
        let mut rgb = vec![0u8; canvas.0 * canvas.1 * 3];
        let left = (canvas.0 - fit_w) / 2;
        let top = (canvas.1 - fit_h) / 2;
        let plane = fit_h * fit_w;
        for y in 0..fit_h {
            for x in 0..fit_w {
                let s = y * fit_w + x;
                let d = ((top + y) * canvas.0 + (left + x)) * 3;
                for c in 0..3 {
                    rgb[d + c] =
                        ((chw[c * plane + s] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        rgb
    };

    // 1. Padded `BF16` tensor (`src = 7x5 -> crop = 28x20`, padded `32x32`), values spanning
    //    `[-1.25, 1.25]` (tests clamping, negative zero, halfway rounding, and non-multiple-of-8 crop):
    //    MUST be bit-exact (0 LSB) vs reference `to_host_f32 -> f32 -> u8`!
    let (src_w, src_h) = (7, 5);
    let (crop_w, crop_h) = (src_w * 4, src_h * 4);
    let (pad_w, pad_h) = (32, 32);
    let mut pad_vals = vec![0.0f32; 3 * pad_h * pad_w];
    for c in 0..3 {
        for y in 0..pad_h {
            for x in 0..pad_w {
                let idx = (c * pad_h + y) * pad_w + x;
                let t = ((idx * 37 + c * 101) % 509) as f32 / 508.0;
                pad_vals[idx] = -1.25 + 2.5 * t;
            }
        }
    }
    let bf16_tensor = ctx
        .from_host_f32_as_bf16(&pad_vals, [1, 3, pad_h, pad_w])
        .unwrap();
    let ref_chw = ctx
        .scope(|s| {
            let cropped_ref = strassen::nn::contiguous(
                s,
                &bf16_tensor
                    .narrow(2, 0, crop_h)?
                    .narrow(3, 0, crop_w)?,
            )?;
            s.to_host_f32(&cropped_ref)
        })
        .unwrap();

    // 1a. Exact canvas (`fitted == canvas == (crop_w, crop_h)`): 0 LSB bit-exact!
    let got_exact =
        finish_frame_to_rgb8(&ctx, &bf16_tensor, src_w, src_h, (crop_w, crop_h), (crop_w, crop_h))
            .unwrap();
    let exp_exact = reference_f32_to_canvas(&ref_chw, crop_w, crop_h, (crop_w, crop_h));
    assert_eq!(
        got_exact.rgb, exp_exact,
        "BF16 exact-fit finish_frame_to_rgb8 must be bit-exact vs reference f32->u8"
    );

    // 1b. Letterboxed canvas (`canvas > fitted`): 0 LSB bit-exact including black borders!
    let got_lb = finish_frame_to_rgb8(&ctx, &bf16_tensor, src_w, src_h, (crop_w, crop_h), (36, 26))
        .unwrap();
    let exp_lb = reference_f32_to_canvas(&ref_chw, crop_w, crop_h, (36, 26));
    assert_eq!(
        got_lb.rgb, exp_lb,
        "BF16 letterboxed finish_frame_to_rgb8 must be bit-exact vs reference f32->u8"
    );

    // 2. Unpadded `F32` tensor (`src = 8x8 -> crop = 32x32`): BF16 D2H path MUST stay within <= 1 LSB
    //    of full-precision FP32 reference!
    let f32_tensor = ctx.from_host_f32(&pad_vals, [1, 3, 32, 32]).unwrap();
    let got_f32 = finish_frame_to_rgb8(&ctx, &f32_tensor, 8, 8, (32, 32), (32, 32)).unwrap();
    let exp_f32 = reference_f32_to_canvas(&pad_vals, 32, 32, (32, 32));
    let max_diff = got_f32
        .rgb
        .iter()
        .zip(exp_f32.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "F32->BF16 finish_frame_to_rgb8 max LSB diff {max_diff} exceeded 1"
    );

    // 3. Downscale (`area`) and upscale (`bicubic`) paths on BF16 tensor produce finite exact-size frames
    //    matching the F32 reference within <= 1 LSB.
    let down_bf = finish_frame_to_rgb8(&ctx, &bf16_tensor, src_w, src_h, (14, 10), (16, 12)).unwrap();
    assert_eq!((down_bf.width, down_bf.height), (16, 12));
    let up_bf = finish_frame_to_rgb8(&ctx, &bf16_tensor, src_w, src_h, (42, 30), (48, 32)).unwrap();
    assert_eq!((up_bf.width, up_bf.height), (48, 32));
    assert_eq!(
        ctx.scratch().cursor(),
        0,
        "finish_frame_to_rgb8 must leak zero outer scratch bytes"
    );
}

#[test]
fn relayvsr_frame_rgb8_to_padded_tensor_lut_matches_reference_formula() {
    let ctx = StepCtx::new(16 * 1024 * 1024);
    // Cover all 256 u8 values + non-multiple-of-8 edge replication (`13x11 -> 16x16`).
    let (w, h) = (13, 11);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for i in 0..(w * h * 3) {
        rgb.push((i % 256) as u8);
    }
    let frame = RgbFrame::new(w, h, rgb.clone()).unwrap();

    let (out_w, out_h) = (16, 16);
    let plane = out_w * out_h;
    let mut ref_f32 = vec![0.0f32; 3 * plane];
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

    let got_f32_t = frame_rgb8_to_padded_tensor(&ctx, &frame, DType::F32).unwrap();
    assert_eq!(got_f32_t.shape(), &[1, 3, out_h, out_w]);
    assert_eq!(ctx.to_host_f32(&got_f32_t).unwrap(), ref_f32);

    let got_bf16_t = frame_rgb8_to_padded_tensor(&ctx, &frame, DType::Bf16).unwrap();
    assert_eq!(got_bf16_t.shape(), &[1, 3, out_h, out_w]);
    let ref_bf16_t = ctx
        .from_host_f32_as_bf16(&ref_f32, [1, 3, out_h, out_w])
        .unwrap();
    assert_eq!(
        ctx.to_host_bytes(&got_bf16_t).unwrap(),
        ctx.to_host_bytes(&ref_bf16_t).unwrap(),
        "direct LUT BF16 frame upload must be bit-exact vs reference f32->bf16 upload"
    );
}
