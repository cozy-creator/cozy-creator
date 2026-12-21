use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};

use face_detailer::{
    ColorMatchMode, DetectedFace, FaceDetector, FaceEmbedder, FeatheredMask, MatcherConfig,
    cosine_similarity,
};
use strassen::{QuantLane, SmArch};
use strassen::engine::Engine;
use strassen::weights::WeightLoader;
use strassen_media::RgbImage;

use crate::align::{
    ARCFACE_112_TEMPLATE, AlignTemplate, HYPERSWAP_256_TEMPLATE, INSWAPPER_128_TEMPLATE,
    SimilarityTransform, estimate_similarity_transform, paste_back_warped_face,
    warp_affine_rgb_bilinear, warp_face_align,
};
use crate::embedder::{
    ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet, MultiRefConfig, MultiRefIdentity,
};
use crate::occluder::{
    FaceOccluder, OccluderMaskConfig, build_landmark_hull_mask, combine_hull_and_occluder_mask,
};
use crate::pipeline::{FaceSwapConfig, FaceSwapPipeline, SourceIdentity};
use crate::swapper::{
    AdaInLatentSwapper, AdaInSwapperConfig, AdaInSwapperNet, DiffusionFaceSwapBackend,
    FaceSwapBackend, FnAlignedDiffusionRefiner,
};
use crate::temporal::{TemporalFaceTracker, TemporalTrackerConfig};
use crate::{FaceSwapError, Result};

// ============================================================================
// Synthetic Test Fixtures
// ============================================================================

fn make_face(cx: f32, cy: f32, w: f32, h: f32, score: f32) -> DetectedFace {
    let x1 = cx - 0.5 * w;
    let y1 = cy - 0.5 * h;
    let x2 = cx + 0.5 * w;
    let y2 = cy + 0.5 * h;
    let landmarks = [
        [x1 + 0.30 * w, y1 + 0.38 * h],
        [x1 + 0.70 * w, y1 + 0.38 * h],
        [x1 + 0.50 * w, y1 + 0.56 * h],
        [x1 + 0.34 * w, y1 + 0.76 * h],
        [x1 + 0.66 * w, y1 + 0.76 * h],
    ];
    DetectedFace {
        bbox: [x1, y1, x2, y2],
        score,
        landmarks,
    }
}

fn make_gradient_canvas(w: usize, h: usize) -> RgbImage {
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            data[p] = ((x * 200) / w.max(1) + 25).min(255) as u8;
            data[p + 1] = ((y * 180) / h.max(1) + 35).min(255) as u8;
            data[p + 2] = (((x + y) * 140) / (w + h).max(1) + 40).min(255) as u8;
        }
    }
    RgbImage::new(w, h, data).expect("valid gradient canvas")
}

fn fill_rect(img: &mut RgbImage, x1: usize, y1: usize, x2: usize, y2: usize, rgb: [u8; 3]) {
    let x_end = x2.min(img.width);
    let y_end = y2.min(img.height);
    for y in y1..y_end {
        for x in x1..x_end {
            let p = (y * img.width + x) * 3;
            img.data[p] = rgb[0];
            img.data[p + 1] = rgb[1];
            img.data[p + 2] = rgb[2];
        }
    }
}

fn solid_image(w: usize, h: usize, rgb: [u8; 3]) -> RgbImage {
    let mut data = vec![0u8; w * h * 3];
    for px in data.as_chunks_mut::<3>().0 {
        *px = rgb;
    }
    RgbImage::new(w, h, data).expect("valid solid image")
}

/// Deterministic detector returning scripted detections per image width/call sequence.
struct ScriptedDetector {
    frames: Vec<Vec<DetectedFace>>,
    cursor: AtomicUsize,
}

impl ScriptedDetector {
    fn constant(faces: Vec<DetectedFace>) -> Self {
        Self {
            frames: vec![faces],
            cursor: AtomicUsize::new(0),
        }
    }

    fn sequence(frames: Vec<Vec<DetectedFace>>) -> Self {
        Self {
            frames,
            cursor: AtomicUsize::new(0),
        }
    }
}

impl FaceDetector for ScriptedDetector {
    fn detect(&self, _image: &RgbImage) -> face_detailer::Result<Vec<DetectedFace>> {
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed);
        let slot = idx.min(self.frames.len().saturating_sub(1));
        Ok(self.frames[slot].clone())
    }
}

/// Deterministic color-signature embedder mapping mean RGB inside a face crop into an exact
/// unit-normalized 4-D identity basis so multi-face tests have unambiguous cosine separation.
struct ColorKeyEmbedder {
    signatures: HashMap<[u8; 3], Vec<f32>>,
}

impl FaceEmbedder for ColorKeyEmbedder {
    fn embed(
        &self,
        face_crop: &RgbImage,
        _face_in_crop: &DetectedFace,
    ) -> face_detailer::Result<Vec<f32>> {
        let cx = face_crop.width / 2;
        let cy = face_crop.height / 2;
        let p = (cy * face_crop.width + cx) * 3;
        let center_rgb = [
            face_crop.data[p],
            face_crop.data[p + 1],
            face_crop.data[p + 2],
        ];
        // Pick nearest signature color by L1 distance.
        let best = self
            .signatures
            .iter()
            .min_by_key(|(k, _)| {
                (k[0] as i32 - center_rgb[0] as i32).abs()
                    + (k[1] as i32 - center_rgb[1] as i32).abs()
                    + (k[2] as i32 - center_rgb[2] as i32).abs()
            })
            .expect("non-empty signature table");
        Ok(best.1.clone())
    }
}

// ============================================================================
// 1. Umeyama 5-Point Similarity Transform & Warp Tests
// ============================================================================

#[test]
fn umeyama_similarity_exact_roundtrip_and_inverse() {
    let angle = 27.5_f64.to_radians();
    let scale = 1.73_f64;
    let tx = 42.5_f64;
    let ty = -18.25_f64;

    let gt = SimilarityTransform::from_scale_rotation_translation(scale, angle, tx, ty)
        .expect("valid ground-truth similarity");

    let src = ARCFACE_112_TEMPLATE;
    let mut dst = [[0.0_f64; 2]; 5];
    for (i, p) in src.iter().enumerate() {
        dst[i] = gt.apply(p[0], p[1]);
    }

    let fitted = estimate_similarity_transform(&src, &dst).expect("exact Umeyama fit");
    assert!((fitted.scale() - scale).abs() < 1e-10);
    assert!((fitted.rotation_rad() - angle).abs() < 1e-10);
    assert!((fitted.tx - tx).abs() < 1e-10);
    assert!((fitted.ty - ty).abs() < 1e-10);

    let inv = fitted.inverse().expect("analytical inverse");
    let composed = inv.compose(&fitted);
    assert!((composed.a - 1.0).abs() < 1e-10);
    assert!(composed.b.abs() < 1e-10);
    assert!(composed.tx.abs() < 1e-10);
    assert!(composed.ty.abs() < 1e-10);

    for (p, q) in src.iter().zip(dst.iter()) {
        let mapped = fitted.apply(p[0], p[1]);
        let err_fwd = (mapped[0] - q[0]).hypot(mapped[1] - q[1]);
        assert!(err_fwd < 1e-5, "forward error {err_fwd}");

        let back = inv.apply(mapped[0], mapped[1]);
        let err_inv = (back[0] - p[0]).hypot(back[1] - p[1]);
        assert!(err_inv < 1e-5, "inverse round-trip error {err_inv}");
    }
}

#[test]
fn umeyama_rejects_collinear_collapsed_and_nan_landmarks() {
    let dst = ARCFACE_112_TEMPLATE;

    // 1. NaN coordinate
    let mut nan_pts = dst;
    nan_pts[2][0] = f64::NAN;
    assert!(matches!(
        estimate_similarity_transform(&nan_pts, &dst),
        Err(FaceSwapError::Geometry(_))
    ));

    // 2. Infinite coordinate
    let mut inf_pts = dst;
    inf_pts[0][1] = f64::INFINITY;
    assert!(matches!(
        estimate_similarity_transform(&inf_pts, &dst),
        Err(FaceSwapError::Geometry(_))
    ));

    // 3. Collapsed landmarks (all identical)
    let collapsed = [[50.0, 50.0]; 5];
    assert!(matches!(
        estimate_similarity_transform(&collapsed, &dst),
        Err(FaceSwapError::Geometry(_))
    ));

    // 4. Collinear landmarks along y = 2x + 3
    let collinear = [
        [10.0, 23.0],
        [20.0, 43.0],
        [30.0, 63.0],
        [40.0, 83.0],
        [50.0, 103.0],
    ];
    assert!(matches!(
        estimate_similarity_transform(&collinear, &dst),
        Err(FaceSwapError::Geometry(_))
    ));
}

#[test]
fn templates_scale_cleanly_to_arbitrary_sizes() {
    let lm112 = AlignTemplate::ArcFace112.landmarks_for_size(112).unwrap();
    assert_eq!(lm112, ARCFACE_112_TEMPLATE);

    let lm224 = AlignTemplate::ArcFace112.landmarks_for_size(224).unwrap();
    for i in 0..5 {
        assert!((lm224[i][0] - 2.0 * ARCFACE_112_TEMPLATE[i][0]).abs() < 1e-9);
        assert!((lm224[i][1] - 2.0 * ARCFACE_112_TEMPLATE[i][1]).abs() < 1e-9);
    }

    let lm128 = AlignTemplate::InSwapper128.landmarks_for_size(128).unwrap();
    assert_eq!(lm128, INSWAPPER_128_TEMPLATE);

    let lm256 = AlignTemplate::HyperSwap256.landmarks_for_size(256).unwrap();
    assert_eq!(lm256, HYPERSWAP_256_TEMPLATE);

    let lm512 = AlignTemplate::HyperSwap256.landmarks_for_size(512).unwrap();
    for i in 0..5 {
        assert!((lm512[i][0] - 2.0 * HYPERSWAP_256_TEMPLATE[i][0]).abs() < 1e-9);
        assert!((lm512[i][1] - 2.0 * HYPERSWAP_256_TEMPLATE[i][1]).abs() < 1e-9);
    }
}

#[test]
fn bilinear_forward_warp_and_inverse_paste_back_roundtrip() {
    let orig = make_gradient_canvas(240, 240);
    // Slightly rotated face centered around (120, 120)
    let rot = SimilarityTransform::from_scale_rotation_translation(
        0.9,
        15.0_f64.to_radians(),
        72.0,
        52.0,
    )
    .unwrap();
    let mut lm_f32 = [[0.0_f32; 2]; 5];
    for (i, p) in ARCFACE_112_TEMPLATE.iter().enumerate() {
        let q = rot.apply(p[0], p[1]);
        lm_f32[i] = [q[0] as f32, q[1] as f32];
    }

    let aligned = warp_face_align(&orig, &lm_f32, AlignTemplate::InSwapper128, 128)
        .expect("align rotated face");
    assert_eq!(aligned.image.width, 128);
    assert_eq!(aligned.image.height, 128);

    // Also exercise warp_affine_rgb_bilinear directly with identity transform.
    let id_warp =
        warp_affine_rgb_bilinear(&aligned.image, 128, 128, &SimilarityTransform::identity())
            .expect("identity warp");
    assert_eq!(id_warp.data, aligned.image.data);

    let mask = build_landmark_hull_mask(
        128,
        128,
        &aligned.dst_landmarks,
        &OccluderMaskConfig::default(),
    )
    .expect("hull mask");

    // 1. Identity paste-back should reconstruct the smooth gradient accurately with zero outside
    //    changes.
    let mut recon = orig.clone();
    paste_back_warped_face(&mut recon, &aligned.image, &mask, &aligned.inverse, 1.0)
        .expect("identity paste-back");

    let mut max_diff = 0u8;
    let mut sum_diff = 0u64;
    for (&a, &b) in orig.data.iter().zip(&recon.data) {
        let d = a.abs_diff(b);
        max_diff = max_diff.max(d);
        sum_diff += u64::from(d);
    }
    let mae = (sum_diff as f64) / (orig.data.len() as f64);
    assert!(
        mae < 1.0 && max_diff <= 4,
        "identity warp+paste-back drifted too much: mae={mae:.3}, max_diff={max_diff}"
    );

    // Corner pixels far outside the face must remain strictly byte-exact.
    assert_eq!(&orig.data[0..30], &recon.data[0..30]);

    // 2. Swapping a bright orange crop modifies the face center while leaving far corners untouched.
    let orange = solid_image(128, 128, [245, 110, 20]);
    let mut swapped_canvas = orig.clone();
    paste_back_warped_face(&mut swapped_canvas, &orange, &mask, &aligned.inverse, 1.0)
        .expect("tinted paste-back");

    let nose_x = lm_f32[2][0].round() as usize;
    let nose_y = lm_f32[2][1].round() as usize;
    let np = (nose_y * swapped_canvas.width + nose_x) * 3;
    assert!(
        swapped_canvas.data[np] > 220 && swapped_canvas.data[np + 2] < 45,
        "nose pixel should take swapped orange color, got {:?}",
        &swapped_canvas.data[np..np + 3]
    );
    assert_eq!(&orig.data[0..30], &swapped_canvas.data[0..30]);
}

// ============================================================================
// 2. Occluder & Landmark-Hull Mask Tests
// ============================================================================

#[test]
fn occluder_mask_zero_borders_and_preserves_glasses_occluder() {
    let lm = HYPERSWAP_256_TEMPLATE;
    let hull = build_landmark_hull_mask(256, 256, &lm, &OccluderMaskConfig::default())
        .expect("build 256 hull mask");

    // Outer border pixels must be strictly 0.0 so inverse warping creates zero rectangular edge.
    for x in 0..256 {
        assert_eq!(hull.data[x], 0.0);
        assert_eq!(hull.data[255 * 256 + x], 0.0);
    }
    for y in 0..256 {
        assert_eq!(hull.data[y * 256], 0.0);
        assert_eq!(hull.data[y * 256 + 255], 0.0);
    }

    // Center of nose should be firmly inside the face hull (> 0.95).
    let nx = lm[2][0].round() as usize;
    let ny = lm[2][1].round() as usize;
    assert!(
        hull.data[ny * 256 + nx] > 0.95,
        "expected nose alpha > 0.95, got {}",
        hull.data[ny * 256 + nx]
    );

    // Simulate a learned face occluder marking sunglasses across the eye band as 0.0.
    let mut occ_data = vec![1.0_f32; 64 * 64];
    for y in 22..30 {
        for x in 14..50 {
            occ_data[y * 64 + x] = 0.0;
        }
    }
    let occ = FeatheredMask {
        width: 64,
        height: 64,
        data: occ_data,
    };
    let combined = combine_hull_and_occluder_mask(&hull, Some(&occ), 0.0)
        .expect("combine hull and occluder");

    // Eye pixel (y ≈ 103 in 256 space -> y ≈ 25.8 in 64 space) is occluded (~0.0), while chin/nose
    // remains high.
    let ey = lm[0][1].round() as usize;
    let ex = lm[0][0].round() as usize;
    assert!(
        combined.data[ey * 256 + ex] < 0.05,
        "occluded eye pixel should be preserved (< 0.05), got {}",
        combined.data[ey * 256 + ex]
    );
    assert!(
        combined.data[ny * 256 + nx] > 0.90,
        "unoccluded nose should remain active (> 0.90), got {}",
        combined.data[ny * 256 + nx]
    );
}

// ============================================================================
// 3. Native Strassen `ArcFaceResNet` + `MultiRefIdentity` Tests
// ============================================================================

fn build_kaiming_host_weights(manifest: &strassen::weights::WeightManifest) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_unit = || -> f32 {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let bits = (state >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    };
    for spec in &manifest.weights {
        let name = &spec.key;
        let numel: usize = spec.shape.iter().copied().product();
        let mut vals = Vec::with_capacity(numel);
        if name.ends_with(".running_mean") {
            vals.resize(numel, 0.0_f32);
        } else if name.ends_with(".running_var") {
            vals.resize(numel, 1.0_f32);
        } else if name.contains("bn")
            || name.contains("features.")
            || name.ends_with(".downsample.1.weight")
            || name.ends_with(".downsample.1.bias")
        {
            if name.ends_with(".weight") {
                vals.resize(numel, 1.0_f32);
            } else {
                vals.resize(numel, 0.0_f32);
            }
        } else if name.contains("prelu") {
            vals.resize(numel, 0.25_f32);
        } else if name.ends_with(".bias") {
            vals.resize(numel, 0.0_f32);
        } else {
            // Kaiming-like scale: sqrt(2 / fan_in)
            let fan_in = if spec.shape.len() >= 2 {
                spec.shape.iter().skip(1).copied().product::<usize>().max(1)
            } else {
                1
            };
            let scale = (2.0_f32 / (fan_in as f32)).sqrt();
            for _ in 0..numel {
                vals.push(next_unit() * scale);
            }
        }
        let mut bytes = Vec::with_capacity(numel * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        map.insert(name.clone(), bytes);
    }
    map
}

#[test]
fn arcface_tiny_strassen_forward_l2_unit_norm_and_face_embedder_trait() {
    let cfg = ArcFaceConfig::tiny();
    let manifest = cfg.canonical_manifest().expect("ArcFace canonical manifest");
    assert!(
        manifest.weights.len() > 20,
        "expected full IR-SE manifest, got {} tensors",
        manifest.weights.len()
    );

    let engine = Engine::cpu(SmArch::Sm90);

    // 1. Smoke-check synthetic WeightLoader initialization.
    let wl_synth = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 42);
    let synth_model =
        ArcFaceResNet::from_loader(&wl_synth, cfg.clone()).expect("build synthetic ArcFaceResNet");
    let synth_embedder = ArcFaceEmbedder::new(synth_model, engine.clone());

    let crop_a = make_gradient_canvas(112, 112);
    let mut crop_b = solid_image(112, 112, [210, 155, 130]);
    fill_rect(&mut crop_b, 25, 35, 85, 85, [60, 40, 180]);
    let face = make_face(56.0, 56.0, 70.0, 80.0, 0.99);

    let synth_emb = FaceEmbedder::embed(&synth_embedder, &crop_a, &face).expect("synthetic embed");
    assert_eq!(synth_emb.len(), 512);
    let synth_norm: f32 = synth_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((synth_norm - 1.0).abs() < 1e-4, "synthetic norm={synth_norm}");

    // 2. Realistic Kaiming + unit-BN weights: verify full signal propagation through all IR-SE
    //    stages, exact unit norm, determinism, and sensitivity to distinct faces!
    let host_weights = build_kaiming_host_weights(&manifest);
    let wl = WeightLoader::from_host_bytes_map_on_engine(engine.clone(), host_weights, 42);
    let model = ArcFaceResNet::from_loader(&wl, cfg).expect("build Kaiming ArcFaceResNet");
    let embedder = ArcFaceEmbedder::new(model, engine);

    // Invoke through `face_detailer::FaceEmbedder` trait!
    let emb_a1 = FaceEmbedder::embed(&embedder, &crop_a, &face).expect("embed face A");
    let emb_a2 = FaceEmbedder::embed(&embedder, &crop_a, &face).expect("embed face A repeat");
    let emb_b = FaceEmbedder::embed(&embedder, &crop_b, &face).expect("embed face B");

    assert_eq!(emb_a1.len(), 512);
    assert_eq!(emb_b.len(), 512);
    assert!(emb_a1.iter().all(|v| v.is_finite()));
    assert!(emb_b.iter().all(|v| v.is_finite()));

    let norm_a: f32 = emb_a1.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_b: f32 = emb_b.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm_a - 1.0).abs() < 1e-4, "expected unit norm, got {norm_a}");
    assert!((norm_b - 1.0).abs() < 1e-4, "expected unit norm, got {norm_b}");

    // Deterministic repeatability and strong discrimination between distinct face inputs.
    let sim_same = cosine_similarity(&emb_a1, &emb_a2).unwrap();
    let sim_diff = cosine_similarity(&emb_a1, &emb_b).unwrap();
    assert!((sim_same - 1.0).abs() < 1e-5, "identical input sim={sim_same}");
    assert!(
        sim_diff < 0.95,
        "distinct faces should yield distinct embeddings, got sim={sim_diff}"
    );
}

#[test]
fn multi_ref_identity_averaging_and_outlier_rejection() {
    // 3 multi-angle photos of Person A + 1 wrong-person outlier at index 3.
    let embs = vec![
        vec![1.0, 0.05, 0.0, 0.0],
        vec![0.98, -0.04, 0.06, 0.0],
        vec![0.99, 0.02, -0.05, 0.0],
        vec![0.0, 0.0, 0.0, 1.0], // orthogonal outlier!
    ];
    let id = MultiRefIdentity::from_embeddings(
        &embs,
        &MultiRefConfig {
            min_member_similarity: 0.5,
        },
        Some("Alice".to_owned()),
    )
    .expect("build multi-ref identity");

    assert_eq!(id.accepted_indices, vec![0, 1, 2]);
    assert_eq!(id.rejected_indices, vec![3]);
    assert_eq!(id.label.as_deref(), Some("Alice"));

    let norm: f32 = id.embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);

    // Consensus embedding must align closely with Person A and stay orthogonal to outlier.
    let sim_person_a = cosine_similarity(&id.embedding, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    let sim_outlier = cosine_similarity(&id.embedding, &[0.0, 0.0, 0.0, 1.0]).unwrap();
    assert!(sim_person_a > 0.995, "sim_person_a={sim_person_a}");
    assert!(sim_outlier.abs() < 1e-5, "sim_outlier={sim_outlier}");
}

// ============================================================================
// 4. `AdaInLatentSwapper` Strassen Forward
// ============================================================================

#[test]
fn adain_latent_swapper_strassen_forward() {
    let cfg = AdaInSwapperConfig::tiny("cozy-adain-tiny");

    let manifest = cfg
        .canonical_manifest()
        .expect("AdaIN swapper canonical manifest");
    assert!(
        manifest.weights.len() >= 16,
        "expected encoder + AdaIN + decoder weights, got {}",
        manifest.weights.len()
    );

    let engine = Engine::cpu(SmArch::Sm90);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 202);
    let net = AdaInSwapperNet::from_loader(&wl, cfg).expect("build AdaIN net");
    let backend = AdaInLatentSwapper::new(net, engine);

    // Real native Strassen forward pass: verify output dimensions, finite RGB bytes, and that
    // changing the 512-D identity embedding modulates the swapped pixels.
    let target_crop = make_gradient_canvas(64, 64);
    let mut emb_1 = vec![0.0_f32; 512];
    emb_1[0] = 1.0;
    let mut emb_2 = vec![0.0_f32; 512];
    emb_2[1] = 1.0;

    let out_1 = backend
        .swap_aligned_face(&target_crop, &emb_1, &target_crop)
        .expect("AdaIN forward pass 1");
    let out_2 = backend
        .swap_aligned_face(&target_crop, &emb_2, &target_crop)
        .expect("AdaIN forward pass 2");
    assert_eq!((out_1.width, out_1.height), (64, 64));
    assert_eq!((out_2.width, out_2.height), (64, 64));
    assert_ne!(
        out_1.data, out_2.data,
        "distinct 512-D identity embeddings must modulate AdaIN swapper output"
    );

    // Direct `AdaInSwapperNet::swap_aligned` hits warm plan cache and produces bit-identical RGB.
    let out_direct = backend
        .model()
        .swap_aligned(&target_crop, &emb_1)
        .expect("swap_aligned");
    assert_eq!(out_direct.data, out_1.data);
}

// ============================================================================
// 4b. `strassen::author` Warm Cache, OOM Step-Down & Cancellation Tests
// ============================================================================

#[test]
fn face_swap_author_warm_cache_zero_allocs_and_oom_stepdown() {
    use std::collections::BTreeMap;
    use strassen::author::Net;
    use strassen::exec::{
        HardwareBudget, LiveBackendConfig, LiveExecBackend, OomStepDownRunner, ResidencyMode,
        TensorDesc, compile_plan_ladder,
    };
    use strassen::{DType, Layout};

    let engine = Engine::cpu(SmArch::Sm120);
    let arc_cfg = ArcFaceConfig::tiny();
    let arc = ArcFaceResNet::synthetic(engine.clone(), arc_cfg.clone(), 101).unwrap();
    let crop = make_gradient_canvas(112, 112);

    // 1. ArcFace warm plan-cache hit + 0 B warm pinned weight movement.
    let nchw = crate::embedder::preprocess_arcface_112(&crop, arc_cfg.input_size).unwrap();
    let (e1, o1) = arc.forward_nchw(&nchw, 1, None).unwrap();
    assert!(!o1.cache_hit);
    assert_eq!(o1.exec.allocations_during_run, 0);
    let pinned_after_cold = arc.backend_stats().pinned_bytes_uploaded_total;
    assert!(pinned_after_cold > 0);

    let (e2, o2) = arc.forward_nchw(&nchw, 1, None).unwrap();
    assert!(o2.cache_hit);
    assert_eq!(o2.graph_fingerprint, o1.graph_fingerprint);
    assert_eq!(o2.exec.allocations_during_run, 0);
    assert_eq!(arc.backend_stats().pinned_bytes_uploaded_total, pinned_after_cold);
    assert_eq!(arc.backend_stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(e1, e2);

    // 2. AdaIN swapper warm cache + bit-identical repeat execution.
    let swp_cfg = AdaInSwapperConfig::tiny("cozy-adain-stepdown");
    let swp = AdaInSwapperNet::synthetic(engine.clone(), swp_cfg.clone(), 202).unwrap();
    let mut emb = vec![0.0_f32; swp_cfg.embedding_dim];
    emb[0] = 1.0;
    let swp_nchw = vec![0.25_f32; 3 * swp_cfg.input_size * swp_cfg.input_size];
    let (y1, so1) = swp.forward_nchw(&swp_nchw, &emb, 1, None).unwrap();
    let (y2, so2) = swp.forward_nchw(&swp_nchw, &emb, 1, None).unwrap();
    assert!(so2.cache_hit);
    assert_eq!(so2.graph_fingerprint, so1.graph_fingerprint);
    assert_eq!(y1, y2);

    // Build an explicit PlanLadder on ArcFace (4 residual blocks) and force OOM step-down from
    // tier 0 (FullResident) to a lower-VRAM residency tier; verify bit-identical embeddings!
    let in_desc = TensorDesc::new(
        vec![1, 3, arc_cfg.input_size, arc_cfg.input_size],
        DType::F32,
        Layout::Nchw,
    );
    let graph = Net::record(&[("image", in_desc)], arc.resolver(), |net, ins| {
        crate::embedder::arcface_forward(net, ins[0], &arc_cfg, true)
    })
    .unwrap();
    let open_budget = HardwareBudget {
        usable_vram_bytes: 512 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    };
    let ladder =
        compile_plan_ladder(&graph, strassen::exec::ExecTarget::CpuRef, &open_budget).unwrap();
    assert!(ladder.plans.len() >= 2, "expected multi-tier ladder, got {}", ladder.plans.len());
    let full_peak = ladder.plans[0].peak_total_vram_bytes;
    let fallback_tier = ladder
        .plans
        .iter()
        .skip(1)
        .find(|p| p.residency_mode != ResidencyMode::FullResident && p.peak_total_vram_bytes < full_peak)
        .expect("ladder must include a lower-VRAM fallback residency tier");

    let mut oom_be = LiveExecBackend::with_config(
        engine,
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(fallback_tier.peak_total_vram_bytes),
        },
    );
    for (k, sh) in arc_cfg.weight_specs().unwrap() {
        oom_be.insert_weight_bytes("model", &k, crate::embedder::deterministic_f32_bytes(&k, &sh, 101));
    }
    let mut ins = BTreeMap::new();
    ins.insert(
        graph.inputs[0],
        strassen::author::encode_f32_slice(&nchw, DType::F32).unwrap(),
    );
    let (oom_exec, receipt) = OomStepDownRunner::run(&graph, &ladder, &mut oom_be, &ins).unwrap();
    assert!(receipt.step_downs >= 1);
    assert_ne!(receipt.winning_mode, ResidencyMode::FullResident);
    assert_eq!(oom_exec.allocations_during_run, 0);
    let oom_emb = strassen::author::decode_f32_slice(
        oom_exec.outputs.values().next().unwrap(),
        DType::F32,
    )
    .unwrap();
    assert_eq!(oom_emb, e1, "OOM step-down must be bit-identical to FullResident");

    // 3. Cancellation short-circuits FaceIdentityPlugin cleanly before executing models.
    let tmp = tempfile::tempdir().unwrap();
    let img_path = tmp.path().join("face.png");
    std::fs::write(&img_path, b"not-decoded-when-cancelled").unwrap();
    let mut staged = cozy_plugin_spec::StagedInputs::new();
    staged.insert(cozy_plugin_spec::ResolvedStagedMedia::from_path(
        "face_img",
        cozy_plugin_spec::MediaKind::Image,
        img_path,
    ));

    let plugin = crate::plugin::FaceIdentityPlugin::new();
    let mut harness = strassen_model::LocalRunHarness::new()
        .with_engine(Engine::cpu(SmArch::Sm120))
        .with_staged_inputs(staged);
    harness.cancel.store(true, Ordering::Release);
    let mut ctx = harness.ctx().unwrap();
    let err = strassen_model::ErasedModelPlugin::run_wire(
        &plugin,
        &mut ctx,
        "swap_face",
        serde_json::json!({ "image": "face_img", "references": ["face_img"] }),
    )
    .unwrap_err();
    assert!(
        matches!(err, strassen_model::ModelError::Cancelled),
        "expected Cancelled, got {err:?}"
    );
}

// ============================================================================
// 5. `DiffusionFaceSwapBackend` End-to-End Test
// ============================================================================

#[test]
fn diffusion_face_swap_backend_end_to_end() {
    let mut canvas = solid_image(200, 200, [40, 45, 55]);
    let target_face = make_face(100.0, 100.0, 72.0, 84.0, 0.96);
    fill_rect(&mut canvas, 64, 58, 136, 142, [175, 135, 115]);

    let source_crop = solid_image(256, 256, [120, 210, 240]);
    let source_id = SourceIdentity {
        identity: MultiRefIdentity::from_embeddings(
            &[vec![1.0, 0.0, 0.0, 0.0]],
            &MultiRefConfig::default(),
            Some("StylizedHero".to_owned()),
        )
        .unwrap(),
        canonical_crop: source_crop.clone(),
        label: Some("StylizedHero".to_owned()),
    };

    // Mock multi-ref diffusion refiner: blends source_crop into target_aligned according to the
    // provided hull mask.
    let refiner = FnAlignedDiffusionRefiner(
        |target_aligned: &RgbImage,
         mask: &FeatheredMask,
         src_crop: &RgbImage,
         emb: &[f32]|
         -> Result<RgbImage> {
            assert_eq!(target_aligned.width, 256);
            assert_eq!(mask.width, 256);
            assert_eq!(emb.len(), 4);
            let mut out = target_aligned.data.clone();
            for i in 0..(256 * 256) {
                let a = mask.data[i];
                let p = i * 3;
                for c in 0..3 {
                    let v = a * f32::from(src_crop.data[p + c])
                        + (1.0 - a) * f32::from(target_aligned.data[p + c]);
                    out[p + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
            Ok(RgbImage::new(256, 256, out)?)
        },
    );

    let backend = DiffusionFaceSwapBackend::new("qwen-image-2.1-face-swap", 256, refiner)
        .expect("build diffusion backend");

    let mut sigs = HashMap::new();
    sigs.insert([175, 135, 115], vec![1.0, 0.0, 0.0, 0.0]);
    let pipeline = FaceSwapPipeline::new(
        ScriptedDetector::constant(vec![target_face]),
        ColorKeyEmbedder { signatures: sigs },
        backend,
    );

    let mut cfg = FaceSwapConfig::default();
    cfg.composite.color_match = ColorMatchMode::None;

    let out = pipeline
        .swap_image(&canvas, &[source_id], &cfg)
        .expect("diffusion face swap succeeds");
    assert_eq!(out.swapped_faces.len(), 1);
    assert_eq!(out.match_report.matches.len(), 1);

    // Center of face received the stylized cyan identity from the diffusion refiner.
    let cp = (100 * 200 + 100) * 3;
    assert!(
        out.image.data[cp + 2] > 200 && out.image.data[cp] < 140,
        "expected swapped cyan face center, got {:?}",
        &out.image.data[cp..cp + 3]
    );
    // Background far outside face stayed untouched.
    assert_eq!(&out.image.data[0..3], &[40, 45, 55]);
}

// ============================================================================
// 6. Multi-Face Image Swap (2 Source Identities in 3-Person Scene, Bystander Untouched)
// ============================================================================

#[test]
fn multi_face_image_swap_two_identities_in_three_person_scene_bystander_untouched() {
    let mut scene = solid_image(360, 180, [30, 30, 35]);

    // 3 well-separated people: Left = Alice, Middle = Bystander Bob, Right = Carol.
    let alice_face = make_face(60.0, 90.0, 56.0, 64.0, 0.98);
    let bob_face = make_face(180.0, 90.0, 56.0, 64.0, 0.97);
    let carol_face = make_face(300.0, 90.0, 56.0, 64.0, 0.96);

    let alice_orig_rgb = [210, 90, 90];
    let bob_orig_rgb = [90, 200, 95];
    let carol_orig_rgb = [95, 110, 220];

    fill_rect(&mut scene, 32, 58, 88, 122, alice_orig_rgb);
    fill_rect(&mut scene, 152, 58, 208, 122, bob_orig_rgb);
    fill_rect(&mut scene, 272, 58, 328, 122, carol_orig_rgb);

    // Reference identities: source[0] = Alice (swapped -> Cyan), source[1] = Carol (swapped -> Magenta).
    // Bystander Bob has NO reference identity!
    let alice_emb = vec![1.0, 0.0, 0.0];
    let bob_emb = vec![0.0, 1.0, 0.0];
    let carol_emb = vec![0.0, 0.0, 1.0];

    let mut sigs = HashMap::new();
    sigs.insert(alice_orig_rgb, alice_emb.clone());
    sigs.insert(bob_orig_rgb, bob_emb);
    sigs.insert(carol_orig_rgb, carol_emb.clone());

    let alice_src = SourceIdentity {
        identity: MultiRefIdentity::from_embeddings(
            &[alice_emb],
            &MultiRefConfig::default(),
            Some("Alice".to_owned()),
        )
        .unwrap(),
        canonical_crop: solid_image(128, 128, [30, 235, 240]), // bright cyan
        label: Some("Alice".to_owned()),
    };
    let carol_src = SourceIdentity {
        identity: MultiRefIdentity::from_embeddings(
            &[carol_emb],
            &MultiRefConfig::default(),
            Some("Carol".to_owned()),
        )
        .unwrap(),
        canonical_crop: solid_image(128, 128, [240, 40, 220]), // bright magenta
        label: Some("Carol".to_owned()),
    };

    // Backend paints the source_crop color onto the aligned target crop.
    let refiner = FnAlignedDiffusionRefiner(
        |_: &RgbImage, _: &FeatheredMask, src_crop: &RgbImage, _: &[f32]| Ok(src_crop.clone()),
    );
    let backend = DiffusionFaceSwapBackend::new("multi-face-clean-swap", 128, refiner)
        .unwrap()
        .with_align_template(AlignTemplate::InSwapper128);

    let pipeline = FaceSwapPipeline::new(
        ScriptedDetector::constant(vec![alice_face, bob_face, carol_face]),
        ColorKeyEmbedder { signatures: sigs },
        backend,
    );

    let mut cfg = FaceSwapConfig {
        matcher: MatcherConfig {
            min_similarity: 0.5,
            spatial_tiebreak_weight: 0.02,
        },
        ..FaceSwapConfig::default()
    };
    cfg.composite.color_match = ColorMatchMode::None;

    let out = pipeline
        .swap_image(&scene, &[alice_src, carol_src], &cfg)
        .expect("multi-face swap");

    assert_eq!(out.detected_targets.len(), 3);
    assert_eq!(out.match_report.matches.len(), 2);
    assert_eq!(out.match_report.unmatched_targets, vec![1]); // Bystander Bob!
    assert_eq!(out.swapped_faces.len(), 2);

    // Alice (left center at x=60, y=90) became bright cyan.
    let ap = (90 * 360 + 60) * 3;
    assert!(
        out.image.data[ap] < 60 && out.image.data[ap + 1] > 210 && out.image.data[ap + 2] > 210,
        "Alice should be swapped to cyan, got {:?}",
        &out.image.data[ap..ap + 3]
    );

    // Carol (right center at x=300, y=90) became bright magenta.
    let cp = (90 * 360 + 300) * 3;
    assert!(
        out.image.data[cp] > 210 && out.image.data[cp + 1] < 70 && out.image.data[cp + 2] > 195,
        "Carol should be swapped to magenta, got {:?}",
        &out.image.data[cp..cp + 3]
    );

    // Every single pixel inside Bystander Bob's face rectangle must be BYTE-FOR-BYTE UNTOUCHED!
    for y in 58..122 {
        for x in 152..208 {
            let p = (y * 360 + x) * 3;
            assert_eq!(
                &out.image.data[p..p + 3],
                &scene.data[p..p + 3],
                "bystander pixel ({x}, {y}) was modified!"
            );
        }
    }
}

// ============================================================================
// 7. Video `TemporalFaceTracker` Landmark Smoothing & Occlusion Persistence
// ============================================================================

#[test]
fn video_temporal_tracker_smooths_landmark_jitter_and_persists_across_occlusion() {
    let ref_id = MultiRefIdentity::from_embeddings(
        &[vec![1.0, 0.0, 0.0, 0.0]],
        &MultiRefConfig::default(),
        Some("ActorA".to_owned()),
    )
    .unwrap();
    let emb_a = vec![0.99, 0.05, 0.0, 0.0];

    let mut tracker = TemporalFaceTracker::new(TemporalTrackerConfig {
        alpha_landmarks: 0.45,
        alpha_bbox: 0.50,
        max_missed_frames: 5,
        ..TemporalTrackerConfig::default()
    })
    .expect("create tracker");

    let matcher_cfg = MatcherConfig::default();

    // Frame 0..2: alternating ±4 px landmark jitter; Frame 3: 1-frame occlusion (0 detections);
    // Frame 4..5: reappears shifted slightly right (+6 px) with jitter.
    let jitters = [0.0_f32, 4.0, -4.0];
    let mut raw_nose_xs = Vec::new();
    let mut smooth_nose_xs = Vec::new();
    let mut initial_track_id = None;

    for (f, &jx) in jitters.iter().enumerate() {
        let mut face = make_face(100.0 + jx, 100.0, 60.0, 68.0, 0.95);
        face.landmarks[2][0] += jx; // exaggerate nose jitter
        raw_nose_xs.push(face.landmarks[2][0]);

        let tracked = tracker
            .update(&[face], std::slice::from_ref(&emb_a), std::slice::from_ref(&ref_id), &matcher_cfg)
            .expect("tracker update");
        assert_eq!(tracked.len(), 1);
        if f == 0 {
            initial_track_id = Some(tracked[0].track_id);
        } else {
            assert_eq!(Some(tracked[0].track_id), initial_track_id);
        }
        assert_eq!(tracked[0].locked_ref_index, Some(0));
        assert!(!tracked[0].reacquired_after_occlusion);
        smooth_nose_xs.push(tracked[0].smoothed_face.landmarks[2][0]);
    }

    // Verify EMA strictly reduces frame-to-frame landmark jitter amplitude!
    let raw_jump = (raw_nose_xs[2] - raw_nose_xs[1]).abs();
    let smooth_jump = (smooth_nose_xs[2] - smooth_nose_xs[1]).abs();
    assert!(
        smooth_jump < raw_jump * 0.65,
        "expected EMA to damp jitter: raw_jump={raw_jump}, smooth_jump={smooth_jump}"
    );

    // Frame 3: 1-frame full occlusion (detector sees 0 faces).
    let occ_out = tracker
        .update(&[], &[], std::slice::from_ref(&ref_id), &matcher_cfg)
        .expect("occluded frame update");
    assert!(occ_out.is_empty());
    assert_eq!(tracker.active_tracks().len(), 1);
    assert_eq!(tracker.active_tracks()[0].missed_frames, 1);
    assert_eq!(tracker.active_tracks()[0].locked_ref_index, Some(0));

    // Frame 4: person reappears slightly shifted -> MUST retain exact track_id & locked_ref_index!
    let reappeared = make_face(106.0, 101.0, 60.0, 68.0, 0.94);
    let reacq_out = tracker
        .update(
            &[reappeared],
            std::slice::from_ref(&emb_a),
            std::slice::from_ref(&ref_id),
            &matcher_cfg,
        )
        .expect("reacquisition update");
    assert_eq!(reacq_out.len(), 1);
    assert_eq!(Some(reacq_out[0].track_id), initial_track_id);
    assert_eq!(reacq_out[0].locked_ref_index, Some(0));
    assert!(reacq_out[0].reacquired_after_occlusion);

    // End-to-end video sequence through FaceSwapPipeline with a 1-frame occlusion in the middle!
    let mut frame_with_face = solid_image(180, 180, [25, 25, 30]);
    fill_rect(&mut frame_with_face, 60, 56, 120, 124, [190, 120, 110]);
    let occluded_frame = solid_image(180, 180, [25, 25, 30]);

    let f0 = make_face(90.0, 90.0, 60.0, 68.0, 0.96);
    let f1 = make_face(92.0, 90.0, 60.0, 68.0, 0.96);
    let f3 = make_face(94.0, 91.0, 60.0, 68.0, 0.95);

    let mut sigs = HashMap::new();
    sigs.insert([190, 120, 110], emb_a);

    let src = SourceIdentity {
        identity: ref_id,
        canonical_crop: solid_image(128, 128, [50, 230, 120]),
        label: Some("ActorA".to_owned()),
    };

    let backend = DiffusionFaceSwapBackend::new(
        "video-clean-swap",
        128,
        FnAlignedDiffusionRefiner(
            |_: &RgbImage, _: &FeatheredMask, src_crop: &RgbImage, _: &[f32]| Ok(src_crop.clone()),
        ),
    )
    .unwrap()
    .with_align_template(AlignTemplate::InSwapper128);

    let pipeline = FaceSwapPipeline::new(
        ScriptedDetector::sequence(vec![vec![f0], vec![f1], vec![], vec![f3]]),
        ColorKeyEmbedder { signatures: sigs },
        backend,
    );

    let mut cfg = FaceSwapConfig::default();
    cfg.composite.color_match = ColorMatchMode::None;

    let frames = vec![
        frame_with_face.clone(),
        frame_with_face.clone(),
        occluded_frame.clone(),
        frame_with_face,
    ];
    let seq = pipeline
        .swap_video_sequence(&frames, &[src], &cfg)
        .expect("video sequence swap");

    assert_eq!(seq.len(), 4);
    assert_eq!(seq[0].swapped_faces.len(), 1);
    assert_eq!(seq[1].swapped_faces.len(), 1);
    assert!(seq[2].swapped_faces.is_empty());
    assert_eq!(seq[2].image.data, occluded_frame.data);
    assert_eq!(seq[3].swapped_faces.len(), 1);

    let tid = seq[0].swapped_faces[0].track_id;
    assert!(tid.is_some());
    assert_eq!(seq[1].swapped_faces[0].track_id, tid);
    assert_eq!(seq[3].swapped_faces[0].track_id, tid);
    assert!(seq[3].tracked_detections[0].reacquired_after_occlusion);
}

// ============================================================================
// 8. Occluder Integration Inside `FaceSwapPipeline`
// ============================================================================

struct EyeBarOccluder;

impl FaceOccluder for EyeBarOccluder {
    fn predict_mask(&self, aligned_face: &RgbImage) -> Result<FeatheredMask> {
        let w = aligned_face.width;
        let h = aligned_face.height;
        let mut data = vec![1.0_f32; w * h];
        // Mask out a horizontal sunglasses bar across y in [40..62] of 128x128 crop.
        let y0 = (h * 40) / 128;
        let y1 = (h * 62) / 128;
        for y in y0..y1 {
            for x in 0..w {
                data[y * w + x] = 0.0;
            }
        }
        Ok(FeatheredMask {
            width: w,
            height: h,
            data,
        })
    }
}

#[test]
fn pipeline_with_face_occluder_preserves_sunglasses_while_swapping_lower_face() {
    let mut canvas = solid_image(180, 180, [30, 30, 35]);
    let face = make_face(90.0, 90.0, 64.0, 74.0, 0.97);
    // Target skin color
    fill_rect(&mut canvas, 58, 53, 122, 127, [190, 140, 120]);
    // Dark sunglasses painted across the eye band
    let eye_y = face.landmarks[0][1].round() as usize;
    fill_rect(&mut canvas, 64, eye_y - 4, 116, eye_y + 5, [12, 12, 18]);

    let emb = vec![1.0, 0.0, 0.0];
    let mut sigs = HashMap::new();
    sigs.insert([190, 140, 120], emb.clone());
    sigs.insert([12, 12, 18], emb.clone());

    let src = SourceIdentity {
        identity: MultiRefIdentity::from_embeddings(&[emb], &MultiRefConfig::default(), None)
            .unwrap(),
        canonical_crop: solid_image(128, 128, [235, 220, 60]), // bright yellow
        label: None,
    };

    let backend = DiffusionFaceSwapBackend::new(
        "occluder-aware-swap",
        128,
        FnAlignedDiffusionRefiner(
            |_: &RgbImage, _: &FeatheredMask, src_crop: &RgbImage, _: &[f32]| Ok(src_crop.clone()),
        ),
    )
    .unwrap()
    .with_align_template(AlignTemplate::InSwapper128);

    let pipeline = FaceSwapPipeline::new(
        ScriptedDetector::constant(vec![face.clone()]),
        ColorKeyEmbedder { signatures: sigs },
        backend,
    );

    let mut cfg = FaceSwapConfig::default();
    cfg.composite.color_match = ColorMatchMode::None;
    cfg.occluder_blur_sigma = 0.0;

    let out = pipeline
        .swap_image_with_occluder(&canvas, &[src], Some(&EyeBarOccluder), &cfg)
        .expect("occluder-aware swap");

    // Sunglasses over right eye remain dark!
    let ex = face.landmarks[0][0].round() as usize;
    let ep = (eye_y * 180 + ex) * 3;
    assert!(
        out.image.data[ep] < 35 && out.image.data[ep + 1] < 35,
        "sunglasses over eye should remain preserved, got {:?}",
        &out.image.data[ep..ep + 3]
    );

    // Unoccluded nose/mouth area receives swapped yellow color!
    let nx = face.landmarks[2][0].round() as usize;
    let ny = (face.landmarks[2][1] + 8.0).round() as usize;
    let np = (ny * 180 + nx) * 3;
    assert!(
        out.image.data[np] > 200 && out.image.data[np + 1] > 190 && out.image.data[np + 2] < 90,
        "unoccluded lower face should be swapped to yellow, got {:?}",
        &out.image.data[np..np + 3]
    );
}

#[test]
fn build_source_identity_multi_angle_rejects_outlier() {
    let ref_face = make_face(64.0, 64.0, 60.0, 68.0, 0.98);
    let mut ref_a1 = solid_image(128, 128, [20, 20, 25]);
    fill_rect(&mut ref_a1, 34, 30, 94, 98, [200, 120, 110]);
    let mut ref_a2 = solid_image(128, 128, [20, 20, 25]);
    fill_rect(&mut ref_a2, 34, 30, 94, 98, [202, 118, 112]);
    let mut ref_outlier = solid_image(128, 128, [20, 20, 25]);
    fill_rect(&mut ref_outlier, 34, 30, 94, 98, [30, 40, 220]);

    let mut sigs = HashMap::new();
    sigs.insert([200, 120, 110], vec![1.0, 0.02, 0.0]);
    sigs.insert([202, 118, 112], vec![0.99, -0.02, 0.0]);
    sigs.insert([30, 40, 220], vec![0.0, 0.0, 1.0]);

    let engine = Engine::cpu(SmArch::Sm90);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 77);
    let swap_net =
        AdaInSwapperNet::from_loader(&wl, AdaInSwapperConfig::tiny("cozy-adain-tiny")).unwrap();
    let swap_backend = AdaInLatentSwapper::new(swap_net, engine);

    let pipeline = FaceSwapPipeline::new(
        ScriptedDetector::constant(vec![ref_face]),
        ColorKeyEmbedder { signatures: sigs },
        swap_backend,
    );

    let cfg = FaceSwapConfig::default();
    let src_id = pipeline
        .build_source_identity(
            &[ref_a1, ref_a2, ref_outlier],
            Some("Hero".to_owned()),
            &cfg,
        )
        .expect("build multi-photo source identity");

    assert_eq!(src_id.identity.accepted_indices, vec![0, 1]);
    assert_eq!(src_id.identity.rejected_indices, vec![2]);
    assert_eq!((src_id.canonical_crop.width, src_id.canonical_crop.height), (64, 64));
}

#[test]
fn adain_tanh_neg1_1_to_rgb8_preserves_full_dynamic_range() {
    // 3 pixels in NCHW [1, 3, 1, 3]:
    //   px 0: R=-1.0, G=0.0, B=+1.0 -> [0, 128, 255]
    //   px 1: R=-0.5, G=+0.5, B=0.0 -> [64, 191, 128]
    //   px 2: R=-1.5 (clamped), G=+1.5 (clamped), B=-1.0 -> [0, 255, 0]
    let nchw = vec![
        -1.0_f32, -0.5, -1.5, // R plane
        0.0, 0.5, 1.5, // G plane
        1.0, 0.0, -1.0, // B plane
    ];
    let rgb = crate::swapper::nchw_neg1_1_to_rgb8(&nchw, 3, 1).expect("convert [-1,1] to rgb8");
    assert_eq!(rgb, vec![0, 128, 255, 64, 191, 128, 0, 255, 0]);
}

#[test]
fn temporal_tracker_rejects_non_finite_detections_atomically() {
    let mut tracker = TemporalFaceTracker::new(TemporalTrackerConfig::default()).unwrap();
    let ref_id = MultiRefIdentity::from_embeddings(
        &[vec![1.0, 0.0, 0.0]],
        &MultiRefConfig::default(),
        None,
    )
    .unwrap();
    let matcher_cfg = MatcherConfig::default();

    // Seed one valid frame so we can verify state is untouched on subsequent invalid frames.
    let valid_face = make_face(100.0, 100.0, 60.0, 68.0, 0.95);
    let emb = vec![1.0, 0.0, 0.0];
    let ok = tracker
        .update(
            std::slice::from_ref(&valid_face),
            std::slice::from_ref(&emb),
            std::slice::from_ref(&ref_id),
            &matcher_cfg,
        )
        .expect("seed valid frame");
    assert_eq!(ok.len(), 1);
    let tracks_before = tracker.active_tracks().to_vec();

    // 1. NaN bbox
    let mut bad_bbox = valid_face.clone();
    bad_bbox.bbox[1] = f32::NAN;
    assert!(matches!(
        tracker.update(&[bad_bbox], std::slice::from_ref(&emb), std::slice::from_ref(&ref_id), &matcher_cfg),
        Err(FaceSwapError::Geometry(_))
    ));
    assert_eq!(tracker.active_tracks(), tracks_before.as_slice());

    // 2. Inf landmark
    let mut bad_lm = valid_face.clone();
    bad_lm.landmarks[2][0] = f32::INFINITY;
    assert!(matches!(
        tracker.update(&[bad_lm], std::slice::from_ref(&emb), std::slice::from_ref(&ref_id), &matcher_cfg),
        Err(FaceSwapError::Geometry(_))
    ));
    assert_eq!(tracker.active_tracks(), tracks_before.as_slice());

    // 3. NaN score
    let mut bad_score = valid_face;
    bad_score.score = f32::NAN;
    assert!(matches!(
        tracker.update(&[bad_score], std::slice::from_ref(&emb), std::slice::from_ref(&ref_id), &matcher_cfg),
        Err(FaceSwapError::Geometry(_))
    ));
    assert_eq!(tracker.active_tracks(), tracks_before.as_slice());
}

#[test]
fn occluder_mask_rejects_non_finite_values() {
    let hull = build_landmark_hull_mask(
        64,
        64,
        &AlignTemplate::HyperSwap256.landmarks_for_size(64).unwrap(),
        &OccluderMaskConfig::default(),
    )
    .unwrap();
    let mut occ_data = vec![1.0_f32; 64 * 64];
    occ_data[123] = f32::NAN;
    let occ = FeatheredMask {
        width: 64,
        height: 64,
        data: occ_data,
    };
    assert!(matches!(
        combine_hull_and_occluder_mask(&hull, Some(&occ), 1.0),
        Err(FaceSwapError::Geometry(_))
    ));
}

#[test]
fn video_frame_returns_config_error_when_sources_shrink() {
    let mut frame = solid_image(160, 160, [25, 25, 30]);
    fill_rect(&mut frame, 50, 46, 110, 114, [190, 120, 110]);
    let face = make_face(80.0, 80.0, 60.0, 68.0, 0.96);

    let emb = vec![1.0, 0.0, 0.0];
    let mut sigs = HashMap::new();
    sigs.insert([190, 120, 110], emb.clone());

    let src0 = SourceIdentity {
        identity: MultiRefIdentity::from_embeddings(&[vec![0.0, 1.0, 0.0]], &MultiRefConfig::default(), None)
            .unwrap(),
        canonical_crop: solid_image(128, 128, [20, 20, 200]),
        label: None,
    };
    let src1 = SourceIdentity {
        identity: MultiRefIdentity::from_embeddings(&[emb], &MultiRefConfig::default(), None)
            .unwrap(),
        canonical_crop: solid_image(128, 128, [50, 230, 120]),
        label: None,
    };

    let backend = DiffusionFaceSwapBackend::new(
        "shrink-sources-test",
        128,
        FnAlignedDiffusionRefiner(
            |_: &RgbImage, _: &FeatheredMask, src_crop: &RgbImage, _: &[f32]| Ok(src_crop.clone()),
        ),
    )
    .unwrap()
    .with_align_template(AlignTemplate::InSwapper128);

    let pipeline = FaceSwapPipeline::new(
        ScriptedDetector::constant(vec![face]),
        ColorKeyEmbedder { signatures: sigs },
        backend,
    );
    let mut cfg = FaceSwapConfig::default();
    cfg.composite.color_match = ColorMatchMode::None;

    let mut tracker = TemporalFaceTracker::new(cfg.temporal.clone()).unwrap();
    // Frame 0 locks track to ref_index = 1.
    let f0 = pipeline
        .swap_video_frame(0, &frame, &[src0.clone(), src1], &mut tracker, None, &cfg)
        .expect("frame 0 succeeds");
    assert_eq!(f0.swapped_faces[0].ref_index, 1);

    // Frame 1 shrinks `sources` to length 1 -> must return typed FaceSwapError::Config, never panic!
    let err = pipeline
        .swap_video_frame(1, &frame, &[src0], &mut tracker, None, &cfg)
        .expect_err("shrunk sources must error cleanly");
    assert!(matches!(err, FaceSwapError::Config(_)));
}
