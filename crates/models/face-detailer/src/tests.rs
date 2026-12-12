use std::collections::BTreeMap;

use strassen::kernels::{QuantLane, SmArch};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::tensor::{DType, Layout};
use strassen::v1::weights::WeightLoader;
use strassen_media::RgbImage;

use crate::composite::{
    ColorMatchMode, CompositeConfig, color_match_tile, composite_face_tile, lab_to_rgb_u8,
    rgb_u8_to_lab,
};
use crate::crop::{
    DetailerTileConfig, FaceMaskConfig, FeatherFalloff, ReferenceCropConfig, ResampleFilter,
    extract_detailer_tile, extract_reference_face_crop, generate_feathered_face_mask,
    plan_detailer_tile,
};
use crate::detector::{
    DetectedFace, FaceDetector, InputColorOrder, YuNet, YuNetConfig, YuNetDetector,
    YuNetLevelOutput, bbox_iou, decode_yunet_outputs, nms_faces, preprocess_yunet_input,
};
use crate::matcher::{
    FaceEmbedder, HistogramGeometryEmbedder, MatcherConfig, cosine_similarity, match_faces,
    match_faces_with_embeddings,
};
use crate::pipeline::{
    DetailerConfig, FaceDetailerPipeline, ReferenceAugmentConfig, ReferenceKind,
    augment_references_with_face_crops,
};
use crate::Result;

fn synthetic_face(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> DetectedFace {
    let w = x2 - x1;
    let h = y2 - y1;
    DetectedFace {
        bbox: [x1, y1, x2, y2],
        score,
        landmarks: [
            [x1 + 0.30 * w, y1 + 0.35 * h], // right eye
            [x1 + 0.70 * w, y1 + 0.35 * h], // left eye
            [x1 + 0.50 * w, y1 + 0.55 * h], // nose
            [x1 + 0.35 * w, y1 + 0.78 * h], // right mouth
            [x1 + 0.65 * w, y1 + 0.78 * h], // left mouth
        ],
    }
}

fn solid_image(w: usize, h: usize, rgb: [u8; 3]) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgb);
    }
    RgbImage::new(w, h, data).expect("valid solid RgbImage")
}

fn gradient_image(w: usize, h: usize, bias: [i32; 3]) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = (((x * 255) / w.max(1)) as i32 + bias[0]).clamp(0, 255) as u8;
            let g = (((y * 255) / h.max(1)) as i32 + bias[1]).clamp(0, 255) as u8;
            let b = ((((x + y) * 127) / (w + h).max(1)) as i32 + bias[2]).clamp(0, 255) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::new(w, h, data).expect("valid gradient RgbImage")
}

fn paint_rect(img: &mut RgbImage, x1: usize, y1: usize, x2: usize, y2: usize, rgb: [u8; 3]) {
    let x2 = x2.min(img.width);
    let y2 = y2.min(img.height);
    for y in y1..y2 {
        for x in x1..x2 {
            let p = (y * img.width + x) * 3;
            img.data[p] = rgb[0];
            img.data[p + 1] = rgb[1];
            img.data[p + 2] = rgb[2];
        }
    }
}

/// Paint a distinctive synthetic "portrait" (hair band + skin tone + eye dots) inside a box
/// so `HistogramGeometryEmbedder` cleanly distinguishes different synthetic identities.
fn paint_synthetic_person(
    img: &mut RgbImage,
    bbox: [f32; 4],
    hair_rgb: [u8; 3],
    skin_rgb: [u8; 3],
    shirt_rgb: [u8; 3],
) {
    let x1 = (bbox[0].round().max(0.0) as usize).min(img.width);
    let y1 = (bbox[1].round().max(0.0) as usize).min(img.height);
    let x2 = (bbox[2].round().max(0.0) as usize).min(img.width);
    let y2 = (bbox[3].round().max(0.0) as usize).min(img.height);
    let h = y2.saturating_sub(y1);
    let hair_y1 = y1.saturating_sub(h / 3);
    let hair_y2 = y1 + h / 4;
    let shirt_y2 = (y2 + h / 3).min(img.height);

    paint_rect(img, x1, hair_y1, x2, hair_y2, hair_rgb);
    paint_rect(img, x1, hair_y2, x2, y2, skin_rgb);
    paint_rect(img, x1, y2, x2, shirt_y2, shirt_rgb);
}

// ============================================================================
// 1. YuNet Architecture Parity, Manifest & Forward Pass Tests
// ============================================================================

#[test]
fn yunet_n_and_yunet_s_canonical_manifests_match_upstream_architecture() {
    let cfg_n = YuNetConfig::yunet_n();
    let manifest_n = cfg_n.canonical_manifest().expect("yunet_n manifest");
    assert!(
        manifest_n.weights.iter().all(|w| w.group == "yunet"),
        "all YuNet weights must live in pinned group \"yunet\""
    );
    assert!(
        manifest_n.weights.iter().all(|w| w.dtype == DType::F32),
        "YuNet uses strict FP32 weights"
    );

    let shapes: BTreeMap<&str, &[usize]> = manifest_n
        .weights
        .iter()
        .map(|w| (w.key.as_str(), w.shape.as_slice()))
        .collect();

    // Backbone ConvHead (model0: 3 -> 16 -> 16)
    assert_eq!(shapes.get("backbone.model0.conv1.weight"), Some(&[16, 3, 3, 3].as_slice()));
    assert_eq!(shapes.get("backbone.model0.bn1.running_var"), Some(&[16].as_slice()));
    assert_eq!(shapes.get("backbone.model0.conv2.conv1.weight"), Some(&[16, 16, 1, 1].as_slice()));
    assert_eq!(shapes.get("backbone.model0.conv2.conv2.weight"), Some(&[16, 1, 3, 3].as_slice()));

    // Backbone Conv4LayerBlocks (model1: 16->64, model2..5: 64->64)
    assert_eq!(shapes.get("backbone.model1.conv1.conv1.weight"), Some(&[16, 16, 1, 1].as_slice()));
    assert_eq!(shapes.get("backbone.model1.conv2.conv1.weight"), Some(&[64, 16, 1, 1].as_slice()));
    assert_eq!(shapes.get("backbone.model1.conv2.conv2.weight"), Some(&[64, 1, 3, 3].as_slice()));
    assert_eq!(shapes.get("backbone.model5.conv2.bn.weight"), Some(&[64].as_slice()));

    // TFPN Neck (3 lateral DPUnits)
    for lvl in 0..3 {
        let k1 = format!("neck.lateral_convs.{lvl}.conv1.weight");
        let k2 = format!("neck.lateral_convs.{lvl}.conv2.weight");
        assert_eq!(shapes.get(k1.as_str()), Some(&[64, 64, 1, 1].as_slice()));
        assert_eq!(shapes.get(k2.as_str()), Some(&[64, 1, 3, 3].as_slice()));
    }

    // YuNetHead (shared convs + cls/obj/bbox/kps without BN)
    for lvl in 0..3 {
        assert_eq!(
            shapes.get(format!("bbox_head.multi_level_share_convs.{lvl}.0.conv1.weight").as_str()),
            Some(&[64, 64, 1, 1].as_slice())
        );
        assert_eq!(
            shapes.get(format!("bbox_head.multi_level_cls.{lvl}.conv1.weight").as_str()),
            Some(&[1, 64, 1, 1].as_slice())
        );
        assert_eq!(
            shapes.get(format!("bbox_head.multi_level_obj.{lvl}.conv2.weight").as_str()),
            Some(&[1, 1, 3, 3].as_slice())
        );
        assert_eq!(
            shapes.get(format!("bbox_head.multi_level_bbox.{lvl}.conv1.weight").as_str()),
            Some(&[4, 64, 1, 1].as_slice())
        );
        assert_eq!(
            shapes.get(format!("bbox_head.multi_level_kps.{lvl}.conv1.weight").as_str()),
            Some(&[10, 64, 1, 1].as_slice())
        );
        assert!(
            !shapes.contains_key(format!("bbox_head.multi_level_cls.{lvl}.bn.weight").as_str()),
            "prediction heads must have with_bn_relu = false"
        );
    }

    // Verify exact ~75.9k parameter count (excluding BN running_mean/running_var buffers).
    let trainable_params: usize = manifest_n
        .weights
        .iter()
        .filter(|w| !w.key.ends_with(".running_mean") && !w.key.ends_with(".running_var"))
        .map(|w| w.shape.iter().product::<usize>())
        .sum();
    assert!(
        (70_000..=80_000).contains(&trainable_params),
        "yunet_n trainable parameter count expected ~75k, got {trainable_params}"
    );

    // Also validate yunet_s manifest (shared_stacked_convs == 0, lighter backbone).
    let cfg_s = YuNetConfig::yunet_s();
    let manifest_s = cfg_s.canonical_manifest().expect("yunet_s manifest");
    assert!(
        manifest_s
            .weights
            .iter()
            .all(|w| !w.key.contains("multi_level_share_convs")),
        "yunet_s must not instantiate shared_stacked_convs"
    );
}

#[test]
fn yunet_forward_pass_tiny_and_standard_rgb_inputs() {
    let engine = Engine::cpu(SmArch::Sm80);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 42);
    let cfg = YuNetConfig::yunet_n();
    let model = YuNet::from_loader(&wl, cfg).expect("build synthetic YuNet");

    // 1) Raw forward on tiny 64x64 tensor -> pyramid sizes (8x8, 4x4, 2x2).
    let ctx = StepCtx::with_engine(engine.clone(), 16 * 1024 * 1024).expect("ctx");
    let x_tiny = ctx
        .from_host_f32(&vec![127.5_f32; 3 * 64 * 64], [1, 3, 64, 64])
        .expect("upload")
        .with_layout(Layout::Nchw);
    let raw = model.forward_raw(&ctx, &x_tiny).expect("forward_raw 64x64");
    assert_eq!(raw.strides, vec![8, 16, 32]);
    let expected_hw = [(8, 8), (4, 4), (2, 2)];
    for (lvl, &(eh, ew)) in expected_hw.iter().enumerate() {
        assert_eq!(raw.cls[lvl].shape(), &[1, 1, eh, ew]);
        assert_eq!(raw.obj[lvl].shape(), &[1, 1, eh, ew]);
        assert_eq!(raw.bbox[lvl].shape(), &[1, 4, eh, ew]);
        assert_eq!(raw.kps[lvl].shape(), &[1, 10, eh, ew]);
        let cls_vals = ctx.to_host_f32(&raw.cls[lvl]).expect("download cls");
        assert!(cls_vals.iter().all(|v| v.is_finite()));
    }

    // 2) Full YuNetDetector::detect on non-multiple-of-32 (100x70) and standard (320x240) RGB images.
    let detector = YuNetDetector::new(model, engine);
    let img_odd = gradient_image(100, 70, [0, 0, 0]);
    let dets_odd = detector.detect(&img_odd).expect("detect 100x70");
    for d in &dets_odd {
        assert!(d.score.is_finite() && d.bbox[0] >= 0.0 && d.bbox[2] <= 100.0);
        assert!(d.bbox[1] >= 0.0 && d.bbox[3] <= 70.0);
    }

    let img_std = gradient_image(320, 240, [10, -10, 5]);
    let dets_std = detector.detect(&img_std).expect("detect 320x240");
    for d in &dets_std {
        assert!(d.score.is_finite() && d.bbox[0] >= 0.0 && d.bbox[2] <= 320.0);
        assert!(d.bbox[1] >= 0.0 && d.bbox[3] <= 240.0);
    }

    // 3) Also verify yunet_s variant forward pass end-to-end.
    let engine_s = Engine::cpu(SmArch::Sm80);
    let wl_s = WeightLoader::synthetic_on(engine_s.clone(), QuantLane::Bf16, 7);
    let model_s = YuNet::from_loader(&wl_s, YuNetConfig::yunet_s()).expect("build yunet_s");
    let det_s = YuNetDetector::new(model_s, engine_s);
    let dets_s = det_s.detect(&img_odd).expect("yunet_s detect 100x70");
    assert!(dets_s.iter().all(|d| d.score.is_finite()));
}

#[test]
fn yunet_preprocess_padding_and_bgr_channel_order() {
    let mut img = solid_image(50, 34, [10, 20, 30]);
    img.data[0] = 200; // R
    img.data[1] = 100; // G
    img.data[2] = 50; // B

    let prep = preprocess_yunet_input(&img, Some(640), 32, InputColorOrder::Bgr255)
        .expect("preprocess bgr");
    assert_eq!((prep.pad_w, prep.pad_h), (64, 64));
    let plane = prep.pad_w * prep.pad_h;
    // Pixel (0, 0) in BGR255 order: C0=B=50, C1=G=100, C2=R=200.
    assert_eq!(prep.nchw[0], 50.0);
    assert_eq!(prep.nchw[plane], 100.0);
    assert_eq!(prep.nchw[2 * plane], 200.0);
    // Zero-padded border pixel at (55, 40) must be strictly 0.0.
    let pad_idx = 40 * prep.pad_w + 55;
    assert_eq!(prep.nchw[pad_idx], 0.0);
    assert_eq!(prep.nchw[plane + pad_idx], 0.0);
    assert_eq!(prep.nchw[2 * plane + pad_idx], 0.0);
}

#[test]
fn yunet_anchor_free_decode_and_nms_exact_math() {
    // 160x160 image -> stride 16 grid is 10x10.
    let rows = 10usize;
    let cols = 10usize;
    let hw = rows * cols;
    let mut lvl = YuNetLevelOutput {
        stride: 16,
        rows,
        cols,
        cls_logits: vec![-10.0; hw],
        obj_logits: vec![-10.0; hw],
        bbox: vec![0.0; 4 * hw],
        kps: vec![0.0; 10 * hw],
    };

    // High-confidence face at grid cell (r=4, c=5), dx=0.5, dy=0.25, dw=ln(4), dh=ln(5).
    // Expected: cx = 5.5*16 = 88, cy = 4.25*16 = 68, w = 64, h = 80 -> [56, 28, 120, 108].
    let idx1 = 4 * cols + 5;
    lvl.cls_logits[idx1] = 4.0;
    lvl.obj_logits[idx1] = 4.0;
    lvl.bbox[idx1] = 0.5;
    lvl.bbox[hw + idx1] = 0.25;
    lvl.bbox[2 * hw + idx1] = 4.0_f32.ln();
    lvl.bbox[3 * hw + idx1] = 5.0_f32.ln();
    // Right eye at offset (-0.5, -0.5) -> ((5-0.5)*16, (4-0.5)*16) = (72, 56).
    lvl.kps[idx1] = -0.5;
    lvl.kps[hw + idx1] = -0.5;

    // Duplicate overlapping lower-score detection at cell (r=4, c=5+1) shifted left so it overlaps heavily.
    let idx_dup = 4 * cols + 6;
    lvl.cls_logits[idx_dup] = 2.0;
    lvl.obj_logits[idx_dup] = 2.0;
    lvl.bbox[idx_dup] = -0.45; // cx = 5.55*16 = 88.8
    lvl.bbox[hw + idx_dup] = 0.25;
    lvl.bbox[2 * hw + idx_dup] = 4.0_f32.ln();
    lvl.bbox[3 * hw + idx_dup] = 5.0_f32.ln();

    // Distinct second face far away at (r=1, c=1).
    let idx2 = cols + 1;
    lvl.cls_logits[idx2] = 3.0;
    lvl.obj_logits[idx2] = 3.0;
    lvl.bbox[idx2] = 0.5;
    lvl.bbox[hw + idx2] = 0.5;
    lvl.bbox[2 * hw + idx2] = 2.0_f32.ln();
    lvl.bbox[3 * hw + idx2] = 2.0_f32.ln();

    let dets = decode_yunet_outputs(&[lvl], 0.6, 0.3, 100, 1.0, 1.0, 160, 160).expect("decode");
    assert_eq!(dets.len(), 2, "NMS must suppress duplicate and keep 2 distinct faces");

    let f0 = &dets[0];
    assert!((f0.bbox[0] - 56.0).abs() < 1e-3, "x1={}", f0.bbox[0]);
    assert!((f0.bbox[1] - 28.0).abs() < 1e-3, "y1={}", f0.bbox[1]);
    assert!((f0.bbox[2] - 120.0).abs() < 1e-3, "x2={}", f0.bbox[2]);
    assert!((f0.bbox[3] - 108.0).abs() < 1e-3, "y2={}", f0.bbox[3]);
    assert!((f0.landmarks[0][0] - 72.0).abs() < 1e-3);
    assert!((f0.landmarks[0][1] - 56.0).abs() < 1e-3);
    assert!(f0.score > 0.97 && f0.score <= 1.0);

    // Also verify standalone nms_faces respects top_k and IoU.
    let a = synthetic_face(10.0, 10.0, 50.0, 50.0, 0.9);
    let b = synthetic_face(12.0, 12.0, 52.0, 52.0, 0.8);
    let c = synthetic_face(100.0, 100.0, 140.0, 140.0, 0.7);
    assert!(bbox_iou(a.bbox, b.bbox) > 0.7);
    let kept = nms_faces(vec![b, c, a], 0.3, 5);
    assert_eq!(kept.len(), 2);
    assert_eq!(kept[0].score, 0.9);
    assert_eq!(kept[1].score, 0.7);
}

// ============================================================================
// 2. Reference Face-Crop, Tile Planning & Feathered Mask Tests
// ============================================================================

#[test]
fn reference_face_crop_padding_clamping_and_grid_snapping() {
    let img = gradient_image(1000, 800, [0, 0, 0]);
    let cfg = ReferenceCropConfig {
        padding_ratio: 1.6,
        top_expand: 0.45,
        bottom_expand: 0.25,
        target_size: Some(512),
        grid: 32,
        filter: ResampleFilter::Lanczos3,
    };

    // Centered face: crop must be square, expanded more upward (for hair) than downward,
    // and resized cleanly to 512x512 (multiple of 32).
    let face_mid = synthetic_face(450.0, 350.0, 550.0, 450.0, 0.95);
    let crop_mid = extract_reference_face_crop(&img, &face_mid, &cfg).expect("crop mid");
    assert_eq!(crop_mid.source_region.width, crop_mid.source_region.height);
    assert_eq!((crop_mid.image.width, crop_mid.image.height), (512, 512));
    assert_eq!(crop_mid.image.width % 32, 0);
    let top_margin = face_mid.bbox[1] - crop_mid.source_region.y as f32;
    let bot_margin = (crop_mid.source_region.y + crop_mid.source_region.height) as f32 - face_mid.bbox[3];
    assert!(
        top_margin > bot_margin,
        "head-and-hair crop should allocate more headroom ({top_margin}) than chin margin ({bot_margin})"
    );
    // Remapped face must sit safely inside the 512x512 crop.
    assert!(crop_mid.face_in_crop.bbox[0] > 50.0 && crop_mid.face_in_crop.bbox[2] < 462.0);

    // Top-left corner face: must clamp safely to (0, 0) without panicking or losing the face.
    let face_corner = synthetic_face(5.0, 5.0, 65.0, 75.0, 0.92);
    let crop_corner = extract_reference_face_crop(&img, &face_corner, &cfg).expect("crop corner");
    assert_eq!(crop_corner.source_region.x, 0);
    assert_eq!(crop_corner.source_region.y, 0);
    assert!(crop_corner.source_region.x + crop_corner.source_region.width <= img.width);
    assert!(crop_corner.source_region.y + crop_corner.source_region.height <= img.height);
    assert_eq!((crop_corner.image.width, crop_corner.image.height), (512, 512));

    // Bottom-right corner face: clamped safely inside bounds.
    let face_br = synthetic_face(930.0, 720.0, 995.0, 795.0, 0.91);
    let crop_br = extract_reference_face_crop(&img, &face_br, &cfg).expect("crop br");
    assert_eq!(crop_br.source_region.x + crop_br.source_region.width, img.width);
    assert_eq!(crop_br.source_region.y + crop_br.source_region.height, img.height);
}

#[test]
fn detailer_tile_planner_zooms_small_faces_and_snaps_to_grid() {
    let cfg = DetailerTileConfig {
        context_scale: 2.2,
        detail_size: 512,
        upscale_only_when_smaller: true,
        max_detail_size: Some(1024),
        grid: 32,
        ..Default::default()
    };

    // Small 80x80 face in 1024x1024 canvas -> tile ~176x176, zoomed UP to 512x512.
    let small_face = synthetic_face(400.0, 400.0, 480.0, 480.0, 0.95);
    let plan_small = plan_detailer_tile(1024, 1024, &small_face, &cfg).expect("plan small");
    assert!(plan_small.was_zoomed);
    assert_eq!((plan_small.work_width, plan_small.work_height), (512, 512));
    assert_eq!(plan_small.work_width % 32, 0);
    assert_eq!(plan_small.work_height % 32, 0);

    // Large 350x350 face in 1024x1024 canvas -> tile ~770x770 > 512 -> stays ~768x768 (not shrunk).
    let large_face = synthetic_face(320.0, 320.0, 670.0, 670.0, 0.98);
    let plan_large = plan_detailer_tile(1024, 1024, &large_face, &cfg).expect("plan large");
    assert!(!plan_large.was_zoomed);
    assert!(plan_large.work_width >= 736 && plan_large.work_width <= 800);
    assert_eq!(plan_large.work_width % 32, 0);
}

#[test]
fn feathered_face_mask_interior_one_border_zero_and_monotonic_falloff() {
    let face = synthetic_face(72.0, 76.0, 184.0, 196.0, 0.99);
    let cfg = FaceMaskConfig {
        use_landmark_rotation: false, // axis-aligned for exact ray check
        falloff: FeatherFalloff::RaisedCosine,
        ..Default::default()
    };
    let mask = generate_feathered_face_mask(256, 256, &face, &cfg).expect("generate mask");

    // All values finite and in [0.0, 1.0].
    assert!(mask.data.iter().all(|&a| a.is_finite() && (0.0..=1.0).contains(&a)));

    // Strictly 0.0 on all 4 tile borders (zero hard rectangular composite seams).
    for x in 0..mask.width {
        assert_eq!(mask.get(x, 0), 0.0, "top border x={x}");
        assert_eq!(mask.get(x, mask.height - 1), 0.0, "bottom border x={x}");
    }
    for y in 0..mask.height {
        assert_eq!(mask.get(0, y), 0.0, "left border y={y}");
        assert_eq!(mask.get(mask.width - 1, y), 0.0, "right border y={y}");
    }

    // Interior core around face center is strictly 1.0.
    let cx = 128usize;
    let cy = 124usize;
    assert_eq!(mask.get(cx, cy), 1.0, "face center must be strictly 1.0");

    // Monotonic non-increasing falloff along horizontal and vertical rays outward from center.
    for x in (cx + 1)..mask.width {
        assert!(
            mask.get(x, cy) <= mask.get(x - 1, cy) + 1e-6,
            "non-monotonic right ray at x={x}: {} > {}",
            mask.get(x, cy),
            mask.get(x - 1, cy)
        );
    }
    for x in (0..cx).rev() {
        assert!(
            mask.get(x, cy) <= mask.get(x + 1, cy) + 1e-6,
            "non-monotonic left ray at x={x}"
        );
    }
    for y in (cy + 1)..mask.height {
        assert!(
            mask.get(cx, y) <= mask.get(cx, y - 1) + 1e-6,
            "non-monotonic down ray at y={y}"
        );
    }
    for y in (0..cy).rev() {
        assert!(
            mask.get(cx, y) <= mask.get(cx, y + 1) + 1e-6,
            "non-monotonic up ray at y={y}"
        );
    }

    // Verify smooth intermediate values exist in the feather band (not a hard binary mask).
    let mid_count = mask.data.iter().filter(|&&a| a > 0.1 && a < 0.9).count();
    assert!(mid_count > 500, "feathered transition band must have smooth intermediate values");

    // Also test Gaussian-refined + landmark-rotated mask keeps border == 0.0.
    let mut tilted_face = face.clone();
    tilted_face.landmarks[0] = [98.0, 112.0];
    tilted_face.landmarks[1] = [158.0, 128.0];
    let cfg_gauss = FaceMaskConfig {
        use_landmark_rotation: true,
        falloff: FeatherFalloff::RaisedCosineWithGaussian { sigma: 2.5 },
        ..Default::default()
    };
    let mask_g = generate_feathered_face_mask(256, 256, &tilted_face, &cfg_gauss)
        .expect("gaussian mask");
    assert_eq!(mask_g.get(0, 128), 0.0);
    assert_eq!(mask_g.get(255, 128), 0.0);
    assert!(mask_g.get(128, 124) > 0.95);
}

// ============================================================================
// 3. Multi-Face Optimal Bipartite Matcher Tests
// ============================================================================

#[test]
fn bipartite_matcher_two_refs_in_three_person_scene_swap_invariance_and_bystander_rejection() {
    // 2 reference people (Alice = [1, 0, 0], Bob = [0, 1, 0]) in a 3-person generated scene
    // where Bob is on the LEFT (target 0), a bystander Charlie ([0, 0, 1]) is in the MIDDLE
    // (target 1), and Alice is on the RIGHT (target 2) -> tests left/right swap invariance AND
    // bystander rejection simultaneously!
    let ref_embs = vec![
        vec![1.0, 0.0, 0.0], // Ref 0: Alice
        vec![0.0, 1.0, 0.0], // Ref 1: Bob
    ];
    let target_embs = vec![
        vec![0.05, 0.98, 0.02], // Target 0 (left): Bob
        vec![0.05, 0.05, 0.99], // Target 1 (middle): Bystander Charlie
        vec![0.97, 0.04, 0.01], // Target 2 (right): Alice
    ];

    let cfg = MatcherConfig {
        min_similarity: 0.5,
        spatial_tiebreak_weight: 0.02,
    };
    let report = match_faces_with_embeddings(
        &ref_embs,
        &target_embs,
        Some(&[0.0, 1.0]),      // Alice left, Bob right in refs
        Some(&[0.15, 0.5, 0.85]), // Bob left, Bystander middle, Alice right in generated scene
        &cfg,
    )
    .expect("match_faces_with_embeddings");

    assert_eq!(report.matches.len(), 2);
    assert_eq!(report.matches[0].ref_index, 0);
    assert_eq!(report.matches[0].target_index, 2, "Alice must match right-side Target 2");
    assert_eq!(report.matches[1].ref_index, 1);
    assert_eq!(report.matches[1].target_index, 0, "Bob must match left-side Target 0");
    assert!(report.unmatched_refs.is_empty());
    assert_eq!(report.unmatched_targets, vec![1], "Bystander Target 1 must be left untouched");
}

#[test]
fn bipartite_matcher_bystander_never_steals_higher_scoring_match() {
    // Classic pre-thresholding invariant:
    // Ref 0 has sim 0.85 to Target 0 and 0.30 to Bystander (below 0.50).
    // Ref 1 has sim 0.70 to Target 0 and 0.10 to Bystander (below 0.50).
    // Naive un-gated Hungarian would sum 0.30 + 0.70 = 1.00 > 0.85 + 0.10 and mistakenly assign
    // Ref 1 -> Target 0 while dropping Ref 0! Pre-gated Hungarian must assign Ref 0 -> Target 0.
    let ref_embs = vec![
        vec![0.85, 0.30, 0.433],
        vec![0.70, 0.10, 0.707],
    ];
    let target_embs = vec![
        vec![1.0, 0.0, 0.0], // Target 0
        vec![0.0, 1.0, 0.0], // Bystander
    ];
    let cfg = MatcherConfig {
        min_similarity: 0.50,
        spatial_tiebreak_weight: 0.0,
    };
    let report = match_faces_with_embeddings(&ref_embs, &target_embs, None, None, &cfg)
        .expect("bystander non-stealing match");
    assert_eq!(report.matches.len(), 1);
    assert_eq!(report.matches[0].ref_index, 0);
    assert_eq!(report.matches[0].target_index, 0);
    assert_eq!(report.unmatched_refs, vec![1]);
    assert_eq!(report.unmatched_targets, vec![1]);
}

#[test]
fn bipartite_matcher_spatial_tiebreak_resolves_identical_embeddings_deterministically() {
    let identical = vec![0.6, 0.8];
    let ref_embs = vec![identical.clone(), identical.clone()];
    let target_embs = vec![identical.clone(), identical];
    let cfg = MatcherConfig {
        min_similarity: 0.5,
        spatial_tiebreak_weight: 0.02,
    };
    let report = match_faces_with_embeddings(
        &ref_embs,
        &target_embs,
        Some(&[0.2, 0.8]),
        Some(&[0.25, 0.75]),
        &cfg,
    )
    .expect("tiebreak");
    assert_eq!(report.matches.len(), 2);
    assert_eq!(report.matches[0].target_index, 0);
    assert_eq!(report.matches[1].target_index, 1);
}

#[test]
fn histogram_geometry_embedder_separates_distinct_synthetic_identities() {
    let embedder = HistogramGeometryEmbedder::default();
    let face = synthetic_face(16.0, 20.0, 112.0, 116.0, 0.99);

    let mut alice = solid_image(128, 128, [30, 30, 30]);
    paint_synthetic_person(&mut alice, face.bbox, [230, 200, 70], [235, 195, 175], [40, 80, 200]);

    let mut alice_dim = solid_image(128, 128, [25, 25, 25]);
    paint_synthetic_person(&mut alice_dim, face.bbox, [205, 175, 55], [210, 170, 150], [35, 70, 180]);

    let mut bob = solid_image(128, 128, [30, 30, 30]);
    paint_synthetic_person(&mut bob, face.bbox, [25, 20, 20], [115, 75, 55], [200, 45, 45]);

    let e_alice = embedder.embed(&alice, &face).expect("embed alice");
    let e_alice_dim = embedder.embed(&alice_dim, &face).expect("embed alice_dim");
    let e_bob = embedder.embed(&bob, &face).expect("embed bob");

    let sim_same = cosine_similarity(&e_alice, &e_alice_dim).expect("sim same");
    let sim_diff = cosine_similarity(&e_alice, &e_bob).expect("sim diff");
    assert!(
        sim_same > sim_diff + 0.15,
        "same identity ({sim_same}) should clearly beat different identity ({sim_diff})"
    );

    let report = match_faces(
        &embedder,
        &[(&alice, &face), (&bob, &face)],
        &[(&bob, &face), (&alice_dim, &face)],
        None,
        None,
        &MatcherConfig::default(),
    )
    .expect("match_faces with HistogramGeometryEmbedder");
    assert_eq!(report.matches.len(), 2);
    assert_eq!(report.matches[0].target_index, 1); // Alice -> Target 1
    assert_eq!(report.matches[1].target_index, 0); // Bob -> Target 0
}

// ============================================================================
// 4. CIE L*a*b* Color-Matched & Feathered Composite Tests
// ============================================================================

#[test]
fn srgb_lab_roundtrip_is_exact() {
    let samples = [
        [0, 0, 0],
        [255, 255, 255],
        [128, 128, 128],
        [235, 190, 165], // light skin
        [140, 92, 68],   // dark skin
        [220, 40, 30],
        [30, 180, 90],
        [25, 75, 215],
    ];
    for rgb in samples {
        let lab = rgb_u8_to_lab(rgb);
        let back = lab_to_rgb_u8(lab);
        for c in 0..3 {
            assert!(
                (rgb[c] as i32 - back[c] as i32).abs() <= 1,
                "Lab round-trip error for {rgb:?} -> {lab:?} -> {back:?}"
            );
        }
    }
}

#[test]
fn composite_roundtrip_and_lab_color_match_remove_tint_seams() {
    let orig_canvas = gradient_image(256, 256, [15, 5, -5]);
    let face = synthetic_face(88.0, 88.0, 168.0, 168.0, 0.99);
    let tile_cfg = DetailerTileConfig {
        context_scale: 1.8,
        detail_size: 256,
        grid: 16,
        ..Default::default()
    };
    let plan = plan_detailer_tile(256, 256, &face, &tile_cfg).expect("plan");
    let tile = extract_detailer_tile(&orig_canvas, &plan, &tile_cfg).expect("extract tile");

    // 1) Round-trip compositing the unmodified tile back onto canvas preserves pixels closely
    //    and leaves every pixel outside `source_region` bit-identical.
    let mut roundtrip = orig_canvas.clone();
    composite_face_tile(
        &mut roundtrip,
        plan.source_region,
        &tile.tile_image,
        &tile.mask,
        &CompositeConfig::default(),
    )
    .expect("composite roundtrip");

    let mut max_inside_diff = 0i32;
    for y in 0..256 {
        for x in 0..256 {
            let p = (y * 256 + x) * 3;
            let in_reg = x >= plan.source_region.x
                && x < plan.source_region.x + plan.source_region.width
                && y >= plan.source_region.y
                && y < plan.source_region.y + plan.source_region.height;
            for c in 0..3 {
                let d = (roundtrip.data[p + c] as i32 - orig_canvas.data[p + c] as i32).abs();
                if !in_reg {
                    assert_eq!(d, 0, "pixel outside composite region ({x},{y}) must not change");
                } else {
                    max_inside_diff = max_inside_diff.max(d);
                }
            }
        }
    }
    assert!(
        max_inside_diff <= 4,
        "unmodified zoomed round-trip max pixel diff expected <= 4, got {max_inside_diff}"
    );

    // 2) Apply a uniform warm/bright +35/+15/-20 color cast to an unclipped mid-range patch and
    //    verify LabMeanStd and RgbMeanStd color matching both collapse the tint seam!
    let mut target_data = Vec::with_capacity(128 * 128 * 3);
    for y in 0..128usize {
        for x in 0..128usize {
            target_data.push((60 + (x * 110) / 128) as u8);
            target_data.push((65 + (y * 100) / 128) as u8);
            target_data.push((70 + ((x + y) * 90) / 256) as u8);
        }
    }
    let target_patch = RgbImage::new(128, 128, target_data).expect("midrange patch");
    let mut tinted = target_patch.clone();
    for px in tinted.data.as_chunks_mut::<3>().0 {
        px[0] = (px[0] as i32 + 35).clamp(0, 255) as u8;
        px[1] = (px[1] as i32 + 15).clamp(0, 255) as u8;
        px[2] = (px[2] as i32 - 20).clamp(0, 255) as u8;
    }
    let mask_small = generate_feathered_face_mask(
        128,
        128,
        &synthetic_face(32.0, 32.0, 96.0, 96.0, 0.99),
        &FaceMaskConfig::default(),
    )
    .expect("mask_small");

    let matched_lab = color_match_tile(
        &tinted,
        &target_patch,
        &mask_small.data,
        &CompositeConfig {
            color_match: ColorMatchMode::LabMeanStd,
            ..Default::default()
        },
    )
    .expect("color_match_tile lab");

    let matched_rgb = color_match_tile(
        &tinted,
        &target_patch,
        &mask_small.data,
        &CompositeConfig {
            color_match: ColorMatchMode::RgbMeanStd,
            ..Default::default()
        },
    )
    .expect("color_match_tile rgb");

    let mean_abs_err = |a: &RgbImage, b: &RgbImage| -> f64 {
        let sum: f64 = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
            .sum();
        sum / (a.data.len() as f64)
    };
    let err_before = mean_abs_err(&tinted, &target_patch);
    let err_lab = mean_abs_err(&matched_lab, &target_patch);
    let err_rgb = mean_abs_err(&matched_rgb, &target_patch);
    assert!(
        err_lab < err_before * 0.15,
        "Lab color matching should sharply reduce tint seam: before={err_before:.2}, after={err_lab:.2}"
    );
    assert!(
        err_rgb < err_before * 0.05,
        "RGB color matching should sharply reduce tint seam: before={err_before:.2}, after={err_rgb:.2}"
    );
}

// ============================================================================
// 5. End-to-End `FaceDetailerPipeline` Tests (Strategy A + Strategy B)
// ============================================================================

/// Deterministic test detector returning faces keyed by `(width, height)` or fixed map.
struct MockDetector {
    by_size: BTreeMap<(usize, usize), Vec<DetectedFace>>,
}

impl FaceDetector for MockDetector {
    fn detect(&self, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        Ok(self
            .by_size
            .get(&(image.width, image.height))
            .cloned()
            .unwrap_or_default())
    }
}

/// Deterministic test embedder returning embeddings based on dominant red vs blue skin/hair
/// cues so our pipeline test verifies exact ref-to-target routing independently of colors.
struct ColorCueEmbedder;

impl FaceEmbedder for ColorCueEmbedder {
    fn embed(&self, face_crop: &RgbImage, _face_in_crop: &DetectedFace) -> Result<Vec<f32>> {
        let mut r = 0.0_f64;
        let mut g = 0.0_f64;
        let mut b = 0.0_f64;
        for px in face_crop.data.as_chunks::<3>().0 {
            r += f64::from(px[0]);
            g += f64::from(px[1]);
            b += f64::from(px[2]);
        }
        let n = (face_crop.width * face_crop.height).max(1) as f64;
        // Center around neutral mid-gray (100) so distinct colored faces point in orthogonal/opposite directions.
        Ok(vec![
            ((r / n) - 100.0) as f32,
            ((g / n) - 100.0) as f32,
            ((b / n) - 100.0) as f32,
        ])
    }
}

#[test]
fn pipeline_strategy_a_augment_references_extracts_wide_and_skips_closeup() {
    // Ref 0: 800x600 full-body shot with a small 80x80 face (area fraction = 6400 / 480000 = 1.33% < 20%).
    let wide_ref = gradient_image(800, 600, [0, 0, 0]);
    let wide_face = synthetic_face(360.0, 90.0, 440.0, 170.0, 0.96);

    // Ref 1: 400x400 tight portrait where face fills 240x240 (area fraction = 36% >= 20%).
    let closeup_ref = gradient_image(400, 400, [10, 10, 10]);
    let closeup_face = synthetic_face(80.0, 80.0, 320.0, 320.0, 0.98);

    let mut by_size = BTreeMap::new();
    by_size.insert((800, 600), vec![wide_face]);
    by_size.insert((400, 400), vec![closeup_face]);
    let detector = MockDetector { by_size };

    let cfg = ReferenceAugmentConfig {
        max_face_area_fraction: 0.20,
        crop: ReferenceCropConfig {
            target_size: Some(512),
            grid: 16,
            ..Default::default()
        },
        ..Default::default()
    };

    let out = augment_references_with_face_crops(&detector, &[wide_ref, closeup_ref], &cfg)
        .expect("augment references");

    // 2 originals + 1 extracted tight face crop (only from wide_ref, NOT from closeup_ref).
    assert_eq!(out.references.len(), 3);
    assert_eq!(out.extracted_crops.len(), 1);
    assert!(matches!(out.references[0].kind, ReferenceKind::Original));
    assert!(matches!(out.references[1].kind, ReferenceKind::Original));
    assert_eq!(out.references[2].source_ref_index, 0);
    assert!(matches!(
        out.references[2].kind,
        ReferenceKind::ExtractedFaceCrop { .. }
    ));
    assert_eq!((out.references[2].image.width, out.references[2].image.height), (512, 512));
}

#[test]
fn pipeline_strategy_b_detail_faces_end_to_end_multi_person_with_bystander() {
    // Ref 0 (Alice): strong RED-channel face signature.
    let mut ref_alice = solid_image(300, 300, [100, 100, 100]);
    let ref_alice_face = synthetic_face(100.0, 100.0, 200.0, 200.0, 0.97);
    paint_rect(&mut ref_alice, 70, 70, 230, 230, [230, 90, 90]);

    // Ref 1 (Bob): strong BLUE-channel face signature.
    let mut ref_bob = solid_image(304, 304, [100, 100, 100]);
    let ref_bob_face = synthetic_face(100.0, 100.0, 200.0, 200.0, 0.96);
    paint_rect(&mut ref_bob, 70, 70, 234, 234, [90, 90, 230]);

    // Generated Pass-1 canvas (1024x512) with 3 faces:
    //   - Target 0 (left, x=80..160):  Bob (BLUE) — swapped relative to ref order!
    //   - Target 1 (center, x=460..540): Bystander Charlie (GREEN) — must NOT be refined!
    //   - Target 2 (right, x=820..900): Alice (RED)
    let mut generated = solid_image(1024, 512, [100, 100, 100]);
    let tgt_bob = synthetic_face(80.0, 180.0, 160.0, 260.0, 0.95);
    let tgt_bystander = synthetic_face(460.0, 180.0, 540.0, 260.0, 0.94);
    let tgt_alice = synthetic_face(820.0, 180.0, 900.0, 260.0, 0.96);
    paint_rect(&mut generated, 40, 140, 200, 300, [95, 95, 225]);
    paint_rect(&mut generated, 420, 140, 580, 300, [95, 225, 95]);
    paint_rect(&mut generated, 780, 140, 940, 300, [225, 95, 95]);

    let mut by_size = BTreeMap::new();
    by_size.insert((300, 300), vec![ref_alice_face]);
    by_size.insert((304, 304), vec![ref_bob_face]);
    by_size.insert((1024, 512), vec![tgt_bob, tgt_bystander, tgt_alice]);
    let detector = MockDetector { by_size };

    let pipeline = FaceDetailerPipeline::new(detector, ColorCueEmbedder);
    let cfg = DetailerConfig {
        tile: DetailerTileConfig {
            detail_size: 512,
            grid: 16,
            ..Default::default()
        },
        matcher: MatcherConfig {
            min_similarity: 0.6,
            spatial_tiebreak_weight: 0.02,
        },
        composite: CompositeConfig {
            // Disable color matching here so our mock refiner's marker color is directly observable.
            color_match: ColorMatchMode::None,
            ..Default::default()
        },
        ..Default::default()
    };

    let mut refiner_calls = Vec::new();
    let out = pipeline
        .detail_faces_with_fn(&generated, &[ref_alice, ref_bob], &cfg, |req| {
            // Every zoomed tile must be grid-snapped to 512x512 and have a valid feathered mask.
            assert_eq!((req.tile.width, req.tile.height), (512, 512));
            assert_eq!((req.mask.width, req.mask.height), (512, 512));
            assert!(req.plan.was_zoomed);
            assert_eq!(req.mask.get(0, 0), 0.0);

            refiner_calls.push((req.match_info.ref_index, req.match_info.target_index));

            // Paint a distinct ref-specific refinement marker onto the returned tile.
            let marker = if req.match_info.ref_index == 0 {
                [250, 200, 200] // Refined Alice
            } else {
                [200, 200, 250] // Refined Bob
            };
            Ok(solid_image(req.tile.width, req.tile.height, marker))
        })
        .expect("detail_faces_with_fn");

    // Refiner must have been called ONLY for Alice (ref 0 -> target 2) and Bob (ref 1 -> target 0).
    assert_eq!(refiner_calls.len(), 2);
    assert!(refiner_calls.contains(&(0, 2)), "Alice (ref 0) must refine Target 2");
    assert!(refiner_calls.contains(&(1, 0)), "Bob (ref 1) must refine Target 0");
    assert_eq!(out.match_report.unmatched_targets, vec![1], "Bystander Target 1 untouched");
    assert_eq!(out.detailed_faces.len(), 2);

    // Check output canvas pixels:
    // 1) Bob's center (120, 220) was refined to Bob's marker [200, 200, 250].
    let p_bob = (220 * 1024 + 120) * 3;
    assert_eq!(&out.image.data[p_bob..p_bob + 3], &[200, 200, 250]);

    // 2) Alice's center (860, 220) was refined to Alice's marker [250, 200, 200].
    let p_alice = (220 * 1024 + 860) * 3;
    assert_eq!(&out.image.data[p_alice..p_alice + 3], &[250, 200, 200]);

    // 3) Bystander's entire face region (460..540, 180..260) is 100% untouched!
    let p_bystander = (220 * 1024 + 500) * 3;
    assert_eq!(&out.image.data[p_bystander..p_bystander + 3], &[95, 225, 95]);

    // 4) Background pixel far away (10, 10) is 100% untouched!
    let p_bg = (10 * 1024 + 10) * 3;
    assert_eq!(&out.image.data[p_bg..p_bg + 3], &[100, 100, 100]);
}

#[test]
fn pipeline_detail_faces_with_no_detected_faces_is_noop() {
    let generated = gradient_image(256, 256, [0, 0, 0]);
    let detector = MockDetector {
        by_size: BTreeMap::new(),
    };
    let pipeline = FaceDetailerPipeline::with_default_embedder(detector);
    let mut calls = 0usize;
    let out = pipeline
        .detail_faces_with_fn(
            &generated,
            std::slice::from_ref(&generated),
            &DetailerConfig::default(),
            |_| {
            calls += 1;
            unreachable!("refiner must not be called when no faces are detected")
        })
        .expect("noop detail_faces");
    assert_eq!(calls, 0);
    assert_eq!(out.image.data, generated.data);
    assert!(out.detailed_faces.is_empty());
}

// ============================================================================
// 6. Adversarial NaN-Handling, Swapped-Eye Rotation & Rectangular Matching Tests
// ============================================================================

#[test]
fn decode_yunet_outputs_rejects_nan_bboxes_landmarks_and_inv_scales() {
    let rows = 4usize;
    let cols = 4usize;
    let hw = rows * cols;
    let mut lvl = YuNetLevelOutput {
        stride: 16,
        rows,
        cols,
        cls_logits: vec![-10.0; hw],
        obj_logits: vec![-10.0; hw],
        bbox: vec![0.0; 4 * hw],
        kps: vec![0.0; 10 * hw],
    };

    // Cell (1, 1): NaN bbox dx -> must be dropped cleanly.
    let idx_nan_bbox = cols + 1;
    lvl.cls_logits[idx_nan_bbox] = 5.0;
    lvl.obj_logits[idx_nan_bbox] = 5.0;
    lvl.bbox[idx_nan_bbox] = f32::NAN;
    lvl.bbox[2 * hw + idx_nan_bbox] = 2.0_f32.ln();
    lvl.bbox[3 * hw + idx_nan_bbox] = 2.0_f32.ln();

    // Cell (2, 2): valid bbox, but NaN landmark kx -> must be dropped cleanly.
    let idx_nan_kps = 2 * cols + 2;
    lvl.cls_logits[idx_nan_kps] = 5.0;
    lvl.obj_logits[idx_nan_kps] = 5.0;
    lvl.bbox[2 * hw + idx_nan_kps] = 2.0_f32.ln();
    lvl.bbox[3 * hw + idx_nan_kps] = 2.0_f32.ln();
    lvl.kps[4 * hw + idx_nan_kps] = f32::NAN;

    // Cell (0, 3): valid finite detection -> must survive alone.
    let idx_ok = 3;
    lvl.cls_logits[idx_ok] = 4.0;
    lvl.obj_logits[idx_ok] = 4.0;
    lvl.bbox[2 * hw + idx_ok] = 2.0_f32.ln();
    lvl.bbox[3 * hw + idx_ok] = 2.0_f32.ln();

    let dets = decode_yunet_outputs(&[lvl.clone()], 0.6, 0.3, 100, 1.0, 1.0, 64, 64)
        .expect("decode drops NaN candidates");
    assert_eq!(dets.len(), 1, "only the single finite candidate should survive");
    assert!(dets[0].bbox.iter().all(|v| v.is_finite()));
    assert!(dets[0].landmarks.iter().flatten().all(|v| v.is_finite()));

    // Non-finite inv_scale must return Err.
    assert!(decode_yunet_outputs(&[lvl], 0.6, 0.3, 100, f32::NAN, 1.0, 64, 64).is_err());
}

#[test]
fn matcher_rejects_nan_positions_and_handles_more_refs_than_targets() {
    let ref_embs = vec![
        vec![1.0, 0.0, 0.0], // Ref 0: Alice
        vec![0.0, 1.0, 0.0], // Ref 1: Bob (absent from scene)
        vec![0.0, 0.0, 1.0], // Ref 2: Carol
    ];
    let target_embs = vec![
        vec![0.02, 0.03, 0.99], // Target 0: Carol
        vec![0.98, 0.04, 0.01], // Target 1: Alice
    ];
    let cfg = MatcherConfig {
        min_similarity: 0.5,
        spatial_tiebreak_weight: 0.02,
    };

    // NaN in explicit positions must error rather than corrupting rewards.
    assert!(
        match_faces_with_embeddings(
            &ref_embs,
            &target_embs,
            Some(&[0.0, f32::NAN, 1.0]),
            None,
            &cfg,
        )
        .is_err()
    );
    assert!(
        match_faces_with_embeddings(
            &ref_embs,
            &target_embs,
            None,
            Some(&[0.2, f32::INFINITY]),
            &cfg,
        )
        .is_err()
    );

    // Rectangular 3 refs vs 2 targets: Alice -> Target 1, Carol -> Target 0, Bob unmatched.
    let report = match_faces_with_embeddings(&ref_embs, &target_embs, None, None, &cfg)
        .expect("rectangular 3x2 match");
    assert_eq!(report.matches.len(), 2);
    assert_eq!(report.matches[0].ref_index, 0);
    assert_eq!(report.matches[0].target_index, 1);
    assert_eq!(report.matches[1].ref_index, 2);
    assert_eq!(report.matches[1].target_index, 0);
    assert_eq!(report.unmatched_refs, vec![1]);
    assert!(report.unmatched_targets.is_empty());
}

#[test]
fn feathered_mask_swapped_eye_order_invariance_and_invalid_source_resize_guard() {
    let mut face_normal = synthetic_face(72.0, 76.0, 184.0, 196.0, 0.99);
    face_normal.landmarks[0] = [98.0, 112.0];
    face_normal.landmarks[1] = [158.0, 128.0];

    let mut face_swapped = face_normal.clone();
    face_swapped.landmarks.swap(0, 1);

    let cfg = FaceMaskConfig {
        use_landmark_rotation: true,
        ..Default::default()
    };
    let m1 = generate_feathered_face_mask(256, 256, &face_normal, &cfg).expect("mask normal");
    let m2 = generate_feathered_face_mask(256, 256, &face_swapped, &cfg).expect("mask swapped");
    for (a, b) in m1.data.iter().zip(&m2.data) {
        assert!(
            (a - b).abs() < 1e-6,
            "swapped eye landmark order must produce identical roll mask: {a} vs {b}"
        );
    }

    // Empty or mismatched source FeatheredMask must fail cleanly on resize_bilinear.
    let empty_mask = crate::crop::FeatheredMask {
        width: 0,
        height: 0,
        data: Vec::new(),
    };
    assert!(empty_mask.resize_bilinear(16, 16).is_err());

    let bad_len_mask = crate::crop::FeatheredMask {
        width: 4,
        height: 4,
        data: vec![0.0; 10],
    };
    assert!(bad_len_mask.resize_bilinear(8, 8).is_err());
}
