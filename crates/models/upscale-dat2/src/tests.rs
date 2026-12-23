use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cozy_plugin_spec::{ImageFormat, MediaKind, ResolvedStagedMedia, StagedInputs};
use serde_json::json;
use strassen::author::{CheckpointWeightStore, Ops, WeightSlot, encode_f32_slice};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::exec::{
    ExecTarget, HardwareBudget, WeightEncoding, bind_cuda_plan, compile_plan_ladder_prepared,
};
use strassen::prelude::{Accum, DType, HostTensor, Image, Layout, TensorDesc, plan_tile_axis};
use strassen::SmArch;
use strassen_model::{
    HostAuthorSession, LocalRunHarness, ModelError, NullTextEncoder, PrepareMeta, RunCtx,
    RunProgressSink, WeightSlots,
};

use crate::config::{
    Dat2Config, ResiConnection, Upsampler, infer_dat2_config_from_component,
    looks_like_upscale_dat2_component,
};
use crate::entrypoints::{
    UPSCALE_IMAGE, UPSCALE_IMAGE_REGISTRATION, UpscaleDat2ResolvedRequest, dat2_upscale_pass_rgb8,
    package,
};
use crate::model::{
    ALIGN, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, build_rpe_biases, dat2_forward,
    dat2_tile_plan, mount_dat2_checkpoint, passes, picture_size, populate_synthetic_dat2_weights,
    replicate_pad_min16, resize_lanczos3_plane_u8,
};

fn build_synthetic_dat2_host(
    cfg: &Dat2Config,
    seed: u64,
    vram_cap: Option<u64>,
) -> (Arc<Engine>, HostAuthorSession) {
    let engine = Engine::cpu(SmArch::Sm120);
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_dat2_weights(&store, WeightSlot::DEFAULT, cfg, seed)
        .expect("populate synthetic DAT2 weights");
    let host = HostAuthorSession::open_for_cpu_test(Arc::clone(&engine), vram_cap, store)
        .expect("open CPU HostAuthorSession")
        .with_slot_config(WeightSlot::DEFAULT, cfg)
        .expect("attach Dat2Config");
    (engine, host)
}

/// (a) Tile grid / seam-ramp math invariant, pointwise multi-tile `req.tile_map` vs single-tile
/// `req.compute` parity, and cooperative per-tile progress + cancellation.
#[test]
fn tile_grid_seam_ramp_multitile_parity_and_cancellation() {
    // 1. Canonical DAT2 32-aligned axis partitioning and explicit `edge = overlap * scale` plan.
    assert_eq!(
        plan_tile_axis(1024, TILE, OVERLAP, ALIGN).unwrap(),
        (vec![0, 320, 640], 384)
    );
    let canon_plan = dat2_tile_plan(1024, 1024, TILE, OVERLAP, 4).unwrap();
    assert_eq!(canon_plan.tiles.len(), 9);
    assert_eq!(canon_plan.accum, Accum::F64);
    for t in &canon_plan.tiles {
        assert_eq!(t.src.extent, vec![384, 384]);
        assert_eq!(t.dst.extent, vec![1536, 1536]);
        assert_eq!(t.ramp_edge.as_deref(), Some(&[128, 128][..]));
    }

    // 2. Pointwise-only DAT2 weights guarantee mathematically exact parity between single-tile
    //    `req.compute` and multi-tile `req.tile_map` (`Accum::F64`, `edge = overlap * scale`).
    let cfg = Dat2Config {
        img_size: 8,
        in_chans: 3,
        embed_dim: 32,
        num_feat: 8,
        split_size: (2, 4),
        depth: vec![2],
        num_heads: vec![2],
        expansion_factor: 2.0,
        qkv_bias: true,
        resi_connection: ResiConnection::OneConv,
        upsampler: Upsampler::PixelShuffle,
        scale: 2,
        img_range: 1.0,
    };
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    for (key, shape, dtype) in cfg.weight_specs().unwrap() {
        if dtype != DType::F32 {
            continue;
        }
        let numel: usize = shape.iter().product();
        let vals = if key.ends_with(".rpe_biases") {
            let (h_sp, w_sp) = if key.contains(".attns.0.") {
                cfg.split_size
            } else {
                (cfg.split_size.1, cfg.split_size.0)
            };
            build_rpe_biases(h_sp, w_sp)
        } else if key.ends_with(".running_var") || key.ends_with(".temperature") {
            vec![1.0_f32; numel]
        } else if matches!(
            key.as_str(),
            "conv_first.weight"
                | "conv_before_upsample.0.weight"
                | "upsample.0.weight"
                | "conv_last.weight"
        ) {
            let [oc, ic, kh, kw] = [shape[0], shape[1], shape[2], shape[3]];
            let mut v = vec![0.0_f32; numel];
            for o in 0..oc {
                for i in 0..ic {
                    let val = (((o * 13 + i * 7 + 3) % 11) as f32 - 5.0) * 0.04;
                    v[((o * ic + i) * kh + 1) * kw + 1] = val;
                }
            }
            v
        } else {
            vec![0.0_f32; numel]
        };
        store
            .insert_f32(WeightSlot::DEFAULT, &key, shape, &vals)
            .unwrap();
    }

    let engine = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_for_cpu_test(Arc::clone(&engine), None, store).unwrap();

    let (h, w) = (24usize, 20usize);
    let x_vals: Vec<f32> = (0..(3 * h * w))
        .map(|i| ((i as f32) * 0.023).sin() * 0.35 + 0.5)
        .collect();
    let plan = dat2_tile_plan(h, w, 16, 4, cfg.scale).unwrap();
    assert_eq!(plan.tiles.len(), 4);

    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let (untiled, tiled) = host
        .run_request(&mut ctx, 1, |req| {
            let cfg_c = cfg.clone();
            let plan_c = plan.clone();
            let x_c = x_vals.clone();
            Box::pin(async move {
                let ht = HostTensor::from_f32(&x_c, vec![1, 3, h, w])?.with_layout(Layout::Nchw);
                let x_dev = req.import(ht).await?;
                let y_single = req
                    .compute(&x_dev, |ops, v| dat2_forward(ops, v, &cfg_c, false))
                    .await?;
                let y_tiled = req
                    .tile_map(&x_dev, &plan_c, |ops, tv| dat2_forward(ops, tv, &cfg_c, false))
                    .await?;
                let u = req.readback(&y_single).await?.to_f32()?;
                let t = req.readback(&y_tiled).await?.to_f32()?;
                Ok((u, t))
            })
        })
        .unwrap();

    let max_diff = untiled
        .iter()
        .zip(tiled.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "req.tile_map (Accum::F64, edge=overlap*scale) diverged from single-tile compute (max_diff={max_diff})"
    );

    // 3. Cooperative per-tile progress + cancellation stops cleanly right after tile 1.
    struct CancelOnTileOneSink {
        cancel: Arc<AtomicBool>,
        events: Vec<(usize, usize)>,
    }
    impl RunProgressSink for CancelOnTileOneSink {
        fn on_progress(&mut self, step: usize, total: usize, _: Option<f64>) {
            self.events.push((step, total));
            if step == 1 {
                self.cancel.store(true, Ordering::Release);
            }
        }
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let mut sink = CancelOnTileOneSink {
        cancel: Arc::clone(&cancel),
        events: Vec::new(),
    };
    let weights = WeightSlots::new();
    let text_enc = NullTextEncoder;
    let staged = StagedInputs::default();
    let step_ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
    let mut cancel_ctx = RunCtx::new(
        Arc::clone(&engine),
        step_ctx,
        &weights,
        &text_enc,
        &staged,
        &mut sink,
        None,
        Arc::clone(&cancel),
    );
    let err = host
        .run_request(&mut cancel_ctx, 1, |req| {
            let cfg_c = cfg.clone();
            let plan_c = plan.clone();
            let x_c = x_vals.clone();
            Box::pin(async move {
                let ht = HostTensor::from_f32(&x_c, vec![1, 3, h, w])?.with_layout(Layout::Nchw);
                let x_dev = req.import(ht).await?;
                let _ = req
                    .tile_map(&x_dev, &plan_c, |ops, tv| dat2_forward(ops, tv, &cfg_c, false))
                    .await?;
                Ok(())
            })
        })
        .expect_err("tile_map must honor cancellation after tile 1");
    assert!(
        matches!(err, ModelError::Cancelled),
        "expected Cancelled, got {err:?}"
    );
    drop(cancel_ctx);
    assert_eq!(sink.events, vec![(1, 4)]);
}

/// Alpha-channel preservation (Owner decision 2026-12-23), pure `#[entrypoint]` wire contract,
/// and `mount_dat2_checkpoint` (BF16/F16->F32 + prefix strip + transposed `rpe_biases` refusal).
#[test]
fn alpha_preservation_entrypoint_contract_and_checkpoint_mount() {
    // 1. Package registration, schema_hash, and strict wire validation (`upscale` alias + fields).
    let pkg = package();
    let reg = pkg.build_registry().unwrap();
    assert_eq!(pkg.spec().id, "_/upscale-models");
    assert_eq!(pkg.spec().family, "upscale-dat2");
    assert_ne!(UPSCALE_IMAGE.schema_hash(), 0);
    assert_eq!(
        UPSCALE_IMAGE.schema_hash(),
        UPSCALE_IMAGE_REGISTRATION.schema_hash()
    );

    let meta = PrepareMeta::default();
    let hints_def = pkg
        .prepare_invocation("upscale_image", json!({ "image": "img0" }), &meta, None)
        .unwrap();
    assert_eq!(hints_def.features["resolution"], json!("2160p"));
    assert!(hints_def.output_meta.has_alpha);
    let hints_alias = pkg
        .prepare_invocation(
            "upscale",
            json!({ "picture": "img0", "resolution": "1080p" }),
            &meta,
            None,
        )
        .unwrap();
    assert_eq!(hints_alias.canonical_entrypoint, "upscale_image");
    assert_eq!(
        hints_alias
            .prepared_state::<UpscaleDat2ResolvedRequest>()
            .unwrap()
            .resolution,
        Resolution::R1080p
    );
    for bad in [
        json!({}),
        json!({ "image": "img0", "resolution": "720p" }),
        json!({ "image": "img0", "rogue_field": 1 }),
    ] {
        assert!(
            pkg.prepare_invocation("upscale_image", bad, &meta, None)
                .is_err()
        );
    }

    // 2. Full `#[entrypoint]` execution on semi-transparent RGBA PNG and opaque RGB PNG.
    let dir = tempfile::tempdir().unwrap();
    let cfg = Dat2Config::tiny_test();
    let (engine, mut host) = build_synthetic_dat2_host(&cfg, 41, None);

    // 2a. Semi-transparent 1920x1080 RGBA PNG preserves alpha cleanly in RGBA WebP output.
    let pass_path = dir.path().join("pass0_semi.png");
    let mut full_semi = [100u8, 150, 200, 72].repeat(1920 * 1080);
    for px in full_semi.chunks_exact_mut(4).skip(1920 * 540) {
        px[3] = 240;
    }
    std::fs::write(
        &pass_path,
        strassen_media::image::encode_png_rgba(&full_semi, 1920, 1080).unwrap(),
    )
    .unwrap();
    let mut staged_semi = StagedInputs::new();
    let mut item_semi = ResolvedStagedMedia::from_path("image", MediaKind::Image, pass_path);
    item_semi.width = Some(1920);
    item_semi.height = Some(1080);
    item_semi.media_type = "image/png".into();
    staged_semi.insert(item_semi);

    let hints_semi = pkg
        .prepare_invocation(
            "upscale_image",
            json!({ "image": "image", "resolution": "1080p" }),
            &meta,
            Some(&staged_semi),
        )
        .unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let (raw_semi, _) = host
        .run_entrypoint(
            &mut ctx,
            &reg,
            "_/upscale-models",
            &hints_semi.canonical_entrypoint,
            Some(UPSCALE_IMAGE.schema_hash()),
            &hints_semi,
            Default::default(),
        )
        .unwrap();
    let img_semi: Image = serde_json::from_value(raw_semi).unwrap();
    assert_eq!((img_semi.width(), img_semi.height()), (1920, 1080));
    assert!(ctx.run_meta().has_alpha);
    assert_eq!(ctx.run_meta().extra_doc_fields["resolution"], json!("1080p"));
    assert_eq!(ctx.run_meta().extra_doc_fields["passes"], json!(0));
    let emitted = ctx.emitted_images();
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].artifact.format, ImageFormat::Webp);
    let hdr = strassen_media::image::decode_webp_lossless_header(&emitted[0].bytes).unwrap();
    assert!(
        hdr.alpha_is_used,
        "semi-transparent input must preserve alpha in RGBA WebP"
    );
    let (dec_rgba, dw, dh) =
        strassen_media::image::decode_webp_lossless_rgba(&emitted[0].bytes).unwrap();
    assert_eq!((dw, dh), (1920, 1080));
    assert_eq!(dec_rgba[3], 72);
    assert_eq!(dec_rgba[(1920 * 1080 - 1) * 4 + 3], 240);

    // 2b. Opaque RGB PNG emits RGBA WebP decoding cleanly with A=255 everywhere.
    let opaque_path = dir.path().join("opaque.png");
    let opaque_rgb = [45u8, 120, 215].repeat(1920 * 1080);
    std::fs::write(
        &opaque_path,
        strassen_media::image::encode_png_rgb(&opaque_rgb, 1920, 1080).unwrap(),
    )
    .unwrap();
    let mut staged_opaque = StagedInputs::new();
    let mut item_op = ResolvedStagedMedia::from_path("image", MediaKind::Image, opaque_path);
    item_op.width = Some(1920);
    item_op.height = Some(1080);
    item_op.media_type = "image/png".into();
    staged_opaque.insert(item_op);
    let hints_op = pkg
        .prepare_invocation(
            "upscale_image",
            json!({ "image": "image", "resolution": "1080p" }),
            &meta,
            Some(&staged_opaque),
        )
        .unwrap();
    let mut harness_op = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx_op = harness_op.ctx().unwrap();
    let _ = host
        .run_entrypoint(
            &mut ctx_op,
            &reg,
            "_/upscale-models",
            &hints_op.canonical_entrypoint,
            Some(UPSCALE_IMAGE.schema_hash()),
            &hints_op,
            Default::default(),
        )
        .unwrap();
    assert!(ctx_op.run_meta().has_alpha);
    let (op_rgba, ow, oh) =
        strassen_media::image::decode_webp_lossless_rgba(&ctx_op.emitted_images()[0].bytes)
            .unwrap();
    assert_eq!((ow, oh), (1920, 1080));
    assert_eq!(&op_rgba[..4], &[45, 120, 215, 255]);

    // 2c. Real DAT2 RGB pass + Lanczos-3 alpha upscale on semi-transparent 16x9 RGBA image.
    let mut semi_rgba = Vec::with_capacity(16 * 9 * 4);
    for _y in 0..9u32 {
        for x in 0..16u32 {
            let a = if x < 8 { 64u8 } else { 240u8 };
            semi_rgba.extend_from_slice(&[110, 160, 210, a]);
        }
    }
    let semi_img = RgbaImage::new(16, 9, semi_rgba).unwrap();
    assert_eq!(picture_size(16, 9, Resolution::R1080p).unwrap(), (1920, 1080));
    assert_eq!(passes(225, 225, (2160, 2160), 4).unwrap(), 2);
    let mut pass_harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut pass_ctx = pass_harness.ctx().unwrap();
    let (rgb_in, alpha_in) = semi_img.split_rgb_alpha();
    let up_rgb = host
        .run_request(&mut pass_ctx, 1, |req| {
            let cfg_c = cfg.clone();
            let rgb_c = rgb_in.clone();
            Box::pin(async move {
                dat2_upscale_pass_rgb8(req, &rgb_c, &cfg_c, TILE, OVERLAP, false).await
            })
        })
        .unwrap();
    assert_eq!((up_rgb.width, up_rgb.height), (32, 18));
    let up_alpha = resize_lanczos3_plane_u8(&alpha_in, 16, 9, 32, 18).unwrap();
    assert!(up_alpha[0] < 90 && up_alpha[31] > 210);

    // 3. `mount_dat2_checkpoint`: BF16->F32 conversion, `"model."` prefix strip, 0 B VRAM, and
    //    loud refusal of transposed `rpe_biases`.
    let make_ckpt = |transposed_rpe: bool| {
        let specs = cfg.weight_specs().unwrap();
        let mut chunk_bytes = Vec::new();
        let align = tensorfs::format::ALIGN as usize;
        let mut tensors = Vec::new();
        for (key, shape, dt) in &specs {
            let rem = chunk_bytes.len() % align;
            if rem != 0 {
                chunk_bytes.resize(chunk_bytes.len() + (align - rem), 0);
            }
            let offset = chunk_bytes.len() as u64;
            let numel: usize = shape.iter().product();
            let (cdt, raw) = if *dt == DType::I64 {
                (tensorfs::format::Dtype::I64, vec![0u8; numel * 8])
            } else {
                let vals = if key.ends_with(".rpe_biases") {
                    let (h_sp, w_sp) = match (key.contains(".attns.0."), transposed_rpe) {
                        (true, false) | (false, true) => cfg.split_size,
                        (true, true) | (false, false) => (cfg.split_size.1, cfg.split_size.0),
                    };
                    build_rpe_biases(h_sp, w_sp)
                } else if key.ends_with(".running_var") || key.ends_with(".temperature") {
                    vec![1.0_f32; numel]
                } else {
                    vec![0.01_f32; numel]
                };
                if key.ends_with(".rpe_biases") {
                    (
                        tensorfs::format::Dtype::F32,
                        encode_f32_slice(&vals, DType::F32).unwrap(),
                    )
                } else {
                    (
                        tensorfs::format::Dtype::BF16,
                        encode_f32_slice(&vals, DType::Bf16).unwrap(),
                    )
                }
            };
            let len = raw.len() as u64;
            chunk_bytes.extend_from_slice(&raw);
            tensors.push(tensorfs::format::Tensor {
                key: format!("model.{key}"),
                dtype: cdt,
                shape: shape.iter().map(|&d| d as u64).collect(),
                body: tensorfs::format::Body::Data(tensorfs::format::Location {
                    chunk: 0,
                    offset,
                    length: len,
                }),
            });
        }
        let rem = chunk_bytes.len() % align;
        if rem != 0 {
            chunk_bytes.resize(chunk_bytes.len() + (align - rem), 0);
        }
        let chunk_ref = tensorfs::format::ObjectRef::of(&chunk_bytes);
        let comp = tensorfs::format::Component {
            name: "model".into(),
            class: tensorfs::format::ClassRef::new("cozy", "0.30.0", "UpscaleNetwork"),
            config: tensorfs::format::Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = tensorfs::format::Header::new(
            vec![chunk_ref],
            None,
            vec![comp],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        let tfs_store = tensorfs::store::Store::shared(dir.path()).unwrap();
        Arc::new(
            tfs_store
                .view(&header.to_cbor().unwrap(), &[chunk_bytes])
                .unwrap(),
        )
    };

    let good_ckpt = make_ckpt(false);
    let comp_ref = good_ckpt.header().component("model").unwrap();
    assert!(looks_like_upscale_dat2_component(comp_ref));
    let (inferred, prefix) = infer_dat2_config_from_component(comp_ref).unwrap();
    assert_eq!(prefix, "model.");
    assert_eq!(inferred.split_size, cfg.split_size);

    let store = CheckpointWeightStore::new().with_strict_slots(true);
    mount_dat2_checkpoint(&store, WeightSlot::DEFAULT, good_ckpt, "model", &prefix, &inferred)
        .expect("valid BF16 DAT2 checkpoint must mount cleanly");
    let resolver: &dyn strassen::WeightResolver = &store;
    assert_eq!(
        resolver
            .resolve(WeightSlot::DEFAULT, "conv_first.weight")
            .unwrap()
            .encoding,
        WeightEncoding::F32
    );

    let bad_ckpt = make_ckpt(true);
    let bad_store = CheckpointWeightStore::new().with_strict_slots(true);
    let err = mount_dat2_checkpoint(
        &bad_store,
        WeightSlot::DEFAULT,
        bad_ckpt,
        "model",
        "model.",
        &inferred,
    )
    .expect_err("transposed rpe_biases must be rejected loudly at mount");
    assert!(
        err.to_string().contains("transposed"),
        "expected transposed refusal, got: {err}"
    );
}

/// (b) CPU-runnable full-graph `bind_cuda_plan(&graph, &plan)` on `ExecTarget::Sm89` and
/// `ExecTarget::Sm120` over both `PixelShuffle`/`OneConv` and `PixelShuffleDirect`/`ThreeConv`.
#[test]
fn full_graph_dat2_bind_cuda_plan_on_sm89_and_sm120() {
    let budget = HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let direct_threeconv = Dat2Config {
        img_size: 8,
        in_chans: 3,
        embed_dim: 32,
        num_feat: 32,
        split_size: (2, 4),
        depth: vec![2],
        num_heads: vec![2],
        expansion_factor: 2.0,
        qkv_bias: false,
        resi_connection: ResiConnection::ThreeConv,
        upsampler: Upsampler::PixelShuffleDirect,
        scale: 3,
        img_range: 1.0,
    };

    for (label, cfg) in [
        ("tiny_pixelshuffle_1conv", Dat2Config::tiny_test()),
        ("direct_3conv_scale3", direct_threeconv),
    ] {
        let store = CheckpointWeightStore::new().with_strict_slots(true);
        populate_synthetic_dat2_weights(&store, WeightSlot::DEFAULT, &cfg, 7).unwrap();
        let in_desc = TensorDesc::new(vec![1, 3, 8, 8], DType::F32, Layout::Nchw);
        let graph = Ops::record(&[("image", in_desc)], &store, |ops, ins| {
            dat2_forward(ops, ins[0], &cfg, false)
        })
        .unwrap_or_else(|e| panic!("{label}: Ops::record failed: {e}"));

        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let ladder = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(4 << 20))
                .unwrap_or_else(|e| panic!("{label} plan failed on {target}: {e}"));
            assert!(!ladder.plans.is_empty());
            for plan in &ladder.plans {
                bind_cuda_plan(&graph, plan).unwrap_or_else(|e| {
                    panic!("{label} bind_cuda_plan failed on {target}: {e}")
                });
            }
        }
    }
}

/// Tiny synthetic CPU sanity check: cold + warm 0 B pinned movement, min-16 replicate padding,
/// and `PixelShuffleDirect` + `ThreeConv` 3x variant.
#[test]
fn tiny_synthetic_cpu_warm_zero_movement_and_direct_3conv() {
    let cfg = Dat2Config::tiny_test();
    let (engine, mut host) = build_synthetic_dat2_host(&cfg, 42, None);

    let img_small = RgbImage::new(
        6,
        10,
        (0..(6 * 10 * 3)).map(|i| ((i * 19) % 256) as u8).collect(),
    )
    .unwrap();
    let (_, ph, pw) = replicate_pad_min16(&[0.0; 3 * 6 * 10], 3, 10, 6).unwrap();
    assert_eq!((ph, pw), (16, 16));

    let mut run_pass = |h: &mut HostAuthorSession| {
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
        let mut ctx = harness.ctx().unwrap();
        let cfg_c = cfg.clone();
        let img_c = img_small.clone();
        h.run_request(&mut ctx, 1, |req| {
            Box::pin(async move {
                dat2_upscale_pass_rgb8(req, &img_c, &cfg_c, TILE, OVERLAP, true).await
            })
        })
        .unwrap()
    };

    let y1 = run_pass(&mut host);
    assert_eq!((y1.width, y1.height), (12, 20));
    let pinned_cold = host.backend_stats().pinned_bytes_uploaded_total;
    assert!(pinned_cold > 0);

    let y2 = run_pass(&mut host);
    assert_eq!(y1, y2, "warm DAT2 pass must be bit-deterministic");
    assert_eq!(
        host.backend_stats().pinned_bytes_uploaded_last_run,
        0,
        "warm second DAT2 pass must upload 0 B pinned weights"
    );
    assert_eq!(host.backend_stats().pinned_bytes_uploaded_total, pinned_cold);

    // PixelShuffleDirect + ThreeConv (3x) sanity.
    let direct_cfg = Dat2Config {
        img_size: 8,
        in_chans: 3,
        embed_dim: 32,
        num_feat: 32,
        split_size: (2, 4),
        depth: vec![2],
        num_heads: vec![2],
        expansion_factor: 2.0,
        qkv_bias: false,
        resi_connection: ResiConnection::ThreeConv,
        upsampler: Upsampler::PixelShuffleDirect,
        scale: 3,
        img_range: 1.0,
    };
    let (eng_d, mut host_d) = build_synthetic_dat2_host(&direct_cfg, 77, None);
    let mut harness_d = LocalRunHarness::new().with_engine(eng_d);
    let mut ctx_d = harness_d.ctx().unwrap();
    let img_d = RgbImage::new(8, 6, vec![128u8; 8 * 6 * 3]).unwrap();
    let out_d = host_d
        .run_request(&mut ctx_d, 1, |req| {
            Box::pin(async move {
                dat2_upscale_pass_rgb8(req, &img_d, &direct_cfg, TILE, OVERLAP, true).await
            })
        })
        .unwrap();
    assert_eq!((out_d.width, out_d.height), (24, 18));
}
