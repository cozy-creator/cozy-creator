use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::author::{
    BiasMode, MemoryWeightResolver, Net, WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    ExecBackend, HardwareBudget, LiveExecBackend, OomStepDownRunner, TensorDesc,
    compile_plan_ladder,
};
use strassen::tensor::DType;
use strassen::{Error, Layout, SmArch};

use crate::config::{
    BiRefNetConfig, DecChannelsInter, DecoderAttention, MulScaleInput, SqueezeBlock,
};
use crate::model::{
    AlphaMatte, BiRefNet, RgbImage, RgbaImage, composite_on_rgb, composite_on_white,
    composite_rgba_cutout, image2patches_split, preprocess_rgb_imagenet, remove_background,
    remove_background_with_fn,
};

fn default_budget() -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 16 * 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}

fn run_single_graph<F>(
    backend: &mut LiveExecBackend,
    resolver: &MemoryWeightResolver,
    input_descs: &[(&str, TensorDesc)],
    input_vals: &[(&[f32], DType)],
    out_dtype: DType,
    forward: F,
) -> Vec<f32>
where
    F: for<'p> FnOnce(&Net<'p>, &[strassen::author::Value<'p>]) -> strassen::author::AuthorResult<strassen::author::Value<'p>>,
{
    let graph = Net::record(input_descs, resolver, forward).expect("record graph");
    let ladder = compile_plan_ladder(&graph, backend.target(), &default_budget())
        .expect("compile plan ladder");
    let mut inputs = BTreeMap::new();
    for (&val_id, &(vals, dt)) in graph.inputs.iter().zip(input_vals.iter()) {
        inputs.insert(val_id, encode_f32_slice(vals, dt).unwrap());
    }
    let (exec_out, _receipt) = OomStepDownRunner::run(&graph, &ladder, backend, &inputs)
        .expect("execute graph");
    assert_eq!(exec_out.allocations_during_run, 0);
    decode_f32_slice(&exec_out.outputs[&graph.outputs[0]], out_dtype).unwrap()
}

#[test]
fn canonical_swin_l_manifest_keys_and_eval_unused_audit() {
    let cfg = BiRefNetConfig::canonical_swin_l();
    cfg.validate().expect("canonical Swin-L config must be valid");
    assert_eq!(cfg.backbone_stage_dims().unwrap(), [192, 384, 768, 1536]);
    assert_eq!(cfg.lateral_channels().unwrap(), [3072, 1536, 768, 384]);
    assert_eq!(cfg.cxt_channels().unwrap(), vec![384, 768, 1536]);
    assert_eq!(cfg.squeeze_in_channels().unwrap(), 5760);

    let manifest = cfg
        .canonical_manifest()
        .expect("build canonical Swin-L BiRefNet manifest");
    assert!(!manifest.weights.is_empty());
    assert!(
        manifest.weights.iter().all(|w| w.group == "birefnet"),
        "all BiRefNet weights must be registered in pinned group \"birefnet\" (never \"ungrouped\")"
    );
    assert!(
        manifest.groups.iter().any(|g| g.name == "birefnet")
            && manifest.groups.iter().all(|g| g.name != "ungrouped"),
        "BiRefNet manifest must bind pinned group \"birefnet\" with zero ungrouped tensors"
    );

    let shapes: BTreeMap<&str, &[usize]> = manifest
        .weights
        .iter()
        .map(|w| (w.key.as_str(), w.shape.as_slice()))
        .collect();
    let dtypes: BTreeMap<&str, DType> = manifest
        .weights
        .iter()
        .map(|w| (w.key.as_str(), w.dtype))
        .collect();

    // Verify BF16 weights on Conv2d/Linear/LayerNorm and FP32 on BatchNorm/RPB.
    assert_eq!(dtypes.get("bb.patch_embed.proj.weight"), Some(&DType::Bf16));
    assert_eq!(dtypes.get("bb.patch_embed.norm.weight"), Some(&DType::Bf16));
    assert_eq!(dtypes.get("bb.layers.0.blocks.0.attn.qkv.weight"), Some(&DType::Bf16));
    assert_eq!(
        dtypes.get("bb.layers.0.blocks.0.attn.relative_position_bias_table"),
        Some(&DType::F32)
    );
    assert_eq!(
        dtypes.get("squeeze_module.0.dec_att.aspp_deforms.1.atrous_conv.regular_conv.weight"),
        Some(&DType::Bf16)
    );
    assert_eq!(dtypes.get("squeeze_module.0.bn_in.running_var"), Some(&DType::F32));
    assert_eq!(dtypes.get("decoder.conv_out1.0.weight"), Some(&DType::Bf16));

    // Backbone (Swin-L: depths=[2, 2, 18, 2], heads=[6, 12, 24, 48], window=12)
    assert_eq!(shapes.get("bb.patch_embed.proj.weight"), Some(&[192, 3, 4, 4].as_slice()));
    assert_eq!(shapes.get("bb.patch_embed.norm.weight"), Some(&[192].as_slice()));
    assert_eq!(
        shapes.get("bb.layers.0.blocks.0.attn.relative_position_bias_table"),
        Some(&[529, 6].as_slice())
    );
    assert_eq!(
        shapes.get("bb.layers.0.downsample.reduction.weight"),
        Some(&[384, 768].as_slice())
    );
    assert!(!shapes.contains_key("bb.layers.0.downsample.reduction.bias"));
    assert_eq!(
        shapes.get("bb.layers.2.blocks.17.mlp.fc1.weight"),
        Some(&[3072, 768].as_slice())
    );
    assert_eq!(
        shapes.get("bb.layers.3.blocks.1.attn.qkv.weight"),
        Some(&[4608, 1536].as_slice())
    );
    assert!(!shapes.contains_key("bb.layers.3.downsample.reduction.weight"));
    assert_eq!(shapes.get("bb.norm0.weight"), Some(&[192].as_slice()));
    assert_eq!(shapes.get("bb.norm3.weight"), Some(&[1536].as_slice()));

    // Squeeze module (BasicDecBlk(5760 -> 3072) with ASPPDeformable(64, mid=256, k=[1,3,7]))
    assert_eq!(
        shapes.get("squeeze_module.0.conv_in.weight"),
        Some(&[64, 5760, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.bn_in.running_var"),
        Some(&[64].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.aspp1.atrous_conv.regular_conv.weight"),
        Some(&[256, 64, 1, 1].as_slice())
    );
    assert!(!shapes.contains_key("squeeze_module.0.dec_att.aspp1.atrous_conv.regular_conv.bias"));
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.aspp_deforms.0.atrous_conv.offset_conv.weight"),
        Some(&[2, 64, 1, 1].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.aspp_deforms.1.atrous_conv.offset_conv.weight"),
        Some(&[18, 64, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.aspp_deforms.2.atrous_conv.offset_conv.weight"),
        Some(&[98, 64, 7, 7].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.aspp_deforms.2.atrous_conv.modulator_conv.weight"),
        Some(&[49, 64, 7, 7].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.global_avg_pool.1.weight"),
        Some(&[256, 64, 1, 1].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.dec_att.conv1.weight"),
        Some(&[64, 1280, 1, 1].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.conv_out.weight"),
        Some(&[3072, 64, 3, 3].as_slice())
    );

    // Decoder SimpleConvs (ipt_blk5..1)
    assert_eq!(shapes.get("decoder.ipt_blk5.conv1.weight"), Some(&[64, 3072, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk5.conv_out.weight"), Some(&[384, 64, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk4.conv1.weight"), Some(&[64, 768, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk4.conv_out.weight"), Some(&[384, 64, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk3.conv1.weight"), Some(&[64, 192, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk3.conv_out.weight"), Some(&[192, 64, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk2.conv1.weight"), Some(&[64, 48, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk2.conv_out.weight"), Some(&[96, 64, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk1.conv1.weight"), Some(&[64, 3, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.ipt_blk1.conv_out.weight"), Some(&[48, 64, 3, 3].as_slice()));

    // Decoder blocks, laterals, gdt attention gates, and final conv_out1
    assert_eq!(
        shapes.get("decoder.decoder_block4.conv_in.weight"),
        Some(&[64, 3456, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.decoder_block3.conv_in.weight"),
        Some(&[64, 1920, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.decoder_block2.conv_in.weight"),
        Some(&[64, 960, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.decoder_block1.conv_in.weight"),
        Some(&[64, 480, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.lateral_block4.conv.weight"),
        Some(&[1536, 1536, 1, 1].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.lateral_block3.conv.weight"),
        Some(&[768, 768, 1, 1].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.lateral_block2.conv.weight"),
        Some(&[384, 384, 1, 1].as_slice())
    );
    assert_eq!(shapes.get("decoder.gdt_convs_4.0.weight"), Some(&[16, 1536, 3, 3].as_slice()));
    assert_eq!(shapes.get("decoder.gdt_convs_attn_4.0.weight"), Some(&[1, 16, 1, 1].as_slice()));
    assert_eq!(shapes.get("decoder.conv_out1.0.weight"), Some(&[1, 240, 1, 1].as_slice()));
    assert_eq!(shapes.get("decoder.conv_out1.0.bias"), Some(&[1].as_slice()));

    // Eval-unused training heads MUST NOT be required in the eval manifest.
    let unused = cfg.eval_unused_training_keys();
    assert_eq!(unused.len(), 12);
    for k in &unused {
        assert!(!shapes.contains_key(k.as_str()));
        assert!(BiRefNetConfig::is_eval_unused_key(k));
    }

    // Simulated full checkpoint audits cleanly; unexpected key fails loudly.
    let mut ckpt_keys: Vec<String> = manifest
        .weights
        .iter()
        .map(|w| format!("model.{}", w.key))
        .collect();
    for k in &unused {
        ckpt_keys.push(format!("model.{k}"));
    }
    ckpt_keys.push("model.bb.layers.0.blocks.0.attn.relative_position_index".to_owned());
    ckpt_keys.push("model.squeeze_module.0.bn_in.num_batches_tracked".to_owned());

    let audit = cfg
        .audit_checkpoint_keys(ckpt_keys.iter().map(String::as_str))
        .expect("audit clean checkpoint");
    assert!(audit.is_clean(), "expected clean audit, got {audit:?}");
    assert_eq!(audit.matched_required, manifest.weights.len());
    assert_eq!(audit.skipped_eval_unused.len(), unused.len() + 2);

    ckpt_keys.push("model.bogus_unknown.weight".to_owned());
    let dirty = cfg
        .audit_checkpoint_keys(ckpt_keys.iter().map(String::as_str))
        .expect("audit dirty checkpoint");
    assert!(!dirty.is_clean());
    assert_eq!(dirty.unexpected_keys, vec!["bogus_unknown.weight".to_owned()]);
}

#[test]
fn deform_conv2d_zero_offset_matches_standard_conv2d_and_modulation() {
    let engine = Engine::cpu(SmArch::Sm90);
    for &(k, pad) in &[(1usize, 0usize), (3, 1), (7, 3)] {
        let (b, c_in, c_out, h, w) = (1usize, 3usize, 4usize, 9usize, 8usize);
        let input_vals: Vec<f32> = (0..(b * c_in * h * w))
            .map(|i| ((i as f32 * 0.37).sin()) * 0.75)
            .collect();
        let weight_vals: Vec<f32> = (0..(c_out * c_in * k * k))
            .map(|i| ((i as f32 * 0.19).cos()) * 0.4)
            .collect();
        let bias_vals: Vec<f32> = (0..c_out).map(|i| (i as f32 - 1.5) * 0.2).collect();

        let mut resolver = MemoryWeightResolver::new();
        resolver
            .insert_f32(WeightSlot::DEFAULT, "conv.weight", vec![c_out, c_in, k, k])
            .unwrap();
        resolver
            .insert_f32(WeightSlot::DEFAULT, "conv.bias", vec![c_out])
            .unwrap();
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.insert_weight_f32(WeightSlot::DEFAULT, "conv.weight", &weight_vals);
        backend.insert_weight_f32(WeightSlot::DEFAULT, "conv.bias", &bias_vals);

        let x_desc = TensorDesc::new(vec![b, c_in, h, w], DType::F32, Layout::Nchw);
        let ref_vals = run_single_graph(
            &mut backend,
            &resolver,
            &[("x", x_desc.clone())],
            &[(&input_vals, DType::F32)],
            DType::F32,
            |net, ins| {
                net.conv2d_grouped(
                    "conv",
                    ins[0],
                    c_out,
                    [k, k],
                    [1, 1],
                    [pad, pad],
                    1,
                    BiasMode::Required,
                )
            },
        );

        let zero_off = vec![0.0f32; b * 2 * k * k * h * w];
        let unit_mask = vec![1.0f32; b * k * k * h * w];
        let off_desc = TensorDesc::new(vec![b, 2 * k * k, h, w], DType::F32, Layout::Nchw);
        let mask_desc = TensorDesc::new(vec![b, k * k, h, w], DType::F32, Layout::Nchw);

        // Zero offsets + unit mask matches standard Conv2d to < 1e-5.
        let dcn_vals = run_single_graph(
            &mut backend,
            &resolver,
            &[
                ("x", x_desc.clone()),
                ("off", off_desc.clone()),
                ("mask", mask_desc.clone()),
            ],
            &[
                (&input_vals, DType::F32),
                (&zero_off, DType::F32),
                (&unit_mask, DType::F32),
            ],
            DType::F32,
            |net, ins| {
                net.deform_conv2d(
                    "conv",
                    ins[0],
                    ins[1],
                    Some(ins[2]),
                    c_out,
                    [k, k],
                    [1, 1],
                    [pad, pad],
                    [1, 1],
                    1,
                    BiasMode::Required,
                )
            },
        );
        for (idx, (&a, &bv)) in dcn_vals.iter().zip(ref_vals.iter()).enumerate() {
            assert!(
                (a - bv).abs() < 1e-5,
                "k={k} mismatch at {idx}: dcn={a} vs conv={bv}"
            );
        }

        // Half mask (0.5) without bias equals 0.5 * (conv_out - bias).
        let half_mask = vec![0.5f32; b * k * k * h * w];
        let dcn_half = run_single_graph(
            &mut backend,
            &resolver,
            &[("x", x_desc), ("off", off_desc), ("mask", mask_desc)],
            &[
                (&input_vals, DType::F32),
                (&zero_off, DType::F32),
                (&half_mask, DType::F32),
            ],
            DType::F32,
            |net, ins| {
                net.deform_conv2d(
                    "conv",
                    ins[0],
                    ins[1],
                    Some(ins[2]),
                    c_out,
                    [k, k],
                    [1, 1],
                    [pad, pad],
                    [1, 1],
                    1,
                    BiasMode::None,
                )
            },
        );
        for (oc, &bias_oc) in bias_vals.iter().enumerate() {
            for pos in 0..(h * w) {
                let idx = oc * h * w + pos;
                let expected = 0.5 * (ref_vals[idx] - bias_oc);
                assert!(
                    (dcn_half[idx] - expected).abs() < 1e-5,
                    "k={k} half-mask mismatch at {idx}: got {}, expected {expected}",
                    dcn_half[idx]
                );
            }
        }
    }
}

#[test]
fn deform_conv2d_fractional_offset_bilinear_oob_and_grouped_dilated_exact() {
    let engine = Engine::cpu(SmArch::Sm90);
    let input = [1.0f32, 2.0, 3.0, 4.0];
    let weight = [1.0f32];
    let bias = [0.1f32];
    let offset = [0.25f32, -0.5, -2.0, 0.5, 0.75, -0.5, 0.0, 0.5];
    let mask = [2.0f32, 0.5, 1.0, 1.5];

    let mut resolver = MemoryWeightResolver::new();
    resolver
        .insert_f32(WeightSlot::DEFAULT, "d.weight", vec![1, 1, 1, 1])
        .unwrap();
    resolver
        .insert_f32(WeightSlot::DEFAULT, "d.bias", vec![1])
        .unwrap();
    let mut backend = LiveExecBackend::new(Arc::clone(&engine));
    backend.insert_weight_f32(WeightSlot::DEFAULT, "d.weight", &weight);
    backend.insert_weight_f32(WeightSlot::DEFAULT, "d.bias", &bias);

    let out = run_single_graph(
        &mut backend,
        &resolver,
        &[
            ("x", TensorDesc::new(vec![1, 1, 2, 2], DType::F32, Layout::Nchw)),
            ("off", TensorDesc::new(vec![1, 2, 2, 2], DType::F32, Layout::Nchw)),
            ("mask", TensorDesc::new(vec![1, 1, 2, 2], DType::F32, Layout::Nchw)),
        ],
        &[
            (&input, DType::F32),
            (&offset, DType::F32),
            (&mask, DType::F32),
        ],
        DType::F32,
        |net, ins| {
            net.deform_conv2d(
                "d",
                ins[0],
                ins[1],
                Some(ins[2]),
                1,
                [1, 1],
                [1, 1],
                [0, 0],
                [1, 1],
                1,
                BiasMode::Required,
            )
        },
    );
    let expected = [
        2.25 * 2.0 + 0.1,
        0.75 * 0.5 + 0.1,
        0.0 * 1.0 + 0.1,
        1.0 * 1.5 + 0.1,
    ];
    for (i, (&got, &exp)) in out.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-6,
            "fractional offset pixel {i}: got {got}, expected {exp}"
        );
    }

    // Grouped dilated deform_conv2d (groups=2, dilation=[2, 2]) exact match against direct sum.
    let x_vals: Vec<f32> = (0..(4 * 6 * 6)).map(|i| (i as f32) * 0.05 - 1.0).collect();
    let w_vals: Vec<f32> = (0..(4 * 2 * 3 * 3)).map(|i| ((i as f32) * 0.3).sin()).collect();
    let zero_off = vec![0.0f32; 2 * 9 * 6 * 6];
    let mut res_g = MemoryWeightResolver::new();
    res_g
        .insert_f32(WeightSlot::DEFAULT, "g.weight", vec![4, 2, 3, 3])
        .unwrap();
    let mut bk_g = LiveExecBackend::new(engine);
    bk_g.insert_weight_f32(WeightSlot::DEFAULT, "g.weight", &w_vals);
    let dcn_y = run_single_graph(
        &mut bk_g,
        &res_g,
        &[
            ("x", TensorDesc::new(vec![1, 4, 6, 6], DType::F32, Layout::Nchw)),
            ("off", TensorDesc::new(vec![1, 18, 6, 6], DType::F32, Layout::Nchw)),
        ],
        &[(&x_vals, DType::F32), (&zero_off, DType::F32)],
        DType::F32,
        |net, ins| {
            net.deform_conv2d(
                "g",
                ins[0],
                ins[1],
                None,
                4,
                [3, 3],
                [1, 1],
                [2, 2],
                [2, 2],
                2,
                BiasMode::None,
            )
        },
    );
    // Independent direct reference for groups=2, dilation=(2,2), pad=(2,2).
    for oc in 0..4usize {
        let g = oc / 2;
        for oy in 0..6isize {
            for ox in 0..6isize {
                let mut acc = 0.0f64;
                for ci_l in 0..2usize {
                    let ci = g * 2 + ci_l;
                    for ky in 0..3isize {
                        let iy = oy - 2 + ky * 2;
                        if !(0..6).contains(&iy) {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ix = ox - 2 + kx * 2;
                            if !(0..6).contains(&ix) {
                                continue;
                            }
                            let xv = f64::from(x_vals[(ci * 6 + iy as usize) * 6 + ix as usize]);
                            let wv = f64::from(
                                w_vals[((oc * 2 + ci_l) * 3 + ky as usize) * 3 + kx as usize],
                            );
                            acc += xv * wv;
                        }
                    }
                }
                let got = dcn_y[(oc * 6 + oy as usize) * 6 + ox as usize];
                assert!(
                    (got - acc as f32).abs() < 1e-5,
                    "grouped dilated mismatch at ({oc},{oy},{ox}): got {got}, exp {}",
                    acc as f32
                );
            }
        }
    }
}

#[test]
fn image2patches_split_matches_einops_ordering() {
    let engine = Engine::cpu(SmArch::Sm90);
    let mut backend = LiveExecBackend::new(engine);
    let resolver = MemoryWeightResolver::new();
    let vals: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let got = run_single_graph(
        &mut backend,
        &resolver,
        &[("img", TensorDesc::new(vec![1, 1, 4, 4], DType::F32, Layout::Nchw))],
        &[(&vals, DType::F32)],
        DType::F32,
        |net, ins| image2patches_split(net, ins[0], 2, 2),
    );
    assert_eq!(
        got,
        vec![
            0.0, 1.0, 4.0, 5.0, // c=0 (gh=0, gw=0)
            2.0, 3.0, 6.0, 7.0, // c=1 (gh=0, gw=1)
            8.0, 9.0, 12.0, 13.0, // c=2 (gh=1, gw=0)
            10.0, 11.0, 14.0, 15.0, // c=3 (gh=1, gw=1)
        ]
    );
}

#[test]
fn tiny_synthetic_birefnet_end_to_end_warm_cache_zero_movement_and_oom_step_down() {
    let cfg = BiRefNetConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm90);
    let mut model = BiRefNet::synthetic(Arc::clone(&engine), cfg.clone(), 42)
        .expect("build tiny synthetic author BiRefNet");

    // Non-square 24x18 RGB8 test image
    let (width, height) = (24usize, 18usize);
    let mut rgb_bytes = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            rgb_bytes.push(((x * 11 + y * 5) % 256) as u8);
            rgb_bytes.push(((x * 3 + y * 13) % 256) as u8);
            rgb_bytes.push(((x * 7 + y * 7) % 256) as u8);
        }
    }
    let img = RgbImage::new(width, height, rgb_bytes).unwrap();

    let out1 = remove_background(&mut model, &img, None).expect("remove_background run 1");
    let pinned_after_cold = model.backend().stats().pinned_bytes_uploaded_total;
    assert!(pinned_after_cold > 0);
    assert_eq!(model.host().cached_plan_count(), 1);

    let out2 = model
        .remove_background(&img, None)
        .expect("remove_background run 2");

    assert_eq!(out1, out2);
    assert_eq!(
        model.backend().stats().pinned_bytes_uploaded_last_run,
        0,
        "warm second BiRefNet run must move 0 B for pinned weights"
    );
    assert_eq!(
        model.backend().stats().pinned_bytes_uploaded_total,
        pinned_after_cold
    );
    assert_eq!(out1.alpha.width, width);
    assert_eq!(out1.alpha.height, height);
    for (i, &p) in out1.alpha.alpha_f32.iter().enumerate() {
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "invalid alpha[{i}]={p}");
        let a = out1.alpha.alpha_u8[i];
        assert_eq!(out1.rgba_cutout.data[4 * i], img.data[3 * i]);
        assert_eq!(out1.rgba_cutout.data[4 * i + 1], img.data[3 * i + 1]);
        assert_eq!(out1.rgba_cutout.data[4 * i + 2], img.data[3 * i + 2]);
        assert_eq!(out1.rgba_cutout.data[4 * i + 3], a);
        for c in 0..3 {
            let fg = u32::from(img.data[3 * i + c]);
            let au = u32::from(a);
            let exp_white = ((fg * au + 255 * (255 - au) + 127) / 255) as u8;
            assert_eq!(out1.white_composite.data[3 * i + c], exp_white);
        }
    }

    // Verify warm Request::compute cache hit + 0 allocations during run + OOM step-down parity!
    let nchw = preprocess_rgb_imagenet(&img, cfg.input_size, cfg.imagenet_mean, cfg.imagenet_std)
        .unwrap();
    let (alpha_warm, warm_outcome) = model
        .forward_alpha_nchw(&nchw, cfg.input_size, cfg.input_size, None)
        .unwrap();
    assert!(warm_outcome.cache_hit);
    assert_eq!(warm_outcome.exec.allocations_during_run, 0);

    // Tight VRAM cap forces lower residency tier (PartialResidentPin/DoubleBuffered/SingleSlot)
    // and must match FullResident output identically!
    let (alpha_tight, tight_outcome) = model
        .forward_alpha_nchw(&nchw, cfg.input_size, cfg.input_size, Some(10 * 1024 * 1024))
        .expect("tight 10 MiB cap must succeed via streamed residency tier");
    assert_eq!(tight_outcome.exec.allocations_during_run, 0);
    assert_eq!(
        alpha_warm, alpha_tight,
        "streamed residency tier must match FullResident bit-for-bit"
    );
}

#[test]
fn alternate_config_variants_adap_add_aspp_squeeze_run_cleanly() {
    let mut cfg = BiRefNetConfig::tiny_test();
    cfg.dec_channels_inter = DecChannelsInter::Adap;
    cfg.mul_scl_ipt = MulScaleInput::Add;
    cfg.squeeze_block = SqueezeBlock::AsppDeformable(1);
    cfg.dec_att = DecoderAttention::None;
    cfg.dec_ipt = false;
    cfg.out_ref = false;
    cfg.ms_supervision = false;
    cfg.cxt_num = 1;
    cfg.validate().expect("alternate config valid");

    let engine = Engine::cpu(SmArch::Sm90);
    let mut model = BiRefNet::synthetic(engine, cfg, 7).expect("build alternate BiRefNet");
    let x = vec![0.25f32; 3 * 32 * 32];
    let (vals, outcome) = model
        .forward_alpha_nchw(&x, 32, 32, None)
        .expect("alternate forward_alpha");
    assert_eq!(vals.len(), 32 * 32);
    assert_eq!(outcome.exec.allocations_during_run, 0);
    assert!(vals.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
}

#[test]
fn compositing_helpers_exact_extremes() {
    let img = RgbImage::new(2, 1, vec![10, 20, 30, 100, 150, 200]).unwrap();
    let alpha = AlphaMatte::from_f32(2, 1, vec![0.0, 1.0]).unwrap();
    assert_eq!(alpha.alpha_u8, vec![0, 255]);

    let cutout = composite_rgba_cutout(&img, &alpha).unwrap();
    assert_eq!(cutout.data, vec![10, 20, 30, 0, 100, 150, 200, 255]);

    let white = composite_on_white(&img, &alpha).unwrap();
    assert_eq!(white.data, vec![255, 255, 255, 100, 150, 200]);

    let green = composite_on_rgb(&img, &alpha, [0, 255, 0]).unwrap();
    assert_eq!(green.data, vec![0, 255, 0, 100, 150, 200]);
}

#[test]
fn negative_config_and_shape_validation_returns_config_errors() {
    let assert_cfg_err = |res: strassen::Result<()>, label: &str| {
        assert!(
            matches!(res, Err(Error::Config(_))),
            "{label}: expected Err(Error::Config), got {res:?}"
        );
    };

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.in_channels = 0;
    assert_cfg_err(c.validate(), "in_channels=0");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.embed_dim = 0;
    assert_cfg_err(c.validate(), "embed_dim=0");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.window_size = 1;
    assert_cfg_err(c.validate(), "window_size=1");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.depths[2] = 0;
    assert_cfg_err(c.validate(), "depths[2]=0");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.num_heads[0] = 5;
    assert_cfg_err(c.validate(), "num_heads indivisible");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.cxt_num = 4;
    assert_cfg_err(c.validate(), "cxt_num=4");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.input_size = 30;
    assert_cfg_err(c.validate(), "input_size not multiple of 32");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.input_size = 0;
    assert_cfg_err(c.validate(), "input_size=0");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.aspp_parallel_block_sizes = vec![1, 4, 7];
    assert_cfg_err(c.validate(), "even ASPP kernel");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.ms_supervision = false;
    c.out_ref = true;
    assert_cfg_err(c.validate(), "out_ref without ms_supervision");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.imagenet_std = [0.229, 0.0, 0.225];
    assert_cfg_err(c.validate(), "zero std");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.imagenet_mean = [f32::NAN, 0.0, 0.0];
    assert_cfg_err(c.validate(), "NaN mean");

    let mut c = BiRefNetConfig::canonical_swin_l();
    c.mlp_ratio = f64::MAX;
    assert_cfg_err(c.validate(), "mlp_ratio overflow to inf");

    let mut c = BiRefNetConfig::tiny_test();
    c.in_channels = 4;
    let valid_img_2x2 = RgbImage::new(2, 2, vec![128; 12]).unwrap();
    assert!(matches!(
        remove_background_with_fn(&valid_img_2x2, &c, |_, s| Ok(vec![0.5; s * s])),
        Err(Error::Config(_))
    ));

    let bad_rgb = RgbImage(strassen_media::RgbImage {
        width: 4,
        height: 4,
        data: vec![0; 3],
    });
    let good_alpha = AlphaMatte::from_f32(4, 4, vec![0.5; 16]).unwrap();
    assert!(matches!(
        composite_rgba_cutout(&bad_rgb, &good_alpha),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        composite_on_rgb(&bad_rgb, &good_alpha, [0, 0, 0]),
        Err(Error::Config(_))
    ));
    let good_rgb = RgbImage::new(4, 4, vec![10; 48]).unwrap();
    let bad_alpha = AlphaMatte(strassen_media::AlphaMatte {
        width: 4,
        height: 4,
        alpha_f32: vec![0.5; 2],
        alpha_u8: vec![128; 2],
    });
    assert!(matches!(
        composite_rgba_cutout(&good_rgb, &bad_alpha),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        composite_on_rgb(&good_rgb, &bad_alpha, [255, 255, 255]),
        Err(Error::Config(_))
    ));

    assert!(matches!(RgbImage::new(0, 4, vec![]), Err(Error::Config(_))));
    assert!(matches!(RgbImage::new(2, 2, vec![0; 5]), Err(Error::Config(_))));
    assert!(matches!(RgbaImage::new(2, 2, vec![0; 15]), Err(Error::Config(_))));
    assert!(matches!(AlphaMatte::from_f32(2, 2, vec![0.5; 3]), Err(Error::Config(_))));
    let valid_img = RgbImage::new(2, 2, vec![128; 12]).unwrap();
    assert!(matches!(
        preprocess_rgb_imagenet(&valid_img, 0, [0.0; 3], [1.0; 3]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        preprocess_rgb_imagenet(&valid_img, 4, [0.0; 3], [1.0, -1.0, 1.0]),
        Err(Error::Config(_))
    ));
}

#[test]
fn pad_2d_and_shifted_window_attention_ops_execute_cleanly() {
    let engine = Engine::cpu(SmArch::Sm89);
    let mut backend = LiveExecBackend::new(engine);
    let resolver = MemoryWeightResolver::new();

    // Odd 5x7 input padded to 8x8 via Pad2d produces exact zero padding on bottom/right.
    let img_vals: Vec<f32> = (0..(3 * 5 * 7)).map(|i| ((i as f32) * 0.07).cos()).collect();
    let padded = run_single_graph(
        &mut backend,
        &resolver,
        &[("x", TensorDesc::new(vec![1, 3, 5, 7], DType::Bf16, Layout::Nchw))],
        &[(&img_vals, DType::Bf16)],
        DType::Bf16,
        |net, ins| net.pad_2d(ins[0], 3, 1),
    );
    assert_eq!(padded.len(), 3 * 8 * 8);
    assert_eq!(padded[7], 0.0); // right pad col
    assert_eq!(padded[5 * 8], 0.0); // bottom pad row

    // WindowAttention shift_size=0 vs shift_size=1 produces finite, distinct outputs.
    let qkv: Vec<f32> = (0..(4 * 4 * 24))
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();
    let rpb: Vec<f32> = (0..(9 * 2)).map(|i| (i as f32) * 0.03 - 0.1).collect();
    let qkv_desc = TensorDesc::contiguous(vec![4, 4, 24], DType::Bf16);
    let rpb_desc = TensorDesc::contiguous(vec![9, 2], DType::F32);
    let out_unshifted = run_single_graph(
        &mut backend,
        &resolver,
        &[("qkv", qkv_desc.clone()), ("rpb", rpb_desc.clone())],
        &[(&qkv, DType::Bf16), (&rpb, DType::F32)],
        DType::Bf16,
        |net, ins| net.window_attention(ins[0], Some(ins[1]), 2, 2, 2, 4, 4, 0, 0, 0.5),
    );
    let out_shifted = run_single_graph(
        &mut backend,
        &resolver,
        &[("qkv", qkv_desc), ("rpb", rpb_desc)],
        &[(&qkv, DType::Bf16), (&rpb, DType::F32)],
        DType::Bf16,
        |net, ins| net.window_attention(ins[0], Some(ins[1]), 2, 2, 2, 4, 4, 1, 1, 0.5),
    );
    assert_eq!(out_unshifted.len(), 4 * 4 * 8);
    assert!(out_unshifted.iter().all(|v| v.is_finite()));
    assert!(out_shifted.iter().all(|v| v.is_finite()));
    assert_ne!(out_unshifted, out_shifted);
}

/// #5306/#5318: every node of the real BiRefNet graph binds to a checked CUDA kernel on
/// sm_120. Planning and binding need no GPU; bind used to refuse the 16 vision ops here.
#[test]
fn birefnet_graph_binds_to_checked_cuda_kernels() {
    use strassen::exec::{ExecTarget, bind_cuda_plan, compile_plan_ladder_prepared};

    use crate::model::birefnet_alpha_forward;

    let cfg = BiRefNetConfig::tiny_test();
    let model = BiRefNet::synthetic(Engine::cpu(SmArch::Sm120), cfg.clone(), 7).unwrap();
    let image = TensorDesc::new(vec![1, 3, 32, 32], DType::Bf16, Layout::Nchw);
    let graph = Net::record(&[("image", image)], model.resolver(), |net, x| {
        birefnet_alpha_forward(net, x[0], &cfg, false)
    })
    .unwrap();
    // Workspace sizes come from a GPU query at preparation; any size exercises binding.
    let ladder =
        compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &default_budget(), |_, _| {
            Ok(1 << 20)
        })
        .expect("BiRefNet plans on sm_120");
    for plan in &ladder.plans {
        bind_cuda_plan(&graph, plan).expect("every BiRefNet node binds to a checked CUDA kernel");
    }
}
