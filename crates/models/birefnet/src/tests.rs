use std::collections::BTreeMap;

use strassen::kernels::{QuantLane, SmArch};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::nn::{self, Conv2dConfig};
use strassen::v1::tensor::DType;
use strassen::v1::weights::WeightLoader;
use strassen::Error;
use strassen_components::fixture::f32_to_bf16_bytes as f32_to_bf16_le_bytes;

use crate::config::{
    BiRefNetConfig, DecChannelsInter, DecoderAttention, MulScaleInput, SqueezeBlock,
};
use crate::decoder::image2patches_split;
use crate::deform_conv::{DeformConv2dConfig, DeformableConv2d, deform_conv2d, deform_conv2d_host};
use crate::model::{
    AlphaMatte, BiRefNet, RgbImage, RgbaImage, composite_on_rgb, composite_on_white,
    composite_rgba_cutout, preprocess_rgb_imagenet, remove_background, remove_background_with_fn,
};
use crate::swin::{BasicLayer, PatchEmbed, PatchMerging, SwinTransformerBlock, WindowAttention};

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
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

    // Verify CUDA-compatible BF16 weights on Conv2d/Linear/LayerNorm and FP32 on BatchNorm/RPB.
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
    assert!(
        !shapes.contains_key("squeeze_module.0.dec_att.aspp1.atrous_conv.regular_conv.bias")
    );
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
        assert!(
            !shapes.contains_key(k.as_str()),
            "training-only key {k} must not be required in eval manifest"
        );
        assert!(BiRefNetConfig::is_eval_unused_key(k));
    }

    // Simulated full checkpoint (with "model." prefix + training heads + PyTorch buffers) audits cleanly.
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

    // Unexpected extra key is reported loudly.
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
    let ctx = StepCtx::with_engine(engine.clone(), 8 * 1024 * 1024).expect("ctx");

    for &(k, pad) in &[(1usize, 0usize), (3, 1), (7, 3)] {
        let b = 1usize;
        let c_in = 3usize;
        let c_out = 4usize;
        let h = 9usize;
        let w = 8usize;

        let input_vals: Vec<f32> = (0..(b * c_in * h * w))
            .map(|i| ((i as f32 * 0.37).sin()) * 0.75)
            .collect();
        let weight_vals: Vec<f32> = (0..(c_out * c_in * k * k))
            .map(|i| ((i as f32 * 0.19).cos()) * 0.4)
            .collect();
        let bias_vals: Vec<f32> = (0..c_out).map(|i| (i as f32 - 1.5) * 0.2).collect();

        // Standard strassen::v1::nn::Conv2d reference via WeightLoader::from_host_bytes_map.
        let mut map = BTreeMap::new();
        map.insert("conv.weight".to_owned(), f32_to_le_bytes(&weight_vals));
        map.insert("conv.bias".to_owned(), f32_to_le_bytes(&bias_vals));
        let wl = WeightLoader::from_host_bytes_map_on_engine(engine.clone(), map, 1);
        let conv_w = wl
            .pp("conv")
            .tensor_dtype("weight", [c_out, c_in, k, k], DType::F32)
            .unwrap();
        let conv_b = wl
            .pp("conv")
            .tensor_dtype("bias", [c_out], DType::F32)
            .unwrap();
        let std_conv = nn::Conv2d {
            weight: conv_w.clone(),
            bias: Some(conv_b.clone()),
            config: Conv2dConfig::new(c_in, c_out, (k, k))
                .with_padding((pad, pad))
                .with_bias(true),
            lora_target: "conv".to_owned(),
        };

        let x_t = ctx.from_host_f32(&input_vals, [b, c_in, h, w]).unwrap();
        let ref_t = std_conv.forward(&ctx, &x_t).unwrap();
        let ref_vals = ctx.to_host_f32(&ref_t).unwrap();

        // Zero offsets + unit mask (1.0) must match standard Conv2d to < 1e-5.
        let zero_off = vec![0.0f32; b * 2 * k * k * h * w];
        let unit_mask = vec![1.0f32; b * k * k * h * w];
        let off_t = ctx.from_host_f32(&zero_off, [b, 2 * k * k, h, w]).unwrap();
        let mask_t = ctx.from_host_f32(&unit_mask, [b, k * k, h, w]).unwrap();

        let dcn_t = deform_conv2d(
            &ctx,
            &x_t,
            &off_t,
            conv_w.as_tensor(),
            Some(conv_b.as_tensor()),
            Some(&mask_t),
            DeformConv2dConfig::default().with_padding((pad, pad)),
        )
        .unwrap();
        let dcn_vals = ctx.to_host_f32(&dcn_t).unwrap();
        assert_eq!(dcn_vals.len(), ref_vals.len());
        for (idx, (&a, &b_v)) in dcn_vals.iter().zip(ref_vals.iter()).enumerate() {
            assert!(
                (a - b_v).abs() < 1e-5,
                "k={k} mismatch at {idx}: dcn={a} vs conv={b_v}"
            );
        }

        // Half mask (0.5) without bias must equal 0.5 * (conv_out - bias).
        let half_mask = vec![0.5f32; b * k * k * h * w];
        let half_mask_t = ctx.from_host_f32(&half_mask, [b, k * k, h, w]).unwrap();
        let dcn_half_t = deform_conv2d(
            &ctx,
            &x_t,
            &off_t,
            conv_w.as_tensor(),
            None,
            Some(&half_mask_t),
            DeformConv2dConfig::default().with_padding((pad, pad)),
        )
        .unwrap();
        let dcn_half = ctx.to_host_f32(&dcn_half_t).unwrap();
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

        // DeformableConv2d module (BF16 weights + BF16 activations, CUDA-compatible) with
        // zero-initialized offset_conv and modulator_conv produces modulator = 2 * sigmoid(0) = 1.0,
        // matching BF16 standard Conv2d identically!
        let mut dcn_map = BTreeMap::new();
        dcn_map.insert(
            "dcn.offset_conv.weight".to_owned(),
            f32_to_bf16_le_bytes(&vec![0.0f32; 2 * k * k * c_in * k * k]),
        );
        dcn_map.insert(
            "dcn.offset_conv.bias".to_owned(),
            f32_to_bf16_le_bytes(&vec![0.0f32; 2 * k * k]),
        );
        dcn_map.insert(
            "dcn.modulator_conv.weight".to_owned(),
            f32_to_bf16_le_bytes(&vec![0.0f32; k * k * c_in * k * k]),
        );
        dcn_map.insert(
            "dcn.modulator_conv.bias".to_owned(),
            f32_to_bf16_le_bytes(&vec![0.0f32; k * k]),
        );
        dcn_map.insert(
            "dcn.regular_conv.weight".to_owned(),
            f32_to_bf16_le_bytes(&weight_vals),
        );
        dcn_map.insert(
            "dcn.regular_conv.bias".to_owned(),
            f32_to_bf16_le_bytes(&bias_vals),
        );
        let dcn_wl = WeightLoader::from_host_bytes_map_on_engine(engine.clone(), dcn_map, 2);
        let dcn_mod =
            DeformableConv2d::from_loader(&dcn_wl.pp("dcn"), c_in, c_out, k, 1, pad, true).unwrap();
        let x_bf16 = ctx.from_host_f32_as_bf16(&input_vals, [b, c_in, h, w]).unwrap();
        let bf16_ref_t = dcn_mod.regular_conv.forward(&ctx, &x_bf16).unwrap();
        let bf16_ref = ctx.to_host_f32(&bf16_ref_t).unwrap();
        let mod_out_t = dcn_mod.forward(&ctx, &x_bf16).unwrap();
        assert_eq!(mod_out_t.dtype(), DType::Bf16);
        let mod_out = ctx.to_host_f32(&mod_out_t).unwrap();
        for (idx, (&a, &b_v)) in mod_out.iter().zip(bf16_ref.iter()).enumerate() {
            assert!(
                (a - b_v).abs() < 1e-5,
                "DeformableConv2d(k={k}) BF16 init parity mismatch at {idx}: {a} vs {b_v}"
            );
        }
    }
}

#[test]
fn deform_conv2d_fractional_offset_bilinear_and_oob_exact() {
    // 1x1 kernel on 2x2 plane [[1, 2], [3, 4]] with weight=1.0:
    // Every output pixel (oy, ox) directly evaluates bilinear(oy + dy, ox + dx) * mask!
    let input = [1.0f32, 2.0, 3.0, 4.0];
    let weight = [1.0f32];

    // Offsets at (0,0), (0,1), (1,0), (1,1):
    // (0,0): (dy=0.25, dx=0.75) -> (0.25, 0.75) -> 0.75*(0.25*1 + 0.75*2) + 0.25*(0.25*3 + 0.75*4) = 2.25
    // (0,1): (dy=-0.5, dx=-0.5) -> (-0.5, 0.5) -> top OOB (v1=v2=0), bottom row 0 at x=0.5 -> 0.5*(0.5*1 + 0.5*2) = 0.75
    // (1,0): (dy=-2.0, dx=0.0)  -> (-1.0, 0.0) -> strictly OOB (h <= -1) -> 0.0
    // (1,1): (dy=0.5,  dx=0.5)  -> (1.5, 1.5)  -> only (1,1)=4 in bounds with weight 0.5*0.5 = 0.25 -> 1.0
    let offset = [
        // dy plane [2x2]
        0.25f32, -0.5, -2.0, 0.5, // dx plane [2x2]
        0.75f32, -0.5, 0.0, 0.5,
    ];
    let mask = [2.0f32, 0.5, 1.0, 1.5];

    let (out, shape) = deform_conv2d_host(
        &input,
        [1, 1, 2, 2],
        &offset,
        [1, 2, 2, 2],
        &weight,
        [1, 1, 1, 1],
        Some(&[0.1]),
        Some((&mask, [1, 1, 2, 2])),
        DeformConv2dConfig::default(),
    )
    .unwrap();
    assert_eq!(shape, [1, 1, 2, 2]);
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

    // Grouped dilated deform_conv2d (groups=2, dilation=(2,2)) matches grouped dilated Conv2d at offset=0.
    let engine = Engine::cpu(SmArch::Sm90);
    let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
    let x_vals: Vec<f32> = (0..(4 * 6 * 6)).map(|i| (i as f32) * 0.05 - 1.0).collect();
    let w_vals: Vec<f32> = (0..(4 * 2 * 3 * 3)).map(|i| ((i as f32) * 0.3).sin()).collect();
    let mut map = BTreeMap::new();
    map.insert("g.weight".to_owned(), f32_to_le_bytes(&w_vals));
    let wl = WeightLoader::from_host_bytes_map_on_engine(engine, map, 3);
    let wt = wl.pp("g").tensor_dtype("weight", [4, 2, 3, 3], DType::F32).unwrap();
    let conv = nn::Conv2d {
        weight: wt.clone(),
        bias: None,
        config: Conv2dConfig::new(4, 4, (3, 3))
            .with_padding((2, 2))
            .with_dilation((2, 2))
            .with_groups(2)
            .with_bias(false),
        lora_target: "g".to_owned(),
    };
    let x_t = ctx.from_host_f32(&x_vals, [1, 4, 6, 6]).unwrap();
    let ref_y = ctx.to_host_f32(&conv.forward(&ctx, &x_t).unwrap()).unwrap();

    let zero_off = vec![0.0f32; 2 * 9 * 6 * 6];
    let (dcn_y, dcn_shape) = deform_conv2d_host(
        &x_vals,
        [1, 4, 6, 6],
        &zero_off,
        [1, 18, 6, 6],
        &w_vals,
        [4, 2, 3, 3],
        None,
        None,
        DeformConv2dConfig::default()
            .with_padding((2, 2))
            .with_dilation((2, 2))
            .with_groups(2),
    )
    .unwrap();
    assert_eq!(dcn_shape, [1, 4, 6, 6]);
    for (i, (&a, &b_v)) in dcn_y.iter().zip(ref_y.iter()).enumerate() {
        assert!((a - b_v).abs() < 1e-5, "grouped dilated mismatch at {i}: {a} vs {b_v}");
    }
}

#[test]
fn image2patches_split_matches_einops_ordering() {
    let engine = Engine::cpu(SmArch::Sm90);
    let ctx = StepCtx::with_engine(engine, 1024 * 1024).unwrap();
    // 1x1x4x4 with values 0..16, split into grid_h=2, grid_w=2 of 2x2 patches:
    // patch (gh=0, gw=0): [0, 1; 4, 5]
    // patch (gh=0, gw=1): [2, 3; 6, 7]
    // patch (gh=1, gw=0): [8, 9; 12, 13]
    // patch (gh=1, gw=1): [10, 11; 14, 15]
    let vals: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let img = ctx.from_host_f32(&vals, [1, 1, 4, 4]).unwrap();
    let patches = image2patches_split(&ctx, &img, 2, 2).unwrap();
    assert_eq!(patches.shape(), &[1, 4, 2, 2]);
    let got = ctx.to_host_f32(&patches).unwrap();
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
fn tiny_synthetic_birefnet_end_to_end_remove_background() {
    let cfg = BiRefNetConfig::tiny_test();
    let engine = Engine::cpu(SmArch::Sm90);
    let ctx = StepCtx::with_engine(engine.clone(), 32 * 1024 * 1024).expect("ctx");
    let wl = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 42);
    let model = BiRefNet::from_loader(&wl, cfg).expect("build tiny synthetic BiRefNet");

    // Non-square 24x18 RGB8 test image
    let width = 24usize;
    let height = 18usize;
    let mut rgb_bytes = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            rgb_bytes.push(((x * 11 + y * 5) % 256) as u8);
            rgb_bytes.push(((x * 3 + y * 13) % 256) as u8);
            rgb_bytes.push(((x * 7 + y * 7) % 256) as u8);
        }
    }
    let img = RgbImage::new(width, height, rgb_bytes).unwrap();

    let out1 = remove_background(&model, &ctx, &img).expect("remove_background run 1");
    let out2 = model.remove_background(&ctx, &img).expect("remove_background run 2");

    assert_eq!(out1.alpha.width, width);
    assert_eq!(out1.alpha.height, height);
    assert_eq!(out1.alpha.alpha_f32.len(), width * height);
    assert_eq!(out1.alpha.alpha_u8.len(), width * height);
    assert_eq!(out1.rgba_cutout.width, width);
    assert_eq!(out1.rgba_cutout.height, height);
    assert_eq!(out1.rgba_cutout.data.len(), width * height * 4);
    assert_eq!(out1.white_composite.width, width);
    assert_eq!(out1.white_composite.height, height);
    assert_eq!(out1.white_composite.data.len(), width * height * 3);

    // Every probability must be finite and in [0, 1], deterministic across runs.
    assert_eq!(out1, out2);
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
    let ctx = StepCtx::with_engine(engine.clone(), 16 * 1024 * 1024).unwrap();
    let wl = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 7);
    let model = BiRefNet::from_loader(&wl, cfg).expect("build alternate BiRefNet");

    let x = ctx.from_host_f32(&vec![0.25f32; 3 * 32 * 32], [1, 3, 32, 32]).unwrap();
    let alpha = model.forward_alpha(&ctx, &x).expect("alternate forward_alpha");
    assert_eq!(alpha.shape(), &[1, 1, 32, 32]);
    let vals = ctx.to_host_f32(&alpha).unwrap();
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
    c.num_heads[0] = 5; // 192 % 5 != 0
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

    // remove_background_with_fn refuses non-RGB in_channels upfront.
    let mut c = BiRefNetConfig::tiny_test();
    c.in_channels = 4;
    let valid_img_2x2 = RgbImage::new(2, 2, vec![128; 12]).unwrap();
    assert!(matches!(
        remove_background_with_fn(&valid_img_2x2, &c, |_, s| Ok(vec![0.5; s * s])),
        Err(Error::Config(_))
    ));

    // Struct-literal corrupted RgbImage / AlphaMatte rejected by composite_* without panicking.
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

    // Swin pub entry points reject zero patch_size / window_size / h / w and malformed masks.
    let engine = Engine::cpu(SmArch::Sm90);
    let ctx = StepCtx::with_engine(engine.clone(), 4 * 1024 * 1024).unwrap();
    let wl = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 11);
    assert!(matches!(
        PatchEmbed::from_loader(&wl.pp("pe0"), 3, 16, 0, true),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        WindowAttention::from_loader(&wl.pp("wa0"), 16, 0, 4, true),
        Err(Error::Config(_))
    ));
    let wa = WindowAttention::from_loader(&wl.pp("wa_ok"), 8, 2, 2, true).unwrap();
    let wa_in = ctx.from_host_f32_as_bf16(&[0.1; 4 * 8], [1, 4, 8]).unwrap();
    assert!(matches!(
        wa.forward(&ctx, &wa_in, Some((&[], 0))),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        wa.forward(&ctx, &wa_in, Some((&[0.0; 2], 1))),
        Err(Error::Config(_))
    ));
    let blk = SwinTransformerBlock::from_loader(&wl.pp("blk"), 8, 2, 2, 0, 2.0, true).unwrap();
    let pm = PatchMerging::from_loader(&wl.pp("pm"), 8).unwrap();
    let layer = BasicLayer::from_loader(&wl.pp("layer"), 8, 1, 2, 2, 2.0, true, false).unwrap();
    assert!(matches!(
        blk.forward(&ctx, &wa_in, 0, 2, &[]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        pm.forward(&ctx, &wa_in, 2, 0),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        layer.forward(&ctx, wa_in, 0, 2),
        Err(Error::Config(_))
    ));

    // Image & preprocess negative tests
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

    // deform_conv2d malformed offset / mask / group / stride checks
    let err_zero_stride = deform_conv2d_host(
        &[0.0; 4],
        [1, 1, 2, 2],
        &[0.0; 8],
        [1, 2, 2, 2],
        &[1.0],
        [1, 1, 1, 1],
        None,
        None,
        DeformConv2dConfig::default().with_stride((0, 1)),
    );
    assert!(matches!(err_zero_stride, Err(Error::Config(_))));

    let err_bad_offset_ch = deform_conv2d_host(
        &[0.0; 4],
        [1, 1, 2, 2],
        &[0.0; 12],
        [1, 3, 2, 2], // 3 not divisible by 2*1*1
        &[1.0],
        [1, 1, 1, 1],
        None,
        None,
        DeformConv2dConfig::default(),
    );
    assert!(matches!(err_bad_offset_ch, Err(Error::Config(_))));

    let err_bad_mask = deform_conv2d_host(
        &[0.0; 4],
        [1, 1, 2, 2],
        &[0.0; 8],
        [1, 2, 2, 2],
        &[1.0],
        [1, 1, 1, 1],
        None,
        Some((&[1.0; 3], [1, 1, 2, 2])),
        DeformConv2dConfig::default(),
    );
    assert!(matches!(err_bad_mask, Err(Error::Config(_))));

    let err_bad_groups = deform_conv2d_host(
        &[0.0; 12],
        [1, 3, 2, 2],
        &[0.0; 8],
        [1, 2, 2, 2],
        &[1.0; 3],
        [1, 3, 1, 1],
        None,
        None,
        DeformConv2dConfig::default().with_groups(2),
    );
    assert!(matches!(err_bad_groups, Err(Error::Config(_))));
}

#[test]
fn window_attention_masked_forward_matches_window_native_and_patch_embed_pads_odd_dims() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine.clone(), 8 * 1024 * 1024).unwrap();
    let wl = WeightLoader::synthetic_on(engine, QuantLane::Bf16, 37);

    // 1. WindowAttention::forward with explicit all-zero shift mask matches forward(None).
    let wa = WindowAttention::from_loader(&wl.pp("wa_cmp"), 8, 2, 2, true).unwrap();
    let x_vals: Vec<f32> = (0..(2 * 4 * 8)).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x_t = ctx.from_host_f32_as_bf16(&x_vals, [2, 4, 8]).unwrap();
    let out_unmasked = wa.forward(&ctx, &x_t, None).unwrap();
    let zero_mask = vec![0.0_f32; 2 * 4 * 4];
    let out_zero_masked = wa.forward(&ctx, &x_t, Some((&zero_mask, 2))).unwrap();
    let u_vals = ctx.to_host_f32(&out_unmasked).unwrap();
    let m_vals = ctx.to_host_f32(&out_zero_masked).unwrap();
    for (i, (&a, &b)) in u_vals.iter().zip(m_vals.iter()).enumerate() {
        assert!(
            (a - b).abs() <= 2e-2,
            "WindowAttention zero-mask parity mismatch at {i}: {a} vs {b}"
        );
    }

    // Non-trivial shift mask (-100.0 off-diagonal) yields finite, distinct outputs.
    let mut diag_mask = vec![-100.0_f32; 2 * 4 * 4];
    for w in 0..2 {
        for i in 0..4 {
            diag_mask[w * 16 + i * 4 + i] = 0.0;
        }
    }
    let out_diag = wa.forward(&ctx, &x_t, Some((&diag_mask, 2))).unwrap();
    let d_vals = ctx.to_host_f32(&out_diag).unwrap();
    assert_eq!(d_vals.len(), u_vals.len());
    assert!(d_vals.iter().all(|v| v.is_finite()));

    // 2. PatchEmbed with odd H/W pads bottom/right cleanly without host readback.
    let pe = PatchEmbed::from_loader(&wl.pp("pe_odd"), 3, 8, 4, true).unwrap();
    let img_vals: Vec<f32> = (0..(3 * 5 * 7)).map(|i| ((i as f32) * 0.07).cos()).collect();
    let img_t = ctx.from_host_f32_as_bf16(&img_vals, [1, 3, 5, 7]).unwrap();
    let (toks, wh, ww) = pe.forward(&ctx, &img_t).unwrap();
    assert_eq!((wh, ww), (2, 2));
    assert_eq!(toks.shape(), &[1, 4, 8]);
    assert!(ctx.to_host_f32(&toks).unwrap().iter().all(|v| v.is_finite()));
}
