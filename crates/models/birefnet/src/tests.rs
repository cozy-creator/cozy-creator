use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{ImageFormat, MediaKind, ResolvedStagedMedia, StagedInputs};
use serde_json::json;
use strassen::author::{
    BiasMode, CheckpointWeightStore, MemoryWeightResolver, Ops, WeightSlot, decode_f32_slice,
    encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    ExecBackend, ExecTarget, HardwareBudget, LiveExecBackend, OomStepDownRunner, TensorDesc,
    bind_cuda_plan, compile_plan_ladder, compile_plan_ladder_prepared,
};
use strassen::prelude::{DType, Image, Layout, Value};
use strassen::{Error, SmArch};
use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta, WeightSlots};

use crate::config::{
    BiRefNetConfig, DecChannelsInter, DecoderAttention, MulScaleInput, SqueezeBlock,
    infer_birefnet_config_from_component, looks_like_birefnet_component,
};
use crate::entrypoints::{
    BiRefNetResolvedRequest, REMOVE_BACKGROUND, REMOVE_BACKGROUND_REGISTRATION, package,
};
use crate::model::{
    AlphaMatte, RgbImage, RgbaImage, birefnet_alpha_forward, composite_on_rgb, composite_on_white,
    composite_rgba_cutout, image2patches_split, mount_birefnet_checkpoint,
    populate_synthetic_birefnet_weights, preprocess_rgb_imagenet, remove_background_with_fn,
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
    F: for<'g> FnOnce(&Ops<'g>, &[Value<'g>]) -> strassen::author::AuthorResult<Value<'g>>,
{
    let graph = Ops::record(input_descs, resolver, forward).expect("record graph");
    let ladder = compile_plan_ladder(&graph, backend.target(), &default_budget())
        .expect("compile plan ladder");
    let mut inputs = BTreeMap::new();
    for (&val_id, &(vals, dt)) in graph.inputs.iter().zip(input_vals.iter()) {
        inputs.insert(val_id, encode_f32_slice(vals, dt).unwrap());
    }
    let (exec_out, _receipt) =
        OomStepDownRunner::run(&graph, &ladder, backend, &inputs).expect("execute graph");
    assert_eq!(exec_out.allocations_during_run, 0);
    decode_f32_slice(&exec_out.outputs[&graph.outputs[0]], out_dtype).unwrap()
}

fn build_synthetic_birefnet_host(
    cfg: &BiRefNetConfig,
    seed: u64,
    vram_cap: Option<u64>,
) -> (Arc<Engine>, HostAuthorSession) {
    let engine = Engine::cpu(SmArch::Sm120);
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_birefnet_weights(&store, WeightSlot::DEFAULT, cfg, seed)
        .expect("populate synthetic BiRefNet weights");
    let host = HostAuthorSession::open_for_cpu_test(Arc::clone(&engine), vram_cap, store)
        .expect("open CPU HostAuthorSession")
        .with_slot_config(WeightSlot::DEFAULT, cfg)
        .expect("attach BiRefNetConfig");
    (engine, host)
}

#[test]
fn canonical_swin_l_weight_specs_and_eval_unused_audit() {
    let cfg = BiRefNetConfig::canonical_swin_l();
    cfg.validate()
        .expect("canonical Swin-L config must be valid");
    assert_eq!(cfg.backbone_stage_dims().unwrap(), [192, 384, 768, 1536]);
    assert_eq!(cfg.lateral_channels().unwrap(), [3072, 1536, 768, 384]);
    assert_eq!(cfg.cxt_channels().unwrap(), vec![384, 768, 1536]);
    assert_eq!(cfg.squeeze_in_channels().unwrap(), 5760);

    let specs = cfg
        .weight_specs()
        .expect("build canonical Swin-L BiRefNet weight specs");
    assert!(!specs.is_empty());

    let shapes: BTreeMap<&str, &[usize]> = specs
        .iter()
        .map(|(k, shape, _)| (k.as_str(), shape.as_slice()))
        .collect();
    let dtypes: BTreeMap<&str, DType> = specs
        .iter()
        .map(|(k, _, dt)| (k.as_str(), *dt))
        .collect();

    // Verify BF16 weights on Conv2d/Linear/LayerNorm and FP32 on BatchNorm/RPB.
    assert_eq!(dtypes.get("bb.patch_embed.proj.weight"), Some(&DType::Bf16));
    assert_eq!(dtypes.get("bb.patch_embed.norm.weight"), Some(&DType::Bf16));
    assert_eq!(
        dtypes.get("bb.layers.0.blocks.0.attn.qkv.weight"),
        Some(&DType::Bf16)
    );
    assert_eq!(
        dtypes.get("bb.layers.0.blocks.0.attn.relative_position_bias_table"),
        Some(&DType::F32)
    );
    assert_eq!(
        dtypes.get("squeeze_module.0.dec_att.aspp_deforms.1.atrous_conv.regular_conv.weight"),
        Some(&DType::Bf16)
    );
    assert_eq!(
        dtypes.get("squeeze_module.0.bn_in.running_var"),
        Some(&DType::F32)
    );
    assert_eq!(dtypes.get("decoder.conv_out1.0.weight"), Some(&DType::Bf16));

    // Backbone (Swin-L: depths=[2, 2, 18, 2], heads=[6, 12, 24, 48], window=12)
    assert_eq!(
        shapes.get("bb.patch_embed.proj.weight"),
        Some(&[192, 3, 4, 4].as_slice())
    );
    assert_eq!(
        shapes.get("bb.patch_embed.norm.weight"),
        Some(&[192].as_slice())
    );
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
    assert_eq!(
        shapes.get("decoder.ipt_blk5.conv1.weight"),
        Some(&[64, 3072, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk5.conv_out.weight"),
        Some(&[384, 64, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk4.conv1.weight"),
        Some(&[64, 768, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk4.conv_out.weight"),
        Some(&[384, 64, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk3.conv1.weight"),
        Some(&[64, 192, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk3.conv_out.weight"),
        Some(&[192, 64, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk2.conv1.weight"),
        Some(&[64, 48, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk2.conv_out.weight"),
        Some(&[96, 64, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk1.conv1.weight"),
        Some(&[64, 3, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.ipt_blk1.conv_out.weight"),
        Some(&[48, 64, 3, 3].as_slice())
    );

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
    assert_eq!(
        shapes.get("decoder.gdt_convs_4.0.weight"),
        Some(&[16, 1536, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.gdt_convs_attn_4.0.weight"),
        Some(&[1, 16, 1, 1].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.conv_out1.0.weight"),
        Some(&[1, 240, 1, 1].as_slice())
    );
    assert_eq!(shapes.get("decoder.conv_out1.0.bias"), Some(&[1].as_slice()));

    // Eval-unused training heads MUST NOT be required in the eval spec.
    let unused = cfg.eval_unused_training_keys();
    assert_eq!(unused.len(), 12);
    for k in &unused {
        assert!(!shapes.contains_key(k.as_str()));
        assert!(BiRefNetConfig::is_eval_unused_key(k));
    }

    // Simulated full checkpoint audits cleanly; unexpected key fails loudly.
    let mut ckpt_keys: Vec<String> = specs.iter().map(|(k, _, _)| format!("model.{k}")).collect();
    for k in &unused {
        ckpt_keys.push(format!("model.{k}"));
    }
    ckpt_keys.push("model.bb.layers.0.blocks.0.attn.relative_position_index".to_owned());
    ckpt_keys.push("model.squeeze_module.0.bn_in.num_batches_tracked".to_owned());

    let audit = cfg
        .audit_checkpoint_keys(ckpt_keys.iter().map(String::as_str))
        .expect("audit clean checkpoint");
    assert!(audit.is_clean(), "expected clean audit, got {audit:?}");
    assert_eq!(audit.matched_required, specs.len());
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
            |ops, ins| {
                ops.conv2d_grouped(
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
            |ops, ins| {
                ops.deform_conv2d(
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
            |ops, ins| {
                ops.deform_conv2d(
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
        |ops, ins| {
            ops.deform_conv2d(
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
    let w_vals: Vec<f32> = (0..(4 * 2 * 3 * 3))
        .map(|i| ((i as f32) * 0.3).sin())
        .collect();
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
        |ops, ins| {
            ops.deform_conv2d(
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
        &[(
            "img",
            TensorDesc::new(vec![1, 1, 4, 4], DType::F32, Layout::Nchw),
        )],
        &[(&vals, DType::F32)],
        DType::F32,
        |ops, ins| image2patches_split(ops, ins[0], 2, 2),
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
fn tiny_synthetic_birefnet_warm_cache_zero_movement_and_oom_step_down() {
    let cfg = BiRefNetConfig::tiny_test();
    let (engine, mut host) = build_synthetic_birefnet_host(&cfg, 42, None);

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
    let nchw =
        preprocess_rgb_imagenet(&img, cfg.input_size, cfg.imagenet_mean, cfg.imagenet_std).unwrap();
    let nchw_bf16 = encode_f32_slice(&nchw, DType::Bf16).unwrap();

    let mut run_alpha = |h: &mut HostAuthorSession| -> Vec<f32> {
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
        let mut ctx = harness.ctx().unwrap();
        let cfg_run = cfg.clone();
        let bytes = nchw_bf16.clone();
        h.run_request(&mut ctx, 1, move |req| {
            Box::pin(async move {
                let ht = strassen::prelude::HostTensor::from_raw(
                    TensorDesc::new(
                        vec![1, 3, cfg_run.input_size, cfg_run.input_size],
                        DType::Bf16,
                        Layout::Nchw,
                    ),
                    bytes,
                )?;
                let x = req.import(ht).await?;
                let y = req
                    .compute(&x, |ops, v| birefnet_alpha_forward(ops, v, &cfg_run, false))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };

    let alpha1 = run_alpha(&mut host);
    let pinned_after_cold = host.backend_stats().pinned_bytes_uploaded_total;
    assert!(pinned_after_cold > 0);
    assert_eq!(alpha1.len(), cfg.input_size * cfg.input_size);
    assert!(alpha1.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    let alpha2 = run_alpha(&mut host);
    assert_eq!(alpha1, alpha2);
    assert_eq!(
        host.backend_stats().pinned_bytes_uploaded_last_run,
        0,
        "warm second BiRefNet run must move 0 B for pinned weights"
    );
    assert_eq!(
        host.backend_stats().pinned_bytes_uploaded_total,
        pinned_after_cold
    );

    // Tight 10 MiB VRAM cap forces streamed residency tier and matches FullResident bit-for-bit.
    let (_eng2, mut host_tight) =
        build_synthetic_birefnet_host(&cfg, 42, Some(10 * 1024 * 1024));
    let alpha_tight = run_alpha(&mut host_tight);
    assert_eq!(
        alpha1, alpha_tight,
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

    let (engine, mut host) = build_synthetic_birefnet_host(&cfg, 7, None);
    let x_vals = vec![0.25f32; 3 * 32 * 32];
    let x_bf16 = encode_f32_slice(&x_vals, DType::Bf16).unwrap();

    let mut harness = LocalRunHarness::new().with_engine(engine);
    let mut ctx = harness.ctx().unwrap();
    let out = host
        .run_request(&mut ctx, 1, |req| {
            Box::pin(async move {
                let ht = strassen::prelude::HostTensor::from_raw(
                    TensorDesc::new(vec![1, 3, 32, 32], DType::Bf16, Layout::Nchw),
                    x_bf16,
                )?;
                let x = req.import(ht).await?;
                let y = req
                    .compute(&x, |ops, v| birefnet_alpha_forward(ops, v, &cfg, false))
                    .await?;
                req.readback(&y).await
            })
        })
        .expect("alternate forward_alpha")
        .to_f32()
        .unwrap();
    assert_eq!(out.len(), 32 * 32);
    assert!(out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
}

#[test]
fn birefnet_typed_entrypoint_registration_wire_validation_and_graph_fingerprint() {
    let pkg = package();
    let reg = pkg.build_registry().unwrap();
    let spec = pkg.spec();
    assert_eq!(spec.id, "_/birefnet");
    assert_eq!(spec.family, "bi-ref-net");

    let entry = pkg
        .find_registration("remove_background")
        .expect("remove_background registration");
    assert_ne!(entry.schema_hash(), 0);
    assert_eq!(
        REMOVE_BACKGROUND.schema_hash(),
        REMOVE_BACKGROUND_REGISTRATION.schema_hash()
    );
    assert!(reg.describe("_/birefnet", "remove_background").is_some());

    // GraphFingerprint determinism via Ops::record.
    let cfg = BiRefNetConfig::tiny_test();
    let store = CheckpointWeightStore::new();
    populate_synthetic_birefnet_weights(&store, WeightSlot::DEFAULT, &cfg, 1).unwrap();
    let in32 = TensorDesc::new(vec![1, 3, 32, 32], DType::Bf16, Layout::Nchw);
    let in64 = TensorDesc::new(vec![1, 3, 64, 64], DType::Bf16, Layout::Nchw);
    let g1 = Ops::record(&[("image", in32.clone())], &store, |ops, ins| {
        birefnet_alpha_forward(ops, ins[0], &cfg, false)
    })
    .unwrap();
    let g2 = Ops::record(&[("image", in32)], &store, |ops, ins| {
        birefnet_alpha_forward(ops, ins[0], &cfg, false)
    })
    .unwrap();
    let g3 = Ops::record(&[("image", in64)], &store, |ops, ins| {
        birefnet_alpha_forward(ops, ins[0], &cfg, false)
    })
    .unwrap();
    assert_eq!(g1.fingerprint, g2.fingerprint);
    assert_ne!(g1.fingerprint, g3.fingerprint);

    // Valid wire requests (including catalog aliases `picture`/`input`/`mode` and `cutout` ep).
    let meta = PrepareMeta::default();
    let hints = pkg
        .prepare_invocation(
            "cutout",
            json!({ "picture": "img0", "mode": "rgba", "output_format": "png" }),
            &meta,
            None,
        )
        .expect("cutout alias + picture/mode aliases must succeed");
    assert_eq!(hints.canonical_entrypoint, "remove_background");
    assert!(hints.output_meta.has_alpha);
    assert_eq!(hints.output_meta.format, ImageFormat::Png);
    assert!(hints.decoded_input.is_present());
    let resolved = hints
        .prepared_state::<BiRefNetResolvedRequest>()
        .expect("typed BiRefNetResolvedRequest attached");
    assert_eq!(resolved.output_mode.as_str(), "rgba");
    assert_eq!(resolved.output_format, ImageFormat::Png);

    // Missing image, unknown fields, and invalid choices fail loudly.
    assert!(
        pkg.prepare_invocation("remove_background", json!({}), &meta, None)
            .is_err()
    );
    for bad in [
        json!({ "image": "img0", "rogue_param": true }),
        json!({ "image": "img0", "white_background": false }),
        json!({ "image": "img0", "background_rgb": [255, 0, 0] }),
        json!({ "image": "img0", "output_mode": "invalid_mode" }),
        json!({ "image": "img0", "output_format": "jpeg" }),
    ] {
        assert!(
            pkg.prepare_invocation("remove_background", bad, &meta, None)
                .is_err()
        );
    }
}

#[test]
fn birefnet_entrypoint_rgba_png_rgba_webp_white_default_and_mask_modes() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("in.png");
    let (w, h) = (24u32, 18u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.push(((x * 9 + 40) % 256) as u8);
            rgb.push(((y * 11 + 60) % 256) as u8);
            rgb.push((((x + y) * 7 + 80) % 256) as u8);
        }
    }
    std::fs::write(
        &img_path,
        strassen_media::image::encode_png_rgb(&rgb, w, h).unwrap(),
    )
    .unwrap();

    let cfg = BiRefNetConfig::tiny_test();
    let (engine, mut host) = build_synthetic_birefnet_host(&cfg, 73, None);
    let pkg = package();
    let reg = pkg.build_registry().unwrap();

    let make_staged = || {
        let mut staged = StagedInputs::new();
        let mut item =
            ResolvedStagedMedia::from_path("image", MediaKind::Image, img_path.clone());
        item.width = Some(w);
        item.height = Some(h);
        item.media_type = "image/png".into();
        staged.insert(item);
        staged
    };

    // 1. RGBA PNG preserves 4-channel RGBA (color_type == 6) + exact original (24, 18) dims.
    let hints_png = pkg
        .prepare_invocation(
            "remove_background",
            json!({ "image": "image", "output_mode": "rgba", "output_format": "png" }),
            &PrepareMeta::default(),
            Some(&make_staged()),
        )
        .unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let (raw_png, _) = host
        .run_entrypoint(
            &mut ctx,
            &reg,
            "_/birefnet",
            &hints_png.canonical_entrypoint,
            Some(REMOVE_BACKGROUND.schema_hash()),
            &hints_png,
            Default::default(),
        )
        .unwrap();
    let img_png: Image = serde_json::from_value(raw_png).unwrap();
    assert_eq!((img_png.width(), img_png.height()), (w, h));
    assert!(ctx.run_meta().has_alpha);
    assert!(ctx.run_meta().single_image_result);
    assert_eq!(ctx.run_meta().extra_doc_fields["output_mode"], json!("rgba"));
    let emitted_png = ctx.emitted_images();
    assert_eq!(emitted_png.len(), 1);
    assert_eq!(emitted_png[0].artifact.format, ImageFormat::Png);
    assert_eq!(&emitted_png[0].bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert_eq!(emitted_png[0].bytes[25], 6, "emitted PNG must be 4-channel RGBA (color_type=6)");

    // 2. RGBA WebP preserves 4-channel alpha + identical pixel RGBA values to RGBA PNG.
    let hints_webp = pkg
        .prepare_invocation(
            "remove_background",
            json!({ "image": "image", "output_mode": "rgba", "output_format": "webp" }),
            &PrepareMeta::default(),
            Some(&make_staged()),
        )
        .unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let (raw_webp, _) = host
        .run_entrypoint(
            &mut ctx,
            &reg,
            "_/birefnet",
            &hints_webp.canonical_entrypoint,
            Some(REMOVE_BACKGROUND.schema_hash()),
            &hints_webp,
            Default::default(),
        )
        .unwrap();
    let img_webp: Image = serde_json::from_value(raw_webp).unwrap();
    assert_eq!((img_webp.width(), img_webp.height()), (w, h));
    assert!(ctx.run_meta().has_alpha);
    let emitted_webp = ctx.emitted_images();
    assert_eq!(emitted_webp[0].artifact.format, ImageFormat::Webp);
    assert_eq!(&emitted_webp[0].bytes[..4], b"RIFF");
    assert_eq!(&emitted_webp[0].bytes[8..12], b"WEBP");
    let hdr = strassen_media::image::decode_webp_lossless_header(&emitted_webp[0].bytes).unwrap();
    assert!(hdr.alpha_is_used, "RGBA WebP must set alpha_is_used=true");
    let (decoded_rgba, dw, dh) =
        strassen_media::image::decode_webp_lossless_rgba(&emitted_webp[0].bytes).unwrap();
    assert_eq!((dw, dh), (w, h));
    // Verify original RGB pixels are preserved intact alongside predicted alpha.
    for i in 0..(w as usize * h as usize) {
        assert_eq!(decoded_rgba[4 * i], rgb[3 * i]);
        assert_eq!(decoded_rgba[4 * i + 1], rgb[3 * i + 1]);
        assert_eq!(decoded_rgba[4 * i + 2], rgb[3 * i + 2]);
    }

    // 3. Omitted defaults match catalog (`white` + `webp`, opaque).
    let hints_def = pkg
        .prepare_invocation(
            "remove_background",
            json!({ "image": "image" }),
            &PrepareMeta::default(),
            Some(&make_staged()),
        )
        .unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let _ = host
        .run_entrypoint(
            &mut ctx,
            &reg,
            "_/birefnet",
            &hints_def.canonical_entrypoint,
            Some(REMOVE_BACKGROUND.schema_hash()),
            &hints_def,
            Default::default(),
        )
        .unwrap();
    assert!(!ctx.run_meta().has_alpha);
    assert_eq!(ctx.run_meta().format, ImageFormat::Webp);
    assert_eq!(ctx.run_meta().extra_doc_fields["output_mode"], json!("white"));
    let emitted_def = ctx.emitted_images();
    let hdr_def = strassen_media::image::decode_webp_lossless_header(&emitted_def[0].bytes).unwrap();
    assert!(!hdr_def.alpha_is_used);
    let (white_rgba, _, _) =
        strassen_media::image::decode_webp_lossless_rgba(&emitted_def[0].bytes).unwrap();
    for i in 0..(w as usize * h as usize) {
        let a = u32::from(decoded_rgba[4 * i + 3]);
        for c in 0..3 {
            let fg = u32::from(rgb[3 * i + c]);
            let exp_white = ((fg * a + 255 * (255 - a) + 127) / 255) as u8;
            assert_eq!(white_rgba[4 * i + c], exp_white);
        }
    }

    // 4. Mask mode emits crisp [a, a, a] grayscale matte matching the RGBA alpha channel.
    let hints_mask = pkg
        .prepare_invocation(
            "remove_background",
            json!({ "image": "image", "output_mode": "mask", "output_format": "webp" }),
            &PrepareMeta::default(),
            Some(&make_staged()),
        )
        .unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let _ = host
        .run_entrypoint(
            &mut ctx,
            &reg,
            "_/birefnet",
            &hints_mask.canonical_entrypoint,
            Some(REMOVE_BACKGROUND.schema_hash()),
            &hints_mask,
            Default::default(),
        )
        .unwrap();
    assert!(!ctx.run_meta().has_alpha);
    assert_eq!(ctx.run_meta().extra_doc_fields["output_mode"], json!("mask"));
    let emitted_mask = ctx.emitted_images();
    let (mask_rgba, _, _) =
        strassen_media::image::decode_webp_lossless_rgba(&emitted_mask[0].bytes).unwrap();
    for i in 0..(w as usize * h as usize) {
        let a = decoded_rgba[4 * i + 3];
        assert_eq!(&mask_rgba[4 * i..4 * i + 3], &[a, a, a]);
    }
}

#[test]
fn mount_birefnet_checkpoint_converts_f32_weights_strips_prefix_and_open_for_session_refuses_cpu() {
    let cfg = BiRefNetConfig::tiny_test();
    let specs = cfg.weight_specs().unwrap();

    // Build an in-memory TensorFS checkpoint with F32 weights, `"model."` prefix, and an
    // eval-unused training head key to exercise prefix stripping + F32->BF16 conversion + filtering.
    let mut chunk_bytes = Vec::new();
    let align = tensorfs::format::ALIGN as usize;
    let mut tensors = Vec::new();
    for (idx, (key, shape, _target_dt)) in specs.iter().enumerate() {
        let rem = chunk_bytes.len() % align;
        if rem != 0 {
            chunk_bytes.resize(chunk_bytes.len() + (align - rem), 0);
        }
        let offset = chunk_bytes.len() as u64;
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = if key.ends_with(".running_var") {
            vec![1.0_f32; numel]
        } else {
            vec![((idx % 11) as f32 - 5.0) * 0.01; numel]
        };
        let raw = encode_f32_slice(&vals, DType::F32).unwrap();
        let len = raw.len() as u64;
        chunk_bytes.extend_from_slice(&raw);
        tensors.push(tensorfs::format::Tensor {
            key: format!("model.{key}"),
            dtype: tensorfs::format::Dtype::F32,
            shape: shape.iter().map(|&d| d as u64).collect(),
            body: tensorfs::format::Body::Data(tensorfs::format::Location {
                chunk: 0,
                offset,
                length: len,
            }),
        });
    }
    // Add an eval-unused training key that must be cleanly ignored during mount.
    {
        let rem = chunk_bytes.len() % align;
        if rem != 0 {
            chunk_bytes.resize(chunk_bytes.len() + (align - rem), 0);
        }
        let offset = chunk_bytes.len() as u64;
        let raw = encode_f32_slice(&[0.0f32; 4], DType::F32).unwrap();
        let len = raw.len() as u64;
        chunk_bytes.extend_from_slice(&raw);
        tensors.push(tensorfs::format::Tensor {
            key: "model.decoder.conv_ms_spvn_4.bias".into(),
            dtype: tensorfs::format::Dtype::F32,
            shape: vec![4],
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
        class: tensorfs::format::ClassRef::new("cozy", "0.30.0", "BiRefNet"),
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
    let header_cbor = header.to_cbor().unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let tfs_store = tensorfs::store::Store::shared(tmp.path()).unwrap();
    let ckpt = Arc::new(tfs_store.view(&header_cbor, &[chunk_bytes]).unwrap());

    let comp_ref = ckpt.header().component("model").unwrap();
    assert!(looks_like_birefnet_component(comp_ref));
    let (inferred_cfg, prefix) = infer_birefnet_config_from_component(comp_ref).unwrap();
    assert_eq!(prefix, "model.");
    assert_eq!(inferred_cfg.embed_dim, cfg.embed_dim);
    assert_eq!(inferred_cfg.depths, cfg.depths);
    assert_eq!(inferred_cfg.num_heads, cfg.num_heads);
    assert_eq!(inferred_cfg.window_size, cfg.window_size);

    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    mount_birefnet_checkpoint(
        &store,
        WeightSlot::DEFAULT,
        Arc::clone(&ckpt),
        "model",
        &prefix,
        &inferred_cfg,
    )
    .expect("mount F32 BiRefNet checkpoint");

    // Verify Conv2d weights were converted to BF16 and BatchNorm/RPB stayed F32.
    let resolver: &dyn strassen::WeightResolver = store.as_ref();
    assert_eq!(
        resolver
            .resolve(WeightSlot::DEFAULT, "bb.patch_embed.proj.weight")
            .unwrap()
            .encoding,
        strassen::exec::WeightEncoding::Bf16
    );
    assert_eq!(
        resolver
            .resolve(WeightSlot::DEFAULT, "squeeze_module.0.bn_in.running_var")
            .unwrap()
            .encoding,
        strassen::exec::WeightEncoding::F32
    );
    assert!(
        resolver
            .resolve(WeightSlot::DEFAULT, "decoder.conv_ms_spvn_4.bias")
            .is_err(),
        "eval-unused training head must be filtered out on mount"
    );

    // Production GPU session path (`HostAuthorSession::open_for_session`) MUST refuse CPU engines
    // loudly instead of silently executing scalar CPU fallback kernels (#5306 MF5a).
    let cpu_engine = Engine::cpu(SmArch::Sm120);
    let mut slots = WeightSlots::new();
    slots.insert_checkpoint("model", ckpt, None);
    let err = HostAuthorSession::open_for_session(cpu_engine, &slots, store)
        .err()
        .expect("HostAuthorSession::open_for_session must refuse non-CUDA engines");
    assert!(
        err.to_string().to_ascii_lowercase().contains("cuda"),
        "expected CUDA-required refusal, got: {err}"
    );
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
    assert!(matches!(
        RgbImage::new(2, 2, vec![0; 5]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        RgbaImage::new(2, 2, vec![0; 15]),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        AlphaMatte::from_f32(2, 2, vec![0.5; 3]),
        Err(Error::Config(_))
    ));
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
    let img_vals: Vec<f32> = (0..(3 * 5 * 7))
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let padded = run_single_graph(
        &mut backend,
        &resolver,
        &[(
            "x",
            TensorDesc::new(vec![1, 3, 5, 7], DType::Bf16, Layout::Nchw),
        )],
        &[(&img_vals, DType::Bf16)],
        DType::Bf16,
        |ops, ins| ops.pad_2d(ins[0], 3, 1),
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
        |ops, ins| ops.window_attention(ins[0], Some(ins[1]), 2, 2, 2, 4, 4, 0, 0, 0.5),
    );
    let out_shifted = run_single_graph(
        &mut backend,
        &resolver,
        &[("qkv", qkv_desc), ("rpb", rpb_desc)],
        &[(&qkv, DType::Bf16), (&rpb, DType::F32)],
        DType::Bf16,
        |ops, ins| ops.window_attention(ins[0], Some(ins[1]), 2, 2, 2, 4, 4, 1, 1, 0.5),
    );
    assert_eq!(out_unshifted.len(), 4 * 4 * 8);
    assert!(out_unshifted.iter().all(|v| v.is_finite()));
    assert!(out_shifted.iter().all(|v| v.is_finite()));
    assert_ne!(out_unshifted, out_shifted);
}

#[test]
fn birefnet_full_graph_binds_cuda_plans_on_sm89_and_sm120() {
    let canonical = BiRefNetConfig::tiny_test();
    let mut alt = BiRefNetConfig::tiny_test();
    alt.dec_channels_inter = DecChannelsInter::Adap;
    alt.mul_scl_ipt = MulScaleInput::Add;
    alt.squeeze_block = SqueezeBlock::AsppDeformable(1);
    alt.dec_att = DecoderAttention::None;
    alt.dec_ipt = false;
    alt.out_ref = false;
    alt.ms_supervision = false;
    alt.cxt_num = 1;
    alt.validate().expect("alternate config valid");

    for (label, cfg) in [("tiny_canonical", canonical), ("tiny_alt", alt)] {
        let store = CheckpointWeightStore::new().with_strict_slots(true);
        populate_synthetic_birefnet_weights(&store, WeightSlot::DEFAULT, &cfg, 42)
            .expect("populate synthetic BiRefNet weights");
        let in_desc = TensorDesc::new(
            vec![1, 3, cfg.input_size, cfg.input_size],
            DType::Bf16,
            Layout::Nchw,
        );
        let graph = Ops::record(&[("image", in_desc)], &store, |ops, ins| {
            birefnet_alpha_forward(ops, ins[0], &cfg, false)
        })
        .unwrap_or_else(|e| panic!("record full BiRefNet graph ({label}): {e}"));

        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let ladder =
                compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(4 << 20))
                    .unwrap_or_else(|e| panic!("compile_plan_ladder ({label}, {target}): {e}"));
            assert!(
                !ladder.plans.is_empty(),
                "expected at least one compiled plan for {label} on {target}"
            );
            for plan in &ladder.plans {
                bind_cuda_plan(&graph, plan).unwrap_or_else(|e| {
                    panic!(
                        "bind_cuda_plan failed for {label} on {target} ({:?}): {e}",
                        plan.residency_mode
                    )
                });
            }
        }
    }
}

#[test]
fn birefnet_accepts_transparent_rgba_input_and_emits_rgba_png_for_white_mode() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("transparent.png");
    let (w, h) = (16u32, 16u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            if x < 8 {
                rgba.extend_from_slice(&[240, 30, 30, 255]);
            } else {
                // Transparent pixel with garbage green RGB must composite cleanly over white.
                rgba.extend_from_slice(&[0, 255, 0, 0]);
            }
        }
    }
    std::fs::write(
        &img_path,
        strassen_media::image::encode_png_rgba(&rgba, w, h).unwrap(),
    )
    .unwrap();

    let cfg = BiRefNetConfig::tiny_test();
    let (engine, mut host) = build_synthetic_birefnet_host(&cfg, 91, None);
    let pkg = package();
    let reg = pkg.build_registry().unwrap();
    let mut staged = StagedInputs::new();
    let mut item = ResolvedStagedMedia::from_path("image", MediaKind::Image, img_path);
    item.width = Some(w);
    item.height = Some(h);
    item.media_type = "image/png".into();
    staged.insert(item);

    let hints = pkg
        .prepare_invocation(
            "remove_background",
            json!({ "image": "image", "output_mode": "white", "output_format": "png" }),
            &PrepareMeta::default(),
            Some(&staged),
        )
        .unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine));
    let mut ctx = harness.ctx().unwrap();
    let _ = host
        .run_entrypoint(
            &mut ctx,
            &reg,
            "_/birefnet",
            &hints.canonical_entrypoint,
            Some(REMOVE_BACKGROUND.schema_hash()),
            &hints,
            Default::default(),
        )
        .unwrap();
    let emitted = ctx.emitted_images();
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].bytes[25], 6, "white-mode PNG must default to 4-channel RGBA (color_type=6)");
    let (dw, dh, dec) = strassen_media::image::decode_image_file_rgba(
        &{
            let p = dir.path().join("out.png");
            std::fs::write(&p, &emitted[0].bytes).unwrap();
            p
        },
    )
    .unwrap();
    assert_eq!((dw, dh), (w, h));
    // Every pixel in opaque white-mode RGBA output has A == 255, and the transparent right half
    // composited cleanly over white (never leaking garbage green [0, 255, 0]!).
    assert!(dec.chunks_exact(4).all(|px| px[3] == 255));
    let right_px = &dec[((h / 2) * w + w - 2) as usize * 4..][..4];
    assert_eq!(right_px, &[255, 255, 255, 255]);
}
