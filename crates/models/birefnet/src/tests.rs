use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cozy_plugin_spec::ImageFormat;
use serde_json::json;
use strassen::author::{
    BiasMode, CheckpointWeightStore, MemoryWeightResolver, Ops, ProbeWeightResolver, WeightSlot,
    decode_f32_slice, derive_manifest_from_graph, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    ExecBackend, ExecTarget, HardwareBudget, LiveExecBackend, OomStepDownRunner, OpKind,
    TensorDesc, WeightEncoding, bind_cuda_plan, compile_plan_ladder, compile_plan_ladder_prepared,
};
use strassen::prelude::{DType, Layout, Value};
use strassen::{Error, SmArch};
use strassen_media::image::{RgbImage, RgbaImage};
use strassen_media::mask::{
    AlphaMatte, composite_on_rgb, composite_on_white, composite_rgba_cutout,
};
use strassen_model::{HostAuthorSession, LocalRunHarness, PrepareMeta, WeightSlots};

use crate::config::{
    BiRefNetConfig, DecChannelsInter, DecoderAttention, MulScaleInput, SqueezeBlock,
};
use crate::entrypoints::{
    BiRefNetResolvedRequest, REMOVE_BACKGROUND, REMOVE_BACKGROUND_REGISTRATION, package,
};
use crate::model::{
    birefnet_alpha_forward, birefnet_logits_forward, image2patches_split, preprocess_rgb_imagenet,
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

fn tiny_birefnet_cfg() -> BiRefNetConfig {
    BiRefNetConfig {
        embed_dim: 16,
        depths: [2, 2, 2, 2],
        num_heads: [2, 4, 4, 8],
        window_size: 2,
        mlp_ratio: 2.0,
        dec_inter_channels: 8,
        aspp_mid_channels: 8,
        ipt_inter_channels: 8,
        gdt_channels: 4,
        input_size: 32,
        ..BiRefNetConfig::default()
    }
}

fn derive_birefnet_test_weights(cfg: &BiRefNetConfig) -> Vec<(String, Vec<usize>, DType)> {
    cfg.validate().expect("valid BiRefNetConfig");
    let in_desc = TensorDesc::new(
        vec![1, cfg.in_channels, cfg.input_size, cfg.input_size],
        DType::Bf16,
        Layout::Nchw,
    );
    let graph = Ops::record(&[("image", in_desc)], &ProbeWeightResolver, |ops, ins| {
        birefnet_logits_forward(ops, ins[0], cfg, false)
    })
    .expect("record BiRefNet graph");
    let mut f32_keys = BTreeSet::new();
    for node in &graph.nodes {
        match &node.op {
            OpKind::BatchNorm2d {
                weight,
                bias,
                running_mean,
                running_var,
                ..
            } => {
                for w in [weight, bias, running_mean, running_var] {
                    f32_keys.insert(w.key.as_str());
                }
            }
            OpKind::WeightConst { weight }
                if graph
                    .value_desc(node.outputs[0])
                    .is_some_and(|d| d.dtype == DType::F32) =>
            {
                f32_keys.insert(weight.key.as_str());
            }
            _ => {}
        }
    }
    let manifest = derive_manifest_from_graph(&graph, |_| false).expect("derive manifest");
    manifest
        .weights
        .into_iter()
        .map(|w| {
            let expected_dt = if f32_keys.contains(w.key.as_str()) {
                DType::F32
            } else {
                DType::Bf16
            };
            assert_eq!(
                BiRefNetConfig::dense_weight_dtype(&w.key),
                expected_dt,
                "dense_weight_dtype mismatch for {}",
                w.key
            );
            (w.key, w.shape.as_slice().to_vec(), expected_dt)
        })
        .collect()
}

fn birefnet_weight_metadata(cfg: &BiRefNetConfig) -> MemoryWeightResolver {
    let mut resolver = MemoryWeightResolver::new().with_strict_slots(true);
    for (key, shape, dtype) in derive_birefnet_test_weights(cfg) {
        let enc = match dtype {
            DType::Bf16 => WeightEncoding::Bf16,
            DType::F32 => WeightEncoding::F32,
            other => panic!("unexpected BiRefNet spec dtype {other}"),
        };
        resolver
            .insert_shaped(WeightSlot::DEFAULT, key, shape, enc)
            .expect("register BiRefNet weight metadata");
    }
    resolver
}

#[test]
fn canonical_swin_l_graph_and_dense_weight_dtype_invariants() {
    let cfg = BiRefNetConfig::default();
    cfg.validate()
        .expect("canonical Swin-L config must be valid");
    assert_eq!(cfg.backbone_stage_dims().unwrap(), [192, 384, 768, 1536]);
    assert_eq!(cfg.lateral_channels().unwrap(), [3072, 1536, 768, 384]);
    assert_eq!(cfg.cxt_channels().unwrap(), vec![384, 768, 1536]);
    assert_eq!(cfg.squeeze_in_channels().unwrap(), 5760);

    // Exhaustively verifies BiRefNetConfig::dense_weight_dtype against every BatchNorm2d +
    // WeightConst(F32) node in the canonical Swin-L recorded graph.
    let specs = derive_birefnet_test_weights(&cfg);
    assert!(!specs.is_empty());

    let shapes: BTreeMap<&str, &[usize]> = specs
        .iter()
        .map(|(k, shape, _)| (k.as_str(), shape.as_slice()))
        .collect();
    assert_eq!(
        shapes.get("bb.patch_embed.proj.weight"),
        Some(&[192, 3, 4, 4].as_slice())
    );
    assert_eq!(
        shapes.get("bb.layers.0.blocks.0.attn.relative_position_bias_table"),
        Some(&[529, 6].as_slice())
    );
    assert_eq!(
        shapes.get("squeeze_module.0.conv_in.weight"),
        Some(&[64, 5760, 3, 3].as_slice())
    );
    assert_eq!(
        shapes.get("decoder.conv_out1.0.weight"),
        Some(&[1, 240, 1, 1].as_slice())
    );
    for unused in [
        "decoder.conv_ms_spvn_4.weight",
        "decoder.gdt_convs_pred_2.0.bias",
        "bb.layers.0.blocks.0.attn.relative_position_index",
        "squeeze_module.0.bn_in.num_batches_tracked",
    ] {
        assert!(!shapes.contains_key(unused));
        assert!(BiRefNetConfig::is_eval_unused_key(unused));
    }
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

    // GraphFingerprint determinism via Ops::record (metadata-only resolver, zero fake weights).
    let cfg = tiny_birefnet_cfg();
    let resolver = birefnet_weight_metadata(&cfg);
    let in32 = TensorDesc::new(vec![1, 3, 32, 32], DType::Bf16, Layout::Nchw);
    let in64 = TensorDesc::new(vec![1, 3, 64, 64], DType::Bf16, Layout::Nchw);
    let g1 = Ops::record(&[("image", in32.clone())], &resolver, |ops, ins| {
        birefnet_alpha_forward(ops, ins[0], &cfg, false)
    })
    .unwrap();
    let g2 = Ops::record(&[("image", in32)], &resolver, |ops, ins| {
        birefnet_alpha_forward(ops, ins[0], &cfg, false)
    })
    .unwrap();
    let g3 = Ops::record(&[("image", in64)], &resolver, |ops, ins| {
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
    assert_eq!(resolved.output_mode.as_wire_str(), "rgba");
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
fn declarative_birefnet_mount_plan_aligns_fp16_preserves_rpb_bn_f32_filters_unused_and_refuses_cpu() {
    let cfg = tiny_birefnet_cfg();
    let specs = derive_birefnet_test_weights(&cfg);

    // Build an in-memory cozytensors/2 checkpoint with FP16 weights (matching published
    // BiRefNet checkpoints) plus an eval-unused training head key to exercise declarative
    // F16->BF16 alignment, F16->F32 widening of RPB & BatchNorm2d, key_filter, and CUDA bind.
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
        let raw = encode_f32_slice(&vals, DType::Fp16).unwrap();
        let len = raw.len() as u64;
        chunk_bytes.extend_from_slice(&raw);
        tensors.push(tensorfs::format::Tensor {
            key: key.clone(),
            dtype: tensorfs::format::Dtype::F16,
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
        let raw = encode_f32_slice(&[0.0f32; 4], DType::Fp16).unwrap();
        let len = raw.len() as u64;
        chunk_bytes.extend_from_slice(&raw);
        tensors.push(tensorfs::format::Tensor {
            key: "decoder.conv_ms_spvn_4.bias".into(),
            dtype: tensorfs::format::Dtype::F16,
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
    let comp_cfg = serde_json::to_value(&cfg)
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    let n_tensors = tensors.len();
    let comp = tensorfs::format::Component {
        name: "model".into(),
        class: tensorfs::format::ClassRef::new("cozy", "0.30.0", "BiRefNet"),
        config: comp_cfg,
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let v1_header = tensorfs::format::Header::new(
        vec![chunk_ref.clone()],
        None,
        vec![comp.clone()],
        tensorfs::format::Metadata::new(),
    )
    .unwrap();
    let wrong_arch_header = tensorfs::format::Header::new_v2(
        vec![chunk_ref.clone()],
        None,
        vec![tensorfs::format::ComponentV2 {
            component: comp.clone(),
            arch: "cozy.wrong/1".into(),
            groups: BTreeMap::from([(
                tensorfs::format::GROUP_PINNED_SHARED,
                tensorfs::format::GroupMeta {
                    kind: tensorfs::format::GroupKind::PinnedShared,
                    aligned_bytes: chunk_bytes.len() as u64,
                },
            )]),
            tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; n_tensors],
        }],
        tensorfs::format::Metadata::new(),
    )
    .unwrap();
    let mut empty_cfg_comp = comp.clone();
    empty_cfg_comp.config.clear();
    let empty_cfg_err = BiRefNetConfig::from_config(&empty_cfg_comp).unwrap_err();
    assert!(
        empty_cfg_err
            .to_string()
            .contains(tensorfs::format::V2_REQUIRED_ERROR),
        "expected v2 required error for empty config, got: {empty_cfg_err}"
    );
    let header = tensorfs::format::Header::new_v2(
        vec![chunk_ref],
        None,
        vec![tensorfs::format::ComponentV2 {
            component: comp,
            arch: tensorfs::format::COZY_ARCH_BIREFNET.into(),
            groups: BTreeMap::from([(
                tensorfs::format::GROUP_PINNED_SHARED,
                tensorfs::format::GroupMeta {
                    kind: tensorfs::format::GroupKind::PinnedShared,
                    aligned_bytes: chunk_bytes.len() as u64,
                },
            )]),
            tensor_groups: vec![tensorfs::format::GROUP_PINNED_SHARED; n_tensors],
        }],
        tensorfs::format::Metadata::new(),
    )
    .unwrap();
    let header_cbor = header.to_cbor().unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let tfs_store = tensorfs::store::Store::shared(tmp.path()).unwrap();
    let ckpt = Arc::new(tfs_store.view(&header_cbor, &[chunk_bytes.clone()]).unwrap());
    let wrong_arch_ckpt = Arc::new(
        tfs_store
            .view(&wrong_arch_header.to_cbor().unwrap(), &[chunk_bytes.clone()])
            .unwrap(),
    );
    let v1_ckpt = Arc::new(
        tfs_store
            .view(&v1_header.to_cbor().unwrap(), &[chunk_bytes])
            .unwrap(),
    );

    let parsed_cfg = BiRefNetConfig::from_config(ckpt.header().component("model").unwrap()).unwrap();
    assert_eq!(parsed_cfg, cfg);

    let pkg = package();
    assert_eq!(
        pkg.spec()
            .entrypoint_capabilities("remove_background")
            .min_activation_vram_mib,
        784,
        "birefnet must declare 784 MiB activation floor (~1,203 MiB total with fp16 weights)"
    );
    let hints = pkg
        .prepare_invocation(
            "remove_background",
            json!({ "image": "img0" }),
            &PrepareMeta::default(),
            None,
        )
        .unwrap();

    // Legacy v1 checkpoint is refused loudly by the declarative mount plan.
    let mut v1_slots = WeightSlots::new();
    v1_slots.insert_checkpoint("model", v1_ckpt, None);
    let v1_plan = pkg.build_mount_plan(&v1_slots, &hints).unwrap().unwrap();
    let mut v1_host = HostAuthorSession::open_cpu(
        Engine::cpu(SmArch::Sm120),
        Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
    )
    .unwrap();
    let v1_mount_err = v1_host.mount_plan(&v1_slots, &v1_plan).unwrap_err();
    assert!(
        v1_mount_err
            .to_string()
            .contains(tensorfs::format::V2_REQUIRED_ERROR),
        "expected v2 required error from mount_plan, got: {v1_mount_err}"
    );

    // Wrong-arch cozytensors/2 checkpoint is also refused loudly by the declarative mount plan.
    let mut wrong_slots = WeightSlots::new();
    wrong_slots.insert_checkpoint("model", wrong_arch_ckpt, None);
    let wrong_plan = pkg.build_mount_plan(&wrong_slots, &hints).unwrap().unwrap();
    let mut wrong_host = HostAuthorSession::open_cpu(
        Engine::cpu(SmArch::Sm120),
        Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
    )
    .unwrap();
    let wrong_err = wrong_host.mount_plan(&wrong_slots, &wrong_plan).unwrap_err();
    assert!(
        wrong_err
            .to_string()
            .contains(tensorfs::format::COZY_ARCH_BIREFNET),
        "expected arch mismatch error from mount_plan, got: {wrong_err}"
    );

    // Mount FP16 cozytensors/2 checkpoint through the declarative package mount plan.
    let mut slots = WeightSlots::new();
    slots.insert_checkpoint("model", Arc::clone(&ckpt), None);
    let plan = pkg.build_mount_plan(&slots, &hints).unwrap().unwrap();
    assert_eq!(
        plan.warm_key.as_ref().and_then(|w| w.primary_sha.as_deref()),
        Some(ckpt.id().sha256.as_str())
    );
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    let eng = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_cpu(Arc::clone(&eng), Arc::clone(&store)).unwrap();
    host.mount_plan(&slots, &plan)
        .expect("declarative mount of FP16 BiRefNet checkpoint");
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
    let mut env = harness.env();
    let mounted_cfg: BiRefNetConfig = host
        .run_request(&mut env, 1, |req| {
            Box::pin(async move { req.config("model") })
        })
        .unwrap();
    assert_eq!(mounted_cfg, cfg);

    // Verify Conv2d aligned F16->BF16, RPB + BatchNorm2d widened F16->F32, and unused filtered.
    let resolver: &dyn strassen::WeightResolver = store.as_ref();
    assert_eq!(
        resolver
            .resolve(WeightSlot::DEFAULT, "bb.patch_embed.proj.weight")
            .unwrap()
            .encoding,
        WeightEncoding::Bf16
    );
    assert_eq!(
        resolver
            .resolve(
                WeightSlot::DEFAULT,
                "bb.layers.0.blocks.0.attn.relative_position_bias_table",
            )
            .unwrap()
            .encoding,
        WeightEncoding::F32
    );
    for bn_key in [
        "squeeze_module.0.bn_in.weight",
        "squeeze_module.0.bn_in.running_var",
        "squeeze_module.0.dec_att.global_avg_pool.2.weight",
        "decoder.gdt_convs_4.1.weight",
    ] {
        assert_eq!(
            resolver.resolve(WeightSlot::DEFAULT, bn_key).unwrap().encoding,
            WeightEncoding::F32,
            "expected F32 encoding for BatchNorm tensor {bn_key}"
        );
    }
    assert!(
        resolver
            .resolve(WeightSlot::DEFAULT, "decoder.conv_ms_spvn_4.bias")
            .is_err(),
        "eval-unused training head must be filtered out on mount"
    );

    // Full graph must record & bind CUDA plans directly against the mounted store.
    let in_desc = TensorDesc::new(
        vec![1, 3, cfg.input_size, cfg.input_size],
        DType::Bf16,
        Layout::Nchw,
    );
    let graph = Ops::record(&[("image", in_desc)], store.as_ref(), |ops, ins| {
        birefnet_alpha_forward(ops, ins[0], &cfg, false)
    })
    .expect("record graph against declaratively mounted store");
    for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
        let ladder =
            compile_plan_ladder_prepared(&graph, target, &default_budget(), |_, _| Ok(4 << 20))
                .unwrap();
        for p in ladder.plans().unwrap() {
            bind_cuda_plan(&graph, p).unwrap_or_else(|e| {
                panic!("bind_cuda_plan failed on {target} with mounted FP16 weights: {e}")
            });
        }
    }

    // Production GPU session path (`HostAuthorSession::open_for_session`) MUST refuse CPU engines
    // loudly instead of silently executing scalar CPU fallback kernels (#5306 MF5a).
    let cpu_engine = Engine::cpu(SmArch::Sm120);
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
    let alpha = AlphaMatte::from_f32(2, 1, &[0.0, 1.0]).unwrap();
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

    let mut c = BiRefNetConfig::default();
    c.in_channels = 0;
    assert_cfg_err(c.validate(), "in_channels=0");

    let mut c = BiRefNetConfig::default();
    c.embed_dim = 0;
    assert_cfg_err(c.validate(), "embed_dim=0");

    let mut c = BiRefNetConfig::default();
    c.window_size = 1;
    assert_cfg_err(c.validate(), "window_size=1");

    let mut c = BiRefNetConfig::default();
    c.depths[2] = 0;
    assert_cfg_err(c.validate(), "depths[2]=0");

    let mut c = BiRefNetConfig::default();
    c.num_heads[0] = 5;
    assert_cfg_err(c.validate(), "num_heads indivisible");

    let mut c = BiRefNetConfig::default();
    c.cxt_num = 4;
    assert_cfg_err(c.validate(), "cxt_num=4");

    let mut c = BiRefNetConfig::default();
    c.input_size = 30;
    assert_cfg_err(c.validate(), "input_size not multiple of 32");

    let mut c = BiRefNetConfig::default();
    c.input_size = 0;
    assert_cfg_err(c.validate(), "input_size=0");

    let mut c = BiRefNetConfig::default();
    c.aspp_parallel_block_sizes = vec![1, 4, 7];
    assert_cfg_err(c.validate(), "even ASPP kernel");

    let mut c = BiRefNetConfig::default();
    c.ms_supervision = false;
    c.out_ref = true;
    assert_cfg_err(c.validate(), "out_ref without ms_supervision");

    let mut c = BiRefNetConfig::default();
    c.imagenet_std = [0.229, 0.0, 0.225];
    assert_cfg_err(c.validate(), "zero std");

    let mut c = BiRefNetConfig::default();
    c.imagenet_mean = [f32::NAN, 0.0, 0.0];
    assert_cfg_err(c.validate(), "NaN mean");

    let mut c = BiRefNetConfig::default();
    c.mlp_ratio = f64::MAX;
    assert_cfg_err(c.validate(), "mlp_ratio overflow to inf");

    let bad_rgb = RgbImage {
        width: 4,
        height: 4,
        data: vec![0; 3],
    };
    let good_alpha = AlphaMatte::from_f32(4, 4, &[0.5; 16]).unwrap();
    assert!(composite_rgba_cutout(&bad_rgb, &good_alpha).is_err());
    assert!(composite_on_rgb(&bad_rgb, &good_alpha, [0, 0, 0]).is_err());
    let good_rgb = RgbImage::new(4, 4, vec![10; 48]).unwrap();
    let bad_alpha = AlphaMatte {
        width: 4,
        height: 4,
        alpha_u8: vec![128; 2],
    };
    assert!(composite_rgba_cutout(&good_rgb, &bad_alpha).is_err());
    assert!(composite_on_rgb(&good_rgb, &bad_alpha, [255, 255, 255]).is_err());

    assert!(RgbImage::new(0, 4, vec![]).is_err());
    assert!(RgbImage::new(2, 2, vec![0; 5]).is_err());
    assert!(RgbaImage::new(2, 2, vec![0; 15]).is_err());
    assert!(AlphaMatte::from_f32(2, 2, &[0.5; 3]).is_err());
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
    let canonical = tiny_birefnet_cfg();
    let mut alt = tiny_birefnet_cfg();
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
        let resolver = birefnet_weight_metadata(&cfg);
        let in_desc = TensorDesc::new(
            vec![1, 3, cfg.input_size, cfg.input_size],
            DType::Bf16,
            Layout::Nchw,
        );
        let graph = Ops::record(&[("image", in_desc)], &resolver, |ops, ins| {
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
            for plan in ladder.plans().unwrap() {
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
