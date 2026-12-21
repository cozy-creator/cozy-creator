//! Comprehensive FLUX.2 unit and `strassen::author` proof tests:
//! - Preserves 100% of existing manifest, quantization, RoPE, config, recipe, schedule, noise,
//!   schema, staged-media, LoRA, tap, and `StepYieldGate` tests from legacy `lib.rs` & `plugin.rs`.
//! - Adds focused `strassen::author` + `CudaExecBackend` proof tests:
//!   1. Independent pure-Rust eager reference vs `strassen::author::Net` numerical parity across
//!      Dev (`guidance_embeds = true`), Klein (`guidance_embeds = false`), 0-ref & multi-ref,
//!   2. Single-projection weight shape mismatch refused at record time BEFORE any launch,
//!   3. `run_flux2_diffusion_loop` + `LocalComputeHost<CudaExecBackend>` determinism, warm `0 B`
//!      pinned movement, tight-VRAM OOM step-down parity vs `FullResident`, unplanned-allocation
//!      negative control, Klein Base 2-pass `CfgMode::Sequential`, and cooperative cancellation,
//!   4. End-to-end `Flux2Plugin` warm plan persistence, LoRA hot-swap invalidation, & cancellation.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use cozy_plugin_spec::{MediaKind, ModelOutput, ResolvedStagedMedia, SchemaError, StagedInputs};
use serde_json::json;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::{
    AuthorError, CfgMode, DenoiseSchedule, DiffusionRunConfig, LocalComputeHost, OperationId,
    Request, RequestSpec, decode_f32_slice, encode_f32_slice,
};
use strassen::diffusion::{TimestepSchedule, bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig, NodeId,
    OomStepDownRunner, ResidencyMode, TensorDesc, VMM_PAGE_GRANULARITY_BYTES, WeightEncoding,
    compile_plan_ladder, verify_schedule,
};
use strassen::model::{NoopCallbacks, RunCallbacks};
use strassen::noise::Noise;
use strassen::weights::CheckpointResolver;
use strassen::{DType, QuantLane, SmArch, StepYieldGate};
use strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
use strassen_components::fixture::{DeterministicNormalRng, bf16_bytes_to_f32, f32_to_bf16_bytes};
use strassen_model::{
    ACTIVE_LORA_SLOTS_RESOURCE_KEY, LocalRunHarness, ModelError, ModelPlugin, ModelSession,
    PrepareMeta, Result, TextEncodeOutput, TextEncodeRequest, TextEncoderService,
    compare_against_oracle,
};
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

use crate::embed::{
    build_flux2_rope_tables_with_references_for_head_dim, encode_flux2_rope_tables_f32,
    timestep_sinusoidal_bytes,
};
use crate::model::{
    derive_manifest_from_author_forward, flux2_forward, populate_synthetic_flux2_weights,
    record_flux2_graph, run_flux2_diffusion_loop, synthetic_tensor_values,
};
use crate::plugin::NormalizedFlux2Request;
use crate::{
    FLUX2_NORM_EPS, FLUX2_TURBO_DEFAULT_STEPS, FLUX2_TURBO_SIGMAS, FLUX2_UPSCALE_DEFAULT_DENOISE,
    Flux2Config, Flux2Model, Flux2Plugin, Flux2Regime, Flux2Session, Flux2Variant, UPSCALE_PROMPT,
    flux2_author_recipe, flux2_schedule, flux2_tensor_lane, flux2_text_encode_request,
    gaussian_latent_bf16, grid_position_ids, noise_start_latent_bf16,
    noise_start_latent_f32_to_bf16, reference_time_index, resolve_flux2_effective_sampling,
    resolve_sampling_plan, text_position_ids, truncate_schedule_for_denoise,
    validate_turbo_lora_target,
};

const MIB: u64 = 1024 * 1024;

// ============================================================================
// 1. Preserved Manifest, Quantization, RoPE, Config, Recipe & Schedule Tests
// ============================================================================

#[test]
fn initial_latent_noise_is_standard_normal_gaussian_not_uniform_half() {
    let count = 16_384;
    let make_noise = |seed| f32_to_bf16_bytes(&DeterministicNormalRng::new(seed).next_gaussian_vec(count));
    let bytes = make_noise(42);
    assert_eq!(bytes.len(), count * 2);
    assert_eq!(bytes, make_noise(42));
    assert_ne!(bytes, make_noise(43));

    let vals: Vec<f64> = bf16_bytes_to_f32(&bytes).into_iter().map(f64::from).collect();
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64);
    let std = var.sqrt();
    let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

    assert!(mean.abs() < 0.05, "expected N(0, 1) mean near 0, got {mean}");
    assert!(
        (std - 1.0).abs() < 0.05,
        "expected N(0, 1) std near 1.0 (not Uniform[-0.5, 0.5] std=0.289), got {std}"
    );
    assert!(
        max_abs > 2.0,
        "expected Gaussian tails > 2.0 (not bounded to [-0.5, 0.5]), got max_abs={max_abs}"
    );
}

#[test]
fn flux2_dev_keys_and_shapes_match_tensorfs_family_100_percent() {
    let family_json: serde_json::Value =
        serde_json::from_str(include_str!("../../../tensorfs-tools/families/flux-2.json"))
            .expect("valid flux-2.json family spec");
    let keys_arr = family_json["components"]["transformer"]["keys"]
        .as_array()
        .expect("transformer keys array");

    let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for entry in keys_arr {
        let pair = entry.as_array().expect("key/shape pair");
        let name = pair[0].as_str().expect("key string").to_owned();
        let shape: Vec<u64> = pair[1]
            .as_array()
            .expect("shape array")
            .iter()
            .map(|v| v.as_u64().expect("dim u64"))
            .collect();
        canonical.insert(name, shape);
    }

    let model = Flux2Model::dev();
    let expected = model.expected_tensors();
    assert_eq!(expected.len(), 331, "FLUX.2 [dev] has exactly 331 transformer tensors");
    assert_eq!(canonical.len(), expected.len());

    let rust_map: BTreeMap<String, Vec<u64>> =
        expected.into_iter().map(|t| (t.key, t.shape)).collect();
    assert_eq!(rust_map, canonical);

    let groups = model.block_groups();
    assert_eq!(groups.len(), 1 + 8 + 48);
    let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
    assert_eq!(grouped_count, 331);
}

#[test]
fn flux2_quantize_policy_matches_packages_flux2_rules() {
    assert_eq!(flux2_tensor_lane(QuantLane::Nvfp4, "x_embedder.weight"), QuantLane::Bf16);
    assert_eq!(
        flux2_tensor_lane(QuantLane::Int8ConvRot, "double_stream_modulation_img.linear.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.0.attn.norm_q.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.add_q_proj.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.to_add_out.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.to_q.weight"),
        QuantLane::Nvfp4
    );
    assert_eq!(
        flux2_tensor_lane(QuantLane::Nvfp4, "single_transformer_blocks.12.attn.to_qkv_mlp_proj.weight"),
        QuantLane::Nvfp4
    );
}

#[test]
fn rope_position_ids_match_bfl_reference() {
    let grid = grid_position_ids(2, 3, 0);
    assert_eq!(
        grid,
        vec![
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 2, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 2, 0],
        ]
    );
    assert_eq!(
        grid_position_ids(1, 2, reference_time_index(0)),
        vec![[10, 0, 0, 0], [10, 0, 1, 0]]
    );
    assert_eq!(reference_time_index(1), 20);
    assert_eq!(text_position_ids(3), vec![[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]]);
}

fn component_from_config(cfg: &Flux2Config, reverse_tensors: bool) -> Component {
    let model = Flux2Model::new(cfg.clone());
    let mut tensors: Vec<TfTensor> = model
        .expected_tensors()
        .into_iter()
        .map(|exp| {
            let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
            TfTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                shape: exp.shape,
                body: Body::Data(Location { chunk: 0, offset: 0, length: len }),
            }
        })
        .collect();
    if reverse_tensors {
        tensors.reverse();
    }
    Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
        config: Config::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    }
}

#[test]
fn from_component_classifies_all_variants_regardless_of_tensor_order() {
    let custom = Flux2Config {
        variant: Flux2Variant::Custom,
        in_channels: 128,
        out_channels: 128,
        num_attention_heads: 32,
        attention_head_dim: 64,
        num_layers: 4,
        num_single_layers: 12,
        joint_attention_dim: 4096,
        timestep_embed_dim: 256,
        mlp_ratio: 4,
        guidance_embeds: true,
    };
    for expected in [Flux2Config::dev(), Flux2Config::klein_9b(), Flux2Config::klein_4b(), custom] {
        for reversed in [false, true] {
            let comp = component_from_config(&expected, reversed);
            let inferred = Flux2Config::from_component(&comp).unwrap();
            assert_eq!(inferred, expected, "mismatch for {:?} (reversed={reversed})", expected.variant);
        }
    }
}

#[test]
fn from_component_resolves_heads_after_attention_head_dim_in_both_orders() {
    let make = |key: &str, shape: Vec<u64>| TfTensor {
        key: key.into(),
        dtype: Dtype::BF16,
        shape,
        body: Body::Data(Location { chunk: 0, offset: 0, length: 0 }),
    };
    let base = vec![
        make("x_embedder.weight", vec![2048, 128]),
        make("transformer_blocks.0.attn.norm_q.weight", vec![64]),
        make("single_transformer_blocks.0.attn.norm_q.weight", vec![64]),
    ];
    for reversed in [false, true] {
        let mut tensors = base.clone();
        if reversed {
            tensors.reverse();
        }
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let inferred = Flux2Config::from_component(&comp).unwrap();
        assert_eq!(inferred.attention_head_dim, 64);
        assert_eq!(inferred.num_attention_heads, 32);
        assert_eq!(inferred.hidden_dim(), 2048);
        assert_eq!(inferred.variant, Flux2Variant::Custom);
    }
}

#[test]
fn resolves_flux2_across_bf16_int8_fp8_and_nvfp4_with_256b_alignment() {
    use strassen::weights::VARENA_PART_ALIGN;
    use tensorfs::format::{Encoding, Header, Metadata, ObjectRef, Part, Value};
    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::ALIGN;
        (offset + align - 1) & !(align - 1)
    }
    fn make_header(lane: QuantLane) -> Header {
        let model = Flux2Model::dev();
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            let eff = flux2_tensor_lane(lane, &exp.key);
            let tensor = match eff {
                QuantLane::Bf16 | QuantLane::Fp16 => {
                    cursor = align_chunk(cursor);
                    let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                    let loc = Location { chunk: 0, offset: cursor, length: len };
                    cursor += len;
                    TfTensor { key: exp.key, dtype: Dtype::BF16, shape: exp.shape, body: Body::Data(loc) }
                }
                QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise => {
                    let rows = exp.shape[0];
                    cursor = align_chunk(cursor);
                    let dt = if eff == QuantLane::Fp8Rowwise { Dtype::F8_E4M3 } else { Dtype::I8 };
                    let w_len = dt.byte_len(&exp.shape).unwrap();
                    let w_part = Part { role: "weight".into(), dtype: dt, shape: exp.shape.clone(), chunk: 0, offset: cursor, length: w_len };
                    cursor = align_chunk(cursor + w_len);
                    let s_len = Dtype::F32.byte_len(&[rows]).unwrap();
                    let s_part = Part { role: "scale".into(), dtype: Dtype::F32, shape: vec![rows], chunk: 0, offset: cursor, length: s_len };
                    cursor += s_len;
                    let mut params = Metadata::new();
                    if eff == QuantLane::Int8ConvRot {
                        params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                        params.insert("rotation_size".into(), Value::Int(256));
                    }
                    TfTensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
                        body: Body::Encoded {
                            encoding: Encoding { scheme: eff.scheme_name().unwrap().into(), params },
                            parts: vec![w_part, s_part],
                        },
                    }
                }
                QuantLane::Nvfp4 => {
                    let (rows, cols) = (exp.shape[0], exp.shape[1]);
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::F4.byte_len(&exp.shape).unwrap();
                    let w_part = Part { role: "weight".into(), dtype: Dtype::F4, shape: exp.shape.clone(), chunk: 0, offset: cursor, length: w_len };
                    cursor = align_chunk(cursor + w_len);
                    let s_shape = vec![rows, cols / 16];
                    let s_len = Dtype::F8_E4M3.byte_len(&s_shape).unwrap();
                    let s_part = Part { role: "scale".into(), dtype: Dtype::F8_E4M3, shape: s_shape, chunk: 0, offset: cursor, length: s_len };
                    cursor = align_chunk(cursor + s_len);
                    let g_len = Dtype::F32.byte_len(&[1]).unwrap();
                    let g_part = Part { role: "scale_2".into(), dtype: Dtype::F32, shape: vec![1], chunk: 0, offset: cursor, length: g_len };
                    cursor += g_len;
                    let mut params = Metadata::new();
                    params.insert("block_size".into(), Value::Int(16));
                    params.insert("global_scale".into(), Value::Str("multiply".into()));
                    params.insert("nibble_order".into(), Value::Str("low_first".into()));
                    params.insert("scale_layout".into(), Value::Str("row_major".into()));
                    TfTensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
                        body: Body::Encoded {
                            encoding: Encoding { scheme: "nvfp4".into(), params },
                            parts: vec![w_part, s_part, g_part],
                        },
                    }
                }
                other => unreachable!("unexpected test lane {other:?}"),
            };
            tensors.push(tensor);
        }
        cursor = align_chunk(cursor);
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new(vec![ObjectRef { sha256: "a".repeat(64), length: cursor }], None, vec![comp], Metadata::new()).unwrap()
    }

    let model = Flux2Model::dev();
    for lane in [QuantLane::Bf16, QuantLane::Int8ConvRot, QuantLane::Fp8Rowwise, QuantLane::Nvfp4] {
        let resolved = CheckpointResolver::resolve(&make_header(lane), &model).unwrap();
        assert_eq!(resolved.total_tensors, 331);
        assert_eq!(resolved.blocks.len(), 56);
        assert_eq!(resolved.dominant_lane, lane);
        for region in std::iter::once(&resolved.pinned).chain(resolved.blocks.iter()) {
            assert_eq!(region.aligned_bytes % VARENA_PART_ALIGN, 0);
            for t in &region.tensors {
                for p in &t.parts {
                    assert_eq!(p.region_offset % VARENA_PART_ALIGN, 0);
                }
            }
        }
        if lane == QuantLane::Nvfp4 {
            assert!(resolved.total_stored_bytes * 3 < resolved.total_logical_bytes);
        }
    }
}

#[test]
fn sampling_plan_covers_all_four_regimes_and_warns_on_klein_distilled_guidance() {
    let dev = Flux2Config::dev();
    let klein = Flux2Config::klein_9b();

    let p_dev = resolve_sampling_plan(&dev, false, None, None);
    assert_eq!(p_dev.regime, Flux2Regime::DevBase);
    assert_eq!(p_dev.steps, 28);
    assert_eq!(p_dev.guidance, Some(4.0));
    assert!(p_dev.use_embedded_guidance);
    assert!(!p_dev.use_cfg);
    assert!(!p_dev.use_turbo_sigmas);
    assert!(p_dev.warnings.is_empty());

    for v in [Flux2Variant::Klein9B, Flux2Variant::Klein4B] {
        for turbo in [false, true] {
            let r = flux2_author_recipe(v, turbo);
            assert_eq!(r.steps, 4);
            assert_eq!(r.guidance, 1.0);
            assert!(!r.uses_turbo_lora);
        }
    }
    let r_dev_turbo = flux2_author_recipe(Flux2Variant::Dev, true);
    assert_eq!(r_dev_turbo.steps, 8);
    assert_eq!(r_dev_turbo.guidance, 2.5);
    assert!(r_dev_turbo.uses_turbo_lora);
    let r_dev_base = flux2_author_recipe(Flux2Variant::Dev, false);
    assert_eq!(r_dev_base.steps, 28);
    assert_eq!(r_dev_base.guidance, 4.0);
    assert!(!r_dev_base.uses_turbo_lora);

    let p_turbo = resolve_sampling_plan(&dev, true, None, None);
    assert_eq!(p_turbo.regime, Flux2Regime::DevTurbo);
    assert_eq!(p_turbo.steps, 8);
    assert_eq!(p_turbo.guidance, Some(2.5));
    assert!(p_turbo.use_embedded_guidance);
    assert!(!p_turbo.use_cfg);
    assert!(p_turbo.use_turbo_sigmas);
    assert!(p_turbo.warnings.is_empty());

    let p_kb = resolve_sampling_plan(&klein, false, None, None);
    assert_eq!(p_kb.regime, Flux2Regime::KleinBase);
    assert_eq!(p_kb.steps, 50);
    assert_eq!(p_kb.guidance, Some(4.0));
    assert!(!p_kb.use_embedded_guidance);
    assert!(p_kb.use_cfg);
    assert!(!p_kb.use_turbo_sigmas);
    assert!(p_kb.warnings.is_empty());

    let p_kd = resolve_sampling_plan(&klein, true, None, None);
    assert_eq!(p_kd.regime, Flux2Regime::KleinDistilled);
    assert_eq!(p_kd.steps, 4);
    assert_eq!(p_kd.guidance, None);
    assert!(!p_kd.use_embedded_guidance);
    assert!(!p_kd.use_cfg);
    assert!(!p_kd.use_turbo_sigmas);
    assert!(p_kd.warnings.is_empty());

    let p_kd_warn = resolve_sampling_plan(&klein, true, None, Some(3.5));
    assert_eq!(p_kd_warn.guidance, None);
    assert!(!p_kd_warn.use_cfg);
    assert_eq!(p_kd_warn.warnings.len(), 1);
    assert!(p_kd_warn.warnings[0].contains("distilled takes no guidance"));
}

#[test]
fn start_latent_noising_and_truncated_denoise_schedule_for_upscale() {
    let base_sched = flux2_schedule(50, 4096, None);
    assert_eq!(base_sched.len(), 51);
    assert_eq!(base_sched[0], 1.0);
    assert_eq!(*base_sched.last().unwrap(), 0.0);
    assert!(base_sched.windows(2).all(|w| w[0] > w[1] && w[1].is_finite()));

    let turbo_sched = flux2_schedule(FLUX2_TURBO_DEFAULT_STEPS, 4096, Some(&FLUX2_TURBO_SIGMAS));
    assert_eq!(turbo_sched.len(), 9);
    assert_eq!(turbo_sched[0], 1.0);
    assert_eq!(*turbo_sched.last().unwrap(), 0.0);
    assert!(turbo_sched.windows(2).all(|w| w[0] > w[1]));

    let trunc = truncate_schedule_for_denoise(&turbo_sched, 0.6).unwrap();
    assert_eq!(trunc[0], 0.6);
    assert_eq!(*trunc.last().unwrap(), 0.0);
    let expected_tail: Vec<f64> = turbo_sched.iter().copied().filter(|&t| t < 0.6).collect();
    assert_eq!(&trunc[1..], expected_tail.as_slice());
    assert!(trunc.len() < turbo_sched.len());
    for w in trunc.windows(2) {
        assert!(w[0] > w[1], "truncated schedule must strictly decrease");
    }

    assert_eq!(truncate_schedule_for_denoise(&turbo_sched, 1.0).unwrap(), turbo_sched);
    assert!(truncate_schedule_for_denoise(&turbo_sched, 0.0).is_err());
    assert!(truncate_schedule_for_denoise(&turbo_sched, -0.2).is_err());
    assert!(truncate_schedule_for_denoise(&turbo_sched, 1.1).is_err());

    let start_vals = [1.0f32, -0.5, 2.0, 0.25];
    let noise_vals = [-1.0f32, 0.5, 0.0, -0.75];
    let to_bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect()
    };
    let start_b = to_bf16(&start_vals);
    let noise_b = to_bf16(&noise_vals);

    assert_eq!(noise_start_latent_bf16(&start_b, &noise_b, 0.0).unwrap(), start_b);
    assert_eq!(noise_start_latent_bf16(&start_b, &noise_b, 1.0).unwrap(), noise_b);

    let mixed_b = noise_start_latent_bf16(&start_b, &noise_b, 0.6).unwrap();
    let mixed_f32_b = noise_start_latent_f32_to_bf16(&start_vals, &noise_b, 0.6).unwrap();
    assert_eq!(mixed_b, mixed_f32_b);
    for (i, &chunk) in mixed_b.as_chunks::<2>().0.iter().enumerate() {
        let got = bf16_bits_to_f32(u16::from_le_bytes(chunk));
        let expected = bf16_bits_to_f32(f32_to_bf16_bits(
            0.4f32 * start_vals[i] + 0.6f32 * noise_vals[i],
        ));
        assert_eq!(got, expected, "mismatch at elem {i}");
    }
}

#[test]
fn turbo_lora_target_refuses_klein_and_accepts_dev() {
    assert!(validate_turbo_lora_target(&Flux2Config::klein_9b()).is_err());
    assert!(validate_turbo_lora_target(&Flux2Config::klein_4b()).is_err());
    assert!(validate_turbo_lora_target(&Flux2Config::dev()).is_ok());
}

#[test]
fn quantized_embedders_manifest_marks_embedders_and_modulations_quantizable() {
    let model = Flux2Model::dev();
    let expected = model.expected_tensors();

    for key in [
        "context_embedder.weight",
        "double_stream_modulation_img.linear.weight",
        "double_stream_modulation_txt.linear.weight",
        "single_stream_modulation.linear.weight",
        "norm_out.linear.weight",
    ] {
        let entry = expected
            .iter()
            .find(|t| t.key == key)
            .unwrap_or_else(|| panic!("missing expected tensor {key}"));
        assert!(
            entry.quantizable,
            "FLUX.2 {key} must accept quantized checkpoints (e.g. flux-2-dev@0.1.0 Int8ConvRot)"
        );
    }
}

#[test]
fn synthetic_bf16_weights_pack_all_variants_cleanly() {
    for (config, expected_blocks, expected_tensors) in [
        (Flux2Config::klein_4b(), 25, 9 + 5 * 16 + 20 * 4),
        (Flux2Config::klein_9b(), 32, 9 + 8 * 16 + 24 * 4),
        (Flux2Config::dev(), 56, 331),
    ] {
        let weights = CheckpointResolver::synthetic_bf16(&Flux2Model::new(config)).unwrap();
        assert_eq!(weights.blocks.len(), expected_blocks);
        assert_eq!(weights.total_tensors, expected_tensors);
        assert_eq!(weights.pinned.aligned_bytes % 256, 0);
        for b in &weights.blocks {
            assert_eq!(b.aligned_bytes % 256, 0);
        }
    }
}

#[test]
fn synthetic_int8_convrot_cuts_stored_weight_bytes_by_nearly_half() {
    let model = Flux2Model::klein_4b();
    let bf16 = CheckpointResolver::synthetic_bf16(&model).unwrap();
    let int8 = CheckpointResolver::synthetic_int8_convrot(&model).unwrap();
    assert_eq!(int8.blocks.len(), 25);
    assert_eq!(int8.dominant_lane, QuantLane::Int8ConvRot);
    assert!(int8.total_stored_bytes * 2 < bf16.total_stored_bytes * 11 / 10);
    for b in &int8.blocks {
        assert_eq!(b.aligned_bytes % 256, 0);
    }
}

// ============================================================================
// 2. Pure-Rust Independent Eager Reference vs `strassen::author::Net` Parity
// ============================================================================

fn tiny_parity_config(guidance_embeds: bool, num_layers: usize, num_single_layers: usize) -> Flux2Config {
    Flux2Config {
        variant: Flux2Variant::Custom,
        in_channels: 8,
        out_channels: 8,
        num_attention_heads: 2,
        attention_head_dim: 8,
        num_layers,
        num_single_layers,
        joint_attention_dim: 12,
        timestep_embed_dim: 8,
        mlp_ratio: 2,
        guidance_embeds,
    }
}

fn ref_linear(x: &[f32], w: &[f32], rows: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_f];
    for r in 0..rows {
        for c in 0..out_f {
            let mut acc = 0.0_f32;
            for k in 0..in_f {
                acc += x[r * in_f + k] * w[c * in_f + k];
            }
            out[r * out_f + c] = acc;
        }
    }
    out
}

fn ref_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0_f32 + (-v).exp())).collect()
}

fn ref_ln_modulate(x: &[f32], shift: &[f32], scale: &[f32], seq: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq * d];
    for s in 0..seq {
        let base = s * d;
        let mean: f32 = x[base..base + d].iter().sum::<f32>() / (d as f32);
        let var: f32 =
            x[base..base + d].iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv_std = 1.0_f32 / (var + eps).sqrt();
        for c in 0..d {
            let ln = (x[base + c] - mean) * inv_std;
            out[base + c] = ln * (1.0_f32 + scale[c]) + shift[c];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_head_rmsnorm_rope(
    x: &[f32],
    w: &[f32],
    cos: &[f32],
    sin: &[f32],
    seq: usize,
    heads: usize,
    hd: usize,
    eps: f32,
) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0.0_f32; seq * heads * hd];
    let mut normed = vec![0.0_f32; hd];
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * hd;
            let sq: f32 = x[base..base + hd].iter().map(|&v| v * v).sum();
            let inv = 1.0_f32 / (sq / (hd as f32) + eps).sqrt();
            for d in 0..hd {
                normed[d] = x[base + d] * inv * w[d];
            }
            for i in 0..half {
                let cv = cos[s * half + i];
                let sv = sin[s * half + i];
                out[base + 2 * i] = normed[2 * i] * cv - normed[2 * i + 1] * sv;
                out[base + 2 * i + 1] = normed[2 * i] * sv + normed[2 * i + 1] * cv;
            }
        }
    }
    out
}

fn ref_sdpa(q: &[f32], k: &[f32], v: &[f32], seq: usize, heads: usize, hd: usize) -> Vec<f32> {
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let mut out = vec![0.0_f32; seq * heads * hd];
    let mut scores = vec![0.0_f32; seq];
    for h in 0..heads {
        for qi in 0..seq {
            let qb = (qi * heads + h) * hd;
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq {
                let kb = (ki * heads + h) * hd;
                let dot: f32 = (0..hd).map(|d| q[qb + d] * k[kb + d]).sum();
                scores[ki] = dot * scale;
                max_s = max_s.max(scores[ki]);
            }
            let mut sum_e = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0_f32;
                for ki in 0..seq {
                    acc += (scores[ki] / sum_e) * v[(ki * heads + h) * hd + d];
                }
                out[qb + d] = acc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_flux2_forward(
    w: &BTreeMap<String, Vec<f32>>,
    cfg: &Flux2Config,
    latent: &[f32],
    text: &[f32],
    t_sin: &[f32],
    g_sin: Option<&[f32]>,
    ref_latents: Option<&[f32]>,
    cos_joint: &[f32],
    sin_joint: &[f32],
) -> Vec<f32> {
    let d = cfg.hidden_dim() as usize;
    let h = cfg.num_attention_heads as usize;
    let hd = cfg.attention_head_dim as usize;
    let half = hd / 2;
    let ff = cfg.ff_inner_dim() as usize;
    let td = cfg.timestep_embed_dim as usize;
    let target_img_tokens = latent.len() / (cfg.in_channels as usize);
    let txt_tokens = text.len() / (cfg.joint_attention_dim as usize);
    let ref_tokens = ref_latents.map_or(0, |r| r.len() / (cfg.in_channels as usize));
    let total_img_tokens = target_img_tokens + ref_tokens;
    let s_total = txt_tokens + total_img_tokens;

    let t1 = ref_silu(&ref_linear(t_sin, &w["time_guidance_embed.timestep_embedder.linear_1.weight"], 1, td, d));
    let mut temb = ref_linear(&t1, &w["time_guidance_embed.timestep_embedder.linear_2.weight"], 1, d, d);
    if let Some(gs) = g_sin {
        let g1 = ref_silu(&ref_linear(gs, &w["time_guidance_embed.guidance_embedder.linear_1.weight"], 1, td, d));
        let ge = ref_linear(&g1, &w["time_guidance_embed.guidance_embedder.linear_2.weight"], 1, d, d);
        for (a, b) in temb.iter_mut().zip(ge.iter()) {
            *a += *b;
        }
    }
    let temb_silu = ref_silu(&temb);
    let mod_img = ref_linear(&temb_silu, &w["double_stream_modulation_img.linear.weight"], 1, d, 6 * d);
    let mod_txt = ref_linear(&temb_silu, &w["double_stream_modulation_txt.linear.weight"], 1, d, 6 * d);
    let mod_single = ref_linear(&temb_silu, &w["single_stream_modulation.linear.weight"], 1, d, 3 * d);
    let mod_final = ref_linear(&temb_silu, &w["norm_out.linear.weight"], 1, d, 2 * d);

    let mut txt = ref_linear(text, &w["context_embedder.weight"], txt_tokens, cfg.joint_attention_dim as usize, d);
    let mut img = ref_linear(latent, &w["x_embedder.weight"], target_img_tokens, cfg.in_channels as usize, d);
    if let Some(rl) = ref_latents {
        img.extend_from_slice(&ref_linear(rl, &w["x_embedder.weight"], ref_tokens, cfg.in_channels as usize, d));
    }

    let cos_txt = &cos_joint[0..txt_tokens * half];
    let sin_txt = &sin_joint[0..txt_tokens * half];
    let cos_img = &cos_joint[txt_tokens * half..s_total * half];
    let sin_img = &sin_joint[txt_tokens * half..s_total * half];

    for i in 0..cfg.num_layers {
        let p = format!("transformer_blocks.{i}");
        let im1 = ref_ln_modulate(&img, &mod_img[0..d], &mod_img[d..2 * d], total_img_tokens, d, FLUX2_NORM_EPS);
        let iq = ref_head_rmsnorm_rope(
            &ref_linear(&im1, &w[&format!("{p}.attn.to_q.weight")], total_img_tokens, d, d),
            &w[&format!("{p}.attn.norm_q.weight")],
            cos_img,
            sin_img,
            total_img_tokens,
            h,
            hd,
            FLUX2_NORM_EPS,
        );
        let ik = ref_head_rmsnorm_rope(
            &ref_linear(&im1, &w[&format!("{p}.attn.to_k.weight")], total_img_tokens, d, d),
            &w[&format!("{p}.attn.norm_k.weight")],
            cos_img,
            sin_img,
            total_img_tokens,
            h,
            hd,
            FLUX2_NORM_EPS,
        );
        let iv = ref_linear(&im1, &w[&format!("{p}.attn.to_v.weight")], total_img_tokens, d, d);

        let tm1 = ref_ln_modulate(&txt, &mod_txt[0..d], &mod_txt[d..2 * d], txt_tokens, d, FLUX2_NORM_EPS);
        let tq = ref_head_rmsnorm_rope(
            &ref_linear(&tm1, &w[&format!("{p}.attn.add_q_proj.weight")], txt_tokens, d, d),
            &w[&format!("{p}.attn.norm_added_q.weight")],
            cos_txt,
            sin_txt,
            txt_tokens,
            h,
            hd,
            FLUX2_NORM_EPS,
        );
        let tk = ref_head_rmsnorm_rope(
            &ref_linear(&tm1, &w[&format!("{p}.attn.add_k_proj.weight")], txt_tokens, d, d),
            &w[&format!("{p}.attn.norm_added_k.weight")],
            cos_txt,
            sin_txt,
            txt_tokens,
            h,
            hd,
            FLUX2_NORM_EPS,
        );
        let tv = ref_linear(&tm1, &w[&format!("{p}.attn.add_v_proj.weight")], txt_tokens, d, d);

        let mut qj = tq;
        qj.extend_from_slice(&iq);
        let mut kj = tk;
        kj.extend_from_slice(&ik);
        let mut vj = tv;
        vj.extend_from_slice(&iv);

        let att = ref_sdpa(&qj, &kj, &vj, s_total, h, hd);
        let att_txt = &att[0..txt_tokens * d];
        let att_img = &att[txt_tokens * d..s_total * d];

        let img_o = ref_linear(att_img, &w[&format!("{p}.attn.to_out.0.weight")], total_img_tokens, d, d);
        let txt_o = ref_linear(att_txt, &w[&format!("{p}.attn.to_add_out.weight")], txt_tokens, d, d);
        for s in 0..total_img_tokens {
            for c in 0..d {
                img[s * d + c] += mod_img[2 * d + c] * img_o[s * d + c];
            }
        }
        for s in 0..txt_tokens {
            for c in 0..d {
                txt[s * d + c] += mod_txt[2 * d + c] * txt_o[s * d + c];
            }
        }

        let im2 = ref_ln_modulate(&img, &mod_img[3 * d..4 * d], &mod_img[4 * d..5 * d], total_img_tokens, d, FLUX2_NORM_EPS);
        let hi = ref_linear(&im2, &w[&format!("{p}.ff.linear_in.weight")], total_img_tokens, d, 2 * ff);
        let mut act_i = vec![0.0_f32; total_img_tokens * ff];
        for s in 0..total_img_tokens {
            for c in 0..ff {
                let g = hi[s * 2 * ff + c];
                let u = hi[s * 2 * ff + ff + c];
                act_i[s * ff + c] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let mlp_i = ref_linear(&act_i, &w[&format!("{p}.ff.linear_out.weight")], total_img_tokens, ff, d);
        for s in 0..total_img_tokens {
            for c in 0..d {
                img[s * d + c] += mod_img[5 * d + c] * mlp_i[s * d + c];
            }
        }

        let tm2 = ref_ln_modulate(&txt, &mod_txt[3 * d..4 * d], &mod_txt[4 * d..5 * d], txt_tokens, d, FLUX2_NORM_EPS);
        let ht = ref_linear(&tm2, &w[&format!("{p}.ff_context.linear_in.weight")], txt_tokens, d, 2 * ff);
        let mut act_t = vec![0.0_f32; txt_tokens * ff];
        for s in 0..txt_tokens {
            for c in 0..ff {
                let g = ht[s * 2 * ff + c];
                let u = ht[s * 2 * ff + ff + c];
                act_t[s * ff + c] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let mlp_t = ref_linear(&act_t, &w[&format!("{p}.ff_context.linear_out.weight")], txt_tokens, ff, d);
        for s in 0..txt_tokens {
            for c in 0..d {
                txt[s * d + c] += mod_txt[5 * d + c] * mlp_t[s * d + c];
            }
        }
    }

    let mut joint = txt;
    joint.extend_from_slice(&img);

    for i in 0..cfg.num_single_layers {
        let p = format!("single_transformer_blocks.{i}");
        let nm = ref_ln_modulate(&joint, &mod_single[0..d], &mod_single[d..2 * d], s_total, d, FLUX2_NORM_EPS);
        let fused = ref_linear(&nm, &w[&format!("{p}.attn.to_qkv_mlp_proj.weight")], s_total, d, 3 * d + 2 * ff);
        let mut q_raw = Vec::with_capacity(s_total * d);
        let mut k_raw = Vec::with_capacity(s_total * d);
        let mut v = Vec::with_capacity(s_total * d);
        let mut mlp_act = Vec::with_capacity(s_total * ff);
        let stride = 3 * d + 2 * ff;
        for s in 0..s_total {
            let row = &fused[s * stride..(s + 1) * stride];
            q_raw.extend_from_slice(&row[0..d]);
            k_raw.extend_from_slice(&row[d..2 * d]);
            v.extend_from_slice(&row[2 * d..3 * d]);
            for c in 0..ff {
                let g = row[3 * d + c];
                let u = row[3 * d + ff + c];
                mlp_act.push((g / (1.0 + (-g).exp())) * u);
            }
        }
        let q = ref_head_rmsnorm_rope(
            &q_raw,
            &w[&format!("{p}.attn.norm_q.weight")],
            cos_joint,
            sin_joint,
            s_total,
            h,
            hd,
            FLUX2_NORM_EPS,
        );
        let k = ref_head_rmsnorm_rope(
            &k_raw,
            &w[&format!("{p}.attn.norm_k.weight")],
            cos_joint,
            sin_joint,
            s_total,
            h,
            hd,
            FLUX2_NORM_EPS,
        );
        let att = ref_sdpa(&q, &k, &v, s_total, h, hd);
        let mut cat = Vec::with_capacity(s_total * (d + ff));
        for s in 0..s_total {
            cat.extend_from_slice(&att[s * d..(s + 1) * d]);
            cat.extend_from_slice(&mlp_act[s * ff..(s + 1) * ff]);
        }
        let proj = ref_linear(&cat, &w[&format!("{p}.attn.to_out.weight")], s_total, d + ff, d);
        for s in 0..s_total {
            for c in 0..d {
                joint[s * d + c] += mod_single[2 * d + c] * proj[s * d + c];
            }
        }
    }

    // Final head: AdaLayerNormContinuous order is `(scale, shift)` strictly over target slice.
    let target_img = &joint[txt_tokens * d..(txt_tokens + target_img_tokens) * d];
    let final_mod = ref_ln_modulate(
        target_img,
        &mod_final[d..2 * d],
        &mod_final[0..d],
        target_img_tokens,
        d,
        FLUX2_NORM_EPS,
    );
    ref_linear(&final_mod, &w["proj_out.weight"], target_img_tokens, d, cfg.out_channels as usize)
}

fn synthetic_f32_weight_map(cfg: &Flux2Config, seed: u64) -> BTreeMap<String, Vec<f32>> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg).unwrap();
    tensors
        .iter()
        .enumerate()
        .map(|(t_idx, exp)| {
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            (exp.key.clone(), synthetic_tensor_values(&exp.key, t_idx, numel, seed))
        })
        .collect()
}

#[test]
fn author_forward_matches_independent_eager_reference_for_dev_klein_and_multi_ref() {
    for guidance_embeds in [true, false] {
        for ref_grids in [&[][..], &[(1u32, 2u32), (1u32, 1u32)][..]] {
            let cfg = tiny_parity_config(guidance_embeds, 2, 2);
            let (rows, cols) = (2u32, 2u32);
            let img_tokens = (rows * cols) as usize;
            let txt_tokens = 3usize;
            let ref_tokens: usize = ref_grids.iter().map(|&(r, c)| (r * c) as usize).sum();
            let hd = cfg.attention_head_dim as usize;

            let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
            let resolver =
                populate_synthetic_flux2_weights(&cfg, 19, DType::F32, &mut backend).unwrap();
            let ref_weights = synthetic_f32_weight_map(&cfg, 19);

            let latent: Vec<f32> = (0..img_tokens * (cfg.in_channels as usize))
                .map(|i| ((i as f32) * 0.13).sin() * 0.5)
                .collect();
            let text: Vec<f32> = (0..txt_tokens * (cfg.joint_attention_dim as usize))
                .map(|i| ((i as f32) * 0.07).cos() * 0.4)
                .collect();
            let ref_lat: Option<Vec<f32>> = (ref_tokens > 0).then(|| {
                (0..ref_tokens * (cfg.in_channels as usize))
                    .map(|i| ((i as f32) * 0.19).sin() * 0.3)
                    .collect()
            });

            let (cos_f32, sin_f32) = build_flux2_rope_tables_with_references_for_head_dim(
                rows,
                cols,
                txt_tokens as u32,
                ref_grids,
                hd,
            );
            let (cos_bytes, sin_bytes) =
                encode_flux2_rope_tables_f32(rows, cols, txt_tokens as u32, ref_grids, hd).unwrap();

            let td = cfg.timestep_embed_dim as usize;
            let t_sin_bytes = timestep_sinusoidal_bytes(0.75, td, DType::F32).unwrap();
            let g_sin_bytes =
                guidance_embeds.then(|| timestep_sinusoidal_bytes(2.5, td, DType::F32).unwrap());
            let t_sin_f32 = decode_f32_slice(&t_sin_bytes, DType::F32).unwrap();
            let g_sin_f32 = g_sin_bytes
                .as_ref()
                .map(|b| decode_f32_slice(b, DType::F32).unwrap());

            let expected = ref_flux2_forward(
                &ref_weights,
                &cfg,
                &latent,
                &text,
                &t_sin_f32,
                g_sin_f32.as_deref(),
                ref_lat.as_deref(),
                &cos_f32,
                &sin_f32,
            );

            let graph = record_flux2_graph(
                &cfg,
                img_tokens,
                txt_tokens,
                ref_tokens,
                guidance_embeds,
                DType::F32,
                &resolver,
            )
            .unwrap();
            assert_eq!(graph.blocks.len(), cfg.total_blocks());
            let budget = HardwareBudget {
                usable_vram_bytes: 256 * MIB,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 5.0,
            };
            let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
            verify_schedule(&graph, ladder.primary().unwrap()).unwrap();

            let mut ordered = vec![
                encode_f32_slice(&latent, DType::F32).unwrap(),
                encode_f32_slice(&text, DType::F32).unwrap(),
                t_sin_bytes,
            ];
            if let Some(gb) = g_sin_bytes {
                ordered.push(gb);
            }
            ordered.push(cos_bytes);
            ordered.push(sin_bytes);
            if let Some(ref rl) = ref_lat {
                ordered.push(encode_f32_slice(rl, DType::F32).unwrap());
            }
            let mut inputs = BTreeMap::new();
            for (&vid, b) in graph.inputs.iter().zip(ordered) {
                inputs.insert(vid, b);
            }
            let (out, receipt) =
                OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
            assert_eq!(out.allocations_during_run, 0);
            assert_eq!(receipt.winning_mode, ResidencyMode::FullResident);
            let actual = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();

            let max_err = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "guidance_embeds={guidance_embeds} ref_tokens={ref_tokens}: author forward diverged from eager ref (max_err={max_err})"
            );
        }
    }
}

#[test]
fn single_projection_shape_mismatch_refuses_at_record_time_before_launch() {
    let cfg = tiny_parity_config(true, 1, 1);
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let mut resolver =
        populate_synthetic_flux2_weights(&cfg, 7, DType::F32, &mut backend).unwrap();
    let d = cfg.hidden_dim() as usize;
    resolver
        .insert_shaped(
            "model",
            "transformer_blocks.0.attn.to_q.weight",
            vec![d, d / 2],
            WeightEncoding::F32,
        )
        .unwrap();

    let err = record_flux2_graph(&cfg, 4, 2, 0, true, DType::F32, &resolver)
        .expect_err("corrupted projection shape must refuse during Net::record");
    assert!(matches!(
        err,
        AuthorError::WeightShapeMismatch {
            ref key,
            ref expected,
            ref actual,
            ..
        } if key == "transformer_blocks.0.attn.to_q.weight"
            && expected == &[d, d]
            && actual == &[d, d / 2]
    ));
}

// ============================================================================
// 3. `run_diffusion_loop` + `LocalComputeHost<CudaExecBackend>` Proof Tests:
//    Determinism, Warm 0 B Pinned Movement, Tight-VRAM Streaming Parity,
//    Unplanned-Alloc Negative Control, CFG, and Cooperative Cancellation
// ============================================================================

struct CancelAfterStepsCallbacks {
    cancel_after: usize,
    cancel: Arc<AtomicBool>,
    steps_seen: usize,
}

impl RunCallbacks for CancelAfterStepsCallbacks {
    fn on_progress(&mut self, step: usize, _total_steps: usize, _sigma: f64) {
        self.steps_seen = step;
        if step >= self.cancel_after {
            self.cancel.store(true, Ordering::Release);
        }
    }

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

#[test]
fn author_diffusion_loop_determinism_warm_zero_movement_tight_vram_streaming_and_cancellation() {
    // 2 double blocks + 4 single blocks = 6 streamed blocks + pinned shared.
    // FullResident = arena(2 MiB) + pinned(2 MiB) + 6 * 2 MiB = 16 MiB.
    // Tight 12 MiB cap forces PartialResidentPin / streaming and must match FullResident bit-for-bit!
    let cfg = tiny_parity_config(true, 2, 4);
    let (rows, cols) = (2u32, 2u32);
    let img_tokens = (rows * cols) as usize;
    let txt_tokens = 2usize;
    let hd = cfg.attention_head_dim as usize;
    let (cos_bytes, sin_bytes) =
        encode_flux2_rope_tables_f32(rows, cols, txt_tokens as u32, &[], hd).unwrap();
    let text_bytes = encode_f32_slice(
        &vec![0.08_f32; txt_tokens * (cfg.joint_attention_dim as usize)],
        DType::Bf16,
    )
    .unwrap();

    let mut backend_full = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver =
        populate_synthetic_flux2_weights(&cfg, 31, DType::Bf16, &mut backend_full).unwrap();

    let open_budget = HardwareBudget {
        usable_vram_bytes: 256 * MIB,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 3,
        block_compute_ms_hint: 5.0,
    };
    let sigmas = flux2_schedule(3, img_tokens, None);
    let sched = DenoiseSchedule {
        schedule: TimestepSchedule::from_sigmas(sigmas).unwrap(),
        integrator: strassen::author::DenoiseIntegrator::FlowMatchEuler,
    };
    let run_cfg = DiffusionRunConfig::new([img_tokens, cfg.in_channels as usize], DType::Bf16, 42, 3, open_budget)
        .with_schedule(sched.clone());

    // 1. Cold run: uploads pinned weights once, 0 unplanned allocs, FullResident.
    let mut noop = NoopCallbacks::new();
    let run1 = run_flux2_diffusion_loop(
        &cfg,
        &run_cfg,
        txt_tokens,
        &text_bytes,
        None,
        Some(2.5),
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut backend_full,
        &mut noop,
    )
    .expect("cold FullResident diffusion loop");
    assert_eq!(run1.steps_completed, 3);
    assert_eq!(run1.total_allocations_during_run, 0);
    assert!(run1.residency_modes.iter().all(|&m| m == ResidencyMode::FullResident));
    assert!(backend_full.stats().pinned_bytes_uploaded_total > 0);
    let pinned_after_cold = backend_full.stats().pinned_bytes_uploaded_total;

    // 2. Warm second request on exact same backend: 0 B pinned movement & bit-identical output!
    let run2 = run_flux2_diffusion_loop(
        &cfg,
        &run_cfg,
        txt_tokens,
        &text_bytes,
        None,
        Some(2.5),
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut backend_full,
        &mut noop,
    )
    .expect("warm FullResident diffusion loop");
    assert_eq!(run2.latent_bytes, run1.latent_bytes, "warm run must be deterministic & bit-identical");
    assert_eq!(run2.total_allocations_during_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_total, pinned_after_cold);
    assert!(backend_full.stats().warm_prepare_hits >= 5);

    // 3. Tight-VRAM streaming cap (12 MiB < 16 MiB FullResident) -> PartialResidentPin / streaming,
    //    0 unplanned allocs, bit-identical vs FullResident!
    let tight_budget = HardwareBudget {
        usable_vram_bytes: 6 * VMM_PAGE_GRANULARITY_BYTES,
        vram_cap_bytes: Some(6 * VMM_PAGE_GRANULARITY_BYTES),
        pcie_h2d_gbps: 25.0,
        steps: 3,
        block_compute_ms_hint: 5.0,
    };
    let tight_cfg = DiffusionRunConfig::new([img_tokens, cfg.in_channels as usize], DType::Bf16, 42, 3, tight_budget)
        .with_schedule(sched.clone());
    let mut backend_tight = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_flux2_weights(&cfg, 31, DType::Bf16, &mut backend_tight).unwrap();
    let run_tight = run_flux2_diffusion_loop(
        &cfg,
        &tight_cfg,
        txt_tokens,
        &text_bytes,
        None,
        Some(2.5),
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut backend_tight,
        &mut noop,
    )
    .expect("tight-VRAM streaming diffusion loop");
    assert_eq!(run_tight.total_allocations_during_run, 0);
    assert!(
        run_tight.residency_modes.iter().all(|&m| m != ResidencyMode::FullResident),
        "12 MiB cap over 6 blocks must select non-FullResident streaming mode, got {:?}",
        run_tight.residency_modes
    );
    assert_eq!(
        run_tight.latent_bytes, run1.latent_bytes,
        "tight-VRAM streaming must match FullResident bit-for-bit"
    );

    // 4. Injected OOM step-down from FullResident -> drains cleanly, steps down, bit-identical!
    let mut backend_oom = CudaExecBackend::with_config(
        Engine::cpu(SmArch::Sm120),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(6 * VMM_PAGE_GRANULARITY_BYTES),
        },
    );
    let _ = populate_synthetic_flux2_weights(&cfg, 31, DType::Bf16, &mut backend_oom).unwrap();
    let run_oom = run_flux2_diffusion_loop(
        &cfg,
        &run_cfg,
        txt_tokens,
        &text_bytes,
        None,
        Some(2.5),
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut backend_oom,
        &mut noop,
    )
    .expect("OOM step-down diffusion loop");
    assert!(run_oom.step_downs_total >= 3);
    assert!(backend_oom.stats().drain_count >= 1);
    assert_eq!(run_oom.total_allocations_during_run, 0);
    assert_eq!(run_oom.latent_bytes, run1.latent_bytes);

    // 5. Cooperative cancellation stops cleanly after step 1.
    let mut cancel_cb = CancelAfterStepsCallbacks {
        cancel_after: 1,
        cancel: Arc::new(AtomicBool::new(false)),
        steps_seen: 0,
    };
    let err = run_flux2_diffusion_loop(
        &cfg,
        &run_cfg,
        txt_tokens,
        &text_bytes,
        None,
        Some(2.5),
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut backend_full,
        &mut cancel_cb,
    )
    .expect_err("cancelled diffusion loop must abort");
    assert!(matches!(err, AuthorError::Cancelled));
    assert_eq!(cancel_cb.steps_seen, 1);

    // 6. Negative control: injected unplanned allocation after Ready MUST fail loudly!
    let mut backend_bad = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_flux2_weights(&cfg, 31, DType::Bf16, &mut backend_bad).unwrap();
    backend_bad.inject_unplanned_alloc_at_node = Some(NodeId(0));
    let bad_err = run_flux2_diffusion_loop(
        &cfg,
        &run_cfg,
        txt_tokens,
        &text_bytes,
        None,
        Some(2.5),
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut backend_bad,
        &mut noop,
    )
    .expect_err("unplanned allocation after Ready must fail loudly");
    assert!(matches!(bad_err, AuthorError::Exec(ExecError::UnplannedAllocation { count: 1 })));
}

#[test]
fn local_compute_host_caches_plan_and_klein_base_cfg_blends_uncond_and_cond() {
    let cfg = tiny_parity_config(false, 1, 1);
    let (rows, cols) = (2u32, 2u32);
    let img_tokens = (rows * cols) as usize;
    let txt_tokens = 2usize;
    let hd = cfg.attention_head_dim as usize;
    let td = cfg.timestep_embed_dim as usize;

    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver = populate_synthetic_flux2_weights(&cfg, 55, DType::F32, &mut backend).unwrap();
    let (cos_bytes, sin_bytes) =
        encode_flux2_rope_tables_f32(rows, cols, txt_tokens as u32, &[], hd).unwrap();
    let cond_txt = encode_f32_slice(
        &vec![0.2_f32; txt_tokens * (cfg.joint_attention_dim as usize)],
        DType::F32,
    )
    .unwrap();
    let uncond_txt = encode_f32_slice(
        &vec![-0.1_f32; txt_tokens * (cfg.joint_attention_dim as usize)],
        DType::F32,
    )
    .unwrap();

    // 1. LocalComputeHost plan cache hit & 0 B warm pinned movement via Request::compute.
    let budget = HardwareBudget {
        usable_vram_bytes: 128 * MIB,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    };
    let spec = RequestSpec::new(1, OperationId::new("flux-2", "step"), budget);
    let mut host = LocalComputeHost::new(spec, backend);
    let descs = [
        ("latent", TensorDesc::contiguous(vec![img_tokens, cfg.in_channels as usize], DType::F32)),
        ("text_embeds", TensorDesc::contiguous(vec![txt_tokens, cfg.joint_attention_dim as usize], DType::F32)),
        ("t_sin", TensorDesc::contiguous(vec![1, td], DType::F32)),
        ("cos_joint", TensorDesc::contiguous(vec![txt_tokens + img_tokens, hd / 2], DType::F32)),
        ("sin_joint", TensorDesc::contiguous(vec![txt_tokens + img_tokens, hd / 2], DType::F32)),
    ];
    let lat_b = encode_f32_slice(&vec![0.3_f32; img_tokens * (cfg.in_channels as usize)], DType::F32).unwrap();
    let t_b = timestep_sinusoidal_bytes(1.0, td, DType::F32).unwrap();
    let ins = vec![lat_b.clone(), cond_txt.clone(), t_b.clone(), cos_bytes.clone(), sin_bytes.clone()];
    let (out1, out2) = {
        let mut req = Request::new(&mut host);
        let o1 = req
            .compute(&descs, &ins, &resolver, |net, v| {
                flux2_forward(net, &cfg, v[0], v[1], v[2], None, v[3], v[4], None)
            })
            .unwrap();
        let o2 = req
            .compute(&descs, &ins, &resolver, |net, v| {
                flux2_forward(net, &cfg, v[0], v[1], v[2], None, v[3], v[4], None)
            })
            .unwrap();
        (o1, o2)
    };
    assert!(!out1.cache_hit);
    assert!(out2.cache_hit);
    assert_eq!(out1.graph_fingerprint, out2.graph_fingerprint);
    assert_eq!(host.cached_plan_count(), 1);
    assert_eq!(host.backend().stats().pinned_bytes_uploaded_last_run, 0);

    // 2. Klein Base 2-pass CFG (`CfgMode::Sequential`) produces distinct output from guidance=1.0.
    let mut cfg_backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_flux2_weights(&cfg, 55, DType::F32, &mut cfg_backend).unwrap();
    let mut noop = NoopCallbacks::new();
    let base_run = DiffusionRunConfig::new([img_tokens, cfg.in_channels as usize], DType::F32, 9, 2, budget);
    let no_cfg = run_flux2_diffusion_loop(
        &cfg,
        &base_run,
        txt_tokens,
        &cond_txt,
        None,
        None,
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut cfg_backend,
        &mut noop,
    )
    .unwrap();
    let with_cfg = run_flux2_diffusion_loop(
        &cfg,
        &base_run.with_cfg(CfgMode::Sequential { guidance_scale: 4.0 }),
        txt_tokens,
        &cond_txt,
        Some(&uncond_txt),
        None,
        &cos_bytes,
        &sin_bytes,
        None,
        &resolver,
        &mut cfg_backend,
        &mut noop,
    )
    .unwrap();
    assert_eq!(with_cfg.steps_completed, 2);
    assert_eq!(with_cfg.residency_modes.len(), 4, "2 steps * 2 CFG passes = 4 passes");
    assert_ne!(with_cfg.latent_bytes, no_cfg.latent_bytes);
}

// ============================================================================
// 4. Preserved & Extended `Flux2Plugin` Unit & End-to-End Tests
// ============================================================================

#[test]
fn catalog_normalization_preserves_runtime_fields_and_rejects_ambiguous_input() {
    let plugin = Flux2Plugin::new();
    let meta = PrepareMeta::default();
    let prepared = plugin
        .prepare(
            "",
            json!({
                "prompt": "skyline", "width": 1024, "height": 1024, "seed": 42, "batch_size": 1
            }),
            &meta,
        )
        .unwrap();
    let req = prepared.into_request::<NormalizedFlux2Request>().unwrap();
    assert_eq!((req.width, req.height, req.seed, req.num_images), (1024, 1024, 42, 1));
    assert!(plugin.prepare("generate", json!({"width": "bad"}), &meta).is_err());
    for bad in [
        json!({"batch_size": 2, "num_images": 1}),
        json!({"num_images": 0}),
        json!({"batch_size": 17}),
        json!({"num_images": null}),
    ] {
        assert!(plugin.prepare("generate", bad, &meta).is_err());
    }
}

struct SyntheticFlux2TextEncoder {
    seq_len: usize,
    hidden_dim: usize,
}

impl TextEncoderService for SyntheticFlux2TextEncoder {
    fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
        let mut noise = Noise::torch_cpu(req.prompt.len() as u64 ^ 0x55AA);
        let vals = noise.randn_f32(self.seq_len * self.hidden_dim);
        Ok(TextEncodeOutput {
            hidden_states: vals,
            hidden_states_bf16: None,
            shape: vec![self.seq_len, self.hidden_dim],
            attention_mask: None,
            image_pad_mask: None,
            pooled: None,
            token_count: self.seq_len,
        })
    }
}

fn tiny_flux2_config(guidance_embeds: bool) -> Flux2Config {
    Flux2Config {
        variant: Flux2Variant::Custom,
        in_channels: 16,
        out_channels: 16,
        num_layers: 1,
        num_single_layers: 1,
        attention_head_dim: 128,
        num_attention_heads: 1,
        joint_attention_dim: 32,
        timestep_embed_dim: 16,
        mlp_ratio: 2,
        guidance_embeds,
    }
}

fn synthetic_flux2_session(guidance_embeds: bool) -> Flux2Session {
    let cfg = tiny_flux2_config(guidance_embeds);
    let engine = Engine::cpu(SmArch::Sm89);
    Flux2Session::synthetic(engine, cfg, 42, DType::Bf16, false).expect("load synthetic FLUX.2")
}

#[test]
fn prepare_enforces_cm003_recipes_retired_fields_and_unknown_fields() {
    let plugin = Flux2Plugin::new();

    let klein_meta = PrepareMeta {
        variant_name: "flux-2-klein-9b".into(),
        block_count: 32,
        ..PrepareMeta::default()
    };
    let prep = plugin
        .prepare("generate", json!({"prompt": "a red fox"}), &klein_meta)
        .expect("klein generate prepare");
    assert!(!prep.turbo);
    assert_eq!(prep.features["steps"], json!(4));
    assert_eq!(prep.features["guidance_scale"], json!(1.0));
    assert!(prep.lora_activations.is_empty());
    let te = prep.text_pre_encode.as_ref().expect("text_pre_encode");
    assert_eq!(te.layer_indices, vec![8, 17, 26]);
    assert_eq!(te.expected_hidden_dim, Some(12288));

    let prep_ignored = plugin
        .prepare("generate", json!({"prompt": "a red fox", "turbo": false}), &klein_meta)
        .expect("klein turbo=false prepare");
    assert_eq!(prep_ignored.features["steps"], json!(4));
    assert_eq!(prep_ignored.adjustments.len(), 1);
    assert_eq!(prep_ignored.adjustments[0]["field"], json!("turbo"));
    assert_eq!(prep_ignored.adjustments[0]["kind"], json!("ignored"));

    let err = plugin
        .prepare("generate", json!({"prompt": "a red fox", "guidance": 4.0}), &klein_meta)
        .unwrap_err();
    assert!(err.to_string().contains("guidance_embeds=false"));

    let dev_meta = PrepareMeta {
        variant_name: "flux-2-dev".into(),
        block_count: 56,
        ..PrepareMeta::default()
    };
    let dev_turbo = plugin
        .prepare("generate", json!({"prompt": "a skyline"}), &dev_meta)
        .expect("dev turbo prepare");
    assert!(dev_turbo.turbo);
    assert_eq!(dev_turbo.features["steps"], json!(8));
    assert_eq!(dev_turbo.features["guidance_scale"], json!(2.5));
    assert_eq!(dev_turbo.lora_activations.get("turbo_lora"), Some(&1.0));
    let dev_te = dev_turbo.text_pre_encode.as_ref().expect("dev te");
    assert_eq!(dev_te.layer_indices, vec![9, 19, 29]);
    assert_eq!(dev_te.expected_hidden_dim, Some(15360));
    assert!(dev_te.prompt.contains("[SYSTEM_PROMPT]"));

    let dev_base = plugin
        .prepare("generate", json!({"prompt": "a skyline", "turbo": false}), &dev_meta)
        .expect("dev base prepare");
    assert!(!dev_base.turbo);
    assert_eq!(dev_base.features["steps"], json!(28));
    assert_eq!(dev_base.features["guidance_scale"], json!(4.0));
    assert!(dev_base.lora_activations.is_empty());

    assert!(
        plugin
            .prepare("generate", json!({"prompt": "hi", "keep_unchanged": true}), &klein_meta)
            .unwrap_err()
            .to_string()
            .contains("retired")
    );
    assert!(
        plugin
            .prepare("generate", json!({"prompt": "hi", "bogus_flag": 123}), &klein_meta)
            .is_err()
    );

    let single_meta = PrepareMeta {
        single_image_output: true,
        ..klein_meta.clone()
    };
    let err = plugin
        .prepare(
            "generate",
            json!({"width": 64, "height": 64, "steps": 2, "num_images": 2}),
            &single_meta,
        )
        .unwrap_err();
    assert!(err.to_string().contains("single-image output schema"));
    assert!(
        plugin
            .prepare(
                "generate",
                json!({"width": 64, "height": 64, "steps": 2, "num_images": 1}),
                &single_meta,
            )
            .is_ok()
    );

    let mut raw_prep = plugin
        .prepare("generate", json!({"prompt": "restyle", "image": "/etc/passwd"}), &klein_meta)
        .expect("raw path defers to resolve_staged_prepared for input_not_staged");
    let mut poisoned_staged = StagedInputs::new();
    poisoned_staged.insert(ResolvedStagedMedia::from_path(
        "/etc/passwd",
        MediaKind::Image,
        PathBuf::from("/etc/passwd"),
    ));
    let resolve_err = ModelPlugin::resolve_staged_prepared(&plugin, &mut raw_prep, &poisoned_staged)
        .expect_err("unstageable raw path must never resolve");
    assert!(matches!(
        resolve_err,
        ModelError::Schema(SchemaError::UnresolvedStagedMedia { ref field, ref id, .. })
            if field == "image" && id == "/etc/passwd"
    ));
    assert!(matches!(
        plugin
            .prepare(
                "generate",
                json!({"prompt": "restyle", "image": "data:image/png;base64,AAAA"}),
                &klein_meta,
            )
            .unwrap_err(),
        ModelError::Schema(SchemaError::InvalidStagedMediaRef { .. })
    ));
}

#[test]
fn resolve_effective_sampling_falls_back_when_dev_turbo_lora_missing() {
    assert_eq!(
        resolve_flux2_effective_sampling("flux-2-dev", true, 8, 2.5, true),
        (true, 8, 2.5)
    );
    assert_eq!(
        resolve_flux2_effective_sampling("flux-2-dev", true, 8, 2.5, false),
        (false, 28, 4.0)
    );
    assert_eq!(
        resolve_flux2_effective_sampling("flux-2-klein-9b", false, 4, 1.0, false),
        (false, 4, 1.0)
    );
}

#[test]
fn gaussian_latent_bf16_matches_standard_normal_distribution() {
    let elems = 16_384;
    let bytes = gaussian_latent_bf16(42, elems);
    assert_eq!(bytes.len(), elems * 2);
    assert_eq!(bytes, gaussian_latent_bf16(42, elems));
    assert_ne!(bytes, gaussian_latent_bf16(43, elems));

    let vals: Vec<f64> = bf16_bytes_to_f32(&bytes).into_iter().map(f64::from).collect();
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64);
    let std = var.sqrt();
    assert!(mean.abs() < 0.05, "expected N(0,1) mean ~ 0, got {mean}");
    assert!((std - 1.0).abs() < 0.05, "expected N(0,1) std ~ 1, got {std}");
}

#[test]
fn upscale_and_edit_frame_parse_and_validate() {
    let plugin = Flux2Plugin::new();
    let meta = PrepareMeta {
        variant_name: "flux-2-klein-9b".into(),
        ..PrepareMeta::default()
    };

    let mut staged = StagedInputs::new();
    staged.insert(ResolvedStagedMedia::from_path(
        "in0",
        MediaKind::Image,
        PathBuf::from("/tmp/sample.png"),
    ));

    let mut up = plugin
        .prepare("upscale", json!({"image": {"file": "in0"}}), &meta)
        .expect("upscale prepare");
    ModelPlugin::resolve_staged_prepared(&plugin, &mut up, &staged)
        .expect("resolve upscale staged");
    assert_eq!(up.features["upscale"], json!(true));
    assert_eq!(up.features["denoise"], json!(FLUX2_UPSCALE_DEFAULT_DENOISE));
    assert!(up.text_pre_encode.as_ref().unwrap().prompt.contains(UPSCALE_PROMPT));

    let framed = plugin
        .prepare(
            "generate",
            json!({
                "prompt": {
                    "text": "extend <hero> left and right",
                    "references": [{"key": "hero", "type": "image", "file": "in0", "role": "edit"}]
                },
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}
            }),
            &meta,
        )
        .expect("framed prepare");
    assert_eq!(framed.features["edit_preserve"], json!(true));
    assert_eq!(framed.features["edit_frame"]["w"], json!(2.0));

    assert!(
        plugin
            .prepare(
                "generate",
                json!({"prompt": "hi", "edit_frame": {"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                &meta,
            )
            .is_err()
    );
}

#[test]
fn cpu_end_to_end_run_emits_taps_preempts_bit_identically_persists_plans_and_swaps_loras() {
    let plugin = Flux2Plugin::new().with_graphs(false);
    let dev_meta = PrepareMeta {
        variant_name: "flux-2-dev".into(),
        block_count: 2,
        ..PrepareMeta::default()
    };
    let payload = json!({
        "prompt": "a luminous glass orb",
        "width": 64,
        "height": 64,
        "steps": 3,
        "turbo": false,
        "seed": 19,
        "guidance": 2.5,
    });

    let run_once = |with_yield: bool| {
        let sess = synthetic_flux2_session(true);
        let gate = StepYieldGate::new_arc();
        let waiter = if with_yield {
            let handle = gate.request_yield();
            Some(thread::spawn(move || {
                let outcome = handle.wait_until_yielded();
                handle.release_yield();
                outcome
            }))
        } else {
            None
        };

        let mut harness = LocalRunHarness::new()
            .with_text_encoder(SyntheticFlux2TextEncoder { seq_len: 4, hidden_dim: 32 })
            .with_session(Box::new(sess))
            .with_yield_gate(Arc::clone(&gate))
            .with_taps_enabled();
        harness
            .weights
            .insert_resource(ACTIVE_LORA_SLOTS_RESOURCE_KEY, Arc::new(vec!["turbo_lora".to_owned()]));

        let (output, report, emitted) = {
            let mut ctx = harness.ctx().expect("harness ctx");
            let prepared =
                ModelPlugin::prepare(&plugin, "generate", payload.clone(), &dev_meta)
                    .expect("prepare synthetic FLUX.2");
            let out = ModelPlugin::run_prepared(&plugin, &mut ctx, prepared)
                .expect("synthetic FLUX.2 run");
            let report = ctx.oracle_report(plugin.spec().id, "bf16", 19);
            let emitted = ctx.take_emitted_images();
            (out, report, emitted)
        };

        if let Some(t) = waiter {
            let outcome = t.join().unwrap();
            assert!(matches!(
                outcome,
                strassen::YieldWaitOutcome::Yielded { step_idx: 0, .. }
            ));
        }
        assert_eq!(harness.sink.progress_events.len(), 4); // 3 denoise + 1 decode
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].artifact.width, 64);
        assert_eq!(emitted[0].artifact.height, 64);
        (output, report, emitted[0].bytes.clone(), harness)
    };

    let (out_plain, rep_plain, img_plain, mut harness) = run_once(false);
    let (out_yield, rep_yield, img_yield, _) = run_once(true);

    assert!(matches!(out_plain, ModelOutput::Image(ref img) if img.width == 64 && img.height == 64));
    assert!(matches!(out_yield, ModelOutput::Image(ref img) if img.width == 64 && img.height == 64));
    let tap_names: Vec<&str> = rep_plain.taps.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(tap_names, vec!["text.hidden", "v.step0", "latent.final", "image"]);
    assert_eq!(
        rep_plain.taps[0].shape,
        vec![DEFAULT_TEXT_TOKEN_BUDGET as usize, 32],
        "FLUX.2 text embeddings must be zero-padded to 512 tokens"
    );
    let cmp = compare_against_oracle(&rep_plain, &rep_yield, 0.9999, 60.0).unwrap();
    assert!(cmp.passed, "yield preemption must stay bit-identical: {cmp:?}");
    assert_eq!(img_plain, img_yield, "emitted image must be bit-identical across StepYieldGate yield");

    // Second warm run on the exact same session persists compiled PlanLadder & moves 0 B pinned!
    let (rep_warm, warm_plans, warm_pinned_last) = {
        let mut ctx = harness.ctx().unwrap();
        let prepared = ModelPlugin::prepare(&plugin, "generate", payload.clone(), &dev_meta).unwrap();
        let _ = ModelPlugin::run_prepared(&plugin, &mut ctx, prepared).unwrap();
        let rep = ctx.oracle_report(plugin.spec().id, "bf16", 19);
        let sess = ctx.session_as_mut::<Flux2Session>().unwrap();
        (rep, sess.cached_plan_count(), sess.backend().stats().pinned_bytes_uploaded_last_run)
    };
    assert!(warm_plans >= 1);
    assert_eq!(warm_pinned_last, 0, "warm second run must move 0 B for pinned weights");
    assert!(compare_against_oracle(&rep_plain, &rep_warm, 0.9999, 60.0).unwrap().passed);

    // Hot-swapping a LoRA invalidates cached weights and measurably changes step-0 velocity.
    let cfg = tiny_flux2_config(true);
    let lora_delta = LoraLayerDelta::new(
        "proj_out",
        cfg.hidden_dim() as usize,
        cfg.out_channels as usize,
        2,
        4.0,
        vec![0.5_f32; 2 * (cfg.hidden_dim() as usize)],
        vec![0.5_f32; (cfg.out_channels as usize) * 2],
        None,
        LoraFormat::DiffusersLora,
    )
    .unwrap();
    let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "test-flux2-lora",
        LoraFormat::DiffusersLora,
        1.0,
        vec![lora_delta],
    )));
    let rep_lora = {
        let mut ctx = harness.ctx().unwrap();
        ctx.session_as_mut::<Flux2Session>().unwrap().set_loras(lora_set).unwrap();
        let prepared = ModelPlugin::prepare(&plugin, "generate", payload.clone(), &dev_meta).unwrap();
        let _ = ModelPlugin::run_prepared(&plugin, &mut ctx, prepared).unwrap();
        ctx.oracle_report(plugin.spec().id, "bf16", 19)
    };
    assert_ne!(
        rep_lora.taps[1].sketch, rep_plain.taps[1].sketch,
        "LoRA hot-swap must measurably change step-0 velocity output"
    );

    // Cooperative cancellation aborts cleanly.
    harness.cancel.store(true, Ordering::Release);
    {
        let mut ctx = harness.ctx().unwrap();
        let prepared = ModelPlugin::prepare(&plugin, "generate", payload, &dev_meta).unwrap();
        let cancel_err = ModelPlugin::run_prepared(&plugin, &mut ctx, prepared).unwrap_err();
        assert!(matches!(cancel_err, ModelError::Cancelled));
    }
}

#[test]
fn text_encode_requests_512_pad_multiple_and_initial_noise_is_torch_cpu() {
    for variant in [Flux2Variant::Dev, Flux2Variant::Klein9B, Flux2Variant::Klein4B] {
        let te = flux2_text_encode_request("a red fox", variant, None);
        assert_eq!(te.max_tokens, DEFAULT_TEXT_TOKEN_BUDGET as usize);
        assert_eq!(te.pad_multiple, Some(DEFAULT_TEXT_TOKEN_BUDGET as usize));
    }

    assert_eq!(
        gaussian_latent_bf16(42, 32),
        f32_to_bf16_bytes(&Noise::torch_cpu(42).randn_f32(32)),
    );
}
