//! First-party conversion definitions for the ideogram_4_6 package.

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "fp8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

pub(super) const QUANTIZE: EntrypointSpec = entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
    .with_slots(QUANTIZE_SOURCE_SLOTS)
    .with_module("cozy_runtime.derive.recipes")
    .with_memoize(false, &[])
    .with_accelerator(false)
    .with_result_json(MODEL_RESULT_JSON)
    .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS);

pub(super) const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "ideogram_4_6_int8",
        lane: "int8",
        module: "ideogram_4_6.quantize",
        export: "IDEOGRAM_4_6_INT8",
        fingerprint: "sha256:6b8e0d8c7f3b5a4e9a1f2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f",
        calibrate: None,
        model_class: "Ideogram46",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer"],
            include: &["transformer.layers.*.attention.to_q.weight", "transformer.layers.*.attention.to_k.weight", "transformer.layers.*.attention.to_v.weight", "transformer.layers.*.attention.to_out.0.weight", "transformer.layers.*.attention.qkv.weight", "transformer.layers.*.attention.o.weight", "transformer.layers.*.feed_forward.w1.weight", "transformer.layers.*.feed_forward.w2.weight", "transformer.layers.*.feed_forward.w3.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "ideogram_4_6_fp8",
        lane: "fp8",
        module: "ideogram_4_6.quantize",
        export: "IDEOGRAM_4_6_FP8",
        fingerprint: "sha256:9c7f1e2d3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d",
        calibrate: None,
        model_class: "Ideogram46",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer"],
            include: &["transformer.layers.*.attention.to_q.weight", "transformer.layers.*.attention.to_k.weight", "transformer.layers.*.attention.to_v.weight", "transformer.layers.*.attention.to_out.0.weight", "transformer.layers.*.attention.qkv.weight", "transformer.layers.*.attention.o.weight", "transformer.layers.*.feed_forward.w1.weight", "transformer.layers.*.feed_forward.w2.weight", "transformer.layers.*.feed_forward.w3.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
