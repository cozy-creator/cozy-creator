//! First-party conversion definitions for the hunyuan_image_3 package.

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "nvfp4",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "w4a8",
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
        name: "int8",
        lane: "int8",
        module: "hunyuan_image_3.quantize",
        export: "INT8",
        fingerprint: "sha256:9f0d0f8772e927848304964f3348e48c550c1fd952b97e29a8d8e6292f4a1c01",
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.layers.*.self_attn.qkv_proj.weight", "model.model.layers.*.self_attn.o_proj.weight", "model.model.layers.*.mlp.shared_mlp.*_proj.weight", "model.model.layers.*.mlp.experts.*.*_proj.weight", "model.lm_head.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "hunyuan_image_3.quantize",
        export: "NVFP4",
        fingerprint: "sha256:4a90d6e095a93e6126c16465cf487779f59d7023c42a3db9d51b2c7c8949e902",
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.layers.*.self_attn.qkv_proj.weight", "model.model.layers.*.self_attn.o_proj.weight", "model.model.layers.*.mlp.shared_mlp.*_proj.weight", "model.model.layers.*.mlp.experts.*.*_proj.weight", "model.lm_head.weight"],
            exclude: &[],
            encodings: &[
                ("model.model.layers.*.mlp.experts.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "hunyuan_image_3.quantize",
        export: "W4A8",
        fingerprint: "sha256:88f4c17a65c1b299272b85f2b67c5c75a8a730b65c38b0a1a5f42228430b8303",
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.layers.*.self_attn.qkv_proj.weight", "model.model.layers.*.self_attn.o_proj.weight", "model.model.layers.*.mlp.shared_mlp.*_proj.weight", "model.model.layers.*.mlp.experts.*.*_proj.weight", "model.lm_head.weight"],
            exclude: &[],
            encodings: &[
                ("model.model.layers.*.mlp.experts.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
