//! First-party conversion definitions for the hidream_o1 package.

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "bf16",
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
        name: "bf16",
        lane: "bf16",
        module: "hidream_o1.quantize",
        export: "BF16",
        fingerprint: "sha256:41f57e63a8b54cb37918725a0a6427012c71a0e9a19c5605f3aa15f802685383",
        calibrate: None,
        model_class: "HiDreamO1",
        component_use: &[
            ("generate", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "bf16",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "hidream_o1.quantize",
        export: "INT8",
        fingerprint: "sha256:9c204628d1bf41068259029c4625e52f0019b7d70a604541a970360a0d55e142",
        calibrate: None,
        model_class: "HiDreamO1",
        component_use: &[
            ("generate", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.language_model.layers.*.self_attn.[qk]_proj.weight", "model.model.language_model.layers.*.mlp.gate_proj.weight", "model.model.language_model.layers.*.mlp.up_proj.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
