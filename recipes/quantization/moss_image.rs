//! First-party conversion definitions for the moss_image package.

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
        name: "fp8",
        lane: "fp8",
        module: "moss_image.quantize",
        export: "FP8",
        fingerprint: "sha256:a27d86c60f51e73e1ee0c5a61b347e3e6666ca2f1378ccfc7114b1ff0303a9f1",
        calibrate: None,
        model_class: "MossImage",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.layers.*.proj.*.weight", "text_encoder.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_qkv.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_z.weight", "text_encoder.language_model.layers.*.linear_attn.out_proj.weight", "text_encoder.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "moss_image.quantize",
        export: "INT8",
        fingerprint: "sha256:58114006a1e18a0cefb13cadd9f9dc3b73e82b054055d5b08d8e832ebdb1ea06",
        calibrate: None,
        model_class: "MossImage",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.layers.*.proj.*.weight", "text_encoder.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_qkv.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_z.weight", "text_encoder.language_model.layers.*.linear_attn.out_proj.weight", "text_encoder.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
