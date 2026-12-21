//! First-party conversion definitions for the anima package.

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
        module: "anima",
        export: "FP8",
        fingerprint: "sha256:21f31dbda0a9da110d6dad86ef394ce8cdaa22d162ed6bc0b8ca38591af6c72d",
        calibrate: None,
        model_class: "AnimaModel",
        component_use: &[
            ("latents", &["vae"]),
            ("render", &["text_conditioner", "text_encoder", "transformer", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer"],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "anima",
        export: "INT8",
        fingerprint: "sha256:ec83b781c9bf0690c27fb502530a8c04fd59f41bdc53791f50d2d53c115226a2",
        calibrate: None,
        model_class: "AnimaModel",
        component_use: &[
            ("latents", &["vae"]),
            ("render", &["text_conditioner", "text_encoder", "transformer", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn[12].to_[qkv].weight", "transformer.transformer_blocks.*.attn[12].to_out.0.weight", "transformer.transformer_blocks.*.ff.net.*weight", "text_encoder.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
