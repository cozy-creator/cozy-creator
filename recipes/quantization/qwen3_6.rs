//! First-party conversion definitions for the qwen3_6 package.

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "q4_k",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "q8_0",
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
        name: "q8_0",
        lane: "q8_0",
        module: "qwen3_6",
        export: "Q8_0",
        fingerprint: "sha256:eeee2d26a862347e194afe9590ab0096d04da5033545ab0e676ec91451aee3dc",
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[
            ("ask", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight", "model.mtp.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "q4_k",
        lane: "q4_k",
        module: "qwen3_6",
        export: "Q4_K",
        fingerprint: "sha256:83f85c044bc851f505900ef730b91067469115e0a053f4d3fa5e95d482092e9d",
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[
            ("ask", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight", "model.mtp.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("model.model.language_model.layers.*.mlp.*", "ggml.q4_k"),
                ("model.mtp.layers.*.mlp.*", "ggml.q4_k"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
