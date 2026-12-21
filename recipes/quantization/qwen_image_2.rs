//! First-party conversion definitions for the qwen_image_2 package.

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QuantizeInput};

const QUANTIZE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "source",
        kind: SlotKind::Weights,
        required: true,
        class: Some("Model"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        class: Some("QwenImage21Model"),
        components: &["text_encoder", "transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "svdq-nvfp4",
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
    .with_slots(QUANTIZE_SLOTS)
    .with_module("cozy_runtime.derive.recipes")
    .with_export("quantize_calibrated")
    .with_memoize(false, &[])
    .with_result_json(MODEL_RESULT_JSON)
    .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS);

pub(super) const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "qwen_image_2.quantize",
        export: "INT8",
        fingerprint: "sha256:d589f0eec53010fbf2be21dc31482a181c04386d203aeeb5f4fef314e589b0d4",
        calibrate: None,
        model_class: "QwenImage21Model",
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.img_mlp.*.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "svdq_nvfp4",
        lane: "svdq-nvfp4",
        module: "qwen_image_2.quantize",
        export: "SVDQ_NVFP4",
        fingerprint: "",
        calibrate: Some("qwen_image_2.quantize:calibrate"),
        model_class: "QwenImage21Model",
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.img_mlp.*.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*", "svdq.nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "qwen_image_2.quantize",
        export: "W4A8",
        fingerprint: "sha256:a7cd0d09bc38560b3c7d8dfc53ccb8fc7f3eeb5657b67145dd646d62aa69f62c",
        calibrate: None,
        model_class: "QwenImage21Model",
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.img_mlp.*.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
