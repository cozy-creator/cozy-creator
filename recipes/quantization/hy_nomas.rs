//! First-party conversion definitions for the hy_nomas package.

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
        name: "int8",
        lane: "int8",
        module: "hy_nomas.quantize",
        export: "INT8",
        fingerprint: "sha256:3a38289fdbb30c4b33ea752f2ea7abe96436cf305e9cf522c1645a67c4c0fb31",
        calibrate: None,
        model_class: "HyNomas",
        component_use: &[
            ("decode_video", &["decoder", "vae"]),
            ("denoise", &["transformer"]),
            ("encode_video", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.double_blocks.*.attn.*_attn_[qkv].weight", "transformer.double_blocks.*.attn.*_attn_proj.weight", "transformer.double_blocks.*.img_mlp.fc*.weight", "transformer.double_blocks.*.txt_mlp.fc*.weight", "transformer.double_blocks.*.*_mod.linear.weight", "text_encoder.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "hy_nomas.quantize",
        export: "FP8",
        fingerprint: "sha256:882c22bd2b4c173ec2ab1ed7b2032683cfe15d1a0181db20ae8f9c05f08a72ca",
        calibrate: None,
        model_class: "HyNomas",
        component_use: &[
            ("decode_video", &["decoder", "vae"]),
            ("denoise", &["transformer"]),
            ("encode_video", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.double_blocks.*.attn.*_attn_[qkv].weight", "transformer.double_blocks.*.attn.*_attn_proj.weight", "transformer.double_blocks.*.img_mlp.fc*.weight", "transformer.double_blocks.*.txt_mlp.fc*.weight", "transformer.double_blocks.*.*_mod.linear.weight", "text_encoder.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
