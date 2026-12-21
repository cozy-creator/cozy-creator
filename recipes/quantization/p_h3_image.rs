//! First-party conversion definitions for the p_h3_image package.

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
    WeightsOutputSpec {
        output_id: "nvfp4",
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
        module: "p_h3_image.lanes",
        export: "FP8",
        fingerprint: "sha256:8d46baf07bbbaa9cd14d65bc4f16a051e0fb47bfa9384b04fcbfea1bf84999d1",
        calibrate: None,
        model_class: "PH3Image",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight", "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "prompt_upsampler.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("prompt_upsampler.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "p_h3_image.lanes",
        export: "INT8",
        fingerprint: "sha256:bfc877e45a72f4b9943e0fe8936393e5feefc1c96e1ed7940a236315e99b5302",
        calibrate: None,
        model_class: "PH3Image",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight", "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "prompt_upsampler.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("prompt_upsampler.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "p_h3_image.lanes",
        export: "NVFP4",
        fingerprint: "sha256:1a26132d2b27648d057c57d6e9eef99d9ec91fac818ed733bedc7cb064f5fb95",
        calibrate: None,
        model_class: "PH3Image",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight", "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "prompt_upsampler.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("prompt_upsampler.*", "ggml.q8_0"),
                ("transformer.transformer_blocks.0.ff.net.2.weight", "int8.convrot"),
                ("transformer.transformer_blocks.1.ff.net.2.weight", "int8.convrot"),
                ("transformer.transformer_blocks.2.ff.net.2.weight", "int8.convrot"),
                ("transformer.transformer_blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
