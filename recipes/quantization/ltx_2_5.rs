//! First-party conversion definitions for the ltx_2_5 package.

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
        name: "enhancer_q8_0",
        lane: "q8_0",
        module: "ltx_2_5.quantize",
        export: "ENHANCER_Q8_0",
        fingerprint: "sha256:35fb0517e3db7fa38de1e38ddfb303e2138e3763902e0b2edd40b32d0eb01893",
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[
            ("ask", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "ltx_2_5.quantize",
        export: "FP8",
        fingerprint: "sha256:05dc1f5134875ecd9283906014d83eec5b26e823a2cb8979863990c2f06b43b6",
        calibrate: None,
        model_class: "Ltx25",
        component_use: &[
            ("canvas", &["audio_vae", "connectors", "transformer", "vae"]),
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["audio_vae", "connectors", "transformer", "vae"]),
            ("encode", &["text_encoder"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_video", &["vae"]),
            ("upscale", &["latent_upsampler", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder", "connectors"],
            include: &["transformer.transformer_blocks.*.to_[qkv].weight", "transformer.transformer_blocks.*.to_out.0.weight", "transformer.transformer_blocks.*ff.net.0.proj.weight", "transformer.transformer_blocks.*ff.net.2.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "connectors.*_connector.transformer_blocks.*.to_[qkv].weight", "connectors.*_connector.transformer_blocks.*.to_out.0.weight", "connectors.*_connector.transformer_blocks.*.ff.net.*.weight"],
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
        module: "ltx_2_5.quantize",
        export: "INT8",
        fingerprint: "sha256:a4ee5db8f86ee308f3c663d88b52a7d033660293764b6e369a0ea877bb4d0b63",
        calibrate: None,
        model_class: "Ltx25",
        component_use: &[
            ("canvas", &["audio_vae", "connectors", "transformer", "vae"]),
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["audio_vae", "connectors", "transformer", "vae"]),
            ("encode", &["text_encoder"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_video", &["vae"]),
            ("upscale", &["latent_upsampler", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder", "connectors"],
            include: &["transformer.transformer_blocks.*.to_[qkv].weight", "transformer.transformer_blocks.*.to_out.0.weight", "transformer.transformer_blocks.*ff.net.0.proj.weight", "transformer.transformer_blocks.*ff.net.2.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "connectors.*_connector.transformer_blocks.*.to_[qkv].weight", "connectors.*_connector.transformer_blocks.*.to_out.0.weight", "connectors.*_connector.transformer_blocks.*.ff.net.*.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
