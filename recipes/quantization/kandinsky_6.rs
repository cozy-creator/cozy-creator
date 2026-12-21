//! First-party conversion definitions for the kandinsky_6 package.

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
        module: "kandinsky_6.quantize",
        export: "FP8",
        fingerprint: "sha256:046492f9f7795d687a57e22cc42ed89e2962d984a017452f93d6a33b84f95e66",
        calibrate: None,
        model_class: "Kandinsky6",
        component_use: &[
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_clip", &["text_encoder_2", "tokenizer_2"]),
            ("encode_video", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.visual_transformer_blocks.*.video_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.video_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.video_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.out_layer.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.out_layer.weight", "text_encoder.model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.layers.*.mlp.*_proj.weight"],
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
        module: "kandinsky_6.quantize",
        export: "INT8",
        fingerprint: "sha256:52cb910e0da120e0745a59fd470673ee9d43f52e46c4847c1834d3f3a355a711",
        calibrate: None,
        model_class: "Kandinsky6",
        component_use: &[
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_clip", &["text_encoder_2", "tokenizer_2"]),
            ("encode_video", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.visual_transformer_blocks.*.video_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.video_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.video_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.out_layer.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.out_layer.weight", "text_encoder.model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
