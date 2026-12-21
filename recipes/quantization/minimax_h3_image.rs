//! First-party conversion definitions for the minimax_h3_image package.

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
        output_id: "q4_k",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "q8_0",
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
        name: "expander_q8_0",
        lane: "q8_0",
        module: "minimax_h3_image.lanes",
        export: "EXPANDER_Q8_0",
        fingerprint: "sha256:3a9434f0ef680e7c4b3ff5774d885292137bc1b9ad7aaf126e22227147ff05d9",
        calibrate: None,
        model_class: "H3ImagePE",
        component_use: &[
            ("ask", &["model"]),
            ("expand", &["model"]),
            ("residuals", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "expander_q4_k",
        lane: "q4_k",
        module: "minimax_h3_image.lanes",
        export: "EXPANDER_Q4_K",
        fingerprint: "sha256:a5716e2d88870c425238cd2b42245976924049757f7f0106b7d9a9128a8c4700",
        calibrate: None,
        model_class: "H3ImagePE",
        component_use: &[
            ("ask", &["model"]),
            ("expand", &["model"]),
            ("residuals", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("model.model.language_model.layers.*.mlp.*", "ggml.q4_k"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "minimax_h3_image.lanes",
        export: "INT8",
        fingerprint: "sha256:73bdfd546d21e3a31b41cc19303128a8dc2d6f4a46b11b62ab5167929c06db81",
        calibrate: None,
        model_class: "H3Image",
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "vae_decoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_[qkv].weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_out.0.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.0.proj.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "minimax_h3_image.lanes",
        export: "NVFP4",
        fingerprint: "sha256:70f67e244d9be510f0473e289a7ee23274e3332482eecf3f0b014032be2ec99b",
        calibrate: None,
        model_class: "H3Image",
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "vae_decoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_[qkv].weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_out.0.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.0.proj.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[
                ("transformer.transformer_blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "minimax_h3_image.lanes",
        export: "W4A8",
        fingerprint: "sha256:70b4f1d12b84c763f27dd2d057e0930d29e82e30ec10de7a63956d0133581114",
        calibrate: None,
        model_class: "H3Image",
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "vae_decoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_[qkv].weight", "vae_decoder.decoder.transformer_blocks.*.attn.to_out.0.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.0.proj.weight", "vae_decoder.decoder.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[
                ("transformer.transformer_blocks.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
