//! First-party conversion definitions for the flux_2 package.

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
        name: "dev_fp8",
        lane: "fp8",
        module: "flux_2.quantize",
        export: "DEV_FP8",
        fingerprint: "sha256:1b212842ce7a1431bed5a326777e4f036de6fc2daa64791563223077384ba0c6",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.language_model.model.layers.*_proj.weight", "text_encoder.language_model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "dev_int8",
        lane: "int8",
        module: "flux_2.quantize",
        export: "DEV_INT8",
        fingerprint: "sha256:69654e832f45aab29e417ca89db9b88dda78fbbc3b71d399e187941e17a0d137",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.language_model.model.layers.*_proj.weight", "text_encoder.language_model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "dev_nvfp4",
        lane: "nvfp4",
        module: "flux_2.quantize",
        export: "DEV_NVFP4",
        fingerprint: "sha256:1e45f49457db329512c843c0388b1a738ac01ce8c1aa35400136a710008e386f",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.language_model.model.layers.*_proj.weight", "text_encoder.language_model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.transformer_blocks.*.attn.add_*_proj.weight", "int8.convrot"),
                ("transformer.transformer_blocks.*.attn.to_add_out.weight", "int8.convrot"),
                ("transformer.*blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "klein_fp8",
        lane: "fp8",
        module: "flux_2.quantize",
        export: "KLEIN_FP8",
        fingerprint: "sha256:3f3dd12b21e5e68e2b611ddd9b4cc1b2da9f6d94e79fb6e022f345176190bb72",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "klein_int8",
        lane: "int8",
        module: "flux_2.quantize",
        export: "KLEIN_INT8",
        fingerprint: "sha256:d62afb07d7277fc4c6af69b3b354700578f44a63baa91fd2b3a1976471f8f03f",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "klein_nvfp4",
        lane: "nvfp4",
        module: "flux_2.quantize",
        export: "KLEIN_NVFP4",
        fingerprint: "sha256:6dae0e34c33882951e97fcb7197dfbde8c19ebb203a918fd118dbb8f3fd2dd58",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.transformer_blocks.*.attn.add_*_proj.weight", "int8.convrot"),
                ("transformer.transformer_blocks.*.attn.to_add_out.weight", "int8.convrot"),
                ("transformer.*blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
