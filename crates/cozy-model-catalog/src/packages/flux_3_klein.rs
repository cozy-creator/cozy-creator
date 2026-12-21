//! Assemble the public Klein package without linking the model implementation.
#[path = "../../../models/flux-3-klein/src/catalog.rs"]
mod inference;

pub use inference::*;
use inference::MODEL;

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QuantizeInput};

// Preserve the published function order between image and upscale.
const POSITION: usize = 3;

const fn output(output_id: &'static str) -> WeightsOutputSpec {
    WeightsOutputSpec {
        output_id,
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    }
}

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
        class: Some("Klein"),
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    output("bf16"),
    output("fp8"),
    output("int8"),
    output("nvfp4"),
    output("q4_k"),
    output("q8_0"),
    output("svdq-nvfp4"),
    output("w4a8"),
];

const QUANTIZE: EntrypointSpec = entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
    .with_slots(QUANTIZE_SLOTS)
    .with_module("cozy_runtime.derive.recipes")
    .with_export("quantize_calibrated")
    .with_memoize(false, &[])
    .with_result_json(MODEL_RESULT_JSON)
    .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS);

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "drafter_head",
        lane: "bf16",
        module: "flux_3_klein.quantize",
        export: "DRAFTER_HEAD",
        fingerprint: "sha256:28fb46a3a6f7dca8ae41fba435bb61e652d7603d10f95ffd9bf8401d7a0b3c8a",
        calibrate: None,
        model_class: "Drafter",
        component_use: &[
            ("drafting", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "selection",
            encoding: "",
            components: &[],
            include: &["model.mtp.*"],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: None,
        },
    },
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "flux_3_klein.quantize",
        export: "FP8",
        fingerprint: "sha256:7df4c3228ddbd70340b44c083587d35de0354c6376959a9fbec0913868e8563c",
        calibrate: None,
        model_class: "Klein",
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
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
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
        module: "flux_3_klein.quantize",
        export: "INT8",
        fingerprint: "sha256:e84a3c1cc5d990e969285fc43490e6217bb18b43a07cd712bca190586463c405",
        calibrate: None,
        model_class: "Klein",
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
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "flux_3_klein.quantize",
        export: "NVFP4",
        fingerprint: "sha256:b801c7bfe72c1e14e5411197fe5e1d07b3c28b00b038cd3cb027c99251f0c044",
        calibrate: None,
        model_class: "Klein",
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
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "svdq_nvfp4",
        lane: "svdq-nvfp4",
        module: "flux_3_klein.quantize",
        export: "SVDQ_NVFP4",
        fingerprint: "",
        calibrate: Some("flux_3_klein.quantize:calibrate"),
        model_class: "Klein",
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
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "svdq.nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "upsampler_q8_0",
        lane: "q8_0",
        module: "flux_3_klein.quantize",
        export: "UPSAMPLER_Q8_0",
        fingerprint: "sha256:5017481ed5377e422f6cc956f342954154f712228853213505377e10f0bdefbb",
        calibrate: None,
        model_class: "Upsampler",
        component_use: &[
            ("upsample", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.mlp.*_proj.weight", "model.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "model.model.language_model.layers.*.linear_attn.in_proj_z.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "upsampler_q4_k",
        lane: "q4_k",
        module: "flux_3_klein.quantize",
        export: "UPSAMPLER_Q4_K",
        fingerprint: "sha256:ea542c0d760f1eeac8e7f15e35fc4daec5fc03e712b5ba093d6158c8fcfc1e48",
        calibrate: None,
        model_class: "Upsampler",
        component_use: &[
            ("upsample", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.mlp.*_proj.weight", "model.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "model.model.language_model.layers.*.linear_attn.in_proj_z.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("model.model.language_model.layers.*.mlp.*", "ggml.q4_k"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "flux_3_klein.quantize",
        export: "W4A8",
        fingerprint: "sha256:bf94b2a75917ecb8f4c71458749e6cdafe8dccca34ec8b9ddc010dd63f7fc7d6",
        calibrate: None,
        model_class: "Klein",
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
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

pub const SPEC: crate::ModelSpec = crate::ModelSpec {
    entrypoints: &crate::with_conversion::<{ MODEL.entrypoints.len() + 1 }>(
        MODEL.entrypoints, POSITION, QUANTIZE,
    ),
    recipes: RECIPES,
    ..MODEL
};
