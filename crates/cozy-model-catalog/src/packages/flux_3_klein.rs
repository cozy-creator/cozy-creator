//! Assemble the public Klein package without linking the model implementation.
#[path = "../../../models/flux-3-klein/src/catalog.rs"]
mod inference;

pub use inference::*;
use inference::{KLEIN_COMPONENT_USE, MODEL};

use cozy_plugin_spec::{ConcurrencyMode, EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{GGML_DEFAULT_EXCLUDES, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput, weights_output};

// Preserve the published function order between image and upscale.
const POSITION: usize = 3;

const QUANTIZE_SLOTS: &[SlotSpec] = &[
    QUANTIZE_SOURCE_SLOTS[0],
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        class: Some("Klein"),
        component_use: KLEIN_COMPONENT_USE,
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("bf16"),
    weights_output("fp8"),
    weights_output("int8"),
    weights_output("nvfp4"),
    weights_output("q4_k"),
    weights_output("q8_0"),
    weights_output("svdq-nvfp4"),
    weights_output("w4a8"),
];

const QUANTIZE: EntrypointSpec = entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
    .with_slots(QUANTIZE_SLOTS)
    .with_module("cozy_runtime.derive.recipes")
    .with_export("quantize_calibrated")
    .with_memoize(false, &[])
    .with_concurrency(ConcurrencyMode::Exclusive)
    .with_ephemeral_outputs(true)
    .with_result_json(MODEL_RESULT_JSON)
    .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS);

const KLEIN_RECIPE_INCLUDE: &[&str] = &[
    "transformer.*blocks.*.attn.to_[qkv].weight",
    "transformer.*blocks.*.attn.to_out.0.weight",
    "transformer.*blocks.*.ff.linear_*.weight",
    "transformer.*_stream_modulations.*.linear.weight",
    "transformer.context_embedder.weight",
    "transformer.norm_out.linear.weight",
    "text_encoder.model.language_model.layers.[0-9].*_proj.weight",
    "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight",
    "text_encoder.model.language_model.layers.3[01].*_proj.weight",
];

const UPSAMPLER_RECIPE_INCLUDE: &[&str] = &[
    "model.model.language_model.layers.*.mlp.*_proj.weight",
    "model.model.language_model.layers.*.linear_attn.in_proj_qkv.weight",
    "model.model.language_model.layers.*.linear_attn.in_proj_z.weight",
    "model.model.language_model.layers.*.linear_attn.out_proj.weight",
    "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "model.lm_head.weight",
];

const fn klein_quant_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    calibrate: Option<&'static str>,
    encoding: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate,
        model_class: "Klein",
        component_use: KLEIN_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer", "text_encoder"],
            include: KLEIN_RECIPE_INCLUDE,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const fn upsampler_quant_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate: None,
        model_class: "Upsampler",
        component_use: &[("upsample", &["model"])],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: UPSAMPLER_RECIPE_INCLUDE,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "drafter_head",
        lane: "bf16",
        export: "DRAFTER_HEAD",
        fingerprint: "sha256:28fb46a3a6f7dca8ae41fba435bb61e652d7603d10f95ffd9bf8401d7a0b3c8a",
        calibrate: None,
        model_class: "Drafter",
        component_use: &[("drafting", &["model"])],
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
    klein_quant_recipe(
        "fp8", "fp8", "FP8",
        "sha256:7df4c3228ddbd70340b44c083587d35de0354c6376959a9fbec0913868e8563c",
        None, "fp8.rowwise", &[("text_encoder.*", "ggml.q8_0")],
    ),
    klein_quant_recipe(
        "int8", "int8", "INT8",
        "sha256:e84a3c1cc5d990e969285fc43490e6217bb18b43a07cd712bca190586463c405",
        None, "int8.convrot", &[("text_encoder.*", "ggml.q8_0")],
    ),
    klein_quant_recipe(
        "nvfp4", "nvfp4", "NVFP4",
        "sha256:b801c7bfe72c1e14e5411197fe5e1d07b3c28b00b038cd3cb027c99251f0c044",
        None, "int8.convrot",
        &[("text_encoder.*", "ggml.q8_0"), ("transformer.*blocks.*", "nvfp4")],
    ),
    klein_quant_recipe(
        "svdq_nvfp4", "svdq-nvfp4", "SVDQ_NVFP4",
        "", Some("flux_3_klein.quantize:calibrate"), "int8.convrot",
        &[("text_encoder.*", "ggml.q8_0"), ("transformer.*blocks.*", "svdq.nvfp4")],
    ),
    upsampler_quant_recipe(
        "upsampler_q8_0", "q8_0", "UPSAMPLER_Q8_0",
        "sha256:5017481ed5377e422f6cc956f342954154f712228853213505377e10f0bdefbb",
        &[],
    ),
    upsampler_quant_recipe(
        "upsampler_q4_k", "q4_k", "UPSAMPLER_Q4_K",
        "sha256:ea542c0d760f1eeac8e7f15e35fc4daec5fc03e712b5ba093d6158c8fcfc1e48",
        &[("model.model.language_model.layers.*.mlp.*", "ggml.q4_k")],
    ),
    klein_quant_recipe(
        "w4a8", "w4a8", "W4A8",
        "sha256:bf94b2a75917ecb8f4c71458749e6cdafe8dccca34ec8b9ddc010dd63f7fc7d6",
        None, "int8.convrot",
        &[("text_encoder.*", "ggml.q8_0"), ("transformer.*blocks.*", "w4a8.convrot")],
    ),
];

pub const SPEC: crate::ModelSpec = crate::ModelSpec {
    entrypoints: &crate::with_conversion::<{ MODEL.entrypoints.len() + 1 }>(
        MODEL.entrypoints, POSITION, QUANTIZE,
    ),
    recipes: RECIPES,
    ..MODEL
};
