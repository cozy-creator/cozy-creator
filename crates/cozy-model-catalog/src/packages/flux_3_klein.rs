//! Assemble the public Klein package without linking the model implementation.
#[path = "../../../models/flux-3-klein/src/catalog.rs"]
mod inference;

pub use inference::*;
use inference::{KLEIN_COMPONENT_USE, MODEL};

use cozy_plugin_spec::{ConcurrencyMode, EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput, weights_output};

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
    "text_encoder.blk.[0-9].attn_[qkvo]*.weight",
    "text_encoder.blk.[0-9].ffn_[gud]*.weight",
    "text_encoder.blk.[12][0-9].attn_[qkvo]*.weight",
    "text_encoder.blk.[12][0-9].ffn_[gud]*.weight",
    "text_encoder.blk.3[01].attn_[qkvo]*.weight",
    "text_encoder.blk.3[01].ffn_[gud]*.weight",
];

const UPSAMPLER_RECIPE_INCLUDE: &[&str] = &[
    "model.blk.*.ffn_[gud]*.weight",
    "model.blk.*.attn_[qkvog]*.weight",
    "model.blk.*.ssm_out.weight",
    "model.output.weight",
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
            exclude: &[],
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
            exclude: &[],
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
        fingerprint: "sha256:2c7e56817a7ec57fd5880bf800427a74f948fb2b634c2ed0bb88a0b5188a8108",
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
        "sha256:1f6ea04523459fbc15bf458238951e5cb1447b009626bfbfef17e242b9b7d7ef",
        None, "fp8.rowwise", &[("text_encoder.*", "ggml.q8_0")],
    ),
    klein_quant_recipe(
        "int8", "int8", "INT8",
        "sha256:6f50795896764415ed1455afc94832d4907e585cd90bfdddbcfc7f046f36f66f",
        None, "int8.convrot", &[("text_encoder.*", "ggml.q8_0")],
    ),
    klein_quant_recipe(
        "nvfp4", "nvfp4", "NVFP4",
        "sha256:3dec10f48da5cb8ae8314df1ba7061b28be79622b98fa85b387ef7b62db1cd78",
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
        "sha256:c03fbacca15ee7f93a012498b93532b1ae57b217c0bdb442c92e228dcc9da4b2",
        &[],
    ),
    upsampler_quant_recipe(
        "upsampler_q4_k", "q4_k", "UPSAMPLER_Q4_K",
        "sha256:d12dd996b976225390a72e582fdff356756613d1e57600db71d1145b820fa8b5",
        &[("model.blk.*.ffn_*", "ggml.q4_k")],
    ),
    klein_quant_recipe(
        "w4a8", "w4a8", "W4A8",
        "sha256:0a52297a79525d80ae4d0017af3417e18eac42db1ca2991047e630d6adc7df1b",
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
