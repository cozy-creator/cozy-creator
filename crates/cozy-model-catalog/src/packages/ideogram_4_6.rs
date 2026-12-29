//! Assemble the public Ideogram 4.6 package without linking the model implementation.
#[path = "../../../models/ideogram-4-6/src/catalog.rs"]
mod inference;

pub use inference::*;
use inference::{IDEOGRAM_COMPONENT_USE, MODEL};

use cozy_plugin_spec::{EntrypointSpec, QuantizePlanSpec, RecipeSpec};

use crate::shared::{FP8_INT8_WEIGHTS_OUTPUTS, quantize_entrypoint};

const POSITION: usize = 2;

const QUANTIZE: EntrypointSpec = quantize_entrypoint(FP8_INT8_WEIGHTS_OUTPUTS);

const IDEOGRAM_RECIPE_INCLUDE: &[&str] = &[
    "transformer.layers.*.attention.to_q.weight",
    "transformer.layers.*.attention.to_k.weight",
    "transformer.layers.*.attention.to_v.weight",
    "transformer.layers.*.attention.to_out.0.weight",
    "transformer.layers.*.attention.qkv.weight",
    "transformer.layers.*.attention.o.weight",
    "transformer.layers.*.feed_forward.w1.weight",
    "transformer.layers.*.feed_forward.w2.weight",
    "transformer.layers.*.feed_forward.w3.weight",
];

const fn ideogram_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate: None,
        model_class: "Ideogram46",
        component_use: IDEOGRAM_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer"],
            include: IDEOGRAM_RECIPE_INCLUDE,
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    ideogram_recipe(
        "ideogram_4_6_int8",
        "int8",
        "IDEOGRAM_4_6_INT8",
        "sha256:63bcca29c1a59332b3dc592d89675485ccb6cc787602b425da28897ac97ffca9",
        "int8.convrot",
    ),
    ideogram_recipe(
        "ideogram_4_6_fp8",
        "fp8",
        "IDEOGRAM_4_6_FP8",
        "sha256:783ba4f8678f3ca031ada56e57777e5b28c7552d9ad6eb77ef8ad24d14b33e73",
        "fp8.rowwise",
    ),
];

pub const SPEC: crate::ModelSpec = crate::ModelSpec {
    entrypoints: &crate::with_conversion::<{ MODEL.entrypoints.len() + 1 }>(
        MODEL.entrypoints,
        POSITION,
        QUANTIZE,
    ),
    recipes: RECIPES,
    ..MODEL
};
