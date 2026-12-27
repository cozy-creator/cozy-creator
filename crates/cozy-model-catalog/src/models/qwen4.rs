//! Built-in model specification for `_/qwen4`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelSpec, OutputKind, PromptingSpec, QuantizePlanSpec, RecipeSpec,
    RuntimeKind, SlotKind, SlotSpec, entrypoint_spec,
};

pub use super::qwen3_5::{
    AskInput, AskInputFields, CaptionInput, CaptionInputFields, WriteInput, WriteInputFields,
};
use crate::shared::{
    LANGUAGE_MODELS, Q4K_Q80_WEIGHTS_OUTPUTS, RETIRED_INSTRUCTIONS, TEXT_RESULT_JSON,
    TEXTS_RESULT_JSON, quantize_entrypoint,
};

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::VisionEncoder,
    required: true,
    default_ref: Some("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"),
    class: Some("VisionLM"),
    components: &["model"],
    component_use: &[("ask", &["model"])],
    phase: Some("decode"),
    min_bits: Some(4),
    encoded_leaves: Some("accept"),
    archs: &[("model", LANGUAGE_MODELS)],
    ..SlotSpec::EMPTY
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<AskInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen4")
        .with_memoize(true, &["seed"])
        .with_ephemeral_outputs(true)
        .with_ephemeral(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen4")
        .with_memoize(true, &[])
        .with_ephemeral_outputs(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    quantize_entrypoint(Q4K_Q80_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen4")
        .with_memoize(true, &["seed"])
        .with_no_enhance(true)
        .with_tool("Chat", "chat")
        .with_result_json(TEXT_RESULT_JSON),
];

const INCLUDE: &[&str] = &[
    "model.blk.*.attn_[qkvog]*.weight",
    "model.blk.*.ssm_out.weight",
    "model.blk.*.ffn_[gud]*.weight",
    "model.layers.*.mlp.experts.*_proj.weight",
    "model.mtp.attn_[qkvo]*.weight",
    "model.mtp.ffn_[gud]*.weight",
    "model.mtp.layers.*_proj.weight",
];

const fn qwen4_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[("ask", &["model"])],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: INCLUDE,
            exclude: &[],
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    qwen4_recipe(
        "q8_0",
        "Q8_0",
        "sha256:8a669ee46731f7bb770123fe4d4840809797765897384377616c81a5da82686c",
        &[],
    ),
    qwen4_recipe(
        "q4_k",
        "Q4_K",
        "sha256:8757b4875ffb4757f0cc1575aa9592374150dfb2495745182bdc73321ae7bf3a",
        &[
            ("model.blk.*.ffn_*_shexp.weight", "ggml.q8_0"),
            ("model.layers.*.mlp.shared_expert.*", "ggml.q8_0"),
            ("model.mtp.ffn_*_shexp.weight", "ggml.q8_0"),
            ("model.mtp.layers.*.mlp.shared_expert.*", "ggml.q8_0"),
            ("model.blk.*.ffn_*", "ggml.q4_k"),
            ("model.layers.*.mlp.*", "ggml.q4_k"),
            ("model.mtp.ffn_*", "ggml.q4_k"),
            ("model.mtp.layers.*.mlp.*", "ggml.q4_k"),
        ],
    ),
];

/// Canonical specification for `_/qwen4`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen4",
    aliases: &["_/qwen-4"],
    title: "Qwen4",
    summary: "Qwen4: questions and conversations about text, images and videos with Qwen4-35B-A3B",
    runtime: RuntimeKind::NativeLlm,
    family: "llm",
    application: "qwen4:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::MULTIPLEXED_LLM,
};
