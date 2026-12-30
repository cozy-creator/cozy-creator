//! Built-in model specification for `_/qwen4`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec,
    WorkflowSpec, entrypoint_spec,
};

pub use super::qwen3::{CaptionInput, CaptionInputFields};
pub use super::qwen3_5::{AskInput, AskInputFields, WriteInput, WriteInputFields};
use crate::shared::{
    LANGUAGE_MODELS, Q4K_Q80_WEIGHTS_OUTPUTS, RETIRED_INSTRUCTIONS, TEXT_RESULT_JSON,
    TEXTS_RESULT_JSON, quantize_entrypoint,
};

/// It names no component, so the whole checkpoint comes: what reads pictures is one of its own, `mmproj`, and some have none.
const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::VisionEncoder,
    required: true,
    default_ref: Some("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"),
    class: Some("VisionLM"),
    phase: Some("decode"),
    min_bits: Some(4),
    encoded_leaves: Some("accept"),
    archs: &[("*", LANGUAGE_MODELS)],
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
        .with_memoize(true, &["seed"])
        .with_ephemeral_outputs(true)
        .with_no_enhance(true)
        .with_tool("Caption", "caption")
        .with_workflows(&[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Caption", "prompt", &["image", "video"], "Says in words what it shows") }])
        .with_hidden_in_palette(true)
        .with_result_json(TEXT_RESULT_JSON),
    quantize_entrypoint(Q4K_Q80_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen4")
        .with_memoize(true, &["seed"])
        .with_no_enhance(true)
        .with_tool("Chat", "chat")
        .with_result_json(TEXT_RESULT_JSON),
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
    recipes: super::qwen3_5::RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::MULTIPLEXED_LLM,
};
