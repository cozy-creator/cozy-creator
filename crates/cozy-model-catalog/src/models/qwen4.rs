//! Built-in model specification for `_/qwen4`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec,
    entrypoint_spec,
};

pub use super::qwen3_5::{
    AskInput, AskInputFields, CaptionInput, CaptionInputFields, WriteInput, WriteInputFields,
};
use crate::shared::{
    RETIRED_INSTRUCTIONS, TEXT_RESULT_JSON, TEXTS_RESULT_JSON, quantize_entrypoint,
};

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::VisionEncoder,
    required: true,
    default_ref: Some("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"),
    class: Some("VisionLM"),
    phase: Some("decode"),
    min_bits: Some(4),
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<AskInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen4")
        .with_memoize(true, &["seed"])
        .with_priority_class(cozy_plugin_spec::PriorityClass::Interactive)
        .with_ephemeral_outputs(true)
        .with_ephemeral(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen4")
        .with_memoize(true, &[])
        .with_priority_class(cozy_plugin_spec::PriorityClass::Interactive)
        .with_ephemeral_outputs(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    quantize_entrypoint(&[]),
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
    release: "0.1.0",
    revision: 2,
    updated_at: "2026-12-18T00:00:00Z",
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
    recipes: &[],
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::MULTIPLEXED_LLM,
};
