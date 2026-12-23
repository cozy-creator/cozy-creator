//! Built-in model specification for `_/orbit`.

use cozy_plugin_spec::{AspectRatio, CallSpec, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "orbit", summary = "The first picture the prompt mentions, seen from all the way round: one clockwise camera turn around it, frozen in time, that loops. H3 renders it under ORB360 from its trained caption, which names the picture by its mention and the angle every third of the turn, its end meeting its start (`ENDS`), with what the prompt says and every other picture it mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct OrbitInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<{name}>\"}],\"min\":1,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    pub seed: Option<u64>,
}

const ORBIT_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "lora",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("matlowai/orb360@0.1.1"),
        class: Some("Model"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const ORBIT_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "minimax-h3",
        function: "ref2va_segment",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[],
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<OrbitInput>(OutputKind::Video)
        .with_slots(ORBIT_SLOTS)
        .with_module("orbit")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_tool("Orbit", "video")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"},\"wire\":\"optional\"}]}")
        .with_calls(ORBIT_CALLS),
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
];

/// Canonical specification for `_/orbit`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/orbit",
    aliases: &[],
    release: "0.6.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Orbit",
    summary: "Orbit: a picture's subject seen from all the way round, one clockwise camera turn by MiniMax H3 and ORB360",
    runtime: RuntimeKind::Strassen,
    family: "minimax-h3",
    application: "orbit:app",
    entrypoints: ENTRYPOINTS,
    slots: ORBIT_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: RETIRED_FIELDS,
};
