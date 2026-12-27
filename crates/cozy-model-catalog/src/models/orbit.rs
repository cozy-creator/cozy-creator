//! Built-in model specification for `_/orbit`.

use cozy_plugin_spec::{
    AspectRatio, CallSpec, EntrypointSpec, ModelChoice, ModelInputs, ModelSpec, OutputKind,
    PromptInput, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, ToolRole, entrypoint_spec,
};

use crate::models::minimax_h3::H3Quality;
use crate::shared::{RATIO_4_EXTRA_JSON, RETIRED_INSTRUCTIONS, VIDEO_WARNINGS_OPT_RESULT_JSON};

/// Loop closure strategy for `_/orbit` (`pinned` single-shot default, or `bridged` 5 s FL2VA join).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum OrbitLoopMode {
    #[default]
    Pinned,
    Bridged,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "orbit", summary = "Turn the camera clockwise around the frozen subject of one reference image. H3 and ORB360 create a full 360° loop that ends where it began.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct OrbitInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<{name}>\"}],\"min\":1,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(extra_json = RATIO_4_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choice, default)]
    pub quality: H3Quality,
    #[cozy(choice, default, advanced)]
    pub loop_mode: OrbitLoopMode,
    pub seed: Option<u64>,
}

const ORBIT_SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "lora",
    kind: SlotKind::Weights,
    required: true,
    default_ref: Some("matlowai/orb360@0.1.1"),
    class: Some("Model"),
    weights: true,
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
}];

const ORBIT_CALLS: &[CallSpec] = &[CallSpec {
    package: "minimax-h3",
    function: "ref2va_segment",
    accelerator: Some(true),
    needs: None,
    gpus: &[],
    models: &[],
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[entrypoint_spec::<OrbitInput>(OutputKind::Video)
    .with_slots(ORBIT_SLOTS)
    .with_module("orbit")
    .with_memoize(false, &[])
    .with_accelerator(false)
    .with_step_yieldable(true)
    .with_tool("Orbit", "video")
    .with_role(ToolRole::Orbit)
    .with_result_json(VIDEO_WARNINGS_OPT_RESULT_JSON)
    .with_calls(ORBIT_CALLS)];

/// Canonical specification for `_/orbit`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/orbit",
    aliases: &[],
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
    prompt_guide: None,
    recipes: &[],
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
