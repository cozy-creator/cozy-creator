//! Built-in model specification for `_/relayvsr`.

use cozy_plugin_spec::{AspectRatio, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "A video upscaled 4x by RelayVSR, then fitted to `resolution`.")]
pub struct UpscaleInput {
    #[cozy(staged_media(video), alias = "input")]
    pub video: StagedMedia,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "1080p")]
    pub resolution: String,
    #[cozy(default = 42)]
    pub seed: u64,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 16, range(2..=64), advanced)]
    pub window_size: i64,
}

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("kopper/relayvsr@0.2.1"),
        class: Some("RelayModel"),
        component_use: &[
            ("condition", &["flash"]),
            ("decode", &["flash"]),
            ("keyframe", &["wan"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<UpscaleInput>(OutputKind::Video)
        .with_slots(UPSCALE_SLOTS)
        .with_module("relayvsr")
        .with_memoize(true, &[])
        .with_tool("Upscale", "video")
        .with_role(ToolRole::Upscale)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":34359738368,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"},\"wire\":\"optional\"}]}"),
];

/// Canonical specification for `_/relayvsr`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/relayvsr",
    aliases: &["_/relay-vsr"],
    release: "0.4.1",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "RelayVSR",
    summary: "RelayVSR streaming 4x video upscaling",
    runtime: RuntimeKind::Strassen,
    family: "relay-vsr",
    application: "relayvsr:app",
    entrypoints: ENTRYPOINTS,
    slots: UPSCALE_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
