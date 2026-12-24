//! Built-in model specification for `_/upscale-models`.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale_image", summary = "A picture enlarged by a dedicated upscale network, as a PNG: its passes (`passes`), then Lanczos to the size asked exactly. Transparency is enlarged by Lanczos beside it.")]
pub struct UpscaleImageInput {
    #[cozy(staged_media(image), alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "2160p")]
    pub resolution: String,
}

const UPSCALE_IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("the-database/illustrationjanai-v3detail-dat2@0.1.1"),
        class: Some("UpscaleNetwork"),
        components: &["model"],
        component_use: &[
            ("upscale", &["model"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<UpscaleImageInput>(OutputKind::Image)
        .with_slots(UPSCALE_IMAGE_SLOTS)
        .with_module("upscale_models")
        .with_memoize(true, &[])
        .with_tool("Upscale", "image")
        .with_role(ToolRole::Upscale)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"}]}"),
];

/// Canonical specification for `_/upscale-models`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/upscale-models",
    aliases: &["_/upscale-dat2"],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Upscale Models",
    summary: "Dedicated upscale networks (spandrel's architectures) for pictures",
    runtime: RuntimeKind::Strassen,
    family: "upscale-dat2",
    application: "upscale_models:app",
    entrypoints: ENTRYPOINTS,
    slots: UPSCALE_IMAGE_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::UTILITY,
};
