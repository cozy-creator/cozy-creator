//! Built-in model specification for `_/birefnet`.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "remove_background", summary = "An image's subject cut out as transparent RGBA, onto a white background, or as an alpha matte, in WebP or PNG.")]
pub struct RemoveBackgroundInput {
    #[cozy(staged_media(image), alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(choices("rgba", "white", "mask"), default = "white", alias = "mode")]
    pub output_mode: String,
    #[cozy(choices("webp", "png"), default = "webp")]
    pub output_format: String,
}

const REMOVE_BACKGROUND_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("zhengpeng7/birefnet@0.1.0"),
        class: Some("BackgroundRemovalModel"),
        components: &["model"],
        component_use: &[
            ("mask", &["model"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<RemoveBackgroundInput>(OutputKind::Image)
        .with_slots(REMOVE_BACKGROUND_SLOTS)
        .with_module("birefnet")
        .with_memoize(true, &[])
        .with_tool("Remove background", "image")
        .with_role(ToolRole::RemoveBackground)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}}]}"),
];

/// Canonical specification for `_/birefnet`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/birefnet",
    aliases: &[],
    release: "0.10.1",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "BiRefNet",
    summary: "BiRefNet background removal for supplied character references",
    runtime: RuntimeKind::Strassen,
    family: "bi-ref-net",
    application: "birefnet:app",
    entrypoints: ENTRYPOINTS,
    slots: REMOVE_BACKGROUND_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::UTILITY,
};
