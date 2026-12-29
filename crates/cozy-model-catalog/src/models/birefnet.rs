//! Built-in model specification for `_/birefnet`.

use cozy_plugin_spec::{
    EntrypointSpec, ImageFormat, ModelChoice, ModelInputs, ModelSpec, OutputKind, PromptingSpec,
    RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, WorkflowSpec, entrypoint_spec,
};

/// Output rendering mode for `_/birefnet/remove_background`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum RemoveBackgroundMode {
    #[cozy(label = "Transparent")]
    Rgba,
    #[default]
    #[cozy(label = "White")]
    White,
    #[cozy(label = "Mask alone")]
    Mask,
}

/// Output image container format for `_/birefnet/remove_background`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum RemoveBackgroundFormat {
    #[default]
    Webp,
    Png,
}

impl RemoveBackgroundFormat {
    /// Convert into the shared [`ImageFormat`] enum.
    #[inline]
    pub const fn into_image_format(self) -> ImageFormat {
        match self {
            Self::Webp => ImageFormat::Webp,
            Self::Png => ImageFormat::Png,
        }
    }
}

impl From<RemoveBackgroundFormat> for ImageFormat {
    #[inline]
    fn from(fmt: RemoveBackgroundFormat) -> Self {
        fmt.into_image_format()
    }
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "remove_background", summary = "An image's subject cut out as transparent RGBA, onto a white background, or as an alpha matte, in WebP or PNG.")]
pub struct RemoveBackgroundInput {
    #[cozy(staged_media(image), alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(choice, default, alias = "mode", extra_json = "{\"label\":\"Background\"}")]
    pub output_mode: RemoveBackgroundMode,
    #[cozy(choice, default, hidden)]
    pub output_format: RemoveBackgroundFormat,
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
        .with_workflows(&[WorkflowSpec { on_take: true, sets: &[("output_mode", "\"rgba\"")], ..WorkflowSpec::new("Cutout", "image", &["image"], "Takes the background away") }])
        .with_role(ToolRole::RemoveBackground)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}}]}"),
];

/// Canonical specification for `_/birefnet`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/birefnet",
    aliases: &[],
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
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    // BiRefNet fp16 weights (~419 MiB) + 1024×1024 Swin-L / DCNv2 activations & workspace peak
    // around ~1,040 MiB on Blackwell; a 784 MiB activation floor budgets ~1,203 MiB total.
    capabilities: cozy_plugin_spec::EntrypointCapabilities::UTILITY
        .with_min_activation_vram_mib(784),
};
