//! Built-in model specification for `_/rmbg-3`.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, entrypoint_spec};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "remove_background", summary = "Bria RMBG 3.0 generative soft alpha matting (4-step Fibo 2.0 + FLUX.2 VAE): transparent RGBA cutout, white composite, or 8-bit grayscale alpha matte.")]
pub struct RemoveBackgroundInput {
    #[cozy(staged_media(image), alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(choices("rgba", "white", "mask"), default = "rgba", alias = "mode")]
    pub output_mode: String,
    #[cozy(choices("webp", "png"), default = "webp")]
    pub output_format: String,
    #[cozy(default = 0)]
    pub seed: Option<u64>,
}

const REMOVE_BACKGROUND_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("briaai/rmbg-3.0@0.1.0"),
        class: Some("Fibo2"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-fibo@0.2.0"),
        class: Some("Fibo2TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("briaai/fibo-2-edit-turbo@0.2.0"),
        class: Some("Flux2Vae"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_images", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<RemoveBackgroundInput>(OutputKind::Image)
        .with_slots(REMOVE_BACKGROUND_SLOTS)
        .with_module("rmbg_3")
        .with_memoize(true, &["seed"])
        .with_tool("Remove background (RMBG 3.0)", "image")
        .with_role(ToolRole::RemoveBackground)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"}]}"),
];

/// Canonical specification for `_/rmbg-3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/rmbg-3",
    aliases: &["_/rmbg3", "_/rmbg-3.0", "_/fibo-edit-rmbg"],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "RMBG 3.0",
    summary: "Bria RMBG 3.0 generative soft alpha matting on Fibo 2.0 + FLUX.2 VAE",
    runtime: RuntimeKind::Strassen,
    family: "fibo-2",
    application: "rmbg_3:app",
    entrypoints: ENTRYPOINTS,
    slots: REMOVE_BACKGROUND_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
