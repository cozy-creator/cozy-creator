//! Built-in model specification for `_/seedvr2` (`bytedance-seed/seedvr2-7b@0.1.1`).

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind,
    SlotKind, SlotSpec, StagedMedia, ToolRole, entrypoint_spec,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "upscale",
    summary = "A video restored and upscaled by SeedVR2 7B, preserving frame rate and audio."
)]
pub struct UpscaleInput {
    #[cozy(staged_media(video), alias = "input")]
    pub video: StagedMedia,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "1080p")]
    pub resolution: String,
    #[cozy(default = 42)]
    pub seed: u64,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(range(1..=1024))]
    pub batch_size: Option<i64>,
    #[cozy(default = false, advanced)]
    pub uniform_batch_size: bool,
    #[cozy(default = 0, range(0..=16), advanced)]
    pub temporal_overlap: i64,
    #[cozy(default = 0, range(0..=32), advanced)]
    pub prepend_frames: i64,
    #[cozy(
        choices("lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none"),
        default = "lab",
        advanced
    )]
    pub color_correction: String,
    #[cozy(default = 0.0, range(0.0..=1.0), advanced)]
    pub input_noise_scale: f64,
    #[cozy(default = 0.0, range(0.0..=1.0), advanced)]
    pub latent_noise_scale: f64,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "upscale_image",
    summary = "A picture restored and upscaled by SeedVR2 7B as an RGBA PNG/WebP, enlarging transparency alongside."
)]
pub struct UpscaleImageInput {
    #[cozy(staged_media(image), alias = "picture", alias = "input")]
    pub image: StagedMedia,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "2160p")]
    pub resolution: String,
    #[cozy(default = 42)]
    pub seed: u64,
    #[cozy(
        choices("lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none"),
        default = "adain",
        advanced
    )]
    pub color_correction: String,
    #[cozy(default = 0.0, range(0.0..=1.0), advanced)]
    pub input_noise_scale: f64,
    #[cozy(default = 0.0, range(0.0..=1.0), advanced)]
    pub latent_noise_scale: f64,
}

const SEEDVR2_SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("bytedance-seed/seedvr2-7b@0.1.1"),
    class: Some("RestorationModel"),
    components: &["dit", "vae", "conditioning"],
    component_use: &[
        ("encode", &["vae"]),
        ("denoise", &["dit", "conditioning"]),
        ("decode", &["vae"]),
    ],
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<UpscaleInput>(OutputKind::Video)
        .with_slots(SEEDVR2_SLOTS)
        .with_module("seedvr2")
        .with_memoize(true, &[])
        .with_tool("Upscale", "video")
        .with_role(ToolRole::Upscale)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":34359738368,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"},\"wire\":\"optional\"}]}"),
    entrypoint_spec::<UpscaleImageInput>(OutputKind::Image)
        .with_slots(SEEDVR2_SLOTS)
        .with_module("seedvr2")
        .with_memoize(true, &[])
        .with_tool("Upscale", "image")
        .with_role(ToolRole::Upscale)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"}]}"),
];

/// Canonical specification for `_/seedvr2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/seedvr2",
    aliases: &["_/seedvr2-7b", "_/seed-vr2"],
    release: "0.2.0",
    revision: 1,
    updated_at: "2026-12-24T00:00:00Z",
    title: "SeedVR2 7B",
    summary: "SeedVR2 7B one-step diffusion restoration and upscaling for videos and images",
    runtime: RuntimeKind::Strassen,
    family: "seedvr2",
    application: "seedvr2:app",
    entrypoints: ENTRYPOINTS,
    slots: SEEDVR2_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
