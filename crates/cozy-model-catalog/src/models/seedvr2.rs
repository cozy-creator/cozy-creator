//! Built-in model specification for `_/seedvr2` (`bytedance-seed/seedvr2-7b@0.1.1`).

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec,
    QuantizePlanSpec, RecipeSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole,
    WorkflowSpec, entrypoint_spec,
};

use crate::shared::{FP8_INT8_WEIGHTS_OUTPUTS, quantize_entrypoint};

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
    #[cozy(hidden, extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(range(1..=1024), hidden)]
    pub batch_size: Option<i64>,
    #[cozy(default = false, hidden)]
    pub uniform_batch_size: bool,
    #[cozy(default = 0, range(0..=16), hidden)]
    pub temporal_overlap: i64,
    #[cozy(default = 0, range(0..=32), hidden)]
    pub prepend_frames: i64,
    #[cozy(
        choices("lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none"),
        default = "lab",
        hidden
    )]
    pub color_correction: String,
    #[cozy(default = 0.0, range(0.0..=1.0), hidden)]
    pub input_noise_scale: f64,
    #[cozy(default = 0.0, range(0.0..=1.0), hidden)]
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
        hidden
    )]
    pub color_correction: String,
    #[cozy(default = 0.0, range(0.0..=1.0), hidden)]
    pub input_noise_scale: f64,
    #[cozy(default = 0.0, range(0.0..=1.0), hidden)]
    pub latent_noise_scale: f64,
}

const SEEDVR2_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("encode", &["vae"]),
    ("denoise", &["dit", "conditioning"]),
    ("decode", &["vae"]),
];

const SEEDVR2_SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("bytedance-seed/seedvr2-7b@0.1.1"),
    class: Some("RestorationModel"),
    components: &["dit", "vae", "conditioning"],
    component_use: SEEDVR2_COMPONENT_USE,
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
        .with_workflows(&[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Upscale", "video", &["video"], "Makes this clip larger and sharper") }])
        .with_role(ToolRole::Upscale)
        .with_router_priority(20)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":34359738368,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"},\"wire\":\"optional\"}]}"),
    entrypoint_spec::<UpscaleImageInput>(OutputKind::Image)
        .with_slots(SEEDVR2_SLOTS)
        .with_module("seedvr2")
        .with_memoize(true, &[])
        .with_tool("Upscale", "image")
        .with_workflows(&[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Upscale", "image", &["image"], "Makes this picture larger and sharper") }])
        .with_role(ToolRole::Upscale)
        .with_router_priority(20)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":268435456,\"media_types\":[\"image/png\",\"image/webp\"]},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"}]}"),
    quantize_entrypoint(FP8_INT8_WEIGHTS_OUTPUTS),
];

/// Restrict quantization strictly to `dit` transformer block linear projections (`blocks.*`),
/// protecting `vae`, `conditioning`, `emb_in`, `txt_in`, `vid_in`, `vid_out`, `ada`, norms, and biases.
const SEEDVR2_RECIPE_INCLUDE: &[&str] = &[
    "dit.blocks.*.attn.proj_qkv.*.weight",
    "dit.blocks.*.attn.proj_out.*.weight",
    "dit.blocks.*.mlp.*.proj_in.weight",
    "dit.blocks.*.mlp.*.proj_out.weight",
];

const fn seedvr2_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate: None,
        model_class: "RestorationModel",
        component_use: SEEDVR2_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["dit"],
            include: SEEDVR2_RECIPE_INCLUDE,
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    seedvr2_recipe(
        "fp8",
        "fp8",
        "FP8",
        "sha256:9adf0c7974f693272be75aa941dcc55b6274d699d52e293d8f699dd6c86678ec",
        "fp8.rowwise",
    ),
    seedvr2_recipe(
        "int8",
        "int8",
        "INT8",
        "sha256:2490fab5cc9331f25733a4187e34149d623a1ac0efee19e3875a64bdf0c102a8",
        "int8.convrot",
    ),
];

/// Canonical specification for `_/seedvr2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/seedvr2",
    aliases: &["_/seedvr2-7b", "_/seed-vr2"],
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
    recipes: RECIPES,
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
