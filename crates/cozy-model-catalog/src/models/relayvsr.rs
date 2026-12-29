//! Built-in model specification for `_/relayvsr`.

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec,
    QuantizePlanSpec, RecipeSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole,
    WorkflowSpec, entrypoint_spec,
};

use crate::shared::{FP8_INT8_WEIGHTS_OUTPUTS, quantize_entrypoint};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "A video upscaled 4x by RelayVSR, then fitted to `resolution`.")]
pub struct UpscaleInput {
    #[cozy(staged_media(video), alias = "input")]
    pub video: StagedMedia,
    #[cozy(choices("1080p", "1440p", "2160p"), default = "1080p")]
    pub resolution: String,
    #[cozy(default = 42)]
    pub seed: u64,
    #[cozy(hidden, extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 16, range(2..=64), hidden)]
    pub window_size: i64,
}

const RELAYVSR_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("condition", &["flash"]),
    ("decode", &["flash"]),
    ("keyframe", &["wan"]),
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("kopper/relayvsr@0.2.1"),
        class: Some("RelayModel"),
        component_use: RELAYVSR_COMPONENT_USE,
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
        .with_workflows(&[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Upscale", "video", &["video"], "Makes this clip larger and sharper") }])
        .with_role(ToolRole::Upscale)
        .with_router_priority(10)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"max_decoded_bytes\":34359738368,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"warnings\",\"type\":{\"list\":\"str\"},\"wire\":\"optional\"}]}"),
    quantize_entrypoint(FP8_INT8_WEIGHTS_OUTPUTS),
];

/// Restrict quantization strictly to `wan` transformer block linear projections (`blocks.*`),
/// protecting `flash`, `prompt_embeds`, `patch_embedding`, `condition_embedder`, `lq_proj`,
/// `scale_shift_table`, `proj_out`, norms, and biases.
const RELAYVSR_RECIPE_INCLUDE: &[&str] = &[
    "wan.blocks.*.attn[12].to_[qkv].weight",
    "wan.blocks.*.attn[12].to_out.0.weight",
    "wan.blocks.*.ffn.net.0.proj.weight",
    "wan.blocks.*.ffn.net.2.weight",
];

const fn relayvsr_recipe(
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
        model_class: "RelayModel",
        component_use: RELAYVSR_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["wan"],
            include: RELAYVSR_RECIPE_INCLUDE,
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    relayvsr_recipe(
        "fp8",
        "fp8",
        "FP8",
        "sha256:34ba1035932b2b84f95cd198322daa055b89fc0b57f74ccb87f636e0de326a02",
        "fp8.rowwise",
    ),
    relayvsr_recipe(
        "int8",
        "int8",
        "INT8",
        "sha256:29482d45d8ff6fac65a6e09d539cc499f6aa9a333f445dbedb5072b47b830f7d",
        "int8.convrot",
    ),
];

/// Canonical specification for `_/relayvsr`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/relayvsr",
    aliases: &["_/relay-vsr"],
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
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
