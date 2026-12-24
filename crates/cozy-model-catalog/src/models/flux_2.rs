//! Built-in model specification for `_/flux-2`.

use cozy_plugin_spec::{
    AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind,
    PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec,
    RecipeSpec, RecommendedDefaultsSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec,
    StagedMedia, ToolRole, WeightsOutputSpec, entrypoint_spec,
};

use crate::shared::{
    EDIT_FRAME_TYPE_JSON, EditFrame, GGML_DEFAULT_EXCLUDES, IMAGE_RESULT_JSON,
    NATURAL_VISUAL_EDIT_RULES, NATURAL_VISUAL_RULES, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON,
    RATIO_16_EXTRA_JSON, RETIRED_INSTRUCTIONS_KEEP_UNCHANGED, quantize_entrypoint, weights_output,
};

const FLUX2_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "FLUX.2 Klein text-to-image and reference editing (defaults to 9B; 4B selectable via `model=`).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = FLUX2_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "Fast 4-step FLUX.2 Klein generation (defaults to 9B; 4B selectable via `model=`).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = FLUX2_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "FLUX.2 Klein on a canvas: defaults to FLUX.2 Klein 9B (switch to 4B in Models & LoRAs).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = FLUX2_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = RATIO_16_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: FLUX.2 Klein edits it at the size asked, Lanczos-upscaled to the canvas both as the reference and, below `denoise`, as the start.")]
pub struct UpscaleInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    #[cozy(choices(2, 4), default = 4)]
    pub megapixels: i64,
    #[cozy(default = 0.6, gt = 0.0, le = 1.0, advanced)]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const FLUX2_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("decode", &["vae"]),
    ("denoise", &["transformer"]),
    ("encode", &["text_encoder"]),
    ("encode_references", &["vae"]),
];

const MODEL_SLOT: SlotSpec = SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("black-forest-labs/flux-2-klein-9b@0.1.0"),
    class: Some("Flux2"),
    components: &["text_encoder", "transformer", "vae"],
    component_use: FLUX2_COMPONENT_USE,
    lora_target: Some("transformer"),
    loras: Some(&["transformer"]),
    encoded_leaves: Some("accept"),
    primary: Some(true),
    ..SlotSpec::EMPTY
};

const fn turbo_lora_slot(needs: Option<&'static str>) -> SlotSpec {
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("fal/flux-2-dev-turbo@0.2.0"),
        class: Some("Flux2TurboLoRA"),
        components: &["transformer"],
        component_use: &[("denoise", &["transformer"])],
        loras: Some(&[]),
        needs,
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        label: Some("Speed-up LoRA"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const GENERATE_SLOTS: &[SlotSpec] = &[MODEL_SLOT, turbo_lora_slot(None)];
const IMAGE_SLOTS: &[SlotSpec] = &[MODEL_SLOT, turbo_lora_slot(Some("request.turbo"))];
const UPSCALE_SLOTS: &[SlotSpec] = &[MODEL_SLOT];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("fp8"),
    weights_output("int8"),
    weights_output("nvfp4"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("FLUX.2 Klein", "image")
        .with_router_priority(100)
        .with_result_json(IMAGE_RESULT_JSON),
    quantize_entrypoint(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_role(ToolRole::Upscale)
        .with_result_json(IMAGE_RESULT_JSON),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "flux-2",
                label: "Natural Visual",
                edit_id: Some("flux-2-edit"),
                edit_label: Some("Natural Visual (Edit)"),
                dialect: "natural",
                summary: Some("Fast flow-matching photorealistic and artistic image generation and reference editing with FLUX.2 Klein."),
                capabilities: &["t2i", "edit", "ref"],
                styles: &["realistic", "cinematic", "illustration", "editorial"],
                rules: NATURAL_VISUAL_RULES,
                edit_rules: Some(NATURAL_VISUAL_EDIT_RULES),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["booru tag soup or Pony score_9 prefixes", "buzzword filler such as 8k, masterpiece, or award-winning", "contradictory lighting or time-of-day cues"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: Some(0.35),
                    max_tokens: 768,
                    edit_max_tokens: Some(384),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:2", "2:3", "3:4", "4:3", "16:9", "9:16"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const DEV_INCLUDE: &[&str] = &[
    "transformer.*blocks.*.attn.to_*.weight",
    "transformer.*blocks.*.attn.add_*_proj.weight",
    "transformer.*blocks.*.ff*.linear_*.weight",
    "text_encoder.language_model.model.layers.*_proj.weight",
    "text_encoder.language_model.lm_head.weight",
];

const KLEIN_INCLUDE: &[&str] = &[
    "transformer.*blocks.*.attn.to_*.weight",
    "transformer.*blocks.*.attn.add_*_proj.weight",
    "transformer.*blocks.*.ff*.linear_*.weight",
    "text_encoder.model.layers.*_proj.weight",
];

const TE_Q8_ENCODINGS: &[(&str, &str)] = &[("text_encoder.*", "ggml.q8_0")];
const NVFP4_ENCODINGS: &[(&str, &str)] = &[
    ("text_encoder.*", "ggml.q8_0"),
    ("transformer.transformer_blocks.*.attn.add_*_proj.weight", "int8.convrot"),
    ("transformer.transformer_blocks.*.attn.to_add_out.weight", "int8.convrot"),
    ("transformer.*blocks.*", "nvfp4"),
];

const fn flux2_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
    include: &'static [&'static str],
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate: None,
        model_class: "Flux2",
        component_use: FLUX2_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer", "text_encoder"],
            include,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    flux2_recipe("dev_fp8", "fp8", "DEV_FP8", "sha256:1b212842ce7a1431bed5a326777e4f036de6fc2daa64791563223077384ba0c6", "fp8.rowwise", DEV_INCLUDE, TE_Q8_ENCODINGS),
    flux2_recipe("dev_int8", "int8", "DEV_INT8", "sha256:69654e832f45aab29e417ca89db9b88dda78fbbc3b71d399e187941e17a0d137", "int8.convrot", DEV_INCLUDE, TE_Q8_ENCODINGS),
    flux2_recipe("dev_nvfp4", "nvfp4", "DEV_NVFP4", "sha256:1e45f49457db329512c843c0388b1a738ac01ce8c1aa35400136a710008e386f", "int8.convrot", DEV_INCLUDE, NVFP4_ENCODINGS),
    flux2_recipe("klein_fp8", "fp8", "KLEIN_FP8", "sha256:3f3dd12b21e5e68e2b611ddd9b4cc1b2da9f6d94e79fb6e022f345176190bb72", "fp8.rowwise", KLEIN_INCLUDE, TE_Q8_ENCODINGS),
    flux2_recipe("klein_int8", "int8", "KLEIN_INT8", "sha256:d62afb07d7277fc4c6af69b3b354700578f44a63baa91fd2b3a1976471f8f03f", "int8.convrot", KLEIN_INCLUDE, TE_Q8_ENCODINGS),
    flux2_recipe("klein_nvfp4", "nvfp4", "KLEIN_NVFP4", "sha256:6dae0e34c33882951e97fcb7197dfbde8c19ebb203a918fd118dbb8f3fd2dd58", "int8.convrot", KLEIN_INCLUDE, NVFP4_ENCODINGS),
];

/// Canonical specification for `_/flux-2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/flux-2",
    aliases: &["_/flux2", "_/flux-2-klein", "_/flux.2-klein"],
    release: "0.13.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "FLUX.2 Klein",
    summary: "Cozy text-to-image and reference editing with FLUX.2 Klein (9B default, 4B selectable)",
    runtime: RuntimeKind::Strassen,
    family: "flux2",
    application: "flux_2:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS_KEEP_UNCHANGED,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT
        .with_backends(cozy_plugin_spec::BACKENDS_CUDA_METAL),
};
