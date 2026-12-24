//! Built-in model specification for `_/hidream-o1`.

use cozy_plugin_spec::{
    AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind,
    PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec,
    RecipeSpec, RecommendedDefaultsSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec,
    WeightsOutputSpec, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    IMAGE_RESULT_JSON, NATURAL_VISUAL_EDIT_RULES, NATURAL_VISUAL_RULES, OPT_FLOAT_TYPE_JSON,
    OPT_INT_TYPE_JSON, RETIRED_INSTRUCTIONS, quantize_entrypoint, weights_output,
};

const HIDREAM_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\"}],\"max\":10,\"promote_edit_to_front\":true}}";
const HIDREAM_PICTURES_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"default\":\"\",\"name\":\"name\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":null,\"name\":\"box\",\"type\":{\"union\":[\"null\",{\"list\":\"float\"}]},\"wire\":\"optional\"}]}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "HiDream-O1-Image: 50 UniPC steps with CFG 5.0 over the first 40. The model HiDream recommends for editing.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default = "", type_json = HIDREAM_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 10, type_json = HIDREAM_PICTURES_TYPE_JSON)]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(default = true)]
    pub guidance_interval: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "HiDream-O1-Image-Dev: 28 distilled steps, no CFG. A one-picture edit samples flow-match Euler.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default = "", type_json = HIDREAM_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 10, type_json = HIDREAM_PICTURES_TYPE_JSON)]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
}

const fn hidream_slot(default_ref: &'static str) -> SlotSpec {
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some(default_ref),
        class: Some("HiDreamO1"),
        components: &["model"],
        component_use: &[("generate", &["model"])],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    }
}

const GENERATE_SLOTS: &[SlotSpec] = &[hidream_slot("hidream-ai/hidream-o1@0.1.0")];
const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[hidream_slot("hidream-ai/hidream-o1-dev@0.1.0")];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("bf16"),
    weights_output("int8"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("hidream_o1")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("HiDream-O1", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("hidream_o1")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    quantize_entrypoint(QUANTIZE_WEIGHTS_OUTPUTS),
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
                summary: Some("High-detail text-to-image and reference editing with HiDream-O1-Image (Full CFG and Dev)."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "illustration", "cinematic", "typography"],
                rules: NATURAL_VISUAL_RULES,
                edit_rules: Some(NATURAL_VISUAL_EDIT_RULES),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("blurry, low quality, deformed, distorted anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, jpeg artifacts"),
                avoid: &["fragmented tag soup when natural prose is expected", "ambiguous spatial relationships between multiple subjects", "unrequested text overlays"],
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
                    cfg: Some(5.0),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const fn hidream_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
    components: &'static [&'static str],
    include: &'static [&'static str],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "HiDreamO1",
        component_use: &[("generate", &["model"])],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components,
            include,
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    hidream_recipe("bf16", "BF16", "sha256:41f57e63a8b54cb37918725a0a6427012c71a0e9a19c5605f3aa15f802685383", "bf16", &[], &[]),
    hidream_recipe(
        "int8",
        "INT8",
        "sha256:9c204628d1bf41068259029c4625e52f0019b7d70a604541a970360a0d55e142",
        "int8.convrot",
        &["model"],
        &[
            "model.model.language_model.layers.*.self_attn.[qk]_proj.weight",
            "model.model.language_model.layers.*.mlp.gate_proj.weight",
            "model.model.language_model.layers.*.mlp.up_proj.weight",
        ],
    ),
];

/// Canonical specification for `_/hidream-o1`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/hidream-o1",
    aliases: &["_/hidream_o1"],
    release: "0.4.0",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "HiDream-O1",
    summary: "Cozy text-to-image and reference editing with HiDream-O1-Image, full and Dev",
    runtime: RuntimeKind::Strassen,
    family: "hidream-o1",
    application: "hidream_o1:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: None,
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
