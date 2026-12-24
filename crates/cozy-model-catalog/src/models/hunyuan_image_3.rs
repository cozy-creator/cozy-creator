//! Built-in model specification for `_/hunyuan-image-3`.

use cozy_plugin_spec::{
    AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec,
    NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec,
    PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec,
    RecommendedDefaultsSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia,
    ToolRole, WeightsOutputSpec, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    IMAGE_RESULT_JSON, NATURAL_VISUAL_EDIT_RULES, NATURAL_VISUAL_RULES, OPT_FLOAT_TYPE_JSON,
    OPT_INT_TYPE_JSON, RATIO_4_EXTRA_JSON, RETIRED_INSTRUCTIONS_KEEP_UNCHANGED, TEXT_RESULT_JSON,
    quantize_entrypoint, weights_output,
};

const HY3_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"图{n}\"}],\"max\":3,\"promote_edit_to_front\":true}}";
const HY3_PICTURES_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"name\":\"name\",\"type\":\"str\"},{\"name\":\"image\",\"type\":{\"asset\":\"image\"}}],\"name\":\"Picture\"}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "HunyuanImage 3.0 Instruct-Distil, 8 steps at guidance 2.5: text to image, or an edit of up to three pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 3, default, type_json = HY3_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 3, alias = "references", alias = "reference_images", alias = "images", type_json = HY3_PICTURES_TYPE_JSON)]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    #[cozy(ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "HunyuanImage 3.0 Instruct, 50 steps with CFG 2.5: text to image, or an edit of up to three pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 3, default, type_json = HY3_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 3, alias = "references", alias = "reference_images", alias = "images", type_json = HY3_PICTURES_TYPE_JSON)]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    #[cozy(ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "HunyuanImage 3.0 on a canvas: Instruct-Distil (8 steps), or Instruct (50 steps).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 3, default, type_json = HY3_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = RATIO_4_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4, 8, 16), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "think", summary = "HunyuanImage 3.0 native think-then-recaption prompt enhancer.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ThinkInput {
    #[cozy(default = "")]
    pub prompt: String,
    #[cozy(staged_media(image), default, max_items = 3)]
    pub images: Vec<StagedMedia>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 2048, ge = 1, alias = "max_new_tokens")]
    pub max_tokens: i64,
    #[cozy(default = true)]
    pub thinking: bool,
    #[cozy(type_json = OPT_FLOAT_TYPE_JSON)]
    pub temperature: Option<f64>,
    #[cozy(type_json = OPT_FLOAT_TYPE_JSON)]
    pub top_p: Option<f64>,
    pub seed: Option<u64>,
}

const DISTIL_REF: &str = "tencent/hunyuan-image-3-instruct-distil@0.1.1";
const INSTRUCT_REF: &str = "tencent/hunyuan-image-3-instruct@0.1.1";

const HY3_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("paint", &["model"]),
    ("pick_size", &["model"]),
    ("think", &["model"]),
];

const fn hy3_slot(
    name: &'static str,
    required: bool,
    default_ref: &'static str,
    component_use: &'static [(&'static str, &'static [&'static str])],
    needs: Option<&'static str>,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Checkpoint,
        required,
        default_ref: Some(default_ref),
        class: Some("HunyuanImage3"),
        components: &["model"],
        component_use,
        lora_target: Some("model"),
        loras: Some(&["model"]),
        needs,
        encoded_leaves: Some("accept"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[hy3_slot("model", true, DISTIL_REF, HY3_COMPONENT_USE, None)];
const GENERATE_SLOTS: &[SlotSpec] = &[hy3_slot("model", true, INSTRUCT_REF, HY3_COMPONENT_USE, None)];
const IMAGE_SLOTS: &[SlotSpec] = &[
    hy3_slot("full", false, INSTRUCT_REF, HY3_COMPONENT_USE, Some("!request.turbo")),
    hy3_slot("model", false, DISTIL_REF, HY3_COMPONENT_USE, Some("request.turbo")),
];
const THINK_SLOTS: &[SlotSpec] = &[hy3_slot("model", true, DISTIL_REF, &[("think", &["model"])], None)];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("int8"),
    weights_output("nvfp4"),
    weights_output("w4a8"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("hunyuan_image_3")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("hunyuan_image_3")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("hunyuan_image_3")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Image", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ThinkInput>(OutputKind::Text)
        .with_slots(THINK_SLOTS)
        .with_module("hunyuan_image_3")
        .with_memoize(true, &["seed"])
        .with_role(ToolRole::Utility)
        .with_result_json(TEXT_RESULT_JSON),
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
                summary: Some("83B MoE think-and-paint text-to-image and multi-picture editing with HunyuanImage 3.0 Instruct and Distil."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "illustration", "cinematic", "typography"],
                rules: NATURAL_VISUAL_RULES,
                edit_rules: Some(NATURAL_VISUAL_EDIT_RULES),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["contradictory instructions across multiple sentences", "tag spam or Pony/Danbooru quality prefixes", "unsolicited lettering or logos"],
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
                    steps: Some(20),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const HY3_INCLUDE: &[&str] = &[
    "model.model.layers.*.self_attn.qkv_proj.weight",
    "model.model.layers.*.self_attn.o_proj.weight",
    "model.model.layers.*.mlp.shared_mlp.*_proj.weight",
    "model.model.layers.*.mlp.experts.*.*_proj.weight",
    "model.lm_head.weight",
];

const fn hy3_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: HY3_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: HY3_INCLUDE,
            exclude: &[],
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    hy3_recipe("int8", "INT8", "sha256:9f0d0f8772e927848304964f3348e48c550c1fd952b97e29a8d8e6292f4a1c01", &[]),
    hy3_recipe("nvfp4", "NVFP4", "sha256:4a90d6e095a93e6126c16465cf487779f59d7023c42a3db9d51b2c7c8949e902", &[("model.model.layers.*.mlp.experts.*", "nvfp4")]),
    hy3_recipe("w4a8", "W4A8", "sha256:88f4c17a65c1b299272b85f2b67c5c75a8a730b65c38b0a1a5f42228430b8303", &[("model.model.layers.*.mlp.experts.*", "w4a8.convrot")]),
];

/// Canonical specification for `_/hunyuan-image-3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/hunyuan-image-3",
    aliases: &["_/hunyuan-image3"],
    release: "0.13.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "HunyuanImage 3.0",
    summary: "Tencent HunyuanImage 3.0 Instruct & Distil: 83B MoE think-and-paint text-to-image and multi-picture editing",
    runtime: RuntimeKind::Strassen,
    family: "hunyuan-image-3",
    application: "hunyuan_image_3:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_TURBO_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 16.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "HunyuanImage 3.0 Think",
            description: "HunyuanImage 3.0 native think & recaption",
            target: "hunyuan-image-3/think",
            t2i_slots: &["model", "full"],
            i2i_slots: &["model", "full"],
            excluded_entrypoints: &["quantize", "think"],
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            user_t2i: NativeUserFormat::PlainDraft,
            user_i2i: NativeUserFormat::PlainDraft,
            temperature: 0.7,
            max_tokens: 2048,
            top_p: Some(0.95),
            thinking: Some(true),
            unwrap: NativeOutputUnwrapSpec::JsonField(&["recaption", "prompt"]),
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS_KEEP_UNCHANGED,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
