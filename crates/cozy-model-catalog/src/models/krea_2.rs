//! Built-in model specification for `_/krea-2`.

use cozy_plugin_spec::{
    AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind,
    PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec,
    RecipeSpec, RecommendedDefaultsSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec,
    StagedMedia, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    FP8_INT8_WEIGHTS_OUTPUTS, GGML_DEFAULT_EXCLUDES, IMAGE_RESULT_JSON, NATURAL_VISUAL_EDIT_RULES,
    NATURAL_VISUAL_RULES, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON, RATIO_16_EXTRA_JSON,
    RETIRED_INSTRUCTIONS_KEEP_UNCHANGED, quantize_entrypoint,
};

const KREA_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}";
const KREA_CONTROL_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"depth\",\"inpaint\",\"lineart\",\"pose\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "The full model, Krea 2 Raw (or a fine-tune of it): 52 steps at guidance 3.5, 2048².", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, type_json = KREA_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(gt = 0.0, le = 1.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub denoise: Option<f64>,
    #[cozy(default, type_json = KREA_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
    #[cozy(omissible, ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(staged_media(image))]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "The fast model, Krea 2 Turbo (or a fine-tune of it): 8 steps without guidance at its fixed shift, 2048².", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), default, type_json = KREA_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(gt = 0.0, le = 1.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub denoise: Option<f64>,
    #[cozy(default, type_json = KREA_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
    #[cozy(staged_media(image))]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Krea 2 on a canvas: Turbo, or Raw, which loads only when asked for; an edit of the pictures it mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), default, type_json = KREA_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = RATIO_16_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(gt = 0.0, le = 1.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub denoise: Option<f64>,
    #[cozy(default, type_json = KREA_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
    #[cozy(staged_media(image))]
    pub mask: Option<StagedMedia>,
}

const RAW_REF: &str = "krea/krea-2@0.1.0";
const TURBO_REF: &str = "krea/krea-2-turbo@0.1.0";

const fn krea_model_slot(
    name: &'static str,
    required: bool,
    default_ref: &'static str,
    needs: Option<&'static str>,
    label: Option<&'static str>,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Checkpoint,
        required,
        default_ref: Some(default_ref),
        class: Some("Krea2DiT"),
        components: &["transformer"],
        component_use: &[("denoise", &["transformer"])],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        needs,
        encoded_leaves: Some("accept"),
        label,
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const fn krea_vae_slot(default_ref: &'static str) -> SlotSpec {
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some(default_ref),
        class: Some("Krea2VAE"),
        components: &["vae"],
        component_use: &[("decode", &["vae"]), ("encode_image", &["vae"])],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    }
}

const TEXT_ENCODER_SLOT: SlotSpec = SlotSpec {
    name: "text_encoder",
    kind: SlotKind::TextEncoder,
    required: true,
    default_ref: Some("dreamfast/qwen3-vl-4b-heretic@0.1.2"),
    class: Some("Krea2TextEncoder"),
    components: &["text_encoder"],
    component_use: &[
        ("encode", &["text_encoder"]),
        ("encode_pictures", &["text_encoder"]),
    ],
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
};

const fn krea_adapter_slot(
    name: &'static str,
    kind: SlotKind,
    default_ref: &'static str,
    needs: &'static str,
) -> SlotSpec {
    SlotSpec {
        name,
        kind,
        required: false,
        default_ref: Some(default_ref),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[("applied", &["transformer"])],
        loras: Some(&[]),
        needs: Some(needs),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    }
}

const EDIT_SLOT: SlotSpec = krea_adapter_slot("edit", SlotKind::Checkpoint, "conradlocke/identity-edit@0.1.0", "request.prompt.references.exists(r, r.type == \"image\")");
const DEPTH_SLOT: SlotSpec = krea_adapter_slot("depth", SlotKind::ControlNet, "patil/depth-control@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"depth\")");
const POSE_SLOT: SlotSpec = krea_adapter_slot("pose", SlotKind::ControlNet, "thedeoxen/pose-control@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"pose\")");
const LINEART_SLOT: SlotSpec = krea_adapter_slot("lineart", SlotKind::ControlNet, "cierpliwy/lineart-edit@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")");
const INPAINT_SLOT: SlotSpec = krea_adapter_slot("inpaint", SlotKind::ControlNet, "cierpliwy/inpaint-edit@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"inpaint\")");

const GENERATE_SLOTS: &[SlotSpec] = &[
    krea_model_slot("model", true, RAW_REF, None, None),
    TEXT_ENCODER_SLOT,
    krea_vae_slot(RAW_REF),
    EDIT_SLOT,
    DEPTH_SLOT,
    POSE_SLOT,
    LINEART_SLOT,
    INPAINT_SLOT,
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    krea_model_slot("model", true, TURBO_REF, None, None),
    TEXT_ENCODER_SLOT,
    krea_vae_slot(TURBO_REF),
    EDIT_SLOT,
    DEPTH_SLOT,
    POSE_SLOT,
    LINEART_SLOT,
    INPAINT_SLOT,
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    krea_model_slot("full", false, RAW_REF, Some("!request.turbo"), Some("Full model")),
    krea_model_slot("model", false, TURBO_REF, Some("request.turbo"), Some("Fast model")),
    TEXT_ENCODER_SLOT,
    krea_vae_slot(TURBO_REF),
    EDIT_SLOT,
    DEPTH_SLOT,
    POSE_SLOT,
    LINEART_SLOT,
    INPAINT_SLOT,
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("krea_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("krea_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("krea_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Image", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    quantize_entrypoint(FP8_INT8_WEIGHTS_OUTPUTS),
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
                summary: Some("Aesthetic photography, editorial styling, and adapter-driven editing with Krea 2 (Raw and Turbo)."),
                capabilities: &["t2i", "edit", "ref"],
                styles: &["realistic", "editorial", "cinematic", "artistic"],
                rules: NATURAL_VISUAL_RULES,
                edit_rules: Some(NATURAL_VISUAL_EDIT_RULES),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("plastic skin, airbrushed, cgi, 3d render, oversaturated, deformed anatomy, bad hands, extra fingers, blurry, watermark, unsolicited text"),
                avoid: &["over-processed HDR or synthetic airbrushed descriptors", "booru tag syntax", "redundant quality buzzwords"],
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
                    cfg: Some(4.5),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:2", "2:3", "4:5", "16:9", "9:16"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const KREA_INCLUDE: &[&str] = &[
    "transformer.transformer_blocks.*.attn.to_*.weight",
    "transformer.transformer_blocks.*.ff.*.weight",
    "text_encoder.language_model.layers.*_proj.weight",
];

const fn krea_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "Krea2",
        component_use: &[],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer", "text_encoder"],
            include: KREA_INCLUDE,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings: &[("text_encoder.*", "ggml.q8_0")],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    krea_recipe("fp8", "FP8", "sha256:5b3d36a4dd35bc60fd1fb8f92386bf8b43f420eb1cc9cc5b2febd60603b1af5a", "fp8.rowwise"),
    krea_recipe("int8", "INT8", "sha256:ce6647908c57f82ef3821fe1b5a9ddff6402c9f13af61050fa72ac3f61deb17b", "int8.convrot"),
];

/// Canonical specification for `_/krea-2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/krea-2",
    aliases: &["_/krea2"],
    release: "0.12.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "Krea 2",
    summary: "Cozy Krea 2: Raw and Turbo, text to image, and through its community adapters edits, image-to-image and control maps",
    runtime: RuntimeKind::Strassen,
    family: "krea2",
    application: "krea_2:app",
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
    retired_fields: RETIRED_INSTRUCTIONS_KEEP_UNCHANGED,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
