// Metadata only. Compiled by cozy-model-catalog, independent of the execution crate.

use cozy_plugin_spec::{
    AspectRatio, CanvasPolicy, EntrypointSpec, EstimateSpec, ModelInputs, ModelSpec, OutputKind, PromptInput,
    PromptForm, PromptingSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec,
    entrypoint_spec,
};

use crate::shared::{
    EDIT_FRAME_TYPE_JSON, EditFrame, IMAGE_RESULT_JSON, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON,
};

const IDEOGRAM_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Ideogram 4.6 dev (9.3B CFG-free 12-step): text-to-image and multi-reference image editing.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, type_json = IDEOGRAM_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(inferable)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, inferable, extra_json = "{\"max\":16}", type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
    #[cozy(default = false, hidden, inferable, extra_json = crate::shared::keep_size_json!(16, 16384))]
    pub keep_size: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Ideogram 4.6 dev on a canvas: 12-step CFG-free text-to-image and multi-reference editing.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), default, type_json = IDEOGRAM_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(inferable, extra_json = "{\"ratios\":{\"max\":6,\"min\":0.16666666666666666}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4, 8, 16), default = 4, inferable)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
    #[cozy(default = false, hidden, inferable, extra_json = crate::shared::keep_size_json!(16, 16384))]
    pub keep_size: bool,
}

pub(super) const IDEOGRAM_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("decode", &["vae"]),
    ("denoise", &["transformer"]),
    ("encode_references", &["vae"]),
];

const SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("ideogram-ai/ideogram-4-6-dev@0.1.0"),
        class: Some("Ideogram46"),
        components: &["transformer", "vae"],
        component_use: IDEOGRAM_COMPONENT_USE,
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("qwen/qwen3-vl-8b-instruct@0.1.1"),
        class: Some("Qwen3VLTextEncoder"),
        components: &["model"],
        component_use: &[("encode", &["model"])],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        label: Some("Text encoder"),
        ..SlotSpec::EMPTY
    },
];

/// A step takes `t * (1 + 0.0585 * t)` of its thousands of tokens `t`, attention being the quadratic part: fitted on an RTX PRO 4500 at
/// 9.9, 18.4 and 58.5 thousand (1.13, 2.78 and 18.7 s). A token is 16 x 16 pixels of the canvas or 32 x 32 of a reference; an edit that
/// names no size has its source's.
const GENERATE_SIZE: &[(&str, &str)] = &[
    ("steps", "has(request.steps) && request.steps != null ? double(request.steps) : 12.0"),
    ("work", "sum([(request.megapixels != null ? 4.096 * min(double(request.megapixels), 16.0) : (request.aspect_ratio == null && request.edit_frame == null && request.prompt.references.exists(r, has(r.role) && r.role == \"edit\") ? 3.906 * min(megapixels(request.prompt.references.filter(r, has(r.role) && r.role == \"edit\")[0].file), 16.777) : 16.384)) + 0.977 * sum(request.prompt.references.map(r, min(megapixels(r.file), 16.777)))].map(t, t * (1.0 + 0.0585 * t)))"),
];
const IMAGE_SIZE: &[(&str, &str)] = &[
    ("work", "sum([4.096 * double(request.megapixels) + 0.977 * sum(request.prompt.references.map(r, min(megapixels(r.file), 16.777)))].map(t, t * (1.0 + 0.0585 * t)))"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(SLOTS)
        .with_estimate(EstimateSpec { size: GENERATE_SIZE, ms: "" })
        .with_module("ideogram_4_6")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(SLOTS)
        .with_estimate(EstimateSpec { size: IMAGE_SIZE, ms: "" })
        .with_module("ideogram_4_6")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_tool("Ideogram 4.6", "image")
        .with_router_priority(70)
        .with_result_json(IMAGE_RESULT_JSON),
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec {
        name: "diff_snapback",
        reason: "The `diff_snapback` option is retired on Ideogram 4.6; use `<edit:name>` in your prompt to edit an image in place with automatic detail preservation.",
    },
    RetiredFieldSpec {
        name: "instructions",
        reason: "The `instructions` field is retired; use `prompt` instead.",
    },
    RetiredFieldSpec {
        name: "keep_unchanged",
        reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference.",
    },
    RetiredFieldSpec {
        name: "snapback",
        reason: "The `snapback` option is retired on Ideogram 4.6; use `<edit:name>` in your prompt to edit an image in place with automatic detail preservation.",
    },
];

const PROMPTING: PromptingSpec = PromptingSpec {
    form: Some(PromptForm::Json { keys: &["high_level_description", "compositional_deconstruction"], with_media: &["instruction_caption"] }),
    edit_first: true,
    capabilities: &["t2i", "edit", "ref", "typography"],
    styles: &["typography", "illustration", "graphic-design", "realistic"],
    supports_negative: false,
    recommended: Some(RecommendedDefaultsSpec {
        cfg: None,
        steps: Some(12),
        megapixels: Some(4.0),
        aspect_ratios: &["1:1", "2:3", "3:4", "4:5", "16:9", "9:16"],
    }),
    native_rewriter: None,
};

pub(super) const MODEL: ModelSpec = ModelSpec {
    id: "_/ideogram-4-6",
    aliases: &["_/ideogram-4.6", "_/ideogram46"],
    title: "Ideogram 4.6",
    summary: "Cozy text-to-image and multi-reference editing with Ideogram 4.6 dev (12-step CFG-free + Snapback)",
    runtime: RuntimeKind::Strassen,
    family: "ideogram-4-6",
    application: "ideogram_4_6:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy {
        grid: 16,
        min_side: 256,
        max_side: 8192,
        max_mp: 16.0,
        default_mp: 4.0,
    }),
    prompting: PROMPTING,
    prompt_guide: Some(include_str!("../PROMPT_GUIDE.md")),
    recipes: &[],
    retired_fields: RETIRED_FIELDS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
