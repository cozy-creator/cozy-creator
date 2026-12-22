// Metadata only. Compiled by cozy-model-catalog, independent of the execution crate.

use std::collections::BTreeMap;

use cozy_plugin_spec::{
    AspectRatio, AssetEntry, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec,
    NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind,
    PackageAssetBundle, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec,
    RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind,
    SlotSpec, StagedMedia, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::IMAGE_RESULT_JSON;

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Klein Base, 50 steps with CFG 4: text to image, or an edit of up to ten ordered pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<ref_image_{i}>\",\"when\":\"size(request.boxes) > 0 || (request.regions != null && size(request.regions) > 0)\"},{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(default)]
    pub boxes: BTreeMap<String, Vec<f64>>,
    #[cozy(omissible, ge = 1, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default = true)]
    pub prompt_drafting: bool,
    #[cozy(omissible, ge = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "The distilled Klein, 16 steps, no guidance: text to image, or an edit of up to ten ordered pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<ref_image_{i}>\",\"when\":\"size(request.boxes) > 0 || (request.regions != null && size(request.regions) > 0)\"},{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(default)]
    pub boxes: BTreeMap<String, Vec<f64>>,
    #[cozy(omissible, ge = 1, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default = true)]
    pub prompt_drafting: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "FLUX.3 Klein on a canvas, upsampled: the distilled model, or Base, which loads only when asked for.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<ref_image_{i}>\",\"when\":\"size(request.boxes) > 0 || (request.regions != null && size(request.regions) > 0)\"},{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(default)]
    pub boxes: BTreeMap<String, Vec<f64>>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default = true, advanced, hidden)]
    pub prompt_drafting: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: Klein edits it at the size asked, the picture Lanczos-upscaled to the canvas both as the reference and, below `denoise`, as the start.")]
pub struct UpscaleInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    #[cozy(choices(2, 4), default = 4)]
    pub megapixels: i64,
    #[cozy(default = 0.35, gt = 0.0, le = 1.0, advanced, alias = "strength")]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-3-klein-base@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        class: Some("Upsampler"),
        components: &["model"],
        component_use: &[
            ("upsample", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-3-klein@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        class: Some("Upsampler"),
        components: &["model"],
        component_use: &[
            ("upsample", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "full",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-base@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        needs: Some("!request.turbo"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        needs: Some("request.turbo"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        class: Some("Upsampler"),
        components: &["model"],
        component_use: &[
            ("upsample", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-3-klein@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("FLUX.3 Klein", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_result_json(IMAGE_RESULT_JSON),
];

const FLUX3_PROMPT_RULES: &str = include_str!("../assets/prompt_rules.txt");
const FLUX3_PROMPT_EDIT_RULES: &str = include_str!("../assets/prompt_edit_rules.txt");

/// Exact verbatim `t2i` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
const FLUX3_PUP_SYSTEM_T2I: &str = include_str!("../assets/pup_system_t2i.txt");

/// Exact verbatim `i2i` system prompt from `black-forest-labs/flux-3-image-klein-pup/system_prompts.json`.
const FLUX3_PUP_SYSTEM_I2I: &str = include_str!("../assets/pup_system_i2i.txt");

/// Static prompt-enhancer & upsampler template assets (`cr-439`).
pub const ASSETS: PackageAssetBundle = PackageAssetBundle::new(&[
    AssetEntry::text("assets/prompt_rules.txt", FLUX3_PROMPT_RULES),
    AssetEntry::text("assets/prompt_edit_rules.txt", FLUX3_PROMPT_EDIT_RULES),
    AssetEntry::text("assets/pup_system_t2i.txt", FLUX3_PUP_SYSTEM_T2I),
    AssetEntry::text("assets/pup_system_i2i.txt", FLUX3_PUP_SYSTEM_I2I),
]);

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
                summary: Some("Next-generation FLUX.3 Klein text-to-image, reference editing, and regional layout control (distilled and base)."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "cinematic", "illustration", "typography"],
                rules: FLUX3_PROMPT_RULES,
                edit_rules: Some(FLUX3_PROMPT_EDIT_RULES),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("blurry, low quality, deformed anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, jpeg artifacts"),
                avoid: &["danbooru tag lists or weighted parentheses syntax", "empty quality filler words", "unrequested text or logos in the background"],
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
                    cfg: Some(4.0),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:2", "2:3", "3:4", "4:3", "16:9", "9:16"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
];

const PROMPTING: PromptingSpec = PromptingSpec {
    dialect: "natural",
    edit_first: true,
    native_rewriter: Some(NativeRewriterSpec {
        label: "FLUX.3 Klein Upsampler",
        description: "FLUX.3 Klein native Qwen3.5-9B prompt upsampler",
        target: "qwen3.5/ask",
        t2i_slots: &["expander"],
        i2i_slots: &["expander"],
        system_t2i: NativeSystemPrompt::Static(FLUX3_PUP_SYSTEM_T2I),
        system_i2i: NativeSystemPrompt::Static(FLUX3_PUP_SYSTEM_I2I),
        user_t2i: NativeUserFormat::OptionalAspectPrefix {
            prefix: "TARGET CANVAS: ",
            sep: "\n",
        },
        user_i2i: NativeUserFormat::PlainDraft,
        temperature: 0.0,
        max_tokens: 3584,
        top_p: Some(0.95),
        presence_penalty: Some(1.5),
        edit_presence_penalty: Some(0.0),
        thinking: Some(false),
        unwrap: NativeOutputUnwrapSpec::None,
        ..NativeRewriterSpec::DEFAULT
    }),
    supports_negative: true,
};

pub(super) const MODEL: ModelSpec = ModelSpec {
    id: "_/flux.3-klein",
    aliases: &["_/flux-3-klein", "_/flux3-klein"],
    release: "0.13.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "FLUX.3 Klein",
    summary: "Cozy text-to-image and reference editing with FLUX.3 Klein, distilled and base",
    runtime: RuntimeKind::Strassen,
    family: "flux3-klein",
    application: "flux_3_klein:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PROMPTING,
    prompting_profiles: PROMPTING_PROFILES,
    recipes: &[],
    retired_fields: RETIRED_FIELDS,
};
