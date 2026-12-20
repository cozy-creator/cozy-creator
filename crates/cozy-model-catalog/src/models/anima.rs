//! Built-in model specification for `_/anima`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Anima Base 1.0 image, as a WebP: from words, an inpaint control map, or a start picture.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(default = "")]
    pub prompt: String,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(default = 0.9, gt = 0.0, le = 1.0, advanced)]
    pub strength: f64,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"inpaint\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(default = 0.15, range(0.0..=1.0))]
    pub cfg_interval_start: f64,
    #[cozy(default = 0.7, range(0.0..=1.0))]
    pub cfg_interval_stop: f64,
    #[cozy(default = 0.0, range(0.0..=1.0))]
    pub first_block_cache: f64,
    #[cozy(staged_media(image), alias = "mask_image", alias = "inpaint_mask")]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Anima Base 1.0 on a canvas: `generate` from the box. A start picture or inpaint mask makes it an edit.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(default = "")]
    pub prompt: String,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(default = 0.9, gt = 0.0, le = 1.0, advanced)]
    pub strength: f64,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"inpaint\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices("1", "2.25", "4"), default = "4", extra_json = "{\"options\":{\"1\":\"1 MP\",\"2.25\":\"2.25 MP\",\"4\":\"4 MP\"}}")]
    pub megapixels: String,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    #[cozy(staged_media(image), alias = "mask_image", alias = "inpaint_mask")]
    pub mask: Option<StagedMedia>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("circlestone-labs/anima@1.0.0"),
        class: Some("AnimaModel"),
        component_use: &[
            ("latents", &["vae"]),
            ("render", &["text_conditioner", "text_encoder", "transformer", "vae"]),
        ],
        loras: Some(&["text_conditioner", "transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "inpaint",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("kohya-ss/lllite-inpainting@0.1.0"),
        class: Some("LLLite"),
        components: &["model"],
        component_use: &[
            ("armed", &["model"]),
            ("condition", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"inpaint\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("circlestone-labs/anima@1.0.0"),
        class: Some("AnimaModel"),
        component_use: &[
            ("latents", &["vae"]),
            ("render", &["text_conditioner", "text_encoder", "transformer", "vae"]),
        ],
        loras: Some(&["text_conditioner", "transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "inpaint",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("kohya-ss/lllite-inpainting@0.1.0"),
        class: Some("LLLite"),
        components: &["model"],
        component_use: &[
            ("armed", &["model"]),
            ("condition", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"inpaint\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "fp8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("anima")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("anima")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Image", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "anima",
                label: "Anima",
                edit_id: None,
                edit_label: None,
                dialect: "danbooru",
                summary: Some("Dedicated Danbooru-tag anime and stylized illustration generation with Anima."),
                capabilities: &["t2i", "edit", "ref"],
                styles: &["anime", "nsfw-anime", "illustration"],
                rules: "You are an expert prompt writer for Anima (Danbooru-tag anime and illustration model).\nFormat the prompt strictly in Anima's Danbooru tag dialect:\n1. Lead with `masterpiece, best quality, newest` (explicitly avoid Pony `score_9` / `score_8_up` prefixes).\n2. Follow with crisp, structured comma-separated Danbooru visual tags ordered by: subject count (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics) & character traits, hair/eyes, outfit, pose, expression, lighting/color palette, environment/background, and camera framing.\n3. When reference images are attached, describe their concrete visual traits as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Avoid bloated prose paragraphs, unsolicited signage, or markdown.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("worst quality, low quality, score_1, score_2, score_3, bad anatomy, bad hands, extra digits, missing fingers, artist name, blurry, watermark, jpeg artifacts, chromatic aberration"),
                avoid: &["Pony score_9 or score_8_up positive prefixes", "verbose multi-paragraph prose", "markdown headings or code fences"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.35,
                    edit_temperature: None,
                    max_tokens: 512,
                    edit_max_tokens: None,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: Some(5.0),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["3:4", "2:3", "1:1", "4:3", "16:9", "9:16"],
                }),
                visual_traits_only: true,
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "anima",
        export: "FP8",
        fingerprint: "sha256:21f31dbda0a9da110d6dad86ef394ce8cdaa22d162ed6bc0b8ca38591af6c72d",
        calibrate: None,
        model_class: "AnimaModel",
        component_use: &[
            ("latents", &["vae"]),
            ("render", &["text_conditioner", "text_encoder", "transformer", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer"],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "anima",
        export: "INT8",
        fingerprint: "sha256:ec83b781c9bf0690c27fb502530a8c04fd59f41bdc53791f50d2d53c115226a2",
        calibrate: None,
        model_class: "AnimaModel",
        component_use: &[
            ("latents", &["vae"]),
            ("render", &["text_conditioner", "text_encoder", "transformer", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn[12].to_[qkv].weight", "transformer.transformer_blocks.*.attn[12].to_out.0.weight", "transformer.transformer_blocks.*.ff.net.*weight", "text_encoder.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
    RetiredFieldSpec { name: "reference_strength", reason: "The `reference_strength` option is retired on Anima; Anima does not support image prompt references." },
];

/// Canonical specification for `_/anima`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/anima",
    aliases: &[],
    release: "0.13.1",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "Anima",
    summary: "Anima anime images for Cozy: text, pictures and control maps",
    runtime: RuntimeKind::Strassen,
    family: "anima",
    application: "anima:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "danbooru",
        edit_first: true,
        native_rewriter: None,
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
