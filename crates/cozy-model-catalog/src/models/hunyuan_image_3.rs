//! Built-in model specification for `_/hunyuan-image-3`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput, TEXT_RESULT_JSON};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "HunyuanImage 3.0 Instruct-Distil, 8 steps at guidance 2.5: text to image, or an edit of up to three pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 3, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"图{n}\"}],\"max\":3,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 3, alias = "references", alias = "reference_images", alias = "images", type_json = "{\"list\":{\"fields\":[{\"name\":\"name\",\"type\":\"str\"},{\"name\":\"image\",\"type\":{\"asset\":\"image\"}}],\"name\":\"Picture\"}}")]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    #[cozy(ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "HunyuanImage 3.0 Instruct, 50 steps with CFG 2.5: text to image, or an edit of up to three pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 3, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"图{n}\"}],\"max\":3,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 3, alias = "references", alias = "reference_images", alias = "images", type_json = "{\"list\":{\"fields\":[{\"name\":\"name\",\"type\":\"str\"},{\"name\":\"image\",\"type\":{\"asset\":\"image\"}}],\"name\":\"Picture\"}}")]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    #[cozy(ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "HunyuanImage 3.0 on a canvas: Instruct-Distil (8 steps), or Instruct (50 steps).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 3, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"图{n}\"}],\"max\":3,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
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
    #[cozy(type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    pub seed: Option<u64>,
}

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("tencent/hunyuan-image-3-instruct-distil@0.1.1"),
        class: Some("HunyuanImage3"),
        components: &["model"],
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        lora_target: Some("model"),
        loras: Some(&["model"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("tencent/hunyuan-image-3-instruct@0.1.1"),
        class: Some("HunyuanImage3"),
        components: &["model"],
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        lora_target: Some("model"),
        loras: Some(&["model"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "full",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("tencent/hunyuan-image-3-instruct@0.1.1"),
        class: Some("HunyuanImage3"),
        components: &["model"],
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        lora_target: Some("model"),
        loras: Some(&["model"]),
        needs: Some("!request.turbo"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("tencent/hunyuan-image-3-instruct-distil@0.1.1"),
        class: Some("HunyuanImage3"),
        components: &["model"],
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        lora_target: Some("model"),
        loras: Some(&["model"]),
        needs: Some("request.turbo"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const THINK_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("tencent/hunyuan-image-3-instruct-distil@0.1.1"),
        class: Some("HunyuanImage3"),
        components: &["model"],
        component_use: &[
            ("think", &["model"]),
        ],
        lora_target: Some("model"),
        loras: Some(&["model"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "nvfp4",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "w4a8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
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
        .with_result_json(TEXT_RESULT_JSON),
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
                id: "flux-2",
                label: "Natural Visual",
                edit_id: Some("flux-2-edit"),
                edit_label: Some("Natural Visual (Edit)"),
                dialect: "natural",
                summary: Some("83B MoE think-and-paint text-to-image and multi-picture editing with HunyuanImage 3.0 Instruct and Distil."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "illustration", "cinematic", "typography"],
                rules: "You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.\nWhen reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.\nNever add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):\n1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).\n2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.\n3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece').\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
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

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "hunyuan_image_3.quantize",
        export: "INT8",
        fingerprint: "sha256:9f0d0f8772e927848304964f3348e48c550c1fd952b97e29a8d8e6292f4a1c01",
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.layers.*.self_attn.qkv_proj.weight", "model.model.layers.*.self_attn.o_proj.weight", "model.model.layers.*.mlp.shared_mlp.*_proj.weight", "model.model.layers.*.mlp.experts.*.*_proj.weight", "model.lm_head.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "hunyuan_image_3.quantize",
        export: "NVFP4",
        fingerprint: "sha256:4a90d6e095a93e6126c16465cf487779f59d7023c42a3db9d51b2c7c8949e902",
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.layers.*.self_attn.qkv_proj.weight", "model.model.layers.*.self_attn.o_proj.weight", "model.model.layers.*.mlp.shared_mlp.*_proj.weight", "model.model.layers.*.mlp.experts.*.*_proj.weight", "model.lm_head.weight"],
            exclude: &[],
            encodings: &[
                ("model.model.layers.*.mlp.experts.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "hunyuan_image_3.quantize",
        export: "W4A8",
        fingerprint: "sha256:88f4c17a65c1b299272b85f2b67c5c75a8a730b65c38b0a1a5f42228430b8303",
        calibrate: None,
        model_class: "HunyuanImage3",
        component_use: &[
            ("paint", &["model"]),
            ("pick_size", &["model"]),
            ("think", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.layers.*.self_attn.qkv_proj.weight", "model.model.layers.*.self_attn.o_proj.weight", "model.model.layers.*.mlp.shared_mlp.*_proj.weight", "model.model.layers.*.mlp.experts.*.*_proj.weight", "model.lm_head.weight"],
            exclude: &[],
            encodings: &[
                ("model.model.layers.*.mlp.experts.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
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
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
