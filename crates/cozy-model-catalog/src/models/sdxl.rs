//! Built-in model specification for `_/sdxl`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "SDXL 1.0 image, as a WebP: from words, steered by the pictures they mention and by control maps, or from a start picture.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{description}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: Option<StagedMedia>,
    #[cozy(default = 0.9, gt = 0.0, le = 1.0, advanced, alias = "denoise")]
    pub strength: f64,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"inpaint\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(default = 0.4, range(0.0..=2.0), advanced)]
    pub reference_strength: f64,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(type_json = "{\"union\":[\"bool\",\"null\"]}")]
    pub hidiffusion: Option<bool>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "SDXL on a canvas: `generate` from the box. Mentioned pictures steer it, a start picture makes it an edit.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{description}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: Option<StagedMedia>,
    #[cozy(default = 0.9, gt = 0.0, le = 1.0, advanced, alias = "denoise")]
    pub strength: f64,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"inpaint\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(default = 0.4, range(0.0..=2.0), advanced)]
    pub reference_strength: f64,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4, 8, 16), default = 4)]
    pub megapixels: i64,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: Lanczos to the size asked, then SDXL img2img over the whole canvas (DPM++ 2M Karras).")]
pub struct UpscaleInput {
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: StagedMedia,
    #[cozy(choices(2, 4, 8), default = 8)]
    pub megapixels: i64,
    #[cozy(default = 0.2, gt = 0.0, le = 1.0, advanced, alias = "strength")]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("stabilityai/sdxl@1.0.0"),
        class: Some("SdxlModel"),
        components: &["text_encoder", "text_encoder_2", "unet", "vae"],
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        loras: Some(&["text_encoder", "text_encoder_2", "unet"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "controlnet",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("xinsir/controlnet-union-sdxl-promax@0.1.0"),
        class: Some("ControlNet"),
        components: &["model"],
        component_use: &[
            ("armed", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0)"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "image_encoder",
        kind: SlotKind::VisionEncoder,
        required: false,
        default_ref: Some("laion/clip-vit-h-14-laion2b-s32b-b79k@0.1.0"),
        class: Some("ImageEncoder"),
        components: &["model"],
        component_use: &[
            ("tokens", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.reference_strength > 0 && request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "ip_adapter",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("h94/ip-adapter-plus-sdxl-vit-h@0.1.0"),
        class: Some("IPAdapter"),
        components: &["model"],
        component_use: &[
            ("armed", &["model"]),
            ("tokens", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.reference_strength > 0 && request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_identity",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("deepinsight/buffalo-l@0.1.0"),
        class: Some("FaceRecognizer"),
        components: &["recognition"],
        component_use: &[
            ("identities", &["recognition"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_adapter",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("h94/ip-adapter-faceid-plusv2-sdxl@0.1.0"),
        class: Some("FaceIDAdapter"),
        components: &["image_proj", "ip_adapter"],
        component_use: &[
            ("armed", &["ip_adapter"]),
            ("tokens", &["image_proj"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("h94/ip-adapter-faceid-plusv2-sdxl-lora@0.1.0"),
        class: Some("FaceLoRA"),
        components: &["unet"],
        component_use: &[
            ("applied", &["unet"]),
        ],
        loras: Some(&[]),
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
        default_ref: Some("stabilityai/sdxl@1.0.0"),
        class: Some("SdxlModel"),
        components: &["text_encoder", "text_encoder_2", "unet", "vae"],
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        loras: Some(&["text_encoder", "text_encoder_2", "unet"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "controlnet",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("xinsir/controlnet-union-sdxl-promax@0.1.0"),
        class: Some("ControlNet"),
        components: &["model"],
        component_use: &[
            ("armed", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0)"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "image_encoder",
        kind: SlotKind::VisionEncoder,
        required: false,
        default_ref: Some("laion/clip-vit-h-14-laion2b-s32b-b79k@0.1.0"),
        class: Some("ImageEncoder"),
        components: &["model"],
        component_use: &[
            ("tokens", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.reference_strength > 0 && request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "ip_adapter",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("h94/ip-adapter-plus-sdxl-vit-h@0.1.0"),
        class: Some("IPAdapter"),
        components: &["model"],
        component_use: &[
            ("armed", &["model"]),
            ("tokens", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("request.reference_strength > 0 && request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_identity",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("deepinsight/buffalo-l@0.1.0"),
        class: Some("FaceRecognizer"),
        components: &["recognition"],
        component_use: &[
            ("identities", &["recognition"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_adapter",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("h94/ip-adapter-faceid-plusv2-sdxl@0.1.0"),
        class: Some("FaceIDAdapter"),
        components: &["image_proj", "ip_adapter"],
        component_use: &[
            ("armed", &["ip_adapter"]),
            ("tokens", &["image_proj"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "face_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("h94/ip-adapter-faceid-plusv2-sdxl-lora@0.1.0"),
        class: Some("FaceLoRA"),
        components: &["unet"],
        component_use: &[
            ("applied", &["unet"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("stabilityai/sdxl@1.0.0"),
        class: Some("SdxlModel"),
        components: &["text_encoder", "text_encoder_2", "unet", "vae"],
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        loras: Some(&["text_encoder", "text_encoder_2", "unet"]),
        encoded_leaves: Some("accept"),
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
    WeightsOutputSpec {
        output_id: "w4a8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("sdxl")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("sdxl")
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
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("sdxl")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_result_json(IMAGE_RESULT_JSON),
];

const SDXL_FIDELITY_RULES: &[&str] = &[
    "SDXL prompt fidelity (mandatory): preserve every concrete foreground subject, held object/prop, action, and trigger token from the user's draft — never drop a requested prop or action (e.g. \"holding a glowing parcel\") in favor of generic camera/lighting filler. If the draft uses explicit SDXL emphasis weights such as `(phrase:1.2)` or `(tag:0.8)`, keep those exact parenthesized weighted expressions verbatim in the positive prompt.",
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "sdxl",
                label: "SDXL",
                edit_id: None,
                edit_label: None,
                dialect: "natural",
                summary: Some("General-purpose Stable Diffusion XL base and artistic fine-tune checkpoints (CLIP 77-token window, CFG + LoRAs)."),
                capabilities: &["t2i", "ref"],
                styles: &["illustration", "realistic", "artistic"],
                rules: "You are an expert prompt writer for photorealistic and fine-art SDXL checkpoints (e.g. CyberRealistic XL, epiCRealism XL, Juggernaut XL, RealVisXL).\nWrite a crisp, front-loaded natural photography or fine-art prompt of strictly 40-55 words so it fits comfortably inside CLIP's 75-77-token window: front-load the primary subject, concrete physical traits and action, natural skin/material texture, lighting direction and mood, camera lens/aperture, and clean framing.\nUse zero booru/Danbooru or Pony `score_9` tags, and avoid empty keyword spam ('8k', 'masterpiece', 'ultra detailed').\nDo NOT invent unsolicited signage, menus, slogans, or random lettering; never describe readable signs or menus, keep incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and NEVER invent extra taglines beyond the user's exact quoted strings. Output only the prompt text.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("blurry, lowres, bad anatomy, deformed hands, extra fingers, watermark, signature, text, jpeg artifacts, worst quality, low quality"),
                avoid: &["exceeding CLIP's 77-token window with long rambling paragraphs", "Pony score_9 or Danbooru tag prefixes on base SDXL checkpoints", "unsolicited background signs or keyword spam (8k, masterpiece)"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.4,
                    edit_temperature: None,
                    max_tokens: 256,
                    edit_max_tokens: None,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: Some(7.0),
                    steps: Some(30),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:4", "4:3", "2:3", "3:2", "16:9", "9:16"],
                }),
                visual_traits_only: true,
                extra_hard_rules: SDXL_FIDELITY_RULES,
                ..PromptDialectSpec::DEFAULTS
            },
            PromptDialectSpec {
                key: "illustrious",
                id: "dialect-illustrious",
                label: "SDXL (Illustrious)",
                edit_id: None,
                edit_label: None,
                dialect: "danbooru",
                summary: Some("Illustrious-XL community checkpoints (WAI-Illustrious, Hassaku XL, Nova Anime XL, Realism Illustrious) using Danbooru tag dialect."),
                capabilities: &["t2i", "ref"],
                styles: &["anime", "nsfw-anime", "illustration", "nsfw-realistic"],
                rules: "You are an expert prompt writer for Illustrious-XL checkpoints.\nFormat the prompt strictly in Illustrious Danbooru tag dialect within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):\n1. Lead with `masterpiece, best quality, newest` (plus `very aesthetic` for anime/illustration). Explicitly AVOID Pony `score_9` / `score_8_up` prefixes.\n2. Follow with concise, structured comma-separated Danbooru tags ordered by: subject count (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics) & character traits, hair/eyes, outfit, pose, expression, lighting/color palette, setting/background, and camera angle/composition.\n3. When reference images are attached, describe their concrete visual traits (hair, eyes, outfit, accessories) as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Avoid verbose prose sentences or markdown.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, signature, jpeg artifacts"),
                avoid: &["Pony score_9, score_8_up, or score_6 tags", "long natural-language prose paragraphs that overflow CLIP's 77-token limit", "missing subject count tags such as 1girl or 1boy"],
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
                    cfg: Some(5.5),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["3:4", "2:3", "1:1", "4:3", "16:9", "9:16"],
                }),
                visual_traits_only: true,
                photoreal_variant_note: Some("CHECKPOINT VARIANT (Photoreal Illustrious):\nLead with `masterpiece, best quality, newest` (omit `very aesthetic` or flat anime tags unless requested) and pair concise Danbooru tags with concrete photographic lighting, natural skin texture, and lens cues within ~55-65 CLIP tokens."),
                extra_hard_rules: SDXL_FIDELITY_RULES,
                ..PromptDialectSpec::DEFAULTS
            },
            PromptDialectSpec {
                key: "noobai",
                id: "dialect-noobai",
                label: "SDXL (NoobAI)",
                edit_id: None,
                edit_label: None,
                dialect: "danbooru",
                summary: Some("NoobAI-XL (v-pred / eps) anime and illustration checkpoints using structured Danbooru tag dialect."),
                capabilities: &["t2i", "ref"],
                styles: &["anime", "nsfw-anime", "illustration"],
                rules: "You are an expert prompt writer for NoobAI-XL (v-pred / eps) checkpoints.\nFormat the prompt strictly in NoobAI Danbooru tag dialect within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):\n1. Lead with `masterpiece, best quality, newest` (plus `very aesthetic` for anime/illustration). Explicitly AVOID Pony `score_9` / `score_8_up` prefixes.\n2. Follow with concise, structured comma-separated Danbooru tags ordered by: subject count (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics) & identity, hair/eyes, outfit, pose, expression, lighting/shading/atmosphere, setting/background, and framing/perspective.\n3. When reference images are attached, describe their concrete visual traits (hair, eyes, outfit, accessories) as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Avoid verbose prose paragraphs or markdown.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("worst quality, low quality, lowres, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark, signature, jpeg artifacts"),
                avoid: &["Pony score_9 or score_8_up prefixes", "verbose prose paragraphs beyond CLIP's 77-token window", "markdown formatting or commentary"],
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
                    cfg: Some(5.5),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["3:4", "2:3", "1:1", "4:3", "16:9", "9:16"],
                }),
                visual_traits_only: true,
                extra_hard_rules: SDXL_FIDELITY_RULES,
                ..PromptDialectSpec::DEFAULTS
            },
            PromptDialectSpec {
                key: "photoreal",
                id: "sdxl",
                label: "SDXL",
                edit_id: None,
                edit_label: None,
                dialect: "natural",
                summary: Some("Photorealistic SDXL checkpoints (Juggernaut XL, RealVisXL, epiCRealism XL, CyberRealistic XL) tuned for lifelike photography."),
                capabilities: &["t2i", "ref"],
                styles: &["realistic", "nsfw-realistic", "cinematic", "editorial"],
                rules: "You are an expert prompt writer for photorealistic and fine-art SDXL checkpoints (e.g. CyberRealistic XL, epiCRealism XL, Juggernaut XL, RealVisXL).\nWrite a crisp, front-loaded natural photography or fine-art prompt of strictly 40-55 words so it fits comfortably inside CLIP's 75-77-token window: front-load the primary subject, concrete physical traits and action, natural skin/material texture, lighting direction and mood, camera lens/aperture, and clean framing.\nUse zero booru/Danbooru or Pony `score_9` tags, and avoid empty keyword spam ('8k', 'masterpiece', 'ultra detailed').\nDo NOT invent unsolicited signage, menus, slogans, or random lettering; never describe readable signs or menus, keep incidental background signs softly out-of-focus bokeh unless exact quoted text was requested, and NEVER invent extra taglines beyond the user's exact quoted strings. Output only the prompt text.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("cgi, 3d render, plastic skin, airbrushed, bad anatomy, deformed hands, extra fingers, blurry, watermark, text, lowres"),
                avoid: &["booru/Danbooru tags or Pony score_9 prefixes", "empty keyword spam (8k, masterpiece, ultra detailed)", "unsolicited readable signs, menus, or extra taglines"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.4,
                    edit_temperature: None,
                    max_tokens: 256,
                    edit_max_tokens: None,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: Some(5.5),
                    steps: Some(30),
                    megapixels: Some(4.0),
                    aspect_ratios: &["3:4", "2:3", "1:1", "4:3", "3:2", "16:9", "9:16"],
                }),
                visual_traits_only: true,
                extra_hard_rules: SDXL_FIDELITY_RULES,
                ..PromptDialectSpec::DEFAULTS
            },
            PromptDialectSpec {
                key: "pony",
                id: "dialect-pony",
                label: "SDXL (Pony v6)",
                edit_id: None,
                edit_label: None,
                dialect: "pony",
                summary: Some("Pony Diffusion V6 XL checkpoints and community mixes (Pony V6, CyberRealistic Pony) using score-tag Booru syntax."),
                capabilities: &["t2i", "ref"],
                styles: &["anime", "nsfw-anime", "nsfw-realistic", "illustration"],
                rules: "You are an expert prompt writer for Pony Diffusion V6 XL checkpoints.\nFormat the prompt strictly in Pony V6 Booru tag syntax within ~55-65 CLIP tokens (comfortably inside CLIP's 77-token window):\n1. Always begin with the canonical quality tag prefix: `score_9, score_8_up, score_7_up` (never put `score_6_up`, `score_5_up`, or `score_4_up` in the positive prompt). For stylized/anime Pony checkpoints, add an appropriate source tag (`source_anime`, `source_cartoon`, or `source_pony`) when stylized; for photorealistic Pony checkpoints, omit `source_anime`/`source_cartoon`/`source_pony`.\n2. Follow with clean, concise, comma-separated booru/visual tags ordered by: subject count/identity (`1girl`/`1boy` ONLY when people are present; use `no humans` for pure objects, animals, landscapes, or graphics), appearance & clothing, pose/action/expression, setting/background, lighting/atmosphere, framing/camera angle.\n3. When reference images are attached, describe their concrete visual traits (hair, eyes, outfit, accessories) as Danbooru tags — NEVER emit `<name>` or `<edit:name>` angle-bracket tokens (reference images are attached automatically). Do NOT write prose paragraphs or markdown.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("score_6, score_5, score_4, worst quality, low quality, bad anatomy, bad hands, extra digits, missing fingers, blurry, watermark"),
                avoid: &["putting score_6_up, score_5_up, or score_4_up in the positive prompt", "adding source_anime or source_cartoon on photorealistic Pony checkpoints", "prose paragraphs exceeding CLIP's 77-token window"],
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
                    cfg: Some(6.5),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["3:4", "2:3", "1:1", "4:3", "16:9", "9:16"],
                }),
                visual_traits_only: true,
                photoreal_variant_note: Some("CHECKPOINT VARIANT (Photoreal Pony):\nBegin with `score_9, score_8_up, score_7_up`, OMIT `source_anime`, `source_cartoon`, and `source_pony`, and pair concise tags with concrete photographic lighting, natural skin texture, and camera lens cues within ~55-65 CLIP tokens."),
                stylized_variant_note: Some("CHECKPOINT VARIANT (Stylized / Anime Pony):\nBegin with `score_9, score_8_up, score_7_up` plus a stylized source tag (`source_anime`, `source_cartoon`, or `source_pony`), followed by concise high-signal Danbooru tags within ~55-65 CLIP tokens."),
                extra_hard_rules: SDXL_FIDELITY_RULES,
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "sdxl",
        export: "FP8",
        fingerprint: "sha256:d865814f43384ea086cc53312903e1e0b22da670564a2e4cd77dce9968d0850d",
        calibrate: None,
        model_class: "SdxlModel",
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["unet"],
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
        module: "sdxl",
        export: "INT8",
        fingerprint: "sha256:4ae66a3913bde9a9af947185288d4b9afa8d71054c91ec3a56dca7c425872f16",
        calibrate: None,
        model_class: "SdxlModel",
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["unet"],
            include: &["unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.down_blocks.2.attentions.*.proj_[io]*.weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.mid_block.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.mid_block.attentions.*.proj_[io]*.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.up_blocks.0.attentions.*.proj_[io]*.weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.attn2.to_[kv].weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "sdxl",
        export: "W4A8",
        fingerprint: "sha256:692f0b4746bc61b34ce88c67a80caf64c59a24d7be417d401e13785c351db199",
        calibrate: None,
        model_class: "SdxlModel",
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "w4a8.convrot",
            components: &["unet"],
            include: &["unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.down_blocks.2.attentions.*.proj_[io]*.weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.mid_block.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.mid_block.attentions.*.proj_[io]*.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.up_blocks.0.attentions.*.proj_[io]*.weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.attn2.to_[kv].weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
];

/// Canonical specification for `_/sdxl`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/sdxl",
    aliases: &["_/stable-diffusion-xl"],
    release: "0.16.0",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "SDXL",
    summary: "Stable Diffusion XL text-to-image",
    runtime: RuntimeKind::Strassen,
    family: "sdxl",
    application: "sdxl:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 8, min_side: 64, max_side: 4096, max_mp: 16.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: None,
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
