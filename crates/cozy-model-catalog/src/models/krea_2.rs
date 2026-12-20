//! Built-in model specification for `_/krea-2`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "The full model, Krea 2 Raw (or a fine-tune of it): 52 steps at guidance 3.5, 2048².", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(gt = 0.0, le = 1.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub denoise: Option<f64>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"depth\",\"inpaint\",\"lineart\",\"pose\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(staged_media(image), alias = "mask_image", alias = "inpaint_mask")]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "The fast model, Krea 2 Turbo (or a fine-tune of it): 8 steps without guidance at its fixed shift, 2048².", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(gt = 0.0, le = 1.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub denoise: Option<f64>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"depth\",\"inpaint\",\"lineart\",\"pose\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(staged_media(image), alias = "mask_image", alias = "inpaint_mask")]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Krea 2 on a canvas: Turbo, or Raw, which loads only when asked for; an edit of the pictures it mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(staged_media(image))]
    pub image: Option<StagedMedia>,
    #[cozy(gt = 0.0, le = 1.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub denoise: Option<f64>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"depth\",\"inpaint\",\"lineart\",\"pose\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(staged_media(image), alias = "mask_image", alias = "inpaint_mask")]
    pub mask: Option<StagedMedia>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("krea/krea-2@0.1.0"),
        class: Some("Krea2DiT"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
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
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("krea/krea-2@0.1.0"),
        class: Some("Krea2VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_image", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "edit",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("conradlocke/identity-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "depth",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("patil/depth-control@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"depth\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "pose",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("thedeoxen/pose-control@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"pose\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "lineart",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("cierpliwy/lineart-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "inpaint",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("cierpliwy/inpaint-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"inpaint\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("krea/krea-2-turbo@0.1.0"),
        class: Some("Krea2DiT"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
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
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("krea/krea-2-turbo@0.1.0"),
        class: Some("Krea2VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_image", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "edit",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("conradlocke/identity-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "depth",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("patil/depth-control@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"depth\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "pose",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("thedeoxen/pose-control@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"pose\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "lineart",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("cierpliwy/lineart-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "inpaint",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("cierpliwy/inpaint-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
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
        name: "full",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("krea/krea-2@0.1.0"),
        class: Some("Krea2DiT"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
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
        default_ref: Some("krea/krea-2-turbo@0.1.0"),
        class: Some("Krea2DiT"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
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
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("krea/krea-2-turbo@0.1.0"),
        class: Some("Krea2VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_image", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "edit",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("conradlocke/identity-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.prompt.references.exists(r, r.type == \"image\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "depth",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("patil/depth-control@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"depth\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "pose",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("thedeoxen/pose-control@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"pose\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "lineart",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("cierpliwy/lineart-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "inpaint",
        kind: SlotKind::ControlNet,
        required: false,
        default_ref: Some("cierpliwy/inpaint-edit@0.1.0"),
        class: Some("Adapter"),
        components: &["transformer"],
        component_use: &[
            ("applied", &["transformer"]),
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
                summary: Some("Aesthetic photography, editorial styling, and adapter-driven editing with Krea 2 (Raw and Turbo)."),
                capabilities: &["t2i", "edit", "ref"],
                styles: &["realistic", "editorial", "cinematic", "artistic"],
                rules: "You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.\nWhen reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.\nNever add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):\n1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).\n2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.\n3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece').\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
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

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "krea_2.quantize",
        export: "FP8",
        fingerprint: "sha256:5b3d36a4dd35bc60fd1fb8f92386bf8b43f420eb1cc9cc5b2febd60603b1af5a",
        calibrate: None,
        model_class: "Krea2",
        component_use: &[],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_*.weight", "transformer.transformer_blocks.*.ff.*.weight", "text_encoder.language_model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "krea_2.quantize",
        export: "INT8",
        fingerprint: "sha256:ce6647908c57f82ef3821fe1b5a9ddff6402c9f13af61050fa72ac3f61deb17b",
        calibrate: None,
        model_class: "Krea2",
        component_use: &[],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_*.weight", "transformer.transformer_blocks.*.ff.*.weight", "text_encoder.language_model.layers.*_proj.weight"],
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
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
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
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
