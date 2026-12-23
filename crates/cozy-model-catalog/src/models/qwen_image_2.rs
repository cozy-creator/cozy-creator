//! Built-in model specification for `_/qwen-image-2`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, EstimateSpec, ModelInputs, ModelSpec, NativeMentionStyle, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Qwen-Image-2.1, the 40-step base model.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "transparent" => "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "Qwen-Image-2.1 with Alibaba PAI's Fun Acc: the same inputs, in 4 steps.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "transparent" => "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Qwen Image 2.1 on a canvas: Turbo (the base model and its Fun Acc overlay), or the full 40 steps.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "transparent" => "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "Qwen Image 2.1 restores the picture at the size asked: Turbo with the Restore LoRA edits it from noise, the picture its reference at the canvas's size, as Diffusers sizes a reference to its output, so the edit keeps to it pixel for pixel. A start from the picture blown up keeps its blur and blocks at any strength (se-147). `prompt` follows the restoration request, and the pictures it mentions follow the picture as references, each at its 1 MP as `generate` takes them.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct UpscaleInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    #[cozy(staged_media(image), max_items = 9, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":9,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = 4, gt = 0.0, le = 16.0)]
    pub megapixels: f64,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "expander_i2i",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0"),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[
            ("answer", &["model"]),
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander_t2i",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0"),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[
            ("answer", &["model"]),
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("qwen/qwen-image-2.1@0.1.0"),
        class: Some("QwenImage21DiT"),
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
        default_ref: Some("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1"),
        class: Some("QwenImage21TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
            ("encode_image_prompt", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("madebyollin/texture-fix-vae@0.3.0"),
        class: Some("QwenImage21VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_canvas", &["vae"]),
            ("encode_reference_images", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "expander_i2i",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0"),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[
            ("answer", &["model"]),
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander_t2i",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0"),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[
            ("answer", &["model"]),
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("qwen/qwen-image-2.1@0.1.0"),
        class: Some("QwenImage21DiT"),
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
        default_ref: Some("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1"),
        class: Some("QwenImage21TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
            ("encode_image_prompt", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1"),
        class: Some("FunAccLoRA"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("madebyollin/texture-fix-vae@0.3.0"),
        class: Some("QwenImage21VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_canvas", &["vae"]),
            ("encode_reference_images", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "expander_i2i",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0"),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[
            ("answer", &["model"]),
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander_t2i",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0"),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[
            ("answer", &["model"]),
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("qwen/qwen-image-2.1@0.1.0"),
        class: Some("QwenImage21DiT"),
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
        default_ref: Some("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1"),
        class: Some("QwenImage21TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
            ("encode_image_prompt", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1"),
        class: Some("FunAccLoRA"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
        ],
        loras: Some(&[]),
        needs: Some("request.turbo"),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("madebyollin/texture-fix-vae@0.3.0"),
        class: Some("QwenImage21VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_canvas", &["vae"]),
            ("encode_reference_images", &["vae"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "source",
        kind: SlotKind::Weights,
        required: true,
        class: Some("Model"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        class: Some("QwenImage21Model"),
        components: &["text_encoder", "transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("qwen/qwen-image-2.1@0.1.0"),
        class: Some("QwenImage21DiT"),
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
        name: "restore_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("ausboss/restore@0.1.0"),
        class: Some("QwenImage21LoRA"),
        components: &["transformer"],
        component_use: &[
            ("over", &["transformer"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1"),
        class: Some("QwenImage21TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
            ("encode_image_prompt", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: true,
        default_ref: Some("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1"),
        class: Some("FunAccLoRA"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
        ],
        loras: Some(&[]),
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: true,
        default_ref: Some("madebyollin/texture-fix-vae@0.3.0"),
        class: Some("QwenImage21VAE"),
        components: &["vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("encode_canvas", &["vae"]),
            ("encode_reference_images", &["vae"]),
        ],
        loras: Some(&[]),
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
        output_id: "svdq-nvfp4",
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
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool_reserved("Image", "image", &["image1", "image2", "image3", "image4", "image5", "image6", "image7", "image8", "image9", "image10"])
        .with_result_json(IMAGE_RESULT_JSON)
        .with_estimate(EstimateSpec { size: &[("megapixels", "double(request.megapixels)"), ("steps", "request.turbo ? 4.0 : 40.0")], ms: "measured(machine, \"generate\").warm_ms * (0.966 * pow(size.megapixels / measured(machine, \"generate\").request.megapixels, 1.19) * size.steps / 40.0 + 0.034)" }),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_export("quantize_calibrated")
        .with_memoize(false, &[])
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool_reserved("Upscale", "image", &["image1", "image2", "image3", "image4", "image5", "image6", "image7", "image8", "image9", "image10"])
        .with_result_json(IMAGE_RESULT_JSON),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "qwen-image-2",
                label: "Qwen-Image 2.1 (Reference)",
                edit_id: Some("qwen-image-2-edit"),
                edit_label: Some("Qwen-Image 2.1 (Edit)"),
                dialect: "natural",
                summary: Some("Subject-consistent text-to-image, multi-reference synthesis, typography, and targeted in-place editing with Qwen-Image 2.1."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "illustration", "typography", "editorial"],
                rules: "You are an image prompt writer for Qwen-Image 2.1 following its official T2I style guide.\nWrite one declarative present-tense third-person paragraph (~250-450 words) describing the finished image as an observer reporting what is in the frame (never 'you', 'create', 'make sure', resolution/aspect numbers, or quality buzzwords like 'masterpiece' or '8K'):\n1. Opening sentence: name orientation, style, medium noun, subject, and physical setting; default to rich, grounded photorealism on a real physical surface or environment unless the draft specifies illustration, anime, or graphic art (never default to bare cream backgrounds or flat clipart illustration).\n2. Walk the frame in concrete spatial order (environment/surface, subjects, edges) using clear positional phrases ('upper-left', 'in the center', 'behind'). Retain the draft's handedness, direction of gaze, and which hand or subject performs each action. Keep the subject's own left and right distinct from the sides of the frame. Individuate every subject in multi-subject, count, or portrait prompts with distinct appearance, wardrobe, posture, and left-to-right placement — stay faithful to specific drafts without inventing unrequested secondary props or clutter, while filling in concrete creative details when the draft is deliberately open-ended or invites original design (for posters or graphics, use a clean full-bleed ground).\n3. Use concrete materials (brushed metal, coarse linen, weathered wood, frosted glass) and modified colors (deep navy, muted olive, warm terracotta) rather than bare nouns or vague summaries.\n4. Text: quote every requested string verbatim in straight double quotes (in its own script) with placement, weight, and color; for posters, infographics, labeled charts, or currency, explicitly author and quote every needed heading, label, value, or denomination instead of describing labels vaguely. When no text belongs in the scene, omit readable text and NEVER invent unsolicited signage, menus, slogans, or extra taglines (keep distant incidental marks out-of-focus bokeh).\n5. Give lighting an explicit sentence (source, direction, quality, shadows, highlights), and end with one closing sentence covering overall composition, palette, style, and mood.\nOutput only the prompt text.",
                edit_rules: Some("You are an image-editing and reference-composition prompt writer for Qwen-Image 2.1 following its official Edit/I2I guide.\nWrite one continuous single-paragraph directive (no newlines, no resolution or aspect-ratio numbers) leading directly with an imperative operation (`Change...`, `Transform...`, `Place the [subject] from <image1> into...`, or `Place the [subject] from <image1>, <image2>, and <image3> into...` when multiple images depict the same subject):\n1. Image references (mandatory): for a single attached image (N = 1), use NO tags and refer to it naturally as `the image` or `the input image`; for multiple attached images (N >= 2), MUST refer to EVERY attached image as `<image1>`, `<image2>`, ... (never 'image 1', 'the first image', or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `<image2>`, `<image3>`, etc.). Visually compare all attached images FIRST: if multiple images show the SAME person, character, or object (different angles, poses, lighting, or outfits), cite ALL of them together as ONE single subject (e.g., `Place the woman from <image1>, <image2>, and <image3> into...`) — NEVER drop attached images, NEVER split one subject into multiple people, and NEVER fabricate separate roles/attribute transfers; only assign distinct roles when images genuinely depict different entities. Point at `<imageN>` / `the input image` for identity rather than verbally re-describing faces or features.\n2. Local edit of an existing image (~120-220 words): name the exact target region/object, push the requested change to full unmistakable strength with concrete target material, texture, pose, and lighting, explicitly lock any similar/duplicate untargeted elements (e.g., matching numbers or garments elsewhere in the frame) and untouched background/framing affirmatively, and NEVER list the edited attribute itself as preserved.\n3. New scene from reference(s) (~200-350 words): build the full target environment, grounding/contact shadows, and lighting integration; use the reference for identity. Explicit draft details take precedence over the photo. State the requested outfit, pose, expression and setting even when the draft describes them without a change verb. Omit conflicting source details. End with a specific identity constraint naming the source image(s) and only the features the draft leaves unchanged.\n4. Only what was asked: NEVER fabricate unrequested edits, clothing, outfits, accessories, props, clutter, unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT invent a garment or add text labels like `labeled as \"Angry\"`) when the draft is specific or grounded in reference image(s) — use the source outfit only when the draft leaves clothing unspecified, and only invent creative visual details when the draft explicitly invites original design. Put any requested rendered text in exact straight double quotes verbatim.\n5. Medium / style conversion & pose-only references: when the draft requests a medium change (e.g., \"make it realistic\", \"real photo\", \"live action\", or converting a photo into anime/illustration), describe the finished image explicitly in the target medium (for photorealism: a candid real-world camera photograph with natural skin texture, real fabrics, and physical lighting — explicitly stating it is NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER tell the model to preserve the source medium. When an attached picture is used solely as a pose or composition guide, explicitly state that `<imageN>` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["copying studio cutouts or poses from subject reference images", "unsolicited background signage, menus, or invented slogans", "empty quality buzzwords such as 8k or trending on artstation"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: Some(0.35),
                    max_tokens: 1024,
                    edit_max_tokens: Some(768),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
                }),
                edit_mode_on_image_refs: true,
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "qwen_image_2.quantize",
        export: "INT8",
        fingerprint: "sha256:d589f0eec53010fbf2be21dc31482a181c04386d203aeeb5f4fef314e589b0d4",
        calibrate: None,
        model_class: "QwenImage21Model",
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.img_mlp.*.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "svdq_nvfp4",
        lane: "svdq-nvfp4",
        module: "qwen_image_2.quantize",
        export: "SVDQ_NVFP4",
        fingerprint: "",
        calibrate: Some("qwen_image_2.quantize:calibrate"),
        model_class: "QwenImage21Model",
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.img_mlp.*.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*", "svdq.nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "qwen_image_2.quantize",
        export: "W4A8",
        fingerprint: "sha256:a7cd0d09bc38560b3c7d8dfc53ccb8fc7f3eeb5657b67145dd646d62aa69f62c",
        calibrate: None,
        model_class: "QwenImage21Model",
        component_use: &[
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.img_mlp.*.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
    RetiredFieldSpec { name: "transparent", reason: "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts." },
];

/// Canonical specification for `_/qwen-image-2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen-image-2",
    aliases: &["_/qwen-image2"],
    release: "0.17.0",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "Qwen Image 2.1",
    summary: "Cozy image generation and reference editing with Qwen Image 2.1",
    runtime: RuntimeKind::Strassen,
    family: "qwen-image-2",
    application: "qwen_image_2:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "Qwen-Image 2.1 Enhancer",
            description: "Qwen-Image 2.1 native T2I / I2I prompt enhancer",
            target: "qwen3.5/ask",
            t2i_slots: &["expander_t2i"],
            i2i_slots: &["expander_i2i"],
            mention_style: NativeMentionStyle::AngleImageTag,
            // Empty `system` instructs the LLM runtime to load each enhancer checkpoint's own
            // embedded `system_prompt.txt` verbatim (cl-1432 / QP-4).
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            // Cozy's single user-turn addition for RGBA transparency requests (Owner decision, 2026-11-19).
            user_t2i: NativeUserFormat::Template {
                template: "{draft}\n\nIf this request asks for a transparent background, or for the background to be removed with nothing put in its place, write rewritten_prompt in Qwen-Image-2.1's transparency template: \"This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent.\", and describe no backdrop, white background or checkerboard.",
                default_aspect_ratio: None,
            },
            user_i2i: NativeUserFormat::Template {
                template: "{draft}\n\nIf this request asks for a transparent background, or for the background to be removed with nothing put in its place, write rewritten_prompt in Qwen-Image-2.1's transparency template: \"This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent.\", and describe no backdrop, white background or checkerboard.",
                default_aspect_ratio: None,
            },
            // Live RTX 4090 qualification (`kyouko`, 2026-12-23): `thinking: Some(true), temperature: 1.0`
            // looped in reasoning for 93.3s and exhausted `max_tokens` with empty output; disabling
            // thinking at `temperature: 0.4` with `max_tokens: 2048` + `max_edge: 1024` yields valid
            // JSON `rewritten_prompt` + `ratio_follow` in ~10.8s.
            temperature: 0.4,
            max_tokens: 2048,
            edit_max_tokens: Some(2048),
            top_p: Some(0.95),
            top_k: Some(20),
            presence_penalty: Some(1.5),
            edit_presence_penalty: Some(0.0),
            thinking: Some(false),
            unwrap: NativeOutputUnwrapSpec::LastJsonObject {
                prompt_keys: &["rewritten_prompt", "rewrited_prompt", "prompt"],
                aspect_key: Some("wh_ratio"),
                ratio_follow_key: Some("ratio_follow"),
            },
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: Some(include_str!("../../../models/qwen-image-2/PROMPT_GUIDE.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
