//! Built-in model specification for `_/flux-2`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "FLUX.2 Klein text-to-image and reference editing (defaults to 9B; 4B selectable via `model=`).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "Fast 4-step FLUX.2 Klein generation (defaults to 9B; 4B selectable via `model=`).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "FLUX.2 Klein on a canvas: defaults to FLUX.2 Klein 9B (switch to 4B in Models & LoRAs).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: FLUX.2 Klein edits it at the size asked, Lanczos-upscaled to the canvas both as the reference and, below `denoise`, as the start.")]
pub struct UpscaleInput {
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: StagedMedia,
    #[cozy(choices(2, 4), default = 4)]
    pub megapixels: i64,
    #[cozy(default = 0.6, gt = 0.0, le = 1.0, advanced, alias = "strength")]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-2-klein-9b@0.1.0"),
        class: Some("Flux2"),
        components: &["text_encoder", "transformer", "vae"],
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
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("fal/flux-2-dev-turbo@0.2.0"),
        class: Some("Flux2TurboLoRA"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
        ],
        loras: Some(&[]),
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
        default_ref: Some("black-forest-labs/flux-2-klein-9b@0.1.0"),
        class: Some("Flux2"),
        components: &["text_encoder", "transformer", "vae"],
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
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("fal/flux-2-dev-turbo@0.2.0"),
        class: Some("Flux2TurboLoRA"),
        components: &["transformer"],
        component_use: &[
            ("denoise", &["transformer"]),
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
        default_ref: Some("black-forest-labs/flux-2-klein-9b@0.1.0"),
        class: Some("Flux2"),
        components: &["text_encoder", "transformer", "vae"],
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
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("fal/flux-2-dev-turbo@0.2.0"),
        class: Some("Flux2TurboLoRA"),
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
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-2-klein-9b@0.1.0"),
        class: Some("Flux2"),
        components: &["text_encoder", "transformer", "vae"],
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
        output_id: "nvfp4",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("FLUX.2 Klein", "image")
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
        .with_module("flux_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_result_json(IMAGE_RESULT_JSON),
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
                summary: Some("Fast flow-matching photorealistic and artistic image generation and reference editing with FLUX.2 Klein."),
                capabilities: &["t2i", "edit", "ref"],
                styles: &["realistic", "cinematic", "illustration", "editorial"],
                rules: "You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.\nWhen reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.\nNever add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):\n1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).\n2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.\n3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece').\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["booru tag soup or Pony score_9 prefixes", "buzzword filler such as 8k, masterpiece, or award-winning", "contradictory lighting or time-of-day cues"],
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
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:2", "2:3", "3:4", "4:3", "16:9", "9:16"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "dev_fp8",
        lane: "fp8",
        module: "flux_2.quantize",
        export: "DEV_FP8",
        fingerprint: "sha256:1b212842ce7a1431bed5a326777e4f036de6fc2daa64791563223077384ba0c6",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.language_model.model.layers.*_proj.weight", "text_encoder.language_model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "dev_int8",
        lane: "int8",
        module: "flux_2.quantize",
        export: "DEV_INT8",
        fingerprint: "sha256:69654e832f45aab29e417ca89db9b88dda78fbbc3b71d399e187941e17a0d137",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.language_model.model.layers.*_proj.weight", "text_encoder.language_model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "dev_nvfp4",
        lane: "nvfp4",
        module: "flux_2.quantize",
        export: "DEV_NVFP4",
        fingerprint: "sha256:1e45f49457db329512c843c0388b1a738ac01ce8c1aa35400136a710008e386f",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.language_model.model.layers.*_proj.weight", "text_encoder.language_model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.transformer_blocks.*.attn.add_*_proj.weight", "int8.convrot"),
                ("transformer.transformer_blocks.*.attn.to_add_out.weight", "int8.convrot"),
                ("transformer.*blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "klein_fp8",
        lane: "fp8",
        module: "flux_2.quantize",
        export: "KLEIN_FP8",
        fingerprint: "sha256:3f3dd12b21e5e68e2b611ddd9b4cc1b2da9f6d94e79fb6e022f345176190bb72",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "klein_int8",
        lane: "int8",
        module: "flux_2.quantize",
        export: "KLEIN_INT8",
        fingerprint: "sha256:d62afb07d7277fc4c6af69b3b354700578f44a63baa91fd2b3a1976471f8f03f",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "klein_nvfp4",
        lane: "nvfp4",
        module: "flux_2.quantize",
        export: "KLEIN_NVFP4",
        fingerprint: "sha256:6dae0e34c33882951e97fcb7197dfbde8c19ebb203a918fd118dbb8f3fd2dd58",
        calibrate: None,
        model_class: "Flux2",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_*.weight", "transformer.*blocks.*.attn.add_*_proj.weight", "transformer.*blocks.*.ff*.linear_*.weight", "text_encoder.model.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.transformer_blocks.*.attn.add_*_proj.weight", "int8.convrot"),
                ("transformer.transformer_blocks.*.attn.to_add_out.weight", "int8.convrot"),
                ("transformer.*blocks.*", "nvfp4"),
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

/// Canonical specification for `_/flux-2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/flux-2",
    aliases: &["_/flux2", "_/flux-2-klein", "_/flux.2-klein"],
    release: "0.13.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "FLUX.2 Klein",
    summary: "Cozy text-to-image and reference editing with FLUX.2 Klein (9B default, 4B selectable)",
    runtime: RuntimeKind::Strassen,
    family: "flux2",
    application: "flux_2:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
