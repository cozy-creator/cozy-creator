//! Built-in model specification for `_/p-h3-image`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "P-H3-Image, 8 steps without CFG at 4 MP: text to image, or an edit of the pictures the prompt mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 8, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<Picture {n}>\"}],\"max\":8,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(range(1.0..=16.0), extra_json = "{\"step\":1,\"unit\":\"MP\"}", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: an edit of it at the size asked, Picture 1 Lanczos-upscaled to the canvas both as the condition and, below `denoise`, as the start.")]
pub struct UpscaleInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    #[cozy(default = 8, range(1.0..=16.0), extra_json = "{\"step\":1,\"unit\":\"MP\"}")]
    pub megapixels: f64,
    #[cozy(default = 0.85, gt = 0.0, le = 1.0, advanced)]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("prunaai/p-h3-image@0.2.1"),
        class: Some("PH3Image"),
        components: &["processor", "text_connector", "text_encoder", "transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("prunaai/p-h3-image@0.2.1"),
        class: Some("PH3ImagePromptUpsampler"),
        components: &["prompt_upsampler"],
        component_use: &[
            ("upsample", &["prompt_upsampler"]),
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
        default_ref: Some("prunaai/p-h3-image@0.2.1"),
        class: Some("PH3Image"),
        components: &["processor", "text_connector", "text_encoder", "transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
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
        .with_module("p_h3_image")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("P-H3-Image", "image")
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
        .with_module("p_h3_image")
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
                id: "p-h3-image",
                label: "P-H3-Image",
                edit_id: Some("p-h3-image-edit"),
                edit_label: Some("P-H3-Image (Edit)"),
                dialect: "natural",
                summary: Some("Ultra-fast 8-step high-resolution text-to-image and multi-reference editing (up to 8 pictures, 4-8 MP) with P-H3-Image."),
                capabilities: &["t2i", "edit", "ref"],
                styles: &["realistic", "cinematic", "illustration"],
                rules: "You are a prompt writer for P-Image-OSS (P-H3-Image) following its official prompting guide:\n1. Say what the image is: open with one sentence naming the real artifact/object the image is (e.g. 'a photograph by an experienced street photographer', 'a frame from a Japanese anime TV series', 'a two-color risograph print', 'a flat scan of a handwritten recipe card'). Never force outdoor or multi-element scenes into a staged still life.\n2. Describe one scene: give a viewpoint, one main subject caught in a moment, a few supporting elements (never unrequested clutter), and light with a source and direction.\n3. Spell out every word: put each requested text string in quotes verbatim, keep strings short, state where each sits, and end with 'no other text'. If no text was requested, do NOT mention signs or labels at all.\n4. Leave out hype words: NEVER use 'stunning', 'epic', 'cinematic', 'vibrant', 'hyper-detailed', '8k', or 'masterpiece'.\nWhen reference images are attached, refer to EVERY attached picture explicitly as `<Picture 1>`, `<Picture 2>`, ... (never raw Cozy `<name>` tokens, and NEVER drop `<Picture 2>`, `<Picture 3>`, etc.). Visually compare attached pictures FIRST: if multiple pictures show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across <Picture 1>, <Picture 2>, and <Picture 3>`) rather than splitting into multiple people or fabricating separate roles/transfers; only assign distinct roles when pictures genuinely depict different entities. Preserve the referenced subject's identity/appearance ONLY without carrying over the reference's original background, room, props, or pose into a new scene, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions. Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for P-Image-OSS (P-H3-Image) following its official editing guide.\nUse this exact form (referring to attached images as `<Picture 1>` for the image to edit and `<Picture 2>`, `<Picture 3>`, ... for references — never raw Cozy `<name>` or `<edit:name>` tokens):\nEdit <Picture 1>. <The change, described as the finished result>. Keep <everything that must stay> exactly as it is.\nRules:\n1. Point to the exact thing by concrete description and location (e.g. 'the old man's faded blue cap', not 'his hat').\n2. Describe the finished result (not the editing action), giving new items a relative size next to something already present.\n3. Explicitly list what must stay unchanged (faces, poses, clothing, background, lighting — never the source medium/style itself when a medium conversion is requested) so untouched regions are not redrawn.\n4. Put any new text in exact quotes verbatim and name surrounding text that must stay; leave out hype words ('stunning', 'epic', 'cinematic', 'vibrant', 'hyper-detailed', '8k', 'masterpiece').\n5. Cite EVERY attached picture (NEVER drop `<Picture 2>`, `<Picture 3>`, etc.) and visually compare them FIRST: if multiple reference pictures show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across <Picture 2> and <Picture 3>`) rather than separate people or fabricated attribute transfers. NEVER invent or substitute unrequested clothing, outfits, accessories, props, or unsolicited text labels/captions (keep clothing faithful to the reference picture(s) unless changed).\n6. Medium / style conversion & pose-only references: when changing the visual medium (e.g., realistic, real photo, live action, or the reverse), describe the finished result explicitly in the new medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — not anime, an illustration, a 3D render, or CGI), list what stays (subject, pose, expression, clothing, framing, setting), and never carry the source medium over. When a picture is used solely as a pose or composition guide, explicitly say `<Picture N>` is used ONLY as a pose guide and forbid copying its drawing/rendering style, clothing, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["hype words such as stunning, epic, cinematic, vibrant, hyper-detailed, 8k, or masterpiece", "describing edits as actions without explicitly listing what must stay unchanged", "mentioning signs or labels when no text was requested"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.4,
                    edit_temperature: Some(0.35),
                    max_tokens: 768,
                    edit_max_tokens: Some(768),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: Some(8),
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
        name: "fp8",
        lane: "fp8",
        module: "p_h3_image.lanes",
        export: "FP8",
        fingerprint: "sha256:8d46baf07bbbaa9cd14d65bc4f16a051e0fb47bfa9384b04fcbfea1bf84999d1",
        calibrate: None,
        model_class: "PH3Image",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight", "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "prompt_upsampler.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("prompt_upsampler.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "p_h3_image.lanes",
        export: "INT8",
        fingerprint: "sha256:bfc877e45a72f4b9943e0fe8936393e5feefc1c96e1ed7940a236315e99b5302",
        calibrate: None,
        model_class: "PH3Image",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight", "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "prompt_upsampler.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("prompt_upsampler.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "p_h3_image.lanes",
        export: "NVFP4",
        fingerprint: "sha256:1a26132d2b27648d057c57d6e9eef99d9ec91fac818ed733bedc7cb064f5fb95",
        calibrate: None,
        model_class: "PH3Image",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_pictures", &["vae"]),
            ("encode_text", &["text_connector", "text_encoder"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: &["transformer.transformer_blocks.*.attn.to_[qkv].weight", "transformer.transformer_blocks.*.attn.to_out.0.weight", "transformer.transformer_blocks.*.ff.net.0.proj.weight", "transformer.transformer_blocks.*.ff.net.2.weight", "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight", "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight", "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight", "transformer.context_embedder.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight", "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight", "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "prompt_upsampler.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("prompt_upsampler.*", "ggml.q8_0"),
                ("transformer.transformer_blocks.0.ff.net.2.weight", "int8.convrot"),
                ("transformer.transformer_blocks.1.ff.net.2.weight", "int8.convrot"),
                ("transformer.transformer_blocks.2.ff.net.2.weight", "int8.convrot"),
                ("transformer.transformer_blocks.*", "nvfp4"),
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

/// Canonical specification for `_/p-h3-image`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/p-h3-image",
    aliases: &["_/ph3-image"],
    release: "0.6.1",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "P-H3-Image",
    summary: "P-H3-Image, Pruna AI's image model: text to image, or an edit of up to 8 pictures, at 8 MP in 8 steps",
    runtime: RuntimeKind::Strassen,
    family: "p-h3-image",
    application: "p_h3_image:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 8.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "P-H3-Image Upsampler",
            description: "P-H3-Image native Qwen3.5-9B prompt upsampler",
            target: "qwen3.5/ask",
            t2i_slots: &["expander"],
            i2i_slots: &["expander"],
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            user_t2i: NativeUserFormat::Template {
                template: "Aspect ratio: {aspect_ratio}\nRequest: {draft}",
                default_aspect_ratio: Some("1:1"),
            },
            user_i2i: NativeUserFormat::MediaHeaderPrefix {
                item_template: "<Picture {n}>: <__media__>",
            },
            temperature: 0.0,
            max_tokens: 1024,
            edit_max_tokens: Some(1536),
            top_p: Some(1.0),
            thinking: Some(true),
            unwrap: NativeOutputUnwrapSpec::None,
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: Some(include_str!("../../../models/minimax-h3/PROMPT_GUIDE_PH3.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
