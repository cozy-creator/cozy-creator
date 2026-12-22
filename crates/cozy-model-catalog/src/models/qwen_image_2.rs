//! Built-in model specification for `_/qwen-image-2`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, EstimateSpec, ModelInputs, ModelSpec, NativeMentionStyle, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Qwen-Image-2.1, the 40-step base model.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
    #[cozy(default = false)]
    pub transparent: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "Qwen-Image-2.1 with Alibaba PAI's Fun Acc: the same inputs, in 4 steps.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
    #[cozy(default = false)]
    pub transparent: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Qwen Image 2.1 on a canvas: Turbo (the base model and its Fun Acc overlay), or the full 40 steps.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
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
    #[cozy(default = false)]
    pub transparent: bool,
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
                rules: include_str!("../../../models/qwen-image-2/assets/prompt_enhancer_t2i.txt"),
                edit_rules: Some(include_str!("../../../models/qwen-image-2/assets/prompt_enhancer_edit.txt")),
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
            // Empty `system` instructs `cozy-llama` to load each enhancer checkpoint's own
            // embedded `system_prompt.txt` verbatim (cl-1432 / QP-4).
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            // Cozy's single user-turn addition for RGBA transparency requests (Owner decision, 2026-11-19).
            user_t2i: NativeUserFormat::Template {
                template: include_str!("../../../models/qwen-image-2/assets/prompt_enhancer_user_transparent.txt"),
                default_aspect_ratio: None,
            },
            user_i2i: NativeUserFormat::Template {
                template: include_str!("../../../models/qwen-image-2/assets/prompt_enhancer_user_transparent.txt"),
                default_aspect_ratio: None,
            },
            temperature: 1.0,
            max_tokens: 16_256,
            edit_max_tokens: Some(24_000),
            top_p: Some(0.95),
            top_k: Some(20),
            presence_penalty: Some(1.5),
            edit_presence_penalty: Some(0.0),
            thinking: Some(true),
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
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
