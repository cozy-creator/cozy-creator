//! Built-in model specification for `_/qwen-image-2`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, EstimateSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptInput, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{
    EDIT_FRAME_TYPE_JSON, EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON,
    QUANTIZE_SOURCE_SLOTS, QuantizeInput, RATIO_16_EXTRA_JSON, weights_output,
};

const QWEN2_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<image{n}>\"}],\"max\":10,\"promote_edit_to_front\":true}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Qwen-Image-2.1, the 40-step base model.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "transparent" => "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = QWEN2_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(inferable, extra_json = RATIO_16_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0, inferable)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "Qwen-Image-2.1 with Alibaba PAI's Fun Acc: the same inputs, in 4 steps.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "transparent" => "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = QWEN2_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(inferable, extra_json = RATIO_16_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0, inferable)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Qwen Image 2.1 on a canvas: Turbo (the base model and its Fun Acc overlay), or the full 40 steps.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "transparent" => "The `transparent` toggle has been removed; use `_/birefnet/remove_background` for transparent cutouts."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 10, default, type_json = QWEN2_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(inferable, extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(default = 4, gt = 0.0, le = 16.0, inferable)]
    pub megapixels: f64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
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

const fn enhancer_slot(
    name: &'static str,
    default_ref: &'static str,
    label: &'static str,
    visible_when: &'static str,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some(default_ref),
        class: Some("Enhancer"),
        components: &["model"],
        component_use: &[("answer", &["model"]), ("ask", &["model"])],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        label: Some(label),
        visible_when: Some(visible_when),
        ..SlotSpec::EMPTY
    }
}

const EXPANDER_I2I_SLOT: SlotSpec = enhancer_slot(
    "expander_i2i",
    "darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0",
    "Prompt helper (Image Edit)",
    "has_image_refs",
);
const EXPANDER_T2I_SLOT: SlotSpec = enhancer_slot(
    "expander_t2i",
    "pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0",
    "Prompt helper (Text-to-Image)",
    "!has_image_refs",
);

const MODEL_SLOT: SlotSpec = SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("qwen/qwen-image-2.1@0.1.0"),
    class: Some("QwenImage21DiT"),
    components: &["transformer"],
    component_use: &[("denoise", &["transformer"])],
    lora_target: Some("transformer"),
    loras: Some(&["transformer"]),
    encoded_leaves: Some("accept"),
    primary: Some(true),
    incompatible_models: &["alibaba-pai/qwen-image-2.1-fun-acc"],
    ..SlotSpec::EMPTY
};

const MODEL_SLOT_WITH_FUN_ACC: SlotSpec = SlotSpec {
    incompatible_models: &[
        "qwen/qwen-image-2.1-turbo",
        "alibaba-pai/qwen-image-2.1-fun-acc",
    ],
    ..MODEL_SLOT
};

const TEXT_ENCODER_SLOT: SlotSpec = SlotSpec {
    name: "text_encoder",
    kind: SlotKind::TextEncoder,
    required: true,
    default_ref: Some("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1"),
    class: Some("QwenImage21TextEncoder"),
    components: &["text_encoder"],
    component_use: &[("encode", &["text_encoder"]), ("encode_image_prompt", &["text_encoder"])],
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    label: Some("Text encoder"),
    ..SlotSpec::EMPTY
};

const VAE_SLOT: SlotSpec = SlotSpec {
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
    label: Some("VAE"),
    ..SlotSpec::EMPTY
};

const fn turbo_lora_slot(required: bool, needs: Option<&'static str>) -> SlotSpec {
    SlotSpec {
        name: "turbo_lora",
        kind: SlotKind::Lora,
        required,
        default_ref: Some("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1"),
        class: Some("FunAccLoRA"),
        components: &["transformer"],
        component_use: &[("denoise", &["transformer"])],
        loras: Some(&[]),
        needs,
        min_bits: Some(16),
        encoded_leaves: Some("refuse"),
        label: Some("Speed-up LoRA"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const RESTORE_LORA_SLOT: SlotSpec = SlotSpec {
    name: "restore_lora",
    kind: SlotKind::Lora,
    required: true,
    default_ref: Some("ausboss/restore@0.1.0"),
    class: Some("QwenImage21LoRA"),
    components: &["transformer"],
    component_use: &[("over", &["transformer"])],
    loras: Some(&[]),
    min_bits: Some(16),
    encoded_leaves: Some("refuse"),
    ..SlotSpec::EMPTY
};

const GENERATE_SLOTS: &[SlotSpec] =
    &[EXPANDER_I2I_SLOT, EXPANDER_T2I_SLOT, MODEL_SLOT, TEXT_ENCODER_SLOT, VAE_SLOT];
const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    EXPANDER_I2I_SLOT, EXPANDER_T2I_SLOT, MODEL_SLOT_WITH_FUN_ACC, TEXT_ENCODER_SLOT,
    turbo_lora_slot(true, None), VAE_SLOT,
];
const IMAGE_SLOTS: &[SlotSpec] = &[
    EXPANDER_I2I_SLOT, EXPANDER_T2I_SLOT, MODEL_SLOT_WITH_FUN_ACC, TEXT_ENCODER_SLOT,
    turbo_lora_slot(false, Some("request.turbo")), VAE_SLOT,
];
const QUANTIZE_SLOTS: &[SlotSpec] = &[
    QUANTIZE_SOURCE_SLOTS[0],
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        class: Some("QwenImage21Model"),
        components: &["text_encoder", "transformer"],
        component_use: &[("denoise", &["transformer"]), ("encode", &["text_encoder"])],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];
const UPSCALE_SLOTS: &[SlotSpec] = &[
    MODEL_SLOT_WITH_FUN_ACC, RESTORE_LORA_SLOT, TEXT_ENCODER_SLOT, turbo_lora_slot(true, None), VAE_SLOT,
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("int8"),
    weights_output("svdq-nvfp4"),
    weights_output("w4a8"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_tool_reserved("Image", "image", &["image1", "image2", "image3", "image4", "image5", "image6", "image7", "image8", "image9", "image10"])
        .with_router_priority(90)
        .with_result_json(IMAGE_RESULT_JSON)
        .with_estimate(EstimateSpec { size: &[("megapixels", "double(request.megapixels)"), ("steps", "request.turbo ? 4.0 : 40.0")], ms: "measured(machine, \"generate\").warm_ms * (0.966 * pow(size.megapixels / measured(machine, \"generate\").request.megapixels, 1.19) * size.steps / 40.0 + 0.034)" }),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_export("quantize_calibrated")
        .with_memoize(false, &[])
        .with_concurrency(cozy_plugin_spec::ConcurrencyMode::Exclusive)
        .with_ephemeral_outputs(true)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("qwen_image_2")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_tool_reserved("Upscale", "image", &["image1", "image2", "image3", "image4", "image5", "image6", "image7", "image8", "image9", "image10"])
        .with_role(ToolRole::Upscale)
        .with_result_json(IMAGE_RESULT_JSON),
];

const QWEN2_RECIPE_INCLUDE: &[&str] = &[
    "transformer.transformer_blocks.*.attn.to_[qkv].weight",
    "transformer.transformer_blocks.*.attn.to_out.0.weight",
    "transformer.transformer_blocks.*.img_mlp.*.weight",
    "text_encoder.blk.*.attn_[qkvo]*.weight",
    "text_encoder.blk.*.ffn_[gud]*.weight",
];

const fn qwen2_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    calibrate: Option<&'static str>,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate,
        model_class: "QwenImage21Model",
        component_use: &[("denoise", &["transformer"]), ("encode", &["text_encoder"])],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: QWEN2_RECIPE_INCLUDE,
            exclude: &[],
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    qwen2_recipe(
        "int8", "int8", "INT8",
        "sha256:d589f0eec53010fbf2be21dc31482a181c04386d203aeeb5f4fef314e589b0d4",
        None, &[("text_encoder.*", "ggml.q8_0")],
    ),
    qwen2_recipe(
        "svdq_nvfp4", "svdq-nvfp4", "SVDQ_NVFP4",
        "", Some("qwen_image_2.quantize:calibrate"),
        &[("text_encoder.*", "ggml.q8_0"), ("transformer.*", "svdq.nvfp4")],
    ),
    qwen2_recipe(
        "w4a8", "w4a8", "W4A8",
        "sha256:a7cd0d09bc38560b3c7d8dfc53ccb8fc7f3eeb5657b67145dd646d62aa69f62c",
        None, &[("text_encoder.*", "ggml.q8_0"), ("transformer.*", "w4a8.convrot")],
    ),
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
        capabilities: &["t2i", "edit", "ref", "typography"],
        styles: &["realistic", "illustration", "typography", "editorial"],
        supports_negative: false,
        recommended: Some(RecommendedDefaultsSpec {
            cfg: None,
            steps: Some(28),
            megapixels: Some(4.0),
            aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
        }),
        native_rewriter: Some(NativeRewriterSpec {
            label: "Qwen-Image 2.1 Enhancer",
            description: "Qwen-Image 2.1 native T2I / I2I prompt enhancer",
            target: "qwen3.5/ask",
            t2i_slots: &["expander_t2i"],
            i2i_slots: &["expander_i2i"],
            // Empty `system` instructs the LLM runtime to load each enhancer checkpoint's own
            // embedded `system_prompt.txt` verbatim (cl-1432 / QP-4), passing the user's draft
            // unmodified without Cozy-injected addenda (Owner decision, 2026-12-23).
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            user_t2i: NativeUserFormat::PlainDraft,
            user_i2i: NativeUserFormat::PlainDraft,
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
    },
    prompt_guide: Some(include_str!("../../../models/qwen-image-2/PROMPT_GUIDE.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
