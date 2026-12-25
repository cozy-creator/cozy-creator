//! Built-in model specification for `_/p-h3-image`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptInput, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, ToolRole, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{
    EDIT_FRAME_TYPE_JSON, EditFrame, GGML_DEFAULT_EXCLUDES, IMAGE_RESULT_JSON,
    OPT_FLOAT_TYPE_JSON, quantize_entrypoint, weights_output,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "P-H3-Image, 8 steps without CFG at 4 MP: text to image, or an edit of the pictures the prompt mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 8, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<Picture {n}>\"}],\"max\":8,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":4,\"min\":0.25}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(range(1.0..=16.0), extra_json = "{\"step\":1,\"unit\":\"MP\"}", type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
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

const PH3_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("decode", &["vae"]),
    ("denoise", &["transformer"]),
    ("encode_pictures", &["vae"]),
    ("encode_text", &["text_connector", "text_encoder"]),
];

const MODEL_SLOT: SlotSpec = SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("prunaai/p-h3-image@0.2.1"),
    class: Some("PH3Image"),
    components: &["processor", "text_connector", "text_encoder", "transformer", "vae"],
    component_use: PH3_COMPONENT_USE,
    lora_target: Some("transformer"),
    loras: Some(&["transformer"]),
    encoded_leaves: Some("accept"),
    primary: Some(true),
    ..SlotSpec::EMPTY
};

const GENERATE_SLOTS: &[SlotSpec] = &[
    MODEL_SLOT,
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("prunaai/p-h3-image@0.2.1"),
        class: Some("PH3ImagePromptUpsampler"),
        components: &["prompt_upsampler"],
        component_use: &[("upsample", &["prompt_upsampler"])],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        label: Some("Prompt helper"),
        ..SlotSpec::EMPTY
    },
];

const UPSCALE_SLOTS: &[SlotSpec] = &[MODEL_SLOT];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("fp8"),
    weights_output("int8"),
    weights_output("nvfp4"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("p_h3_image")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_tool("P-H3-Image", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    quantize_entrypoint(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("p_h3_image")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_tool("Upscale", "image")
        .with_role(ToolRole::Upscale)
        .with_result_json(IMAGE_RESULT_JSON),
];

const PH3_RECIPE_INCLUDE: &[&str] = &[
    "transformer.transformer_blocks.*.attn.to_[qkv].weight",
    "transformer.transformer_blocks.*.attn.to_out.0.weight",
    "transformer.transformer_blocks.*.ff.net.0.proj.weight",
    "transformer.transformer_blocks.*.ff.net.2.weight",
    "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight",
    "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight",
    "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight",
    "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight",
    "transformer.context_embedder.weight",
    "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "text_encoder.model.language_model.layers.*.mlp.*_proj.weight",
    "prompt_upsampler.model.language_model.layers.*.mlp.*_proj.weight",
    "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_qkv.weight",
    "prompt_upsampler.model.language_model.layers.*.linear_attn.in_proj_z.weight",
    "prompt_upsampler.model.language_model.layers.*.linear_attn.out_proj.weight",
    "prompt_upsampler.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "prompt_upsampler.lm_head.weight",
];

const fn ph3_recipe(
    name: &'static str, lane: &'static str, export: &'static str, fingerprint: &'static str,
    encoding: &'static str, encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name, lane, export, fingerprint, calibrate: None, model_class: "PH3Image",
        component_use: PH3_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization", encoding, components: &["prompt_upsampler", "text_encoder", "transformer"],
            include: PH3_RECIPE_INCLUDE, exclude: GGML_DEFAULT_EXCLUDES, encodings,
            output_precision: Some("preserve"), hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    ph3_recipe("fp8", "fp8", "FP8", "sha256:8d46baf07bbbaa9cd14d65bc4f16a051e0fb47bfa9384b04fcbfea1bf84999d1", "fp8.rowwise", &[("text_encoder.*", "ggml.q8_0"), ("prompt_upsampler.*", "ggml.q8_0")]),
    ph3_recipe("int8", "int8", "INT8", "sha256:bfc877e45a72f4b9943e0fe8936393e5feefc1c96e1ed7940a236315e99b5302", "int8.convrot", &[("text_encoder.*", "ggml.q8_0"), ("prompt_upsampler.*", "ggml.q8_0")]),
    ph3_recipe("nvfp4", "nvfp4", "NVFP4", "sha256:1a26132d2b27648d057c57d6e9eef99d9ec91fac818ed733bedc7cb064f5fb95", "int8.convrot", &[
        ("text_encoder.*", "ggml.q8_0"),
        ("prompt_upsampler.*", "ggml.q8_0"),
        ("transformer.transformer_blocks.0.ff.net.2.weight", "int8.convrot"),
        ("transformer.transformer_blocks.1.ff.net.2.weight", "int8.convrot"),
        ("transformer.transformer_blocks.2.ff.net.2.weight", "int8.convrot"),
        ("transformer.transformer_blocks.*", "nvfp4"),
    ]),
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
        capabilities: &["t2i", "edit", "ref"],
        styles: &["realistic", "cinematic", "illustration"],
        supports_negative: false,
        recommended: Some(RecommendedDefaultsSpec {
            cfg: None,
            steps: Some(8),
            megapixels: Some(4.0),
            aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
        }),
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
    },
    prompt_guide: Some(include_str!("../../../models/minimax-h3/PROMPT_GUIDE_PH3.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
