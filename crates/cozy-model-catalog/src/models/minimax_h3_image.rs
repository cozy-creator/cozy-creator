//! Built-in model specification for `_/minimax-h3-image`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptForm, PromptInput, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{
    EDIT_FRAME_TYPE_JSON, EditFrame, IMAGE_RESULT_JSON,
    OPT_FLOAT_TYPE_JSON, quantize_entrypoint, weights_output,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "MiniMax-H3-Image, 6 steps without CFG at 4 MP (up to 20 MP): text to image, or an edit of the pictures the prompt mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 16, default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<Picture {n}>\"}],\"max\":16,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(inferable, extra_json = "{\"ratios\":{\"max\":2.3333333333333335,\"min\":0.42857142857142855}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(range(4.0..=20.0), inferable, extra_json = "{\"step\":1,\"unit\":\"MP\"}", type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
    #[cozy(default = false, hidden, inferable, extra_json = crate::shared::keep_size_json!(20, 8192, 2.3333333333333335))]
    pub keep_size: bool,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("minimaxai/minimax-h3-image@0.1.1"),
        class: Some("H3Image"),
        components: &["transformer", "vae_decoder"],
        component_use: &[
            ("decode", &["vae_decoder"]),
            ("denoise", &["transformer"]),
        ],
        archs: &[("transformer", &["cozy.minimax_h3_image.dit/1"])],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        primary: Some(true),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae",
        kind: SlotKind::Vae,
        required: false,
        default_ref: None,
        class: Some("H3ImageDecoder"),
        components: &["vae_decoder"],
        component_use: &[
            ("decode", &["vae_decoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        label: Some("VAE decoder"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "vae_encoder",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("minimaxai/minimax-h3-image@0.1.1"),
        class: Some("H3ImageEncoder"),
        components: &["vae_encoder"],
        component_use: &[
            ("encode", &["vae_encoder"]),
        ],
        loras: Some(&[]),
        needs: Some("request.prompt.references.exists(r, r.type == \"image\")"),
        encoded_leaves: Some("accept"),
        label: Some("VAE encoder"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1"),
        class: Some("H3TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        label: Some("Text encoder"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("minimaxai/minimax-h3-image-pe@0.1.0"),
        class: Some("H3ImagePE"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
            ("expand", &["model"]),
            ("residuals", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        label: Some("Prompt helper"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("int8"),
    weights_output("nvfp4"),
    weights_output("q4_k"),
    weights_output("q8_0"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("minimax_h3_image")
        .with_memoize(true, &["seed"])
        .with_step_yieldable(true)
        .with_tool("MiniMax-H3-Image", "image")
        .with_router_priority(60)
        .with_result_json(IMAGE_RESULT_JSON),
    quantize_entrypoint(QUANTIZE_WEIGHTS_OUTPUTS),
];

const H3_IMAGE_PE_INCLUDE: &[&str] = &[
    "model.blk.*.attn_[qkvog]*.weight",
    "model.blk.*.ssm_out.weight",
    "model.blk.*.ffn_[gud]*.weight",
];

const H3_IMAGE_DIT_INCLUDE: &[&str] = &[
    "transformer.transformer_blocks.*.attn.to_[qkv].weight",
    "transformer.transformer_blocks.*.attn.to_out.0.weight",
    "transformer.transformer_blocks.*.ff.net.0.proj.weight",
    "transformer.transformer_blocks.*.ff.net.2.weight",
    "transformer.token_refiner.refiner_blocks.*.attn.to_[qkv].weight",
    "transformer.token_refiner.refiner_blocks.*.attn.to_out.0.weight",
    "transformer.token_refiner.refiner_blocks.*.ff.net.0.proj.weight",
    "transformer.token_refiner.refiner_blocks.*.ff.net.2.weight",
    "transformer.context_embedder.weight",
];

const fn h3_image_pe_recipe(
    name: &'static str, lane: &'static str, export: &'static str, fingerprint: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name, lane, export, fingerprint, calibrate: None, model_class: "H3ImagePE",
        component_use: &[("ask", &["model"]), ("expand", &["model"]), ("residuals", &["model"])],
        plan: QuantizePlanSpec {
            kind: "quantization", encoding: "ggml.q8_0", components: &["model"],
            include: H3_IMAGE_PE_INCLUDE, exclude: &[], encodings,
            output_precision: Some("preserve"), hook: None,
        },
    }
}

const fn h3_image_dit_recipe(
    name: &'static str, lane: &'static str, export: &'static str, fingerprint: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name, lane, export, fingerprint, calibrate: None, model_class: "H3Image",
        component_use: &[("decode", &["vae_decoder"]), ("denoise", &["transformer"])],
        plan: QuantizePlanSpec {
            kind: "quantization", encoding: "int8.convrot", components: &["transformer"],
            include: H3_IMAGE_DIT_INCLUDE, exclude: &[], encodings,
            output_precision: Some("preserve"), hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    h3_image_pe_recipe("expander_q8_0", "q8_0", "EXPANDER_Q8_0", "sha256:7daf0f84e1e7797d3721e70b463ad720422574d862f2871fe4b134fdae307a72", &[]),
    h3_image_pe_recipe("expander_q4_k", "q4_k", "EXPANDER_Q4_K", "sha256:475275bbd89e7fd2dc5b06dfd06f858ca4d4d03384b9159824c2fe8881d8be97", &[("model.blk.*.ffn_*", "ggml.q4_k")]),
    h3_image_dit_recipe("int8", "int8", "INT8", "sha256:c7a5150efd168a3ea1878fe9babd4e1840e53842d860b9385f296eb635929e97", &[]),
    h3_image_dit_recipe(
        "nvfp4",
        "nvfp4",
        "NVFP4",
        "sha256:3e75ae4844df9030b0e28195e3648f81fe75dd04f8f2dfc2caf91f3cb1705120",
        &[
            ("transformer.transformer_blocks.0.ff.net.2.weight", "int8.convrot"),
            ("transformer.transformer_blocks.1.ff.net.2.weight", "int8.convrot"),
            ("transformer.transformer_blocks.2.ff.net.2.weight", "int8.convrot"),
            ("transformer.transformer_blocks.*", "nvfp4"),
        ],
    ),
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
];

/// Canonical specification for `_/minimax-h3-image`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/minimax-h3-image",
    aliases: &[],
    title: "MiniMax-H3-Image",
    summary: "MiniMax-H3-Image, MiniMax's image model: text to image, or an edit of up to 16 pictures, at 4 MP (up to 20 MP) in 6 steps",
    runtime: RuntimeKind::Strassen,
    family: "minimax-h3-image",
    application: "minimax_h3_image:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 32, min_side: 512, max_side: 8192, max_mp: 20.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        form: Some(PromptForm::Words),
        edit_first: true,
        // `face_alone`: an edit that shows no more of a person than their face goes better with only their face sheet, measured (xs-294).
        capabilities: &["t2i", "edit", "ref", "typography", "face_alone"],
        styles: &["realistic", "cinematic", "illustration", "editorial"],
        supports_negative: false,
        recommended: Some(RecommendedDefaultsSpec {
            cfg: None,
            steps: Some(6),
            megapixels: Some(4.0),
            aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
        }),
        native_rewriter: Some(NativeRewriterSpec {
            label: "MiniMax-H3-Image PE",
            description: "MiniMax-H3-Image native prompt expander",
            target: "qwen3.5/ask",
            t2i_slots: &["expander"],
            i2i_slots: &["expander"],
            // Empty `system` instructs the LLM runtime to load the authors' verbatim
            // `prompt/t2i/system_prompt.txt`, `prompt/t2i/task_prompt.txt`, and
            // `prompt/edit/task_prompt.txt` assets directly from `minimaxai/minimax-h3-image-pe`
            // (exact `expander.py` / `minimax_h3::image_h3::format_h3_image_pe_prompt` layout,
            // zero hand-written paraphrases).
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            user_t2i: NativeUserFormat::PlainDraft,
            user_i2i: NativeUserFormat::OptionalAspectPrefix {
                prefix: "User Aspect Ratio Selection: ",
                sep: "\n\n",
            },
            // Live RTX 4090 qualification (`kyouko`, 2026-12-23): `temperature: 1.0, max_tokens: 4096`
            // produced empty output after `</think>`; `temperature: 0.6, max_tokens: 6144, thinking: Some(true)`
            // with `max_edge: 1024` reliably emits valid `expanded_caption` JSON (~2,172 tokens).
            temperature: 0.6,
            max_tokens: 6144,
            top_p: Some(0.95),
            top_k: Some(20),
            presence_penalty: Some(0.0),
            edit_presence_penalty: Some(0.0),
            thinking: Some(true),
            stop: &["<|im_end|>", "<|endoftext|>"],
            unwrap: NativeOutputUnwrapSpec::LastJsonObject {
                prompt_keys: &["expanded_caption", "caption", "prompt"],
                aspect_key: Some("target_aspect_ratio"),
                ratio_follow_key: Some("aspect_ratio"),
            },
            ..NativeRewriterSpec::DEFAULT
        }),
    },
    prompt_guide: Some(include_str!("../../../models/minimax-h3/PROMPT_GUIDE_IMAGE.md")),
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
