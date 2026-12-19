//! Built-in model specification for `_/kandinsky-6`.

use cozy_plugin_spec::{AspectRatio, EntrypointSpec, ModelInputs, ModelSpec, NativeRewriterSpec, OutputKind, PromptDialectSpec, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Kandinsky 6.0 native 44.1 kHz audio and video generation (Lite 3B and Pro 29B, PiFlow 10-step distill and base 50-step): text-to-AV, text-to-video, image/first-last-frame to AV, audio-to-video lip-sync, and video-to-audio foley.")]
pub struct GenerateInput {
    pub prompt: String,
    #[cozy(default = "", advanced)]
    pub negative_prompt: String,
    #[cozy(staged_media(image))]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image))]
    pub last_frame: Option<StagedMedia>,
    #[cozy(staged_media(audio))]
    pub audio_input: Option<StagedMedia>,
    #[cozy(staged_media(video))]
    pub video_input: Option<StagedMedia>,
    #[cozy(default = 5.0, range(1.0..=10.0), extra_json = "{\"unit\":\"s\"}")]
    pub duration_s: f64,
    #[cozy(extra_json = "{\"ratios\":{\"max\":2.5,\"min\":0.4}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(advanced)]
    pub steps: Option<i64>,
    #[cozy(advanced)]
    pub guidance_scale: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(default = true, advanced)]
    pub audio: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "Kandinsky 6.0 VSR 2.0 2-step Full HD video super-resolution (2x / 2.25x / 4x) with Hann-blended spatial tiling and original stereo audio preservation.")]
pub struct UpscaleInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    #[cozy(default = 2.25, type_json = "{\"literal\":[2,2.25,4]}")]
    pub resolution_scale: f64,
    #[cozy(range(1..=50), advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(default = 0.7, range(0.05..=1.0), advanced)]
    pub lq_noise_scale: f64,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("kandinskylab/kandinsky-6.0-pro-distill-5s@0.1.0"),
        class: Some("Kandinsky6"),
        components: &["audio_vae", "text_encoder_2", "tokenizer_2", "transformer", "vae", "vocoder"],
        component_use: &[
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_clip", &["text_encoder_2", "tokenizer_2"]),
            ("encode_video", &["vae"]),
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
        default_ref: Some("kandinskylab/kandinsky-6.0-pro-distill-5s@0.1.0"),
        class: Some("Kandinsky6TextEncoder"),
        components: &["text_encoder", "tokenizer"],
        component_use: &[
            ("encode", &["text_encoder", "tokenizer"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const UPSCALE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("kandinskylab/kandinsky-6.0-vsr-2.0-distilled2steps@0.1.0"),
        class: Some("Kandinsky6SR"),
        components: &["latent_upscaler", "transformer", "vae"],
        component_use: &[
            ("decode_video", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_video", &["vae"]),
            ("upscale_latents", &["latent_upscaler"]),
        ],
        loras: Some(&[]),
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
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Video)
        .with_slots(GENERATE_SLOTS)
        .with_module("kandinsky_6")
        .with_memoize(true, &["seed"])
        .with_prompting("video")
        .with_tool("Kandinsky 6.0", "video")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"},{\"name\":\"prompt\",\"type\":\"str\"}]}"),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Video)
        .with_slots(UPSCALE_SLOTS)
        .with_module("kandinsky_6")
        .with_memoize(true, &["seed"])
        .with_prompting("video")
        .with_tool("Kandinsky 6.0 VSR Upscale", "upscale")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"},{\"name\":\"prompt\",\"type\":\"str\"}]}"),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "video",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "kandinsky-6",
                label: "Kandinsky 6.0 Video",
                edit_id: None,
                edit_label: None,
                dialect: "cinematic",
                summary: Some("Kandinsky 6.0 native 44.1 kHz audio and video generation, image-to-video, and lip-sync."),
                capabilities: &["t2v", "i2v", "lip-sync"],
                styles: &["cinematic", "realistic"],
                rules: "You are an expert audio-video prompt writer for Kandinsky 6.0 (T2AV / TI2AV).\nWrite clear, concrete narrative prose describing subjects, actions, expressions, setting, lighting, and camera motion across the 5-second clip, followed by grounded `Audio: ...` ambient and foley sound cues.\nWhen a character speaks on camera, enclose their exact spoken words in Kandinsky 6.0's official lip-sync speech tags `<S>spoken words<E>` (e.g., `turns toward the camera, opens her mouth and says <S>Hello<E>`).\nAvoid empty buzzwords or markdown. Output only the prompt text.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: None,
                avoid: &[],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: None,
                    max_tokens: 896,
                    edit_max_tokens: None,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: None,
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "kandinsky_6.quantize",
        export: "FP8",
        fingerprint: "sha256:046492f9f7795d687a57e22cc42ed89e2962d984a017452f93d6a33b84f95e66",
        calibrate: None,
        model_class: "Kandinsky6",
        component_use: &[
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_clip", &["text_encoder_2", "tokenizer_2"]),
            ("encode_video", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.visual_transformer_blocks.*.video_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.video_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.video_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.out_layer.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.out_layer.weight", "text_encoder.model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.layers.*.mlp.*_proj.weight"],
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
        module: "kandinsky_6.quantize",
        export: "INT8",
        fingerprint: "sha256:52cb910e0da120e0745a59fd470673ee9d43f52e46c4847c1834d3f3a355a711",
        calibrate: None,
        model_class: "Kandinsky6",
        component_use: &[
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_clip", &["text_encoder_2", "tokenizer_2"]),
            ("encode_video", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.visual_transformer_blocks.*.video_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.video_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.video_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.to_*.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.*.out_layer.weight", "transformer.visual_transformer_blocks.*.audio_dec_block.feed_forward.net.*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.va_cross_attention.out_layer.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.to_*.weight", "transformer.visual_transformer_blocks.*.av_cross_attention.out_layer.weight", "text_encoder.model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

/// Canonical specification for `_/kandinsky-6`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/kandinsky-6",
    aliases: &["_/kandinsky6", "_/kandinsky-6.0"],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Kandinsky 6.0",
    summary: "Kandinsky 6.0 native 44.1 kHz audio and video generation, image-to-video, and lip-sync (Lite 3B and Pro 29B)",
    runtime: RuntimeKind::Strassen,
    family: "kandinsky-6",
    application: "kandinsky_6:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1, 2],
    canvas: None,
    prompting: PromptingSpec {
        dialect: "cinematic",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec { model_ref: "kandinskylab/kandinsky-6.0-lite@0.1.0", temperature: 0.699999988079071, max_tokens: 1024, top_p: Some(0.8999999761581421), top_k: None, thinking: Some(false) }),
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: &[],
};
