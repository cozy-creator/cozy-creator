//! Built-in model specification for `_/ltx-2.5`.

use cozy_plugin_spec::{AspectRatio, EntrypointSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "LTX-2.5 Distilled, in two stages: a scene and its synchronized sound, then x2 spatial refinement. A pickup instead continues its take on one canvas: the take's last 25 frames and their sound held, what follows made.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(default = "")]
    pub prompt: String,
    #[cozy(staged_media(image), alias = "image")]
    pub first_frame: Option<StagedMedia>,
    #[cozy(staged_media(image), alias = "end_frame")]
    pub last_frame: Option<StagedMedia>,
    #[cozy(default = 5.0, range(1.0..=20.0), alias = "duration", extra_json = "{\"unit\":\"s\"}")]
    pub duration_s: f64,
    #[cozy(choices("720p", "1080p", "4k"), default = "1080p")]
    pub resolution: String,
    #[cozy(extra_json = "{\"ratios\":{\"max\":2,\"min\":0.5}}")]
    pub aspect_ratio: Option<AspectRatio>,
    pub seed: Option<u64>,
    #[cozy(default = true, advanced)]
    pub audio: bool,
    #[cozy(staged_media(audio), advanced)]
    pub audio_input: Option<StagedMedia>,
    #[cozy(staged_media(video), advanced, alias = "reference_video", alias = "control_video", alias = "video_conditioning")]
    pub video_input: Option<StagedMedia>,
    #[cozy(default = false, advanced)]
    pub dfr: bool,
    #[cozy(type_json = "{\"union\":[\"null\",{\"pickup\":{\"fields\":[{\"name\":\"take\",\"type\":{\"fields\":[],\"media\":\"video\"}},{\"constraints\":{\"ge\":0},\"name\":\"out_frame\",\"type\":\"int\"}]}}]}")]
    pub pickup: Option<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "retake", summary = "A range of a take made again from text, the frames and sound on both sides held as context: upstream's retake (`TemporalRegionMask`) on LTX Desktop's window and sampler, at most 20 s a canvas, a longer range in pieces left to right. Only the range's span is read for the model. The take's own frames and sound come back outside the range, blending into the made ones over 16 frames and 40 ms; at a shot change the range ends there instead.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct RetakeInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    #[cozy(range(0.0..=3600.0), extra_json = "{\"unit\":\"s\"}")]
    pub start_s: f64,
    #[cozy(range(0.0..=3600.0), extra_json = "{\"unit\":\"s\"}")]
    pub end_s: f64,
    #[cozy(default = "", extra_json = "{\"placeholder\":\"What happens instead, and what is heard\"}")]
    pub prompt: String,
    #[cozy(choices("both", "sound", "video"), default = "both", extra_json = "{\"label\":\"Redo\",\"options\":{\"both\":{\"description\":\"Both are made again in the range\",\"words\":\"Picture and sound\"},\"sound\":{\"description\":\"The take's picture stays as it is\",\"words\":\"Sound only\"},\"video\":{\"description\":\"The take's sound stays as it is\",\"words\":\"Picture only\"}}}")]
    pub redo: String,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("lightricks/ltx-2.5@0.2.0"),
        class: Some("Ltx25"),
        components: &["audio_vae", "connectors", "latent_upsampler", "transformer", "vae", "vocoder"],
        component_use: &[
            ("canvas", &["audio_vae", "connectors", "transformer", "vae"]),
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["audio_vae", "connectors", "transformer", "vae"]),
            ("encode", &["text_encoder"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_video", &["vae"]),
            ("upscale", &["latent_upsampler", "vae"]),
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
        default_ref: Some("igorls/gemma-4-12b-it-heretic-v1-ltx-2.5@0.1.0"),
        class: Some("Ltx25TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    // Separate generative Gemma-4 instruct checkpoint for prompt enhancement: upstream
    // `Lightricks/LTX-2` fine-tuned `gemma4_unified` (`text_encoder`) strictly for diffusion
    // conditioning (encode-only; autoregressive generation outputs random gibberish).
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("google/gemma-4-e2b-it@0.2.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const RETAKE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("lightricks/ltx-2.5@0.2.0"),
        class: Some("Ltx25"),
        components: &["audio_vae", "connectors", "transformer", "vae", "vocoder"],
        component_use: &[
            ("canvas", &["audio_vae", "connectors", "transformer", "vae"]),
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["audio_vae", "connectors", "transformer", "vae"]),
            ("encode", &["text_encoder"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_video", &["vae"]),
            ("upscale", &["latent_upsampler", "vae"]),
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
        default_ref: Some("igorls/gemma-4-12b-it-heretic-v1-ltx-2.5@0.1.0"),
        class: Some("Ltx25TextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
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
    WeightsOutputSpec {
        output_id: "q8_0",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Video)
        .with_slots(GENERATE_SLOTS)
        .with_module("ltx_2_5")
        .with_memoize(true, &["seed"])
        .with_prompting("video")
        .with_tool("LTX-2.5", "video")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"},{\"name\":\"prompt\",\"type\":\"str\"}]}"),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<RetakeInput>(OutputKind::Video)
        .with_slots(RETAKE_SLOTS)
        .with_module("ltx_2_5")
        .with_memoize(true, &["seed"])
        .with_prompting("video")
        .with_tool("LTX-2.5 Retake", "retake")
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"},{\"name\":\"prompt\",\"type\":\"str\"}]}"),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "video",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "ltx-2.5",
                label: "LTX-2.5 Video",
                edit_id: None,
                edit_label: None,
                dialect: "cinematic",
                summary: Some("Synchronized audio-video generation from text or a first frame, shot continuation, and range retakes with LTX-2.5."),
                capabilities: &["t2v", "i2v", "edit"],
                styles: &["cinematic", "realistic", "illustration"],
                rules: "You are an expert audio-video prompt writer for Lightricks LTX-2.5 following its official prompting guide.\nWrite a single flowing present-tense chronological paragraph (at most 200 words — NO shot lists, NO numbered beats, NO markdown headers, NO tag syntax) covering all six core elements seamlessly:\n1. Shot type and camera framing/movement (static, slow dolly, handheld tracking, shallow depth of field).\n2. Main subject appearance, wardrobe, and concrete movements/gestures starting directly with the action.\n3. Setting, environment, lighting, and color palette.\n4. Synchronized audio, ambient soundscape, voice tone, and any spoken dialogue quoted inline in prose (e.g., `speaks in a calm voice, saying, 'We leave at dawn.'`).\n5. Describe any visual transitions in natural prose (`hard cut`, `match cut`) rather than shot labels.\nAvoid empty buzzwords ('8k', 'masterpiece'). Output only the prompt text.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["static image-only descriptions with no temporal motion", "empty quality buzzwords", "disconnected bullet fragments instead of fluid shot choreography"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: None,
                    max_tokens: 512,
                    edit_max_tokens: None,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: None,
                    megapixels: None,
                    aspect_ratios: &["16:9", "9:16", "1:1", "4:3", "3:2"],
                }),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "enhancer_q8_0",
        lane: "q8_0",
        module: "ltx_2_5.quantize",
        export: "ENHANCER_Q8_0",
        fingerprint: "sha256:35fb0517e3db7fa38de1e38ddfb303e2138e3763902e0b2edd40b32d0eb01893",
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[
            ("ask", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "ltx_2_5.quantize",
        export: "FP8",
        fingerprint: "sha256:05dc1f5134875ecd9283906014d83eec5b26e823a2cb8979863990c2f06b43b6",
        calibrate: None,
        model_class: "Ltx25",
        component_use: &[
            ("canvas", &["audio_vae", "connectors", "transformer", "vae"]),
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["audio_vae", "connectors", "transformer", "vae"]),
            ("encode", &["text_encoder"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_video", &["vae"]),
            ("upscale", &["latent_upsampler", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder", "connectors"],
            include: &["transformer.transformer_blocks.*.to_[qkv].weight", "transformer.transformer_blocks.*.to_out.0.weight", "transformer.transformer_blocks.*ff.net.0.proj.weight", "transformer.transformer_blocks.*ff.net.2.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "connectors.*_connector.transformer_blocks.*.to_[qkv].weight", "connectors.*_connector.transformer_blocks.*.to_out.0.weight", "connectors.*_connector.transformer_blocks.*.ff.net.*.weight"],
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
        module: "ltx_2_5.quantize",
        export: "INT8",
        fingerprint: "sha256:a4ee5db8f86ee308f3c663d88b52a7d033660293764b6e369a0ea877bb4d0b63",
        calibrate: None,
        model_class: "Ltx25",
        component_use: &[
            ("canvas", &["audio_vae", "connectors", "transformer", "vae"]),
            ("decode_audio", &["audio_vae", "vocoder"]),
            ("decode_video", &["vae"]),
            ("denoise", &["audio_vae", "connectors", "transformer", "vae"]),
            ("encode", &["text_encoder"]),
            ("encode_audio", &["audio_vae"]),
            ("encode_video", &["vae"]),
            ("upscale", &["latent_upsampler", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder", "connectors"],
            include: &["transformer.transformer_blocks.*.to_[qkv].weight", "transformer.transformer_blocks.*.to_out.0.weight", "transformer.transformer_blocks.*ff.net.0.proj.weight", "transformer.transformer_blocks.*ff.net.2.weight", "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.model.language_model.layers.*.mlp.*_proj.weight", "connectors.*_connector.transformer_blocks.*.to_[qkv].weight", "connectors.*_connector.transformer_blocks.*.to_out.0.weight", "connectors.*_connector.transformer_blocks.*.ff.net.*.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

/// Exact verbatim `gemma4_t2v_system_prompt.txt` from `Lightricks/LTX-2`.
const LTX25_GEMMA4_T2V_SYSTEM_PROMPT: &str = r#"You are given a user's short text-to-video request. Write a single, highly detailed audio-visual caption describing the video that best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up)
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle).
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep every stated action in motion.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly 150–220 words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene LOOKS at its most visually striking, never adding new objects or actions. Keep everything else (framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified."#;

/// Exact verbatim `gemma4_i2v_system_prompt.txt` from `Lightricks/LTX-2`.
const LTX25_GEMMA4_I2V_SYSTEM_PROMPT: &str = r#"You are given a REFERENCE IMAGE (the exact first frame of the video) and a user's short image-to-video request. Write a single, highly detailed audio-visual caption describing the video that BEGINS from this exact reference image and best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

FIRST-FRAME / IMAGE GROUNDING (do this first): the opening of your caption must match the reference image exactly — same subject(s), identity, appearance, clothing, setting, lighting, and composition as shown. The video starts on this frame; describe it faithfully, then narrate chronologically as the user's requested action unfolds from it. Never contradict, replace, or invent things not consistent with the image. Single continuous take — no hard cuts.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements — grounded in and consistent with the reference image. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up) — consistent with how the reference image is framed at the start.
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene starting from this frame.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle) — matching the reference image's viewpoint at the opening.
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep the user's requested motion/action central and in motion throughout.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly 150–220 words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style or contradicting the reference image): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene, starting from this frame, LOOKS at its most visually striking, never adding new objects or actions and never contradicting the first frame. Keep everything else (first-frame grounding, framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified."#;

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec {
        name: "instructions",
        reason: "The `instructions` field is retired; use `prompt` instead.",
    },
    RetiredFieldSpec {
        name: "steps",
        reason: "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`.",
    },
    RetiredFieldSpec {
        name: "num_inference_steps",
        reason: "LTX-2.5 uses fixed distilled schedules and does not accept `steps` or `num_inference_steps`.",
    },
];

/// Canonical specification for `_/ltx-2.5`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/ltx-2.5",
    aliases: &["_/ltx-2-5", "_/ltx25"],
    release: "0.4.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "LTX-2.5",
    summary: "LTX-2.5 synchronized video and audio from text or a first frame, a take continued, and a range of a take redone",
    runtime: RuntimeKind::Strassen,
    family: "ltx25",
    application: "ltx_2_5:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1, 2],
    canvas: None,
    prompting: PromptingSpec {
        dialect: "cinematic",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "LTX-2.5 Gemma-4 Upsampler",
            description: "LTX-2.5 native Gemma-4-E2B-it video prompt upsampler",
            target: "qwen3.5/ask",
            t2i_slots: &["expander"],
            i2i_slots: &["expander"],
            excluded_entrypoints: &["retake"],
            system_t2i: NativeSystemPrompt::Static(LTX25_GEMMA4_T2V_SYSTEM_PROMPT),
            system_i2i: NativeSystemPrompt::Static(LTX25_GEMMA4_I2V_SYSTEM_PROMPT),
            user_t2i: NativeUserFormat::Template {
                template: "user prompt: {draft}",
                default_aspect_ratio: None,
            },
            user_i2i: NativeUserFormat::Template {
                template: "User Raw Input Prompt: {draft}.",
                default_aspect_ratio: None,
            },
            temperature: 0.0,
            max_tokens: 600,
            top_p: Some(1.0),
            thinking: Some(false),
            stop: &["<turn|>", "<end_of_turn>", "<eos>"],
            unwrap: NativeOutputUnwrapSpec::StripTagPairs {
                open: "<|channel>",
                close: "<channel|>",
            },
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
