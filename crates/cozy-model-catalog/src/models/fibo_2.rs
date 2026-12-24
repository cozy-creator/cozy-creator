//! Built-in model specification for `_/fibo-2`.

use cozy_plugin_spec::{
    AspectRatio, CanvasPolicy, EntrypointSpec, JsonPromptSchemaSpec, JsonRequiredFieldSpec,
    ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt,
    NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec,
    PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RewriterSamplingSpec,
    RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec,
};

use crate::shared::{
    EDIT_FRAME_TYPE_JSON, EditFrame, GGML_DEFAULT_EXCLUDES, GGML_SSM_DEFAULT_EXCLUDES,
    IMAGE_RESULT_JSON, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON, RATIO_16_EXTRA_JSON,
    RETIRED_INSTRUCTIONS_KEEP_UNCHANGED, quantize_entrypoint, weights_output,
};

const FIBO_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"<image_{n}>\"}],\"max\":4,\"promote_edit_to_front\":true}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Fibo 2.0 Dev, 50 steps with CFG 5: text to image, or an edit of up to four ordered pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 4, default, type_json = FIBO_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
    #[cozy(staged_media(image))]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "Fibo 2.0 Edit Turbo, 4 steps without guidance: text to image, or an edit of up to four ordered pictures.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 4, default, type_json = FIBO_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
    #[cozy(staged_media(image))]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Fibo 2.0 on a canvas: Edit Turbo, or Dev.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 4, default, type_json = FIBO_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = RATIO_16_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = EDIT_FRAME_TYPE_JSON)]
    pub edit_frame: Option<EditFrame>,
    #[cozy(staged_media(image))]
    pub mask: Option<StagedMedia>,
}

const FIBO_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("decode", &["vae"]),
    ("denoise", &["transformer"]),
    ("encode_images", &["vae"]),
];

const fn fibo_upsampler_slot(
    name: &'static str,
    default_ref: &'static str,
    label: &'static str,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some(default_ref),
        class: Some("Captioner"),
        components: &["model"],
        component_use: &[("caption", &["model"])],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        label: Some(label),
        ..SlotSpec::EMPTY
    }
}

const fn fibo_model_slot(
    name: &'static str,
    required: bool,
    default_ref: &'static str,
    needs: Option<&'static str>,
    label: Option<&'static str>,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Checkpoint,
        required,
        default_ref: Some(default_ref),
        class: Some("Fibo2"),
        components: &["transformer", "vae"],
        component_use: FIBO_COMPONENT_USE,
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        needs,
        encoded_leaves: Some("accept"),
        label,
        primary: Some(true),
        ..SlotSpec::EMPTY
    }
}

const EDIT_UPSAMPLER_SLOT: SlotSpec = fibo_upsampler_slot(
    "edit_upsampler",
    "briaai/fibo-edit-vlm@0.1.0",
    "Prompt helper (Image Edit)",
);
const UPSAMPLER_SLOT: SlotSpec = fibo_upsampler_slot(
    "upsampler",
    "briaai/fibo-vlm@0.1.0",
    "Prompt helper (Text-to-Image)",
);
const TEXT_ENCODER_SLOT: SlotSpec = SlotSpec {
    name: "text_encoder",
    kind: SlotKind::TextEncoder,
    required: true,
    default_ref: Some("dreamfast/qwen3-vl-4b-heretic-fibo@0.2.0"),
    class: Some("Fibo2TextEncoder"),
    components: &["text_encoder"],
    component_use: &[("encode", &["text_encoder"])],
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    label: Some("Text encoder"),
    ..SlotSpec::EMPTY
};

const DEV_REF: &str = "briaai/fibo-2-dev@0.1.1";
const TURBO_REF: &str = "briaai/fibo-2-edit-turbo@0.2.0";

const GENERATE_SLOTS: &[SlotSpec] = &[
    EDIT_UPSAMPLER_SLOT,
    fibo_model_slot("model", true, DEV_REF, None, None),
    TEXT_ENCODER_SLOT,
    UPSAMPLER_SLOT,
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    EDIT_UPSAMPLER_SLOT,
    fibo_model_slot("model", true, TURBO_REF, None, None),
    TEXT_ENCODER_SLOT,
    UPSAMPLER_SLOT,
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    EDIT_UPSAMPLER_SLOT,
    fibo_model_slot("full", false, DEV_REF, Some("!request.turbo"), Some("Full model")),
    fibo_model_slot("model", false, TURBO_REF, Some("request.turbo"), Some("Fast model")),
    TEXT_ENCODER_SLOT,
    UPSAMPLER_SLOT,
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    weights_output("fp8"),
    weights_output("int8"),
    weights_output("nvfp4"),
    weights_output("q4_k"),
    weights_output("q8_0"),
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("fibo_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("fibo_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("fibo_2")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Image", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    quantize_entrypoint(QUANTIZE_WEIGHTS_OUTPUTS),
];

const FIBO_TOP_KEYS: &[&str] = &[
    "short_description",
    "objects",
    "background_setting",
    "lighting",
    "aesthetics",
    "photographic_characteristics",
    "style_medium",
    "text_render",
    "context",
    "artistic_style",
    "edit_instruction",
];

const FIBO_T2I_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: FIBO_TOP_KEYS,
    drop_keys: &["edit_instruction"],
    ..JsonPromptSchemaSpec::EMPTY
};

const FIBO_EDIT_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: FIBO_TOP_KEYS,
    required_field: Some(JsonRequiredFieldSpec {
        field: "edit_instruction",
        remove_alias: Some("reworded_prompt"),
        fallback_keys: &["short_description", "background_setting"],
        fallback_array_object: Some(("objects", "description")),
    }),
    ..JsonPromptSchemaSpec::EMPTY
};

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "fibo-2",
                label: "Fibo-2",
                edit_id: Some("fibo-2-edit"),
                edit_label: Some("Fibo-2 (Edit)"),
                dialect: "json",
                summary: Some("Structured visual-specification text-to-image and instruction-based editing with Bria Fibo 2.0."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "commercial", "illustration", "typography"],
                rules: "You are a structured JSON prompt composer for Bria Fibo 2.0 (Text-to-Image), matching Official `fibo-vlm`.\nOutput ONLY a single valid compact JSON object with these exact 10 top-level keys in canonical order (no markdown code fences, no commentary, no extra top-level keys):\n{\"short_description\":\"...\",\"objects\":[{\"description\":\"...\",\"location\":\"...\",\"relationship\":\"...\",\"relative_size\":\"...\",\"shape_and_color\":\"...\",\"texture\":\"...\",\"appearance_details\":\"...\"}],\"background_setting\":\"...\",\"lighting\":{\"conditions\":\"...\",\"direction\":\"...\",\"shadows\":\"...\"},\"aesthetics\":{\"composition\":\"...\",\"color_scheme\":\"...\",\"mood_atmosphere\":\"...\"},\"photographic_characteristics\":{\"depth_of_field\":\"...\",\"focus\":\"...\",\"camera_angle\":\"...\",\"lens_focal_length\":\"...\"},\"style_medium\":\"...\",\"text_render\":[],\"context\":\"...\",\"artistic_style\":\"...\"}\nRules:\n1. Write literal, matter-of-fact, concise descriptions (~1,500-3,000 chars total, no flowery prose).\n2. `short_description`: concise full-scene summary faithful to the user's subject, time-of-day, weather, and lighting mood.\n3. `objects`: list ONLY the primary subject(s) and elements actually mentioned or directly implied by the user's draft (1 entry for a single-subject draft — NEVER invent unrequested extra props, secondary objects, bottles, books, or background clutter; only invent creative visual designs when the draft is deliberately open-ended or explicitly invites original design). Keep each sub-field concise.\n4. `background_setting`: concise literal description of the setting (for posters or graphics, use a clean full-bleed ground rather than blank margins).\n5. `lighting`, `aesthetics`, `photographic_characteristics`, `style_medium`, `context`, `artistic_style`: concrete, literal values matching the draft's medium, mood, weather, and time-of-day.\n6. `text_render`: array of `{\"text\":\"EXACT USER TEXT\",\"location\":\"...\",\"size\":\"...\",\"color\":\"...\",\"font\":\"...\",\"appearance_details\":\"...\"}` objects ONLY for exact text requested or quoted by the user — emit an empty array `[]` when no text was requested. Keep every exact user-quoted text literal verbatim. Do NOT invent unsolicited signage, menus, slogans, or extra taglines; keep incidental background signs softly out-of-focus bokeh.",
                edit_rules: Some("You are a structured JSON prompt composer for Bria Fibo 2.0 (Edit & Reference), matching Official `fibo-edit-vlm`.\nOutput ONLY a single valid compact JSON object with these exact 11 top-level keys in canonical order (no markdown code fences, no commentary, no extra top-level keys):\n{\"short_description\":\"...\",\"objects\":[{\"description\":\"...\",\"location\":\"...\",\"relationship\":\"...\",\"relative_size\":\"...\",\"shape_and_color\":\"...\",\"texture\":\"...\",\"appearance_details\":\"...\"}],\"background_setting\":\"...\",\"lighting\":{\"conditions\":\"...\",\"direction\":\"...\",\"shadows\":\"...\"},\"aesthetics\":{\"composition\":\"...\",\"color_scheme\":\"...\",\"mood_atmosphere\":\"...\"},\"photographic_characteristics\":{\"depth_of_field\":\"...\",\"focus\":\"...\",\"camera_angle\":\"...\",\"lens_focal_length\":\"...\"},\"style_medium\":\"...\",\"text_render\":[],\"context\":\"...\",\"artistic_style\":\"...\",\"edit_instruction\":\"...\"}\nRules:\n1. Write literal, matter-of-fact, concise descriptions (~1,500-3,000 chars total) depicting the **changed finished state** in `short_description`, `objects`, and `background_setting` (on local edits, reflect the finished edited appearance rather than the pre-edit state).\n2. Anti-reference-copy rule: when placing a referenced subject into a new scene or pose, describe ONLY the target scene, pose, and lighting in `short_description`, `objects`, and `background_setting` — NEVER copy the reference image's original background, room, lab/studio props, or pose into the new scene.\n3. `objects`: list ONLY the subject(s) and elements visible in the target edited or composed scene — NEVER invent or substitute unrequested clothing, outfits, accessories, extra props, or background clutter. When the draft describes what the person wears, use that outfit in every view, including the object description, fabric, colors, and appearance details. Omit conflicting garments from the source photo. Use source clothing only if the draft leaves it unspecified.\n4. `edit_instruction`: clear, direct statement of what changed and what stays unchanged (subject identity, untouched regions, framing, background, and lighting continuity unless changed).\n5. Refer to a single attached image naturally as `the input image`, or strictly as `<image_1>`, `<image_2>`, ... when multiple images are attached (matching Fibo 2.0's official `<image_N>` edit syntax; NEVER emit raw Cozy `<name>` or `<edit:name>` tokens). Cite EVERY attached image (NEVER drop `<image_2>`, `<image_3>`, etc.) and visually compare them FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across <image_1>, <image_2>, and <image_3>`) with ONE corresponding entry in `objects` — NEVER split one subject into multiple entries or fabricate attribute transfers between photos of the same subject.\n6. `text_render`: emit an empty array `[]` unless exact text is requested or visible text is being edited; keep every exact user-quoted text literal verbatim and NEVER invent unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT add `labeled as \"Angry\"` unless explicitly requested).\n7. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), set `style_medium` and `artistic_style` to the target medium (for photorealism: candid real-world camera photograph with natural skin texture, real fabrics, and physical lighting — NOT anime, an illustration, a 3D render, or CGI), list what stays unchanged in `edit_instruction` without locking the source medium. When a picture is used solely as a pose or composition guide, explicitly state in `edit_instruction` that `<image_N>` is used ONLY as a pose/composition guide and forbid copying its drawing style, clothing, or face."),
                ref_template: None,
                t2v_template: None,
                output: "json",
                json_schema_hint: Some("{\"short_description\":\"...\",\"objects\":[{\"description\":\"...\",\"location\":\"...\",\"relationship\":\"...\",\"relative_size\":\"...\",\"shape_and_color\":\"...\",\"texture\":\"...\",\"appearance_details\":\"...\"}],\"background_setting\":\"...\",\"lighting\":{\"conditions\":\"...\",\"direction\":\"...\",\"shadows\":\"...\"},\"aesthetics\":{\"composition\":\"...\",\"color_scheme\":\"...\",\"mood_atmosphere\":\"...\"},\"photographic_characteristics\":{\"depth_of_field\":\"...\",\"focus\":\"...\",\"camera_angle\":\"...\",\"lens_focal_length\":\"...\"},\"style_medium\":\"...\",\"text_render\":[],\"context\":\"...\",\"artistic_style\":\"...\"}"),
                supports_negative_prompt: true,
                default_negative_prompt: Some("plastic skin, airbrushed, smooth featureless surface, oversaturated, lens flare, motion blur, soft out-of-focus haze, deformed anatomy, bad hands, watermark, unsolicited text"),
                avoid: &["markdown code fences or commentary around the JSON object", "inventing unrequested extra props, secondary objects, or background clutter", "omitting edit_instruction on image-conditioned edit JSON prompts"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.35,
                    edit_temperature: Some(0.3),
                    max_tokens: 2048,
                    edit_max_tokens: Some(2048),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: Some(5.0),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:4", "4:3", "16:9", "9:16"],
                }),
                edit_mode_on_image_refs: true,
                json_schema: Some(&FIBO_T2I_JSON_SCHEMA),
                edit_json_schema: Some(&FIBO_EDIT_JSON_SCHEMA),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const CAPTIONER_INCLUDE: &[&str] = &[
    "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "model.model.language_model.layers.*.mlp.*_proj.weight",
];

const FIBO_INCLUDE: &[&str] = &[
    "transformer.*.to_[qkv].weight",
    "transformer.*.to_out.0.weight",
    "transformer.*.w[13].weight",
    "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "text_encoder.model.language_model.layers.*.mlp.*_proj.weight",
];

const FIBO_NVFP4_INCLUDE: &[&str] = &[
    "transformer.*.to_[qkv].weight",
    "transformer.*.to_out.0.weight",
    "transformer.*.w[13].weight",
    "text_encoder.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "text_encoder.model.language_model.layers.*.mlp.*_proj.weight",
    "transformer.layers.*.w2.weight",
];

const fn captioner_recipe(
    name: &'static str,
    lane: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
    exclude: &'static [&'static str],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane,
        export,
        fingerprint,
        calibrate: None,
        model_class: "Captioner",
        component_use: &[("caption", &["model"])],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["model"],
            include: CAPTIONER_INCLUDE,
            exclude,
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const fn fibo_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
    include: &'static [&'static str],
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "Fibo2",
        component_use: FIBO_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer", "text_encoder"],
            include,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    captioner_recipe("captioner_q8_0", "q8_0", "CAPTIONER_Q8_0", "sha256:35fb0517e3db7fa38de1e38ddfb303e2138e3763902e0b2edd40b32d0eb01893", "ggml.q8_0", GGML_DEFAULT_EXCLUDES),
    captioner_recipe("captioner_q4_k", "q4_k", "CAPTIONER_Q4_K", "sha256:63b37feb8dba4588f54b2d59c72519e7331eb6f61d4b773518750e6c6b64bd4b", "ggml.q4_k", GGML_SSM_DEFAULT_EXCLUDES),
    fibo_recipe("fp8", "FP8", "sha256:cb70decbc25c3e6751167fd3b1e6985c2252b8acc9fbbead80e4738e5523bb45", "fp8.rowwise", FIBO_INCLUDE, &[("text_encoder.*", "ggml.q8_0")]),
    fibo_recipe("int8", "INT8", "sha256:0ee7923dd61ab3f295f86b9ff882e85d68c238f37dc15891d836cafbad1658b5", "int8.convrot", FIBO_INCLUDE, &[("text_encoder.*", "ggml.q8_0")]),
    fibo_recipe("nvfp4", "NVFP4", "sha256:583bdab79f73139027aeea986eed65c8daa9a93b2b7b06b31377bb557016f37d", "int8.convrot", FIBO_NVFP4_INCLUDE, &[("text_encoder.*", "ggml.q8_0"), ("transformer.layers.*", "nvfp4")]),
];

/// Canonical specification for `_/fibo-2`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/fibo-2",
    aliases: &[],
    release: "0.12.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "Fibo 2.0",
    summary: "Cozy text-to-image and image editing with Bria Fibo 2.0, Dev and Edit Turbo",
    runtime: RuntimeKind::Strassen,
    family: "fibo-2",
    application: "fibo_2:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "json",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "Fibo-2 VLM",
            description: "Bria Fibo-2 native JSON prompt expander",
            target: "qwen3.5/ask",
            t2i_slots: &["upsampler"],
            i2i_slots: &["edit_upsampler"],
            system_t2i: NativeSystemPrompt::Static(""),
            system_i2i: NativeSystemPrompt::Static(""),
            user_t2i: NativeUserFormat::Template {
                template: "<generate>\n{draft}",
                default_aspect_ratio: None,
            },
            user_i2i: NativeUserFormat::Template {
                template: "<edit>\nEditing instructions:\n{draft}",
                default_aspect_ratio: None,
            },
            temperature: 0.2,
            edit_temperature: Some(0.4),
            max_tokens: 4096,
            top_p: Some(0.9),
            thinking: Some(false),
            unwrap: NativeOutputUnwrapSpec::None,
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS_KEEP_UNCHANGED,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
