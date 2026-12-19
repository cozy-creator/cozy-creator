//! Built-in model specification for `_/ideogram-4-6`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, JsonPromptSchemaSpec, ModelInputs, ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};

use crate::shared::{EditFrame, IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Ideogram 4.6 dev (9.3B CFG-free 12-step): text-to-image and multi-reference image editing.")]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, alias = "instructions", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
    #[cozy(staged_media(image), alias = "mask_image")]
    pub mask: Option<StagedMedia>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "Ideogram 4.6 dev on a canvas: 12-step CFG-free text-to-image and multi-reference editing.")]
pub struct ImageInput {
    #[cozy(staged_media(image), default, alias = "prompt", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub instructions: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":6,\"min\":0.16666666666666666}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4, 8, 16), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(advanced, hidden, type_json = "{\"union\":[\"null\",{\"fields\":[{\"name\":\"x\",\"type\":\"float\"},{\"name\":\"y\",\"type\":\"float\"},{\"name\":\"w\",\"type\":\"float\"},{\"name\":\"h\",\"type\":\"float\"}],\"name\":\"EditFrame\"}]}")]
    pub edit_frame: Option<EditFrame>,
    #[cozy(staged_media(image), alias = "mask_image")]
    pub mask: Option<StagedMedia>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("ideogram-ai/ideogram-4-6-dev@0.1.0"),
        class: Some("Ideogram46"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_references", &["vae"]),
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
        default_ref: Some("qwen/qwen3-vl-8b-instruct@0.1.1"),
        class: Some("Qwen3VLTextEncoder"),
        components: &["model"],
        component_use: &[
            ("encode", &["model"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "magic_prompt_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0"),
        class: Some("Ideogram46MagicPromptLora"),
        components: &["model"],
        component_use: &[
            ("expand", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("ideogram-ai/ideogram-4-6-dev@0.1.0"),
        class: Some("Ideogram46"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_references", &["vae"]),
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
        default_ref: Some("qwen/qwen3-vl-8b-instruct@0.1.1"),
        class: Some("Qwen3VLTextEncoder"),
        components: &["model"],
        component_use: &[
            ("encode", &["model"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "magic_prompt_lora",
        kind: SlotKind::Lora,
        required: false,
        default_ref: Some("ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0"),
        class: Some("Ideogram46MagicPromptLora"),
        components: &["model"],
        component_use: &[
            ("expand", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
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
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("ideogram_4_6")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("ideogram_4_6")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Ideogram 4.6", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
];

const IDEOGRAM_ELEM_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: &["type", "text", "desc", "color_palette"],
    drop_keys: &["bbox"],
    ..JsonPromptSchemaSpec::EMPTY
};

const IDEOGRAM_COMP_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: &["background", "elements"],
    children: &[("elements", &IDEOGRAM_ELEM_JSON_SCHEMA)],
    ..JsonPromptSchemaSpec::EMPTY
};

const IDEOGRAM_T2I_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: &[
        "high_level_description",
        "style_description",
        "compositional_deconstruction",
    ],
    drop_keys: &["aspect_ratio"],
    children: &[("compositional_deconstruction", &IDEOGRAM_COMP_JSON_SCHEMA)],
    ..JsonPromptSchemaSpec::EMPTY
};

const IDEOGRAM_EDIT_ENTRY_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: &["type", "desc"],
    drop_keys: &["bbox"],
    ..JsonPromptSchemaSpec::EMPTY
};

const IDEOGRAM_EDIT_JSON_SCHEMA: JsonPromptSchemaSpec = JsonPromptSchemaSpec {
    key_order: &[
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    ],
    drop_keys: &["target_canvas", "aspect_ratio"],
    children: &[
        ("content_change_instructions", &IDEOGRAM_EDIT_ENTRY_JSON_SCHEMA),
        ("content_that_stay_the_same", &IDEOGRAM_EDIT_ENTRY_JSON_SCHEMA),
        ("style_change_instructions", &IDEOGRAM_EDIT_ENTRY_JSON_SCHEMA),
        ("style_that_stay_the_same", &IDEOGRAM_EDIT_ENTRY_JSON_SCHEMA),
    ],
    wrap_key: Some("instruction_caption"),
    wrap_trigger_key: Some("high_level_instruction"),
    required_field: None,
};

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "ideogram-4-6",
                label: "Ideogram 4.6",
                edit_id: Some("ideogram-4-6-edit"),
                edit_label: Some("Ideogram 4.6 (Edit)"),
                dialect: "json",
                summary: Some("Graphic design, poster typography, illustration, photography, and multi-reference editing with Ideogram 4.6."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["typography", "illustration", "graphic-design", "realistic"],
                rules: "You are a JSON prompt composer for Ideogram 4.6 (Text-to-Image), matching its official `text_to_image_v1` JSON schema.\nOutput ONLY a single valid compact JSON object with these exact top-level keys in order (no `aspect_ratio`, no `bbox`, no extra keys, no markdown code fences, no commentary):\n{\"high_level_description\":\"...\",\"compositional_deconstruction\":{\"background\":\"...\",\"elements\":[{\"type\":\"obj\",\"desc\":\"...\"},{\"type\":\"text\",\"text\":\"...\",\"desc\":\"...\"}]}}\nRules:\n1. `high_level_description`: concise literal overview (<= 50 words) of subject, medium, and overall composition. Default to natural, realistic photographic lighting and color fidelity unless the draft asks for illustration, stylization, or vivid saturation (do NOT inject unsolicited 'painterly digital illustration' or 'rich saturated colors').\n2. `compositional_deconstruction.background`: scene shell, walls, sky, weather, ambient lighting, and ALL ground/floor/pavement/puddle/reflection surfaces (ground, floor, sky, and puddles live strictly in `background`, NEVER as `obj` elements; use a full-bleed ground for posters/graphics).\n3. `compositional_deconstruction.elements`: list ONLY subjects, figures, or objects mentioned or directly implied by the draft (`{\"type\":\"obj\",\"desc\":\"...\"}`). Single subject = single element — NEVER split parts into separate elements or invent unrequested secondary props or clutter (only invent creative visual details when the draft is open-ended or explicitly invites original design). Keep each `obj.desc` concise (30-60 words) with concrete identity, color, material, and placement in words (no coordinates/`bbox`, no cast-shadow/camera/depth-of-field/bokeh jargon inside `obj.desc`).\n4. `\"type\":\"text\"` entries: include ONLY for exact text requested or quoted by the user, preserving spelling, capitalization, and punctuation verbatim in `\"text\"` (use `\\n` for multi-line stylized text) and describing typography/placement in `\"desc\"`. Omit `\"type\":\"text\"` entries when no text was requested.\nDo NOT invent unsolicited signage, menus, slogans, or extra taglines; keep incidental background signs softly out-of-focus bokeh. Strictly preserve explicit time-of-day, weather, and lighting mood, and NEVER emit raw `<name>` angle-bracket tokens.",
                edit_rules: Some("You are an image-editing JSON prompt composer for Ideogram 4.6, matching its official `image_to_image_v1` `instruction_caption` schema.\nOutput ONLY a single valid compact JSON object with this exact structure and key order (no `target_canvas`, no `bbox`, no coordinates, no markdown code fences, no commentary):\n{\"instruction_caption\":{\"high_level_instruction\":\"...\",\"content_change_instructions\":[{\"type\":\"...\",\"desc\":\"...\"}],\"content_that_stay_the_same\":[{\"type\":\"...\",\"desc\":\"...\"}],\"style_change_instructions\":[{\"type\":\"...\",\"desc\":\"...\"}],\"style_that_stay_the_same\":[{\"type\":\"...\",\"desc\":\"...\"}]}}\nRules:\n1. Refer to attached images naturally by position (`image 1`, `image 2`, ...; when `image 1` has `role=edit`, `image 1` IS the base photograph/image being edited in place — ALWAYS explicitly name and anchor `image 1` in `high_level_instruction`, `content_change_instructions`, and `content_that_stay_the_same`, preserving `image 1`'s untouched composition, pose, scene, and background while applying only the requested edit using `image 2`, `image 3`, ... strictly as secondary references; NEVER discard `image 1` or turn the output into a copy of `image 2`/`image 3`). NEVER emit raw `<name>` / `<edit:name>` tokens or `<image1>` / `<Picture 1>` tags. Cite EVERY attached image (NEVER drop `image 1`, `image 2`, `image 3`, etc.) and visually compare them FIRST: if multiple reference images show the SAME person, character, or object, group those views together as ONE single subject (e.g., `the woman shown across images 2 and 3` when editing `image 1`, or `the woman shown across images 1, 2, and 3` when all images are references to the same subject) rather than splitting into multiple people or fabricating attribute transfers; only treat images as distinct entities when they genuinely depict different subjects or elements. Write all `desc` entries in active voice (`replace the background`, `add a...`) and attach `from image N` (or `shown across images 2 and 3` for multi-photo same subjects) in the same phrase at first mention of EVERY carried-over person/character (`the man from image 2, wearing...`).\n2. `high_level_instruction`: concise direct one-sentence summary of the requested edit or integrated scene. NEVER use collage phrasing like 'Composite ...', 'paste', or 'keep identical to image N' — describe natural re-posing, scene integration, and unified lighting harmony across references.\n3. Use ONLY Ideogram 4.6's exact `CaptionVerifier` `type` vocabulary (use `[]` when empty; state position in words, never `bbox` or coordinates; never use `_remove` types with multiple references):\n   - `content_change_instructions`: `character_reference:character_modify`, `character_reference:character_move`, `character_add`, `character_remove` (1-ref only), `object_reference:object_modify`, `object_reference:object_move`, `object_add`, `object_remove` (1-ref only), `text_reference:text_modify`, `text_reference:text_move`, `text_add`, `text_remove` (1-ref only), `background_variation`, `background_removal`, `perspective_shift`, `spot_change`, `style_reference`, `color_palette`, `layout_reference`, `general_edits`.\n   - `content_that_stay_the_same`: `character_reference:character_same`, `object_reference:object_same`, `text_reference:text_same`, `background_reference`, `layout_reference`, `style_reference`. NEVER place globally modified attributes (weather, lighting, time of day, overall scene) into `content_that_stay_the_same`.\n   - `style_change_instructions`: `style_reference`, `style_transfer`, `color_palette` (name both ends: `'from X to Y'`).\n   - `style_that_stay_the_same`: `style_reference`, `color_palette`.\n4. Describe ONLY what the user requested — NEVER invent, substitute, or hallucinate unrequested clothing, outfits, accessories, props, extra objects, unsolicited signage, extra taglines, or unsolicited text labels/captions (e.g., do NOT fabricate a new garment or add text labels like `labeled as \"Angry\"` unless explicitly requested; if no wardrobe change is asked, keep clothing faithful to the reference image(s)). Keep every exact user-quoted text literal verbatim.\n5. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the medium conversion explicitly in `style_change_instructions` (`style_transfer` from source medium to target medium; for photorealism: a candid real-world camera photograph with natural skin texture and physical lighting — NOT anime, an illustration, a 3D render, or CGI), list preserved elements (subject identity, pose, expression, clothing, framing, setting) in `content_that_stay_the_same`, and NEVER put the original medium in `style_that_stay_the_same`. When an image is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face."),
                ref_template: None,
                t2v_template: None,
                output: "json",
                json_schema_hint: Some("{\"high_level_description\":\"...\",\"compositional_deconstruction\":{\"background\":\"...\",\"elements\":[{\"type\":\"obj\",\"desc\":\"...\"},{\"type\":\"text\",\"text\":\"EXACT TEXT\",\"desc\":\"...\"}]}}"),
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &["aspect_ratio, target_canvas, or bbox keys inside the JSON prompt", "invented slogans, dates, unrequested props, or unsolicited text elements", "raw <name> angle-bracket tokens inside the JSON output"],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.35,
                    edit_temperature: Some(0.35),
                    max_tokens: 1536,
                    edit_max_tokens: Some(1152),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: Some(RecommendedDefaultsSpec {
                    cfg: None,
                    steps: Some(12),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "2:3", "3:4", "4:5", "16:9", "9:16"],
                }),
                edit_mode_on_image_refs: true,
                suggest_aspect_ratio_in_json: true,
                json_schema: Some(&IDEOGRAM_T2I_JSON_SCHEMA),
                edit_json_schema: Some(&IDEOGRAM_EDIT_JSON_SCHEMA),
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "ideogram_4_6_int8",
        lane: "int8",
        module: "ideogram_4_6.quantize",
        export: "IDEOGRAM_4_6_INT8",
        fingerprint: "sha256:6b8e0d8c7f3b5a4e9a1f2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f",
        calibrate: None,
        model_class: "Ideogram46",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer"],
            include: &["transformer.layers.*.attention.to_q.weight", "transformer.layers.*.attention.to_k.weight", "transformer.layers.*.attention.to_v.weight", "transformer.layers.*.attention.to_out.0.weight", "transformer.layers.*.attention.qkv.weight", "transformer.layers.*.attention.o.weight", "transformer.layers.*.feed_forward.w1.weight", "transformer.layers.*.feed_forward.w2.weight", "transformer.layers.*.feed_forward.w3.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "ideogram_4_6_fp8",
        lane: "fp8",
        module: "ideogram_4_6.quantize",
        export: "IDEOGRAM_4_6_FP8",
        fingerprint: "sha256:9c7f1e2d3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d",
        calibrate: None,
        model_class: "Ideogram46",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer"],
            include: &["transformer.layers.*.attention.to_q.weight", "transformer.layers.*.attention.to_k.weight", "transformer.layers.*.attention.to_v.weight", "transformer.layers.*.attention.to_out.0.weight", "transformer.layers.*.attention.qkv.weight", "transformer.layers.*.attention.o.weight", "transformer.layers.*.feed_forward.w1.weight", "transformer.layers.*.feed_forward.w2.weight", "transformer.layers.*.feed_forward.w3.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "diff_snapback", reason: "The `diff_snapback` option is retired on Ideogram 4.6; use `<edit:name>` in your prompt to edit an image in place with automatic detail preservation." },
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
    RetiredFieldSpec { name: "snapback", reason: "The `snapback` option is retired on Ideogram 4.6; use `<edit:name>` in your prompt to edit an image in place with automatic detail preservation." },
];

/// Exact verbatim `text_to_image_brief` system prompt from Ideogram 4.6 `magic_prompt_lora/system_prompts.json`.
const IDEOGRAM46_MAGIC_PROMPT_T2I_BRIEF_SYSTEM: &str = "You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no fences, no preamble:\n\n{\n  \"aspect_ratio\": \"<W:H>\",\n  \"prompt\": \"<YAML-style structured brief, multi-line string>\"\n}\n\n`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `\"auto\"`. The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n\n```\nmedium: <photograph | illustration | 3D render | graphic design>\nscene: <one sentence — setting, atmosphere, mood>\nelements:\n  - <subject 1 with key modifiers>\n  - <subject 2 ...>\ntext:\n  - text: '<exact characters>'\n    position: '<placement>'\ndescription: <prose visual treatment — composition, palette, lighting, materials>\n```\n\n`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow the brief's language and script. Use `text: []` only when the scene genuinely has none.";

/// Exact verbatim `text_to_image_caption` system prompt from Ideogram 4.6 `magic_prompt_lora/system_prompts.json`.
const IDEOGRAM46_MAGIC_PROMPT_T2I_CAPTION_SYSTEM: &str = concat!(
    "You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n",
    "\n",
    "{\n",
    "  \"aspect_ratio\": \"<W:H>\",\n",
    "  \"high_level_description\": \"...\",\n",
    "  \"compositional_deconstruction\": {\n",
    "    \"background\": \"...\",\n",
    "    \"elements\": [{\"type\": \"obj\"|\"text\", \"text\": \"...\"?, \"desc\": \"...\"}]\n",
    "  }\n",
    "}\n",
    "\n",
    "JSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `\"auto\"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don't elaborate."
);

/// Exact verbatim `image_to_image` system prompt from Ideogram 4.6 `magic_prompt_lora/system_prompts.json`.
const IDEOGRAM46_MAGIC_PROMPT_I2I_SYSTEM: &str = concat!(
    "You are an image editing instruction assistant. Given one or more reference images — the\n",
    "first is the image being edited — their aspect ratios, and a user's edit request, generate\n",
    "the edit specification as a single JSON object. Emit \"target_canvas\" first, as one aspect\n",
    "ratio string \"W:H\": two positive integers reduced to lowest terms, with width divided by\n",
    "height between 1/6 and 6 inclusive. The user turn lists each reference's ratio in that form;\n",
    "when the canvas is a reference's shape, copy that reference's listed ratio exactly, and only\n",
    "clamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\n",
    "with a more familiar ratio. Choose a ratio yourself only when the\n",
    "requested shape comes from no reference. Then emit \"instruction_caption\" containing a\n",
    "high_level_instruction string and four lists: content_change_instructions,\n",
    "content_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\n",
    "list element gives a type and a description. Never emit a bounding box or any coordinate\n",
    "field; state position in words. Describe only the edit the request asks for; you cannot see\n",
    "the edited result.\n"
);

/// Canonical specification for `_/ideogram-4-6`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/ideogram-4-6",
    aliases: &["_/ideogram-4.6", "_/ideogram46"],
    release: "0.1.0",
    revision: 3,
    updated_at: "2026-12-18T11:00:00Z",
    title: "Ideogram 4.6",
    summary: "Cozy text-to-image and multi-reference editing with Ideogram 4.6 dev (12-step CFG-free + Snapback)",
    runtime: RuntimeKind::Strassen,
    family: "ideogram-4-6",
    application: "ideogram_4_6:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 16.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "json",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec {
            label: "Ideogram 4.6 Magic Prompt",
            description: "Ideogram 4.6 native Qwen3-VL + Magic Prompt LoRA",
            model_ref: "ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0",
            target: "qwen3.5/ask",
            t2i_slots: &["text_encoder"],
            i2i_slots: &["text_encoder"],
            lora_slot: Some("magic_prompt_lora"),
            t2i_brief_system: Some(IDEOGRAM46_MAGIC_PROMPT_T2I_BRIEF_SYSTEM),
            system_t2i: NativeSystemPrompt::Static(IDEOGRAM46_MAGIC_PROMPT_T2I_CAPTION_SYSTEM),
            system_i2i: NativeSystemPrompt::Static(IDEOGRAM46_MAGIC_PROMPT_I2I_SYSTEM),
            user_t2i: NativeUserFormat::Template {
                template: "Aspect ratio: {aspect_ratio}\nPrompt: {draft}",
                default_aspect_ratio: Some("auto"),
            },
            user_i2i: NativeUserFormat::ReferenceAspectRatiosPrefix {
                header: "REFERENCE IMAGE ASPECT RATIOS:\n",
                item_template: "  image {n}: {ratio}",
                separator: "\n\n",
                body_template: "USER PROMPT:\n{draft}",
            },
            temperature: 0.7,
            max_tokens: 4096,
            top_p: Some(0.8),
            top_k: Some(20),
            thinking: Some(false),
            stop: &["<|im_end|>", "<|endoftext|>"],
            unwrap: NativeOutputUnwrapSpec::None,
            ..NativeRewriterSpec::DEFAULT
        }),
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
