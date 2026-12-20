//! Built-in model specification for `_/hidream-o1`.

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "HiDream-O1-Image: 50 UniPC steps with CFG 5.0 over the first 40. The model HiDream recommends for editing.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default = "", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 10, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"default\":\"\",\"name\":\"name\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":null,\"name\":\"box\",\"type\":{\"union\":[\"null\",{\"list\":\"float\"}]},\"wire\":\"optional\"}]}}")]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    #[cozy(default = true)]
    pub guidance_interval: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "HiDream-O1-Image-Dev: 28 distilled steps, no CFG. A one-picture edit samples flow-match Euler.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default = "", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(default, max_length = 10, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"default\":\"\",\"name\":\"name\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":null,\"name\":\"box\",\"type\":{\"union\":[\"null\",{\"list\":\"float\"}]},\"wire\":\"optional\"}]}}")]
    pub pictures: Vec<Value>,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("hidream-ai/hidream-o1@0.1.0"),
        class: Some("HiDreamO1"),
        components: &["model"],
        component_use: &[
            ("generate", &["model"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("hidream-ai/hidream-o1-dev@0.1.0"),
        class: Some("HiDreamO1"),
        components: &["model"],
        component_use: &[
            ("generate", &["model"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "bf16",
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
        .with_module("hidream_o1")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("HiDream-O1", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("hidream_o1")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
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
                summary: Some("High-detail text-to-image and reference editing with HiDream-O1-Image (Full CFG and Dev)."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "illustration", "cinematic", "typography"],
                rules: "You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.\nWhen reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.\nNever add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):\n1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).\n2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.\n3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece').\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("blurry, low quality, deformed, distorted anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, jpeg artifacts"),
                avoid: &["fragmented tag soup when natural prose is expected", "ambiguous spatial relationships between multiple subjects", "unrequested text overlays"],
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
                    cfg: Some(5.0),
                    steps: Some(28),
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
        name: "bf16",
        lane: "bf16",
        module: "hidream_o1.quantize",
        export: "BF16",
        fingerprint: "sha256:41f57e63a8b54cb37918725a0a6427012c71a0e9a19c5605f3aa15f802685383",
        calibrate: None,
        model_class: "HiDreamO1",
        component_use: &[
            ("generate", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "bf16",
            components: &[],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "hidream_o1.quantize",
        export: "INT8",
        fingerprint: "sha256:9c204628d1bf41068259029c4625e52f0019b7d70a604541a970360a0d55e142",
        calibrate: None,
        model_class: "HiDreamO1",
        component_use: &[
            ("generate", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["model"],
            include: &["model.model.language_model.layers.*.self_attn.[qk]_proj.weight", "model.model.language_model.layers.*.mlp.gate_proj.weight", "model.model.language_model.layers.*.mlp.up_proj.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
];

/// Canonical specification for `_/hidream-o1`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/hidream-o1",
    aliases: &["_/hidream_o1"],
    release: "0.4.0",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "HiDream-O1",
    summary: "Cozy text-to-image and reference editing with HiDream-O1-Image, full and Dev",
    runtime: RuntimeKind::Strassen,
    family: "hidream-o1",
    application: "hidream_o1:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: None,
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
