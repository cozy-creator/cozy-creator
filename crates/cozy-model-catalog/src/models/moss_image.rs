//! Built-in model specification for `_/moss-image`.

use cozy_plugin_spec::{
    AspectRatio, CallSpec, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind,
    PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec,
    RecipeSpec, RecommendedDefaultsSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec,
    StagedMedia, ToolRole, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    FP8_INT8_WEIGHTS_OUTPUTS, GGML_DEFAULT_EXCLUDES, IMAGE_RESULT_JSON, OPT_FLOAT_TYPE_JSON,
    OPT_INT_TYPE_JSON, RATIO_16_EXTRA_JSON, RETIRED_INSTRUCTIONS_KEEP_UNCHANGED,
    quantize_entrypoint,
};

const MOSS_PROMPT_TYPE_JSON: &str = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}";
const MOSS_REGIONS_TYPE_JSON: &str = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}";
const MOSS_CONTROL_TYPE_JSON: &str = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}";

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "control", summary = "`generate` under its first control map, the kind's adapter stacked on `model` by its caller (thedeoxen's workflows, ComfyUI's `ai-toolkit` edit format): the map at the picture's size is the one noise-free reference at t = 0, the image beside it at f = 0 (`MossImage.denoise`'s `edit_format`), and the text encoder sees it before the text in both branches; 30 Euler steps at CFG 4 against `CONTROL_NEGATIVE`, at the map's size unless the request names `aspect_ratio` or `megapixels` (their workflows' latent is the map's size). Each adapter trained alone on one map, so one map steers.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ControlInput {
    #[cozy(staged_media(image), default, type_json = MOSS_PROMPT_TYPE_JSON)]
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
    #[cozy(max_length = 64, type_json = MOSS_REGIONS_TYPE_JSON)]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = MOSS_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "edit", summary = "`generate` with pictures, Moss-Image-Edit stacked on `model` by its caller: each picture a noise-free reference at t = 0 (`MossImage.denoise`'s `references`), 30 Euler steps at CFG 4 against an empty negative that attends to them too, at the first picture's ratio (ComfyUI's Moss-Image-Edit workflows).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct EditInput {
    #[cozy(staged_media(image), default, type_json = MOSS_PROMPT_TYPE_JSON)]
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
    #[cozy(max_length = 64, type_json = MOSS_REGIONS_TYPE_JSON)]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = MOSS_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "MOSS-Image from the text (`text_to_image`); with a control map, `control` under its kind's LoRA slot (at the map's strength); else with pictures mentioned, `edit` under the `edit_lora` slot (Moss-Image-Edit).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, type_json = MOSS_PROMPT_TYPE_JSON)]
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
    #[cozy(max_length = 64, type_json = MOSS_REGIONS_TYPE_JSON)]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = MOSS_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "MOSS-Image on a canvas: `generate` from the box, steered by its first control map when it has one, else an edit of its pictures when it mentions any.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), default, type_json = MOSS_PROMPT_TYPE_JSON)]
    pub prompt: PromptInput,
    #[cozy(extra_json = RATIO_16_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    #[cozy(default, type_json = MOSS_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
    #[cozy(max_length = 64, type_json = MOSS_REGIONS_TYPE_JSON)]
    pub regions: Option<Vec<Value>>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image_to_image", summary = "The picture remade from the prompt (`remake`): 50 Euler steps at CFG 3, those above `denoise` skipped.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead.", "strength" => "Use `denoise` instead of `strength`."))]
pub struct ImageToImageInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    #[cozy(default = "")]
    pub prompt: String,
    #[cozy(default = 0.75, gt = 0.0, le = 1.0)]
    pub denoise: f64,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub megapixels: Option<f64>,
    #[cozy(omissible, ge = 1, type_json = OPT_INT_TYPE_JSON)]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "text_to_image", summary = "MOSS-Image SFT, 50 Euler steps at CFG 3, with `regions` laid out as upstream's layout JSON.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct TextToImageInput {
    #[cozy(staged_media(image), default, type_json = MOSS_PROMPT_TYPE_JSON)]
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
    #[cozy(max_length = 64, type_json = MOSS_REGIONS_TYPE_JSON)]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = MOSS_CONTROL_TYPE_JSON)]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: `remake` at the size asked, from `UPSCALE_PROMPT` (50-step schedule, CFG 3).")]
pub struct UpscaleInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    #[cozy(choices(2, 4), default = 4)]
    pub megapixels: i64,
    #[cozy(default = 0.4, gt = 0.0, le = 1.0, advanced)]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const MOSS_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("decode", &["vae"]),
    ("denoise", &["transformer"]),
    ("encode_image", &["vae"]),
];

const MODEL_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("openmoss-team/moss-image@0.1.1"),
        class: Some("MossImage"),
        components: &["transformer", "vae"],
        component_use: MOSS_COMPONENT_USE,
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
        class: Some("MossTextEncoder"),
        components: &["text_encoder"],
        component_use: &[("encode", &["text_encoder"])],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const fn moss_adapter_slot(
    name: &'static str,
    default_ref: &'static str,
    needs: &'static str,
) -> SlotSpec {
    SlotSpec {
        name,
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some(default_ref),
        class: Some("Model"),
        needs: Some(needs),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    }
}

const NEEDS_CONTROL: &str = "request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])";
const NEEDS_EDIT: &str = "!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.exists(r, r.type == \"image\")";
const NEEDS_T2I: &str = "!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.all(r, r.type != \"image\")";

const ROUTER_SLOTS: &[SlotSpec] = &[
    moss_adapter_slot("edit_lora", "chinoll/moss-image-edit@0.1.0", NEEDS_EDIT),
    moss_adapter_slot("pose", "thedeoxen/moss-image-pose-controlnet@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"pose\")"),
    moss_adapter_slot("depth", "thedeoxen/moss-image-depth-controlnet@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"depth\")"),
    moss_adapter_slot("canny", "thedeoxen/moss-image-canny-controlnet@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"canny\")"),
    moss_adapter_slot("lineart", "thedeoxen/moss-image-lineart-controlnet@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")"),
    moss_adapter_slot("sketch", "thedeoxen/moss-image-scribble-controlnet@0.1.0", "request.control.exists(c, c.strength > 0 && c.kind == \"sketch\")"),
];

const fn moss_call(function: &'static str, needs: Option<&'static str>) -> CallSpec {
    CallSpec {
        package: "moss-image",
        function,
        accelerator: Some(true),
        needs,
        gpus: &[],
        models: MODEL_SLOTS,
    }
}

const CONTROL_CALLS: &[CallSpec] = &[moss_call("edit", None), moss_call("text_to_image", None)];
const EDIT_CALLS: &[CallSpec] = &[moss_call("control", None), moss_call("text_to_image", None)];
const ROUTED_CALLS: &[CallSpec] = &[
    moss_call("control", Some(NEEDS_CONTROL)),
    moss_call("edit", Some(NEEDS_EDIT)),
    moss_call("text_to_image", Some(NEEDS_T2I)),
];
const ALL_UNCONDITIONAL_CALLS: &[CallSpec] = &[
    moss_call("control", None),
    moss_call("edit", None),
    moss_call("text_to_image", None),
];
const TEXT_TO_IMAGE_CALLS: &[CallSpec] = &[moss_call("control", None), moss_call("edit", None)];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<ControlInput>(OutputKind::Image)
        .with_slots(MODEL_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_internal(true)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(CONTROL_CALLS),
    entrypoint_spec::<EditInput>(OutputKind::Image)
        .with_slots(MODEL_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_internal(true)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(EDIT_CALLS),
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(ROUTER_SLOTS)
        .with_module("moss_image")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(ROUTED_CALLS),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(ROUTER_SLOTS)
        .with_module("moss_image")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("image")
        .with_tool("Image", "image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(ROUTED_CALLS),
    entrypoint_spec::<ImageToImageInput>(OutputKind::Image)
        .with_slots(MODEL_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(ALL_UNCONDITIONAL_CALLS),
    quantize_entrypoint(FP8_INT8_WEIGHTS_OUTPUTS),
    entrypoint_spec::<TextToImageInput>(OutputKind::Image)
        .with_slots(MODEL_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_internal(true)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(TEXT_TO_IMAGE_CALLS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(MODEL_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_role(ToolRole::Upscale)
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(ALL_UNCONDITIONAL_CALLS),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "image",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "moss-image",
                label: "MOSS-Image",
                edit_id: Some("moss-image-edit"),
                edit_label: Some("MOSS-Image (Edit)"),
                dialect: "natural",
                summary: Some("Descriptive text-to-image and layout-aware object/text placement with MOSS-Image."),
                capabilities: &["t2i", "edit", "typography"],
                styles: &["realistic", "illustration", "typography", "editorial"],
                rules: "You are an expert prompt writer for MOSS-Image.\nWrite detailed, concrete descriptive prose that explicitly names every subject and object (never use vague subjectless verbs like 'make it red' or 'change the outfit' — always name the concrete subject/element).\nWhen text or signage is requested, specify exact quoted text (using explicit line breaks when multi-line layout matters) along with clean placement, font style, and surface material cues; do NOT invent unsolicited signage, menus, slogans, or extra taglines beyond the user's exact quoted strings. Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for MOSS-Image.\nWrite a direct, concrete editing instruction explicitly naming every target subject and object (never vague subjectless verbs like 'make it red'):\n1. Refer to attached images naturally as `the image` (single image) or `image 1`, `image 2`, ... (multiple images, with `image 1` as the edited base) — NEVER emit raw Cozy `<name>` / `<edit:name>` tokens or `<image1>` / `<Picture 1>` tags. Cite EVERY attached image (NEVER drop `image 2`, `image 3`, etc.) and visually compare them FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers.\n2. State the exact change in concrete material, color, pose, and lighting terms, and explicitly state what stays preserved (subject identity, untouched background, framing, and lighting continuity unless changed).\n3. When placing a referenced subject into a new scene, preserve the subject's identity/appearance ONLY without copying the reference's original background or pose. NEVER invent, substitute, or hallucinate unrequested clothing, outfits, accessories, props, or unsolicited text labels/captions (keep clothing faithful to the reference image(s) unless changed). Put any requested rendered text in exact quotes verbatim without inventing unsolicited signage or extra taglines.\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("blurry, low quality, deformed anatomy, bad hands, extra fingers, oversaturated, plastic skin, watermark, unsolicited text, jpeg artifacts"),
                avoid: &["vague subjectless edit verbs or ambiguous pronouns", "unsolicited menus, signage, or extra taglines", "booru tag syntax"],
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

const MOSS_INCLUDE: &[&str] = &[
    "transformer.layers.*.proj.*.weight",
    "text_encoder.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "text_encoder.language_model.layers.*.linear_attn.in_proj_qkv.weight",
    "text_encoder.language_model.layers.*.linear_attn.in_proj_z.weight",
    "text_encoder.language_model.layers.*.linear_attn.out_proj.weight",
    "text_encoder.language_model.layers.*.mlp.*_proj.weight",
];

const fn moss_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encoding: &'static str,
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "MossImage",
        component_use: MOSS_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer", "text_encoder"],
            include: MOSS_INCLUDE,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings: &[("text_encoder.*", "ggml.q8_0")],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    moss_recipe("fp8", "FP8", "sha256:a27d86c60f51e73e1ee0c5a61b347e3e6666ca2f1378ccfc7114b1ff0303a9f1", "fp8.rowwise"),
    moss_recipe("int8", "INT8", "sha256:58114006a1e18a0cefb13cadd9f9dc3b73e82b054055d5b08d8e832ebdb1ea06", "int8.convrot"),
];

/// Canonical specification for `_/moss-image`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/moss-image",
    aliases: &[],
    release: "0.14.0",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "MOSS-Image",
    summary: "Cozy text-to-image with MOSS-Image (OpenMOSS): layout boxes for objects and rendered text",
    runtime: RuntimeKind::Strassen,
    family: "moss-image",
    application: "moss_image:app",
    entrypoints: ENTRYPOINTS,
    slots: MODEL_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: None,
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS_KEEP_UNCHANGED,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
