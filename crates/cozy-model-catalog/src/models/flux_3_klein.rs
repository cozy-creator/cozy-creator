//! Built-in model specification for `_/flux.3-klein`.

use std::collections::BTreeMap;

use cozy_plugin_spec::{AspectRatio, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, NativeRewriterSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Klein Base, 50 steps with CFG 4: text to image, or an edit of up to ten ordered pictures.")]
pub struct GenerateInput {
    #[cozy(staged_media(image), max_items = 10, default, alias = "instructions", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<ref_image_{i}>\",\"when\":\"size(request.boxes) > 0 || (request.regions != null && size(request.regions) > 0)\"},{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(default)]
    pub boxes: BTreeMap<String, Vec<f64>>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default = true)]
    pub prompt_drafting: bool,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate_turbo", summary = "The distilled Klein, 16 steps, no guidance: text to image, or an edit of up to ten ordered pictures.")]
pub struct GenerateTurboInput {
    #[cozy(staged_media(image), max_items = 10, default, alias = "instructions", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<ref_image_{i}>\",\"when\":\"size(request.boxes) > 0 || (request.regions != null && size(request.regions) > 0)\"},{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    pub seed: Option<u64>,
    #[cozy(default)]
    pub boxes: BTreeMap<String, Vec<f64>>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default = true)]
    pub prompt_drafting: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "FLUX.3 Klein on a canvas, upsampled: the distilled model, or Base, which loads only when asked for.")]
pub struct ImageInput {
    #[cozy(staged_media(image), max_items = 10, default, alias = "prompt", type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"<ref_image_{i}>\",\"when\":\"size(request.boxes) > 0 || (request.regions != null && size(request.regions) > 0)\"},{\"as\":\"image {n}\"}],\"max\":10,\"promote_edit_to_front\":true}}")]
    pub instructions: PromptInput,
    #[cozy(default = true)]
    pub turbo: bool,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub seed: Option<u64>,
    #[cozy(default)]
    pub boxes: BTreeMap<String, Vec<f64>>,
    #[cozy(type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default = true, advanced, hidden)]
    pub prompt_drafting: bool,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: Klein edits it at the size asked, the picture Lanczos-upscaled to the canvas both as the reference and, below `denoise`, as the start.")]
pub struct UpscaleInput {
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: StagedMedia,
    #[cozy(choices(2, 4), default = 4)]
    pub megapixels: i64,
    #[cozy(default = 0.35, gt = 0.0, le = 1.0, advanced, alias = "strength")]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-3-klein-base@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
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
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        class: Some("Upsampler"),
        components: &["model"],
        component_use: &[
            ("upsample", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_TURBO_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("black-forest-labs/flux-3-klein@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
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
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        class: Some("Upsampler"),
        components: &["model"],
        component_use: &[
            ("upsample", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "full",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-base@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        needs: Some("!request.turbo"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        needs: Some("request.turbo"),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "expander",
        kind: SlotKind::Upsampler,
        required: false,
        default_ref: Some("black-forest-labs/flux-3-klein-upsampler@0.2.0"),
        class: Some("Upsampler"),
        components: &["model"],
        component_use: &[
            ("upsample", &["model"]),
        ],
        loras: Some(&[]),
        needs: Some("false"),
        phase: Some("decode"),
        min_bits: Some(4),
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
        class: Some("Klein"),
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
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
        default_ref: Some("black-forest-labs/flux-3-klein@0.1.0"),
        class: Some("Klein"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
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
        default_ref: Some("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0"),
        class: Some("KleinTextEncoder"),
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
        output_id: "bf16",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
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
        output_id: "nvfp4",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "q4_k",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "q8_0",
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
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<GenerateTurboInput>(OutputKind::Image)
        .with_slots(GENERATE_TURBO_SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("FLUX.3 Klein", "image")
        .with_result_json(IMAGE_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_export("quantize_calibrated")
        .with_memoize(false, &[])
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("flux_3_klein")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_result_json(IMAGE_RESULT_JSON),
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
                summary: Some("Next-generation FLUX.3 Klein text-to-image, reference editing, and regional layout control (distilled and base)."),
                capabilities: &["t2i", "edit", "ref", "typography"],
                styles: &["realistic", "cinematic", "illustration", "typography"],
                rules: "You are an expert visual prompt writer for modern diffusion and flow-matching image models (FLUX.2, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite crisp, vivid, natural-language visual prose covering subject identity, pose and expression, clothing and surface textures, setting and spatial composition, lighting direction and atmosphere, and photographic or artistic style.\nWhen reference images are attached, cite EVERY attached image naturally as `image 1`, `image 2`, ... (NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt, and NEVER invent unrequested clothing, outfits, props, or unsolicited text labels/captions.\nNever add empty buzzword filler ('8k', 'masterpiece', 'trending on artstation'). Output only the prompt text.",
                edit_rules: Some("You are an image-editing prompt writer for modern flow-matching and diffusion image models (FLUX.2, FLUX.2-Klein, FLUX.3-Klein, Krea-2, HiDream-O1, HunyuanImage).\nWrite a crisp, direct, concise single-paragraph editing instruction (typically 1-3 tight sentences — never bloated prose or a multi-paragraph scene essay):\n1. Cite EVERY attached image naturally as `image 1`, `image 2`, ... (with `image 1` as the edited target; NEVER emit `<image1>`, `<Picture 1>`, or raw Cozy `<name>` / `<edit:name>` tokens, and NEVER drop `image 2`, `image 3`, etc.). Visually compare attached images FIRST: if multiple images show the SAME person, character, or object, refer to ALL of them together as ONE single subject (e.g., `the woman shown across images 1, 2, and 3`) rather than splitting into multiple people or fabricating attribute transfers. Lead directly with the requested edit in concrete visual terms (target element, new material/color/action, lighting integration) and briefly state what remains unchanged (subject identity, pose, framing, untouched background and lighting).\n2. When placing a referenced subject into a new scene, action, or setting, preserve the subject's identity/appearance ONLY — NEVER transcribe or carry over the reference image's original background, room, props, or pose into the rewritten prompt.\n3. For text edits, quote the new text verbatim without echoing the replaced old wording as present in the image. Focus strictly on the requested edit and what to preserve — NEVER invent extraneous scene clutter, unrequested clothing/outfits, accessories, unrequested props, unsolicited signage, unsolicited text labels/captions, or empty buzzwords ('8k', 'masterpiece').\n4. Medium / style conversion & pose-only references: when the draft asks to change the visual medium (e.g., \"make it realistic\", \"real photo\", \"live action\", or the reverse), describe the finished result explicitly in the requested medium (for photorealism: a candid real-world camera photograph with natural skin texture, authentic fabrics, and physical lighting — explicitly NOT anime, an illustration, a 3D render, or CGI), list what stays (subject identity, pose, expression, clothing, framing, setting), and NEVER carry over or lock the source image’s original medium. When a picture is used solely as a pose or composition guide, explicitly state that `image N` is used ONLY as a pose/composition guide and forbid copying its drawing/rendering style, clothing, background, or face. Output only the prompt text."),
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: true,
                default_negative_prompt: Some("blurry, low quality, deformed anatomy, bad hands, extra fingers, plastic skin, watermark, unsolicited text, jpeg artifacts"),
                avoid: &["danbooru tag lists or weighted parentheses syntax", "empty quality filler words", "unrequested text or logos in the background"],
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
                    cfg: Some(4.0),
                    steps: Some(28),
                    megapixels: Some(4.0),
                    aspect_ratios: &["1:1", "3:2", "2:3", "3:4", "4:3", "16:9", "9:16"],
                }),
            },
        ],
    },
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "drafter_head",
        lane: "bf16",
        module: "flux_3_klein.quantize",
        export: "DRAFTER_HEAD",
        fingerprint: "sha256:28fb46a3a6f7dca8ae41fba435bb61e652d7603d10f95ffd9bf8401d7a0b3c8a",
        calibrate: None,
        model_class: "Drafter",
        component_use: &[
            ("drafting", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "selection",
            encoding: "",
            components: &[],
            include: &["model.mtp.*"],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: None,
        },
    },
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "flux_3_klein.quantize",
        export: "FP8",
        fingerprint: "sha256:7df4c3228ddbd70340b44c083587d35de0354c6376959a9fbec0913868e8563c",
        calibrate: None,
        model_class: "Klein",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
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
        module: "flux_3_klein.quantize",
        export: "INT8",
        fingerprint: "sha256:e84a3c1cc5d990e969285fc43490e6217bb18b43a07cd712bca190586463c405",
        calibrate: None,
        model_class: "Klein",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "nvfp4",
        lane: "nvfp4",
        module: "flux_3_klein.quantize",
        export: "NVFP4",
        fingerprint: "sha256:b801c7bfe72c1e14e5411197fe5e1d07b3c28b00b038cd3cb027c99251f0c044",
        calibrate: None,
        model_class: "Klein",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "svdq_nvfp4",
        lane: "svdq-nvfp4",
        module: "flux_3_klein.quantize",
        export: "SVDQ_NVFP4",
        fingerprint: "",
        calibrate: Some("flux_3_klein.quantize:calibrate"),
        model_class: "Klein",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "svdq.nvfp4"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "upsampler_q8_0",
        lane: "q8_0",
        module: "flux_3_klein.quantize",
        export: "UPSAMPLER_Q8_0",
        fingerprint: "sha256:5017481ed5377e422f6cc956f342954154f712228853213505377e10f0bdefbb",
        calibrate: None,
        model_class: "Upsampler",
        component_use: &[
            ("upsample", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.mlp.*_proj.weight", "model.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "model.model.language_model.layers.*.linear_attn.in_proj_z.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "upsampler_q4_k",
        lane: "q4_k",
        module: "flux_3_klein.quantize",
        export: "UPSAMPLER_Q4_K",
        fingerprint: "sha256:ea542c0d760f1eeac8e7f15e35fc4daec5fc03e712b5ba093d6158c8fcfc1e48",
        calibrate: None,
        model_class: "Upsampler",
        component_use: &[
            ("upsample", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.mlp.*_proj.weight", "model.model.language_model.layers.*.linear_attn.in_proj_qkv.weight", "model.model.language_model.layers.*.linear_attn.in_proj_z.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.lm_head.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("model.model.language_model.layers.*.mlp.*", "ggml.q4_k"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "flux_3_klein.quantize",
        export: "W4A8",
        fingerprint: "sha256:bf94b2a75917ecb8f4c71458749e6cdafe8dccca34ec8b9ddc010dd63f7fc7d6",
        calibrate: None,
        model_class: "Klein",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode", &["text_encoder"]),
            ("encode_references", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.*blocks.*.attn.to_[qkv].weight", "transformer.*blocks.*.attn.to_out.0.weight", "transformer.*blocks.*.ff.linear_*.weight", "transformer.*_stream_modulations.*.linear.weight", "transformer.context_embedder.weight", "transformer.norm_out.linear.weight", "text_encoder.model.language_model.layers.[0-9].*_proj.weight", "text_encoder.model.language_model.layers.[12][0-9].*_proj.weight", "text_encoder.model.language_model.layers.3[01].*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
                ("transformer.*blocks.*", "w4a8.convrot"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
];

/// Canonical specification for `_/flux.3-klein`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/flux.3-klein",
    aliases: &["_/flux-3-klein", "_/flux3-klein"],
    release: "0.13.2",
    revision: 2,
    updated_at: "2026-12-18T11:00:00Z",
    title: "FLUX.3 Klein",
    summary: "Cozy text-to-image and reference editing with FLUX.3 Klein, distilled and base",
    runtime: RuntimeKind::Strassen,
    family: "flux3-klein",
    application: "flux_3_klein:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: Some(CanvasPolicy { grid: 16, min_side: 64, max_side: 4096, max_mp: 4.0, default_mp: 4.0 }),
    prompting: PromptingSpec {
        dialect: "natural",
        edit_first: true,
        native_rewriter: Some(NativeRewriterSpec { model_ref: "black-forest-labs/flux-3-klein-upsampler@0.2.0", temperature: 0.44999998807907104, max_tokens: 768, top_p: Some(0.8999999761581421), top_k: Some(40), thinking: Some(false) }),
        supports_negative: true,
    },
    prompting_profiles: PROMPTING_PROFILES,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
