//! Built-in model specification for `_/moss-image`.

use cozy_plugin_spec::{AspectRatio, CallSpec, CanvasPolicy, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptInput, PromptProfileSetSpec, PromptingSpec, QuantizePlanSpec, RecipeSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{IMAGE_RESULT_JSON, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "control", summary = "`generate` under its first control map, the kind's adapter stacked on `model` by its caller (thedeoxen's workflows, ComfyUI's `ai-toolkit` edit format): the map at the picture's size is the one noise-free reference at t = 0, the image beside it at f = 0 (`MossImage.denoise`'s `edit_format`), and the text encoder sees it before the text in both branches; 30 Euler steps at CFG 4 against `CONTROL_NEGATIVE`, at the map's size unless the request names `aspect_ratio` or `megapixels` (their workflows' latent is the map's size). Each adapter trained alone on one map, so one map steers.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ControlInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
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
    #[cozy(max_length = 64, type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "edit", summary = "`generate` with pictures, Moss-Image-Edit stacked on `model` by its caller: each picture a noise-free reference at t = 0 (`MossImage.denoise`'s `references`), 30 Euler steps at CFG 4 against an empty negative that attends to them too, at the first picture's ratio (ComfyUI's Moss-Image-Edit workflows).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct EditInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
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
    #[cozy(max_length = 64, type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "MOSS-Image from the text (`text_to_image`); with a control map, `control` under its kind's LoRA slot (at the map's strength); else with pictures mentioned, `edit` under the `edit_lora` slot (Moss-Image-Edit).", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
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
    #[cozy(max_length = 64, type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image", summary = "MOSS-Image on a canvas: `generate` from the box, steered by its first control map when it has one, else an edit of its pictures when it mentions any.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
    #[cozy(extra_json = "{\"ratios\":{\"max\":16,\"min\":0.0625}}")]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices(1, 2, 4), default = 4)]
    pub megapixels: i64,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
    #[cozy(max_length = 64, type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "image_to_image", summary = "The picture remade from the prompt (`remake`): 50 Euler steps at CFG 3, those above `strength` skipped.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct ImageToImageInput {
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: StagedMedia,
    #[cozy(default = "")]
    pub prompt: String,
    #[cozy(default = 0.75, gt = 0.0, le = 1.0, alias = "denoise")]
    pub strength: f64,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub megapixels: Option<f64>,
    #[cozy(omissible, ge = 1, alias = "num_inference_steps", type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub steps: Option<i64>,
    #[cozy(omissible, ge = 0.0, alias = "guidance_scale", type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub guidance: Option<f64>,
    #[cozy(omissible)]
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "text_to_image", summary = "MOSS-Image SFT, 50 Euler steps at CFG 3, with `regions` laid out as upstream's layout JSON.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct TextToImageInput {
    #[cozy(staged_media(image), default, type_json = "{\"prompt\":{\"kinds\":[\"image\"],\"labels\":[{\"as\":\"{name}\",\"normalize_dots\":true,\"when\":\"size(references) == 1\"},{\"as\":\"image {n}\"}],\"promote_edit_to_front\":true}}")]
    pub prompt: PromptInput,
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
    #[cozy(max_length = 64, type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":4,\"min_length\":4},\"name\":\"box\",\"type\":{\"list\":\"float\"}},{\"constraints\":{\"min_length\":1},\"name\":\"prompt\",\"type\":\"str\"},{\"constraints\":{\"min_length\":1},\"default\":null,\"name\":\"text\",\"type\":{\"union\":[\"null\",\"str\"]},\"wire\":\"optional\"}]}}]}")]
    pub regions: Option<Vec<Value>>,
    #[cozy(default, type_json = "{\"list\":{\"fields\":[{\"asset_bound\":{\"prepare\":{\"max_pixels\":16777216,\"profile\":\"image-fit/1\"}},\"name\":\"image\",\"type\":{\"asset\":\"image\"}},{\"name\":\"kind\",\"type\":{\"literal\":[\"canny\",\"depth\",\"lineart\",\"pose\",\"sketch\"]}},{\"constraints\":{\"ge\":0,\"le\":2},\"default\":1,\"name\":\"strength\",\"type\":\"float\",\"wire\":\"optional\"}]}}")]
    pub control: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "upscale", summary = "The picture larger: `remake` at the size asked, from `UPSCALE_PROMPT` (50-step schedule, CFG 3).")]
pub struct UpscaleInput {
    #[cozy(staged_media(image), alias = "init_image")]
    pub image: StagedMedia,
    #[cozy(choices(2, 4), default = 4)]
    pub megapixels: i64,
    #[cozy(default = 0.4, gt = 0.0, le = 1.0, advanced, alias = "strength")]
    pub denoise: f64,
    pub seed: Option<u64>,
}

const CONTROL_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("openmoss-team/moss-image@0.1.1"),
        class: Some("MossImage"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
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
        default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
        class: Some("MossTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const EDIT_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("openmoss-team/moss-image@0.1.1"),
        class: Some("MossImage"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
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
        default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
        class: Some("MossTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "edit_lora",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("chinoll/moss-image-edit@0.1.0"),
        class: Some("Model"),
        needs: Some("!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.exists(r, r.type == \"image\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "pose",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-pose-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"pose\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "depth",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-depth-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"depth\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "canny",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-canny-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"canny\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "lineart",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-lineart-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "sketch",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-scribble-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"sketch\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "edit_lora",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("chinoll/moss-image-edit@0.1.0"),
        class: Some("Model"),
        needs: Some("!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.exists(r, r.type == \"image\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "pose",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-pose-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"pose\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "depth",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-depth-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"depth\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "canny",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-canny-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"canny\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "lineart",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-lineart-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"lineart\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "sketch",
        kind: SlotKind::Weights,
        required: true,
        default_ref: Some("thedeoxen/moss-image-scribble-controlnet@0.1.0"),
        class: Some("Model"),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind == \"sketch\")"),
        weights: true,
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const IMAGE_TO_IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("openmoss-team/moss-image@0.1.1"),
        class: Some("MossImage"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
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
        default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
        class: Some("MossTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const TEXT_TO_IMAGE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("openmoss-team/moss-image@0.1.1"),
        class: Some("MossImage"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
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
        default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
        class: Some("MossTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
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
        default_ref: Some("openmoss-team/moss-image@0.1.1"),
        class: Some("MossImage"),
        components: &["transformer", "vae"],
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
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
        default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
        class: Some("MossTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const CONTROL_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "edit",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "text_to_image",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const EDIT_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "control",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "text_to_image",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const GENERATE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "control",
        accelerator: Some(true),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "edit",
        accelerator: Some(true),
        needs: Some("!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.exists(r, r.type == \"image\")"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "text_to_image",
        accelerator: Some(true),
        needs: Some("!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.all(r, r.type != \"image\")"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const IMAGE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "control",
        accelerator: Some(true),
        needs: Some("request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "edit",
        accelerator: Some(true),
        needs: Some("!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.exists(r, r.type == \"image\")"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "text_to_image",
        accelerator: Some(true),
        needs: Some("!(request.control.exists(c, c.strength > 0 && c.kind in [\"pose\", \"depth\", \"canny\", \"lineart\", \"sketch\"])) && request.prompt.references.all(r, r.type != \"image\")"),
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const IMAGE_TO_IMAGE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "control",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "edit",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "text_to_image",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const TEXT_TO_IMAGE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "control",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "edit",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
];

const UPSCALE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "moss-image",
        function: "control",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "edit",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
    },
    CallSpec {
        package: "moss-image",
        function: "text_to_image",
        accelerator: Some(true),
        needs: None,
        gpus: &[],
        models: &[
            SlotSpec {
                name: "model",
                kind: SlotKind::Checkpoint,
                required: true,
                default_ref: Some("openmoss-team/moss-image@0.1.1"),
                class: Some("MossImage"),
                components: &["transformer", "vae"],
                component_use: &[
                    ("decode", &["vae"]),
                    ("denoise", &["transformer"]),
                    ("encode_image", &["vae"]),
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
                default_ref: Some("pottokao/moss-image-text-encoder-heretic@0.2.0"),
                class: Some("MossTextEncoder"),
                components: &["text_encoder"],
                component_use: &[
                    ("encode", &["text_encoder"]),
                ],
                loras: Some(&[]),
                encoded_leaves: Some("accept"),
                ..SlotSpec::EMPTY
            },
        ],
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
    entrypoint_spec::<ControlInput>(OutputKind::Image)
        .with_slots(CONTROL_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_internal(true)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(CONTROL_CALLS),
    entrypoint_spec::<EditInput>(OutputKind::Image)
        .with_slots(EDIT_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_internal(true)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(EDIT_CALLS),
    entrypoint_spec::<GenerateInput>(OutputKind::Image)
        .with_slots(GENERATE_SLOTS)
        .with_module("moss_image")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(GENERATE_CALLS),
    entrypoint_spec::<ImageInput>(OutputKind::Image)
        .with_slots(IMAGE_SLOTS)
        .with_module("moss_image")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_prompting("image")
        .with_tool("Image", "image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(IMAGE_CALLS),
    entrypoint_spec::<ImageToImageInput>(OutputKind::Image)
        .with_slots(IMAGE_TO_IMAGE_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(IMAGE_TO_IMAGE_CALLS),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<TextToImageInput>(OutputKind::Image)
        .with_slots(TEXT_TO_IMAGE_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_internal(true)
        .with_prompting("image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(TEXT_TO_IMAGE_CALLS),
    entrypoint_spec::<UpscaleInput>(OutputKind::Image)
        .with_slots(UPSCALE_SLOTS)
        .with_module("moss_image")
        .with_memoize(true, &["seed"])
        .with_prompting("image")
        .with_tool("Upscale", "image")
        .with_result_json(IMAGE_RESULT_JSON)
        .with_calls(UPSCALE_CALLS),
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

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "moss_image.quantize",
        export: "FP8",
        fingerprint: "sha256:a27d86c60f51e73e1ee0c5a61b347e3e6666ca2f1378ccfc7114b1ff0303a9f1",
        calibrate: None,
        model_class: "MossImage",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["transformer", "text_encoder"],
            include: &["transformer.layers.*.proj.*.weight", "text_encoder.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_qkv.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_z.weight", "text_encoder.language_model.layers.*.linear_attn.out_proj.weight", "text_encoder.language_model.layers.*.mlp.*_proj.weight"],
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
        module: "moss_image.quantize",
        export: "INT8",
        fingerprint: "sha256:58114006a1e18a0cefb13cadd9f9dc3b73e82b054055d5b08d8e832ebdb1ea06",
        calibrate: None,
        model_class: "MossImage",
        component_use: &[
            ("decode", &["vae"]),
            ("denoise", &["transformer"]),
            ("encode_image", &["vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["transformer", "text_encoder"],
            include: &["transformer.layers.*.proj.*.weight", "text_encoder.language_model.layers.*.self_attn.[qkvo]_proj.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_qkv.weight", "text_encoder.language_model.layers.*.linear_attn.in_proj_z.weight", "text_encoder.language_model.layers.*.linear_attn.out_proj.weight", "text_encoder.language_model.layers.*.mlp.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("text_encoder.*", "ggml.q8_0"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
    RetiredFieldSpec { name: "keep_unchanged", reason: "The `keep_unchanged` option is retired; use `<edit:name>` in your prompt to edit an image in place, or `<name>` to use it as a reference." },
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
    slots: CONTROL_SLOTS,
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
