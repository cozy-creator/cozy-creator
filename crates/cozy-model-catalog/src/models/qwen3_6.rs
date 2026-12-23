//! Built-in model specification for `_/qwen3.6`.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec, QuantizePlanSpec, RecipeSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput, TEXTS_RESULT_JSON, TEXT_RESULT_JSON};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "ask", summary = "Answer each prompt about its text, images and videos, all prompts in one pass.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct AskInput {
    #[cozy(default = "", max_length = 1048576)]
    pub prompt: String,
    #[cozy(staged_media(image), default, max_items = 16)]
    pub images: Vec<StagedMedia>,
    #[cozy(staged_media(video), default, max_items = 16)]
    pub videos: Vec<StagedMedia>,
    #[cozy(default, max_length = 64, type_json = "{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":1048576,\"min_length\":1},\"name\":\"text\",\"type\":\"str\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"videos\",\"type\":{\"list\":{\"asset\":\"video\"}},\"wire\":\"optional\"}]}}")]
    pub prompts: Vec<Value>,
    #[cozy(default = "", max_length = 1048576)]
    pub system: String,
    #[cozy(default = false)]
    pub thinking: bool,
    #[cozy(default = 1024, range(1..=32768))]
    pub max_tokens: i64,
    #[cozy(default = 0.0, range(0.0..=2.0))]
    pub temperature: f64,
    #[cozy(default = 1.0, gt = 0.0, le = 1.0)]
    pub top_p: f64,
    #[cozy(default = 0, range(0..=9007199254740991), type_json = "\"int\"")]
    pub seed: u64,
    #[cozy(default = 0.0, range(-2.0..=2.0))]
    pub presence_penalty: f64,
    #[cozy(default, max_length = 32)]
    pub stop: Vec<String>,
    #[cozy(gt = 0.0, le = 30.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub fps: Option<f64>,
    #[cozy(range(2..=768), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub min_frames: Option<i64>,
    #[cozy(range(2..=768), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_frames: Option<i64>,
    #[cozy(range(32..=4096), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_edge: Option<i64>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub video_end: Option<f64>,
    #[cozy(type_json = "{\"union\":[{\"map\":{\"key\":\"str\",\"value\":\"any\"}},\"null\"]}")]
    pub schema: Option<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "caption", summary = "What a picture or a video shows, in this package's own question: `images` or `videos`, and nothing to ask.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct CaptionInput {
    #[cozy(default = "", max_length = 1048576)]
    pub prompt: String,
    #[cozy(staged_media(image), default, max_items = 16)]
    pub images: Vec<StagedMedia>,
    #[cozy(staged_media(video), default, max_items = 16)]
    pub videos: Vec<StagedMedia>,
    #[cozy(default, max_length = 64, type_json = "{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":1048576,\"min_length\":1},\"name\":\"text\",\"type\":\"str\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"videos\",\"type\":{\"list\":{\"asset\":\"video\"}},\"wire\":\"optional\"}]}}")]
    pub prompts: Vec<Value>,
    #[cozy(default = "", max_length = 1048576)]
    pub system: String,
    #[cozy(default = false)]
    pub thinking: bool,
    #[cozy(default = 1024, range(1..=32768))]
    pub max_tokens: i64,
    #[cozy(default = 0.0, range(0.0..=2.0))]
    pub temperature: f64,
    #[cozy(default = 1.0, gt = 0.0, le = 1.0)]
    pub top_p: f64,
    #[cozy(default = 0, range(0..=9007199254740991), type_json = "\"int\"")]
    pub seed: u64,
    #[cozy(default = 0.0, range(-2.0..=2.0))]
    pub presence_penalty: f64,
    #[cozy(default, max_length = 32)]
    pub stop: Vec<String>,
    #[cozy(gt = 0.0, le = 30.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub fps: Option<f64>,
    #[cozy(range(2..=768), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub min_frames: Option<i64>,
    #[cozy(range(2..=768), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_frames: Option<i64>,
    #[cozy(range(32..=4096), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_edge: Option<i64>,
    #[cozy(gt = 0.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub video_end: Option<f64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "write", summary = "Words on a canvas: what the prompt asks, about the pictures and videos it mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct WriteInput {
    #[cozy(staged_media(image, video), default)]
    pub prompt: PromptInput,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    #[cozy(default = "", max_length = 1048576, advanced)]
    pub system: String,
    #[cozy(default = 1024, range(1..=32768), advanced)]
    pub max_tokens: i64,
    #[cozy(default = 0.7, range(0.0..=2.0), advanced)]
    pub temperature: f64,
    #[cozy(default = 0.8, gt = 0.0, le = 1.0, advanced)]
    pub top_p: f64,
    #[cozy(default = 1.5, range(-2.0..=2.0), advanced)]
    pub presence_penalty: f64,
    #[cozy(advanced)]
    pub seed: Option<u64>,
}

const ASK_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("qwen/qwen3.6-35b-a3b@0.1.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const CAPTION_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("qwen/qwen3.6-35b-a3b@0.1.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const WRITE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::VisionEncoder,
        required: true,
        default_ref: Some("qwen/qwen3.6-35b-a3b@0.1.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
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
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<AskInput>(OutputKind::Text)
        .with_slots(ASK_SLOTS)
        .with_module("qwen3_6")
        .with_memoize(true, &[])
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(CAPTION_SLOTS)
        .with_module("qwen3_6")
        .with_memoize(true, &[])
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(WRITE_SLOTS)
        .with_module("qwen3_6")
        .with_memoize(true, &["seed"])
        .with_tool("Write", "text")
        .with_result_json(TEXT_RESULT_JSON),
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "q8_0",
        lane: "q8_0",
        module: "qwen3_6",
        export: "Q8_0",
        fingerprint: "sha256:eeee2d26a862347e194afe9590ab0096d04da5033545ab0e676ec91451aee3dc",
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[
            ("ask", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight", "model.mtp.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "q4_k",
        lane: "q4_k",
        module: "qwen3_6",
        export: "Q4_K",
        fingerprint: "sha256:83f85c044bc851f505900ef730b91067469115e0a053f4d3fa5e95d482092e9d",
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[
            ("ask", &["model"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: &["model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight", "model.model.language_model.layers.*.linear_attn.out_proj.weight", "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight", "model.model.language_model.layers.*.mlp.*_proj.weight", "model.mtp.layers.*_proj.weight"],
            exclude: &["*visual.*", "*vision_tower.*", "*vision_model.*", "*multi_modal_projector.*", "*mm_projector.*", "*embed_vision.*", "*embed_audio.*", "*mlp.gate.weight", "*shared_expert_gate.weight", "*block_sparse_moe.gate.weight"],
            encodings: &[
                ("model.model.language_model.layers.*.mlp.*", "ggml.q4_k"),
                ("model.mtp.layers.*.mlp.*", "ggml.q4_k"),
            ],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
];

/// Canonical specification for `_/qwen3.6`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen3.6",
    aliases: &[],
    release: "0.8.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Qwen3.6",
    summary: "Qwen3.6: single-turn questions about text, images and videos",
    runtime: RuntimeKind::NativeLlm,
    family: "llm",
    application: "qwen3_6:app",
    entrypoints: ENTRYPOINTS,
    slots: ASK_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_FIELDS,
};
