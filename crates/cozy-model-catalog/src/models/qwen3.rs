//! Built-in model specification for `_/qwen3`.

#[path = "../../../../recipes/quantization/qwen3.rs"]
mod conversion;

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, entrypoint_spec};
use serde_json::Value;

use crate::shared::{TEXTS_RESULT_JSON, TEXT_RESULT_JSON};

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
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"))]
    pub reasoning_effort: Option<String>,
    #[cozy(default = 1024, range(1..=32768))]
    pub max_tokens: i64,
    #[cozy(range(0.0..=2.0), type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    #[cozy(default = 20, ge = 0)]
    pub top_k: i64,
    pub seed: Option<u64>,
    #[cozy(default = 1.5, range(-2.0..=2.0))]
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
#[cozy(entrypoint = "caption", summary = "A detailed, literal description of the pictures and videos the box mentions: this package's question, then the box's own words. Its box and sampling are Write's.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct CaptionInput {
    #[cozy(staged_media(image, video), default)]
    pub prompt: PromptInput,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), advanced)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, advanced)]
    pub system: String,
    #[cozy(default = 1024, range(1..=32768), advanced)]
    pub max_tokens: i64,
    #[cozy(range(0.0..=2.0), advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    #[cozy(default = 20, ge = 0, advanced)]
    pub top_k: i64,
    #[cozy(default = 1.5, range(-2.0..=2.0), advanced)]
    pub presence_penalty: f64,
    #[cozy(advanced)]
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "write", summary = "Words on a canvas: what the prompt asks, about the pictures and videos it mentions.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct WriteInput {
    #[cozy(staged_media(image, video), default)]
    pub prompt: PromptInput,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), advanced)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, advanced)]
    pub system: String,
    #[cozy(default = 1024, range(1..=32768), advanced)]
    pub max_tokens: i64,
    #[cozy(range(0.0..=2.0), advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    #[cozy(default = 20, ge = 0, advanced)]
    pub top_k: i64,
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
        default_ref: Some("llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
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
        default_ref: Some("llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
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
        default_ref: Some("llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0"),
        class: Some("VisionLM"),
        components: &["model"],
        component_use: &[
            ("ask", &["model"]),
        ],
        loras: Some(&[]),
        phase: Some("decode"),
        min_bits: Some(4),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<AskInput>(OutputKind::Text)
        .with_slots(ASK_SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(CAPTION_SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_tool("Caption", "caption")
        .with_result_json(TEXT_RESULT_JSON),
    conversion::QUANTIZE,
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(WRITE_SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_tool("Write", "text")
        .with_result_json(TEXT_RESULT_JSON),
];

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
];

/// Canonical specification for `_/qwen3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen3",
    aliases: &[],
    release: "0.3.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Qwen3",
    summary: "Qwen3: single-turn questions about text, images and videos, on any Qwen3.5, 3.6 or 3.8 checkpoint",
    runtime: RuntimeKind::NativeLlm,
    family: "llm",
    application: "qwen3:app",
    entrypoints: ENTRYPOINTS,
    slots: ASK_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    recipes: conversion::RECIPES,
    retired_fields: RETIRED_FIELDS,
};
