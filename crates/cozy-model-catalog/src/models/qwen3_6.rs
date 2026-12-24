//! Built-in model specification for `_/qwen3.6`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec, RuntimeKind,
    SlotKind, SlotSpec, StagedMedia, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    LLM_PROMPTS_TYPE_JSON, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON, OPT_JSON_MAP_TYPE_JSON,
    Q4K_Q80_WEIGHTS_OUTPUTS, RETIRED_INSTRUCTIONS, TEXT_RESULT_JSON, TEXTS_RESULT_JSON,
    quantize_entrypoint,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "ask", summary = "Answer each prompt about its text, images and videos, all prompts in one pass.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct AskInput {
    #[cozy(default = "", max_length = 1048576)]
    pub prompt: String,
    #[cozy(staged_media(image), default, max_items = 16)]
    pub images: Vec<StagedMedia>,
    #[cozy(staged_media(video), default, max_items = 16)]
    pub videos: Vec<StagedMedia>,
    #[cozy(default, max_length = 64, type_json = LLM_PROMPTS_TYPE_JSON)]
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
    #[cozy(gt = 0.0, le = 30.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub fps: Option<f64>,
    #[cozy(range(2..=768), type_json = OPT_INT_TYPE_JSON)]
    pub min_frames: Option<i64>,
    #[cozy(range(2..=768), type_json = OPT_INT_TYPE_JSON)]
    pub max_frames: Option<i64>,
    #[cozy(range(32..=4096), type_json = OPT_INT_TYPE_JSON)]
    pub max_edge: Option<i64>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub video_end: Option<f64>,
    #[cozy(type_json = OPT_JSON_MAP_TYPE_JSON)]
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
    #[cozy(default, max_length = 64, type_json = LLM_PROMPTS_TYPE_JSON)]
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
    #[cozy(gt = 0.0, le = 30.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub fps: Option<f64>,
    #[cozy(range(2..=768), type_json = OPT_INT_TYPE_JSON)]
    pub min_frames: Option<i64>,
    #[cozy(range(2..=768), type_json = OPT_INT_TYPE_JSON)]
    pub max_frames: Option<i64>,
    #[cozy(range(32..=4096), type_json = OPT_INT_TYPE_JSON)]
    pub max_edge: Option<i64>,
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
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

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::VisionEncoder,
    required: true,
    default_ref: Some("qwen/qwen3.6-35b-a3b@0.1.0"),
    class: Some("VisionLM"),
    components: &["model"],
    component_use: &[("ask", &["model"])],
    phase: Some("decode"),
    min_bits: Some(4),
    encoded_leaves: Some("accept"),
    ..SlotSpec::EMPTY
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<AskInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3_6")
        .with_memoize(true, &[])
        .with_priority_class(cozy_plugin_spec::PriorityClass::Interactive)
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3_6")
        .with_memoize(true, &[])
        .with_priority_class(cozy_plugin_spec::PriorityClass::Interactive)
        .with_result_json(TEXTS_RESULT_JSON),
    quantize_entrypoint(Q4K_Q80_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3_6")
        .with_memoize(true, &["seed"])
        .with_tool("Write", "text")
        .with_result_json(TEXT_RESULT_JSON),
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
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: super::qwen3::RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::MULTIPLEXED_LLM,
};
