//! Built-in model specification for `_/qwen3.5`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec,
    QuantizePlanSpec, RecipeSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    GGML_DEFAULT_EXCLUDES, LLM_MESSAGES_TYPE_JSON, LLM_PROMPTS_TYPE_JSON,
    LLM_WRITE_MESSAGES_TYPE_JSON, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON, OPT_JSON_MAP_TYPE_JSON,
    Q4K_Q80_WEIGHTS_OUTPUTS, RETIRED_INSTRUCTIONS, TEXT_RESULT_JSON, TEXTS_RESULT_JSON,
    quantize_entrypoint,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "ask", summary = "Answer a prompt, a batch of prompts, or the next turn of a conversation, about text, images and videos.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct AskInput {
    #[cozy(default = "", max_length = 1048576)]
    pub prompt: String,
    #[cozy(staged_media(image), default, max_items = 16)]
    pub images: Vec<StagedMedia>,
    #[cozy(staged_media(video), default, max_items = 16)]
    pub videos: Vec<StagedMedia>,
    #[cozy(default, max_length = 64, type_json = LLM_PROMPTS_TYPE_JSON)]
    pub prompts: Vec<Value>,
    /// The whole conversation so far, oldest first, ending with a `user` turn, or with a `tool` turn for each function the turn
    /// before called. Send it again with each new turn.
    /// An `assistant` turn's `thinking` is what it thought before `text`; each model keeps or drops it as its own template does.
    /// Its `calls` are those in the result's `items`; a `tool` turn's `text` is what the one whose id is `call` returned.
    #[cozy(default, max_length = 4096, type_json = LLM_MESSAGES_TYPE_JSON)]
    pub messages: Vec<Value>,
    #[cozy(default = "", max_length = 1048576)]
    pub system: String,
    #[cozy(default = false)]
    pub thinking: bool,
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"))]
    pub reasoning_effort: Option<String>,
    #[cozy(range(1..=32768), type_json = OPT_INT_TYPE_JSON)]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), type_json = OPT_FLOAT_TYPE_JSON)]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub top_p: Option<f64>,
    #[cozy(ge = 0, type_json = OPT_INT_TYPE_JSON)]
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
    #[cozy(range(-2.0..=2.0), type_json = OPT_FLOAT_TYPE_JSON)]
    pub presence_penalty: Option<f64>,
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
    /// Functions the model may call, and whether it may: `{"functions": [{"name", "description", "parameters", "strict"}], "choice":
    /// "auto" | "none" | "required" | "closed" (it reads of them and can call none), "allowed": [names], "parallel": true}`. The result's `items` hold its `calls`; nothing runs them here.
    #[cozy(type_json = OPT_JSON_MAP_TYPE_JSON)]
    pub tools: Option<Value>,
    #[cozy(advanced)]
    pub draft_policy: Option<String>,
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
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"))]
    pub reasoning_effort: Option<String>,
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
    #[cozy(advanced)]
    pub draft_policy: Option<String>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "write", summary = "A chat on a canvas: the answer to what the prompt says, about the pictures and videos it mentions, after what was said before.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct WriteInput {
    #[cozy(staged_media(image, video), default)]
    pub prompt: PromptInput,
    /// What was said before `prompt`, oldest first: each earlier question as its prompt was, and its answer. Send it again with each new one.
    /// `calls` and `tool` turns are as in `ask`; where one is the last, `prompt` may say nothing.
    #[cozy(default, max_length = 4096, hidden, type_json = LLM_WRITE_MESSAGES_TYPE_JSON)]
    pub messages: Vec<Value>,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), advanced)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, advanced)]
    pub system: String,
    #[cozy(range(1..=32768), advanced, type_json = OPT_INT_TYPE_JSON)]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), advanced, type_json = OPT_FLOAT_TYPE_JSON)]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, advanced, type_json = OPT_FLOAT_TYPE_JSON)]
    pub top_p: Option<f64>,
    #[cozy(range(-2.0..=2.0), advanced, type_json = OPT_FLOAT_TYPE_JSON)]
    pub presence_penalty: Option<f64>,
    #[cozy(advanced)]
    pub seed: Option<u64>,
    #[cozy(hidden, type_json = OPT_JSON_MAP_TYPE_JSON)]
    pub schema: Option<Value>,
    /// Functions the model may call, and whether it may: `{"functions": [{"name", "description", "parameters", "strict"}], "choice":
    /// "auto" | "none" | "required" | "closed" (it reads of them and can call none), "allowed": [names], "parallel": true}`. The result's `items` hold its `calls`; nothing runs them here.
    #[cozy(hidden, type_json = OPT_JSON_MAP_TYPE_JSON)]
    pub tools: Option<Value>,
    #[cozy(hidden)]
    pub draft_policy: Option<String>,
}

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::VisionEncoder,
    required: true,
    default_ref: Some("qwen/qwen3.5-9b@0.2.2"),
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
        .with_module("qwen3_5")
        .with_memoize(true, &["seed"])
        .with_priority_class(cozy_plugin_spec::PriorityClass::Interactive)
        .with_ephemeral_outputs(true)
        .with_ephemeral(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3_5")
        .with_memoize(true, &[])
        .with_priority_class(cozy_plugin_spec::PriorityClass::Interactive)
        .with_ephemeral_outputs(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    quantize_entrypoint(Q4K_Q80_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3_5")
        .with_memoize(true, &["seed"])
        .with_no_enhance(true)
        .with_tool("Chat", "chat")
        .with_result_json(TEXT_RESULT_JSON),
];

const INCLUDE: &[&str] = &[
    "model.model.language_model.layers.*.linear_attn.in_proj_[qz]*.weight",
    "model.model.language_model.layers.*.linear_attn.out_proj.weight",
    "model.model.language_model.layers.*.self_attn.[qkvo]_proj.weight",
    "model.model.language_model.layers.*.mlp.*_proj.weight",
];

const fn qwen35_recipe(
    name: &'static str,
    export: &'static str,
    fingerprint: &'static str,
    encodings: &'static [(&'static str, &'static str)],
) -> RecipeSpec {
    RecipeSpec {
        name,
        lane: name,
        export,
        fingerprint,
        calibrate: None,
        model_class: "VisionLM",
        component_use: &[("ask", &["model"])],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "ggml.q8_0",
            components: &["model"],
            include: INCLUDE,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    qwen35_recipe("q8_0", "Q8_0", "sha256:3a9434f0ef680e7c4b3ff5774d885292137bc1b9ad7aaf126e22227147ff05d9", &[]),
    qwen35_recipe("q4_k", "Q4_K", "sha256:a5716e2d88870c425238cd2b42245976924049757f7f0106b7d9a9128a8c4700", &[("model.model.language_model.layers.*.mlp.*", "ggml.q4_k")]),
];

/// Canonical specification for `_/qwen3.5`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen3.5",
    aliases: &[],
    release: "0.9.0",
    revision: 2,
    updated_at: "2026-12-18T00:00:00Z",
    title: "Qwen3.5",
    summary: "Qwen3.5: questions and conversations about text, images and videos",
    runtime: RuntimeKind::NativeLlm,
    family: "llm",
    application: "qwen3_5:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::MULTIPLEXED_LLM,
};
