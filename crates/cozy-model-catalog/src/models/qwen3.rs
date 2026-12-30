//! Built-in model specification for `_/qwen3`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec,
    QuantizePlanSpec, RecipeSpec, RuntimeKind, SlotKind, SlotSpec, WorkflowSpec, entrypoint_spec,
};
use serde_json::Value;

pub use super::qwen3_5::{AskInput, AskInputFields};
use crate::shared::{
    LANGUAGE_MODELS, LLM_WRITE_MESSAGES_TYPE_JSON, OPT_FLOAT_TYPE_JSON, OPT_INT_TYPE_JSON,
    OPT_JSON_MAP_TYPE_JSON, Q4K_Q80_WEIGHTS_OUTPUTS, RETIRED_INSTRUCTIONS, TEXT_RESULT_JSON,
    TEXTS_RESULT_JSON, quantize_entrypoint,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "caption", summary = "A detailed, literal description of the pictures and videos the box mentions: this package's question, then the box's own words. Its box and sampling are Write's.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct CaptionInput {
    #[cozy(staged_media(image, video), default)]
    pub prompt: PromptInput,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), hidden)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, prose, advanced, extra_json = "{\"label\":\"Instructions\"}")]
    pub system: String,
    #[cozy(range(1..=32768), hidden, type_json = OPT_INT_TYPE_JSON)]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), hidden, type_json = OPT_FLOAT_TYPE_JSON)]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, hidden, type_json = OPT_FLOAT_TYPE_JSON)]
    pub top_p: Option<f64>,
    #[cozy(ge = 0, hidden, type_json = OPT_INT_TYPE_JSON)]
    pub top_k: Option<i64>,
    #[cozy(range(-2.0..=2.0), hidden, type_json = OPT_FLOAT_TYPE_JSON)]
    pub presence_penalty: Option<f64>,
    #[cozy(advanced)]
    pub seed: Option<u64>,
    #[cozy(hidden)]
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
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), hidden)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, prose, advanced, extra_json = "{\"label\":\"Instructions\"}")]
    pub system: String,
    #[cozy(range(1..=32768), hidden, type_json = OPT_INT_TYPE_JSON)]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), hidden, type_json = OPT_FLOAT_TYPE_JSON)]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, hidden, type_json = OPT_FLOAT_TYPE_JSON)]
    pub top_p: Option<f64>,
    #[cozy(ge = 0, hidden, type_json = OPT_INT_TYPE_JSON)]
    pub top_k: Option<i64>,
    #[cozy(range(-2.0..=2.0), hidden, type_json = OPT_FLOAT_TYPE_JSON)]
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
    default_ref: Some("llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0"),
    class: Some("VisionLM"),
    components: &["model"],
    component_use: &[("ask", &["model"])],
    loras: Some(&[]),
    phase: Some("decode"),
    min_bits: Some(4),
    encoded_leaves: Some("accept"),
    archs: &[("model", LANGUAGE_MODELS)],
    ..SlotSpec::EMPTY
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<AskInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_ephemeral_outputs(true)
        .with_no_enhance(true)
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_ephemeral_outputs(true)
        .with_no_enhance(true)
        .with_tool("Caption", "caption")
        .with_workflows(&[WorkflowSpec { on_take: true, ..WorkflowSpec::new("Caption", "prompt", &["image", "video"], "Says in words what it shows") }])
        // A chat describes a picture when it's asked to. A box that is one already goes on.
        .with_hidden_in_palette(true)
        .with_result_json(TEXT_RESULT_JSON),
    quantize_entrypoint(Q4K_Q80_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_no_enhance(true)
        .with_tool("Chat", "chat")
        .with_result_json(TEXT_RESULT_JSON),
];

const INCLUDE: &[&str] = &[
    "model.blk.*.attn_[qkvog]*.weight",
    "model.blk.*.ssm_out.weight",
    "model.blk.*.ffn_[gud]*.weight",
    "model.layers.*.mlp.experts.*_proj.weight",
    "model.mtp.attn_[qkvo]*.weight",
    "model.mtp.ffn_[gud]*.weight",
    "model.mtp.layers.*_proj.weight",
];

const fn qwen3_recipe(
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
            exclude: &[],
            encodings,
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

pub(crate) const RECIPES: &[RecipeSpec] = &[
    qwen3_recipe("q8_0", "Q8_0", "sha256:8a669ee46731f7bb770123fe4d4840809797765897384377616c81a5da82686c", &[]),
    qwen3_recipe(
        "q4_k",
        "Q4_K",
        "sha256:48ebdbeba8072fc64d01f811b0bd8d2b4bbe3307f9c4a62a090b0894e39f000f",
        &[
            ("model.blk.*.ffn_*", "ggml.q4_k"),
            ("model.layers.*.mlp.*", "ggml.q4_k"),
            ("model.mtp.ffn_*", "ggml.q4_k"),
            ("model.mtp.layers.*.mlp.*", "ggml.q4_k"),
        ],
    ),
];

/// Canonical specification for `_/qwen3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen3",
    aliases: &[],
    title: "Qwen3",
    summary: "Qwen3: questions and conversations about text, images and videos, on any Qwen3.5, 3.6 or 3.8 checkpoint",
    runtime: RuntimeKind::NativeLlm,
    family: "llm",
    application: "qwen3:app",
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
