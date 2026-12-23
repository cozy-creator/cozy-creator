//! Built-in model specification for `_/qwen3`.

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptInput, PromptingSpec, QuantizePlanSpec, RecipeSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, WeightsOutputSpec, entrypoint_spec};
use serde_json::Value;

use crate::shared::{GGML_DEFAULT_EXCLUDES, MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput, TEXTS_RESULT_JSON, TEXT_RESULT_JSON};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "ask", summary = "Answer a prompt, a batch of prompts, or the next turn of a conversation, about text, images and videos.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct AskInput {
    #[cozy(default = "", max_length = 1048576)]
    pub prompt: String,
    #[cozy(staged_media(image), default, max_items = 16)]
    pub images: Vec<StagedMedia>,
    #[cozy(staged_media(video), default, max_items = 16)]
    pub videos: Vec<StagedMedia>,
    #[cozy(default, max_length = 64, type_json = "{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":1048576,\"min_length\":1},\"name\":\"text\",\"type\":\"str\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"videos\",\"type\":{\"list\":{\"asset\":\"video\"}},\"wire\":\"optional\"}]}}")]
    pub prompts: Vec<Value>,
    /// The whole conversation so far, oldest first, ending with a `user` turn, or with a `tool` turn for each function the turn
    /// before called. Send it again with each new turn.
    /// An `assistant` turn's `thinking` is what it thought before `text`; each model keeps or drops it as its own template does.
    /// Its `calls` are those in the result's `items`; a `tool` turn's `text` is what the one whose id is `call` returned.
    #[cozy(default, max_length = 4096, type_json = "{\"list\":{\"fields\":[{\"name\":\"role\",\"type\":{\"literal\":[\"system\",\"user\",\"assistant\",\"tool\"]}},{\"constraints\":{\"max_length\":1048576},\"default\":\"\",\"name\":\"text\",\"type\":\"str\",\"wire\":\"optional\"},{\"constraints\":{\"max_length\":1048576},\"default\":\"\",\"name\":\"thinking\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":[],\"name\":\"calls\",\"type\":{\"list\":{\"fields\":[{\"name\":\"id\",\"type\":\"str\"},{\"name\":\"name\",\"type\":\"str\"},{\"constraints\":{\"max_length\":1048576},\"name\":\"arguments\",\"type\":\"str\"}]}},\"wire\":\"optional\"},{\"default\":\"\",\"name\":\"call\",\"type\":\"str\",\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"images\",\"type\":{\"list\":{\"asset\":\"image\"}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":16},\"default\":[],\"name\":\"videos\",\"type\":{\"list\":{\"asset\":\"video\"}},\"wire\":\"optional\"}]}}")]
    pub messages: Vec<Value>,
    #[cozy(default = "", max_length = 1048576)]
    pub system: String,
    #[cozy(default = false)]
    pub thinking: bool,
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"))]
    pub reasoning_effort: Option<String>,
    #[cozy(range(1..=32768), type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    #[cozy(ge = 0, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
    #[cozy(range(-2.0..=2.0), type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub presence_penalty: Option<f64>,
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
    /// Functions the model may call, and whether it may: `{"functions": [{"name", "description", "parameters", "strict"}], "choice":
    /// "auto" | "none" | "required", "allowed": [names], "parallel": true}`. The result's `items` hold its `calls`; nothing runs them here.
    #[cozy(type_json = "{\"union\":[{\"map\":{\"key\":\"str\",\"value\":\"any\"}},\"null\"]}")]
    pub tools: Option<Value>,
    #[cozy(advanced)]
    pub draft_policy: Option<String>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "caption", summary = "A detailed, literal description of the pictures and videos the box mentions: this package's question, then the box's own words. Its box and sampling are Write's.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct CaptionInput {
    #[cozy(staged_media(image, video), default)]
    pub prompt: PromptInput,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), advanced)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, advanced)]
    pub system: String,
    #[cozy(range(1..=32768), advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    #[cozy(ge = 0, advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub top_k: Option<i64>,
    #[cozy(range(-2.0..=2.0), advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub presence_penalty: Option<f64>,
    #[cozy(advanced)]
    pub seed: Option<u64>,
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
    #[cozy(default, max_length = 4096, hidden, type_json = "{\"list\":{\"fields\":[{\"name\":\"role\",\"type\":{\"literal\":[\"system\",\"user\",\"assistant\",\"tool\"]}},{\"default\":\"\",\"name\":\"text\",\"type\":{\"prompt\":{\"kinds\":[\"image\",\"video\"]}},\"wire\":\"optional\"},{\"constraints\":{\"max_length\":1048576},\"default\":\"\",\"name\":\"thinking\",\"type\":\"str\",\"wire\":\"optional\"},{\"default\":[],\"name\":\"calls\",\"type\":{\"list\":{\"fields\":[{\"name\":\"id\",\"type\":\"str\"},{\"name\":\"name\",\"type\":\"str\"},{\"constraints\":{\"max_length\":1048576},\"name\":\"arguments\",\"type\":\"str\"}]}},\"wire\":\"optional\"},{\"default\":\"\",\"name\":\"call\",\"type\":\"str\",\"wire\":\"optional\"}]}}")]
    pub messages: Vec<Value>,
    #[cozy(default = false, advanced)]
    pub thinking: bool,
    /// How long it may think: `minimal` 512 tokens, `low` 1,024, `medium` 4,096, `high` 16,384, or half of `max_tokens` if that is less, and up to an eighth more to finish a line; `xhigh` has no limit. At the limit it answers from what it has thought so far. Naming one turns `thinking` on; `thinking` alone is `medium`.
    #[cozy(choices("minimal", "low", "medium", "high", "xhigh"), advanced)]
    pub reasoning_effort: Option<String>,
    #[cozy(default = "", max_length = 1048576, advanced)]
    pub system: String,
    #[cozy(range(1..=32768), advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub max_tokens: Option<i64>,
    #[cozy(range(0.0..=2.0), advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub temperature: Option<f64>,
    #[cozy(gt = 0.0, le = 1.0, advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub top_p: Option<f64>,
    #[cozy(ge = 0, advanced, type_json = "{\"union\":[\"int\",\"null\"]}")]
    pub top_k: Option<i64>,
    #[cozy(range(-2.0..=2.0), advanced, type_json = "{\"union\":[\"float\",\"null\"]}")]
    pub presence_penalty: Option<f64>,
    #[cozy(advanced)]
    pub seed: Option<u64>,
    #[cozy(hidden, type_json = "{\"union\":[{\"map\":{\"key\":\"str\",\"value\":\"any\"}},\"null\"]}")]
    pub schema: Option<Value>,
    /// Functions the model may call, and whether it may: `{"functions": [{"name", "description", "parameters", "strict"}], "choice":
    /// "auto" | "none" | "required", "allowed": [names], "parallel": true}`. The result's `items` hold its `calls`; nothing runs them here.
    #[cozy(hidden, type_json = "{\"union\":[{\"map\":{\"key\":\"str\",\"value\":\"any\"}},\"null\"]}")]
    pub tools: Option<Value>,
    #[cozy(hidden)]
    pub draft_policy: Option<String>,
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
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_result_json(TEXTS_RESULT_JSON),
    entrypoint_spec::<CaptionInput>(OutputKind::Text)
        .with_slots(CAPTION_SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_tool("Caption", "caption")
        .with_result_json(TEXT_RESULT_JSON),
    entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
        .with_slots(QUANTIZE_SOURCE_SLOTS)
        .with_module("cozy_runtime.derive.recipes")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_result_json(MODEL_RESULT_JSON)
        .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS),
    entrypoint_spec::<WriteInput>(OutputKind::Text)
        .with_slots(WRITE_SLOTS)
        .with_module("qwen3")
        .with_memoize(true, &["seed"])
        .with_tool("Chat", "chat")
        .with_result_json(TEXT_RESULT_JSON),
];

const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "q8_0",
        lane: "q8_0",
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
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "q4_k",
        lane: "q4_k",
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
            exclude: GGML_DEFAULT_EXCLUDES,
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

/// Canonical specification for `_/qwen3`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/qwen3",
    aliases: &[],
    release: "0.3.0",
    revision: 1,
    updated_at: "2026-12-17T00:00:00Z",
    title: "Qwen3",
    summary: "Qwen3: questions and conversations about text, images and videos, on any Qwen3.5, 3.6 or 3.8 checkpoint",
    runtime: RuntimeKind::NativeLlm,
    family: "llm",
    application: "qwen3:app",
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
