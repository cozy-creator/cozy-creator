//! Built-in model specification for `_/hy-nomas`.

use cozy_plugin_spec::{
    EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptProfileSetSpec,
    PromptingSpec, QuantizePlanSpec, RecipeSpec, RewriterSamplingSpec, RuntimeKind, SlotKind,
    SlotSpec, StagedMedia, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{
    FP8_INT8_WEIGHTS_OUTPUTS, GGML_DEFAULT_EXCLUDES, RETIRED_INSTRUCTIONS, quantize_entrypoint,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "Hy-Nomas (tencent/Hy-Nomas, Apache 2.0 8.55B 8-step segment-autoregressive interactive world model): 720p 24fps T2V, I2V reference seeding, and persistent multi-turn KV continuation with SE(3) camera control. Defaults to the authors' fine-tuned PixelUMM 1-step DMD2 decoder; Apache/MIT DC-AE-V is available as an explicit option.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(default = "")]
    pub prompt: String,
    #[cozy(staged_media(image), alias = "image")]
    pub first_frame: Option<StagedMedia>,
    #[cozy(default = "default")]
    pub session_id: String,
    #[cozy(default = false)]
    pub reset_session: bool,
    #[cozy(default = false)]
    pub rollback_turn: bool,
    #[cozy(choices("none", "static", "pan_left", "pan_right", "tilt_up", "tilt_down", "dolly_in", "dolly_out", "truck_left", "truck_right", "orbit_left", "orbit_right"), default = "none")]
    pub camera_preset: String,
    #[cozy(choices("pixelumm", "dcae_v"), default = "pixelumm", extra_json = "{\"description\":\"pixelumm (default, authors' fine-tuned 1-step DMD2 decoder) or dcae_v (optional Apache/MIT DC-AE-V decoder)\"}")]
    pub decoder: String,
    #[cozy(choices("float", "int8"), default = "float")]
    pub kv_precision: String,
    #[cozy(default = 5.0, range(1.0..=10.0), extra_json = "{\"unit\":\"s\"}")]
    pub duration_s: f64,
    #[cozy(default = 1280)]
    pub width: i64,
    #[cozy(default = 704)]
    pub height: i64,
    #[cozy(default = 8, range(1..=50))]
    pub steps: i64,
    pub seed: Option<u64>,
    #[cozy(advanced, type_json = "{\"union\":[\"null\",{\"list\":{\"fields\":[{\"constraints\":{\"max_length\":16,\"min_length\":16},\"name\":\"m\",\"type\":{\"list\":\"float\"}}],\"name\":\"CameraExtrinsics\"}}]}")]
    pub camera_extrinsics: Option<Vec<Value>>,
    #[cozy(advanced, type_json = "{\"union\":[\"null\",{\"fields\":[{\"default\":0,\"name\":\"forward\",\"type\":\"float\",\"wire\":\"optional\"},{\"default\":0,\"name\":\"right\",\"type\":\"float\",\"wire\":\"optional\"},{\"default\":0,\"name\":\"up\",\"type\":\"float\",\"wire\":\"optional\"},{\"default\":0,\"name\":\"yaw_deg_per_sec\",\"type\":\"float\",\"wire\":\"optional\"},{\"default\":0,\"name\":\"pitch_deg_per_sec\",\"type\":\"float\",\"wire\":\"optional\"}],\"name\":\"WasdCameraInput\"}]}")]
    pub camera_wasd: Option<Value>,
}

const HY_NOMAS_COMPONENT_USE: &[(&str, &[&str])] = &[
    ("decode_video", &["decoder", "vae"]),
    ("denoise", &["transformer"]),
    ("encode_video", &["vae"]),
];

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("tencent/hy-nomas@0.1.0"),
        class: Some("HyNomas"),
        components: &["transformer", "decoder", "vae"],
        component_use: HY_NOMAS_COMPONENT_USE,
        lora_target: Some("transformer"),
        loras: Some(&["transformer"]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
    SlotSpec {
        name: "text_encoder",
        kind: SlotKind::TextEncoder,
        required: true,
        default_ref: Some("tencent/hy-nomas-qwen2-5-vl-7b@0.1.0"),
        class: Some("Qwen25VLTextEncoder"),
        components: &["text_encoder"],
        component_use: &[("encode", &["text_encoder"])],
        loras: Some(&[]),
        encoded_leaves: Some("accept"),
        ..SlotSpec::EMPTY
    },
];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<GenerateInput>(OutputKind::Video)
        .with_slots(GENERATE_SLOTS)
        .with_module("hy_nomas")
        .with_memoize(false, &["seed"])
        .with_prompting("video")
        .with_tool("Hy-Nomas", "video")
        .with_router_priority(70)
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"},{\"name\":\"prompt\",\"type\":\"str\"},{\"name\":\"session_id\",\"type\":\"str\"},{\"name\":\"turn_index\",\"type\":\"int\"},{\"name\":\"decoder\",\"type\":\"str\"}]}"),
    quantize_entrypoint(FP8_INT8_WEIGHTS_OUTPUTS),
];

const PROMPTING_PROFILES: &[PromptProfileSetSpec] = &[
    PromptProfileSetSpec {
        set: "video",
        dialects: &[
            PromptDialectSpec {
                key: "default",
                id: "hy-nomas",
                label: "Cinematic Video",
                edit_id: None,
                edit_label: None,
                dialect: "cinematic",
                summary: Some("Hy-Nomas 8.5B interactive multi-turn world model with SE(3) camera control."),
                capabilities: &["t2v", "i2v", "camera-control"],
                styles: &["cinematic", "realistic"],
                rules: "You are an expert cinematic video prompt writer (Hy-Nomas).\nWrite concrete temporal motion prose detailing subject movement and choreography, camera trajectory (dolly, tracking, crane, handheld, pan, speed, framing), lighting evolution, material/atmospheric motion (wind, rain, reflections, particles), and synchronized ambient soundscape / audio cues.\nAvoid empty buzzwords. Output only the prompt text.",
                edit_rules: None,
                ref_template: None,
                t2v_template: None,
                output: "text",
                json_schema_hint: None,
                supports_negative_prompt: false,
                default_negative_prompt: None,
                avoid: &[],
                rewriter: RewriterSamplingSpec {
                    temperature: 0.45,
                    edit_temperature: None,
                    max_tokens: 896,
                    edit_max_tokens: None,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    thinking: Some(false),
                },
                recommended: None,
                ..PromptDialectSpec::DEFAULTS
            },
        ],
    },
];

const HY_NOMAS_INCLUDE: &[&str] = &[
    "transformer.double_blocks.*.attn.*_attn_[qkv].weight",
    "transformer.double_blocks.*.attn.*_attn_proj.weight",
    "transformer.double_blocks.*.img_mlp.fc*.weight",
    "transformer.double_blocks.*.txt_mlp.fc*.weight",
    "transformer.double_blocks.*.*_mod.linear.weight",
    "text_encoder.layers.*.self_attn.[qkvo]_proj.weight",
    "text_encoder.layers.*.mlp.*_proj.weight",
];

const fn hy_nomas_recipe(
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
        model_class: "HyNomas",
        component_use: HY_NOMAS_COMPONENT_USE,
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding,
            components: &["transformer", "text_encoder"],
            include: HY_NOMAS_INCLUDE,
            exclude: GGML_DEFAULT_EXCLUDES,
            encodings: &[("text_encoder.*", "ggml.q8_0")],
            output_precision: Some("preserve"),
            hook: None,
        },
    }
}

const RECIPES: &[RecipeSpec] = &[
    hy_nomas_recipe("int8", "INT8", "sha256:3a38289fdbb30c4b33ea752f2ea7abe96436cf305e9cf522c1645a67c4c0fb31", "int8.convrot"),
    hy_nomas_recipe("fp8", "FP8", "sha256:882c22bd2b4c173ec2ab1ed7b2032683cfe15d1a0181db20ae8f9c05f08a72ca", "fp8.rowwise"),
];

/// Canonical specification for `_/hy-nomas`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/hy-nomas",
    aliases: &["_/hynomas"],
    release: "0.1.0",
    revision: 2,
    updated_at: "2026-12-18T00:00:00Z",
    title: "Hy-Nomas",
    summary: "Hy-Nomas 8.5B interactive multi-turn world model (720p 24fps, SE(3) camera control, PixelUMM default + optional DC-AE-V)",
    runtime: RuntimeKind::Strassen,
    family: "hy-nomas",
    application: "hy_nomas:app",
    entrypoints: ENTRYPOINTS,
    slots: GENERATE_SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec {
        dialect: "cinematic",
        edit_first: true,
        native_rewriter: None,
        supports_negative: false,
    },
    prompting_profiles: PROMPTING_PROFILES,
    prompt_guide: None,
    recipes: RECIPES,
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
