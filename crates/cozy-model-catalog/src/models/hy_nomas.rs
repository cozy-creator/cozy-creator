//! Built-in model specification for `_/hy-nomas`.

#[path = "../../../../recipes/quantization/hy_nomas.rs"]
mod conversion;

use cozy_plugin_spec::{EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptDialectSpec, PromptProfileSetSpec, PromptingSpec, RetiredFieldSpec, RewriterSamplingSpec, RuntimeKind, SlotKind, SlotSpec, StagedMedia, entrypoint_spec};
use serde_json::Value;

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

const GENERATE_SLOTS: &[SlotSpec] = &[
    SlotSpec {
        name: "model",
        kind: SlotKind::Checkpoint,
        required: true,
        default_ref: Some("tencent/hy-nomas@0.1.0"),
        class: Some("HyNomas"),
        components: &["transformer", "decoder", "vae"],
        component_use: &[
            ("decode_video", &["decoder", "vae"]),
            ("denoise", &["transformer"]),
            ("encode_video", &["vae"]),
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
        default_ref: Some("tencent/hy-nomas-qwen2-5-vl-7b@0.1.0"),
        class: Some("Qwen25VLTextEncoder"),
        components: &["text_encoder"],
        component_use: &[
            ("encode", &["text_encoder"]),
        ],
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
        .with_result_json("{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"width\",\"type\":\"int\"},{\"name\":\"height\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"seed\",\"type\":\"int\"},{\"name\":\"prompt\",\"type\":\"str\"},{\"name\":\"session_id\",\"type\":\"str\"},{\"name\":\"turn_index\",\"type\":\"int\"},{\"name\":\"decoder\",\"type\":\"str\"}]}"),
    conversion::QUANTIZE,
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
                rules: "You are an expert cinematic video prompt writer (Hy-Nomas / Steppe-H3-Video).\nWrite concrete temporal motion prose detailing subject movement and choreography, camera trajectory (dolly, tracking, crane, handheld, pan, speed, framing), lighting evolution, material/atmospheric motion (wind, rain, reflections, particles), and synchronized ambient soundscape / audio cues.\nAvoid empty buzzwords. Output only the prompt text.",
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

const RETIRED_FIELDS: &[RetiredFieldSpec] = &[
    RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." },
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
    recipes: conversion::RECIPES,
    retired_fields: RETIRED_FIELDS,
};
