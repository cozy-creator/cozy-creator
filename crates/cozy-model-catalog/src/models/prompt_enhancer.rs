//! Built-in weightless composable package specification for `_/prompt-enhancer` (`cl-1496`).

use cozy_plugin_spec::{
    CallSpec, EntrypointSpec, ModelChoice, ModelInputs, ModelSpec, OutputKind, PromptingSpec,
    RuntimeKind, StagedMedia, entrypoint_spec,
};
use serde_json::Value;

use crate::shared::{OPT_FLOAT_TYPE_JSON, RETIRED_INSTRUCTIONS};

/// Ordered media item schema matching `api::canonical_prompt::CanonicalMedia`.
pub const ENHANCE_MEDIA_TYPE_JSON: &str = r#"{"list":{"fields":[{"default":1,"name":"slot","type":"int","wire":"optional"},{"default":"reference","name":"role","type":"str","wire":"optional"},{"default":"image","name":"kind","type":"str","wire":"optional"},{"default":"","name":"label","type":"str","wire":"optional"},{"default":"","name":"asset","type":"str","wire":"optional"},{"name":"description","type":{"union":["str","null"]},"wire":"optional"}]}}"#;

/// The type of [`EnhanceInput::faces`].
pub const ENHANCE_FACES_TYPE_JSON: &str = r#"{"union":["null",{"fields":[{"name":"asked","type":"str"},{"name":"prompt","type":"str"},{"name":"media","type":{"list":"any"}}]}]}"#;

/// Typed JSON output schema for `_/prompt-enhancer/enhance`.
pub const ENHANCE_RESULT_JSON: &str = r#"{"fields":[{"name":"prompt","type":"str"},{"name":"rewriter","type":"str"},{"name":"checkpoint","type":"str"},{"name":"rewriter_label","type":"str","wire":"optional"},{"default":false,"name":"faces","type":"bool","wire":"optional"},{"default":{},"name":"params","type":{"map":{"key":"str","value":"any"}},"wire":"optional"}]}"#;

/// Execution mode for `_/prompt-enhancer/enhance` (`"qwen4"` or `"official"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, ModelChoice)]
pub enum EnhancerMode {
    /// Enhance using Qwen-4 with the target model's `PROMPT_GUIDE.md` (default).
    #[default]
    Qwen4,
    /// Enhance using the target model's declared official upsampler (falls back to Qwen-4).
    Official,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "enhance",
    summary = "Enhance a generative image or video prompt using Qwen-4 (with the target model's PROMPT_GUIDE.md) or the target model's declared official upsampler, capping attached reference images at 1024 px and validating media-label preservation.",
    retired("instructions" => "The `instructions` field is retired; use `prompt` instead.")
)]
pub struct EnhanceInput {
    /// Raw or compiled prompt text (preserving target-model reference labels such as `<Picture 1>`, `<image1>`, `image 1`).
    #[cozy(max_length = 1048576)]
    pub prompt: String,
    /// Ordered 1-indexed media descriptors (`{ slot, role, kind, label, asset, description? }`).
    #[cozy(default, max_length = 32, type_json = ENHANCE_MEDIA_TYPE_JSON)]
    pub media: Vec<Value>,
    /// Optional attached reference images staged for VLM inspection (in slot order; omitted when digests are supplied only via `media[].asset`).
    #[cozy(staged_media(image), default, max_items = 16)]
    pub images: Vec<StagedMedia>,
    /// The same request with only the face sheet of each person, and the words as they were typed (`{ asked, prompt, media }`). Qwen-4 looks at the picture to edit and rewrites this one if the edit shows no more of them; `faces` in the result says so.
    #[cozy(type_json = ENHANCE_FACES_TYPE_JSON)]
    pub faces: Option<Value>,
    /// Optional explicit Markdown prompting guide override (replaces resolved `PROMPT_GUIDE.md` / fallback guide).
    #[cozy(max_length = 1048576, prose)]
    pub guide: Option<String>,
    /// Enhancer mode: `"qwen4"` (default) or `"official"` (uses the target model's declared official upsampler).
    #[cozy(choice, default)]
    pub mode: EnhancerMode,
    /// Target generative model (`"minimax-h3-image/generate"`, `"flux.3-klein/image"`, `"qwen-image-2/image"`, etc.) used to resolve `PROMPT_GUIDE.md` or official rewriter config.
    pub target_model: Option<String>,
    /// Optional target aspect ratio (e.g. `"16:9"`, `"1:1"`).
    pub aspect_ratio: Option<String>,
    /// Optional negative prompt authored by the caller.
    #[cozy(max_length = 65536)]
    pub negative_prompt: Option<String>,
    /// Optional video-plate edit mode when editing a video plate.
    pub edit_mode: Option<String>,
    /// Optional target clip duration in seconds (e.g. `5.0`, `10.0`, `15.0`) so video rewriters pace actions and dialogue cleanly.
    #[cozy(gt = 0.0, type_json = OPT_FLOAT_TYPE_JSON)]
    pub duration_s: Option<f64>,
    /// Optional target audio-synthesis flag (`true` = synthesize synchronized audio, `false` = do not synthesize audio).
    pub generate_audio: Option<bool>,
    /// Optional source-audio conditioning flag (`true` = condition on source video or `<Audio N>` audio, `false` = ignore source audio).
    pub hear_source_audio: Option<bool>,
    /// Optional model checkpoint override for the underlying rewriter (`mode == "qwen4"` or `"official"`).
    pub checkpoint: Option<String>,
    /// Optional LoRA references for the underlying rewriter (e.g. official rewriter LoRA slot).
    #[cozy(default, max_length = 16)]
    pub loras: Vec<String>,
    /// Optional descriptors of user-unset inferable invocation parameters (`{ name, type, choices?, min?, max?, default? }`).
    #[cozy(default, max_length = 32)]
    pub inferable_params: Vec<Value>,
    /// Optional deterministic seed override for the underlying rewriter (omit for default `seed: 0`).
    pub seed: Option<u64>,
}

/// The times one shot's segments cover, in seconds of the whole shot.
pub const DIVIDE_SEGMENTS_TYPE_JSON: &str = r#"{"list":{"fields":[{"name":"start_s","type":"float"},{"name":"end_s","type":"float"}]}}"#;

/// Typed JSON output schema for `_/prompt-enhancer/divide`.
pub const DIVIDE_RESULT_JSON: &str = r#"{"fields":[{"name":"same","type":{"fields":[{"name":"look","type":"str"},{"name":"people","type":{"list":"str"}},{"name":"place","type":"str"},{"name":"light","type":"str"},{"name":"camera","type":"str"},{"name":"sound","type":"str"},{"name":"music","type":"str"}]}},{"name":"segments","type":{"list":{"fields":[{"name":"happens","type":"str"},{"name":"ends","type":"str"},{"name":"in_picture","type":{"list":"str"}},{"name":"place_in_picture","type":"bool"}]}}},{"name":"warnings","type":{"list":"str"}}]}"#;

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "divide",
    summary = "Divide the description of one continuous shot into the segments a video model makes one after another: what stays the same in all of them, and for each what happens and how it ends. The caller says how many there are and how long, by what its model makes in one go."
)]
pub struct DivideInput {
    /// The shot in the person's own words. Names in angle brackets are kept.
    #[cozy(max_length = 1048576)]
    pub prompt: String,
    /// The segments in order, without gaps (`{ start_s, end_s }`).
    #[cozy(min_length = 1, max_length = 64, type_json = DIVIDE_SEGMENTS_TYPE_JSON)]
    pub segments: Vec<Value>,
    /// The names in the prompt that the video model is shown in a picture: they're only named, never described.
    #[cozy(default, max_length = 32)]
    pub pictures: Vec<String>,
    /// Optional checkpoint of the language model.
    pub checkpoint: Option<String>,
}

const ENHANCE_CALLS: &[CallSpec] = &[
    CallSpec {
        package: "qwen4",
        function: "ask",
        accelerator: Some(true),
        needs: Some("request.mode != \"official\""),
        gpus: &[],
        models: &[],
    },
    CallSpec {
        package: "qwen3.5",
        function: "ask",
        accelerator: Some(true),
        needs: Some("request.mode == \"official\""),
        gpus: &[],
        models: &[],
    },
];

const DIVIDE_CALLS: &[CallSpec] = &[CallSpec {
    package: "qwen4",
    function: "ask",
    accelerator: Some(true),
    needs: None,
    gpus: &[],
    models: &[],
}];

const ENTRYPOINTS: &[EntrypointSpec] = &[
    entrypoint_spec::<EnhanceInput>(OutputKind::Multi)
        .with_slots(&[])
        .with_module("prompt_enhancer")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_ephemeral_outputs(true)
        .with_ephemeral(true)
        .with_no_enhance(true)
        .with_result_json(ENHANCE_RESULT_JSON)
        .with_calls(ENHANCE_CALLS),
    entrypoint_spec::<DivideInput>(OutputKind::Multi)
        .with_slots(&[])
        .with_module("prompt_enhancer")
        .with_memoize(false, &[])
        .with_accelerator(false)
        .with_ephemeral_outputs(true)
        .with_ephemeral(true)
        .with_no_enhance(true)
        .with_result_json(DIVIDE_RESULT_JSON)
        .with_calls(DIVIDE_CALLS),
];

/// Canonical specification for `_/prompt-enhancer`.
pub const SPEC: ModelSpec = ModelSpec {
    id: "_/prompt-enhancer",
    aliases: &[],
    title: "Prompt Enhancer",
    summary: "Weightless composable prompt enhancer calling Qwen-4 or a target model's official upsampler with 1024 px image capping and strict output validation",
    runtime: RuntimeKind::Strassen,
    family: "prompt-enhancer",
    application: "prompt_enhancer:app",
    entrypoints: ENTRYPOINTS,
    slots: &[],
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompt_guide: None,
    recipes: &[],
    retired_fields: RETIRED_INSTRUCTIONS,
    capabilities: cozy_plugin_spec::EntrypointCapabilities::UTILITY
        .with_backends(cozy_plugin_spec::BACKENDS_ALL),
};

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::ModelInputs as _;
    use serde_json::json;

    use super::*;

    #[test]
    fn enhance_input_parses_and_validates_duration_and_audio_flags() {
        let parsed = EnhanceInput::from_wire_value(json!({
            "prompt": "A woman walks down a rainy street.",
            "target_model": "minimax-h3/generate",
            "duration_s": 15.0,
            "generate_audio": true,
            "hear_source_audio": false
        }))
        .expect("parse EnhanceInput with duration_s and audio flags");
        assert_eq!(parsed.duration_s, Some(15.0));
        assert_eq!(parsed.generate_audio, Some(true));
        assert_eq!(parsed.hear_source_audio, Some(false));

        let omitted = EnhanceInput::from_wire_value(json!({
            "prompt": "A red fox in snow."
        }))
        .expect("parse EnhanceInput without optional video fields");
        assert_eq!(omitted.duration_s, None);
        assert_eq!(omitted.generate_audio, None);
        assert_eq!(omitted.hear_source_audio, None);

        assert!(
            EnhanceInput::from_wire_value(json!({
                "prompt": "Bad duration",
                "duration_s": 0.0
            }))
            .is_err(),
            "non-positive duration_s must be rejected"
        );
    }
}
