// Metadata only. Compiled by cozy-model-catalog, independent of the execution crate.

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, EstimateSpec, ModelInputs, ModelSpec, OutputKind, PromptForm, PromptInput, PromptingSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind, SlotKind, SlotSpec, entrypoint_spec,
};

use crate::shared::RATIO_4_EXTRA_JSON;

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "MAGI-2 Preview: a video of 10 seconds with its sound, from text, at 896 x 512 and 12.5 pictures a second. It takes 100 steps, so it's slow.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(default)]
    pub prompt: PromptInput,
    // "The only duration the model currently supports" (Sand.ai's README).
    #[cozy(default = 10.0, range(10.0..=10.0), alias = "duration", hidden, extra_json = "{\"step\":1,\"unit\":\"s\"}")]
    pub duration_s: f64,
    #[cozy(extra_json = RATIO_4_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    pub seed: Option<u64>,
}

const COMPONENT_USE: &[(&str, &[&str])] = &[("encode_text", &["text_encoder", "tokenizer"]), ("denoise", &["transformer"]), ("decode", &["vae", "audio_vae"])];

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("sand-ai/magi-2-preview@0.1.0"),
    class: Some("Magi2PreviewTransformer"),
    components: &["transformer", "text_encoder", "tokenizer", "vae", "audio_vae"],
    component_use: COMPONENT_USE,
    encoded_leaves: Some("accept"),
    primary: Some(true),
    ..SlotSpec::EMPTY
}];

const RESULT_JSON: &str = "{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"}]}";

const ENTRYPOINTS: &[EntrypointSpec] = &[entrypoint_spec::<GenerateInput>(OutputKind::Video)
    .with_slots(SLOTS)
    .with_estimate(EstimateSpec { size: &[("seconds", "double(request.duration_s)")], ms: "" })
    .with_module("magi_2")
    .with_memoize(true, &["seed"])
    .with_tool("MAGI-2 Preview", "video")
    .with_router_priority(30)
    .with_result_json(RESULT_JSON)];

pub(super) const MODEL: ModelSpec = ModelSpec {
    id: "_/magi-2-preview",
    aliases: &[],
    title: "MAGI-2 Preview",
    summary: "MAGI-2 Preview by Sand.ai: video with sound from text",
    runtime: RuntimeKind::Strassen,
    family: "magi-2-preview",
    application: "magi_2:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec {
        form: Some(PromptForm::Json { keys: &["global_layer", "dynamic_layer"], with_media: &[] }),
        edit_first: false,
        capabilities: &["t2v"],
        styles: &["cinematic", "realistic"],
        supports_negative: false,
        recommended: Some(RecommendedDefaultsSpec { cfg: None, steps: None, megapixels: None, aspect_ratios: &["16:9", "9:16", "1:1", "4:3"] }),
        native_rewriter: None,
    },
    prompt_guide: Some(include_str!("../PROMPT_GUIDE.md")),
    recipes: &[],
    retired_fields: &[RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." }],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
