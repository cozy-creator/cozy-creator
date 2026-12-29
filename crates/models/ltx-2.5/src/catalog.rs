// Metadata only. Compiled by cozy-model-catalog, independent of the execution crate.

use cozy_plugin_spec::{
    AspectRatio, EntrypointSpec, EstimateSpec, ModelInputs, ModelSpec, OutputKind, PromptForm, PromptInput, PromptingSpec, RecommendedDefaultsSpec, RetiredFieldSpec, RuntimeKind,
    SlotKind, SlotSpec, StagedMedia, entrypoint_spec,
};

use crate::shared::RATIO_4_EXTRA_JSON;

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "generate", summary = "LTX 2.5: a video of up to 20 seconds with its sound, from text, and along a guide clip if one is given. At 1080p up to 12 seconds.", retired("instructions" => "The `instructions` field is retired; use `prompt` instead."))]
pub struct GenerateInput {
    #[cozy(default)]
    pub prompt: PromptInput,
    #[cozy(default = 5.0, range(1.0..=20.0), alias = "duration", hidden, inferable, extra_json = "{\"step\":1,\"unit\":\"s\",\"max_when\":[{\"field\":\"resolution\",\"values\":[\"1080p\"],\"max\":12.0}]}")]
    pub duration_s: f64,
    #[cozy(extra_json = RATIO_4_EXTRA_JSON)]
    pub aspect_ratio: Option<AspectRatio>,
    #[cozy(choices("540p", "720p", "1080p"), default = "720p")]
    pub resolution: String,
    pub seed: Option<u64>,
    /// Read through an adapter that was trained for it, and that says how much smaller the clip has to be.
    #[cozy(staged_media(video), extra_json = "{\"label\":\"Guide clip\",\"description\":\"The video follows its movement: a clip of edges, depth or poses for Union Control\"}")]
    pub guide: Option<StagedMedia>,
    #[cozy(default = false, advanced, extra_json = "{\"label\":\"Leave out still parts\",\"description\":\"Doesn't read the parts of the guide clip in which nothing changes. Faster, and the video may follow less closely\",\"visible_when\":\"guide\"}")]
    pub thin_guide: bool,
}

const COMPONENT_USE: &[(&str, &[&str])] = &[
    ("encode_text", &["text_encoder", "tokenizer", "connectors"]),
    ("denoise", &["transformer", "latent_upsampler"]),
    ("decode", &["vae", "audio_vae", "vocoder"]),
];

const SLOTS: &[SlotSpec] = &[SlotSpec {
    name: "model",
    kind: SlotKind::Checkpoint,
    required: true,
    default_ref: Some("lightricks/ltx-2.5@0.2.0"),
    class: Some("LTX2VideoTransformer3DModel"),
    components: &["transformer", "connectors", "text_encoder", "tokenizer", "latent_upsampler", "vae", "audio_vae", "vocoder"],
    component_use: COMPONENT_USE,
    lora_target: Some("transformer"),
    loras: Some(&["transformer"]),
    encoded_leaves: Some("accept"),
    primary: Some(true),
    ..SlotSpec::EMPTY
}, SlotSpec {
    name: "guide_lora",
    kind: SlotKind::Lora,
    required: false,
    needs: Some("request.guide != null"),
    default_ref: Some("lightricks/union-control@0.1.0"),
    class: Some("LTX2GuideLoRA"),
    loras: Some(&[]),
    encoded_leaves: Some("accept"),
    label: Some("Guide adapter"),
    ..SlotSpec::EMPTY
}];

const RESULT_JSON: &str = "{\"fields\":[{\"asset_bound\":{\"max_bytes\":1099511627776,\"media_types\":[\"video/mp4\"]},\"name\":\"video\",\"type\":{\"asset\":\"video\"}},{\"name\":\"frame_count\",\"type\":\"int\"},{\"name\":\"fps\",\"type\":\"float\"}]}";

const ENTRYPOINTS: &[EntrypointSpec] = &[entrypoint_spec::<GenerateInput>(OutputKind::Video)
    .with_slots(SLOTS)
    .with_estimate(EstimateSpec { size: &[("seconds", "double(request.duration_s)")], ms: "" })
    .with_module("ltx_2_5")
    .with_memoize(true, &["seed"])
    .with_tool("LTX 2.5", "video")
    .with_router_priority(60)
    .with_result_json(RESULT_JSON)];

pub(super) const MODEL: ModelSpec = ModelSpec {
    id: "_/ltx-2.5",
    aliases: &[],
    title: "LTX 2.5",
    summary: "LTX 2.5 by Lightricks: video with sound from text, in eleven steps",
    runtime: RuntimeKind::Strassen,
    family: "ltx-2.5",
    application: "ltx_2_5:app",
    entrypoints: ENTRYPOINTS,
    slots: SLOTS,
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec {
        form: Some(PromptForm::Words),
        edit_first: false,
        capabilities: &["t2v"],
        styles: &["cinematic", "realistic", "anime"],
        supports_negative: false,
        recommended: Some(RecommendedDefaultsSpec { cfg: None, steps: None, megapixels: None, aspect_ratios: &["16:9", "9:16", "1:1", "4:3", "2.39:1"] }),
        native_rewriter: None,
    },
    prompt_guide: Some(include_str!("../PROMPT_GUIDE.md")),
    recipes: &[],
    retired_fields: &[RetiredFieldSpec { name: "instructions", reason: "The `instructions` field is retired; use `prompt` instead." }],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
};
