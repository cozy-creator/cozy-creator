//! An explicit post-process on an aligned, single-shot edit.
use cozy_plugin_spec::{
    ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind, StagedMedia, entrypoint_spec,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "video",
    summary = "Match the color of an edited SDR video to an aligned reference. Both clips must show the same single shot on the same frame clock. The optional grayscale mask video selects where to apply the correction (white applies it). Keep the edited framing and audio."
)]
pub struct VideoInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    #[cozy(staged_media(video))]
    pub reference: StagedMedia,
    #[cozy(staged_media(video))]
    pub mask: Option<StagedMedia>,
}

pub const SPEC: ModelSpec = ModelSpec {
    id: "_/color-match",
    aliases: &[],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-24T00:00:00Z",
    title: "Match color",
    summary: "Recover the reference shot's exposure and color without generating new frames.",
    runtime: RuntimeKind::Strassen,
    family: "color-match",
    application: "color-match:app",
    entrypoints: &[entrypoint_spec::<VideoInput>(OutputKind::Video)
        .with_module("color_match")
        .with_accelerator(false)
        .with_result_json(r#"{"fields":[{"name":"video","type":{"asset":"video"}}]}"#)],
    slots: &[],
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
};
