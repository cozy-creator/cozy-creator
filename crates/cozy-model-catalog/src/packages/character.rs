//! One foreground character, supplied as still images. No model slots on the parent.
use cozy_plugin_spec::{
    CallSpec, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind,
    StagedMedia, entrypoint_spec,
};

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "prepare",
    summary = "Build a turnaround, expression sheet and description from photos of one person."
)]
pub struct PrepareInput {
    #[cozy(staged_media(image), max_items = 16)]
    pub images: Vec<StagedMedia>,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "look",
    summary = "Edit an approved character sheet to give the same person a new outfit."
)]
pub struct LookInput {
    #[cozy(staged_media(image))]
    pub body: StagedMedia,
    #[cozy(staged_media(image))]
    pub face: StagedMedia,
    #[cozy(max_length = 4096)]
    pub instruction: String,
    pub seed: Option<u64>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "crop",
    summary = "Extract a rectangle from the original image as an image artifact."
)]
pub struct CropInput {
    #[cozy(staged_media(image))]
    pub image: StagedMedia,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

const fn call(package: &'static str, function: &'static str, gpu: bool) -> CallSpec {
    CallSpec {
        package,
        function,
        accelerator: Some(gpu),
        needs: None,
        gpus: &[],
        models: &[],
    }
}
const ASK: CallSpec = call("qwen4", "ask", true);
const IMAGE: CallSpec = call("qwen-image-2", "image", true);
const SHEETS: &str = r#"{"fields":[{"name":"body","type":{"asset":"image"}},{"name":"face","type":{"asset":"image"}},{"name":"identity","type":{"asset":"image"}},{"name":"description","type":"str"},{"name":"neutral_generated","type":"bool"},{"name":"smile_generated","type":"bool"}]}"#;
const PICTURE: &str = r#"{"fields":[{"name":"image","type":{"asset":"image"}}]}"#;
const ENTRIES: &[EntrypointSpec] = &[
    entrypoint_spec::<PrepareInput>(OutputKind::Multi)
        .with_module("character")
        .with_accelerator(false)
        .with_calls(&[
            ASK,
            IMAGE,
            call("character", "crop", false),
            call("birefnet", "remove_background", true),
        ])
        .with_result_json(SHEETS),
    entrypoint_spec::<LookInput>(OutputKind::Image)
        .with_module("character")
        .with_accelerator(false)
        .with_calls(&[IMAGE])
        .with_result_json(PICTURE),
    entrypoint_spec::<CropInput>(OutputKind::Image)
        .with_module("character")
        .with_internal(true)
        .with_accelerator(false)
        .with_result_json(PICTURE),
];

pub const SPEC: ModelSpec = ModelSpec {
    id: "_/character",
    aliases: &[],
    release: "0.1.0",
    revision: 1,
    updated_at: "2026-12-24T00:00:00Z",
    title: "Character",
    summary: "Prepare character sheets and alternative Looks from still images.",
    runtime: RuntimeKind::Strassen,
    family: "character",
    application: "character:app",
    entrypoints: ENTRIES,
    slots: &[],
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompting_profiles: &[],
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
};
