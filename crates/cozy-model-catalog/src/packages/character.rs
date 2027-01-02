//! Characters from still images, and stills of characters from a video. No model slots on the parent.
use cozy_plugin_spec::{
    CallSpec, EntrypointSpec, ModelInputs, ModelSpec, OutputKind, PromptingSpec, RuntimeKind,
    StagedMedia, entrypoint_spec,
};
use serde_json::Value;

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
    /// Its longer side, scaled to this.
    pub side: Option<u32>,
}

/// Whom to look for, or which place, as somebody would describe them, and from which second of the video until which.
const LOOK_FOR: &str = r#"{"list":{"fields":[{"name":"looks","type":"str"},{"default":false,"name":"place","type":"bool","wire":"optional"},{"name":"from_s","type":"float"},{"name":"until_s","type":"float"}]}}"#;

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "find_in_video",
    summary = "Find people, animals and places in a video by their descriptions, and cut a still of each out of it: head and shoulders on white, or a part of the place with nobody in it."
)]
pub struct FindInVideoInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    #[cozy(min_length = 1, max_length = 8, type_json = LOOK_FOR)]
    pub look_for: Vec<Value>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(entrypoint = "frames", summary = "The pictures that a video shows at some of its seconds, in order.")]
pub struct FramesInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    #[cozy(min_length = 1, max_length = 64)]
    pub at_s: Vec<f64>,
    /// Their longer side, scaled down to this.
    #[cozy(ge = 64, le = 4096)]
    pub side: Option<u32>,
    /// Whether each has its number in its upper left corner, from 1.
    pub numbered: Option<bool>,
}

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "find_frame",
    summary = "Ask for a moment of a video in plain words and get a whole frame that shows it, or nothing: \"the last moment where everybody can be seen\", \"she laughs\", \"the robot, seen best\"."
)]
pub struct FindFrameInput {
    #[cozy(staged_media(video))]
    pub video: StagedMedia,
    /// Each is answered by itself, all in one look. None: `also` alone is answered.
    #[cozy(max_length = 8)]
    pub queries: Vec<String>,
    /// A question about the video that is answered in words, in the same look.
    #[cozy(max_length = 4096)]
    pub also: Option<String>,
    /// Look only from this second on. Less than 0 counts from the end: -2 is the last two seconds.
    pub from_s: Option<f64>,
}

/// Each is made for every request.
const fn call(package: &'static str, function: &'static str, gpu: bool) -> CallSpec {
    CallSpec {
        package,
        function,
        accelerator: Some(gpu),
        needs: Some("true"),
        gpus: &[],
        models: &[],
    }
}
const ASK: CallSpec = call("qwen4", "ask", true);
const IMAGE: CallSpec = call("qwen-image-2", "image", true);
const CROP: CallSpec = call("character", "crop", false);
const FRAMES: CallSpec = call("character", "frames", false);
const CUT_OUT: CallSpec = call("birefnet", "remove_background", true);
const FOUND: &str = r#"{"fields":[{"name":"pictures","type":{"list":{"asset":"image"}}},{"name":"of","type":{"list":"int"}}]}"#;
const FRAME: &str = r#"{"fields":[{"name":"pictures","type":{"list":{"asset":"image"}}},{"name":"of","type":{"list":"int"}},{"name":"at_s","type":{"list":"float"}},{"name":"why","type":{"list":"str"}},{"name":"answer","type":"str"}]}"#;
const PICTURES: &str = r#"{"fields":[{"name":"frames","type":{"list":{"asset":"image"}}}]}"#;
const SHEETS: &str = r#"{"fields":[{"name":"body","type":{"asset":"image"}},{"name":"face","type":{"asset":"image"}},{"name":"description","type":"str"}]}"#;
const PICTURE: &str = r#"{"fields":[{"name":"image","type":{"asset":"image"}}]}"#;
const ENTRIES: &[EntrypointSpec] = &[
    entrypoint_spec::<PrepareInput>(OutputKind::Multi)
        .with_module("character")
        .with_accelerator(false)
        .with_calls(&[ASK, IMAGE, CROP])
        .with_result_json(SHEETS),
    entrypoint_spec::<FindInVideoInput>(OutputKind::Multi)
        .with_module("character")
        .with_accelerator(false)
        .with_calls(&[ASK, FRAMES, CROP, CUT_OUT])
        .with_result_json(FOUND),
    entrypoint_spec::<FindFrameInput>(OutputKind::Multi)
        .with_module("character")
        .with_accelerator(false)
        .with_calls(&[ASK, FRAMES])
        .with_result_json(FRAME),
    entrypoint_spec::<FramesInput>(OutputKind::Multi)
        .with_module("character")
        .with_accelerator(false)
        .with_result_json(PICTURES),
    entrypoint_spec::<LookInput>(OutputKind::Image)
        .with_module("character")
        .with_accelerator(false)
        .with_calls(&[IMAGE, CROP])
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
    title: "Character",
    summary: "Prepare character sheets and alternative Looks from still images, and find stills of somebody, or any moment, in a video.",
    runtime: RuntimeKind::Strassen,
    family: "character",
    application: "character:app",
    entrypoints: ENTRIES,
    slots: &[],
    parallel_degrees: &[1],
    canvas: None,
    prompting: PromptingSpec::NONE,
    prompt_guide: None,
    recipes: &[],
    retired_fields: &[],
    capabilities: cozy_plugin_spec::EntrypointCapabilities::UTILITY,
};
