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

/// What to look for, from which second of the video until which, and what of it to give.
///
/// - `what`: a short name with one or two features, such as "robot" or "man in a striped apron". Several: a picture that shows them together.
///   Left out: what the language model calls the one that `looks` describes.
/// - `looks`: all that's known of them, to choose by if several fit the name.
/// - `give`: `head` and shoulders on white; `cut_out` whole, on white; `crop`; the `whole` picture; or `empty`, the widest part of it with
///   nobody in it. Left out: `head` without a name, `crop` of one thing, `whole` for several.
/// - `most`: so many finds, the best picture of each.
const LOOK_FOR: &str = r#"{"list":{"fields":[{"default":[],"name":"what","type":{"list":"str"},"wire":"optional"},{"name":"looks","type":"str","wire":"optional"},{"name":"give","type":{"literal":["head","cut_out","crop","whole","empty"]},"wire":"optional"},{"default":false,"name":"place","type":"bool","wire":"optional"},{"default":0.0,"name":"from_s","type":"float","wire":"optional"},{"name":"until_s","type":"float","wire":"optional"},{"default":1,"name":"most","type":"int","wire":"optional"}]}}"#;

#[derive(Debug, PartialEq, ModelInputs)]
#[cozy(
    entrypoint = "find_in_video",
    summary = "Find things, people and places in a video by a short name or a description, and get the best picture of each: a crop, cut out on white, head and shoulders, the whole picture, or a part of the place with nobody in it."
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
const SEGMENT: CallSpec = call("sam3", "segment", true);
/// Asked only about a description, and heads alone are cut out by hand.
const CHOOSE: CallSpec = CallSpec { needs: Some("request.look_for.exists(one, has(one.looks) && one.looks != null && one.looks != \"\" && !(has(one.give) && one.give != null ? one.give == \"empty\" : one.place))"), ..ASK };
const CUT_HEAD: CallSpec = CallSpec { needs: Some("request.look_for.exists(one, has(one.give) && one.give != null ? one.give == \"head\" : !one.place && size(one.what) == 0)"), ..CUT_OUT };
const FOUND: &str = r#"{"fields":[{"name":"pictures","type":{"list":{"asset":"image"}}},{"name":"of","type":{"list":"int"}},{"name":"at_s","type":{"list":"float"}},{"name":"scores","type":{"list":"float"}},{"name":"boxes","type":{"list":{"list":"float"}}}]}"#;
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
        .with_calls(&[CHOOSE, FRAMES, CROP, CUT_HEAD, SEGMENT])
        .with_result_json(FOUND),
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
    summary: "Prepare character sheets and alternative Looks from still images, and find stills of somebody in a video.",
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
