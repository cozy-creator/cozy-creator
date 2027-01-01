//! What the person in a clip does, as Qwen4 sees it in the film itself (cr-804): H3 left out a movement that its words didn't name. Shown
//! sixteen stills instead, or asked without a little thinking, Qwen4 took a full turn for a turn to the left.
use std::{ops::Range, path::{Path, PathBuf}};

use serde_json::{Map, Value, json};
use strassen::prelude::*;
use strassen_model::{SPOOL_DIR_RESOURCE_KEY, child_call::spool_child_bytes};

use crate::SavedChildFile;

/// The longer side of a part cut to be looked at.
const SIDE: u32 = 672;

const ASKED: &str = "The person who is replaced there is the performer.\n\
    Say what the performer does in it: every movement in its order, from the first second to the last. Which way they turn and walk, as seen in the picture, and how far they turn; \
    when they bend, kneel, sit down, climb, step over something or get up; what their arms and hands do; what they touch, lift, carry and put down; how they end. \
    If they come to a thing in their way, say whether they step over it, cross it or go along it, and on which side they pass it. Of a thing they go to, over or around, say on which side of it they are. \
    Say only what the pictures show. Of anybody else only what the two do with each other. Say \"the performer\" for them, and nothing of their looks or clothes, of the room, the light or the camera. \
    Short sentences in the present tense, without seconds or numbers of pictures.";

/// The frames of a part as it's written behind its clip's digest, `frames 48-120` (`compile_project_bundle`). None: the whole clip.
pub(crate) fn part(asset: &str) -> Option<Range<usize>> {
    let (from, to) = asset.split_once(" frames ")?.1.split_once('-')?;
    let until = if to.is_empty() { usize::MAX } else { to.parse().ok()? };
    Some(from.parse().ok()?..until)
}

/// The question about the clip `digest` at `path`, or a `part` of it, for an edit that `wish` asks for, and the file that was cut for it.
pub(crate) fn asked(req: &Request<'_>, digest: String, path: &Path, part: Option<Range<usize>>, wish: &str) -> std::result::Result<(Map<String, Value>, Vec<SavedChildFile>), String> {
    let (film, saved) = match part {
        None => (digest, vec![]),
        Some(part) => {
            // In the run's own folder, which is encrypted where its project is.
            let file = req.host_resource::<PathBuf>(SPOOL_DIR_RESOURCE_KEY).ok_or("the run has no folder of its own")?.join("part.mp4");
            let cut = strassen_media::cut_to_look_at(path, part, SIDE, &file).map_err(|e| e.to_string()).and_then(|()| std::fs::read(&file).map_err(|e| e.to_string()));
            let _ = std::fs::remove_file(&file);
            let cut = spool_child_bytes(req, &cut?, "video/mp4").map_err(|e| e.to_string())?;
            (cut.digest.clone(), vec![cut])
        }
    };
    let mut payload = Map::from_iter([
        ("videos".into(), json!([film])),
        ("prompt".into(), json!(format!("The film is to be made once more with somebody else in it: \"{}\" {ASKED}", wish.replace("<__media__>", "")))),
        ("thinking".into(), json!(true)),
        ("reasoning_effort".into(), json!("low")),
        ("max_tokens".into(), json!(3000)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    Ok((payload, saved))
}
