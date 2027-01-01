//! What the person in a clip does, as Qwen4 tells it from some of its frames (cr-804). H3 left out a movement that the words didn't name.
use std::{collections::BTreeSet, ops::Range, path::Path};

use serde_json::{Map, Value, json};
use strassen::prelude::*;
use strassen_media::Mp4Reader;
use strassen_model::child_call::spool_child_bytes;

use crate::SavedChildFile;

/// As many pictures as Qwen4 takes in one question, and their longer side.
const LOOKED_AT: usize = 16;
const SIDE: u32 = 672;

const ASKED: &str = "Say what the person who is replaced does in the film: every movement in its order, from the first second to the last. Which way they turn and walk, as seen in the picture; \
    when they bend, kneel, sit down or get up; what their arms and hands do; what they touch, lift, carry and put down; how they end. Of a thing they go to or around, say on which side of it they are: \
    before it, behind it, left or right of it. Look at each picture for that, and leave out what you can't see. Of anybody else only what the two do with each other. Say \"the performer\" for them, and nothing of \
    their looks or clothes, of the room, the light or the camera. Short sentences in the present tense, without seconds or numbers of pictures.";

/// The frames of a part as it's written behind its clip's digest, `frames 48-120` (`compile_project_bundle`). None: the whole clip.
pub(crate) fn part(asset: &str) -> Option<Range<usize>> {
    let (from, to) = asset.split_once(" frames ")?.1.split_once('-')?;
    let until = if to.is_empty() { usize::MAX } else { to.parse().ok()? };
    Some(from.parse().ok()?..until)
}

/// `LOOKED_AT` of the frames `of` a clip that has `count`, in the middle of equal parts.
fn spread(count: usize, of: Option<Range<usize>>) -> BTreeSet<usize> {
    let of = of.map(|of| of.start..of.end.min(count)).filter(|of| !of.is_empty()).unwrap_or(0..count);
    (0..LOOKED_AT).map(|n| of.start + of.len() * (2 * n + 1) / (2 * LOOKED_AT)).collect()
}

/// The question about the clip at `path`, for an edit that `wish` asks for, and the pictures that go with it.
pub(crate) fn asked(req: &Request<'_>, path: &Path, of: Option<Range<usize>>, wish: &str) -> std::result::Result<(Map<String, Value>, Vec<SavedChildFile>), String> {
    let times = Mp4Reader::video_frame_times(path).map_err(|e| e.to_string())?;
    let shown = spread(times.len(), of);
    let read = Mp4Reader::read_video_frames_at(path, &shown).map_err(|e| e.to_string())?;
    let mut saved = vec![];
    for rgb in (0..read.frame_count).filter_map(|n| read.frame(n)) {
        let rgba = rgb.chunks_exact(3).flat_map(|dot| [dot[0], dot[1], dot[2], 255]).collect();
        let (width, height, small) = strassen_media::fit_resize_rgba8_lanczos(rgba, read.width, read.height, SIDE).map_err(|e| e.to_string())?;
        let png = strassen_media::encode_png_rgba_auto(&small, width, height).map_err(|e| e.to_string())?;
        saved.push(spool_child_bytes(req, &png, "image/png").map_err(|e| e.to_string())?);
    }
    let first = shown.first().map_or(0.0, |frame| times[*frame]);
    let seconds: Vec<f64> = shown.iter().map(|frame| times[*frame] - first).collect();
    let images: Vec<&str> = saved.iter().map(|picture| picture.digest.as_str()).collect();
    let mut payload = Map::from_iter([
        ("images".into(), json!(images)),
        ("prompt".into(), json!(question(&seconds, wish))),
        ("thinking".into(), json!(false)),
        ("max_tokens".into(), json!(600)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    Ok((payload, saved))
}

fn question(seconds: &[f64], wish: &str) -> String {
    let shown: Vec<String> = seconds.iter().enumerate().map(|(n, at)| format!("{}: {at:.1} s <__media__>", n + 1)).collect();
    format!("These {} pictures are from one film, in order, each with its second:\n{}\nThe film is to be made once more with somebody else in it: \"{}\"\n{ASKED}", seconds.len(), shown.join("\n"), wish.replace("<__media__>", ""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trimmed_clip_is_looked_at_where_it_was_trimmed() {
        let digest = format!("sha256:{}", "a".repeat(64));
        assert_eq!((part(&digest), part(&format!("{digest} frames 48-120"))), (None, Some(48..120)));
        let all: Vec<usize> = spread(362, None).into_iter().collect();
        assert_eq!((all.len(), all[0], all[15]), (16, 11, 350));
        let some = spread(362, part(&format!("{digest} frames 48-")));
        assert!(some.len() == 16 && some.iter().all(|frame| (48..362).contains(frame)));
        assert_eq!(spread(5, None).len(), 5, "each frame once");
    }
}
