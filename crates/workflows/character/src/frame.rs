//! A whole frame of a video that shows what somebody asks for in plain words, or none (`cr-580`). Qwen4 looks at small numbered frames and names one.
use super::{FRAMES, invalid};
use cozy_model_catalog::models::{character::{FindFrameInput, FramesInput}, qwen4::AskInput};
use cozy_plugin_spec::{MediaKind, ModelInputs as _, StagedMedia};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::Path};
use strassen::prelude::*;
use strassen_media::{Mp4Reader, RoundingMode, letters::glyph_5x7, resize_lanczos3_rgb8};

/// How many frames are looked at, and their longer side.
const LOOKED_AT: usize = 16;
const SIDE: u32 = 672;
/// The most seconds that are looked at in one go. In a longer video what's asked for lies between two of the frames too often.
const PART: f64 = 16.0;
/// How many, at the video's own size, where the first look says that it may be there.
const CLOSER: usize = 8;
/// The most characters and tokens of the answer to `also`. Cut off by its tokens, the whole reply would be lost.
const ALSO: (usize, usize) = (2400, 1024);

const RULES: &str = "Look at all of them first. The picture has to show really what's asked for. If none does, answer 0: that is a good answer, and the nearest thing is a wrong one. \
    If the first or the last moment is asked for, take the first or the last picture that shows it. Otherwise take the one that shows it best. \
    Words such as best, large, whole, sharp or uncovered say which of several to prefer: the best there is counts, though it isn't perfect.\n\
    `because`: one sentence on what is seen that answers it, or what is missing. `picture`: its number, or 0. `shows`: what that picture shows of it, or what is missing in the video, in one sentence for somebody who doesn't know these numbers. \
    `closer`: 0; only if it may be there but too small, or too short between two pictures, to be told from these, the number of the picture nearest to it.";

#[derive(Debug, Clone, Default, Serialize, Deserialize, WireSchema)]
pub struct Frame {
    pub pictures: Vec<Image>,
    /// Which query each answers, from 0, and its second of the video. A query that nothing shows isn't there.
    pub of: Vec<i64>,
    pub at_s: Vec<f64>,
    /// For each query, what is seen that answers it, or what is missing.
    pub why: Vec<String>,
    /// To `also`.
    pub answer: String,
}

/// It begins with why, `because`, which makes for a better choice and is read by nobody.
#[derive(Debug, Deserialize)]
struct Answer {
    closer: usize,
    picture: usize,
    shows: String,
}

#[derive(Debug, Deserialize)]
struct Answers {
    #[serde(default)]
    also: String,
    #[serde(default)]
    answers: Vec<Answer>,
}

/// The numbers of `count` frames, spread over the seconds from `from` until `until` of a video whose frames are shown at `times`.
fn spread(times: &[f64], from: f64, until: f64, count: usize) -> Vec<usize> {
    let at = |n: usize| from + (until - from) * (n as f64 + 0.5) / count as f64;
    (0..count).map(|n| times.partition_point(|time| *time <= at(n)).saturating_sub(1)).collect::<BTreeSet<_>>().into_iter().collect()
}

fn question(at_s: &[f64], ends: f64, queries: &[&str], also: Option<&str>) -> String {
    let seconds: Vec<String> = at_s.iter().enumerate().map(|(n, at)| format!("{}: {at:.1}", n + 1)).collect();
    let asked: Vec<String> = queries.iter().enumerate().map(|(n, query)| format!("{}. {query}", n + 1)).collect();
    let video = format!("These {} pictures are from one video of {ends:.1} seconds, in order, each with its number in its upper left corner. Their seconds: {}.\n", at_s.len(), seconds.join(", "));
    if let Some(also) = also.filter(|_| queries.is_empty()) {
        return format!("{video}Look at all of them first. Then answer this, in `also`: {also}");
    }
    let also = also.map(|also| format!("\nAlso answer this, in `also`: {also}")).unwrap_or_default();
    format!("{video}For each of the following, which one picture shows it? Answer each for itself, in this order.\n{}\n{RULES}{also}", asked.join("\n"))
}

fn schema(pictures: usize, queries: usize, also: bool) -> Value {
    let number = json!({"type": "integer", "minimum": 0, "maximum": pictures});
    let one = json!({"type": "object", "required": ["because", "closer", "picture", "shows"], "additionalProperties": false,
        "properties": {"because": {"type": "string", "maxLength": 240}, "closer": number, "picture": number, "shows": {"type": "string", "maxLength": 240}}});
    let mut fields = json!({});
    let mut needed = vec![];
    if queries > 0 {
        fields["answers"] = json!({"type": "array", "minItems": queries, "maxItems": queries, "items": one});
        needed.push("answers");
    }
    if also {
        fields["also"] = json!({"type": "string", "maxLength": ALSO.0});
        needed.push("also");
    }
    json!({"type": "object", "required": needed, "additionalProperties": false, "properties": fields})
}

/// What Qwen4 says of `queries` when it's shown `shown` of the video, frames by their numbers.
async fn look(req: &mut Request<'_>, video: &StagedMedia, times: &[f64], shown: &[usize], side: Option<u32>, queries: &[&str], also: Option<&str>) -> Result<Answers> {
    let at_s: Vec<f64> = shown.iter().map(|n| times[*n]).collect();
    let digest = strassen_model::staged_media_digest(video);
    let video = StagedMedia::with_kind(digest, MediaKind::Video).map_err(invalid)?;
    let frames = req.spawn(FRAMES, FramesInput { video, at_s: at_s.clone(), side, numbered: Some(true) }).await?.frames;
    let mut input = AskInput::from_wire_value(json!({
        "images": frames.iter().map(Image::staged_ref).collect::<Vec<_>>(),
        "prompt": question(&at_s, times.last().copied().unwrap_or_default(), queries, also),
        "temperature": 0.0, "thinking": false, "max_tokens": 240 * queries.len() + also.map_or(0, |_| ALSO.1),
    })).map_err(invalid)?;
    input.schema = Some(schema(at_s.len(), queries.len(), also.is_some()));
    let reply = req.spawn(qwen_lm::qwen4_ops::ASK, input).await?;
    let answers: Option<Answers> = reply.texts.first().and_then(|text| serde_json::from_str(text).ok());
    answers.filter(|said| said.answers.len() == queries.len()).ok_or_else(|| invalid("The vision model's answer about the video can't be read. Try again."))
}

/// What `queries` find from second `from` until `until`: for each a frame, or none, and what's seen in it or missing. And the answer to `also`.
async fn part(req: &mut Request<'_>, video: &StagedMedia, times: &[f64], (from, until): (f64, f64), queries: &[&str], also: Option<&str>) -> Result<(Vec<(Option<usize>, String)>, String)> {
    let shown = spread(times, from, until, LOOKED_AT);
    let said = look(req, video, times, &shown, Some(SIDE), queries, also).await?;
    let mut found = vec![];
    for (query, one) in queries.iter().zip(said.answers) {
        let mut seen = (picture(&shown, one.picture), one.shows);
        if seen.0.is_none() && one.closer > 0 {
            req.stage("Looking closer");
            // Between the pictures before and after it.
            let at = one.closer.min(shown.len()) - 1;
            let edge = |at: Option<&usize>, else_at: f64| at.map_or(else_at, |n| times[*n]);
            let (after, before) = (edge(at.checked_sub(1).and_then(|at| shown.get(at)), from), edge(shown.get(at + 1), until));
            let near = spread(times, after, before, CLOSER);
            if let Some(closer) = look(req, video, times, &near, None, &[query], None).await?.answers.pop() {
                seen = (picture(&near, closer.picture), closer.shows);
            }
        }
        found.push(seen);
    }
    Ok((found, said.also))
}

/// The frame that has `number` among those `shown`. None: 0.
fn picture(shown: &[usize], number: usize) -> Option<usize> {
    number.checked_sub(1).and_then(|at| shown.get(at)).copied()
}

/// The seconds from `from` until `ends` in parts of the same length, none longer than `PART`.
fn parts(from: f64, ends: f64) -> Vec<(f64, f64)> {
    let count = ((ends - from) / PART).ceil().max(1.0) as usize;
    let at = |n: usize| from + (ends - from) * n as f64 / count as f64;
    (0..count).map(|n| (at(n), at(n + 1))).collect()
}

pub(super) async fn find(req: &mut Request<'_>, input: FindFrameInput) -> Result<Frame> {
    let queries: Vec<&str> = input.queries.iter().map(|query| query.trim()).collect();
    let also = input.also.as_deref().map(str::trim).filter(|also| !also.is_empty());
    if queries.iter().any(|query| query.is_empty()) || queries.is_empty() && also.is_none() {
        return Err(invalid("Say what the frame is to show."));
    }
    let path = input.video.resolved().and_then(|video| video.path()).ok_or_else(|| invalid("The video isn't here."))?.to_path_buf();
    let times = Mp4Reader::video_frame_times(&path).map_err(invalid)?;
    let ends = times.last().map_or(0.0, |last| last + 1e-3);
    let from = input.from_s.map_or(0.0, |from| if from < 0.0 { (ends + from).max(0.0) } else { from });
    if from >= ends {
        return Err(invalid("The video has nothing from that second on."));
    }
    req.stage("Looking through the video");
    let (mut seen, mut answers) = (vec![vec![]; queries.len()], vec![]);
    let parts = parts(from, ends);
    for seconds in &parts {
        let (each, answer) = part(req, &input.video, &times, *seconds, &queries, also).await?;
        seen.iter_mut().zip(each).for_each(|(seen, one)| seen.push(one));
        // Of several, each says which seconds it's of.
        answers.push(if parts.len() > 1 && !answer.is_empty() { format!("From {:.0} to {:.0} s: {answer}", seconds.0, seconds.1) } else { answer });
    }
    let mut found = Frame { answer: answers.join("\n").trim().to_owned(), ..Default::default() };
    let mut chosen = vec![];
    for (of, each) in seen.into_iter().enumerate() {
        let mut why = each.first().map(|(_, why)| why.clone()).unwrap_or_default();
        let mut there: Vec<(usize, String)> = each.into_iter().filter_map(|(frame, why)| Some((frame?, why))).collect();
        there.dedup_by_key(|(frame, _)| *frame);
        // Each part has its own: they're looked at beside each other, for the first, the last or the best of them.
        while there.len() > 1 {
            let mut left = vec![];
            for some in there.chunks(LOOKED_AT) {
                let shown: Vec<usize> = some.iter().map(|(frame, _)| *frame).collect();
                let Some(one) = look(req, &input.video, &times, &shown, Some(SIDE), &queries[of..=of], None).await?.answers.pop() else { continue };
                why = one.shows;
                left.extend(picture(&shown, one.picture).map(|frame| (frame, why.clone())));
            }
            there = left;
        }
        if let Some((frame, shows)) = there.pop() {
            why = shows;
            chosen.push(frame);
            found.of.push(of as i64);
            found.at_s.push(times[frame]);
        }
        found.why.push(why);
    }
    for picture in pictures(&path, &chosen)? {
        found.pictures.push(req.image_from_host(picture, &ImageEncode::png()).await?);
    }
    Ok(found)
}

/// The frames of `path` with these numbers, whole, one for each.
fn pictures(path: &Path, frames: &[usize]) -> Result<Vec<HostImage>> {
    let each: BTreeSet<usize> = frames.iter().copied().collect();
    if each.is_empty() {
        return Ok(vec![]);
    }
    let read = Mp4Reader::read_video_frames_at(path, &each).map_err(invalid)?;
    let of = |frame: &usize| each.iter().position(|one| one == frame).and_then(|at| read.frame(at)).ok_or_else(|| invalid("The video can't be read at that second."));
    frames.iter().map(|frame| HostImage::from_rgb8(read.width, read.height, of(frame)?.to_vec())).collect()
}

/// `rgb` with its longer side scaled down to `side`.
pub(super) fn smaller(width: u32, height: u32, rgb: Vec<u8>, side: u32) -> Result<(u32, u32, Vec<u8>)> {
    let longer = width.max(height);
    if longer <= side { return Ok((width, height, rgb)) }
    let scaled = |one: u32| (f64::from(one) * f64::from(side) / f64::from(longer)).round().max(1.0) as u32;
    let (w, h) = (scaled(width), scaled(height));
    let scaled = resize_lanczos3_rgb8(&rgb, width as usize, height as usize, w as usize, h as usize, RoundingMode::TiesToEven).map_err(invalid)?;
    Ok((w, h, scaled))
}

/// Writes `number` into the upper left corner of a picture, white on black.
pub(super) fn number(width: u32, height: u32, rgb: &mut [u8], number: usize) {
    let digits: Vec<[u8; 7]> = number.to_string().chars().map(glyph_5x7).collect();
    let (width, height, dot) = (width as usize, height as usize, (width.max(height) as usize).div_ceil(150));
    let white = |column: usize, line: usize| {
        let (Some(column), Some(line)) = (column.checked_sub(1), line.checked_sub(1)) else { return false };
        line < 7 && column % 6 < 5 && digits.get(column / 6).is_some_and(|digit| digit[line] >> (4 - column % 6) & 1 == 1)
    };
    for line in 0..(9 * dot).min(height) {
        for column in 0..((6 * digits.len() + 1) * dot).min(width) {
            let at = 3 * (line * width + column);
            rgb[at..at + 3].fill(if white(column / dot, line / dot) { 255 } else { 0 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_spread_over_the_seconds_asked_for() {
        let times: Vec<f64> = (0..124).map(|n| f64::from(n) / 24.0).collect();
        let all = spread(&times, 0.0, 124.0 / 24.0, LOOKED_AT);
        assert_eq!((all.len(), all[0], all[15]), (16, 3, 120));
        let last = spread(&times, 3.2, 124.0 / 24.0, LOOKED_AT);
        assert!(last.len() == 16 && last[15] == 122 && last.iter().all(|n| times[*n] >= 3.1), "{last:?}");
        assert_eq!(spread(&times, 1.0, 1.1, CLOSER), [24, 25, 26], "each frame once");
    }

    #[test]
    fn a_long_video_is_looked_at_in_parts() {
        assert_eq!(parts(0.0, 15.1), [(0.0, 15.1)]);
        assert_eq!(parts(20.0, 60.0), [(20.0, 20.0 + 40.0 / 3.0), (20.0 + 40.0 / 3.0, 20.0 + 80.0 / 3.0), (20.0 + 80.0 / 3.0, 60.0)]);
        assert_eq!(parts(0.0, 60.4).len(), 4);
    }

    #[test]
    fn a_picture_has_its_number_in_its_corner() {
        let mut rgb = vec![128u8; 672 * 384 * 3];
        number(672, 384, &mut rgb, 14);
        let at = |x: usize, y: usize| rgb[3 * (y * 672 + x)];
        // A dot is five pixels: the 1 has its foot in the seventh line, the 4 its bar in the fifth.
        assert_eq!((at(0, 0), at(12, 36), at(37, 27), at(64, 44)), (0, 255, 255, 0));
        assert_eq!((at(66, 10), at(10, 46)), (128, 128));
        let (width, height, small) = smaller(1344, 768, vec![9; 1344 * 768 * 3], SIDE).unwrap();
        assert_eq!((width, height, small.len(), small[0]), (672, 384, 672 * 384 * 3, 9));
    }
}
