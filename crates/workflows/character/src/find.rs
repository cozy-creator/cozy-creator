//! Stills of somebody, or of a place, out of a video: what shows a video model who comes back into the picture (`cl-1580`).
use super::{CROP, CropRect, FRAMES, ask, frame, invalid};
use cozy_model_catalog::models::{
    birefnet::RemoveBackgroundInput,
    character::{CropInput, FindInVideoInput, FramesInput},
};
use cozy_plugin_spec::{MediaKind, ModelInputs as _, StagedMedia};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use strassen::prelude::*;

/// As many pictures as the language model takes in one question.
const MOST: usize = 16;
/// The side of a head and shoulders, in pixels.
const SIDE: u32 = 768;
/// How much of a picture's width a place needs that nobody is in.
const ENOUGH: f64 = 0.25;

#[derive(Debug, Clone, Default, Serialize, Deserialize, WireSchema)]
pub struct Found {
    /// Head and shoulders on white, or a part of the place without anybody in it.
    pub pictures: Vec<Image>,
    /// Whom each shows, by their number in `look_for`, from 0. Who wasn't found isn't there.
    pub of: Vec<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, WireSchema)]
pub struct Frames {
    pub frames: Vec<Image>,
}

#[derive(Debug, Clone, Deserialize)]
struct Look {
    looks: String,
    #[serde(default)]
    place: bool,
    from_s: f64,
    until_s: f64,
}

#[derive(Deserialize)]
struct Chosen {
    pictures: Vec<usize>,
}

#[derive(Deserialize)]
struct Head {
    #[serde(rename = "in_the_picture")]
    there: bool,
    head_and_shoulders: [f64; 4],
}

#[derive(Deserialize)]
struct Bodies {
    bodies: Vec<[f64; 4]>,
}

fn rectangle() -> Value {
    json!({"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "integer", "minimum": 0, "maximum": 1000}})
}

fn record(fields: Value) -> Value {
    let names: Vec<&String> = fields.as_object().into_iter().flat_map(|fields| fields.keys()).collect();
    json!({"type": "object", "required": names, "additionalProperties": false, "properties": fields})
}

/// `MOST` moments at most, two a second at most, spread over the seconds in which something of `look` is to be found.
fn moments(look: &[Look]) -> Vec<f64> {
    let mut spans: Vec<(f64, f64)> = look.iter().map(|one| (one.from_s.max(0.0), one.until_s)).filter(|(from, until)| until > from).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut whole: Vec<(f64, f64)> = vec![];
    for (from, until) in spans {
        match whole.last_mut().filter(|last| from <= last.1) {
            Some(last) => last.1 = last.1.max(until),
            None => whole.push((from, until)),
        }
    }
    let seconds: f64 = whole.iter().map(|(from, until)| until - from).sum();
    let count = ((seconds * 2.0).ceil() as usize).min(MOST);
    (0..count).filter_map(|n| {
        let mut at = seconds * (n as f64 + 0.5) / count as f64;
        whole.iter().find_map(|(from, until)| if at < until - from { Some(from + at) } else { at -= until - from; None })
    }).collect()
}

fn choice(look: &[Look], count: usize) -> String {
    let asked: Vec<String> = look.iter().enumerate().map(|(n, one)| match one.place {
        true => format!("{}. A place: {}", n + 1, one.looks),
        false => format!("{}. Somebody: {}", n + 1, one.looks),
    }).collect();
    format!(
        "These {count} pictures are from one video, in order, numbered from 1. For each of the following choose one picture.\n{}\n\
         For somebody: the picture that a stranger would know them by best: their face large, sharp, well lit, turned to the camera and with nothing before it. \
         For a place: the picture that shows the most of it with the fewest people and animals in it. \
         0 if no picture shows them. Do not take somebody else for them. Answer with one number for each, in the same order.",
        asked.join("\n")
    )
}

/// The square around `bounds`, of 1000 each way, with a little room, inside a picture of `width` by `height`. None: too small to be known by.
fn square(width: u32, height: u32, [left, top, right, bottom]: [f64; 4]) -> Option<CropRect> {
    let (w, h) = (f64::from(width), f64::from(height));
    let (left, top, right, bottom) = (left * w / 1000.0, top * h / 1000.0, right * w / 1000.0, bottom * h / 1000.0);
    if right - left < 48.0 || bottom - top < 48.0 { return None }
    let side = ((right - left).max(bottom - top) * 1.1).min(w).min(h).floor();
    let within = |middle: f64, most: f64| (middle - side / 2.0).clamp(0.0, most - side).floor() as u32;
    // Its lower edge stays where it is: the room is for the hair.
    let y = (bottom - side).clamp(0.0, h - side).floor() as u32;
    Some(CropRect { x: within(f64::midpoint(left, right), w), y, width: side as u32, height: side as u32 })
}

/// The widest part of a picture of `width` by `height`, as high as it is, that none of `bodies` is in. None: it's too narrow to show a place.
fn empty(width: u32, height: u32, bodies: &[[f64; 4]]) -> Option<CropRect> {
    let mut taken: Vec<(f64, f64)> = bodies.iter().map(|[left, _, right, _]| (left.min(*right) - 10.0, left.max(*right) + 10.0)).collect();
    taken.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut at, mut widest) = (0.0, (0.0, 0.0));
    for (left, right) in taken.into_iter().chain([(1000.0, 1000.0)]) {
        if left - at > widest.1 - widest.0 { widest = (at, left) }
        at = at.max(right);
    }
    let (left, right) = widest;
    let pixels = |at: f64| (at * f64::from(width) / 1000.0) as u32;
    (right - left >= ENOUGH * 1000.0).then(|| CropRect { x: pixels(left), y: 0, width: pixels(right) - pixels(left), height })
}

fn answer<T: serde::de::DeserializeOwned>(text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|_| invalid("The vision model's answer about the video can't be read. Try again."))
}

pub(super) async fn find(req: &mut Request<'_>, input: FindInVideoInput) -> Result<Found> {
    let look: Vec<Look> = input.look_for.iter().map(|one| serde_json::from_value(one.clone()).map_err(invalid)).collect::<Result<_>>()?;
    let at_s = moments(&look);
    if at_s.is_empty() {
        return Err(invalid("Say from which second until which to look."));
    }
    req.stage("Looking through the video");
    let video = StagedMedia::with_kind(strassen_model::staged_media_digest(&input.video), MediaKind::Video).map_err(invalid)?;
    let Frames { frames } = req.spawn(FRAMES, FramesInput { video, at_s, side: None, numbered: None }).await?;
    let ids: Vec<String> = frames.iter().map(Image::staged_ref).collect();
    let number = json!({"type": "integer", "minimum": 0, "maximum": frames.len()});
    let schema = record(json!({"pictures": {"type": "array", "minItems": look.len(), "maxItems": look.len(), "items": number}}));
    let chosen: Chosen = answer(&ask(req, &ids, &choice(&look, frames.len()), Some(schema)).await?)?;
    // All questions first: what cuts out may need the memory that the language model is in.
    let (mut heads, mut places) = (vec![], vec![]);
    for (n, (one, picture)) in look.iter().zip(&chosen.pictures).enumerate() {
        let Some(frame) = picture.checked_sub(1).and_then(|at| frames.get(at)) else { continue };
        let (width, height) = (frame.width(), frame.height());
        if one.place {
            let schema = record(json!({"bodies": {"type": "array", "maxItems": 12, "items": rectangle()}}));
            let Bodies { bodies } = answer(&ask(req, &[frame.staged_ref()], BODIES, Some(schema)).await?)?;
            places.extend(empty(width, height, &bodies).map(|part| (n, frame, part)));
        } else {
            let schema = record(json!({"in_the_picture": {"type": "boolean"}, "head_and_shoulders": rectangle()}));
            let head: Head = answer(&ask(req, &[frame.staged_ref()], &format!("{HEAD}{}", one.looks), Some(schema)).await?)?;
            heads.extend(square(width, height, head.head_and_shoulders).filter(|_| head.there).map(|part| (n, frame, part)));
        }
    }
    req.stage("Cutting them out");
    let mut found = Found::default();
    let mut keep = |n: usize, picture: Image| {
        found.pictures.push(picture);
        found.of.push(n as i64);
    };
    for (n, frame, CropRect { x, y, width, height }) in places {
        let image = StagedMedia::new(frame.staged_ref()).map_err(invalid)?;
        keep(n, req.spawn(CROP, CropInput { image, x, y, width, height, side: None }).await?);
    }
    for (n, frame, CropRect { x, y, width, height }) in heads {
        let image = StagedMedia::new(frame.staged_ref()).map_err(invalid)?;
        let head = req.spawn(CROP, CropInput { image, x, y, width, height, side: Some(SIDE) }).await?;
        let cut = RemoveBackgroundInput::from_wire_value(json!({"image": head.staged_ref(), "output_mode": "white"})).map_err(invalid)?;
        keep(n, req.spawn(birefnet::REMOVE_BACKGROUND, cut).await?);
    }
    Ok(found)
}

/// The pictures that `video` shows at `at_s`.
pub(super) async fn frames(req: &mut Request<'_>, input: FramesInput) -> Result<Frames> {
    let path = input.video.resolved().and_then(|video| video.path()).ok_or_else(|| invalid("The video isn't here."))?;
    let times = strassen_media::Mp4Reader::video_frame_times(path).map_err(invalid)?;
    let numbers: BTreeSet<usize> = input.at_s.iter().map(|at| times.partition_point(|time| time <= at).saturating_sub(1)).collect();
    let shown = strassen_media::Mp4Reader::read_video_frames_at(path, &numbers).map_err(invalid)?;
    let mut frames = vec![];
    for n in 0..shown.frame_count {
        req.check_cancelled()?;
        let (mut width, mut height, mut rgb) = (shown.width, shown.height, shown.frame(n).unwrap_or_default().to_vec());
        if let Some(side) = input.side { (width, height, rgb) = frame::smaller(width, height, rgb, side)?; }
        if input.numbered == Some(true) { frame::number(width, height, &mut rgb, n + 1); }
        let picture = HostImage::from_rgb8(width, height, rgb)?;
        frames.push(req.image_from_host(picture, &ImageEncode::png()).await?);
    }
    Ok(Frames { frames })
}

const HEAD: &str = "Coordinates go from 0 to 1000 across the picture's width and height. If the one described below is in the picture, give the rectangle [left, top, right, bottom] around \
    their head and shoulders, from the top of their hair down to the upper chest, with both shoulders in it. Of an animal, the head and neck. If somebody else is in the picture, too, \
    go by the description. If the one described is not in it, say so and give [0, 0, 0, 0].\nThe one described: ";

const BODIES: &str = "Coordinates go from 0 to 1000 across the picture's width and height. Give a rectangle [left, top, right, bottom] around each person and each animal in the picture, \
    with everything of them that can be seen, also an arm at the edge. An empty list if there is nobody.";

#[cfg(test)]
mod tests {
    use super::*;

    fn look(from_s: f64, until_s: f64) -> Look {
        Look { looks: "a cat".into(), place: false, from_s, until_s }
    }

    #[test]
    fn it_looks_where_they_were_and_nowhere_else() {
        assert_eq!(moments(&[look(0.0, 1.0)]), [0.25, 0.75]);
        assert!(moments(&[look(5.0, 5.0)]).is_empty());
        let two = moments(&[look(24.0, 36.0), look(0.0, 12.0), look(6.0, 12.0)]);
        assert_eq!(two.len(), MOST);
        assert!(two.iter().all(|at| (0.0..12.0).contains(at) || (24.0..36.0).contains(at)), "{two:?}");
        assert_eq!(two.iter().filter(|at| **at < 12.0).count(), MOST / 2);
    }

    #[test]
    fn a_head_is_cut_out_as_a_square_inside_the_picture() {
        let inside = |rect: CropRect| assert!(rect.width == rect.height && rect.x + rect.width <= 1344 && rect.y + rect.height <= 768, "{rect:?}");
        let head = square(1344, 768, [400.0, 200.0, 600.0, 600.0]).unwrap();
        inside(head);
        assert!(head.x < 537 && head.x + head.width > 807 && head.y < 154 && head.y + head.height >= 460, "{head:?}");
        for bounds in [[0.0, 0.0, 300.0, 1000.0], [800.0, 700.0, 1000.0, 1000.0], [0.0, 0.0, 1000.0, 1000.0]] {
            inside(square(1344, 768, bounds).unwrap());
        }
        assert_eq!(square(1344, 768, [500.0, 500.0, 520.0, 540.0]), None);
        assert_eq!(square(1344, 768, [600.0, 500.0, 500.0, 900.0]), None);
    }

    #[test]
    fn a_place_is_shown_by_the_widest_part_that_nobody_is_in() {
        let part = |bodies: &[[f64; 4]]| empty(1000, 500, bodies).map(|part| (part.x, part.width, part.height));
        assert_eq!(part(&[]), Some((0, 1000, 500)));
        assert_eq!(part(&[[200.0, 300.0, 400.0, 1000.0]]), Some((410, 590, 500)));
        assert_eq!(part(&[[700.0, 0.0, 800.0, 9.0], [100.0, 0.0, 300.0, 9.0], [150.0, 0.0, 200.0, 9.0]]), Some((310, 380, 500)));
        assert_eq!(part(&[[200.0, 0.0, 780.0, 1000.0]]), None);
    }
}
