//! The best picture of a thing, somebody or a place out of a video (`cl-1580`, `cr-580`). SAM 3 says where they are in some pictures of
//! it, a few measures choose the best, and Qwen4 is asked only about a description: what the one described is called, and which one it is.
use super::{CROP, CropRect, FRAMES, ask, invalid};
use cozy_model_catalog::models::{
    birefnet::RemoveBackgroundInput,
    character::{CropInput, FindInVideoInput, FramesInput},
    sam3::SegmentInput,
};
use cozy_plugin_spec::{MediaKind, ModelInputs as _, StagedMedia};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use strassen::prelude::*;

/// As many pictures as SAM 3 takes in one call, how many a second are looked at if that's enough, and how many at least, though no more
/// than `CLOSEST` a second.
const MOST: usize = 64;
const LEAST: usize = 10;
const A_SECOND: f64 = 4.0 / 3.0;
const CLOSEST: f64 = 4.0;
/// As many as the language model takes in one question.
const SHOWN: usize = 16;
/// The side of a face that shows somebody as well as any larger one.
const FACE_SIDE: f64 = 128.0;
/// The side of a head and shoulders, in pixels. A picture that is larger than this gives H3 no more.
const SIDE: u32 = 768;
const LARGE: f64 = 384.0;
/// Of what is smaller, nobody could say what it is.
const SMALL: f64 = 48.0;
/// How much of a picture's width a place needs that nobody is in.
const ENOUGH: f64 = 0.25;
/// Whoever moves is still the same one in the next picture if this much of the two boxes is common.
const SAME: f64 = 0.3;
/// Above the first it's there, by SAM 3's makers.
const SURE: f64 = 0.5;
const UNSURE: f64 = 0.25;
const PERSON: &str = "person";
const ANIMAL: &str = "animal";
const FACE: &str = "face";

#[derive(Debug, Clone, Default, Serialize, Deserialize, WireSchema)]
pub struct Found {
    pub pictures: Vec<Image>,
    /// What each shows, by its number in `look_for`, from 0. What wasn't found isn't there.
    pub of: Vec<i64>,
    /// The second of the video it's from, how sure it is, and left, top, right and bottom of what was found there, in pixels.
    pub at_s: Vec<f64>,
    pub scores: Vec<f64>,
    pub boxes: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, WireSchema)]
pub struct Frames {
    pub frames: Vec<Image>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Give {
    Head,
    CutOut,
    Crop,
    Whole,
    Empty,
}

#[derive(Debug, Clone, Deserialize)]
struct Look {
    #[serde(default)]
    what: Vec<String>,
    looks: Option<String>,
    give: Option<Give>,
    #[serde(default)]
    place: bool,
    #[serde(default)]
    from_s: f64,
    until_s: Option<f64>,
    most: Option<usize>,
    /// It came as a description alone, and what it's called is the language model's word for it.
    #[serde(skip)]
    told: bool,
}

impl Look {
    fn give(&self) -> Give {
        match self.give {
            Some(give) => give,
            None if self.place => Give::Empty,
            None if self.what.is_empty() => Give::Head,
            // Several things are asked for to be seen together.
            None if self.what.len() > 1 => Give::Whole,
            None => Give::Crop,
        }
    }

    /// The names it's looked for by.
    fn names(&self) -> Vec<&str> {
        match self.give() == Give::Empty {
            true => vec![PERSON, ANIMAL],
            false => self.what.iter().map(|name| name.trim()).collect(),
        }
    }

    /// How sure SAM 3 has to be. Where nobody should be, somebody blurred counts too.
    fn sure(&self) -> f64 {
        if self.give() == Give::Empty { UNSURE } else { SURE }
    }

    /// Its seconds in a film of `ends`: less than 0 is before the film's end.
    fn of_film(&mut self, ends: f64) {
        if self.from_s < 0.0 { self.from_s = (ends + self.from_s).max(0.0) }
    }

    fn covers(&self, at: f64) -> bool {
        at >= self.from_s && self.until_s.is_none_or(|until| at < until)
    }
}

/// One thing in one picture: left, top, right and bottom in its pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hit {
    frame: usize,
    name: usize,
    bounds: [f64; 4],
    score: f64,
}

fn size([left, top, right, bottom]: [f64; 4]) -> [f64; 2] {
    [(right - left).max(0.0), (bottom - top).max(0.0)]
}

fn area(bounds: [f64; 4]) -> f64 {
    size(bounds).iter().product()
}

fn common(a: [f64; 4], b: [f64; 4]) -> f64 {
    area([a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])])
}

fn alike(a: [f64; 4], b: [f64; 4]) -> f64 {
    let both = common(a, b);
    both / (area(a) + area(b) - both).max(1.0)
}

/// `hits` by whom they show: those of one name whose boxes in neighbouring pictures lie on each other.
fn appearances(hits: &[Hit]) -> Vec<Vec<Hit>> {
    let mut all: Vec<Vec<Hit>> = vec![];
    let mut sorted = hits.to_vec();
    sorted.sort_by(|a, b| a.frame.cmp(&b.frame).then(b.score.total_cmp(&a.score)));
    for hit in sorted {
        let before = |one: &&mut Vec<Hit>| one.last().filter(|last| last.name == hit.name && last.frame + 1 == hit.frame).map_or(0.0, |last| alike(last.bounds, hit.bounds));
        match all.iter_mut().max_by(|a, b| before(a).total_cmp(&before(b))).filter(|one| before(one) >= SAME) {
            Some(one) => one.push(hit),
            None => all.push(vec![hit]),
        }
    }
    all
}

/// The pixels of a picture, as they're measured.
struct Pixels {
    width: usize,
    height: usize,
    grey: Vec<u8>,
}

impl Pixels {
    fn new(width: usize, height: usize, rgb: &[u8]) -> Self {
        let grey = rgb.chunks_exact(3).map(|p| (0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])).round() as u8).collect();
        Self { width, height, grey }
    }

    /// How sharp it is within `bounds`: how much neighbours differ, on a grid of the same number of points whatever its size.
    fn sharp(&self, [left, top, right, bottom]: [f64; 4]) -> f64 {
        const POINTS: usize = 128;
        let at = |i: usize, from: f64, to: f64, most: usize| (from + (to - from) * (i as f64 + 0.5) / POINTS as f64).clamp(1.0, most as f64 - 2.0) as usize;
        let mut sum = 0.0;
        for i in 0..POINTS {
            for j in 0..POINTS {
                let n = at(i, top, bottom, self.height) * self.width + at(j, left, right, self.width);
                let grey = |n: usize| f64::from(self.grey[n]);
                sum += (4.0 * grey(n) - grey(n - 1) - grey(n + 1) - grey(n - self.width) - grey(n + self.width)).powi(2);
            }
        }
        (sum / (POINTS * POINTS) as f64).sqrt()
    }

    /// Whether `bounds` keep clear of the picture's edges: a part of 4 for each edge they do.
    fn whole(&self, [left, top, right, bottom]: [f64; 4]) -> f64 {
        let (w, h) = (self.width as f64, self.height as f64);
        [left > 0.004 * w, top > 0.004 * h, right < 0.996 * w, bottom < 0.996 * h].iter().filter(|clear| **clear).count() as f64 / 4.0
    }
}

/// How large something is in a picture, 1 if it could be no better.
fn large(bounds: [f64; 4]) -> f64 {
    (area(bounds).sqrt() / LARGE).min(1.0)
}

/// How good a picture of it each of `one`'s hits is: large by `large`, whole, with nobody before it, and sharp beside its other pictures.
fn worth(one: &[Hit], all: &[Hit], pictures: &[Pixels], large: impl Fn(&Hit) -> f64) -> Vec<f64> {
    let sharp: Vec<f64> = one.iter().map(|hit| pictures[hit.frame].sharp(hit.bounds)).collect();
    let sharpest = sharp.iter().copied().fold(1e-6, f64::max);
    one.iter().zip(sharp).map(|(hit, sharp)| {
        let [width, height] = size(hit.bounds);
        if width.min(height) < SMALL { return 0.0 }
        // Another of its kind over it: which of the two is before the other, a box doesn't say.
        let over = all.iter().filter(|other| other.frame == hit.frame && other.name == hit.name && *other != hit).map(|other| common(other.bounds, hit.bounds) / area(hit.bounds)).fold(0.0, f64::max);
        hit.score * large(hit) * (0.5 + 0.5 * pictures[hit.frame].whole(hit.bounds)) * (1.0 - 0.5 * over.min(1.0)) * (sharp / sharpest).sqrt()
    }).collect()
}

/// The first `count` of `ranked` that aren't the very next picture to one before them, which shows nearly the same.
fn apart(ranked: &[(f64, Hit)], count: usize) -> Vec<(f64, Hit)> {
    let mut taken: Vec<(f64, Hit)> = vec![];
    for one in ranked {
        if taken.len() == count { break }
        if taken.iter().all(|held| held.1.frame.abs_diff(one.1.frame) > 1) { taken.push(*one) }
    }
    taken
}

/// `MOST` moments at most, `LEAST` at least, `A_SECOND` if that's between them, spread over the seconds in which something of `look` is to be found.
fn moments(look: &[Look], ends: f64) -> Vec<f64> {
    let mut spans: Vec<(f64, f64)> = look.iter().map(|one| (one.from_s.max(0.0), one.until_s.unwrap_or(ends).min(ends))).filter(|(from, until)| until > from).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut whole: Vec<(f64, f64)> = vec![];
    for (from, until) in spans {
        match whole.last_mut().filter(|last| from <= last.1) {
            Some(last) => last.1 = last.1.max(until),
            None => whole.push((from, until)),
        }
    }
    let seconds: f64 = whole.iter().map(|(from, until)| until - from).sum();
    let many = |a_second: f64| (seconds * a_second).ceil() as usize;
    let count = many(A_SECOND).max(LEAST).min(many(CLOSEST)).min(MOST);
    (0..count).filter_map(|n| {
        let mut at = seconds * (n as f64 + 0.5) / count as f64;
        whole.iter().find_map(|(from, until)| if at < until - from { Some(from + at) } else { at -= until - from; None })
    }).collect()
}

fn part(width: u32, height: u32, [left, top, right, bottom]: [f64; 4]) -> CropRect {
    let (left, top) = (left.clamp(0.0, f64::from(width) - 1.0) as u32, top.clamp(0.0, f64::from(height) - 1.0) as u32);
    CropRect { x: left, y: top, width: (right.ceil() as u32).clamp(left + 1, width) - left, height: (bottom.ceil() as u32).clamp(top + 1, height) - top }
}

/// `bounds` with a little room.
fn with_room(bounds: [f64; 4]) -> [f64; 4] {
    let room = 0.06 * size(bounds).into_iter().fold(0.0, f64::max);
    [bounds[0] - room, bounds[1] - room, bounds[2] + room, bounds[3] + room]
}

/// The square around somebody's head and shoulders in a picture of `width` by `height`: by their face, or else the upper part of them.
fn head(width: u32, height: u32, bounds: [f64; 4], face: Option<[f64; 4]>) -> CropRect {
    let (w, h) = (f64::from(width), f64::from(height));
    let (middle, top, side) = match face {
        Some(face) => {
            let [across, down] = size(face);
            let head = across.max(down);
            (f64::midpoint(face[0], face[2]), face[1] - 0.6 * head, 2.6 * head)
        }
        None => (f64::midpoint(bounds[0], bounds[2]), bounds[1], 1.1 * size(bounds)[0].min(size(bounds)[1])),
    };
    let side = side.min(w).min(h).floor();
    CropRect { x: (middle - side / 2.0).clamp(0.0, w - side) as u32, y: top.clamp(0.0, h - side) as u32, width: side as u32, height: side as u32 }
}

/// The widest part of a picture of `width` by `height`, as high as it is, that none of `bodies` is in. None: it's too narrow to show a place.
fn empty(width: u32, height: u32, bodies: &[[f64; 4]]) -> Option<CropRect> {
    let (all, room) = (f64::from(width), f64::from(width) / 100.0);
    let mut taken: Vec<(f64, f64)> = bodies.iter().map(|[left, _, right, _]| (left - room, right + room)).collect();
    taken.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut at, mut widest) = (0.0, (0.0, 0.0));
    for (left, right) in taken.into_iter().chain([(all, all)]) {
        if left - at > widest.1 - widest.0 { widest = (at, left) }
        at = at.max(right);
    }
    let (left, right) = widest;
    (right - left >= ENOUGH * all).then(|| CropRect { x: left as u32, y: 0, width: (right - left) as u32, height })
}

/// What is given of a look: the picture it's in, and which part of it.
struct Chosen {
    of: usize,
    frame: usize,
    bounds: [f64; 4],
    score: f64,
    name: usize,
    part: CropRect,
}

/// What a video's pictures show.
struct Seen {
    frames: Vec<Image>,
    at_s: Vec<f64>,
    pictures: Vec<Pixels>,
    names: Vec<String>,
    hits: Vec<Hit>,
}

impl Seen {
    /// Those that `look` asks for, in its seconds.
    fn of(&self, look: &Look) -> Vec<Hit> {
        let names = look.names();
        self.hits.iter().filter(|hit| hit.score > look.sure() && names.contains(&self.names[hit.name].as_str()) && look.covers(self.at_s[hit.frame])).copied().collect()
    }

    fn sides(&self, frame: usize) -> (u32, u32) {
        (self.frames[frame].width(), self.frames[frame].height())
    }

    /// The picture that shows a place best with nobody in it.
    fn empty(&self, of: usize, look: &Look) -> Option<Chosen> {
        let hits = self.of(look);
        let free = |frame: usize| {
            let (width, height) = self.sides(frame);
            let part = empty(width, height, &hits.iter().filter(|hit| hit.frame == frame).map(|hit| hit.bounds).collect::<Vec<_>>())?;
            let bounds = [part.x, part.y, part.x + part.width, part.y + part.height].map(f64::from);
            Some((f64::from(part.width) * self.pictures[frame].sharp(bounds).sqrt(), frame, part, bounds))
        };
        let best = (0..self.frames.len()).filter(|frame| look.covers(self.at_s[*frame])).filter_map(free).max_by(|a, b| a.0.total_cmp(&b.0));
        best.map(|(_, frame, part, bounds)| Chosen { of, frame, bounds, score: 1.0, name: 0, part })
    }

    /// The picture that shows the most of several things together, each whole.
    fn together(&self, of: usize, look: &Look) -> Option<Chosen> {
        let hits = self.of(look);
        // Of each name as a share of the most there is of it in one picture, so all three people count, and forty lemons no more than one kettle.
        let seen = |frame: usize, name: usize| hits.iter().filter(|hit| hit.frame == frame && hit.name == name).map(|hit| hit.score * self.pictures[frame].whole(hit.bounds)).sum::<f64>();
        let most: Vec<f64> = (0..self.names.len()).map(|name| (0..self.frames.len()).map(|frame| seen(frame, name)).fold(1e-6, f64::max)).collect();
        let shown = |frame: usize| {
            let here: Vec<&Hit> = hits.iter().filter(|hit| hit.frame == frame).collect();
            let names: BTreeSet<usize> = here.iter().map(|hit| hit.name).collect();
            let sum: f64 = names.iter().map(|name| seen(frame, *name) / most[*name]).sum();
            let first = here.first()?.bounds;
            let bounds = here.iter().fold(first, |a, hit| [a[0].min(hit.bounds[0]), a[1].min(hit.bounds[1]), a[2].max(hit.bounds[2]), a[3].max(hit.bounds[3])]);
            let (width, height) = self.sides(frame);
            let all = [0.0, 0.0, f64::from(width), f64::from(height)];
            // The sharper one of two that show as much.
            Some((sum + 0.1 * (self.pictures[frame].sharp(all) / 50.0).min(1.0), frame, bounds, sum / names.len() as f64))
        };
        let best = (0..self.frames.len()).filter_map(shown).max_by(|a, b| a.0.total_cmp(&b.0));
        best.map(|(_, frame, bounds, score)| {
            let (width, height) = self.sides(frame);
            let part = if look.give() == Give::Crop { part(width, height, with_room(bounds)) } else { CropRect { x: 0, y: 0, width, height } };
            Chosen { of, frame, bounds, score, name: 0, part }
        })
    }

    /// The best picture of each one that fits, the best first. Where the language model chooses, some more moments of whoever is seen well
    /// come before those who are far away: a measure doesn't see that somebody looks down or blinks.
    fn each(&self, look: &Look) -> Vec<(f64, Hit)> {
        let hits = self.of(look);
        let all = appearances(&hits);
        let of_each = if look.looks.is_some() { 6 } else { 1 };
        let mut best: Vec<(f64, (f64, Hit))> = all.iter().flat_map(|one| {
            // Somebody is known by their face, however little is seen of the rest.
            let large = |hit: &Hit| match look.give() {
                Give::Head => self.face(hit).map_or(0.0, |face| area(face).sqrt() / FACE_SIDE).clamp(0.3, 1.0),
                _ => large(hit.bounds),
            };
            let mut ranked: Vec<(f64, Hit)> = worth(one, &hits, &self.pictures, large).into_iter().zip(one).map(|(worth, hit)| (worth, *hit)).filter(|(worth, _)| *worth > 0.0).collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            apart(&ranked, of_each).into_iter().enumerate().map(|(nth, one)| (one.0 * 0.7f64.powi(nth as i32), one))
        }).collect();
        best.sort_by(|a, b| b.0.total_cmp(&a.0));
        best.into_iter().map(|(_, one)| one).collect()
    }

    /// The face of somebody: of those in their upper half the highest one. Whoever sits or stands before them has theirs lower.
    fn face(&self, hit: &Hit) -> Option<[f64; 4]> {
        let half = [hit.bounds[0], hit.bounds[1], hit.bounds[2], f64::midpoint(hit.bounds[1], hit.bounds[3])];
        let within = |face: &&Hit| face.score > SURE && face.frame == hit.frame && self.names[face.name] == FACE && common(face.bounds, half) > 0.6 * area(face.bounds);
        self.hits.iter().filter(within).min_by(|a, b| a.bounds[1].total_cmp(&b.bounds[1])).map(|face| face.bounds)
    }

    fn chosen(&self, of: usize, look: &Look, hit: &Hit) -> Chosen {
        let (width, height) = self.sides(hit.frame);
        let part = match look.give() {
            Give::Head => head(width, height, hit.bounds, self.face(hit)),
            Give::Whole | Give::Empty => CropRect { x: 0, y: 0, width, height },
            Give::Crop | Give::CutOut => part(width, height, with_room(hit.bounds)),
        };
        Chosen { of, frame: hit.frame, bounds: hit.bounds, score: hit.score, name: hit.name, part }
    }
}

/// What the one that `looks` describes is called: "robot", "horse".
async fn called(req: &mut Request<'_>, looks: &str) -> Result<String> {
    let question = format!("What is described here? Answer with the one or two plain words that anybody would point at it with: \"woman\", \"man\", \"dog\", \"robot\", \"red car\". No names, no ages.\n{looks}");
    let schema = json!({"type": "object", "required": ["name"], "additionalProperties": false, "properties": {"name": {"type": "string", "maxLength": 40}}});
    #[derive(Deserialize)]
    struct Answer {
        name: String,
    }
    let answer: Answer = serde_json::from_str(&ask(req, &[], &question, Some(schema)).await?).map_err(|_| invalid("The language model's answer about the video can't be read. Try again."))?;
    Ok(answer.name.trim().to_lowercase())
}

async fn see(req: &mut Request<'_>, input: &FindInVideoInput, look: &mut [Look]) -> Result<Seen> {
    let staged = strassen_model::staged_media_digest(&input.video);
    let path = input.video.resolved().and_then(|video| video.path()).ok_or_else(|| invalid("The video isn't here."))?;
    let times = strassen_media::Mp4Reader::video_frame_times(path).map_err(invalid)?;
    let ends = times.last().map_or(0.0, |last| last + 1e-3);
    look.iter_mut().for_each(|one| one.of_film(ends));
    let at_s = moments(look, ends);
    if at_s.is_empty() {
        return Err(invalid("The video has nothing in the seconds asked for."));
    }
    req.stage("Looking through the video");
    let video = StagedMedia::with_kind(staged, MediaKind::Video).map_err(invalid)?;
    let Frames { frames } = req.spawn(FRAMES, FramesInput { video, at_s: at_s.clone() }).await?;
    // Two moments that fall on one frame give one picture.
    let shown: BTreeSet<usize> = at_s.iter().map(|at| times.partition_point(|time| time <= at).saturating_sub(1)).collect();
    let at_s: Vec<f64> = shown.into_iter().map(|n| times[n]).collect();
    let mut names: Vec<String> = vec![];
    for name in look.iter().flat_map(Look::names).chain(look.iter().any(|one| one.give() == Give::Head).then_some(FACE)) {
        if !names.iter().any(|held| held == name) { names.push(name.to_owned()) }
    }
    if names.len() > 8 {
        return Err(invalid("At most eight different names can be looked for at once."));
    }
    let least = look.iter().map(Look::sure).fold(SURE, f64::min);
    let segment = json!({"images": frames.iter().map(Image::staged_ref).collect::<Vec<_>>(), "what": names, "outlines": false, "most": 50, "threshold": least});
    let found = req.spawn(sam3::SEGMENT, SegmentInput::from_wire_value(segment).map_err(invalid)?).await?;
    let hits = (0..found.scores.len()).filter_map(|n| {
        Some(Hit { frame: found.image[n] as usize, name: found.what[n] as usize, bounds: found.boxes[n].clone().try_into().ok()?, score: found.scores[n] })
    }).collect();
    let mut pictures = vec![];
    for frame in &frames {
        let picture = req.open_image(frame).await?;
        pictures.push(Pixels::new(picture.width() as usize, picture.height() as usize, &picture.to_rgb8()?));
    }
    Ok(Seen { frames, at_s, pictures, names, hits })
}

/// Which of `best` is the one that `looks` describes: of its good pictures, the one that the language model likes best. None: none of them.
async fn meant(req: &mut Request<'_>, seen: &Seen, best: &[(f64, Hit)], looks: &str, give: Give) -> Result<Option<usize>> {
    let mut shown = vec![];
    for (_, hit) in best.iter().take(SHOWN) {
        let (width, height) = seen.sides(hit.frame);
        let CropRect { x, y, width, height } = match give {
            Give::Head => head(width, height, hit.bounds, seen.face(hit)),
            _ => part(width, height, with_room(hit.bounds)),
        };
        let image = StagedMedia::new(seen.frames[hit.frame].staged_ref()).map_err(invalid)?;
        shown.push(req.spawn(CROP, CropInput { image, x, y, width, height, side: Some(width.max(height).min(SIDE)) }).await?.staged_ref());
    }
    let count = shown.len();
    let first = if give == Give::Head { "the one that shows their face best, turned to us, with open eyes and nothing before it" } else { "the one that shows most of them, with nothing before them" };
    let question = format!(
        "These {count} pictures are cut out of one video, numbered from 1, each around one of those in it, who is in its middle. Which are cut out around the one described here? \
         None, if that one isn't there. Do not take somebody else for them, nor whoever stands beside them. Put {first} first.\nThe one described: {looks}"
    );
    let number = json!({"type": "integer", "minimum": 1, "maximum": count});
    let schema = json!({"type": "object", "required": ["pictures"], "additionalProperties": false, "properties": {"pictures": {"type": "array", "items": number, "maxItems": count}}});
    #[derive(Deserialize)]
    struct Answer {
        pictures: Vec<usize>,
    }
    let answer: Answer = serde_json::from_str(&ask(req, &shown, &question, Some(schema)).await?).map_err(|_| invalid("The vision model's answer about the video can't be read. Try again."))?;
    Ok(liked(best, &answer.pictures))
}

/// The first of `pictures`, numbers of `best` from 1, that isn't much worse than another of them: from far away a face is seen too.
fn liked(best: &[(f64, Hit)], pictures: &[usize]) -> Option<usize> {
    let of_it = || pictures.iter().filter_map(|number| number.checked_sub(1)).filter(|at| *at < best.len());
    let most = of_it().map(|at| best[at].0).fold(0.0, f64::max);
    of_it().find(|at| best[*at].0 >= 0.6 * most)
}

pub(super) async fn find(req: &mut Request<'_>, input: FindInVideoInput) -> Result<Found> {
    let mut look: Vec<Look> = input.look_for.iter().map(|one| serde_json::from_value(one.clone()).map_err(invalid)).collect::<Result<_>>()?;
    for one in look.iter_mut().filter(|one| one.what.is_empty() && one.give() != Give::Empty) {
        let looks = one.looks.as_deref().ok_or_else(|| invalid("Say what to look for, by a name or a description."))?;
        (one.give, one.what, one.told) = (Some(one.give()), vec![called(req, looks).await?], true);
    }
    let seen = see(req, &input, &mut look).await?;
    let mut chosen = vec![];
    // All questions first: what cuts out may need the memory that the language model is in.
    for (of, one) in look.iter().enumerate() {
        match one.give() {
            Give::Empty => chosen.extend(seen.empty(of, one)),
            Give::Whole | Give::Crop if one.what.len() > 1 => chosen.extend(seen.together(of, one)),
            give => {
                let mut best = seen.each(one);
                let looks = one.looks.as_deref().filter(|looks| !looks.trim().is_empty() && !best.is_empty() && (best.len() > 1 || give == Give::Head));
                if let Some(looks) = looks {
                    match meant(req, &seen, &best, looks, give).await? {
                        Some(at) => best = vec![best[at]],
                        // A name fits what it's given for; by a description alone, nobody is better than somebody else.
                        None if one.told => best.clear(),
                        None => {
                            best.truncate(1);
                            req.warn("look_for", format!("Nothing found looks like \"{looks}\". The best \"{}\" was taken.", one.what.join("\", \"")));
                        }
                    }
                }
                chosen.extend(best.iter().take(one.most.unwrap_or(1).max(1)).map(|(_, hit)| seen.chosen(of, one, hit)));
            }
        }
    }
    let mut found = Found::default();
    if chosen.is_empty() {
        return Ok(found);
    }
    req.stage("Cutting them out");
    for one in chosen {
        let CropRect { x, y, width, height } = one.part;
        let frame = &seen.frames[one.frame];
        let image = StagedMedia::new(frame.staged_ref()).map_err(invalid)?;
        let picture = match look[one.of].give() {
            Give::Whole => frame.clone(),
            Give::Crop | Give::Empty => req.spawn(CROP, CropInput { image, x, y, width, height, side: None }).await?,
            Give::Head => {
                let head = req.spawn(CROP, CropInput { image, x, y, width, height, side: Some(SIDE) }).await?;
                let cut = RemoveBackgroundInput::from_wire_value(json!({"image": head.staged_ref(), "output_mode": "white"})).map_err(invalid)?;
                let cut = req.spawn(birefnet::REMOVE_BACKGROUND, cut).await?;
                alone(req, &seen, &one, &cut).await?
            }
            Give::CutOut => cut_out(req, &seen, &one).await?,
        };
        found.pictures.push(picture);
        found.of.push(one.of as i64);
        found.at_s.push(seen.at_s[one.frame]);
        found.scores.push(one.score);
        found.boxes.push(one.bounds.to_vec());
    }
    Ok(found)
}

/// `shown`, in rows of `width`, without what's far smaller than its largest piece: somebody's hand that was taken for a part of it.
fn without_crumbs(mut shown: Vec<bool>, width: usize) -> Vec<bool> {
    let (mut piece, mut sizes) = (vec![0usize; shown.len()], vec![0usize]);
    for start in 0..shown.len() {
        if !shown[start] || piece[start] != 0 { continue }
        let (mut open, number) = (vec![start], sizes.len());
        piece[start] = number;
        sizes.push(0);
        while let Some(n) = open.pop() {
            sizes[number] += 1;
            let beside = [(n % width > 0).then(|| n - 1), (n % width + 1 < width).then_some(n + 1), n.checked_sub(width), Some(n + width).filter(|n| *n < shown.len())];
            for next in beside.into_iter().flatten().filter(|next| shown[*next]) {
                if piece[next] == 0 {
                    piece[next] = number;
                    open.push(next);
                }
            }
        }
    }
    let largest = sizes.iter().copied().max().unwrap_or(0);
    shown.iter_mut().zip(&piece).for_each(|(shown, piece)| *shown &= sizes[*piece] * 10 >= largest);
    shown
}

/// Where `one` is in its picture, by its outline: a yes or no for each pixel of the part that's given.
async fn outline(req: &mut Request<'_>, seen: &Seen, one: &Chosen) -> Result<Vec<bool>> {
    let frame = &seen.frames[one.frame];
    let segment = json!({"images": [frame.staged_ref()], "what": [seen.names[one.name]], "most": 50});
    let outlines = req.spawn(sam3::SEGMENT, SegmentInput::from_wire_value(segment).map_err(invalid)?).await?;
    let near = |n: &usize| <[f64; 4]>::try_from(outlines.boxes[*n].clone()).map_or(0.0, |bounds| alike(bounds, one.bounds));
    let at = (0..outlines.masks.len()).max_by(|a, b| near(a).total_cmp(&near(b))).ok_or_else(|| invalid("What was found has no outline."))?;
    let mask = req.open_image(&outlines.masks[at]).await?;
    let (across, mask) = (mask.width(), mask.to_rgb8()?);
    let CropRect { x, y, width, height } = one.part;
    let shown = (y..y + height).flat_map(|line| (x..x + width).map(move |column| (line * across + column) as usize * 3)).map(|n| mask[n] > 127).collect();
    Ok(without_crumbs(shown, width as usize))
}

/// The thing itself on white, by its outline.
async fn cut_out(req: &mut Request<'_>, seen: &Seen, one: &Chosen) -> Result<Image> {
    let shown = outline(req, seen, one).await?;
    let picture = req.open_image(&seen.frames[one.frame]).await?;
    let (across, rgb) = (picture.width() as usize, picture.to_rgb8()?);
    let CropRect { x, y, width, height } = one.part;
    let (columns, lines) = (width as usize, height as usize);
    let mut made = Vec::with_capacity(shown.len() * 3);
    for n in 0..shown.len() {
        // How much of the nine pixels around it is of the thing, so that its edge isn't a staircase.
        let (column, line) = (n % columns, n / columns);
        let around = (line.saturating_sub(1)..=(line + 1).min(lines - 1)).flat_map(|line| (column.saturating_sub(1)..=(column + 1).min(columns - 1)).map(move |column| line * columns + column));
        let (of_it, all) = around.fold((0u32, 0u32), |(of_it, all), n| (of_it + u32::from(shown[n]), all + 1));
        let from = ((line + y as usize) * across + column + x as usize) * 3;
        made.extend((0..3).map(|c| ((u32::from(rgb[from + c]) * of_it + 255 * (all - of_it)) / all) as u8));
    }
    req.image_from_host(HostImage::from_rgb8(width, height, made)?, &ImageEncode::png()).await
}

/// `cut`, a head on white, without whoever else was in its part of the picture: what's further from `one`'s outline than hair flies.
async fn alone(req: &mut Request<'_>, seen: &Seen, one: &Chosen, cut: &Image) -> Result<Image> {
    let (columns, lines) = (one.part.width as usize, one.part.height as usize);
    let near = grown(&outline(req, seen, one).await?, columns, columns.div_ceil(25));
    let picture = req.open_image(cut).await?;
    let (width, height, mut rgb) = (picture.width() as usize, picture.height() as usize, picture.to_rgb8()?);
    for (n, pixel) in rgb.chunks_exact_mut(3).enumerate() {
        if !near[(n / width) * lines / height * columns + (n % width) * columns / width] { pixel.fill(255) }
    }
    req.image_from_host(HostImage::from_rgb8(width as u32, height as u32, rgb.to_vec())?, &ImageEncode::png()).await
}

/// `shown`, in rows of `width`, with `by` more pixels on each side.
fn grown(shown: &[bool], width: usize, by: usize) -> Vec<bool> {
    let lines = shown.len() / width;
    let across: Vec<bool> = (0..shown.len()).map(|n| { let (line, at) = (n / width * width, n % width); shown[line + at.saturating_sub(by)..=line + (at + by).min(width - 1)].contains(&true) }).collect();
    (0..shown.len()).map(|n| (n / width).saturating_sub(by)..=(n / width + by).min(lines - 1)).enumerate().map(|(n, mut near)| near.any(|line| across[line * width + n % width])).collect()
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
        let picture = HostImage::from_rgb8(shown.width, shown.height, shown.frame(n).unwrap_or_default().to_vec())?;
        frames.push(req.image_from_host(picture, &ImageEncode::png()).await?);
    }
    Ok(Frames { frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(from_s: f64, until_s: f64) -> Look {
        serde_json::from_value(json!({"looks": "a cat", "from_s": from_s, "until_s": until_s})).unwrap()
    }

    #[test]
    fn it_looks_where_they_were_and_nowhere_else() {
        assert_eq!(moments(&[look(0.0, 0.5)], 60.0), [0.125, 0.375]);
        let mut last = look(-2.0, 60.0);
        last.of_film(5.0);
        assert!(moments(&[last], 5.0).iter().all(|at| (3.0..5.0).contains(at)), "the last two seconds");
        assert!(moments(&[look(5.0, 5.0)], 60.0).is_empty() && moments(&[look(9.0, 12.0)], 8.0).is_empty());
        let two = moments(&[look(24.0, 36.0), look(0.0, 12.0), look(6.0, 12.0)], 60.0);
        assert_eq!((two.len(), moments(&[look(0.0, 5.0)], 60.0).len(), moments(&[look(0.0, 60.0)], 60.0).len()), (32, LEAST, MOST));
        assert!(two.iter().all(|at| (0.0..12.0).contains(at) || (24.0..36.0).contains(at)), "{two:?}");
        assert_eq!(two.iter().filter(|at| **at < 12.0).count(), 16);
    }

    #[test]
    fn what_was_asked_before_names_existed_means_the_same() {
        let give = |asked: Value| serde_json::from_value::<Look>(asked).unwrap().give();
        assert_eq!(give(json!({"looks": "Mara: grey hair", "place": false, "from_s": 1.0, "until_s": 5.0})), Give::Head);
        assert_eq!(give(json!({"looks": "a workshop", "place": true, "from_s": 1.0, "until_s": 5.0})), Give::Empty);
        assert_eq!(give(json!({"what": ["robot"]})), Give::Crop);
        assert_eq!(give(json!({"what": ["table", "lamp"]})), Give::Whole);
    }

    /// A search by a name alone doesn't bring 36 GB of Qwen4, and only heads bring BiRefNet.
    #[test]
    fn a_search_needs_no_more_than_its_kind() {
        let interface = api::builtins::find("_/character").unwrap().interface_value();
        let entry = api::interface::entrypoint(&interface, "find_in_video").unwrap();
        let needs = |asked: Value| {
            let answers = needs::answers(entry, &json!({"video": "sha256:0", "look_for": [asked]}));
            assert!(answers.unanswered.is_empty(), "{:?}", answers.unanswered);
            ["ask", "remove_background"].map(|call| answers.needed.contains(call))
        };
        assert_eq!(needs(json!({"what": ["robot"]})), [false, false]);
        assert_eq!(needs(json!({"what": ["robot"], "give": "cut_out", "looks": null})), [false, false]);
        assert_eq!(needs(json!({"give": "empty"})), [false, false]);
        assert_eq!(needs(json!({"what": ["woman"], "looks": "grey hair"})), [true, false]);
        assert_eq!(needs(json!({"looks": "a rusty robot", "give": "cut_out"})), [true, false]);
        assert_eq!(needs(json!({"looks": "Mara: grey hair", "place": false, "until_s": 5.0})), [true, true]);
        assert_eq!(needs(json!({"looks": "a workshop", "place": true, "until_s": 5.0})), [false, false]);
    }

    #[test]
    fn a_hand_of_somebody_else_isnt_cut_out_with_it() {
        let rows = |rows: [&str; 4]| rows.concat().chars().map(|c| c == '#').collect::<Vec<_>>();
        let seen = rows(["#...####....", "....####....", "....######..", "....####..#."]);
        assert_eq!(without_crumbs(seen, 12), rows(["....####....", "....####....", "....######..", "....####...."]));
        assert_eq!(grown(&rows(["............", "............", "...#.......#", "............"]), 12, 1), rows(["............", "..###.....##", "..###.....##", "..###.....##"]));
    }

    fn hit(frame: usize, bounds: [f64; 4]) -> Hit {
        Hit { frame, name: 0, bounds, score: 0.9 }
    }

    #[test]
    fn whoever_moves_a_little_is_the_same_and_after_a_cut_is_another() {
        let left = |frame: usize| hit(frame, [100.0 + 10.0 * frame as f64, 100.0, 300.0 + 10.0 * frame as f64, 600.0]);
        let right = |frame: usize| hit(frame, [800.0, 100.0, 1000.0, 600.0]);
        let all = appearances(&[left(0), right(0), left(1), right(1), left(2), hit(3, [500.0, 0.0, 700.0, 300.0])]);
        assert_eq!(all.iter().map(Vec::len).collect::<Vec<_>>(), [3, 2, 1]);
        let ranked: Vec<(f64, Hit)> = [(0.9, 4), (0.8, 5), (0.7, 2), (0.6, 8), (0.5, 0)].map(|(worth, frame)| (worth, left(frame))).into();
        assert_eq!(liked(&ranked, &[5, 3, 1]), Some(2), "the fifth is from too far away, and the third is liked better than the first");
        assert_eq!((liked(&ranked, &[]), liked(&ranked, &[0, 9])), (None, None));
        assert_eq!(apart(&ranked, 3).iter().map(|one| one.1.frame).collect::<Vec<_>>(), [4, 2, 8]);
    }

    /// Stripes, and the same stripes washed out.
    fn stripes(strong: u8) -> Pixels {
        let rgb: Vec<u8> = (0..1344 * 768).flat_map(|n| [if n % 1344 / 3 % 2 == 0 { 128 - strong } else { 128 + strong }; 3]).collect();
        Pixels::new(1344, 768, &rgb)
    }

    #[test]
    fn the_best_picture_is_large_whole_sharp_and_has_nobody_before_it() {
        let pictures = [stripes(60), stripes(5), stripes(60), stripes(60), stripes(60)];
        let good = [400.0, 100.0, 800.0, 700.0];
        let one = [hit(0, good), hit(1, good), hit(2, [0.0, 168.0, 400.0, 768.0]), hit(3, [600.0, 300.0, 680.0, 420.0]), hit(4, good)];
        let mut all = one.to_vec();
        all.push(hit(4, [500.0, 100.0, 900.0, 700.0]));
        let by_size = |hit: &Hit| large(hit.bounds);
        let worth = worth(&one, &all, &pictures, by_size);
        assert!((1..5).all(|n| worth[n] < 0.9 * worth[0]), "{worth:?}");
        assert_eq!(super::worth(&[hit(0, [10.0, 10.0, 40.0, 700.0])], &all, &pictures, by_size), [0.0]);
    }

    #[test]
    fn a_head_is_cut_out_as_a_square_inside_the_picture() {
        let inside = |rect: CropRect| assert!(rect.width == rect.height && rect.width > 0 && rect.x + rect.width <= 1344 && rect.y + rect.height <= 768, "{rect:?}");
        let face = [600.0, 200.0, 700.0, 330.0];
        let head = head(1344, 768, [500.0, 150.0, 850.0, 768.0], Some(face));
        inside(head);
        assert!(f64::from(head.x) < 550.0 && f64::from(head.y) < 150.0 && f64::from(head.y + head.height) > 430.0, "{head:?}");
        for (bounds, face) in [([0.0, 0.0, 300.0, 768.0], None), ([1200.0, 600.0, 1344.0, 768.0], None), ([0.0, 0.0, 1344.0, 768.0], Some([0.0, 0.0, 900.0, 768.0]))] {
            inside(super::head(1344, 768, bounds, face));
        }
    }

    #[test]
    fn a_place_is_shown_by_the_widest_part_that_nobody_is_in() {
        let part = |bodies: &[[f64; 4]]| empty(1000, 500, bodies).map(|part| (part.x, part.width, part.height));
        assert_eq!(part(&[]), Some((0, 1000, 500)));
        assert_eq!(part(&[[200.0, 300.0, 400.0, 500.0]]), Some((410, 590, 500)));
        assert_eq!(part(&[[700.0, 0.0, 800.0, 9.0], [100.0, 0.0, 300.0, 9.0], [150.0, 0.0, 200.0, 9.0]]), Some((310, 380, 500)));
        assert_eq!(part(&[[200.0, 0.0, 780.0, 500.0]]), None);
    }
}
