//! What Calcifer runs itself, free, with no machine, the reserved package `cozy`: an Edit, a film at the project's root and its
//! timeline, of videos and stills, and an `image`, one frame of a video. And what is measured of a file. Every in and out point is an
//! exact frame.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write as _,
    path::{Path, PathBuf},
};

use api::{
    error::{Error, Kind},
    calcifer::{
        node,
        project::{Clip, ClipNow, Framing, Timeline, TimelineNow, Track, TrackNow},
        tool::{EDIT, EDIT_FPS, STANDARD_RATIOS},
    },
};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::tools::Media;

use super::{
    folder::{self, Folder, Lock},
    format::ReadNow,
    graph::{mention, mentions_in, name_key},
};

/// A video's width and height, frame rate and frame count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shape {
    pub width: u64,
    pub height: u64,
    pub fps: f64,
    pub frames: u64,
}

/// How long a still lasts when nothing says.
pub(super) const STILL_S: f64 = 3.0;

/// A piece of a cut: the asset it reads, its file (here, its digest, its path in the project,
/// `files/<sha256>.<ext>`, and its shape as the lock records it), and its frames from `start`
/// to `end` (exclusive) at the cut's rate. A still is one picture, held from 0 to `end`. It's put `at` a frame of the film (`in_row`).
pub(crate) struct Piece {
    pub asset: String,
    pub path: PathBuf,
    pub digest: String,
    pub file: String,
    pub shape: Option<Shape>,
    pub still: bool,
    pub start: u64,
    pub end: u64,
    pub framing: Framing,
    pub at: Option<u64>,
    /// How many rows above the film's own it lies, below it less than none.
    pub row: i32,
}

impl Piece {
    /// How it lies in a canvas, its own displayed `aspect`: one of that shape but for how models round their sizes fills it either way.
    fn lies(&self, aspect: f64, canvas: (u64, u64)) -> Framing {
        if rounds_to(aspect, canvas.0 as f64 / canvas.1 as f64) { Framing::Fill } else { self.framing }
    }

    /// Its frames at `fps` within its take, `end` at most the take's last; None before its take is
    /// probed.
    fn frames(&self, fps: f64) -> Option<(u64, u64)> {
        if self.still {
            return Some((0, self.end));
        }
        let frames = available(&self.shape?, fps);
        Some((self.start.min(frames), self.end.min(frames)))
    }
}

/// Whether a take of `shape` is retimed to `fps`: it runs at another rate.
fn retimed(shape: &Shape, fps: f64) -> bool {
    (shape.fps - fps).abs() > 0.01
}

/// How many frames a take of `shape` has at `fps`: its own, else as many as retiming makes.
fn available(shape: &Shape, fps: f64) -> u64 {
    match retimed(shape, fps) {
        false => shape.frames,
        true => (shape.frames as f64 * fps / shape.fps).floor() as u64,
    }
}

/// A stretch of a film: frames `from` to `to` of piece `of`, or as many of nothing: black, silence.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stretch {
    of: Option<usize>,
    from: u64,
    to: u64,
}

impl Stretch {
    fn frames(&self) -> u64 {
        self.to - self.from
    }
}

/// The row `row` of `pieces`, with nothing before each that's put later. Without a place of its own, or with one that's taken, it follows at once.
fn in_row(pieces: &[Piece], ranges: &[(u64, u64)], row: i32) -> Vec<Stretch> {
    let (mut end, mut stretches) = (0, vec![]);
    for (k, (piece, &(from, to))) in pieces.iter().zip(ranges).enumerate().filter(|(_, (piece, _))| piece.row == row) {
        let gap = piece.at.unwrap_or_default().saturating_sub(end);
        if gap > 0 {
            stretches.push(Stretch { of: None, from: 0, to: gap });
        }
        stretches.push(Stretch { of: Some(k), from, to });
        end += gap + (to - from);
    }
    stretches
}

/// The rows that `pieces` lie in, from the lowest.
fn rows(pieces: &[Piece]) -> BTreeSet<i32> {
    pieces.iter().map(|piece| piece.row).collect()
}

/// What's seen of `pieces`: at each frame the highest row that has one there.
fn seen(pieces: &[Piece], ranges: &[(u64, u64)]) -> Vec<Stretch> {
    rows(pieces).into_iter().fold(vec![], |under, row| covered(under, in_row(pieces, ranges, row)))
}

/// `under` with `over` on top of it.
fn covered(under: Vec<Stretch>, over: Vec<Stretch>) -> Vec<Stretch> {
    let mut out: Vec<Stretch> = vec![];
    let mut put = |next: Stretch| match out.last_mut() {
        Some(last) if last.of == next.of && (next.of.is_none() || last.to == next.from) => last.to += next.frames(),
        _ => out.push(next),
    };
    let mut below = under.into_iter().peekable();
    // Takes `frames` off what's below, handing each part on.
    let mut under_it = |mut frames: u64, put: &mut dyn FnMut(Stretch)| {
        while frames > 0 && let Some(held) = below.peek_mut() {
            let part = frames.min(held.frames());
            put(match held.of {
                Some(_) => Stretch { to: held.from + part, ..*held },
                None => Stretch { of: None, from: 0, to: part },
            });
            held.from += part;
            frames -= part;
            if held.frames() == 0 {
                below.next();
            }
        }
        frames
    };
    for top in over {
        if top.of.is_some() {
            under_it(top.frames(), &mut |_| {});
            put(top);
        } else {
            let bare = under_it(top.frames(), &mut put);
            if bare > 0 {
                put(Stretch { of: None, from: 0, to: bare });
            }
        }
    }
    under_it(u64::MAX, &mut put);
    out
}

/// A cut: its length in frames, and the takes it retimes to the project's rate (`<asset> (<fps> fps)`).
pub(crate) struct Cutted {
    pub frames: u64,
    pub retimed: Vec<String>,
}

/// Takes from `pieces` what starts past its take's end, a take being what its function made however
/// long it was asked for, and says each.
pub(crate) fn past_end(pieces: &mut Vec<Piece>, fps: f64) -> Vec<String> {
    let mut said = vec![];
    pieces.retain(|piece| {
        let past = piece.frames(fps).is_some_and(|(start, end)| start >= end);
        if past {
            said.push(format!("The cut starts {} at frame {}, past the end of its take, so Cozy left that clip out.", piece.asset, piece.start));
        }
        !past
    });
    said
}

/// Why the film `files` holds isn't what a cut of these fields makes: its frames, measured, against what its pieces add up to, one a
/// piece being rounding. Cutting a film short of a piece again makes another. None until each is measured.
pub(crate) fn film_off(fields: &Map<String, Value>, reads: &[ReadNow], lock: &Lock, version: &folder::Version) -> Option<String> {
    let film = lock.files.get(version.files.get("video")?)?;
    if film.frames == 0 {
        return None;
    }
    let fps = Canvas::of(fields, &mut vec![]).fps;
    let (mut pieces, _) = pieces(fields, reads, &Folder::at(Path::new("")), lock);
    // What it says it went without isn't why it's short.
    pieces.retain(|piece| !version.without.iter().any(|left| name_key(&left.piece) == name_key(&piece.asset)));
    past_end(&mut pieces, fps);
    let made = measure(&pieces, fps)?.frames;
    (film.frames.abs_diff(made) > pieces.len() as u64).then(|| format!("its film has {} frames, but its pieces add up to {made}", film.frames))
}

/// ffprobe's answer when the file at `path` isn't a video it reads.
pub(crate) fn unread(ffprobe: &Path, path: &Path) -> Option<String> {
    probe(ffprobe, path, false).err().map(|error| error.into_message())
}

/// A clip a cut goes without: why, in the words its closing line and `status` use, and what was said of it, for its warning.
pub(crate) struct LeftOut {
    pub asset: String,
    pub why: String,
    pub answer: String,
}

impl LeftOut {
    fn new(piece: &Piece, why: &str, answer: String) -> Self {
        Self { asset: piece.asset.clone(), why: why.to_owned(), answer }
    }
}

const FFPROBE_CANT: &str = "ffprobe can't read it";

/// Why a cut can't take each of `pieces` that measuring left with no shape: asked of ffprobe now, so it says what is true.
pub(crate) fn unreadable(ffprobe: &Path, pieces: &[Piece]) -> Result<Vec<LeftOut>, Error> {
    let mut left = vec![];
    for piece in pieces.iter().filter(|piece| !piece.still && piece.shape.is_none()) {
        left.push(match probe(ffprobe, &piece.path, false) {
            Ok(_) => LeftOut::new(piece, "it isn't a video", format!("{} isn't a video a cut can use (mp4, mov, m4v, webm or mkv)", piece.path.display())),
            Err(error) if error.code == TOOL_WONT_START => return Err(error),
            Err(error) => LeftOut::new(piece, FFPROBE_CANT, error.into_message()),
        });
    }
    Ok(left)
}

/// What is wrong with `piece` alone, found by decoding and encoding it as a whole encode does with nothing written, so a full disk is
/// no clip's doing. None: nothing. Err: the tool itself won't start.
fn fails_alone(ffmpeg: &Path, ffprobe: &Path, piece: &Piece, canvas: &Canvas) -> Result<Option<LeftOut>, Error> {
    let probed = match probe(ffprobe, &piece.path, false) {
        Ok(probed) => probed,
        Err(error) if error.code == TOOL_WONT_START => return Err(error),
        Err(error) => return Ok(Some(LeftOut::new(piece, FFPROBE_CANT, error.into_message()))),
    };
    let fps = canvas.fps;
    let (start, end) = piece.frames(fps).unwrap_or((0, probed.frames));
    let (width, height) = canvas.edit_size(probed.size, probed.display_aspect);
    let native = piece.shape.is_some_and(|shape| !retimed(&shape, fps));
    let video = whole_filter(
        piece.still,
        native,
        fps,
        (start, end),
        (width, height),
        probed.nonsquare_sar,
        piece.lies(probed.display_aspect(), (width, height)),
    );
    let sound = sound_filter((start, end), fps);
    let mut command = quiet(ffmpeg);
    if piece.still {
        command.args(["-loop", "1", "-framerate", &fps.to_string(), "-t", &format!("{:.6}", (end + 1) as f64 / fps)]);
    }
    let done = command
        .input(&piece.path)
        .args(["-map", "0:v:0", "-map", "0:a:0?", "-vf", &video, "-af", &sound])
        .args(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-f", "null", "-"])
        .output()
        .map_err(|e| wont_start("ffmpeg", &e))?;
    let said = String::from_utf8_lossy(&done.stderr);
    Ok((!done.status.success()).then(|| LeftOut::new(piece, "ffmpeg can't cut it", format!("ffmpeg: {}", said.trim().lines().last().unwrap_or("it failed")))))
}

/// `pieces` cut, less each clip that can't be (Paul, 2026-11-04: "why would it ever fail the cut?"): when a cut fails, each clip is tried
/// alone, and those that fail are left out and the rest cut again. If every clip passes alone, a whole encode takes the fast join's place.
/// If that fails too it is no clip's doing (a full disk, say), and that is the Err. The cut is None once no clip is left. `told` answers
/// false once nobody waits for the cut any more, which ends it with an Err.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_around(
    ffmpeg: &Path,
    ffprobe: &Path,
    folder: &Folder,
    mut pieces: Vec<Piece>,
    canvas: &Canvas,
    name: &str,
    cache: &Path,
    told: &(dyn Fn(f64) -> bool + Send + Sync),
) -> Result<(Option<(Cutted, PathBuf)>, Vec<LeftOut>), Error> {
    let (mut left, mut fast) = (vec![], true);
    while !pieces.is_empty() {
        let error = match cut(ffmpeg, ffprobe, folder, &pieces, canvas, name, cache, told, fast) {
            Ok(made) => return Ok((Some(made), left)),
            Err(error) if error.code == TOOL_WONT_START || !told(0.0) => return Err(error),
            Err(error) => error,
        };
        let mut failing = vec![];
        for piece in &pieces {
            failing.extend(fails_alone(ffmpeg, ffprobe, piece, canvas)?);
        }
        if failing.is_empty() {
            if !fast {
                return Err(error);
            }
            fast = false;
        }
        pieces.retain(|piece| !failing.iter().any(|out: &LeftOut| out.asset == piece.asset));
        left.extend(failing);
    }
    Ok((None, left))
}

/// A piece's frames as a whole encode takes them: retimed unless it runs at the cut's rate, a still's transparency going to black, then
/// cut by frame, normalized to square pixels when its source has non-square SAR, and laid in the canvas.
fn whole_filter(still: bool, native: bool, fps: f64, (start, end): (u64, u64), (width, height): (u64, u64), nonsquare_sar: bool, framing: Framing) -> String {
    // A take at another rate is retimed first (each frame its source's nearest in time), then cut by frame like any other.
    let retime = match (still, native) {
        (true, _) => "premultiply=inplace=1,".to_owned(),
        (false, true) => String::new(),
        (false, false) => format!("fps={fps},"),
    };
    let square = match nonsquare_sar {
        true => "scale=max(2\\,trunc(iw*max(1\\,sar)/2)*2):max(2\\,trunc(ih*max(1\\,1/sar)/2)*2),setsar=1,",
        false => "",
    };
    let laid = match framing {
        Framing::Fill => format!("scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"),
        Framing::Fit => format!(
            "scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        ),
    };
    format!("{retime}trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,{square}{laid},setsar=1,format=yuv420p")
}

/// A piece's sound at its frames' times.
fn sound_filter((start, end): (u64, u64), fps: f64) -> String {
    format!("atrim=start={}:end={},asetpts=PTS-STARTPTS", start as f64 / fps, end as f64 / fps)
}

/// The cut `pieces` make at `fps`, as the lock records their takes; None before each is probed.
pub(crate) fn measure(pieces: &[Piece], fps: f64) -> Option<Cutted> {
    let ranges = pieces.iter().map(|piece| piece.frames(fps)).collect::<Option<Vec<_>>>()?;
    let frames = seen(pieces, &ranges).iter().map(Stretch::frames).sum();
    let mut takes: Vec<String> = vec![];
    for piece in pieces {
        let Some(shape) = piece.shape.filter(|shape| retimed(shape, fps)) else { continue };
        let take = format!("{} ({} fps)", piece.asset, shape.fps);
        if !takes.contains(&take) {
            takes.push(take);
        }
    }
    Some(Cutted { frames, retimed: takes })
}

/// How far a take's aspect may be from the canvas's and still be it: models round their sizes to
/// multiples, which moves it this much at most (832x480 is 2.5% from 16:9).
const ROUNDED: f64 = 0.03;

/// Whether a picture of `aspect` is of this ratio but for that.
fn rounds_to(aspect: f64, ratio: f64) -> bool {
    (aspect / ratio - 1.0).abs() <= ROUNDED
}

/// The standard ratio nearest a picture of `aspect`, as eyes judge it: by how many times over. The page's `standardRatio` is the same.
fn nearest_standard(aspect: f64) -> f64 {
    let ratios = STANDARD_RATIOS.iter().filter_map(|said| said.split_once(':')).filter_map(|(w, h)| Some(w.parse::<f64>().ok()? / h.parse::<f64>().ok()?));
    let off = |ratio: &f64| (aspect / ratio).ln().abs();
    ratios.min_by(|a, b| off(a).total_cmp(&off(b))).unwrap_or(aspect)
}

/// The canvas a cut's clips lie in: its aspect (None: the standard one nearest its first take's), its short edge when `resolution` sets
/// one, its frame rate, and how clips of another shape lie in it.
#[derive(Clone, Debug)]
pub(crate) struct Canvas {
    pub ratio: Option<f64>,
    pub short: Option<u64>,
    /// Frames per second: the cut's rate, which its positions count in.
    pub fps: f64,
    pub framing: Framing,
}

impl Canvas {
    /// What a cut's fields say: `fps`, `aspect_ratio`, `resolution`, `framing`. What can't be read is said, and left at its default.
    pub(crate) fn of(fields: &Map<String, Value>, said: &mut Vec<String>) -> Self {
        let set = |field: &str| fields.get(field).filter(|value| !value.is_null());
        let fps = set("fps").map_or(EDIT_FPS as f64, |value| {
            fps_of(value).unwrap_or_else(|why| {
                said.push(format!("fps {} {why}, so Cozy cuts at {EDIT_FPS}.", text(value)));
                EDIT_FPS as f64
            })
        });
        let mut read = |field: &str, of: fn(&Value) -> Result<f64, &'static str>| {
            set(field).and_then(|value| of(value).map_err(|why| said.push(format!("{field} {} {why}, so Cozy ignored it.", text(value)))).ok())
        };
        let short = read("resolution", short_of).map(|short| short as u64);
        let ratio = read("aspect_ratio", ratio_of);
        let framing = set("framing").map_or(Framing::Fill, |value| {
            framing_of(value).unwrap_or_else(|| {
                said.push(format!("framing {} isn't fill or fit, so Cozy fills the frame.", text(value)));
                Framing::Fill
            })
        });
        Self { ratio, short, fps, framing }
    }

    /// The cut's size: `resolution`'s, else the first take's own (`first`) when its displayed aspect matches its coded shape,
    /// is this ratio but for how models round their sizes, and its sides are even (H3's 1344x768 at 16:9), so takes of
    /// that size join with no encode; else this aspect at that take's short edge.
    pub(crate) fn edit_size(&self, first: (u64, u64), display_aspect: Option<f64>) -> (u64, u64) {
        let coded = first.0 as f64 / first.1 as f64;
        let own = display_aspect.unwrap_or(coded);
        let ratio = self.ratio.unwrap_or_else(|| nearest_standard(own));
        if let Some(short) = self.short {
            return size(ratio, short);
        }
        match (coded / own - 1.0).abs() <= 1e-3 && rounds_to(own, ratio) && first.0 % 2 == 0 && first.1 % 2 == 0 {
            true => first,
            false => size(ratio, first.0.min(first.1)),
        }
    }
}

/// Why an Edit can't use `value` as its `field` (`fps`, `resolution`, `aspect_ratio`), as its cut reads them (`Canvas::of`); None: it can.
pub(crate) fn unusable(field: &str, value: &Value) -> Option<String> {
    let of: fn(&Value) -> Result<f64, &'static str> = match field {
        "fps" => fps_of,
        "resolution" => short_of,
        "aspect_ratio" => ratio_of,
        _ => return None,
    };
    of(value).err().map(str::to_owned)
}

/// The last frame a clip can be put at: a day, at the highest rate there is.
const LATEST: u64 = 24 * 3600 * 240;

/// An Edit's frame rate: a number above 0, at most 240.
fn fps_of(value: &Value) -> Result<f64, &'static str> {
    let fps = value.as_f64().or_else(|| value.as_str()?.trim().parse().ok());
    fps.filter(|fps: &f64| fps.is_finite() && *fps > 0.0 && *fps <= 240.0).ok_or("isn't a frame rate: a number above 0, at most 240")
}

/// An Edit's short edge, `<n>p`: n pixels, at least 16.
fn short_of(value: &Value) -> Result<f64, &'static str> {
    let short = text(value).strip_suffix('p').and_then(|n| n.parse::<u64>().ok()).filter(|n| *n >= 16);
    short.map(|short| short as f64).ok_or("isn't a size: a whole number of pixels from 16, then p, like 1080p")
}

/// An Edit's shape, `width:height`, each above 0.
fn ratio_of(value: &Value) -> Result<f64, &'static str> {
    let side = |text: &str| text.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0);
    text(value).split_once(':').and_then(|(w, h)| Some(side(w)? / side(h)?)).ok_or("isn't a ratio: width:height, each above 0, like 16:9 or 2.39:1")
}

fn framing_of(value: &Value) -> Option<Framing> {
    serde_json::from_value(value.clone()).ok()
}

/// Width and height on this aspect for `short` as its short edge, each even.
fn size(ratio: f64, short: u64) -> (u64, u64) {
    let even = |s: f64| ((s / 2.0).round() as u64).max(1) * 2;
    let short = even(short as f64);
    match ratio >= 1.0 {
        true => (even(short as f64 * ratio), short),
        false => (short, even(short as f64 / ratio)),
    }
}

fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The clips of an edit's `tracks`, each with its `row`: `<a>`, or a mapping holding a mention with `in` and `out` frames, or a still's `frames`,
/// and its own `framing`. The film's own row comes first.
pub(crate) fn clips_of(tracks: &Value) -> Vec<Clip> {
    let clip = |item: &Value| {
        let name = mentions_in(item).into_iter().next()?;
        Some(Clip { clip: format!("<{name}>"), first: item["in"].as_u64().filter(|first| *first > 0), out: item["out"].as_u64(), frames: item["frames"].as_u64(), framing: framing_of(&item["framing"]), at: item["at"].as_u64(), row: None, sha256: None })
    };
    let track = |track: &Value| Track { main: track["main"] == true, clips: track["clips"].as_array().into_iter().flatten().filter_map(clip).collect() };
    in_rows(tracks.as_array().into_iter().flatten().map(track).collect())
}

/// The clips of `tracks`, each with its `row`, the film's own first.
fn in_rows(tracks: Vec<Track>) -> Vec<Clip> {
    let main = tracks.iter().position(|track| track.main).unwrap_or(0) as i32;
    let row = |n: usize, clip: Clip| Clip { row: Some(n as i32 - main).filter(|row| *row != 0), ..clip };
    let mut clips: Vec<Clip> = tracks.into_iter().enumerate().flat_map(|(n, track)| track.clips.into_iter().map(move |clip| row(n, clip))).collect();
    clips.sort_by_key(|clip| clip.row);
    clips
}

/// `clips` as tracks, from the lowest: the film's own always there, each other one only with clips in it.
pub(crate) fn tracks_of(clips: Vec<Clip>) -> Vec<Track> {
    let mut rows = BTreeMap::from([(0, vec![])]);
    for clip in clips {
        rows.entry(clip.row.unwrap_or_default()).or_insert_with(Vec::new).push(Clip { row: None, ..clip });
    }
    let below = rows.keys().any(|row| *row < 0);
    rows.into_iter().map(|(row, clips)| Track { main: below && row == 0, clips }).collect()
}

/// An edit's clips: its `tracks`, or with none, all it reads.
pub(crate) fn clips(fields: &Map<String, Value>, reads: &[ReadNow]) -> Vec<Clip> {
    match fields.get("tracks") {
        Some(tracks) => clips_of(tracks),
        None => reads.iter().map(|read| Clip { clip: format!("<{}>", read.name), ..Default::default() }).collect(),
    }
}

/// An Edit's timeline once `fields` are written over `held`: at a new frame rate each clip's points (`in`, `out`, a still's `frames`) move
/// to the frame at the same time, rounded half up as the page's `Math.round` was, so each clip keeps its time. None: it isn't an Edit after
/// the write, its rate stays, the write sets its own timeline (written at the new rate), or it has none.
pub(crate) fn retimed_timeline(held: &Map<String, Value>, fields: &Map<String, Value>) -> Option<Value> {
    let tool = match fields.get("tool") {
        Some(tool) => tool.as_str(),
        None => held.get("tool").and_then(Value::as_str),
    };
    let edit = tool.is_some_and(|tool| node::plain(tool.trim()).trim_start_matches("_/") == EDIT);
    if !edit || !fields.contains_key("fps") || fields.contains_key("timeline") || fields.contains_key("tracks") {
        return None;
    }
    let tracks = held.get("tracks")?;
    let (from, to) = (Canvas::of(held, &mut vec![]).fps, Canvas::of(fields, &mut vec![]).fps);
    if (from - to).abs() < f64::EPSILON {
        return None;
    }
    let at = |frame: Option<u64>| frame.map(|frame| (frame as f64 * to / from).round() as u64);
    let clips = clips_of(tracks)
        .into_iter()
        .map(|clip| {
            let first = at(clip.first);
            let out = at(clip.out).map(|out| out.max(first.unwrap_or(0) + 1));
            let frames = at(clip.frames).map(|frames| frames.max(1));
            Clip { first, out, frames, at: at(clip.at), ..clip }
        })
        .collect();
    Some(json!(Timeline { tracks: tracks_of(clips) }))
}

/// Validate the wire form before translating it. Serde alone would silently
/// ignore unknown keys.
pub(super) fn checked_timeline(value: &Value, path: &str) -> Result<Timeline, Vec<node::Said>> {
    const SHAPE: &str = "{tracks: [{main?, clips: [{clip: \"<name>\", in?, out?, frames?, framing?, at?}]}]}";
    let mut errors = vec![];
    let push_err = |errors: &mut Vec<node::Said>, path: String, code: &str, message: String| {
        errors.push(node::Said {
            code: code.to_owned(),
            remedy: format!("Use {SHAPE} (tracks of video or still clips, from the lowest; a higher one covers it)."),
            next: "cozy explain cozy/edit".into(),
            ..node::Said::new(path, message)
        });
    };
    let check_keys = |errors: &mut Vec<node::Said>, object: &Value, at: &str, allowed: &[&str]| {
        for key in object.as_object().into_iter().flat_map(|map| map.keys()) {
            if !allowed.contains(&key.as_str()) {
                push_err(errors, format!("{at}.{key}"), "timeline_field_unknown", format!("unsupported timeline field {key}"));
            }
        }
    };
    let Some(root) = value.as_object() else {
        push_err(
            &mut errors,
            path.to_owned(),
            "timeline_invalid",
            format!("timeline must be a mapping {SHAPE}, not {}", value_kind(value)),
        );
        return Err(errors);
    };
    check_keys(&mut errors, value, path, &["tracks"]);
    let mut shape_failed = false;
    match root.get("tracks") {
        None => {
            push_err(&mut errors, path.to_owned(), "timeline_invalid", format!("timeline is missing `tracks`; expected {SHAPE}"));
            shape_failed = true;
        }
        Some(tracks) if !tracks.is_array() => {
            push_err(
                &mut errors,
                format!("{path}.tracks"),
                "timeline_invalid",
                format!("`tracks` must be a list of tracks; expected {SHAPE}, not {}", value_kind(tracks)),
            );
            shape_failed = true;
        }
        Some(tracks) => {
            for (i, track) in tracks.as_array().into_iter().flatten().enumerate() {
                let at = format!("{path}.tracks.{i}");
                let Some(track_obj) = track.as_object() else {
                    push_err(
                        &mut errors,
                        at,
                        "timeline_invalid",
                        format!("each track must be a mapping `{{clips: [{{clip: \"<name>\"}}]}}`, not {}; expected {SHAPE}", value_kind(track)),
                    );
                    shape_failed = true;
                    continue;
                };
                check_keys(&mut errors, track, &at, &["main", "clips"]);
                match track_obj.get("clips") {
                    None => {
                        push_err(&mut errors, at, "timeline_invalid", format!("track is missing `clips`; expected {SHAPE}"));
                        shape_failed = true;
                    }
                    Some(clips) if !clips.is_array() => {
                        push_err(
                            &mut errors,
                            format!("{at}.clips"),
                            "timeline_invalid",
                            format!("`clips` must be a list of `{{clip: \"<name>\"}}` objects, not {}", value_kind(clips)),
                        );
                        shape_failed = true;
                    }
                    Some(clips) => {
                        for (j, clip) in clips.as_array().into_iter().flatten().enumerate() {
                            let clip_at = format!("{at}.clips.{j}");
                            if !clip.is_object() {
                                push_err(
                                    &mut errors,
                                    clip_at,
                                    "timeline_clip_invalid",
                                    format!("each clip must be a mapping `{{clip: \"<name>\"}}` (optional `in`, `out`, `frames`, `framing` or `at`), not {}", value_kind(clip)),
                                );
                                shape_failed = true;
                            } else {
                                check_keys(&mut errors, clip, &clip_at, &["clip", "in", "out", "frames", "framing", "at"]);
                            }
                        }
                    }
                }
            }
        }
    }
    if shape_failed {
        return Err(errors);
    }
    let timeline = match serde_json::from_value::<Timeline>(value.clone()) {
        Ok(timeline) => timeline,
        Err(why) => {
            push_err(&mut errors, path.to_owned(), "timeline_invalid", format!("invalid timeline ({why}); expected {SHAPE}"));
            return Err(errors);
        }
    };
    for (i, track) in timeline.tracks.iter().enumerate() {
        let at = format!("{path}.tracks.{i}");
        if track.main && timeline.tracks[..i].iter().any(|before| before.main) {
            push_err(&mut errors, format!("{at}.main"), "timeline_invalid", "only one track can be the film's own (`main`)".into());
        }
        for (j, clip) in track.clips.iter().enumerate() {
            let at = format!("{at}.clips.{j}");
            let name = clip
                .clip
                .strip_prefix('<')
                .and_then(|s| s.strip_suffix('>'))
                .and_then(mention)
                .filter(|m| m.role.is_reference());
            if name.is_none() {
                push_err(&mut errors, format!("{at}.clip"), "timeline_clip_invalid", "a clip must name exactly one <node> or <node.N>".into());
            }
            if clip.frames.is_some() && (clip.first.is_some() || clip.out.is_some()) {
                push_err(&mut errors, format!("{at}.frames"), "timeline_clip_invalid", "a still's frames cannot be combined with video in or out points".into());
            }
            if clip.at.is_some_and(|at| at > LATEST) {
                push_err(&mut errors, format!("{at}.at"), "timeline_clip_invalid", format!("a clip can't begin later than frame {LATEST}"));
            }
            if clip.frames == Some(0) {
                push_err(&mut errors, format!("{at}.frames"), "timeline_clip_invalid", "a still needs at least one frame".into());
            }
            if clip.out.is_some_and(|end| end <= clip.first.unwrap_or_default()) {
                push_err(&mut errors, format!("{at}.out"), "timeline_clip_invalid", "a video's out point must be later than its in point".into());
            }
        }
    }
    if errors.is_empty() { Ok(timeline) } else { Err(errors) }
}

fn value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "a list",
        Value::Object(_) => "a mapping",
    }
}

/// `field` of `held` as the page reads it: an Edit's `tracks` as its `timeline`.
pub(crate) fn on_the_wire(held: &Map<String, Value>, field: &str) -> Value {
    match held.get("tracks") {
        Some(tracks) if field == "timeline" => json!(Timeline { tracks: tracks_of(clips_of(tracks)) }),
        _ => held.get(field).cloned().unwrap_or_default(),
    }
}

/// `fields` as the file writes them, the wire's `timeline` as `tracks`.
pub(crate) fn in_the_file(fields: &Map<String, Value>) -> Result<(Map<String, Value>, Vec<String>), Error> {
    let mut written = fields.clone();
    let Some(value) = written.remove("timeline") else { return Ok((written, vec![])) };
    if value.is_null() {
        written.insert("tracks".to_owned(), Value::Null);
        return Ok((written, vec![]));
    }
    let timeline = checked_timeline(&value, "timeline").map_err(|errors| {
        let why = &errors[0];
        Error::new(Kind::Validation, "timeline_invalid", format!("{}: {}", why.path, why.message)).next(why.next.clone())
    })?;
    let track = |track: &Track| {
        let mut held = json!({"clips": track.clips.iter().map(clip_in_the_file).collect::<Vec<_>>()});
        if track.main {
            held["main"] = json!(true);
        }
        held
    };
    written.insert("tracks".to_owned(), tracks_of(in_rows(timeline.tracks)).iter().map(track).collect());
    Ok((written, vec![]))
}

/// A previously validated clip, preserving every point explicitly supplied.
fn clip_in_the_file(clip: &Clip) -> Value {
    let name = &clip.clip;
    let mut held = match (clip.frames, clip.first.unwrap_or_default(), clip.out) {
        (Some(frames), ..) => json!({"image": name, "frames": frames}),
        (None, 0, None) if clip.framing.is_none() && clip.at.is_none() => return json!(name),
        (None, 0, None) => json!({"clip": name}),
        (None, first, None) => json!({"video": name, "in": first}),
        (None, 0, Some(out)) => json!({"video": name, "out": out}),
        (None, first, Some(out)) => json!({"video": name, "in": first, "out": out}),
    };
    if let Some(framing) = clip.framing {
        held["framing"] = json!(framing);
    }
    if let Some(at) = clip.at {
        held["at"] = json!(at);
    }
    held
}

#[cfg(test)]
mod timeline_tests {
    use super::*;

    #[test]
    fn timeline_rejects_unknown_fields_before_translation() {
        let input = json!({"tracks":[{"clips":[{"clip":"<a>", "gain":0.3}]},{"role":"music","clips":[]}]});
        let errors = checked_timeline(&input, "cut.timeline").unwrap_err();
        assert_eq!(errors.len(), 2);
        assert!(errors.iter().any(|e| e.path == "cut.timeline.tracks.0.clips.0.gain"));
        assert!(errors.iter().any(|e| e.path == "cut.timeline.tracks.1.role"));
        assert!(in_the_file(&Map::from_iter([("timeline".into(), input)])).is_err());
    }

    #[test]
    fn timeline_keeps_empty_drafts_and_valid_pins_but_refuses_ambiguous_clips() {
        for clip in [
            json!({"clip":"<a> <b>"}),
            json!({"clip":"<edit:a>"}),
            json!({"clip":"<a>", "frames":2, "in":3}),
            json!({"clip":"<a>", "in":3, "out":3}),
        ] {
            assert!(checked_timeline(&json!({"tracks":[{"clips":[clip]}]}), "timeline").is_err());
        }
        assert!(checked_timeline(&json!({"tracks":[]}), "timeline").is_ok());
        let timeline = json!({"tracks":[{"clips":[{"clip":"<a.3>", "in":4, "out":33}]}]});
        let (fields, warnings) = in_the_file(&Map::from_iter([("timeline".into(), timeline)])).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(fields["tracks"][0]["clips"][0], json!({"video":"<a.3>", "in":4, "out":33}));
    }

    #[test]
    fn a_clip_put_somewhere_keeps_its_place_in_the_file_and_at_another_rate() {
        let timeline = json!({"tracks":[{"clips":[{"clip":"<a>"}, {"clip":"<b>", "at":48}, {"clip":"<still>", "frames":24, "at":120}]}]});
        let (held, _) = in_the_file(&Map::from_iter([("timeline".into(), timeline.clone()), ("tool".into(), json!(EDIT)), ("fps".into(), json!(24))])).unwrap();
        assert_eq!(held["tracks"][0]["clips"], json!(["<a>", {"clip":"<b>", "at":48}, {"image":"<still>", "frames":24, "at":120}]));
        assert_eq!(on_the_wire(&held, "timeline"), timeline);
        let faster = retimed_timeline(&held, &Map::from_iter([("fps".into(), json!(48))])).unwrap();
        assert_eq!([&faster["tracks"][0]["clips"][1]["at"], &faster["tracks"][0]["clips"][2]["at"]], [&json!(96), &json!(240)]);
        assert!(checked_timeline(&json!({"tracks":[{"clips":[{"clip":"<a>", "at":LATEST + 1}]}]}), "timeline").is_err());
    }

    #[test]
    fn rows_keep_their_clips_and_which_is_the_films_own() {
        let written = |timeline: &Value| in_the_file(&Map::from_iter([("timeline".into(), timeline.clone()), ("tool".into(), json!(EDIT)), ("fps".into(), json!(24))])).map(|(held, _)| held);
        let over = json!({"tracks": [{"clips": [{"clip": "<a>"}]}, {"clips": [{"clip": "<b>", "at": 48}]}]});
        let below = json!({"tracks": [{"clips": [{"clip": "<b>"}]}, {"main": true, "clips": [{"clip": "<a>"}]}, {"clips": [{"clip": "<c>", "at": 4}]}]});
        // The film's own stays when it's empty.
        let bare = json!({"tracks": [{"clips": []}, {"clips": [{"clip": "<b>"}]}]});
        for timeline in [&over, &below, &bare] {
            assert_eq!(on_the_wire(&written(timeline).unwrap(), "timeline"), *timeline);
        }
        let held = written(&below).unwrap();
        assert_eq!(held["tracks"][1], json!({"main": true, "clips": ["<a>"]}));
        assert_eq!(clips_of(&held["tracks"]).iter().map(|clip| (clip.clip.as_str(), clip.row)).collect::<Vec<_>>(), [("<a>", None), ("<b>", Some(-1)), ("<c>", Some(1))]);
        assert_eq!(retimed_timeline(&held, &Map::from_iter([("fps".into(), json!(48))])).unwrap()["tracks"][2]["clips"][0]["at"], json!(8));
        // Another row goes with its last clip, and the mark with the rows below.
        let emptied = json!({"tracks": [{"clips": []}, {"main": true, "clips": [{"clip": "<a>"}]}, {"clips": []}]});
        assert_eq!(written(&emptied).unwrap()["tracks"], json!([{"clips": ["<a>"]}]));
        let two = json!({"tracks": [{"main": true, "clips": []}, {"main": true, "clips": []}]});
        assert_eq!(written(&two).unwrap_err().message, "timeline.tracks.1.main: only one track can be the film's own (`main`)");
    }

    #[test]
    fn a_higher_row_covers_what_is_under_it() {
        let film = |rows: &[&[(u64, u64)]]| {
            let pieces: Vec<Piece> = rows.iter().enumerate().flat_map(|(row, clips)| clips.iter().map(move |&(at, long)| Piece {
                asset: String::new(), path: PathBuf::new(), digest: String::new(), file: String::new(), shape: None, still: true, start: 0, end: long, framing: Framing::Fill, at: Some(at), row: row as i32,
            })).collect();
            let ranges: Vec<_> = pieces.iter().map(|piece| (0, piece.end)).collect();
            seen(&pieces, &ranges).into_iter().map(|held| (held.of, held.from, held.to)).collect::<Vec<_>>()
        };
        assert_eq!(film(&[&[(0, 30)], &[(10, 5)]]), [(Some(0), 0, 10), (Some(1), 0, 5), (Some(0), 15, 30)]);
        // Over a cut, and over all of a clip.
        assert_eq!(film(&[&[(0, 10), (0, 10)], &[(5, 10)]]), [(Some(0), 0, 5), (Some(2), 0, 10), (Some(1), 5, 10)]);
        assert_eq!(film(&[&[(0, 10)], &[(0, 10)]]), [(Some(1), 0, 10)]);
        // Past the film's own row, with nothing between; and into a gap of it.
        assert_eq!(film(&[&[(0, 10)], &[(15, 5)]]), [(Some(0), 0, 10), (None, 0, 5), (Some(1), 0, 5)]);
        assert_eq!(film(&[&[(0, 5), (20, 5)], &[(8, 4)]]), [(Some(0), 0, 5), (None, 0, 3), (Some(2), 0, 4), (None, 0, 8), (Some(1), 0, 5)]);
        // Three high.
        assert_eq!(film(&[&[(0, 30)], &[(5, 20)], &[(10, 5)]]), [(Some(0), 0, 5), (Some(1), 0, 5), (Some(2), 0, 5), (Some(1), 10, 20), (Some(0), 25, 30)]);
    }

    #[test]
    fn a_covering_shot_that_is_not_made_yet_covers_nothing() {
        let sha = |name: &str| hex::encode(Sha256::digest(name));
        let made = |name: &str| (sha(name), folder::File { path: format!("files/{}.mp4", sha(name)), sha256: sha(name), fps: 24.0, frames: 48, here: true, ..Default::default() });
        let mut lock = Lock::default();
        lock.files.extend(["film", "over"].map(made));
        let read = |name: &str, made: bool| ReadNow { name: name.into(), asset: 0, files: if made { folder::Files::from([("video".into(), sha(name))]) } else { Default::default() }, number: None };
        let fields = Map::from_iter([("tracks".into(), json!([{"clips": ["<film>"]}, {"clips": [{"clip": "<plan>", "at": 4}, {"clip": "<over>", "out": 12, "at": 24}]}]))]);
        let (pieces, skipped) = pieces(&fields, &[read("film", true), read("plan", false), read("over", true)], &Folder::at(Path::new("")), &lock);
        assert_eq!(skipped, ["plan"]);
        let ranges: Vec<_> = pieces.iter().map(|piece| piece.frames(24.0).unwrap()).collect();
        assert_eq!(seen(&pieces, &ranges).iter().map(|held| (held.of, held.from, held.to)).collect::<Vec<_>>(), [(Some(0), 0, 24), (Some(1), 0, 12), (Some(0), 36, 48)]);
    }

    #[test]
    fn timeline_shape_errors_point_at_canonical_tracks_clips_form() {
        for bad in [
            json!(["<shot_01>", "<shot_02>"]),
            json!([{"clips": [{"clip": "<shot_01>"}]}]),
            json!({"tracks": [[{"clip": "<shot_01>"}]]}),
            json!({"tracks": [{"clips": ["<shot_01>"]}]}),
        ] {
            let errors = checked_timeline(&bad, "cut.timeline").unwrap_err();
            assert!(!errors.is_empty());
            assert!(
                errors.iter().any(|e| e.message.contains("tracks") || e.message.contains("{clip:")),
                "unexpected error for {bad}: {:?}",
                errors
            );
            assert!(errors.iter().all(|e| e.next == "cozy explain cozy/edit"));
        }
    }

    #[test]
    fn retimed_timeline_clamps_one_frame_clips_for_in_the_file() {
        let held = Map::from_iter([
            ("tool".into(), json!("cozy/edit")),
            ("fps".into(), json!(60)),
            (
                "tracks".into(),
                json!([{
                    "clips": [
                        {"image": "<still>", "frames": 1},
                        {"video": "<clip_a>", "in": 0, "out": 1},
                        {"video": "<clip_b>", "in": 10, "out": 11}
                    ]
                }]),
            ),
        ]);
        let patch = Map::from_iter([("fps".into(), json!(24))]);
        let retimed = retimed_timeline(&held, &patch).expect("retimed timeline");
        let (written, warnings) = in_the_file(&Map::from_iter([("timeline".into(), retimed)])).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(
            written["tracks"][0]["clips"],
            json!([
                {"image": "<still>", "frames": 1},
                {"video": "<clip_a>", "out": 1},
                {"video": "<clip_b>", "in": 4, "out": 5}
            ])
        );
    }
}

/// `clips` and what each reads, at `fps`, in the frame that `fields` say: `files` answers a name's files, or why it has none.
pub(crate) fn timeline_now(clips: Vec<Clip>, fps: f64, fields: &Map<String, Value>, files: impl Fn(&str) -> Result<folder::Files, String>, lock: &Lock) -> TimelineNow {
    let now = |clip: Clip| {
        let name = mentions_in(&json!(clip.clip)).into_iter().next().unwrap_or_else(|| clip.clip.clone());
        let file = files(&name).and_then(|files| folder::main_of(&files).and_then(|sha256| lock.files.get(sha256)).cloned().ok_or_else(|| "no version yet".to_owned()));
        let mut row = ClipNow { clip, name, field: None, path: None, holds: None, width: None, height: None, display_aspect: None, missing: None };
        match file {
            Err(why) => row.missing = Some(why),
            Ok(file) => {
                let shape = (file.fps > 0.0).then_some(Shape { width: file.width, height: file.height, fps: file.fps, frames: file.frames });
                row.holds = shape.map(|shape| available(&shape, fps));
                row.width = (file.width > 0).then_some(file.width);
                row.height = (file.height > 0).then_some(file.height);
                row.display_aspect = file.display_aspect;
                row.field = Some(file.field().to_owned());
                row.missing = (!file.here).then(|| "not on this computer".to_owned());
                row.path = Some(file.path);
                row.clip.sha256 = Some(file.sha256);
            }
        }
        row
    };
    let said = |field: &str| fields.get(field).and_then(Value::as_str).map(str::to_owned);
    TimelineNow { fps, aspect_ratio: said("aspect_ratio"), resolution: said("resolution"), framing: fields.get("framing").and_then(framing_of), tracks: tracks_of(clips).into_iter().map(|track| TrackNow { main: track.main, clips: track.clips.into_iter().map(now).collect() }).collect() }
}

/// A cut's pieces, and what its clips name with nothing made yet, skipped. A whole take is what its function made.
pub(crate) fn pieces(fields: &Map<String, Value>, reads: &[ReadNow], folder: &Folder, lock: &Lock) -> (Vec<Piece>, Vec<String>) {
    let Canvas { fps, framing, .. } = Canvas::of(fields, &mut vec![]);
    let (mut pieces, mut skipped) = (vec![], vec![]);
    for clip in clips(fields, reads) {
        let mention = mentions_in(&json!(clip.clip)).into_iter().next().unwrap_or_default();
        let read = reads.iter().find(|read| name_key(&read.name) == name_key(&mention));
        let Some((read, file)) = read.and_then(|read| Some((read, lock.files.get(folder::main_of(&read.files)?)?))) else {
            if !skipped.contains(&mention) {
                skipped.push(mention);
            }
            continue;
        };
        let Some(path) = folder.path(&file.path) else {
            continue;
        };
        let still = file.field() == "image";
        let shape = (file.fps > 0.0).then_some(Shape { width: file.width, height: file.height, fps: file.fps, frames: file.frames });
        pieces.push(Piece {
            asset: read.name.clone(),
            path,
            digest: file.sha256.clone(),
            file: file.path.clone(),
            shape,
            still,
            start: if still { 0 } else { clip.first.unwrap_or(0) },
            end: match still {
                true => clip.frames.unwrap_or((STILL_S * fps).round() as u64).max(1),
                false => clip.out.unwrap_or(u64::MAX),
            },
            framing: clip.framing.unwrap_or(framing),
            at: clip.at,
            row: clip.row.unwrap_or_default(),
        });
    }
    (pieces, skipped)
}

/// Cuts `pieces` into a file beside `<project>/<name>`, answered with what it is, with cozy's ffmpeg, here, on `canvas` (its short
/// edge, or the first piece's) at its frame rate, and writes the same edit as OpenTimelineIO at the root
/// (`<name>.otio`, `otio`). Every in and out point is an exact frame. A piece of another shape fills the canvas,
/// center-cropped, or lies in it whole with black beside it (`Framing`), and none is stretched; a still's transparency goes to black. By fast join when every piece is a video
/// already that size and rate: each piece's frames between keyframes are copied, only the GOPs at its ends
/// are encoded (kept in `cache`, cozy's cache folder, by take, frames and encoding, so a re-cut
/// encodes only what changed; `prune` keeps it small), and the sound is encoded once. Pieces that
/// differ in codec, size or frame rate are encoded whole, a take at another rate retimed to the
/// project's. Nothing is encoded above or below its sources: an edge piece at its own take's video
/// bitrate, a whole encode and the sound at the highest of the takes cut in (bitrate, sample rate,
/// channels). A higher row's piece covers the lower ones'. Sound comes with each clip of the film's own row, silence with one that has none; the
/// other rows are silent. `told` hears how far it is, 0 to 1.
#[allow(clippy::too_many_arguments)]
fn cut(
    ffmpeg: &Path,
    ffprobe: &Path,
    folder: &Folder,
    pieces: &[Piece],
    canvas: &Canvas,
    name: &str,
    cache: &Path,
    told: &(dyn Fn(f64) -> bool + Send + Sync),
    fast: bool,
) -> Result<(Cutted, PathBuf), Error> {
    let probes = pieces.iter().map(|piece| probe(ffprobe, &piece.path, true)).collect::<Result<Vec<_>, _>>()?;
    let (fps, rate) = (canvas.fps, canvas.fps.to_string());
    let (width, height) = canvas.edit_size(probes[0].size, probes[0].display_aspect);
    // Each piece's frames at the project's rate, within its take, as the lock records it.
    let Some(made) = measure(pieces, fps) else {
        let unprobed: Vec<&str> = pieces.iter().filter(|piece| piece.shape.is_none()).map(|piece| piece.asset.as_str()).collect();
        return Err(failed(format!("Cozy hasn't measured the frame rate of {}'s file yet.", unprobed.join(", "))));
    };
    let ranges: Vec<(u64, u64)> = pieces.iter().filter_map(|piece| piece.frames(fps)).collect();
    let seen = seen(pieces, &ranges);
    let native = |piece: &Piece, probe: &Probe| probe.steady && piece.shape.is_some_and(|shape| !retimed(&shape, fps));
    let io = |e: std::io::Error| failed(format!("Cozy couldn't use its cut cache at {}: {e}.", cache.display()));
    let _place = crate::private_io::place(cache)?;
    let work = tempfile::tempdir_in(cache).map_err(io)?;
    let video = work.path().join("video.mp4");
    // A picture's bitrate says nothing of a video's.
    let highest = pieces.iter().zip(&probes).filter(|(piece, _)| !piece.still).filter_map(|(_, probe)| probe.video_bit_rate).max();
    let share = |frames: u64| 0.9 * frames as f64 / made.frames.max(1) as f64;
    let mut done = 0;
    let fast = fast
        && (pieces.iter().zip(&probes))
            .all(|(piece, p)| p.video == probes[0].video && p.video.starts_with("h264 ") && !p.nonsquare_sar && !p.rotated && p.size == (width, height) && native(piece, p));
    if fast {
        let mut list = String::new();
        for (k, stretch) in seen.iter().enumerate() {
            done += stretch.frames();
            let Some(of) = stretch.of else {
                // Black as an edge piece is encoded, so the join copies it like one.
                let probe = &probes[0];
                let part = work.path().join(format!("{k}-black.ts"));
                let mut black = quiet(ffmpeg);
                black.made(&format!("color=c=black:s={width}x{height}:r={}", probe.rate_text), (stretch.frames() + 1) as f64 / fps);
                black.args(["-frames:v", &stretch.frames().to_string(), "-c:v", "libx264", "-preset", "veryfast"]).args(bit_rate(probe.video_bit_rate, (width, height)));
                black.args(strassen_media::mux::key_frame_args(probe.rate));
                run(black.args(["-pix_fmt", &probe.pix_fmt, "-r", &probe.rate_text, "-f", "mpegts"]).arg(&part))?;
                let _ = writeln!(list, "file '{}'", part.display().to_string().replace('\'', r"'\''"));
                continue;
            };
            let (piece, probe) = (&pieces[of], &probes[of]);
            for (n, (from, to, copy)) in spans(stretch.from, stretch.to, probe.frames, &probe.keys).into_iter().enumerate() {
                let count = (to - from).to_string();
                // An edge piece is the same file for the same take, frames and encoding, whatever cuts it.
                let encoding = format!("libx264 veryfast {} {} {}", bit_rate(probe.video_bit_rate, (width, height)).join(" "), probe.pix_fmt, probe.rate_text);
                let encoding = &hex::encode(Sha256::digest(encoding.as_bytes()))[..8];
                let take = &piece.digest.trim_start_matches("sha256:")[..16];
                let part = match copy {
                    true => work.path().join(format!("{k}-{n}.ts")),
                    false => cache.join(format!("{take}-f{from}-f{to}-{encoding}.ts")),
                };
                if copy {
                    // From the keyframe at `from`: half a frame past it, so the seek lands on it.
                    let at = format!("{:.6}", (from as f64 + 0.5) / probe.rate);
                    let mut copying = quiet(ffmpeg);
                    copying.args(["-ss", &at]).input(&piece.path);
                    copying.args(["-frames:v", &count, "-map", "0:v:0", "-c", "copy", "-f", "mpegts"]).arg(&part);
                    run(&mut copying)?;
                } else if !part.exists() {
                    // From the keyframe at or before `from`, its frames counted to `from`: no timestamp
                    // decides which frame comes first.
                    let staged = work.path().join(format!("{k}-{n}.ts"));
                    let key = probe.keys.iter().copied().filter(|&key| key <= from).max().unwrap_or(0);
                    let at = format!("{:.6}", (key as f64 + 0.5) / probe.rate);
                    let trim = format!("trim=start_frame={},setpts=PTS-STARTPTS", from - key);
                    let mut encoding = quiet(ffmpeg);
                    encoding.args(["-noaccurate_seek", "-ss", &at]).input(&piece.path);
                    encoding.args(["-map", "0:v:0", "-vf", &trim, "-frames:v", &count, "-c:v", "libx264", "-preset", "veryfast"]);
                    encoding.args(bit_rate(probe.video_bit_rate, (width, height))).args(strassen_media::mux::key_frame_args(probe.rate));
                    encoding.args(["-pix_fmt", &probe.pix_fmt, "-r", &probe.rate_text, "-f", "mpegts"]).arg(&staged);
                    run(&mut encoding)?;
                    std::fs::rename(&staged, &part).map_err(io)?;
                } else {
                    // Used now: its age starts again.
                    let _ = std::fs::File::options().write(true).open(&part).and_then(|file| file.set_modified(std::time::SystemTime::now()));
                }
                let _ = writeln!(list, "file '{}'", part.display().to_string().replace('\'', r"'\''"));
            }
            if !told(share(done)) { return Err(failed("The cut was stopped.".into())); }
        }
        let listed = work.path().join("pieces.txt");
        std::fs::write(&listed, list).map_err(io)?;
        run(quiet(ffmpeg).joined(&listed).args(["-c", "copy", "-f", "mp4"]).arg(&video))?;
    } else {
        let (mut filter, mut joined, mut whole) = (String::new(), String::new(), quiet(ffmpeg));
        whole.args(["-nostats", "-progress", "pipe:1"]);
        let mut inputs = 0;
        for (k, stretch) in seen.iter().enumerate() {
            let _ = write!(joined, "[v{k}]");
            let Some(of) = stretch.of else {
                let _ = write!(filter, "color=c=black:s={width}x{height}:r={rate},trim=end_frame={},setsar=1,format=yuv420p[v{k}];", stretch.frames());
                continue;
            };
            let (piece, probe) = (&pieces[of], &probes[of]);
            if piece.still {
                let held = format!("{:.6}", (stretch.to + 1) as f64 / fps);
                whole.args(["-loop", "1", "-framerate", &rate, "-t", &held]);
            }
            whole.input(&piece.path);
            let _ = write!(
                filter,
                "[{inputs}:v]{}[v{k}];",
                whole_filter(
                    piece.still,
                    native(piece, probe),
                    fps,
                    (stretch.from, stretch.to),
                    (width, height),
                    probe.nonsquare_sar,
                    piece.lies(probe.display_aspect(), (width, height)),
                )
            );
            inputs += 1;
        }
        let _ = write!(filter, "{joined}concat=n={}:v=1:a=0[v]", seen.len());
        whole.args(["-filter_complex", &filter, "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast"]).args(bit_rate(highest, (width, height))).args(strassen_media::mux::key_frame_args(fps));
        whole.args(["-pix_fmt", "yuv420p", "-r", &rate, "-f", "mp4"]).arg(&video);
        run_counting(&mut whole, &|frame| told(share(frame)))?;
    }
    let mut mux = quiet(ffmpeg);
    mux.input(&video);
    let mut heard = in_row(pieces, &ranges, 0);
    let short = made.frames - heard.iter().map(Stretch::frames).sum::<u64>();
    if short > 0 {
        heard.push(Stretch { of: None, from: 0, to: short });
    }
    let sounds: Vec<&Sound> = heard.iter().filter_map(|stretch| probes[stretch.of?].sound.as_ref()).collect();
    if !sounds.is_empty() {
        // The sound once, over the whole edit, each piece's at its frames' times, however short it runs, and silence for one with none.
        let most = |of: fn(&Sound) -> Option<u64>| sounds.iter().filter_map(|sound| of(sound)).max();
        let silence = format!("anullsrc=r={}:cl={}", most(|s| s.sample_rate).unwrap_or(48_000), if most(|s| s.channels) == Some(1) { "mono" } else { "stereo" });
        let (mut filter, mut joined, mut sounding) = (String::new(), String::new(), quiet(ffmpeg));
        for (k, stretch) in heard.iter().enumerate() {
            let lasts = stretch.frames() as f64 / fps;
            match stretch.of.filter(|of| probes[*of].sound.is_some()) {
                Some(of) => {
                    sounding.input(&pieces[of].path);
                    let _ = write!(filter, "[{k}:a]{},apad=whole_dur={lasts}[a{k}];", sound_filter((stretch.from, stretch.to), fps));
                }
                None => {
                    sounding.made(&silence, lasts);
                    let _ = write!(filter, "[{k}:a]asetpts=PTS-STARTPTS[a{k}];");
                }
            }
            let _ = write!(joined, "[a{k}]");
        }
        let _ = write!(filter, "{joined}concat=n={}:v=0:a=1[a]", heard.len());
        let sound = work.path().join("sound.m4a");
        sounding.args(["-filter_complex", &filter, "-map", "[a]", "-c:a", "aac"]);
        for (flag, value) in [("-b:a", most(|s| s.bit_rate)), ("-ar", most(|s| s.sample_rate)), ("-ac", most(|s| s.channels))] {
            sounding.args(value.map(|value| [flag.to_owned(), value.to_string()]).into_iter().flatten());
        }
        run(sounding.args(["-f", "mp4"]).arg(&sound))?;
        mux.input(&sound).args(["-map", "1:a"]);
    }
    // Made beside the cut, then named it: a reader never meets half a file.
    let part = folder.dir.join(format!(".{name}.part.mp4"));
    run(mux.args(["-map", "0:v", "-c", "copy", "-movflags", "+faststart", "-f", "mp4"]).arg(&part))?;
    write_otio(folder, name, pieces, &probes, &ranges, canvas)?;
    prune(cache);
    Ok((made, part))
}

fn write_otio(folder: &Folder, name: &str, pieces: &[Piece], probes: &[Probe], ranges: &[(u64, u64)], canvas: &Canvas) -> Result<(), Error> {
    let timeline = otio(name, pieces, probes, ranges, canvas);
    let otio_path = folder.dir.join(Path::new(name).with_extension("otio"));
    let text = serde_json::to_string_pretty(&timeline).expect("a timeline serializes") + "\n";
    platform::durable::replace(&otio_path, text.as_bytes(), 0o644).map_err(|e| failed(format!("Cozy couldn't write {}: {e}.", otio_path.display())))
}

/// The timeline of a cut that stands, when its `.otio` is gone: the same pieces, so nothing is cut.
pub(crate) fn timeline(ffprobe: &Path, folder: &Folder, pieces: &[Piece], canvas: &Canvas, name: &str) -> Result<(), Error> {
    let probes = pieces.iter().map(|piece| probe(ffprobe, &piece.path, false)).collect::<Result<Vec<_>, _>>()?;
    let ranges: Vec<(u64, u64)> = pieces.iter().filter_map(|piece| piece.frames(canvas.fps)).collect();
    write_otio(folder, name, pieces, &probes, &ranges, canvas)
}

/// The edit as OpenTimelineIO's own JSON (`Timeline.1`, as OpenTimelineIO 0.18 writes it), written
/// by hand: the project's rate, a video track for each row, from the lowest, and an audio track of the film's own row, one item per piece, each clip's
/// source range frame-exact at that rate and its reference that take's file (`files/<sha256>.<ext>`,
/// never whichever is approved, so the timeline keeps naming what it cut). A piece without sound is
/// a gap on the audio track, and black before a piece a gap on both. A take retimed to the project's rate says so in its clips' metadata.
/// OpenTimelineIO has no place for a frame's size or how a clip lies in it: both are in `metadata.cozy`.
fn otio(name: &str, pieces: &[Piece], probes: &[Probe], ranges: &[(u64, u64)], canvas: &Canvas) -> Value {
    let fps = canvas.fps;
    let size = probes.first().map(|first| canvas.edit_size(first.size, first.display_aspect));
    let time = |value: u64| json!({"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": value as f64});
    let range = |start: u64, frames: u64| json!({"OTIO_SCHEMA": "TimeRange.1", "start_time": time(start), "duration": time(frames)});
    let item = |schema: &str, name: &str, metadata: Value, source: Value| {
        json!({
            "OTIO_SCHEMA": schema,
            "metadata": metadata,
            "name": name,
            "source_range": source,
            "effects": [],
            "markers": [],
            "enabled": true,
            "color": null,
        })
    };
    let track = |row: i32, sound: bool| {
        let children = in_row(pieces, ranges, row).into_iter().map(|stretch| {
            let Some(of) = stretch.of.filter(|of| !sound || probes[*of].sound.is_some()) else {
                return item("Gap.1", "", json!({}), range(0, stretch.frames()));
            };
            let (piece, probe, start, end) = (&pieces[of], &probes[of], stretch.from, stretch.to);
            // A still can be held as long as the cut says.
            let (mut metadata, holds) = match piece.shape.filter(|_| !piece.still) {
                None => (json!({"cozy": {"still": true}}), end),
                Some(shape) if retimed(&shape, fps) => (json!({"cozy": {"retimed_from_fps": shape.fps}}), available(&shape, fps)),
                Some(shape) => (json!({}), available(&shape, fps)),
            };
            if !sound && size.is_some_and(|size| piece.lies(probe.display_aspect(), size) == Framing::Fit) {
                metadata["cozy"]["framing"] = json!(Framing::Fit);
            }
            let mut clip = item("Clip.2", &piece.asset, metadata, range(start, end - start));
            clip["media_references"] = json!({"DEFAULT_MEDIA": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "metadata": {},
                "name": piece.asset,
                "available_range": range(0, holds),
                "available_image_bounds": null,
                "target_url": piece.file,
            }});
            clip["active_media_reference_key"] = json!("DEFAULT_MEDIA");
            clip
        });
        let kind = if sound { "Audio" } else { "Video" };
        let mut track = item("Track.1", kind, json!({}), Value::Null);
        track["children"] = children.collect();
        track["kind"] = json!(kind);
        track
    };
    let mut tracks = item("Stack.1", "tracks", json!({}), Value::Null);
    tracks["children"] = rows(pieces).into_iter().chain([0]).collect::<BTreeSet<_>>().into_iter().map(|row| track(row, false)).chain([track(0, true)]).collect();
    json!({
        "OTIO_SCHEMA": "Timeline.1",
        "metadata": {"cozy": {"cut": name, "fps": fps, "width": size.map(|size| size.0), "height": size.map(|size| size.1), "framing": canvas.framing}},
        "name": Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        "global_start_time": time(0),
        "tracks": tracks,
    })
}

/// How long an edge piece is kept unused, and how much the pieces may hold together.
const PIECES_KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(14 * 24 * 3600);
const PIECES_CAP: u64 = 10 << 30;

/// The edge pieces in `cache` kept while used: one unused for `PIECES_KEPT_FOR` goes, and past
/// `PIECES_CAP` the least recently used go first.
fn prune(cache: &Path) {
    let now = std::time::SystemTime::now();
    let mut pieces: Vec<(std::time::SystemTime, u64, PathBuf)> = (std::fs::read_dir(cache).into_iter().flatten().flatten())
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "ts"))
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), entry.path()))
        })
        .collect();
    pieces.sort();
    let mut held: u64 = pieces.iter().map(|(_, len, _)| len).sum();
    for (used, len, path) in pieces {
        let old = now.duration_since(used).is_ok_and(|age| age > PIECES_KEPT_FOR);
        if (old || held > PIECES_CAP) && std::fs::remove_file(&path).is_ok() {
            held -= len;
        }
    }
}

/// A piece's frames from `start` to `end` (exclusive) of a take of `frames`: copied between its first
/// and last keyframe inside them, the take's end counting as one, encoded before and after.
fn spans(start: u64, end: u64, frames: u64, keys: &[u64]) -> Vec<(u64, u64, bool)> {
    let ended = (end >= frames).then_some(end);
    let inside: Vec<u64> = keys.iter().copied().filter(|&key| key >= start && key <= end).chain(ended).collect();
    match (inside.first(), inside.last()) {
        (Some(&first), Some(&last)) if last > first => {
            let mut spans = vec![];
            if first > start {
                spans.push((start, first, false));
            }
            spans.push((first, last, true));
            if end > last {
                spans.push((last, end, false));
            }
            spans
        }
        _ => vec![(start, end, false)],
    }
}

/// What the edit needs of a file: its video (`<codec> <W>x<H> <pix_fmt> <rate>`), size, pixel
/// format, frame rate and frames, whether it has sound, and its keyframes' frames.
struct Probe {
    video: String,
    size: (u64, u64),
    display_aspect: Option<f64>,
    nonsquare_sar: bool,
    rotated: bool,
    pix_fmt: String,
    /// Frames a second on average, as the models count them.
    rate: f64,
    /// The rate its frames come at where they come evenly.
    rate_text: String,
    /// Whether they do throughout, so that frame `n` is at `n / rate`.
    steady: bool,
    frames: u64,
    /// Its video's bitrate (bit/s): its stream's, else its whole file's.
    video_bit_rate: Option<u64>,
    sound: Option<Sound>,
    keys: Vec<u64>,
}

impl Probe {
    fn display_aspect(&self) -> f64 {
        self.display_aspect.unwrap_or(self.size.0 as f64 / self.size.1 as f64)
    }
}

/// A file's sound as ffprobe reads it.
struct Sound {
    bit_rate: Option<u64>,
    sample_rate: Option<u64>,
    channels: Option<u64>,
}

/// The encoder's bitrate flags for a source's `bit_rate`: the same average, capped at it over a
/// two-second buffer; without one, the encoder's own quality. A picture that hardly changes has next to none: held to
/// that, its first frame comes out grey, so it's at least a quarter of a bit a second for each pixel.
fn bit_rate(bit_rate: Option<u64>, (width, height): (u64, u64)) -> Vec<String> {
    match bit_rate.map(|rate| rate.max(width * height / 4)) {
        Some(rate) => ["-b:v", &rate.to_string(), "-maxrate", &rate.to_string(), "-bufsize", &(2 * rate).to_string()]
            .map(str::to_owned)
            .into(),
        None => vec!["-crf".into(), "18".into()],
    }
}

/// What is measured of a file of `field`, when ffprobe reads it: a video's shape, a picture's size and its share fully transparent, a sound's length.
pub(crate) fn measured(ffmpeg: &Path, ffprobe: &Path, path: &Path, field: &str) -> Option<folder::File> {
    if field == "audio" {
        let (seconds, sample_rate) = audio_facts(ffprobe, path)?;
        let duration_ms = (seconds * 1000.0).round() as u64;
        return (duration_ms > 0).then(|| folder::File { duration_ms, sample_rate, audio_measured: true, ..Default::default() });
    }
    if field != "video" && let Some((width, height, may_have_alpha)) = image_header_info(path) {
        let alpha = if may_have_alpha {
            transparent_share_fast(path).unwrap_or_else(|| transparent_share(ffmpeg, path))
        } else {
            0.0
        };
        return Some(folder::File {
            width: u64::from(width),
            height: u64::from(height),
            alpha,
            ..Default::default()
        });
    }
    let probe = probe(ffprobe, path, false).ok()?;
    let (width, height) = probe.size;
    Some(match field {
        "video" => folder::File {
            width, height, display_aspect: probe.display_aspect, fps: probe.rate, frames: probe.frames,
            sample_rate: probe.sound.and_then(|sound| sound.sample_rate).filter(|&hz| hz > 0),
            ..Default::default()
        },
        // As it's drawn: a camera's JPEG turned a quarter by its EXIF is as tall as it's wide (cl-918).
        _ => {
            let (width, height) = if orientation(path) >= 5 { (height, width) } else { (width, height) };
            folder::File { width, height, alpha: transparent_share(ffmpeg, path), ..Default::default() }
        }
    })
}

/// A PNG's, GIF's, WebP's or JPEG's displayed size `(width, height)` and whether it may contain
/// transparency (`may_have_alpha`), read directly from its header via `strassen_media::image::probe_file`
/// without spawning ffprobe/ffmpeg (cl-1365).
pub(crate) fn image_header_info(path: &Path) -> Option<(u32, u32, bool)> {
    let header = strassen_media::image::probe_file(path)?;
    Some((header.width, header.height, header.alpha))
}

/// A PNG's, GIF's, WebP's or JPEG's size as it's drawn, read from its header: what ffprobe measures of it, a JPEG turned by its EXIF as
/// `measured` turns it. None for any other, which waits for ffprobe: an AVIF's or HEIC's size needs its item boxes walked, and a video's
/// what ffprobe says of its stream, not its container's track header.
pub(crate) fn shape_of(path: &Path) -> Option<(u64, u64)> {
    let (width, height, _) = image_header_info(path)?;
    Some((u64::from(width), u64::from(height)))
}

/// A JPEG's EXIF orientation, 1 to 8, which every browser draws it by: 1 for one that says none, or anything else.
pub(crate) fn orientation(path: &Path) -> u8 {
    strassen_media::image::probe_jpeg_orientation_file(path)
}

/// How many frames the video at `path` holds, when ffprobe reads it.
pub(crate) fn frames_of(ffprobe: &Path, path: &Path) -> Option<u64> {
    probe(ffprobe, path, false).ok().map(|probe| probe.frames)
}

/// How long the video or sound at `path` lasts, as its container says.
pub(crate) fn seconds_of(ffprobe: &Path, path: &Path) -> Option<f64> {
    let args = ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"];
    let done = Media::new(ffprobe).args(args).input(path).output().ok()?;
    String::from_utf8_lossy(&done.stdout).trim().parse().ok()
}

fn audio_facts(ffprobe: &Path, path: &Path) -> Option<(f64, Option<u64>)> {
    let result = Media::new(ffprobe)
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries",
            "stream=codec_name,duration,sample_rate:format=duration,format_name", "-of", "json"])
        .input(path).output().ok()?;
    if !result.status.success() { return None; }
    let data: Value = serde_json::from_slice(&result.stdout).ok()?;
    let stream = data["streams"].get(0)?;
    let seconds = |value: &Value| {
        let time: f64 = value.as_str()?.parse().ok()?;
        (time.is_finite() && time > 0.0).then_some(time)
    };
    let duration = seconds(&data["format"]["duration"]).or_else(|| seconds(&stream["duration"]))?;
    // An MP3's container duration counts its encoder delay and end padding, or not, by ffprobe's version: its frames' own span says it.
    let sample_rate = number(&stream["sample_rate"]).filter(|&rate| rate > 0);
    if data["format"]["format_name"] == "mp3" && let Some(rate) = sample_rate {
        return Some((mp3_seconds(ffprobe, path, duration, rate).filter(|&time| time > 0.0).unwrap_or(duration), sample_rate));
    }
    Some((duration, sample_rate))
}

/// An MP3's playable seconds: its first frame to its last one's end, less the encoder delay and end padding its edge packets declare
/// (`Skip Samples`). It reads the first packet and the last second only.
fn mp3_seconds(ffprobe: &Path, path: &Path, duration: f64, rate: u64) -> Option<f64> {
    let intervals = if duration <= 1.0 { "%".to_owned() } else { format!("%+#1,{:.6}%", duration - 1.0) };
    let result = Media::new(ffprobe)
        .args(["-v", "error", "-select_streams", "a:0", "-read_intervals", &intervals, "-show_packets", "-show_entries",
            "packet=pts_time,duration_time:packet_side_data=side_data_type,skip_samples,discard_padding", "-of", "json"])
        .input(path).output().ok()?;
    if !result.status.success() { return None; }
    let data: Value = serde_json::from_slice(&result.stdout).ok()?;
    let packets = data["packets"].as_array()?;
    let time = |value: &Value| value.as_str()?.parse::<f64>().ok().filter(|time| time.is_finite());
    let (first, last) = (packets.first()?, packets.last()?);
    let span = time(&last["pts_time"])? + time(&last["duration_time"])? - time(&first["pts_time"])?;
    let padding = packets.iter()
        .flat_map(|packet| packet["side_data_list"].as_array().into_iter().flatten())
        .filter(|side| side["side_data_type"] == "Skip Samples");
    let head = padding.clone().filter_map(|side| number(&side["skip_samples"])).max().unwrap_or(0);
    let tail = padding.filter_map(|side| number(&side["discard_padding"])).max().unwrap_or(0);
    Some(span - head.checked_add(tail)? as f64 / rate as f64)
}

/// Display geometry from just the video header, for a file whose other measurements are already known.
pub(crate) fn display_aspect(ffprobe: &Path, path: &Path) -> Option<f64> {
    let done = Media::new(ffprobe)
        .args(["-v", "error", "-select_streams", "V:0", "-show_entries",
            "stream=width,height,display_aspect_ratio,sample_aspect_ratio:stream_tags=rotate:stream_side_data=rotation", "-of", "json"])
        .input(path).output().ok()?;
    let data: Value = serde_json::from_slice(&done.stdout).ok()?;
    video_aspect(data["streams"].get(0)?)
}

fn stream_rotation(stream: &Value) -> i64 {
    stream["side_data_list"]
        .as_array()
        .and_then(|items| items.iter().find_map(|item| item["rotation"].as_i64()))
        .or_else(|| stream["tags"]["rotate"].as_str()?.parse().ok())
        .unwrap_or(0)
}

fn stream_nonsquare_sar(stream: &Value) -> bool {
    stream["sample_aspect_ratio"]
        .as_str()
        .and_then(|text| text.split_once(':'))
        .and_then(|(w, h)| Some((w.parse::<u64>().ok()?, h.parse::<u64>().ok()?)))
        .is_some_and(|(w, h)| w > 0 && h > 0 && w != h)
}

fn video_aspect(stream: &Value) -> Option<f64> {
    let ratio = |value: &Value| {
        let (width, height) = value.as_str()?.split_once(':')?;
        let (width, height) = (width.parse::<u64>().ok()?, height.parse::<u64>().ok()?);
        (width > 0 && height > 0).then(|| width as f64 / height as f64)
    };
    let display = ratio(&stream["display_aspect_ratio"]).or_else(|| {
        let (width, height) = (number(&stream["width"])?, number(&stream["height"])?);
        (width > 0 && height > 0).then(|| width as f64 / height as f64 * ratio(&stream["sample_aspect_ratio"]).unwrap_or(1.0))
    })?;
    let rotation = stream_rotation(stream);
    Some(if rotation.rem_euclid(180) == 90 { display.recip() } else { display })
}

/// Whether the picture at `path` has an alpha channel, or a palette that may.
pub(crate) fn has_alpha(ffprobe: &Path, path: &Path) -> bool {
    if let Some((_, _, may_have_alpha)) = image_header_info(path) {
        return may_have_alpha;
    }
    let args = ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt", "-of", "csv=p=0"];
    let Ok(done) = Media::new(ffprobe).args(args).input(path).output() else { return false };
    let format = String::from_utf8_lossy(&done.stdout);
    ["rgba", "bgra", "argb", "abgr", "ya", "gbrap", "pal8"].iter().any(|alpha| format.contains(alpha))
}

/// What the edit needs of the video at `path`; its keyframes only with `keys`.
fn probe(ffprobe: &Path, path: &Path, keys: bool) -> Result<Probe, Error> {
    let read = |args: &[&str]| -> Result<Vec<u8>, Error> {
        let done = Media::new(ffprobe)
            .args(["-v", "error"])
            .args(args)
            .input(path)
            .output()
            .map_err(|e| wont_start("ffprobe", &e))?;
        Ok(done.stdout)
    };
    let read_json: Value = serde_json::from_slice(&read(&[
        "-count_packets",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,display_aspect_ratio,sample_aspect_ratio,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,nb_read_packets,bit_rate,sample_rate,channels:stream_disposition=attached_pic:stream_tags=rotate:stream_side_data=rotation:format=duration,bit_rate,start_time",
        "-of",
        "json",
    ])?)
    .unwrap_or_default();
    let streams = read_json["streams"].as_array().cloned().unwrap_or_default();
    let video = streams.iter().find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"].as_u64() != Some(1)).cloned().unwrap_or_default();
    let (Some(width), Some(height)) = (video["width"].as_u64(), video["height"].as_u64()) else {
        return Err(failed(format!("ffprobe can't find a video in {}.", path.display())));
    };
    let rate_text = video["r_frame_rate"].as_str().unwrap_or("24/1").to_owned();
    let per_second = |rate: &Value| -> Option<f64> {
        let (frames, seconds) = rate.as_str()?.split_once('/')?;
        let rate = frames.parse::<f64>().ok()? / seconds.parse::<f64>().ok()?;
        (rate.is_finite() && rate > 0.0).then_some(rate)
    };
    let even = per_second(&video["r_frame_rate"]).unwrap_or(24.0);
    let rate = per_second(&video["avg_frame_rate"]).unwrap_or(even);
    let pix_fmt = video["pix_fmt"].as_str().unwrap_or("yuv420p").to_owned();
    let codec = video["codec_name"].as_str().unwrap_or("");
    let seconds = read_json["format"]["duration"].as_str().and_then(|d| d.parse().ok()).unwrap_or(0.0);
    let start = read_json["format"]["start_time"].as_str().and_then(|d| d.parse::<f64>().ok()).unwrap_or(0.0);
    let keys = match keys {
        true => read(&["-select_streams", "V:0", "-skip_frame", "nokey", "-show_entries", "frame=pts_time", "-of", "csv=p=0"])?,
        false => vec![],
    };
    let keys = (String::from_utf8_lossy(&keys).lines())
        .filter_map(|line| line.trim().trim_end_matches(',').parse::<f64>().ok())
        .map(|at| ((at - start) * rate).round().max(0.0) as u64)
        .collect();
    Ok(Probe {
        video: format!("{codec} {width}x{height} {pix_fmt} {rate_text}"),
        size: (width, height),
        display_aspect: video_aspect(&video),
        nonsquare_sar: stream_nonsquare_sar(&video),
        rotated: stream_rotation(&video).rem_euclid(360) != 0,
        pix_fmt,
        rate,
        rate_text,
        steady: (rate - even).abs() <= 0.01,
        frames: (number(&video["nb_frames"]).or_else(|| number(&video["nb_read_packets"])))
            .unwrap_or_else(|| (seconds * rate).floor() as u64),
        video_bit_rate: number(&video["bit_rate"]).or_else(|| number(&read_json["format"]["bit_rate"])),
        sound: streams.iter().find(|s| s["codec_type"] == "audio").map(|audio| Sound {
            bit_rate: number(&audio["bit_rate"]),
            sample_rate: number(&audio["sample_rate"]),
            channels: number(&audio["channels"]),
        }),
        keys,
    })
}

/// A number ffprobe wrote, as a string or a number.
fn number(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| value.as_str()?.parse().ok())
}

/// An ffmpeg run that writes over its output and says only what fails.
fn quiet(ffmpeg: &Path) -> Media {
    let mut run = Media::new(ffmpeg);
    run.args(["-y", "-v", "error"]);
    run
}

/// One ffmpeg run, `frame` told each frame count it reports. It's killed once that answers false.
fn run_counting(ffmpeg: &mut Media, frame: &dyn Fn(u64) -> bool) -> Result<(), Error> {
    let started = ffmpeg.piped();
    let mut child = started.map_err(|e| failed(format!("ffmpeg didn't start: {e}.")))?;
    let (stdout, stderr) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
    // What it says goes on two pipes, each read as it comes, so a full one stops nothing.
    let said = std::thread::spawn(move || std::io::read_to_string(stderr).unwrap_or_default());
    for line in std::io::BufRead::lines(std::io::BufReader::new(stdout)).map_while(Result::ok) {
        if let Some(count) = line.strip_prefix("frame=").and_then(|count| count.trim().parse().ok()) {
            if !frame(count) { let _ = child.kill(); }
        }
    }
    let status = child.wait().map_err(|e| failed(format!("ffmpeg failed: {e}.")))?;
    let said = said.join().unwrap_or_default();
    match status.success() {
        true => Ok(()),
        false => Err(failed(format!("ffmpeg couldn't cut the edit: {}", said.trim()))),
    }
}

/// One ffmpeg run, refused with what it said when it fails.
fn run(ffmpeg: &mut Media) -> Result<(), Error> {
    let done = ffmpeg.output().map_err(|e| wont_start("ffmpeg", &e))?;
    match done.status.success() {
        true => Ok(()),
        false => {
            Err(failed(format!("ffmpeg couldn't cut the edit: {}", String::from_utf8_lossy(&done.stderr).trim())))
        }
    }
}

fn failed(message: String) -> Error {
    Error::new(Kind::Unavailable, "edit_failed", message)
}

const TOOL_WONT_START: &str = "edit_tool_wont_start";

/// No clip's doing: every cut here would meet it.
fn wont_start(tool: &str, error: &std::io::Error) -> Error {
    Error::new(Kind::Unavailable, TOOL_WONT_START, format!("{tool} didn't start: {error}.")).next("cozy doctor")
}

/// Each file `value`, a request by its digests, names: its field, path and digest.
pub(crate) fn files_in(value: &Value, folder: &Folder, lock: &Lock, clips: &HashMap<String, PathBuf>) -> Vec<(String, PathBuf, String)> {
    fn walk(value: &Value, at: String, folder: &Folder, lock: &Lock, clips: &HashMap<String, PathBuf>, found: &mut Vec<(String, PathBuf, String)>) {
        let under = |key: String| if at.is_empty() { key } else { format!("{at}.{key}") };
        match value {
            Value::Object(fields) => fields.iter().for_each(|(key, value)| walk(value, under(key.clone()), folder, lock, clips, found)),
            Value::Array(items) => items.iter().enumerate().for_each(|(n, value)| walk(value, under(n.to_string()), folder, lock, clips, found)),
            Value::String(text) => {
                if let Some(file) = lock.files.get(text)
                    && let Some(path) = folder.path(&file.path)
                {
                    found.push((at, path, text.clone()));
                } else if let Some(clip) = clips.get(text) {
                    found.push((at, clip.clone(), text.clone()));
                }
            }
            _ => {}
        }
    }
    let mut found = vec![];
    walk(value, String::new(), folder, lock, clips, &mut found);
    found
}

/// Maximum file size decoded in-process on the pure-Rust image fast path (64 MiB).
const MAX_FAST_IMAGE_BYTES: u64 = 64 << 20;
/// Maximum pixel count decoded in-process on the pure-Rust image fast path (64 MP -> 256 MiB RGBA).
const MAX_FAST_IMAGE_PIXELS: usize = 64_000_000;

/// Pure-Rust in-process RGBA8 decoder for standard lossless WebP (`VP8L`) and 8-bit non-interlaced
/// PNG images, avoiding `ffmpeg` subprocess overhead for generated outputs. Returns `None` for
/// JPEGs, GIFs, lossy WebP, exotic PNGs, or oversized inputs so callers fall back to `ffmpeg`.
pub(crate) fn decode_image_rgba_fast(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_FAST_IMAGE_BYTES {
        return None;
    }
    let (width, height, _) = image_header_info(path)?;
    let pixels = (width as usize).checked_mul(height as usize)?;
    if pixels == 0 || pixels > MAX_FAST_IMAGE_PIXELS {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() >= 16 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" && &bytes[12..16] == b"VP8L" {
        let (rgba, w, h) = cozy_runtime::strassen_media::decode_webp_lossless_rgba(&bytes).ok()?;
        return Some((w, h, rgba));
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return cozy_runtime::strassen_media::image::try_decode_png(&bytes, true);
    }
    None
}

/// Pure-Rust share of fully transparent pixels (`alpha == 0`) for standard WebP `VP8L` and 8-bit
/// PNG images; returns `None` to fall back to `ffmpeg alphaextract` for other formats.
pub(crate) fn transparent_share_fast(path: &Path) -> Option<f64> {
    let (w, h, rgba) = decode_image_rgba_fast(path)?;
    let total = (w as usize).checked_mul(h as usize)?;
    if total == 0 {
        return Some(0.0);
    }
    let transparent = rgba.as_chunks::<4>().0.iter().filter(|px| px[3] == 0).count();
    Some(transparent as f64 / total as f64)
}

/// Fast in-process image measurements (`width`, `height`, `alpha`) without spawning `ffprobe` or
/// `ffmpeg`. Returns `None` if the image format requires `ffmpeg` fallback.
pub(crate) fn image_facts_fast(path: &Path) -> Option<folder::File> {
    let (width, height, may_have_alpha) = image_header_info(path)?;
    let alpha = if may_have_alpha { transparent_share_fast(path)? } else { 0.0 };
    Some(folder::File {
        width: u64::from(width),
        height: u64::from(height),
        alpha,
        ..Default::default()
    })
}

/// The share of `picture`'s pixels that are fully transparent; none if it can't be read.
pub(crate) fn transparent_share(ffmpeg: &Path, picture: &Path) -> f64 {
    let read = Media::new(ffmpeg)
        .args(["-v", "error", "-filter_threads", "1", "-threads", "1"])
        .input(picture)
        .args(["-frames:v", "1", "-vf", "format=rgba,alphaextract", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .output();
    match read {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            out.stdout.iter().filter(|alpha| **alpha == 0).count() as f64 / out.stdout.len() as f64
        }
        _ => 0.0,
    }
}

/// The frame of `video` at `at` seconds (None: its last) as a PNG in `dir`. A take is what its function made, so one that ends
/// before that gives its last frame: the bool says so. `look`: the filters it goes through.
/// `called`: what its name begins with.
pub(crate) fn frame(ffmpeg: &Path, video: &Path, at: Option<f64>, look: Option<&str>, (dir, called): (&Path, &str)) -> Result<(tempfile::NamedTempFile, bool), Error> {
    let io = |e: std::io::Error| Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't take a frame from {}: {e}.", video.display()));
    let frame = tempfile::Builder::new().prefix(called).suffix(".png").tempfile_in(dir).map_err(io)?;
    let grab = |seek: Vec<String>, once: bool| {
        let mut command = quiet(ffmpeg);
        command.args(seek).input(video);
        if let Some(look) = look { command.args(["-vf", look]); }
        command.args(if once { &["-frames:v", "1", "-update", "1"][..] } else { &["-update", "1"][..] }).arg(frame.path());
        let done = command.output();
        let empty = std::fs::metadata(frame.path()).map_or(true, |meta| meta.len() == 0);
        (done, empty)
    };
    // Its last frame: the frames of its last second, each over the one before.
    let last = || grab(vec!["-sseof".into(), "-1".into()], false).0;
    let (done, past) = match at {
        None => (last(), false),
        Some(at) => match grab(vec!["-ss".into(), format!("{at}")], true) {
            (Ok(done), false) if done.status.success() => (Ok(done), false),
            _ => (last(), true),
        },
    };
    let done = done.map_err(io)?;
    if !done.status.success() || std::fs::metadata(frame.path()).map_or(0, |m| m.len()) == 0 {
        let said = format!("{} has no frame Cozy can use ({}).", video.display(), String::from_utf8_lossy(&done.stderr).trim());
        return Err(Error::new(Kind::Validation, "frame_missing", said));
    }
    Ok((frame, past))
}

/// `from`, a file of the project's, as `to` at its root: a hard link, else a copy; a reader never meets half a file.
pub(crate) fn publish(from: &Path, to: &Path) -> std::io::Result<()> {
    let part = to.with_file_name(format!(".{}.part", to.file_name().expect("a name").to_string_lossy()));
    let _ = std::fs::remove_file(&part);
    // A real file of its own, whatever a person does to it; `copy` clones where the filesystem can.
    std::fs::copy(from, &part)?;
    writable(&part)?;
    platform::durable::rename_over(&part, to)
}

#[cfg(unix)]
fn writable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644))
}

#[cfg(not(unix))]
fn writable(path: &Path) -> std::io::Result<()> {
    let mut permissions = std::fs::metadata(path)?.permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    std::fs::set_permissions(path, permissions)
}

/// Whether the film at `path` still shares its bytes with `files/`, as one a cozy before this published does: writing to it would write there.
#[cfg(unix)]
pub(crate) fn shares_bytes(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::metadata(path).is_ok_and(|meta| meta.nlink() > 1)
}

#[cfg(not(unix))]
pub(crate) fn shares_bytes(_: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn png_chunk(chunk_type: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        out.extend_from_slice(&[0u8; 4]); // CRC placeholder (not validated by header inspector)
        out
    }

    fn make_png(width: u32, height: u32, color_type: u8, extra_chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        bytes.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        for (chunk_type, data) in extra_chunks {
            bytes.extend_from_slice(&png_chunk(chunk_type, data));
        }
        bytes.extend_from_slice(&png_chunk(b"IDAT", &[0u8; 4]));
        bytes.extend_from_slice(&png_chunk(b"IEND", &[]));
        bytes
    }

    fn make_jpeg(width: u16, height: u16) -> Vec<u8> {
        let mut bytes = vec![0xff, 0xd8];
        // APP0 JFIF stub
        bytes.extend_from_slice(&[0xff, 0xe0, 0x00, 0x06, b'J', b'F', b'I', b'F']);
        // SOF0 segment: length=11, precision=8, height, width, components=3
        bytes.extend_from_slice(&[0xff, 0xc0, 0x00, 0x0b, 0x08]);
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&[0x03, 0x01, 0x11, 0x00]);
        bytes.extend_from_slice(&[0xff, 0xd9]);
        bytes
    }

    fn make_webp_vp8(width: u16, height: u16) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&24u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBP");
        bytes.extend_from_slice(b"VP8 ");
        bytes.extend_from_slice(&12u32.to_le_bytes());
        bytes.extend_from_slice(&[0x00, 0x00, 0x00]); // 3-byte frame tag
        bytes.extend_from_slice(&[0x9d, 0x01, 0x2a]); // VP8 start code
        bytes.extend_from_slice(&width.to_le_bytes());
        bytes.extend_from_slice(&height.to_le_bytes());
        bytes
    }

    fn make_webp_vp8l(width: u32, height: u32, alpha_is_used: bool) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(28);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&20u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBP");
        bytes.extend_from_slice(b"VP8L");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.push(0x2f);
        let bits = ((width - 1) & 0x3fff)
            | (((height - 1) & 0x3fff) << 14)
            | (u32::from(alpha_is_used) << 28);
        bytes.extend_from_slice(&bits.to_le_bytes());
        bytes
    }

    fn make_webp_vp8x(width: u32, height: u32, flags: u8) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(30);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&22u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBP");
        bytes.extend_from_slice(b"VP8X");
        bytes.extend_from_slice(&10u32.to_le_bytes());
        bytes.push(flags);
        bytes.extend_from_slice(&[0u8; 3]); // reserved
        let w = width - 1;
        let h = height - 1;
        bytes.extend_from_slice(&[w as u8, (w >> 8) as u8, (w >> 16) as u8]);
        bytes.extend_from_slice(&[h as u8, (h >> 8) as u8, (h >> 16) as u8]);
        bytes
    }

    #[test]
    fn image_header_info_jpeg_png_webp_gif_and_corrupt() {
        let dir = tempfile::tempdir().unwrap();

        let jpg = write_bytes(dir.path(), "photo.jpg", &make_jpeg(1920, 1080));
        assert_eq!(image_header_info(&jpg), Some((1920, 1080, false)));
        assert_eq!(shape_of(&jpg), Some((1920, 1080)));

        let rgb_png = write_bytes(dir.path(), "rgb.png", &make_png(1024, 768, 2, &[(b"sRGB", &[0])]));
        assert_eq!(image_header_info(&rgb_png), Some((1024, 768, false)));

        let gray_png = write_bytes(dir.path(), "gray.png", &make_png(512, 512, 0, &[]));
        assert_eq!(image_header_info(&gray_png), Some((512, 512, false)));

        let rgba_png = write_bytes(dir.path(), "rgba.png", &make_png(800, 600, 6, &[]));
        assert_eq!(image_header_info(&rgba_png), Some((800, 600, true)));

        let gray_alpha_png = write_bytes(dir.path(), "ga.png", &make_png(320, 240, 4, &[]));
        assert_eq!(image_header_info(&gray_alpha_png), Some((320, 240, true)));

        let indexed_png = write_bytes(dir.path(), "pal.png", &make_png(256, 128, 3, &[]));
        assert_eq!(image_header_info(&indexed_png), Some((256, 128, true)));

        let trns_png = write_bytes(dir.path(), "trns.png", &make_png(640, 480, 2, &[(b"tRNS", &[0, 0, 0, 0, 0, 0])]));
        assert_eq!(image_header_info(&trns_png), Some((640, 480, true)));

        let vp8 = write_bytes(dir.path(), "lossy.webp", &make_webp_vp8(1280, 720));
        assert_eq!(image_header_info(&vp8), Some((1280, 720, false)));

        let vp8l_opaque = write_bytes(dir.path(), "lossless_opaque.webp", &make_webp_vp8l(1024, 1024, false));
        assert_eq!(image_header_info(&vp8l_opaque), Some((1024, 1024, false)));

        let vp8l_alpha = write_bytes(dir.path(), "lossless_alpha.webp", &make_webp_vp8l(1024, 1024, true));
        assert_eq!(image_header_info(&vp8l_alpha), Some((1024, 1024, true)));

        let vp8x_opaque = write_bytes(dir.path(), "ext_opaque.webp", &make_webp_vp8x(2048, 1536, 0x00));
        assert_eq!(image_header_info(&vp8x_opaque), Some((2048, 1536, false)));

        let vp8x_alpha = write_bytes(dir.path(), "ext_alpha.webp", &make_webp_vp8x(2048, 1536, 0x10));
        assert_eq!(image_header_info(&vp8x_alpha), Some((2048, 1536, true)));

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&400u16.to_le_bytes());
        gif.extend_from_slice(&300u16.to_le_bytes());
        let gif_path = write_bytes(dir.path(), "anim.gif", &gif);
        assert_eq!(image_header_info(&gif_path), Some((400, 300, true)));

        // Truncated / corrupt headers return None cleanly.
        let truncated_png = write_bytes(dir.path(), "trunc.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR");
        assert_eq!(image_header_info(&truncated_png), None);

        let bad_jpeg = write_bytes(dir.path(), "bad.jpg", &[0xff, 0xd8, 0xff, 0xe0, 0x00, 0x01]);
        assert_eq!(image_header_info(&bad_jpeg), None);

        let truncated_webp = write_bytes(dir.path(), "trunc.webp", b"RIFF\x0c\x00\x00\x00WEBPVP8X");
        assert_eq!(image_header_info(&truncated_webp), None);

        let unknown = write_bytes(dir.path(), "text.bin", b"not an image at all");
        assert_eq!(image_header_info(&unknown), None);
    }

    /// The film of a wide, an upright and a square clip in a frame of 16:9: each over all of it or whole with black beside it, never
    /// stretched, and one clip its own way. One that only rounds the frame's size has no slivers.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn clips_fill_the_frame_or_fit_in_it() {
        let root = tempfile::tempdir().unwrap();
        let (ffmpeg, ffprobe, folder) = (Path::new("ffmpeg"), Path::new("ffprobe"), Folder::at(root.path()));
        std::fs::create_dir_all(root.path().join("files")).unwrap();
        // Grey, with a white square of half its short edge at the middle.
        let piece = |name: &str, width: u64, height: u64, framing: Framing| {
            let still = name == "square";
            let file = format!("files/{name}.{}", if still { "png" } else { "mp4" });
            let (path, side) = (root.path().join(&file), width.min(height) / 2);
            let picture = format!("color=c=0x808080:s={width}x{height}:r=24:d=1,drawbox=x=(iw-{side})/2:y=(ih-{side})/2:w={side}:h={side}:c=white:t=fill");
            let mut made = quiet(ffmpeg);
            made.args(["-f", "lavfi", "-i", &picture]).args(if still { &["-frames:v", "1"][..] } else { &["-c:v", "libx264", "-pix_fmt", "yuv420p"][..] }).arg(&path);
            run(&mut made).unwrap();
            let shape = (!still).then_some(Shape { width, height, fps: 24.0, frames: 24 });
            Piece { asset: name.into(), path, digest: format!("sha256:{name:x<64}"), file, shape, still, start: 0, end: 12, framing, at: None, row: 0 }
        };
        let canvas = |fields: Value| Canvas::of(fields.as_object().unwrap(), &mut vec![]);
        // Each clip's first frame of the film: the grey of its left rim, its top, its middle, and how wide and high the white is there.
        let film = |pieces: &[Piece], canvas: &Canvas| {
            let (made, path) = cut(ffmpeg, ffprobe, &folder, pieces, canvas, "film.mp4", &root.path().join("cache"), &|_| true, true).unwrap();
            assert_eq!(made.frames, 12 * pieces.len() as u64);
            let (width, height) = probe(ffprobe, &path, false).unwrap().size;
            let seen: Vec<_> = (0..pieces.len()).map(|n| {
                let pick = format!("select=eq(n\\,{}),format=gray", n * 12 + 6);
                let grey = Media::new(ffmpeg).args(["-v", "error"]).input(&path).args(["-vf", &pick, "-frames:v", "1", "-f", "rawvideo", "-"]).output().unwrap().stdout;
                assert_eq!(grey.len() as u64, width * height);
                let at = |x: u64, y: u64| grey[(y * width + x) as usize];
                let is = |x, y| match at(x, y) { 0..24 => "black", 100..160 => "grey", 230.. => "white", other => panic!("{other} at {x}, {y}") };
                let white = |line: &dyn Fn(u64) -> u8, long: u64| (0..long).filter(|at| line(*at) > 200).count() as i64;
                ([is(4, height / 2), is(width / 2, 4), is(width / 2, height / 2)], white(&|x| at(x, height / 2), width), white(&|y| at(width / 2, y), height))
            }).collect();
            let otio: Value = serde_json::from_slice(&std::fs::read(root.path().join("film.otio")).unwrap()).unwrap();
            ((width, height), seen, otio)
        };
        let clips = |framing| [piece("wide", 640, 360, framing), piece("tall", 360, 640, framing), piece("square", 480, 480, framing)];
        let near = |a: i64, b: i64| assert!((a - b).abs() <= 6, "{a} isn't {b}");
        for (framing, sides, whites) in [(Framing::Fill, "grey", [180, 320, 320]), (Framing::Fit, "black", [180, 101, 180])] {
            let (size, seen, otio) = film(&clips(framing), &canvas(json!({"aspect_ratio": "16:9", "framing": framing})));
            assert_eq!(size, (640, 360));
            assert_eq!(seen.iter().map(|(is, ..)| *is).collect::<Vec<_>>(), [["grey", "grey", "white"], [sides, "grey", "white"], [sides, "grey", "white"]], "{framing:?}");
            for ((_, across, down), white) in seen.into_iter().zip(whites) {
                near(across, white);
                near(down, white);
            }
            let held = &otio["metadata"]["cozy"];
            assert_eq!((&held["width"], &held["height"], &held["framing"]), (&json!(640), &json!(360), &json!(framing)));
            let own: Vec<_> = otio["tracks"]["children"][0]["children"].as_array().unwrap().iter().map(|clip| clip["metadata"]["cozy"]["framing"].clone()).collect();
            assert_eq!(own, if framing == Framing::Fit { [Value::Null, json!("fit"), json!("fit")] } else { [Value::Null, Value::Null, Value::Null] });
        }
        // Put later, a clip has black and silence before it, joined by copying or encoded whole; put where another one is, it follows that.
        let mut apart = [piece("wide", 640, 360, Framing::Fill), piece("wide", 640, 360, Framing::Fill), piece("wide", 640, 360, Framing::Fill)];
        (apart[0].at, apart[1].at, apart[2].at) = (Some(6), Some(30), Some(3));
        for fast in [true, false] {
            let (made, path) = cut(ffmpeg, ffprobe, &folder, &apart, &canvas(json!({})), "apart.mp4", &root.path().join("cache"), &|_| true, fast).unwrap();
            assert_eq!((made.frames, probe(ffprobe, &path, true).unwrap().frames), (54, 54), "fast: {fast}");
            let lit: Vec<bool> = [2, 9, 20, 32, 44, 52].into_iter().map(|n| {
                let pick = format!("select=eq(n\\,{n}),scale=1:1,format=gray");
                Media::new(ffmpeg).args(["-v", "error"]).input(&path).args(["-vf", &pick, "-frames:v", "1", "-f", "rawvideo", "-"]).output().unwrap().stdout[0] > 60
            }).collect();
            assert_eq!(lit, [false, true, false, true, true, true], "fast: {fast}");
        }
        let otio: Value = serde_json::from_slice(&std::fs::read(root.path().join("apart.otio")).unwrap()).unwrap();
        for track in otio["tracks"]["children"].as_array().unwrap() {
            let lasts = |item: &Value| (item["OTIO_SCHEMA"] == "Gap.1", item["source_range"]["duration"]["value"].as_f64().unwrap());
            let items: Vec<_> = track["children"].as_array().unwrap().iter().map(lasts).collect();
            assert_eq!(items.iter().map(|(_, frames)| frames).sum::<f64>(), 54.0);
            assert_eq!([items[0], items[2]], [(true, 6.0), (true, 12.0)]);
        }
        let mut mixed = clips(Framing::Fill);
        mixed[1].framing = Framing::Fit;
        let (_, seen, _) = film(&mixed, &canvas(json!({"aspect_ratio": "16:9"})));
        assert_eq!(seen.iter().map(|(is, ..)| is[0]).collect::<Vec<_>>(), ["grey", "black", "grey"]);
        // An upright frame has the black above and below; one with no shape of its own has the ratio nearest its first clip's.
        let (size, seen, _) = film(&clips(Framing::Fit), &canvas(json!({"aspect_ratio": "9:16", "framing": "fit"})));
        assert_eq!((size, seen[0].0, seen[1].0), ((360, 640), ["grey", "black", "white"], ["grey", "grey", "white"]));
        let (size, seen, _) = film(&[piece("near", 624, 352, Framing::Fit), piece("wide", 640, 360, Framing::Fit)], &canvas(json!({})));
        assert_eq!((size, seen[1].0), ((624, 352), ["grey", "grey", "white"]));
        let (size, ..) = film(&[piece("odd", 500, 350, Framing::Fit)], &canvas(json!({})));
        assert_eq!(size, (526, 350), "3:2 at its short edge");

        // Anamorphic (non-square SAR) and display-rotated phone clips match their displayed shape without stretching.
        let anamorphic_path = root.path().join("files/anamorphic.mp4");
        let mut made = quiet(ffmpeg);
        made.args(["-f", "lavfi", "-i", "color=c=0x808080:s=480x360:r=24:d=1,drawbox=x=172:y=90:w=135:h=180:c=white:t=fill,setsar=4/3"])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
            .arg(&anamorphic_path);
        run(&mut made).unwrap();
        let anamorphic = Piece {
            asset: "anamorphic".into(),
            path: anamorphic_path,
            digest: format!("sha256:{:x<64}", "anamorphic"),
            file: "files/anamorphic.mp4".into(),
            shape: Some(Shape { width: 480, height: 360, fps: 24.0, frames: 24 }),
            still: false,
            start: 0,
            end: 12,
            framing: Framing::Fit,
            at: None,
            row: 0,
        };
        let (size, seen, otio) = film(&[anamorphic], &canvas(json!({"aspect_ratio": "16:9", "framing": "fit"})));
        assert_eq!(size, (640, 360), "anamorphic 480x360 SAR 4:3 displays as 16:9 (640x360)");
        assert_eq!(seen[0].0, ["grey", "grey", "white"]);
        near(seen[0].1, 180);
        near(seen[0].2, 180);
        assert_eq!(otio["tracks"]["children"][0]["children"][0]["metadata"]["cozy"]["framing"], Value::Null);

        let rotated_src = root.path().join("files/rotated_src.mp4");
        let rotated_path = root.path().join("files/rotated.mp4");
        let mut made = quiet(ffmpeg);
        made.args(["-f", "lavfi", "-i", "color=c=0x808080:s=640x360:r=24:d=1,drawbox=x=230:y=90:w=180:h=180:c=white:t=fill"])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
            .arg(&rotated_src);
        run(&mut made).unwrap();
        let mut tag = quiet(ffmpeg);
        tag.args(["-display_rotation:v:0", "90"]).input(&rotated_src).args(["-c", "copy"]).arg(&rotated_path);
        run(&mut tag).unwrap();
        let rotated = Piece {
            asset: "rotated".into(),
            path: rotated_path,
            digest: format!("sha256:{:x<64}", "rotated"),
            file: "files/rotated.mp4".into(),
            shape: Some(Shape { width: 640, height: 360, fps: 24.0, frames: 24 }),
            still: false,
            start: 0,
            end: 12,
            framing: Framing::Fit,
            at: None,
            row: 0,
        };
        let (size, seen, _) = film(&[rotated], &canvas(json!({})));
        assert_eq!(size, (360, 640), "90-degree rotated 640x360 clip gets an upright 9:16 canvas");
        assert_eq!(seen[0].0, ["grey", "grey", "white"]);
        near(seen[0].1, 180);
        near(seen[0].2, 180);
        let rotated_fit = Piece {
            asset: "rotated".into(),
            path: root.path().join("files/rotated.mp4"),
            digest: format!("sha256:{:x<64}", "rotated"),
            file: "files/rotated.mp4".into(),
            shape: Some(Shape { width: 640, height: 360, fps: 24.0, frames: 24 }),
            still: false,
            start: 0,
            end: 12,
            framing: Framing::Fit,
            at: None,
            row: 0,
        };
        let (size, seen, otio) = film(&[rotated_fit], &canvas(json!({"aspect_ratio": "16:9", "framing": "fit"})));
        assert_eq!(size, (640, 360));
        assert_eq!(seen[0].0, ["black", "grey", "white"], "rotated upright clip pillarboxes in 16:9 Fit");
        near(seen[0].1, 101);
        near(seen[0].2, 101);
        assert_eq!(otio["tracks"]["children"][0]["children"][0]["metadata"]["cozy"]["framing"], json!("fit"));
    }

    /// A title card saved as a video has next to no bitrate. Cut from it, joined by copying or encoded whole, it keeps its colour.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn a_flat_clip_keeps_its_colour() {
        let root = tempfile::tempdir().unwrap();
        let (ffmpeg, ffprobe, folder) = (Path::new("ffmpeg"), Path::new("ffprobe"), Folder::at(root.path()));
        std::fs::create_dir_all(root.path().join("files")).unwrap();
        let path = root.path().join("files/card.mp4");
        run(quiet(ffmpeg).args(["-f", "lavfi", "-i", "color=c=orange:s=640x360:r=24:d=5", "-c:v", "libx264", "-pix_fmt", "yuv420p"]).arg(&path)).unwrap();
        assert!(probe(ffprobe, &path, false).unwrap().video_bit_rate.is_some_and(|rate| rate < 20_000));
        let card = Piece { asset: "card".into(), path, digest: format!("sha256:{:x<64}", "card"), file: "files/card.mp4".into(), shape: Some(Shape { width: 640, height: 360, fps: 24.0, frames: 120 }), still: false, start: 10, end: 34, framing: Framing::Fill, at: None, row: 0 };
        for fast in [true, false] {
            let canvas = Canvas::of(json!({}).as_object().unwrap(), &mut vec![]);
            let (_, film) = cut(ffmpeg, ffprobe, &folder, std::slice::from_ref(&card), &canvas, "card.mp4", &root.path().join("cache"), &|_| true, fast).unwrap();
            for n in [0, 12, 23] {
                let pick = format!("select=eq(n\\,{n}),scale=1:1,format=rgb24");
                let is = Media::new(ffmpeg).args(["-v", "error"]).input(&film).args(["-vf", &pick, "-frames:v", "1", "-f", "rawvideo", "-"]).output().unwrap().stdout;
                assert!(is.iter().zip([255u8, 165, 0]).all(|(is, was)| is.abs_diff(was) < 10), "frame {n}, fast: {fast}: {is:?}");
            }
        }
    }

    /// A light clip over a dark film: it's seen there and past the film's end, joined by copying or encoded whole, and isn't heard.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn a_covering_clip_is_seen_and_not_heard() {
        let root = tempfile::tempdir().unwrap();
        let (ffmpeg, ffprobe, folder) = (Path::new("ffmpeg"), Path::new("ffprobe"), Folder::at(root.path()));
        std::fs::create_dir_all(root.path().join("files")).unwrap();
        let piece = |name: &str, color: &str, sounds: bool, at: u64, end: u64, row: i32| {
            let file = format!("files/{name}.mp4");
            let path = root.path().join(&file);
            let mut made = quiet(ffmpeg);
            made.args(["-f", "lavfi", "-i", &format!("color=c={color}:s=320x180:r=24:d=2")]);
            if sounds {
                made.args(["-f", "lavfi", "-i", "sine=f=440:d=2"]);
            }
            run(made.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]).arg(&path)).unwrap();
            Piece { asset: name.into(), path, digest: format!("sha256:{name:x<64}"), file, shape: Some(Shape { width: 320, height: 180, fps: 24.0, frames: 48 }), still: false, start: 0, end, framing: Framing::Fill, at: Some(at), row }
        };
        let pieces = [piece("loud", "0x202020", true, 0, 24, 0), piece("still", "0x202020", false, 24, 24, 0), piece("over", "0xe0e0e0", true, 30, 48, 1)];
        for fast in [true, false] {
            let canvas = Canvas::of(json!({}).as_object().unwrap(), &mut vec![]);
            let (made, path) = cut(ffmpeg, ffprobe, &folder, &pieces, &canvas, "rows.mp4", &root.path().join("cache"), &|_| true, fast).unwrap();
            assert_eq!((made.frames, probe(ffprobe, &path, true).unwrap().frames), (78, 78), "fast: {fast}");
            let light = |n: u64| {
                let pick = format!("select=eq(n\\,{n}),scale=1:1,format=gray");
                Media::new(ffmpeg).args(["-v", "error"]).input(&path).args(["-vf", &pick, "-frames:v", "1", "-f", "rawvideo", "-"]).output().unwrap().stdout[0] > 128
            };
            assert_eq!([2, 28, 31, 50, 76].map(light), [false, false, true, true, true], "fast: {fast}");
            let loud = |from: &str| {
                let heard = Media::new(ffmpeg).args(["-v", "error", "-ss", from, "-t", "0.4"]).input(&path).args(["-map", "0:a", "-f", "s16le", "-"]).output().unwrap().stdout;
                assert!(!heard.is_empty(), "the sound lasts as long as the film");
                heard.chunks_exact(2).any(|at| i16::from_le_bytes([at[0], at[1]]).unsigned_abs() > 500)
            };
            assert_eq!(["0.2", "1.4", "2.6"].map(loud), [true, false, false], "fast: {fast}");
        }
        let otio: Value = serde_json::from_slice(&std::fs::read(root.path().join("rows.otio")).unwrap()).unwrap();
        let tracks = otio["tracks"]["children"].as_array().unwrap();
        assert_eq!(tracks.iter().map(|track| track["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["Video", "Video", "Audio"]);
        let names = |n: usize| tracks[n]["children"].as_array().unwrap().iter().map(|item| item["name"].as_str().unwrap()).collect::<Vec<_>>();
        assert_eq!([names(0), names(1), names(2)], [vec!["loud", "still"], vec!["", "over"], vec!["loud", ""]]);
    }

    #[test]
    fn edit_size_and_lies_follow_display_aspect() {
        let canvas = |fields: Value| Canvas::of(fields.as_object().unwrap(), &mut vec![]);
        // Rotated phone video (1920x1080 coded, 9:16 displayed):
        assert_eq!(canvas(json!({})).edit_size((1920, 1080), Some(9.0 / 16.0)), (1080, 1920));
        assert_eq!(canvas(json!({"aspect_ratio": "9:16"})).edit_size((1920, 1080), Some(9.0 / 16.0)), (1080, 1920));
        assert_eq!(canvas(json!({"aspect_ratio": "16:9"})).edit_size((1920, 1080), Some(9.0 / 16.0)), (1920, 1080));
        // Anamorphic HDV (1440x1080 coded, 16:9 displayed):
        assert_eq!(canvas(json!({})).edit_size((1440, 1080), Some(16.0 / 9.0)), (1920, 1080));
        assert_eq!(canvas(json!({"aspect_ratio": "16:9"})).edit_size((1440, 1080), Some(16.0 / 9.0)), (1920, 1080));
        // Rounded square-pixel model output still keeps its own even size for fast join:
        assert_eq!(canvas(json!({"aspect_ratio": "16:9"})).edit_size((1344, 768), Some(1344.0 / 768.0)), (1344, 768));
        // Odd short edge still yields even dimensions for yuv420p:
        let (w, h) = canvas(json!({"aspect_ratio": "16:9"})).edit_size((501, 351), None);
        assert_eq!((w % 2, h % 2), (0, 0));
    }

    /// A phone's clip slows down in the dark. The Canvas counts at the rate measured here, a model at the file's average.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn a_changing_frame_rate_is_counted_as_models_count_it() {
        let dir = tempfile::tempdir().unwrap();
        let (ffmpeg, ffprobe) = (Path::new("ffmpeg"), Path::new("ffprobe"));
        let clip = |name: &str, times: &str| {
            let path = dir.path().join(name);
            let mut made = quiet(ffmpeg);
            made.args(["-f", "lavfi", "-i", "testsrc2=s=64x48:r=30:d=5", "-vf", &format!("settb=1/90000,setpts='({times})/TB'")]);
            made.args(["-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-c:v", "libx264", "-pix_fmt", "yuv420p"]).arg(&path);
            run(&mut made).unwrap();
            path
        };
        let phone = clip("phone.mp4", "if(lt(N,60),N/30,if(lt(N,90),2+(N-60)/15,4+(N-90)/30))");
        let facts = measured(ffmpeg, ffprobe, &phone, "video").unwrap();
        let model = strassen_media::Mp4Reader::probe(&phone).unwrap().fps();
        for playhead in [2.0, 3.0, 4.5] {
            let cut_at = (playhead * facts.fps).round() / model;
            assert!((cut_at - playhead).abs() < 0.03, "a cut at {playhead} s lands at {cut_at} s");
        }
        assert!(facts.frames == 150 && facts.lasts_ms().abs_diff(6_000) < 50, "{} frames, {} ms", facts.frames, facts.lasts_ms());
        // An edit may copy packets by frame number only where the frames come evenly.
        let steady = |clip: &Path| probe(ffprobe, clip, false).unwrap().steady;
        assert!(!steady(&phone) && steady(&clip("even.mp4", "N*1001/30000")));
    }

    #[test]
    fn opaque_image_skips_ffprobe_and_ffmpeg_subprocesses() {
        let dir = tempfile::tempdir().unwrap();
        let png = write_bytes(dir.path(), "opaque.png", &make_png(1536, 1024, 2, &[]));
        let missing = dir.path().join("does-not-exist-binary");

        let facts = measured(&missing, &missing, &png, "image").expect("measured from header alone");
        assert_eq!(facts.width, 1536);
        assert_eq!(facts.height, 1024);
        assert_eq!(facts.duration_ms, 0);
        assert_eq!(facts.alpha, 0.0);
        assert!(!has_alpha(&missing, &png));

        let rgba = write_bytes(dir.path(), "alpha.png", &make_png(512, 512, 6, &[]));
        assert!(has_alpha(&missing, &rgba));
    }
}
