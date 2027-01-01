//! A project folder (cl-803): `project.db`, which holds everything a project says and has made (`db`, `docs/PROJECT-DB.md`), `files/`,
//! where every file it uses is kept by its hash (`files/<sha256>.<ext>`, flat), its cuts at its root, and `.runs/`, where a run's outputs
//! land on their way in. Its boxes name a file only by a hex prefix of its hash (`Lock::matching`), so nothing in it names this computer.
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    io::Read,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError, atomic::{AtomicUsize, Ordering}},
    time::Instant,
};

use crate::packages_store::PackagesStore;
use infer::MatcherType;
use platform::{durable, paths::Home};
use api::{
    calcifer::On,
    error::{Error, Kind},
    calcifer::project::{Unheld, UpscaleFailed},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tracing::{info, warn};
use tensorfs::err::{Code, Refusal};

use super::{
    copies::Copies,
    db::{self, CardRow, Extra, Stored},
    graph::name_key,
    owed::{List, OnItsWay},
    written::Written,
};

/// The board the last render ended on.
const BOARD: &str = "board";
/// The Calcifer that sent the project's runs last.
const RUNS_OF: &str = "runs_calcifer";
/// The warning that some of the walk couldn't be read (`WalkFile::unread`).
pub(super) const UNREAD: &str = "unread";
/// The machines the project's runs go to (cl-873), as a JSON list of names.
const MACHINES: &str = "machines";
/// Those of `MACHINES` that ended last, while no run has said so.
const MACHINES_ENDED: &str = "machines_ended";
/// `meta`'s key of the copies of what was deleted for good (`copies`): none, from a Cozy that left them, `gone`, or when the last file was deleted whose copies are owed.
const COPIES: &str = "copies";
const COPIES_GONE: &str = "gone";
/// How the page looks with it open (cl-1097), as JSON: none, as everywhere.
const APPEARANCE: &str = "appearance";

/// Where every file the project uses is kept, by content: `files/<sha256>.<ext>`.
pub(crate) const FILES: &str = "files";
/// Where a run's outputs land before they are kept in `files/`.
pub(crate) const RUNS: &str = ".runs";
/// What marks a row whose name the project has lost: no name can hold it.
pub(super) const TOMBSTONE: char = '#';
/// The lock's format.
pub(super) const FORMAT: u32 = 1;

/// The most a URL may give: far past any picture, and a shared project can't fill a disk with it.
const URL_MOST: usize = 64 << 20;
/// How long a URL may take. Measured progress can't judge this one: a stranger's server can drip a
/// byte at a time for ever, so this is the last resort, and it leaves room for `URL_MOST` over a slow line.
/// Maximum size of a single URL import (category (a) read silence inside `tensorfs::fetch::get_link`
/// bounds silent stalls without a 300 s whole-transfer cutoff; cl-1375).
/// What an import kept: its file, and the field that names one of its type (`image`, `video`, `audio`).
pub(crate) struct Kept {
    pub file: File,
    pub field: &'static str,
    /// Its bytes were in `files/` already, so nothing was copied.
    pub already: bool,
}

/// How many hex characters of its hash a box's `approved` names a file by.
pub(super) const PREFIX: usize = 12;

/// Each kind of file a project keeps by what it is: its extension, its media type, and the field that names one.
const MEDIA: [(&str, &str, &str); 41] = [
    ("png", "image/png", "image"),
    ("jpg", "image/jpeg", "image"),
    ("jpeg", "image/jpeg", "image"),
    ("webp", "image/webp", "image"),
    ("avif", "image/avif", "image"),
    ("gif", "image/gif", "image"),
    ("bmp", "image/bmp", "image"),
    ("tif", "image/tiff", "image"),
    ("tiff", "image/tiff", "image"),
    ("heif", "image/heif", "image"),
    ("jxl", "image/jxl", "image"),
    ("jp2", "image/jp2", "image"),
    ("jxr", "image/vnd.ms-photo", "image"),
    ("ico", "image/vnd.microsoft.icon", "image"),
    ("psd", "image/vnd.adobe.photoshop", "image"),
    ("cr2", "image/x-canon-cr2", "image"),
    ("ora", "image/openraster", "image"),
    ("djvu", "image/vnd.djvu", "image"),
    ("dwg", "image/vnd.dwg", "image"),
    ("mp4", "video/mp4", "video"),
    ("m4v", "video/x-m4v", "video"),
    ("mov", "video/quicktime", "video"),
    ("webm", "video/webm", "video"),
    ("mkv", "video/x-matroska", "video"),
    ("avi", "video/x-msvideo", "video"),
    ("wmv", "video/x-ms-wmv", "video"),
    ("mpg", "video/mpeg", "video"),
    ("flv", "video/x-flv", "video"),
    ("wav", "audio/wav", "audio"),
    ("mp3", "audio/mpeg", "audio"),
    ("flac", "audio/flac", "audio"),
    ("ogg", "audio/ogg", "audio"),
    ("opus", "audio/ogg", "audio"),
    ("m4a", "audio/mp4", "audio"),
    ("aac", "audio/aac", "audio"),
    ("aiff", "audio/aiff", "audio"),
    ("midi", "audio/midi", "audio"),
    ("amr", "audio/amr", "audio"),
    ("dsf", "audio/x-dsf", "audio"),
    ("ape", "audio/x-ape", "audio"),
    // A text tool's answer (xs-204).
    ("txt", "text/plain; charset=utf-8", "text"),
];
/// The media type and field of an extension, in any case, if it is a picture, video, sound or words.
pub(crate) fn media_of(extension: &str) -> Option<(&'static str, &'static str)> {
    let extension = extension.to_ascii_lowercase();
    MEDIA.iter().find(|(known, ..)| *known == extension).map(|(_, media, field)| (*media, *field))
}

/// A file the project uses: its path in the project (`files/<sha256>.<ext>`), its sha256, and what is measured of it: a picture's or video's
/// size, a video's rate and frames, a picture's alpha (the share of it fully transparent). Its row in project.db holds only what can't be
/// read again from a file here (`Folder::fill`, `Lock::keeps_row`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct File {
    /// It was in `files/` when this was read, listed once for all of them: a stat each is seconds, on Windows, across a project's thousands.
    #[serde(skip)]
    pub here: bool,
    /// project.db holds its row (`lock_files`).
    #[serde(skip)]
    pub row: bool,
    #[serde(skip)]
    pub path: String,
    #[serde(skip)]
    pub sha256: String,
    #[serde(skip)]
    pub width: u64,
    #[serde(skip)]
    pub height: u64,
    #[serde(skip)]
    pub display_aspect: Option<f64>,
    #[serde(skip)]
    pub fps: f64,
    #[serde(skip)]
    pub frames: u64,
    #[serde(skip)]
    pub alpha: f64,
    /// Only its size is known, read from its header as it came: the rest is measured once ffprobe gets to it.
    #[serde(skip)]
    pub shape_only: bool,
    /// A file too big for one object at the Hub: the objects it goes as, in order. Its first push lists them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<tensorfs::format::ObjectRef>,
    /// What its name will end in, while it isn't here to say.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ext: String,
    /// The machine that keeps it, an output not brought here (`OutputItem::stays`): nothing is in `files/` until something needs it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub machine: String,
    /// Its bytes, when it isn't here to measure.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub length: u64,
    /// A sound's length; a video's comes of its rate and frames.
    #[serde(skip)]
    pub duration_ms: u64,
    #[serde(skip)]
    pub audio_measured: bool,
    /// Hz of the first audio stream, if the probe reported one.
    #[serde(skip)]
    pub sample_rate: Option<u64>,
}

/// What is measured of a file, kept apart from its row, as ffprobe can always say it again.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Measured {
    #[serde(default, skip_serializing_if = "is_zero")]
    width: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    height: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    display_aspect: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero_f")]
    fps: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    frames: u64,
    #[serde(default, skip_serializing_if = "is_zero_f")]
    alpha: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    duration_ms: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    audio_measured: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sample_rate: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    shape_only: bool,
}

impl Measured {
    fn of(file: &File) -> Self {
        Self { width: file.width, height: file.height, display_aspect: file.display_aspect, fps: file.fps, frames: file.frames, alpha: file.alpha, duration_ms: file.duration_ms, audio_measured: file.audio_measured, sample_rate: file.sample_rate, shape_only: file.shape_only }
    }
}

impl File {
    /// What `measured` says is measured of these bytes, on this row.
    fn measured_as(&mut self, measured: &File) {
        (self.width, self.height, self.fps, self.frames, self.alpha, self.duration_ms, self.shape_only) =
            (measured.width, measured.height, measured.fps, measured.frames, measured.alpha, measured.duration_ms, measured.shape_only);
        self.display_aspect = measured.display_aspect;
        self.audio_measured = measured.audio_measured;
        self.sample_rate = measured.sample_rate;
    }

    fn extension(&self) -> String {
        Path::new(&self.path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
    }

    /// What it is, `image`, `video` or `audio`, if its name says.
    pub(crate) fn media(&self) -> Option<&'static str> {
        media_of(&self.extension()).map(|(_, field)| field)
    }

    /// The role that pins it, by what it is.
    pub(crate) fn field(&self) -> &'static str {
        media_of(&self.extension()).map_or(if self.fps > 0.0 { "video" } else { "image" }, |(_, field)| field)
    }

    /// Whether a machine was left keeping it.
    pub(crate) fn stays(&self) -> bool {
        !self.machine.is_empty()
    }

    /// Its row would be empty: nothing is kept of where else it is, or what its name ends in.
    fn says_nothing(&self) -> bool {
        self.parts.is_empty() && self.ext.is_empty() && self.machine.is_empty() && self.length == 0
    }

    /// How long it lasts, if it does and that is measured.
    pub(crate) fn lasts_ms(&self) -> u64 {
        match self.fps > 0.0 {
            true => (self.frames as f64 / self.fps * 1000.0).round() as u64,
            false => self.duration_ms,
        }
    }

    /// Not measured yet, and one that can be.
    pub(crate) fn unmeasured(&self) -> bool {
        match media_of(&self.extension()) {
            Some((_, "audio")) => !self.audio_measured,
            Some((_, "video")) => self.width == 0 || self.shape_only || self.display_aspect.is_none(),
            Some((_, "text")) => false,
            Some(_) => self.width == 0 || self.shape_only,
            None => false,
        }
    }
}

/// A version's files: by output name, each one's sha256.
pub(crate) type Files = BTreeMap<String, String>;
/// A file's metadata, by its output name as in `Files`: what its function declared, or a person set (`orbit`).
pub(crate) type Metadata = BTreeMap<String, serde_json::Map<String, serde_json::Value>>;

/// A shot's film has a number beyond this, so that its box's own takes count 1, 2, 3.
pub(crate) const FILMS: u32 = 1_000_000;

/// A take's or a film's number as a person sees it.
pub(crate) fn shown(number: u32) -> u32 {
    number.checked_sub(FILMS).filter(|film| *film > 0).unwrap_or(number)
}

/// A take that is the film of one shot of its box's timeline (cl-1845). The plan never names it: a shot plays the newest film made for what it says
/// now, so no save, no new plan and no Undo takes one away.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct OfShot {
    /// The shot's id in the plan.
    pub shot: String,
    /// What it was made for, and what a person chose it for since, by `MadeFor::key`. Only ever added to.
    #[serde(default)]
    pub made_for: BTreeMap<String, MadeFor>,
    /// The highest of a shot plays, then the highest id. Given as it's asked for or chosen.
    #[serde(default)]
    pub seq: u32,
    /// The frames of the shot it was made for: a longer shot needs another film.
    pub frames: u32,
    /// How many of its frames are the shot's, from `offset` on.
    pub holds: u32,
    #[serde(default)]
    pub offset: u32,
    /// The frames its latents hold.
    #[serde(default)]
    pub carry: u32,
    /// The take of its box that it was asked for with.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub asked: String,
}

/// A version that is an upscale of one take of its box (cl-1912): the same picture or clip, larger. It lies among `Asset::films`, is on no list
/// of takes, and goes where its take goes. Which of them stands for its take is on the take (`Version::picks`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct UpscaleOf {
    /// The take's id.
    pub take: String,
    /// `2K`, and the how manieth of that size it is: a person tells them apart by both. Given once its file is measured, and never again.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub size: String,
    #[serde(default)]
    pub nth: u32,
}

/// What a take says of its upscales, in its `metadata`: whose `id` is picked, and the highest `nth` it ever gave of each size.
pub(crate) const UPSCALE: &str = "upscale";
const UPSCALES_GIVEN: &str = "upscales_given";

/// What a take's `metadata` says as `UPSCALE` with `id` picked.
pub(crate) fn picking(id: &str) -> serde_json::Map<String, serde_json::Value> {
    serde_json::Map::from_iter([("id".to_owned(), id.into())])
}

/// What a person calls a picture or video of this size.
fn size_called(width: u64, height: u64) -> String {
    match width.max(height) {
        long @ 2900.. => format!("{}K", (long + 512) / 1024),
        2000.. => "2K".into(),
        _ => format!("{}p", width.min(height)),
    }
}

/// What a shot says, but for how long it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct MadeFor {
    pub inputs: String,
    /// What goes in at a time of its own: keyframes and sound. A film was made with those before its end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub along: Vec<Along>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Along {
    pub frame: u32,
    pub inputs: String,
    /// Where it ends by itself, if it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<u32>,
}

impl MadeFor {
    pub(crate) fn key(&self) -> String {
        super::format::digest(&serde_json::json!([self.inputs, self.along]))
    }

    /// Whether a film of `made` frames made for this is one for a shot of `frames` that says `now`.
    fn suits(&self, made: u32, now: &MadeFor, frames: u32) -> bool {
        let of = |along: &[Along]| -> Vec<(u32, String, Option<u32>)> {
            along.iter().filter(|one| one.frame < frames).map(|one| (one.frame, one.inputs.clone(), one.until.filter(|until| *until < frames))).collect()
        };
        frames <= made && self.inputs == now.inputs && of(&self.along) == of(&now.along)
    }
}

impl OfShot {
    pub(crate) fn suits(&self, now: &MadeFor, frames: u32) -> bool {
        self.made_for.values().any(|made| made.suits(self.frames, now, frames))
    }
}

/// One result of a tool: its number, its files and the key it was made under.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Version {
    /// Stable identity independent of the local display number.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// 1 first, never reused.
    #[serde(default)]
    pub number: u32,
    /// Original display number when concurrent offline takes collided. Retaining the
    /// claim makes allocation independent of which subset a replica merged first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_number: Option<u32>,
    /// When this version was asked or created, in epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    /// Its key, 16 hex digits: what made it, blind to names. Empty for one whose inputs can't be known.
    #[serde(default)]
    pub inputs: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: Files,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: Metadata,
    /// The seed Calcifer drew. None: its function takes no seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Explicit import. No run alone is not evidence of an import in an older project.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub imported: bool,
    /// Segment boundaries reported by the run, independent of subsequent run history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seams: Option<Vec<u32>>,
    /// Its segments and their words, if it was made in several goes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shot: Option<api::calcifer::goes::Shot>,
    /// It's the film of a shot of its box's timeline, no take of the box itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of_shot: Option<OfShot>,
    /// It's an upscale of a take of its box, no take itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale_of: Option<UpscaleOf>,
    /// The last run that made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
    /// The globally stable run identity; the number remains a local display label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<api::ids::RunId>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub execution_ms: u64,
    /// What made it, `org/package/function@release`, as the asset's tool can change after.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// The take it picked up from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<api::calcifer::project::Pickup>,
    /// A chat's: the question it answers, and the answer that goes on from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<super::chat::Turn>,
    /// An Edit's: the clips that made it, each with its file, and their rate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<api::calcifer::project::Clip>,
    #[serde(default, skip_serializing_if = "is_zero_f")]
    pub fps: f64,
    /// A cut's: the pieces it was cut without.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub without: Vec<Without>,
    /// What its function said of it, and what was left out of its request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The words it was made from, only where they aren't the version before it's (`Asset::text_of`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// The actual structured generation request, retained independently of its run's history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<serde_json::Map<String, serde_json::Value>>,
    /// The tool it was asked with in place of its box's own (`Runs::with`); `fields` are that one's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<String>,
    /// Auto-routing provenance when this version was generated via `cozy/auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed: Option<api::calcifer::project::AutoRouteProvenance>,
    /// Invocation parameters inferred by the prompt enhancer for user-unset inferable fields (`xs-291`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inferred_params: BTreeMap<String, serde_json::Value>,
    /// Semantic reference IDs selected for the model invocation (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_references: Vec<String>,
    /// Semantic reference IDs omitted by the prompt enhancer (`cl-1851`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_references: Vec<String>,
    /// All that its function was asked with: its words as they were sent, each file by its hash, and every setting. Private as its words are.
    /// None for a chat's answer: that would be the whole conversation again (`turn`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<serde_json::Map<String, serde_json::Value>>,
    /// Why this attempt failed, when its run ended with an error rather than a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<Error>,
}

impl Version {
    /// The film of a shot, or an upscale: what its box made, and no take of the box.
    pub(crate) fn is_beside(&self) -> bool {
        self.of_shot.is_some() || self.upscale_of.is_some()
    }

    /// In a copy, whose versions have other `ids`: the take it's an upscale of, and the upscale it picks.
    pub(crate) fn beside_as(&mut self, ids: &BTreeMap<String, String>) {
        if let Some(of) = &mut self.upscale_of && let Some(id) = ids.get(&of.take) {
            of.take.clone_from(id);
        }
        if let Some(id) = self.picks().and_then(|id| ids.get(id)).cloned() {
            self.metadata.insert(UPSCALE.into(), picking(&id));
        }
    }

    /// The id of the upscale picked to stand for this take.
    pub(crate) fn picks(&self) -> Option<&str> {
        self.metadata.get(UPSCALE)?.get("id")?.as_str()
    }

    /// Whether this version records a failed run rather than a landed output.
    pub(crate) fn is_failed(&self) -> bool {
        self.failure.is_some()
    }

    /// Every file it needs: its own, and a chat's turn's.
    pub(crate) fn kept(&self) -> impl Iterator<Item = &String> {
        self.made().chain(self.seen())
    }

    /// Those that are its own, also the pictures kept with it.
    pub(crate) fn made(&self) -> impl Iterator<Item = &String> { self.files.values().chain(self.pictures()) }

    /// Those that its chat was shown or looked at. Where they're from decides about them: one that's deleted for good goes, whatever chat saw it (cl-1967).
    /// One that came from nowhere else stays with the chat.
    pub(crate) fn seen(&self) -> impl Iterator<Item = &String> { self.turn.iter().flat_map(super::chat::Turn::kept) }

    /// Whether it's a chat's answer, which the chat can go on from: one that failed partway too, with the words it had got to.
    pub(crate) fn answers(&self) -> bool {
        self.turn.is_some() && (!self.is_failed() || self.files.contains_key(super::format::TEXT))
    }

    /// Whether it ended partway: an answer someone stopped, whose words end where they had got to, or a shot that's shorter than it was
    /// asked for.
    pub(crate) fn stopped(&self) -> bool {
        self.shot.as_ref().is_some_and(api::calcifer::goes::Shot::short) || self.metadata.get(super::format::TEXT).and_then(|said| said.get(super::chat::CUT_SHORT)?.as_str()) == Some(super::chat::STOPPED)
    }

    /// Whether it answers what was said before it, too.
    pub(crate) fn goes_on(&self) -> bool {
        self.turn.as_ref().is_some_and(|turn| turn.after.is_some())
    }

    /// The file people mean by it: its video, else its picture, else its sound, else its first.
    pub(crate) fn main(&self) -> Option<&String> {
        if self.is_failed() && !self.answers() {
            return None;
        }
        main_of(&self.files)
    }

    /// The output name of that file.
    pub(crate) fn main_output(&self) -> Option<&String> {
        let main = self.main()?;
        self.files.iter().find(|(_, sha256)| *sha256 == main).map(|(output, _)| output)
    }

    /// What the file `sha256` of it says of itself; empty when nothing.
    pub(crate) fn metadata_of(&self, sha256: &str) -> serde_json::Map<String, serde_json::Value> {
        let output = self.files.iter().find(|(_, held)| *held == sha256).map(|(output, _)| output);
        output.and_then(|output| self.metadata.get(output)).cloned().unwrap_or_default()
    }
}

/// The file people mean by a set of files.
pub(crate) fn main_of(files: &Files) -> Option<&String> {
    ["video", "image", "audio"]
        .iter()
        .find_map(|name| files.get(*name))
        .or_else(|| files.iter().find(|(role, _)| role.as_str() != "cleaned").map(|(_, sha)| sha))
}

/// The words a file of words in the project at `dir` holds (xs-204). None: it isn't here.
pub(crate) fn words(dir: &Path, file: &File) -> Option<String> {
    let at = safe_file_path(dir, &file.path)?;
    let mut opened = open_regular(&at).ok()?;
    let mut bytes = Vec::new();
    opened.read_to_end(&mut bytes).ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// A piece a cut was made without, and why.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Without {
    pub piece: String,
    pub why: String,
    /// Its file wasn't on this computer: once it is, that version isn't its cut's state.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub absent: bool,
}

impl Without {
    /// As a film says it: `segment_3: no version yet`.
    pub(crate) fn said(&self) -> String {
        format!("{}: {}", self.piece, self.why)
    }
}

/// A run making a version, recorded before it is sent (under its idempotency key) and followed
/// until it lands: whatever stops the walk, the next one follows it and never sends it again.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Pending {
    /// What its asset is, as its version is listed when it lands.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    /// The job it is of: the key of its first call, when empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub job: String,
    /// The render it is of, whose text it lands and goes on with.
    #[serde(default)]
    pub ask: String,
    /// The asset it makes, as the file names it.
    pub asset: String,
    /// What it makes.
    pub version: Version,
    /// Its run's number, once sent.
    #[serde(default)]
    pub run: u64,
    /// The take it makes, as it was asked, owed again if its run was never recorded (`WalkFile::owe_again`). None: nobody asked for
    /// it by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take: Option<Box<Take>>,
    /// A box of words: the field of its result they're in, which it lands as its version's file (xs-204).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<String>,
    /// Where it goes.
    pub target: Target,
    /// Someone stopped it. Landing all the same, as it had ended by then, it does nothing its answer calls for.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
    /// The id of its box. What it makes is that box's, whatever that's called by then, and also if it was deleted. None: an older Cozy sent it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub box_id: String,
}

/// An asset's versions by number, the last number given (numbers are never given again), and the seed of a run that failed,
/// kept for the next try on those inputs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Asset {
    /// Stable identity shared with the written box; a rename preserves it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Its name as the file wrote it when it was made.
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub versions: Vec<Version>,
    #[serde(default)]
    pub numbered: u32,
    /// Versions set aside: off the list, on record until `reclaim`, each number still given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discarded: Vec<Version>,
    /// The films of its timeline's shots, also of shots its plan no longer has, and its takes' upscales. Kept with its versions, and on none
    /// of their lists.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub films: Vec<Version>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tried: Option<Tried>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed: Option<Failed>,
    /// The upscale of a take, by the take's id, whose last try failed: kept until that take is upscaled again, as nothing of the box failed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub upscales_failed: BTreeMap<String, UpscaleFailed>,
    /// When a delete set it aside: Undo brings it back until the window ends, then its files leave the project (cl-919, `purge`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted_ms: Option<i64>,
    /// The file its box showed of its own when it was deleted, which no version holds: an imported picture's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<String>,
    /// Media held for Undo by a composite box, independent of the source boxes.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub held_media: BTreeSet<String>,
    /// Its versions that this Cozy can't read, as a newer one wrote them (cl-1692): on no list, and with their box as the others are.
    #[serde(skip)]
    pub unread: Vec<Unread>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Unread {
    pub id: String,
    pub number: u32,
    pub discarded: bool,
    /// As it's stored.
    pub record: String,
    /// Every hash in it. Some may name no file of the project's, but one that does is in use.
    pub hashes: Vec<String>,
}

/// Its row and its record in the document are written differently.
impl PartialEq for Unread {
    fn eq(&self, other: &Self) -> bool {
        (&self.id, self.number, self.discarded, &self.hashes) == (&other.id, other.number, other.discarded, &other.hashes)
    }
}

impl Unread {
    pub(super) fn of(id: String, number: u32, discarded: bool, record: String) -> Self {
        const HASH: &str = "sha256:";
        let mut hashes: Vec<String> = record.match_indices(HASH).filter_map(|(at, _)| record.get(at..at + HASH.len() + 64)).filter(|hash| valid_sha256(hash)).map(str::to_owned).collect();
        hashes.sort();
        hashes.dedup();
        Self { id, number, discarded, record, hashes }
    }
}

/// What stopped the last try at it, on `inputs`: kept until a version lands or it's tried again, so a reader who wasn't watching hears it too.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Failed {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<String>,
    pub error: Error,
    /// The run it was, by its number: what `cozy run retry` names to render the box again (cl-1085).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<u64>,
}

/// The seed last sent for `inputs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Tried {
    pub inputs: String,
    pub seed: u64,
}

impl Asset {
    pub(crate) fn version(&self, number: u32) -> Option<&Version> {
        self.versions.iter().find(|version| version.number == number)
    }

    /// Its succeeded versions, oldest first (skipping failed attempts).
    pub(crate) fn succeeded_versions(&self) -> impl DoubleEndedIterator<Item = &Version> {
        self.versions.iter().filter(|version| !version.is_failed())
    }

    /// Its newest succeeded version: what it stands on when nothing is chosen. An answer someone stopped is one only its chat goes on from,
    /// and a shot that ended early one only a person chooses.
    pub(crate) fn latest_succeeded(&self) -> Option<&Version> {
        self.succeeded_versions().rev().find(|version| !version.stopped())
    }

    /// Whether it has at least one succeeded version.
    pub(crate) fn has_succeeded(&self) -> bool {
        self.versions.iter().any(|version| !version.is_failed())
    }

    /// The highest number it gave, whether that take landed or not, or holds from another computer.
    pub(crate) fn last_number(&self) -> u32 {
        self.numbers().filter(|number| *number <= FILMS).fold(self.numbered, u32::max)
    }

    /// The highest number a film of a shot has.
    pub(crate) fn last_film(&self) -> u32 {
        self.numbers().fold(FILMS, u32::max)
    }

    fn numbers(&self) -> impl Iterator<Item = u32> {
        self.on_record().map(|version| version.number).chain(self.unread.iter().map(|unread| unread.number))
    }

    /// The films of `shot`, the one that plays first of those that suit it.
    pub(crate) fn films_of(&self, shot: &str) -> Vec<&Version> {
        let key = name_key(shot);
        let mut films: Vec<_> = self.films.iter().filter_map(|film| Some((film.of_shot.as_ref().filter(|of| name_key(&of.shot) == key)?, film))).collect();
        films.sort_by(|(a, film), (b, other)| (b.seq, &other.id).cmp(&(a.seq, &film.id)));
        films.into_iter().map(|(_, film)| film).collect()
    }

    /// Whether it has versions, of those this Cozy can't read too.
    pub(crate) fn has_versions(&self) -> bool {
        self.on_record().next().is_some() || !self.unread.is_empty()
    }

    /// Whether there's anything of it to bring back, or to purge.
    pub(crate) fn holds(&self) -> bool {
        self.files().next().is_some() || !self.unread.is_empty()
    }

    /// Its versions, those discarded and its shots' films.
    pub(crate) fn on_record(&self) -> impl Iterator<Item = &Version> {
        self.versions.iter().chain(&self.discarded).chain(&self.films)
    }

    /// Its versions and those discarded: what the box itself had made.
    pub(crate) fn own_takes(&self) -> impl Iterator<Item = &Version> {
        self.versions.iter().chain(self.discarded.iter().filter(|take| !take.is_beside()))
    }

    /// Every file it holds: its versions', discarded too, and the one its box showed of its own.
    pub(crate) fn files(&self) -> impl Iterator<Item = &String> {
        self.made().chain(self.seen())
    }

    /// Those but what its chat saw.
    pub(crate) fn made(&self) -> impl Iterator<Item = &String> {
        self.on_record().flat_map(Version::made).chain(&self.held).chain(&self.held_media)
    }

    pub(crate) fn seen(&self) -> impl Iterator<Item = &String> { self.on_record().flat_map(Version::seen) }

    /// A delete set it aside and its undo window ended by `now`: nothing brings it back.
    pub(crate) fn lapsed(&self, now: i64) -> bool {
        self.deleted_ms.is_some_and(|at| at + super::purge::window_ms() <= now)
    }

    /// The words version `number` was made from: its own, else those of the latest before it that holds any.
    pub(crate) fn text_of(&self, number: u32) -> Option<&str> {
        if number > FILMS { return None }
        self.on_record().filter(|version| version.number <= number && version.text.is_some()).max_by_key(|version| version.number)?.text.as_deref()
    }

    /// Each version's words, by number.
    fn texts(&self) -> BTreeMap<u32, String> {
        self.on_record().filter_map(|version| Some((version.number, self.text_of(version.number)?.to_owned()))).collect()
    }

    /// `texts` written back, each only where it isn't the one before it's.
    fn keep_texts(&mut self, mut texts: BTreeMap<u32, String>) {
        let mut all: Vec<&mut Version> = self.versions.iter_mut().chain(&mut self.discarded).collect();
        all.sort_by_key(|version| version.number);
        let mut last = None;
        for version in all {
            let text = texts.remove(&version.number);
            version.text = text.clone().filter(|text| Some(text) != last.as_ref());
            last = text.or(last);
        }
    }

    /// A take's upscale with this `id`, listed or set aside.
    pub(crate) fn upscale(&self, id: &str) -> Option<&Version> {
        self.films.iter().chain(&self.discarded).find(|version| version.id == id && version.upscale_of.is_some())
    }

    /// The version with this `id`.
    pub(crate) fn by_id(&self, id: &str) -> Option<&Version> {
        self.versions.iter().find(|version| version.id == id)
    }

    /// `version` on the list in its place, in place of one of that number.
    pub(crate) fn list(&mut self, mut version: Version) {
        if version.id.is_empty() {
            version.id = self.version(version.number).filter(|held| !held.id.is_empty()).map_or_else(super::new_key, |held| held.id.clone());
        }
        if version.is_beside() {
            self.films.retain(|held| held.number != version.number);
            self.films.push(version);
            return self.films.sort_by_key(|film| film.number);
        }
        let mut texts = self.texts();
        texts.extend(version.text.take().map(|text| (version.number, text)));
        self.versions.retain(|held| held.number != version.number);
        self.versions.push(version);
        self.versions.sort_by_key(|version| version.number);
        self.keep_texts(texts);
    }

    /// What's discarded gone for good but `read`, which a text names: what comes after it keeps its words.
    pub(crate) fn clear_discarded(&mut self, read: Option<&BTreeSet<u32>>) {
        let texts = self.texts();
        let named = |number: &u32| read.is_some_and(|read| read.contains(number));
        self.discarded.retain(|version| named(&version.number));
        self.unread.retain(|version| !version.discarded || named(&version.number));
        self.keep_texts(texts);
    }

    /// Only `read` left of what's on record: what a text still names of a deleted asset.
    pub(crate) fn keep_only(&mut self, read: &BTreeSet<u32>) {
        let texts = self.texts();
        self.versions.retain(|version| read.contains(&version.number));
        self.discarded.retain(|version| read.contains(&version.number));
        self.unread.retain(|version| read.contains(&version.number));
        self.films.clear();
        self.keep_texts(texts);
    }

    /// The takes on record, those this Cozy can't read too.
    fn takes(&self) -> BTreeSet<&str> {
        self.own_takes().map(|take| take.id.as_str()).chain(self.unread.iter().map(|unread| unread.id.as_str())).collect()
    }

    /// Whether it has an upscale whose take is on no record of it any more: deleted for good here or on another computer. One of a deleted box, or
    /// on a row of its own for the purge, goes with that.
    fn is_left_alone(&self) -> bool {
        let of = |version: &Version| version.upscale_of.as_ref().map(|of| of.take.clone());
        if self.deleted_ms.is_some() { return false }
        let mut upscales = self.films.iter().chain(&self.discarded).filter_map(of).peekable();
        upscales.peek().is_some() && { let takes = self.takes(); upscales.any(|take| !takes.contains(take.as_str())) }
    }

    fn left_alone(&mut self) -> Vec<Version> {
        if !self.is_left_alone() { return vec![] }
        let takes: BTreeSet<String> = self.takes().into_iter().map(str::to_owned).collect();
        let alone = |version: &mut Version| version.upscale_of.as_ref().is_some_and(|of| !takes.contains(&of.take));
        self.films.extract_if(.., alone).chain(self.discarded.extract_if(.., alone)).collect()
    }

    /// The upscale that stands for `take`: the one picked, while it's there. None: the original does.
    pub(crate) fn picked(&self, take: &Version) -> Option<&Version> {
        let id = take.picks()?;
        self.films.iter().find(|film| film.id == id && film.upscale_of.as_ref().is_some_and(|of| of.take == take.id))
    }

    /// Every upscale on record by its id, with its size and which of that size it is, as measured in `files`. In the order they were asked for;
    /// two computers can each have made the first, and then both say the same of which is the second.
    fn named_upscales(&self, files: &BTreeMap<String, File>) -> Vec<(String, UpscaleOf)> {
        let upscales = self.films.iter().chain(&self.discarded).filter_map(|version| Some((version, version.upscale_of.clone()?)));
        let mut all: Vec<_> = upscales
            .map(|(version, mut of)| {
                if of.size.is_empty() && let Some(file) = version.main().and_then(|main| files.get(main)).filter(|file| file.width > 0) {
                    of.size = size_called(file.width, file.height);
                }
                (version, of)
            })
            .filter(|(_, of)| !of.size.is_empty())
            .collect();
        all.sort_by_key(|(version, of)| (of.take.clone(), of.size.clone(), of.nth.wrapping_sub(1), version.created_at_ms, version.id.clone()));
        let mut last: Option<(String, String, u32)> = None;
        let mut named = vec![];
        for (version, mut of) in all {
            let before = last.as_ref().filter(|(take, size, _)| *take == of.take && *size == of.size).map_or(0, |(_, _, nth)| *nth);
            if of.nth == 0 {
                of.nth = before.max(self.given(&of)) + 1;
            }
            of.nth = of.nth.max(before + 1);
            last = Some((of.take.clone(), of.size.clone(), of.nth));
            named.push((version.id.clone(), of));
        }
        named
    }

    /// The highest that was ever given of this take and size.
    fn given(&self, of: &UpscaleOf) -> u32 {
        let take = self.own_takes().find(|take| take.id == of.take);
        take.and_then(|take| take.metadata.get(UPSCALES_GIVEN)?.get(&of.size)?.as_u64()).and_then(|nth| u32::try_from(nth).ok()).unwrap_or(0)
    }

    fn name_upscales(&mut self, files: &BTreeMap<String, File>) {
        for (id, of) in self.named_upscales(files) {
            if self.given(&of) < of.nth && let Some(take) = self.versions.iter_mut().chain(&mut self.discarded).find(|take| take.id == of.take) {
                take.metadata.entry(UPSCALES_GIVEN.into()).or_default().insert(of.size.clone(), of.nth.into());
            }
            if let Some(version) = self.films.iter_mut().chain(&mut self.discarded).find(|version| version.id == id) {
                version.upscale_of = Some(of);
            }
        }
    }

    /// `take`'s upscales that are listed, each with its size and which of that size it is, in the order they were made. One not measured yet has
    /// neither.
    pub(crate) fn upscales(&self, take: &Version, files: &BTreeMap<String, File>) -> Vec<(&Version, UpscaleOf)> {
        let named: BTreeMap<String, UpscaleOf> = self.named_upscales(files).into_iter().collect();
        let of = |film: &Version| film.upscale_of.clone().filter(|of| of.take == take.id);
        let mut all: Vec<_> = self.films.iter().filter_map(|film| Some((film, named.get(&film.id).cloned().filter(|of| of.take == take.id).or_else(|| of(film))?))).collect();
        all.sort_by_key(|(film, _)| (film.created_at_ms, film.id.clone()));
        all
    }

    /// Version `number` off the list and on record.
    pub(crate) fn discard(&mut self, number: u32) {
        if let Some(at) = self.films.iter().position(|film| film.number == number) {
            return self.discarded.push(self.films.remove(at));
        }
        self.numbered = self.numbered.max(number);
        if let Some(at) = self.versions.iter().position(|version| version.number == number) {
            let version = self.versions.remove(at);
            self.discarded.push(version);
            self.discarded.sort_by_key(|version| version.number);
        }
    }

    /// What `discard` set aside of `number`, back in its place.
    pub(crate) fn undiscard(&mut self, number: u32) {
        if let Some(at) = self.discarded.iter().position(|version| version.number == number) {
            let version = self.discarded.remove(at);
            if version.is_beside() { return self.films.push(version) }
            self.versions.push(version);
            self.versions.sort_by_key(|version| version.number);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Lock {
    pub format: u32,
    /// Every file, by sha256.
    #[serde(default)]
    pub files: BTreeMap<String, File>,
    /// By name key. An asset the project no longer names is kept, its versions with it, until it is
    /// renamed or reclaimed.
    #[serde(default)]
    pub assets: BTreeMap<String, Asset>,
    /// By idempotency key. Never in the lock's own rows, which a project copy carries: `Folder::lock` reads it from `WALK`.
    #[serde(skip)]
    pub pending: OnItsWay,
    /// What `cozy run`s left here: they belong to no asset, and no memo holds them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<RunFile>,
    /// Each package's own tags, by the name its memo knows it by, as last read.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reserved: BTreeMap<String, Vec<String>>,
    /// What each tool outputs, `image`, `video` or `audio`, as its interface last said, for what `defaults` fill before it has a version.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub makes: BTreeMap<String, String>,
    /// What each package of others declares of its boxes' words, by the name a box holds it by (`api::workflow`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub workflows: BTreeMap<String, api::workflow::Workflows>,
    /// Each published release the project ran, `org/pkg@release <hub>`, and its digest at its first run (xs-196): every later run of it
    /// installs exactly those files, on any computer the project goes to.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub releases: BTreeMap<String, String>,
    /// As `pending`.
    #[serde(skip)]
    pub walk: Owed,
}

/// One file a `cozy run` left in the project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct RunFile {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<api::ids::RunId>,
    pub run: u64,
    pub function: String,
    pub output: String,
    pub sha256: String,
}

impl RunFile {
    /// Whether `version` is this row's run's: by the run's id when both say one (its number is only a label), else by its number.
    pub(crate) fn of(&self, version: &Version) -> bool {
        match (&self.run_id, &version.run_id) {
            (Some(row), Some(version)) => row == version,
            (None, None) => version.run == Some(self.run),
            _ => false,
        }
    }
}

impl Default for Lock {
    fn default() -> Self {
        Self { format: FORMAT, files: BTreeMap::new(), assets: BTreeMap::new(), pending: OnItsWay::default(), runs: vec![], reserved: BTreeMap::new(), makes: BTreeMap::new(), workflows: BTreeMap::new(), releases: BTreeMap::new(), walk: Owed::default() }
    }
}

/// What a render asked that the project's walk has not sent yet.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Owed {
    /// Each render not done, in the order asked.
    #[serde(default, skip_serializing_if = "List::is_none")]
    pub asks: List<Ask>,
    /// The `Idempotency-Key`s this walk was asked under, and each ask's digest: a retry across a restart adds nothing.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub asked: BTreeMap<String, String>,
    /// What renders going may still call an asset, (from, to): a run on its way, a job being sent. Its row is under the new name; these find it until the walk ends.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub renames: Vec<(String, String)>,
    /// This walk's runs not over: what they land is their version's. With the version listed whose file is on its way, which a restart follows.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub runs: BTreeMap<u64, Option<Coming>>,
    /// What those landed so far, each output's newest: what its next revision takes the place of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landing: Vec<RunFile>,
    /// The chats' answers whose calls of Cozy's own functions are being done (cl-1486), by the answer's id, until their model is asked on.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub works: BTreeMap<String, super::chat_work::Work>,
    /// What chats have asked their person and gone on without: each question, with its answer's id, until it's answered or needless (cl-1946).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open: Vec<super::chat_work::Open>,
    /// The chats' answers whose conversations are being summed up ahead of the next question (cl-1543), by the answer's id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sums: BTreeMap<String, super::chat_fit::Sum>,
    /// What's written to the chats while they answer (cl-1743), in the order written, until each is asked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<super::chat_line::Message>,
}

/// What a walk owes: what it sent and what its renders asked. Kept apart from the project, so it changes as often as it likes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct WalkFile {
    /// The project and Calcifer it is of: a copy of the project, which has its own id, or another Calcifer, doesn't go on with paid
    /// work. A moved folder is the same project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
    #[serde(default, skip_serializing_if = "OnItsWay::is_none")]
    pub pending: OnItsWay,
    #[serde(default)]
    pub walk: Owed,
    /// What of it couldn't be read, as it was saved (`db::WALK_UNREAD`): its runs go on, and what they land is kept.
    #[serde(skip)]
    pub unread: Vec<Value>,
    /// The walk saved is another's, and nothing of it stays, what this Cozy doesn't know neither.
    #[serde(skip)]
    pub anew: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Bound {
    /// The project's id; empty in a walk from before projects kept one, which goes on where it is.
    #[serde(default)]
    pub project: String,
    pub calcifer: String,
}

impl Bound {
    /// Of another project than `here` (a copy, which has its own id) or another Calcifer's: what it was doing isn't `here`'s.
    fn elsewhere(&self, here: &Bound) -> bool {
        self.calcifer != here.calcifer || (!self.project.is_empty() && self.project != here.project)
    }
}

/// The board a render ended on, with the project and Calcifer whose render it was.
#[derive(Serialize, Deserialize)]
struct KeptBoard {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bound: Option<Bound>,
    board: api::calcifer::project::Board,
}

/// This Calcifer's id, the same across its restarts, once it has said it.
static CALCIFER: std::sync::OnceLock<String> = std::sync::OnceLock::new();


/// Reads this Calcifer's id from `dir`, or makes it. Before any project is read.
pub(crate) fn bind_calcifer(dir: &Path) -> Result<(), Error> {
    let path = dir.join("id");
    let id = match std::fs::read_to_string(&path) {
        Ok(id) if !id.trim().is_empty() => id.trim().to_owned(),
        // A new id ends every run still going in every project.
        Err(why) if why.kind() != std::io::ErrorKind::NotFound => {
            return Err(Error::new(Kind::Unavailable, "calcifer_id", format!("Cozy couldn't read {}: {why}.", path.display())));
        }
        _ => {
            let id = super::new_key();
            durable::replace(&path, id.as_bytes(), 0o600).map_err(io)?;
            id
        }
    };
    let _ = CALCIFER.set(id);
    Ok(())
}

/// Why a render isn't made where its project's walk doesn't go on (`Folder::unbind_elsewhere`).
fn asked_elsewhere() -> Error {
    Error::new(Kind::Unavailable, "render_elsewhere", "This render was asked for in another copy of this project or by another Cozy, so it isn't made here.").remedy("Press Render to make it here.")
}

/// A project's run is recorded in `tx`, for this Calcifer to go on with.
pub(crate) fn sent_here(tx: &rusqlite::Transaction<'_>) -> rusqlite::Result<()> {
    let Some(calcifer) = CALCIFER.get() else { return Ok(()) };
    tx.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)", [RUNS_OF, calcifer]).map(drop)
}

impl WalkFile {
    /// Whether a take of box `name` is being made, or waits.
    pub(super) fn makes(&self, name: &str) -> bool {
        self.walk.asks.iter().flat_map(|ask| &ask.takes).any(|take| take.asset == name) || self.pending.values().any(|pending| pending.asset == name)
    }

    /// The walk `text` holds. One that can't all be read is read piece by piece, and what's left is kept (`unread`): all of `text`, if no
    /// piece can be.
    pub(super) fn read(text: String) -> Self {
        serde_json::from_str(&text).unwrap_or_else(|error| {
            warn!("a project's saved walk couldn't all be read, so what couldn't is kept aside: {}", super::unparsed(&error));
            Self::pieces(&text).map_or_else(|| Self { unread: vec![text.into()], ..Self::default() }, |(_, walk)| walk)
        })
    }

    /// The walk `text` holds, and `text` without the pieces of it that can't be read, which are in `unread`.
    pub(super) fn pieces(text: &str) -> Option<(Value, Self)> {
        let mut saved: Value = serde_json::from_str(text).ok()?;
        if let Ok(whole) = serde_json::from_str(text) {
            return Some((saved, whole));
        }
        let mut unread = vec![];
        apart::<OnItsWay, Pending>(&mut saved, "/pending", &mut unread);
        // One on its way is followed into its box by what of it can be read.
        let going: Vec<_> = unread.iter().filter_map(|piece| Some((piece["at"].as_str()?.strip_prefix("/pending/")?.to_owned(), mended(&piece["was"])?))).collect();
        apart::<List<Ask>, Ask>(&mut saved, "/walk/asks", &mut unread);
        apart::<BTreeMap<String, String>, String>(&mut saved, "/walk/asked", &mut unread);
        apart::<Vec<(String, String)>, (String, String)>(&mut saved, "/walk/renames", &mut unread);
        apart::<BTreeMap<u64, Option<Coming>>, Option<Coming>>(&mut saved, "/walk/runs", &mut unread);
        apart::<Vec<RunFile>, RunFile>(&mut saved, "/walk/landing", &mut unread);
        apart::<BTreeMap<String, super::chat_work::Work>, super::chat_work::Work>(&mut saved, "/walk/works", &mut unread);
        apart::<Vec<super::chat_work::Open>, super::chat_work::Open>(&mut saved, "/walk/open", &mut unread);
        apart::<BTreeMap<String, super::chat_fit::Sum>, super::chat_fit::Sum>(&mut saved, "/walk/sums", &mut unread);
        apart::<Vec<super::chat_line::Message>, super::chat_line::Message>(&mut saved, "/walk/messages", &mut unread);
        let mut walk = Self::deserialize(&saved).ok()?;
        walk.pending.extend(going);
        // A render whose take is on its way stays, with nothing more to send: what asks for that take joins it there.
        for was in unread.iter().filter(|piece| piece["at"] == "/walk/asks").map(|piece| &piece["was"]) {
            if walk.pending.values().any(|pending| was["id"] == pending.ask.as_str()) {
                walk.walk.asks.extend(Ask::deserialize(json!({"id": was["id"], "digest": was["digest"], "target": was["target"]})));
            }
        }
        walk.unread = unread;
        Some((saved, walk))
    }

    /// Of `here` while there's any of it.
    fn bind(&mut self, here: Option<Bound>) {
        self.bound = here.filter(|_| !self.is_empty() || !self.unread.is_empty());
        self.anew = false;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty() && self.walk.is_empty()
    }

    /// What was sent under `key` is run `number`.
    pub(crate) fn sent_as(&mut self, key: &str, number: u64) {
        let Some(pending) = self.pending.get_mut(key) else { return };
        pending.run = number;
        self.walk.runs.insert(number, None);
    }
}

/// Moves into `unread`, with where it was, each entry of the map or list at `at` that's no `T`, then all of it if it's still no `C`.
fn apart<C: Default + Serialize + serde::de::DeserializeOwned, T: serde::de::DeserializeOwned>(saved: &mut Value, at: &str, unread: &mut Vec<Value>) {
    let Some(held) = saved.pointer_mut(at) else { return };
    match held {
        Value::Object(map) => {
            let wrong: Vec<String> = map.iter().filter(|(_, was)| T::deserialize(*was).is_err()).map(|(key, _)| key.clone()).collect();
            unread.extend(wrong.iter().map(|key| json!({"at": format!("{at}/{key}"), "was": map.remove(key)})));
        }
        Value::Array(list) => {
            let (right, wrong): (Vec<_>, Vec<_>) = list.drain(..).partition(|was| T::deserialize(was).is_ok());
            *list = right;
            unread.extend(wrong.into_iter().map(|was| json!({"at": at, "was": was})));
        }
        _ => {}
    }
    if C::deserialize(&*held).is_err() {
        unread.push(json!({"at": at, "was": std::mem::replace(held, json!(C::default()))}));
    }
}

/// What the pieces `unread` were of, by the names the boxes had as it was saved.
fn pieces_said(unread: &[Value]) -> String {
    let of = |at: &str, names: fn(&Value) -> Vec<&Value>| {
        let pieces = unread.iter().filter(|piece| piece["at"].as_str().is_some_and(|was| was.starts_with(at)));
        pieces.flat_map(|piece| names(&piece["was"])).filter_map(Value::as_str).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(", ")
    };
    let queued = of("/walk/asks", |ask| ask["takes"].as_array().into_iter().flatten().map(|take| &take["asset"]).collect());
    let going = of("/pending/", |pending| vec![&pending["asset"]]);
    let asked = [of("/walk/works/", |work| vec![&work["name"]]), of("/walk/open", |open| vec![&open["name"]])].into_iter().filter(|names| !names.is_empty()).collect::<Vec<_>>().join(", ");
    let said = [("No longer queued", queued), ("Already rendering, and still finishes", going), ("A chat stopped, and any question it asked is gone", asked)];
    let said: String = said.iter().filter(|(_, names)| !names.is_empty()).map(|(what, names)| format!(" {what}: {names}.")).collect();
    if said.is_empty() { said } else { said + " Those are the names they had then." }
}

/// As much as can be read of `was`, a take on its way. None: not even its box.
fn mended(was: &Value) -> Option<Pending> {
    let mut read = json!({"asset": was["asset"], "version": {}, "target": Target::default()});
    for at in ["", "/version"] {
        for (key, value) in was.pointer(at).and_then(Value::as_object).into_iter().flatten() {
            let mut more = read.clone();
            more.pointer_mut(at)?[key] = value.clone();
            if Pending::deserialize(&more).is_ok() {
                read = more;
            }
        }
    }
    Pending::deserialize(&read).ok()
}

impl Take {
    /// The id of the take that it's to be an upscale of.
    pub(crate) fn upscales(&self) -> Option<&str> {
        self.with.as_ref()?.of.as_deref()
    }
}

impl Pending {
    /// The job it is of, under the key `key` it is sent with.
    pub(crate) fn job_of<'a>(&'a self, key: &'a str) -> &'a str {
        if self.job.is_empty() { key } else { &self.job }
    }

    /// The timeline shot it makes anew: what it was asked, else as its version holds it.
    pub(crate) fn interval(&self) -> Option<&str> {
        if self.version.of_shot.is_some() { return None }
        let made = || {
            self.version
                .fields
                .as_ref()?
                .get("video_shot")
                .or_else(|| self.version.fields.as_ref()?.get("video_span"))?
                .as_str()
        };
        self.take.as_deref().map_or_else(made, Take::target_video_shot)
    }

    /// Approved when it lands (`--approve`).
    pub(crate) fn approve(&self) -> bool {
        self.take.as_ref().is_some_and(|take| take.approve)
    }
}

/// One render: the project's boxes as they were when asked (its snapshot, `Folder::asked`), and what it owes. It plans on that
/// snapshot alone, so an edit after it touches nothing of it, and a restart resumes it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Ask {
    pub id: String,
    /// Its snapshot's sha256: asks of the same snapshot make the same inputs.
    pub digest: String,
    /// Where what it brings up goes.
    pub target: Target,
    /// What it sent or tried, made or failed, by name key: each is tried once.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub sent: BTreeSet<String>,
    /// New versions of named assets, one each.
    #[serde(default, skip_serializing_if = "List::is_none")]
    pub takes: List<Take>,
    /// On `new:<sku>`, the one rental it agreed to (cl-1066): its walk orders it as it sends, and its work goes there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<crate::rentals::RenderOrder>,
    /// `Runs::downloads`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub downloads: bool,
    /// `Runs::unattended`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unattended: bool,
    /// How much a person let each of its jobs download to their own computer (`downloads`), by key; what they let a job only ask for on its
    /// way, by `beside` it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub agreed: BTreeMap<String, api::machine::Allowed>,
}

impl Ask {
    /// Where job `key` of it goes.
    pub(crate) fn goes(&self, key: &str) -> &Target {
        self.takes.iter().find(|take| take.key == key).map_or(&self.target, |take| &take.target)
    }
}

fn is_zero<T: Default + PartialEq>(n: &T) -> bool {
    *n == T::default()
}

fn is_zero_f(n: &f64) -> bool {
    *n == 0.0
}

impl Owed {
    pub(crate) fn is_empty(&self) -> bool {
        self.asks.is_empty() && self.asked.is_empty() && self.renames.is_empty() && self.runs.is_empty() && self.works.is_empty() && self.open.is_empty() && self.sums.is_empty() && self.messages.is_empty()
    }
}

/// A version listed before its files have landed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Coming {
    pub name: String,
    /// The version's id: its number can move as projects sync.
    #[serde(default)]
    pub id: String,
    pub number: u32,
    pub take: bool,
}

/// The machines a version may be made on, and the Hub its function is read from.
#[derive(Default, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Target {
    pub on: Vec<On>,
    pub hub: String,
    /// It named no machine (cl-1175): `on` is where a render naming none went when it was asked, and a machine added or rented since may
    /// take it too, as one with room takes what this computer's disk can't hold (`Walk::wider`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub any: bool,
}

/// One new version of `asset`, sent under `key`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Take {
    pub key: String,
    pub asset: String,
    /// Its number, given as it's asked and nobody else's from then on (cl-1573). 0: this computer makes it, and numbers it as it lands.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub number: u32,
    /// When this take was asked, in epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<i64>,
    /// What its box was when asked, as a digest: its key without its rewrite, its rewriter, and what it read.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub asked_as: String,
    /// The takes it is to read, by their keys (`actions::answers`).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub reads: BTreeSet<String>,
    #[serde(flatten)]
    pub target: Target,
    /// Pinned when it lands (`--approve`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub approve: bool,
    /// Pick up from here: the take its new part goes on from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<api::calcifer::project::Pickup>,
    /// A chat's: how it was asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<super::chat::Next>,
    /// The destination of a generated Character take, independent of later edits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_look: Option<String>,
    /// Another tool than its box's own makes it (`Runs::with`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<api::calcifer::project::With>,
    /// The draft it's made of (`Runs::draft`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<super::draft_takes::Drafted>,
    /// One shot of its box's timeline alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_shot: Option<String>,
    /// Legacy v1 alias for `video_shot`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_span: Option<String>,
    /// Explicit seed override for this take (`cozy render --seed`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-render prompt enhancer override (`cozy render --rewriter ...`; Owner decision 2026-12-18).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter: Option<String>,
    /// Per-render opt-out of automatic prompt enhancement (`cozy render --no-enhance`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_enhance: bool,
    /// How often a machine refused its run as its disk had no room for the models (cl-1762), or none took it (cl-1799).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub roomless: u32,
}

impl Take {
    /// Target timeline shot ID (`video_shot`, falling back to legacy `video_span`).
    pub(crate) fn target_video_shot(&self) -> Option<&str> {
        self.video_shot.as_deref().or(self.video_span.as_deref())
    }

    /// Someone reads a message's answer as it's written. A box rendered, a chat's too, is one of what may be many.
    pub(super) fn priority(&self) -> api::machine::Priority {
        match self.chat.as_ref().is_some_and(|asked| asked.waited) {
            true => api::machine::Priority::Interactive,
            false => api::machine::Priority::Normal,
        }
    }
}

impl Lock {
    /// The width and height of the file `sha256`, 0 where nothing measured it yet.
    pub(super) fn measured(&self, sha256: &str) -> Option<(u64, u64)> {
        self.files.get(sha256).map(|file| (file.width, file.height))
    }

    /// The files whose hash starts with `prefix`.
    pub(crate) fn matching(&self, prefix: &str) -> Vec<&File> {
        let from = format!("sha256:{prefix}");
        self.files.range(from.clone()..).take_while(|(sha256, _)| sha256.starts_with(&from)).map(|(_, file)| file).collect()
    }

    /// Whether its walk owes anything: asked and not sent, or sent and not landed.
    pub(crate) fn owes(&self) -> bool {
        !self.walk.asks.is_empty() || !self.pending.is_empty() || !self.walk.renames.is_empty() || !self.walk.runs.is_empty()
    }

    /// Whether a render it owes, on a machine that's `there` or on one it didn't name, has begun its timeline's film: a shot of it is made, or is
    /// sent and not among the runs `unbegun`. The same build makes the rest.
    pub(crate) fn has_a_film_begun(&self, unbegun: &std::collections::HashSet<String>, there: &dyn Fn(&str) -> bool) -> bool {
        let elsewhere = |target: &Target| !target.any && !target.on.is_empty() && target.on.iter().all(|on| matches!(on, On::Machine(name) if !there(name)));
        let owed: std::collections::HashSet<&str> = self.walk.asks.iter().flat_map(|ask| &ask.takes).filter(|take| !elsewhere(&take.target)).map(|take| take.key.as_str()).collect();
        let of = |version: &Version| version.of_shot.as_ref().is_some_and(|of| owed.contains(of.asked.as_str()));
        !owed.is_empty() && (self.assets.values().flat_map(|held| &held.films).any(of) || self.pending.iter().any(|(key, sent)| sent.run > 0 && of(&sent.version) && !unbegun.contains(key)))
    }

    /// The number `version` of `name` lands with: the one it was asked with, else the next, as when another computer's version took that
    /// one meanwhile.
    pub(crate) fn number_for(&mut self, name: &str, kind: &str, version: &Version) -> u32 {
        let taken = self.asset(name).is_some_and(|held| {
            let mut others = held.on_record().map(|other| (other.number, &other.id)).chain(held.unread.iter().map(|other| (other.number, &other.id)));
            others.any(|(number, id)| number == version.number && *id != version.id)
        });
        match version.number == 0 || taken && !version.id.is_empty() {
            true if version.is_beside() => self.asset(name).map_or(FILMS, Asset::last_film) + 1,
            true => self.number(name, kind),
            false => version.number,
        }
    }

    /// Take `key` isn't needed, as its box has what it would make: the next one asked gets its number, unless one was asked since.
    pub(crate) fn unneeded(&mut self, key: &str) {
        let Some(take) = self.walk.asks.iter().flat_map(|ask| &ask.takes).find(|take| take.key == key) else { return };
        if let Some(held) = self.assets.get_mut(&name_key(&take.asset)).filter(|held| take.number > 0 && held.numbered == take.number) {
            held.numbered -= 1;
        }
    }

    /// The seed `name` failed with on `inputs`, which its next take goes on with, so finished segments aren't paid twice. None once a take
    /// asked or on its way has it.
    pub(crate) fn seed_again(&self, name: &str, inputs: &str) -> Option<u64> {
        let key = name_key(name);
        let seed = self.asset(name)?.tried.as_ref().filter(|tried| tried.inputs == inputs)?.seed;
        let asked = self.walk.asks.iter().flat_map(|ask| &ask.takes).any(|take| name_key(&take.asset) == key && take.seed == Some(seed));
        let going = self.pending.values().any(|pending| name_key(&pending.asset) == key && pending.version.inputs == inputs && pending.version.seed == Some(seed));
        (!asked && !going).then_some(seed)
    }

    pub(crate) fn asset(&self, name: &str) -> Option<&Asset> {
        self.assets.get(&self.row_of(name))
    }

    #[cfg(test)]
    pub(crate) fn asset_existing_mut(&mut self, name: &str) -> Option<&mut Asset> {
        let key = self.row_of(name);
        self.assets.get_mut(&key)
    }

    /// A version says file `sha256` is an orbit (xs-180): its poster is its front, frame 0 (cl-1131).
    pub(crate) fn turns(&self, sha256: &str) -> bool {
        let said = |version: &Version| version.files.iter().any(|(output, held)| held == sha256 && version.metadata.get(output).is_some_and(|said| said.contains_key("orbit")));
        self.assets.values().flat_map(|asset| &asset.versions).any(said)
    }

    /// Where `name`'s row is: under its name, else what a rename made it.
    fn row_of(&self, name: &str) -> String {
        let key = name_key(name);
        match self.assets.contains_key(&key) {
            true => key,
            false => self.walk.renames.iter().find(|(from, _)| name_key(from) == key).map_or(key, |(_, to)| name_key(to)),
        }
    }

    /// `from` is called `to` now, and what still says `from` finds it. A name taken again is what took it.
    pub(crate) fn called(&mut self, from: &str, to: &str) {
        let (key, new) = (name_key(from), name_key(to));
        if key == new {
            return;
        }
        self.walk.renames.retain(|(was, _)| name_key(was) != new);
        self.walk.renames.iter_mut().filter(|(_, now)| name_key(now) == key).for_each(|(_, now)| to.clone_into(now));
        self.walk.renames.push((from.to_owned(), to.to_owned()));
    }

    /// Whether `claim(name)` has stale rename aliases or non-versioned remnants to clear.
    pub(crate) fn has_stale_claim(&self, name: &str) -> bool {
        let key = name_key(name);
        self.walk.renames.iter().any(|(was, _)| name_key(was) == key)
            || self.assets.get(&key).is_some_and(|held| !held.has_versions())
    }

    /// A new box takes `name`: drop any stale rename alias from `name` and any non-versioned remnant
    /// left under `name` so the new box never inherits a prior box's versions, failures, or retry seeds.
    pub(crate) fn claim(&mut self, name: &str) {
        let key = name_key(name);
        self.walk.renames.retain(|(was, _)| name_key(was) != key);
        if self.assets.get(&key).is_some_and(|held| !held.has_versions()) {
            self.assets.remove(&key);
        }
    }

    pub(crate) fn asset_mut(&mut self, name: &str, kind: &str) -> &mut Asset {
        let key = self.row_of(name);
        let own = key == name_key(name);
        let asset = self.assets.entry(key).or_default();
        if own {
            asset.name = name.to_owned();
        }
        if !kind.is_empty() {
            asset.kind = kind.to_owned();
        }
        asset
    }

    /// `name`'s next number, given now: one past every number it gave. Of a take on its way, an older build kept that only here (cl-1573).
    pub(crate) fn number(&mut self, name: &str, kind: &str) -> u32 {
        let going = self.pending.values().filter(|pending| name_key(&pending.asset) == name_key(name)).map(|pending| pending.version.number).max();
        let asset = self.asset_mut(name, kind);
        asset.numbered = asset.last_number().max(going.unwrap_or(0)) + 1;
        asset.numbered
    }

    /// `files` as `name`'s next version, unless a version holds that file already: its number, and whether it did. It made none of it, so it never reads as
    /// current, and it says no words.
    pub(crate) fn joined(&mut self, name: &str, kind: &str, files: Files) -> (u32, bool) {
        self.join_version(name, kind, files, false)
    }

    /// Like [`Self::joined`], marking a newly created version as an explicit user import.
    pub(crate) fn joined_import(&mut self, name: &str, kind: &str, files: Files) -> (u32, bool) {
        self.join_version(name, kind, files, true)
    }

    fn join_version(&mut self, name: &str, kind: &str, files: Files, imported: bool) -> (u32, bool) {
        if let Some(held) = self.asset(name).and_then(|held| held.versions.iter().find(|version| version.main() == main_of(&files))) {
            return (held.number, true);
        }
        let number = self.number(name, kind);
        self.asset_mut(name, kind).list(Version { number, created_at_ms: Some(super::now_ms()), files, imported, text: Some(String::new()), ..Default::default() });
        (number, false)
    }

    /// The rows of a name key, and those `tombstone` set aside of it.
    pub(crate) fn rows_of<'a>(&'a self, key: &str) -> impl Iterator<Item = (&'a String, &'a Asset)> {
        let (key, buried) = (key.to_owned(), format!("{key}{TOMBSTONE}"));
        self.assets.iter().filter(move |(at, _)| **at == key || at.starts_with(&buried))
    }

    /// Whether a file has a row: for what can't be read again from a file here (where it stays, its parts), or the whole hash of one no
    /// version or run records, which a box names only the start of (`approved`, a pin), so it's known once the file is gone from `files/`.
    fn keeps_row(sha256: &str, file: &File, recorded: &BTreeSet<String>) -> bool {
        !file.says_nothing() || !recorded.contains(sha256)
    }

    /// Each file's `row` as this lock is written: what project.db keeps once it commits (`db::commit`).
    pub(crate) fn mark_rows(&mut self) {
        let recorded = self.listed();
        for (sha256, file) in &mut self.files {
            file.row = Self::keeps_row(sha256, file, &recorded);
        }
    }

    /// Each asset whose name the file has lost and with nothing on its way, set aside under a key no name can be, so that a later asset of that
    /// name starts with no versions. It stays an orphan until its undo window ends (`purge`), and renaming it in the browser still finds it.
    pub(crate) fn tombstone(&mut self, named: impl Fn(&str) -> bool) -> bool {
        let going: BTreeSet<String> = (self.pending.values().map(|pending| name_key(&pending.asset)))
            .chain(self.walk.asks.iter().flat_map(|ask| ask.takes.iter().map(|take| name_key(&take.asset))))
            .collect();
        let lost: Vec<String> = self.assets.keys().filter(|key| !key.contains(TOMBSTONE) && !named(key) && !going.contains(*key)).cloned().collect();
        lost.iter().for_each(|key| {
            self.bury(key);
        });
        !lost.is_empty()
    }

    /// The row under `key` set aside, deleted now: what it holds stays, for Undo, until its window ends (`purge`), and that name starts with none.
    /// Whether it held a file, set aside so: its project's purge is due once the window ends.
    pub(crate) fn bury(&mut self, key: &str) -> bool {
        // One that holds nothing still knows the numbers it gave, for a box that comes back.
        let Some(mut held) = self.assets.remove(key).filter(|held| held.holds() || held.numbered > 0) else { return false };
        let holds = held.holds();
        if held.name.is_empty() {
            held.name = key.to_owned();
        }
        held.deleted_ms = Some(super::now_ms());
        let free = self.free_row(key);
        self.assets.insert(free, held);
        holds
    }

    /// `version`, which landed only after box `id`, `name` until then, was deleted, on that box's row set aside, so that it comes back and goes
    /// with it.
    pub(crate) fn list_deleted(&mut self, name: &str, id: &str, kind: &str, version: Version) {
        let key = name_key(name);
        // Deleted by something else than its route (a sync), its row may still stand under its name, and is set aside now.
        let stands = self.assets.get(&key).is_some_and(|held| held.id == id);
        let at = if stands { Some(key.clone()) } else { self.buried(name, id, |held| held.id == id).cloned() };
        let at = at.unwrap_or_else(|| (1..).map(|n| format!("{key}{TOMBSTONE}{n}")).find(|at| !self.assets.contains_key(at)).expect("a free key"));
        let held = self.assets.entry(at).or_insert_with(|| Asset { id: id.to_owned(), name: name.to_owned(), kind: kind.to_owned(), deleted_ms: Some(super::now_ms()), ..Default::default() });
        // Listed already, as Cozy stopped before the walk had noted it: the same take, by the number it got.
        let listed = held.on_record().find(|other| other.id == version.id).map(|other| other.number);
        let taken = held.on_record().any(|other| other.number == version.number);
        let film = version.is_beside();
        let next = || if film { held.last_film() + 1 } else { held.last_number() + 1 };
        let number = listed.unwrap_or_else(|| if version.number == 0 || taken { next() } else { version.number });
        if !film { held.numbered = held.numbered.max(number); }
        held.list(Version { number, ..version });
        if stands {
            self.bury(&key);
        }
    }

    /// Every sha256 a version or a run has on record here, of any asset, discarded too: all `reclaim` may delete, once nothing uses it.
    pub(crate) fn recorded(&self) -> BTreeSet<String> {
        let unread = self.assets.values().flat_map(|row| &row.unread).flat_map(|unread| &unread.hashes);
        self.listed().into_iter().chain(unread.cloned()).collect()
    }

    /// The searches whose frames it still lists.
    pub(crate) fn searches(&self) -> BTreeSet<api::ids::RunId> {
        self.runs.iter().filter(|row| row.function.starts_with(api::calcifer::goes::FRAME_FINDER)).filter_map(|row| row.run_id.clone()).collect()
    }

    /// Those of them that are files of the project's for sure: what a version that can't be read here names may be none.
    fn listed(&self) -> BTreeSet<String> {
        let discarded = self.assets.values().flat_map(|held| &held.discarded).flat_map(Version::kept).map(String::as_str);
        let held = self.assets.values().flat_map(|row| row.held.iter().chain(&row.held_media)).map(String::as_str);
        let versions = self.assets.values().flat_map(|held| held.versions.iter().chain(&held.films)).chain(self.pending.values().map(|pending| &pending.version)).flat_map(Version::kept).map(String::as_str);
        versions.chain(discarded).chain(held).chain(self.runs.iter().map(|row| row.sha256.as_str())).map(str::to_owned).collect()
    }

    /// The latest row `tombstone` set aside of `name` that Undo can still bring back, back under its name, if nothing holds that. Whether one came back.
    pub(crate) fn untombstone(&mut self, name: &str) -> bool {
        self.restore(name, "")
    }

    /// Box `id`'s row a delete set aside, whatever it was called (any of `name`'s with no id), back under `name` as it was before, if its window hasn't ended and
    /// nothing holds that name. Whether one came back. Of one whose window has ended only the numbers it gave do, so that none is given again.
    pub(crate) fn restore(&mut self, name: &str, id: &str) -> bool {
        let key = name_key(name);
        if self.assets.contains_key(&key) {
            return false;
        }
        let now = super::now_ms();
        let at = self.buried(name, id, |held| !held.lapsed(now) && held.holds()).cloned();
        let Some(mut held) = at.and_then(|at| self.assets.remove(&at)) else {
            let was = self.buried(name, id, |held| !id.is_empty() && held.id == id).map(|at| &self.assets[at]);
            let numbered = was.map(|was| Asset { id: id.to_owned(), name: name.to_owned(), kind: was.kind.clone(), numbered: was.last_number(), ..Asset::default() });
            if let Some(held) = numbered.filter(|held| held.numbered > 0) { self.assets.insert(key, held); }
            return false;
        };
        (held.deleted_ms, held.held) = (None, None);
        held.held_media.clear();
        held.name = name.to_owned();
        if held.has_versions() || held.numbered > 0 {
            self.assets.insert(key, held);
        }
        true
    }

    /// Box `name` deleted now: its row and `pin`, the file it showed of its own, set aside for Undo under `id`, its box's.
    pub(crate) fn set_aside(&mut self, name: &str, id: &str, pin: Option<String>, media: BTreeSet<String>) {
        let key = self.row_of(name);
        if pin.is_some() || !media.is_empty() || self.assets.contains_key(&key) {
            let row = self.asset_mut(name, "");
            if row.id.is_empty() {
                id.clone_into(&mut row.id);
            }
            row.held_media = media;
            row.held = pin.filter(|pin| !row.on_record().any(|version| version.files.values().any(|file| file == pin)));
        }
        // Deleted before, and back without its files since: what a render of it still brings has its three hours from now, not from then.
        if !self.bury(&key)
            && let Some(row) = self.buried(name, id, |held| !id.is_empty() && held.id == id).cloned().and_then(|at| self.assets.get_mut(&at))
        {
            row.deleted_ms = Some(super::now_ms());
        }
    }

    /// Deleted box `id`, `name` until then, is past bringing back, as if deleted at `ended`: the purge takes its files next.
    pub(crate) fn end(&mut self, name: &str, id: &str, ended: i64) {
        if let Some(row) = self.buried(name, id, |held| held.id == id).cloned().and_then(|at| self.assets.get_mut(&at)) {
            row.deleted_ms = Some(ended);
        }
    }

    /// Take `number` of `name`, set aside, is past bringing back: on a row of its own that no box finds, for the purge.
    pub(crate) fn end_take(&mut self, name: &str, number: u32, ended: i64) {
        let held = self.asset_mut(name, "");
        let Some(at) = held.discarded.iter().position(|take| take.number == number) else { return };
        let take = held.discarded.remove(at);
        let row = self.free_row("");
        let mut gone = Asset { deleted_ms: Some(ended), ..Asset::default() };
        gone.list(take);
        self.assets.insert(row, gone);
    }

    /// Whether an upscale has outlived its take (`Asset::is_left_alone`).
    pub(crate) fn has_left_alone(&self) -> bool {
        self.assets.values().any(Asset::is_left_alone)
    }

    /// Run with every change of the lock (`update_lock`). What's been measured since gives the upscales their size and number, as a file is
    /// measured before or after its version is listed. One that has outlived its take, however that came about, goes to a row of its own, and
    /// the purge takes it with its file.
    pub(crate) fn settle_upscales(&mut self) {
        let alone: Vec<Version> = self.assets.values_mut().flat_map(Asset::left_alone).collect();
        if !alone.is_empty() {
            let row = self.free_row("");
            self.assets.insert(row, Asset { deleted_ms: Some(super::now_ms() - super::purge::window_ms() - 1), films: alone, ..Asset::default() });
        }
        for held in self.assets.values_mut().filter(|held| !held.upscales_failed.is_empty()) {
            let takes: BTreeSet<String> = held.takes().into_iter().map(str::to_owned).collect();
            held.upscales_failed.retain(|take, _| takes.contains(take));
        }
        let files = &self.files;
        self.assets.values_mut().filter(|held| held.films.iter().any(|film| film.upscale_of.is_some())).for_each(|held| held.name_upscales(files));
    }

    /// A free key for a row set aside of what went by `key`.
    fn free_row(&self, key: &str) -> String {
        (1..).map(|n| format!("{key}{TOMBSTONE}{n}")).find(|at| !self.assets.contains_key(at)).expect("a free key")
    }

    /// The tombstone row a delete of box `id` (else of `name`) set aside, the latest.
    pub(crate) fn deleted_box(&self, name: &str, id: &str) -> Option<&Asset> {
        self.buried(name, id, |_| true).map(|at| &self.assets[at])
    }

    /// Where the latest row is that a delete of box `id`, whatever it was called, else of `name`, set aside, of those that are `wanted`.
    fn buried(&self, name: &str, id: &str, wanted: impl Fn(&Asset) -> bool) -> Option<&String> {
        let key = name_key(name);
        let latest = |its: &dyn Fn(&str, &Asset) -> bool| {
            let rows = self.assets.iter().filter_map(|(at, held)| Some((at.split_once(TOMBSTONE)?, at, held)));
            rows.filter(|((was, _), _, held)| its(was, held) && wanted(held)).max_by_key(|((_, count), ..)| count.parse::<u32>().unwrap_or(0)).map(|(_, at, _)| at)
        };
        let its = if id.is_empty() { None } else { latest(&|_, held| held.id == id) };
        // A deleted name is free again, so another box's row can have it: it counts only where one of the two has no id.
        its.or_else(|| latest(&|was, held| was == key && (id.is_empty() || held.id.is_empty())))
    }

    /// The row a delete of box `id` set aside under `name`, the latest; none for a box with no id (nothing says it's the same box).
    pub(crate) fn set_aside_of(&self, name: &str, id: &str) -> Option<&Asset> {
        if id.is_empty() {
            return None;
        }
        let prefix = format!("{}{TOMBSTONE}", name_key(name));
        (self.assets.iter())
            .filter(|(at, held)| at.starts_with(&prefix) && held.id == id)
            .max_by_key(|(at, _)| at[prefix.len()..].parse::<u32>().unwrap_or(0))
            .map(|(_, held)| held)
    }

    /// The answer a function gives the same `inputs` and `seed` every time, made already for box `name`. `own` is the seed `inputs` themselves
    /// name, which a version made with no other says nothing of. A chat's later turn has more than its inputs, one someone stopped isn't the
    /// whole answer, and one whose files are neither here nor on a machine is made anew when it's asked for (cl-1862).
    pub(crate) fn made_of(&self, name: &str, inputs: &str, seed: Option<u64>, own: Option<u64>) -> Option<&Version> {
        let same = |version: &&Version| version.inputs == inputs && version.seed.or(own) == seed;
        let there = |sha256: &String| self.files.get(sha256).is_some_and(|file| file.here || file.stays());
        self.asset(name)?.succeeded_versions().rev().filter(same).find(|version| {
            !version.goes_on() && !version.stopped() && version.files.iter().all(|(role, sha256)| role.as_str() == super::format::CLEANED || there(sha256))
        })
    }

    /// Whether `name` is a box deleted from the project that Undo can still bring back.
    pub(crate) fn was_deleted(&self, name: &str, now: i64) -> bool {
        self.deleted_box(name, "").is_some_and(|held| !held.lapsed(now) && held.holds())
    }

    /// `sha256` is on `machine`, and not here: for good, or `coming`. `name` is the file it lands as: what reads it goes by that name, and has
    /// it fetched by it.
    pub(crate) fn away(&mut self, sha256: &str, machine: &str, length: u64, name: &str, coming: bool) {
        let path = file_of(sha256, Path::new(name));
        let ext = path.rsplit_once('.').map(|(_, ext)| format!(".{ext}")).unwrap_or_default();
        let held = self.files.entry(sha256.to_owned()).or_default();
        if !coming || !held.stays() {
            (held.machine, held.length, held.ext) = (machine.to_owned(), length, ext);
        }
        // Whole as `fill` makes a row: a reader bound before the next fill finds its hash and where it lands (cl-815).
        held.sha256 = sha256.to_owned();
        if !held.here {
            held.path = format!("{FILES}/{}{}", hex_of(sha256), held.ext);
        }
    }

    /// Every sha256 a version or pending run of a kept asset names; `keep` says which assets are kept, by key.
    pub(crate) fn named(&self, keep: impl Fn(&str) -> bool) -> BTreeSet<&str> {
        let kept = || self.assets.iter().filter(|(key, _)| keep(key)).map(|(_, asset)| asset);
        let pending = self.pending.values().map(|pending| &pending.version);
        let unread = kept().flat_map(|asset| &asset.unread).filter(|unread| !unread.discarded).flat_map(|unread| &unread.hashes);
        kept().flat_map(|asset| asset.versions.iter().chain(&asset.films)).chain(pending).flat_map(Version::kept).chain(unread).map(String::as_str).collect()
    }
}

/// What this Calcifer holds of one project folder, whichever `Folder` names it, for as long as one does: the last to go closes it (cl-823).
struct Shared {
    /// Captured logical ownership and canonical physical view; a reused drive is another owner.
    key: (PathBuf, PathBuf, Option<super::vault::MountIdentity>),
    /// One writer at a time, with the connection that writes: an act, or a write of no act's, holds it from what it changes to its commit,
    /// SQLite's wait on another program's write lock too. Nothing that only reads waits on it (cl-837).
    writing: Used<Option<rusqlite::Connection>>,
    /// Held while a file is kept and while files are deleted, so one isn't deleted between.
    collecting: Mutex<()>,
    /// What `project.db` holds, read once and kept as each commit leaves it. Held only to look at or swap, never through a wait on SQLite or the
    /// disk.
    held: Used<Option<Held>>,
    /// A connection that only reads: what `held` doesn't keep, and whether another connection committed. In WAL a read waits on no writer.
    reading: Used<Option<rusqlite::Connection>>,
    /// The connections a run journal's reads take, one each: a run list never waits on another read, nor on the document read again
    /// (cl-1010).
    journal: Mutex<JournalReaders>,
    /// The pages in `project.db`'s WAL as `writing`'s last commit left it, and whether a checkpoint is going.
    logged: Arc<std::sync::atomic::AtomicI32>,
    /// The pages past which it's too long (`Shared::checkpoint`).
    long: std::sync::atomic::AtomicI32,
    checkpointing: std::sync::atomic::AtomicBool,
    /// Group-commit WAL durability for `writing` (when `project.db` is in WAL mode): flushes
    /// run outside `writing` and `held` so readers never stall on `fdatasync` and concurrent
    /// writers share a flush.
    durable: platform::durable::Durable,
    /// Whether whoever has the project open was told that the disk refuses it (`Folder::refusal`).
    refused: std::sync::atomic::AtomicBool,
    /// Durable flushes in flight outside `writing` (while still holding the vault read lease):
    /// `close_connections` waits for this to hit 0 before checkpointing or unmounting.
    flushing: AtomicUsize,
    /// Rung as each use of the database ends (its writer's, what's held's, its reader's, a journal read's, a checkpoint's): what a
    /// close waits on (`close_connections`).
    ended: Arc<Ring>,
    /// Its history, read from project.db once.
    book: Mutex<Option<Arc<super::history::Book>>>,
    /// What ffprobe last said of each film at its root.
    films: Mutex<HashMap<PathBuf, Frames>>,
    /// Immutable CAS file sizes under `files/`, cached by relative path (`files/<hex>.<ext>`) so
    /// `orphans()` doesn't stat every orphaned file over FUSE on every revision.
    file_sizes: Mutex<HashMap<String, u64>>,
    /// The files in `files/` that a power loss could still take, by relative path: stored, and not flushed since (`Folder::sure`). Not those
    /// of an earlier Calcifer, or from before the project was last closed: of them nobody knows it any more.
    unsure: Mutex<HashSet<String>>,
    /// The packages installed here, once the project is opened with them.
    packages: OnceLock<Arc<PackagesStore>>,
}

impl Shared {
    /// Moves what the WAL holds into the database beside the writes, until it has caught up with them: the next commit then begins the WAL
    /// again, unless somebody still reads what it held before. While that never happens it only grows, so past `long` the writes wait for
    /// the rest (cl-1657). If a reader stands in the way of that, it's tried again once the WAL is twice as long.
    fn checkpoint(&self, conn: &rusqlite::Connection) -> rusqlite::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut before = 0;
        loop {
            let moved = db::checkpoint(conn)?;
            let pages = self.logged.load(Relaxed);
            if pages >= self.long.load(Relaxed) {
                let _writing = self.writing.lock();
                let long = if db::begin_wal_anew(conn) { crate::store::LONG_WAL_PAGES } else { pages.saturating_mul(2) };
                self.long.store(long, Relaxed);
                return Ok(());
            }
            if moved >= pages || moved <= before { return Ok(()); }
            before = moved;
        }
    }
}

/// A save that waits for the disk (`Folder::stuck`).
#[cfg(test)]
pub(crate) struct Stuck {
    go: Option<std::sync::mpsc::Sender<()>>,
    save: Option<std::thread::JoinHandle<()>>,
}

#[cfg(test)]
impl Stuck {
    pub(crate) fn waits(&self) -> bool { !self.save.as_ref().expect("until it's dropped").is_finished() }
}

#[cfg(test)]
impl Drop for Stuck {
    fn drop(&mut self) {
        drop(self.go.take());
        let saved = self.save.take().expect("once").join();
        if !std::thread::panicking() { saved.unwrap(); }
    }
}

/// Idle journal readers, and how many are reading now.
#[derive(Default)]
struct JournalReaders {
    idle: Vec<rusqlite::Connection>,
    reading: usize,
}

/// One of the database's locks: its writer, what's held of it, its reader. Each use rings `Shared::ended` as it lets go, so a close
/// waits for the uses in flight to end rather than try and refuse (xs-215). Taken in the one order every path takes them: writing,
/// held, reading.
struct Used<T> { lock: Mutex<T>, ended: Arc<Ring> }

impl<T> Used<T> {
    fn new(value: T, ended: &Arc<Ring>) -> Self { Self { lock: Mutex::new(value), ended: ended.clone() } }
    fn lock(&self) -> UsedGuard<'_, T> { UsedGuard { guard: Some(self.lock.lock().unwrap_or_else(PoisonError::into_inner)), ended: &self.ended } }
    fn try_lock(&self) -> Option<UsedGuard<'_, T>> { now(&self.lock).map(|guard| UsedGuard { guard: Some(guard), ended: &self.ended }) }
    fn get_mut(&mut self) -> &mut T { self.lock.get_mut().unwrap_or_else(PoisonError::into_inner) }
}

/// A use of one of the database's locks: rings as it ends.
pub(crate) struct UsedGuard<'a, T> { guard: Option<MutexGuard<'a, T>>, ended: &'a Ring }

impl<T> std::ops::Deref for UsedGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T { self.guard.as_ref().expect("held") }
}

impl<T> std::ops::DerefMut for UsedGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T { self.guard.as_mut().expect("held") }
}

impl<T> Drop for UsedGuard<'_, T> {
    fn drop(&mut self) {
        drop(self.guard.take());
        self.ended.ring();
    }
}

thread_local! {
    /// The projects whose database writer this thread holds now, by root: a read of one's gate asked here would make a transition's
    /// write into it wait on this thread (`vault::ask` refuses it at once).
    static WRITING: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// Whether this thread holds the database writer of the project at `root`.
pub(crate) fn writing_here(root: &Path) -> bool {
    WRITING.with(|writing| writing.borrow().iter().any(|held| held == root))
}

/// The database writer's turn, under a read of its project's gate taken first: the gate before the writer, always (xs-215). A
/// transition that has the project and writes into it (a lock's receipt) so never waits on a writer whose holder waits on that
/// transition. The writer goes first as it ends, then the read.
pub(crate) struct WriterTurn<'a> {
    guard: Option<UsedGuard<'a, Option<rusqlite::Connection>>>,
    root: PathBuf,
    _read: Option<super::vault::Read>,
}

impl<'a> WriterTurn<'a> {
    fn began(guard: UsedGuard<'a, Option<rusqlite::Connection>>, root: PathBuf, read: Option<super::vault::Read>) -> Self {
        WRITING.with(|writing| writing.borrow_mut().push(root.clone()));
        Self { guard: Some(guard), root, _read: read }
    }

    /// Releases `self.shared.writing` (and `WRITING` thread-local) while keeping the vault read
    /// lease (`_read`) alive so a group-commit `fdatasync` runs without holding the writer lock
    /// or letting a vault unmount race with the flush.
    fn release_writer(&mut self) {
        if let Some(guard) = self.guard.take() {
            drop(guard);
            WRITING.with(|writing| {
                let mut writing = writing.borrow_mut();
                if let Some(at) = writing.iter().position(|held| *held == self.root) {
                    writing.remove(at);
                }
            });
        }
    }
}

impl std::ops::Deref for WriterTurn<'_> {
    type Target = Option<rusqlite::Connection>;
    fn deref(&self) -> &Self::Target { self.guard.as_ref().expect("writer turn held") }
}

impl std::ops::DerefMut for WriterTurn<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target { self.guard.as_mut().expect("writer turn held") }
}

impl Drop for WriterTurn<'_> {
    fn drop(&mut self) {
        self.release_writer();
    }
}

struct FlushGuard<'a>(&'a Shared);

impl<'a> FlushGuard<'a> {
    fn begin(shared: &'a Shared) -> Self {
        shared.flushing.fetch_add(1, Ordering::AcqRel);
        Self(shared)
    }
}

impl Drop for FlushGuard<'_> {
    fn drop(&mut self) {
        self.0.flushing.fetch_sub(1, Ordering::AcqRel);
        self.0.ended.ring();
    }
}

pub(crate) const DISK_FAILED: &str = "disk_failed";

/// `meta`'s key of `Folder::last_unsaved_lock`.
const UNSAVED_LOCK: &str = "unsaved-lock";

/// What a person reads of a project whose log the disk refused (`platform::durable`).
fn disk_failed(why: &std::io::Error) -> Error {
    Error::new(Kind::Unavailable, DISK_FAILED, "This computer's disk refused a save.")
        .cause(why.to_string())
        .remedy("What this project saved last is lost if the computer goes off. Make room on the disk. If it goes on, restart Cozy, or copy the project's folder to another disk and open it there.")
}

/// A refusal of the writer's turn, as the run journal says it.
fn journal_refusal(error: Error) -> crate::store::StoreError {
    match error.code.as_str() {
        "project_locked" | "project_view_changed" | "project_busy" => crate::store::StoreError::Locked(error.code.to_string()),
        _ => crate::store::StoreError::Protected(error.code.to_string()),
    }
}

/// `lock` now, or none while another holds it.
fn now<T>(lock: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match lock.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// What a close waits on: told as each use of the database ends, counted so a missed ring can't be.
#[derive(Default)]
struct Ring { told: Mutex<u64>, rung: Condvar, waiting: AtomicUsize }

impl Ring {
    fn ring(&self) {
        // The use's unlock (or `checkpointing`'s store) before the look at `waiting`: without the fence that load may pass it, and a
        // waiter that registered and tried in between sleeps to its bound.
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.waiting.load(Ordering::SeqCst) == 0 { return; }
        *self.told.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.rung.notify_all();
    }

    /// Until `free` (tried with nothing of this ring held), woken as each use ends, or until `until`: whether it was free.
    fn until(&self, until: Instant, mut free: impl FnMut() -> bool) -> bool {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        // Registered before it tries: pairs with `ring`'s fence.
        std::sync::atomic::fence(Ordering::SeqCst);
        let free = loop {
            let seen = *self.told.lock().unwrap_or_else(PoisonError::into_inner);
            if free() { break true; }
            let mut told = self.told.lock().unwrap_or_else(PoisonError::into_inner);
            while *told == seen {
                let Some(left) = until.checked_duration_since(Instant::now()).filter(|left| !left.is_zero()) else { break };
                told = self.rung.wait_timeout(told, left).unwrap_or_else(PoisonError::into_inner).0;
            }
            if *told == seen { break false; }
        };
        self.waiting.fetch_sub(1, Ordering::AcqRel);
        free
    }
}

/// A journal read's turn: counted from its start until it's dropped, on unwind too (a read that panicked left `reading` up, so the
/// project's close answered busy until Calcifer restarted, and a lock failed). Its connection goes back idle, unless the read
/// panicked holding it.
struct JournalReader<'a> {
    shared: &'a Shared,
    conn: Option<rusqlite::Connection>,
}

impl<'a> JournalReader<'a> {
    fn take(shared: &'a Shared) -> Self {
        let mut journal = shared.journal.lock().unwrap_or_else(|e| e.into_inner());
        journal.reading += 1;
        Self { shared, conn: journal.idle.pop() }
    }
}

impl Drop for JournalReader<'_> {
    fn drop(&mut self) {
        let mut journal = self.shared.journal.lock().unwrap_or_else(|e| e.into_inner());
        journal.reading -= 1;
        if let Some(conn) = self.conn.take().filter(|_| !std::thread::panicking() && journal.idle.len() < JOURNAL_READERS) {
            journal.idle.push(conn);
        }
        drop(journal);
        self.shared.ended.ring();
    }
}

/// How many idle journal readers a project keeps: as many as the reads a page and the CLI make at once.
const JOURNAL_READERS: usize = 8;

/// How many frames a film holds, as ffprobe said of it at its size and time.
type Frames = ((u64, std::time::SystemTime), Option<u64>);

/// Connections of a project folder no `Folder` names any more, still closing on their own thread (`Shared::drop`), by the project's
/// root: database uses in flight, which a transition waits for before it checkpoints or unmounts (`vault::forget_with`).
static CLOSING: LazyLock<Mutex<HashMap<PathBuf, usize>>> = LazyLock::new(Mutex::default);

/// Whether the project at `root` has connections still closing.
pub(crate) fn closing(root: &Path) -> bool {
    CLOSING.lock().unwrap_or_else(PoisonError::into_inner).contains_key(root)
}

impl Drop for Shared {
    /// Nothing names the folder now: project.db's connections close, beside whatever dropped it, its WAL checkpointed first. The last
    /// connection's close checkpoints what's left under an exclusive lock every other open waits on, and a slow disk's checkpoint there
    /// outlasted the next open's wait (cl-885); a passive one beside reads and writes leaves it nothing. What the project held is freed
    /// there too, and its memory given back to the OS (cl-870): without that, Calcifer stays as large as the project made it.
    fn drop(&mut self) {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if shared.get(&self.key).is_some_and(|held| held.strong_count() == 0) {
            shared.remove(&self.key);
        }
        drop(shared);
        let writing = self.writing.get_mut().take();
        let reading = self.reading.get_mut().take();
        let journal = std::mem::take(&mut self.journal.get_mut().unwrap_or_else(|e| e.into_inner()).idle);
        let held = self.held.get_mut().take();
        let book = self.book.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        let films = std::mem::take(self.films.get_mut().unwrap_or_else(|e| e.into_inner()));
        if writing.is_none() && reading.is_none() && held.is_none() && journal.is_empty() {
            return;
        }
        let owner = self.key.0.clone();
        *CLOSING.lock().unwrap_or_else(PoisonError::into_inner).entry(owner.clone()).or_default() += 1;
        std::thread::spawn(move || {
            let resident = || platform::contain::host_memory::process(std::process::id()).map_or(0, |memory| memory.rss) >> 20;
            let before = (resident(), platform::heap::committed() >> 20);
            if let Some(conn) = writing.as_ref().or(reading.as_ref()) {
                let _ = conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |_| Ok(()));
            }
            drop((journal, writing, reading, held, book, films));
            let mut closing = CLOSING.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(count) = closing.get_mut(&owner) {
                *count -= 1;
                if *count == 0 { closing.remove(&owner); }
            }
            drop(closing);
            super::vault::work_ended(&owner);
            platform::heap::give_back();
            tracing::info!(
                "a project closed: resident {} → {} MiB, allocator committed {} → {} MiB, in use {} MiB",
                before.0,
                resident(),
                before.1,
                platform::heap::committed() >> 20,
                platform::heap::held() >> 20,
            );
        });
    }
}

struct Held {
    /// `PRAGMA data_version` of `reading` as `stored` was read or committed: another connection's commit moves it, and it's read again.
    seen: i64,
    /// How many times it was read again for another connection's commit.
    loads: u64,
    stored: Stored,
    /// How `files/` stood when the lock's table was filled from it.
    files: String,
    /// Acts that changed what a read shows and nothing project.db keeps (a file here, what's measured on its row): with each, the revision
    /// moves too, or a read worked out once per revision would go on showing what was.
    shown: u64,
    /// An act's commit is under way, which a busy disk can hold for minutes (cl-1906): reads take `stored` as it is until the act swaps in what it
    /// wrote, and don't read its commit from the database first.
    committing: bool,
}

/// Each project folder some `Folder` names now, by its canonical path: one `Shared` while any does.
static SHARED: LazyLock<Mutex<HashMap<(PathBuf, PathBuf, Option<super::vault::MountIdentity>), std::sync::Weak<Shared>>>> = LazyLock::new(Mutex::default);

fn shared(dir: &Path) -> Arc<Shared> {
    let dir = durable::canonical(dir).unwrap_or_else(|_| dir.to_owned());
    let owner = super::vault::logical(&dir);
    let identity = super::vault::mount_identity(&owner);
    let key = (owner, dir, identity);
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(held) = shared.get(&key).and_then(std::sync::Weak::upgrade) {
        return held;
    }
    let ended = Arc::new(Ring::default());
    let durable = platform::durable::Durable::for_path(key.1.join(db::DB), false);
    let held = Arc::new(Shared {
        key: key.clone(),
        writing: Used::new(None, &ended),
        collecting: Mutex::default(),
        held: Used::new(None, &ended),
        reading: Used::new(None, &ended),
        journal: Mutex::default(),
        logged: Arc::default(),
        long: crate::store::LONG_WAL_PAGES.into(),
        checkpointing: std::sync::atomic::AtomicBool::default(),
        durable,
        refused: std::sync::atomic::AtomicBool::default(),
        flushing: AtomicUsize::new(0),
        ended,
        book: Mutex::default(),
        films: Mutex::default(),
        file_sizes: Mutex::default(),
        unsure: Mutex::default(),
        packages: OnceLock::new(),
    });
    shared.insert(key, Arc::downgrade(&held));
    held
}

/// A write that took this long, waiting and held, is said, with how long each took.
const SLOW_MS: f64 = 5.0;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// One act: what it has changed so far of each part, over what was committed when it began. A part it hasn't touched is read from `base`.
struct Acting {
    id: usize,
    base: Stored,
    /// Its base's document, decoded in it (`act_document`) when what's held hadn't been.
    document: RefCell<Option<Arc<super::crdt::Document>>>,
    written: RefCell<Option<Written>>,
    canvas: RefCell<Option<BTreeMap<String, CardRow>>>,
    lock: RefCell<Option<Lock>>,
    walk: RefCell<Option<WalkFile>>,
    measured: RefCell<Option<BTreeMap<String, Measured>>>,
    extra: RefCell<Extra>,
    made: RefCell<Vec<Made>>,
    after: RefCell<Vec<Box<dyn FnOnce(u64)>>>,
    /// What it does to the history that's held (`in_history`).
    history: RefCell<Vec<Box<dyn FnOnce(&Folder)>>>,
    /// Writes to its run journal, committed with it (`join_act`).
    joined: RefCell<Vec<db::Joined>>,
}

thread_local! {
    /// The acts this thread is in, innermost last.
    static ACTING: RefCell<Vec<Rc<Acting>>> = const { RefCell::new(Vec::new()) };
}

/// This thread in an act until it's dropped, however the act ends.
struct In(Rc<Acting>);

impl In {
    fn enter(act: Rc<Acting>) -> Self {
        ACTING.with(|acting| acting.borrow_mut().push(act.clone()));
        Self(act)
    }
}

impl Drop for In {
    fn drop(&mut self) {
        ACTING.with(|acting| acting.borrow_mut().retain(|held| !Rc::ptr_eq(held, &self.0)));
    }
}

/// The act on `id` this thread is in, if one.
fn acting(id: usize) -> Option<Rc<Acting>> {
    ACTING.with(|acting| acting.borrow().iter().rev().find(|held| held.id == id).cloned())
}

/// One of a project's parts, as an act reads and writes it.
macro_rules! part {
    ($read:ident, $write:ident, $field:ident, $ty:ty, $beside:literal) => {
        #[allow(dead_code)]
        fn $read<R>(&self, f: impl FnOnce(&$ty) -> R) -> Result<R, Error> {
            if let Some(act) = acting(self.id()) {
                let held = act.$field.borrow();
                return Ok(f(held.as_ref().unwrap_or(&*act.base.$field)));
            }
            let held = self.held()?;
            Ok(f(&*held.as_ref().expect("held").stored.$field))
        }

        fn $write<R>(&self, f: impl FnOnce(&mut $ty) -> Result<R, Error>) -> Result<R, Error> {
            self.acted(|| {
                let act = acting(self.id()).expect("in its act");
                let mut held = act.$field.borrow_mut();
                f(held.get_or_insert_with(|| (*act.base.$field).clone()))
            }, true, $beside)
        }
    };
}

/// A history change a write made, in the order made.
pub(super) enum Made {
    Written(Written, Written),
    Change(super::history::Change),
}

/// The committed pieces used by a single node read, even across a concurrent rename.
pub(super) struct NodeSnapshot {
    pub written: Arc<Written>,
    pub heads: Arc<Vec<String>>,
    /// The project's revision all of it is from.
    pub seq: u64,
    pub lock: Arc<Lock>,
    pub walk: Arc<WalkFile>,
    pub canvas: Arc<BTreeMap<String, CardRow>>,
}

pub(crate) struct Folder {
    pub dir: PathBuf,
    /// cozy's tools folder, where its ffprobe is (else PATH's).
    pub tools: PathBuf,
    shared: Arc<Shared>,
    /// Why what's landing can't go in just now. It's owed in the walk, and said as a warning until it has.
    unsaved: Mutex<Option<String>>,
}

impl Folder {
    /// Release cached connections before unmounting or moving the storage, once the database's uses in flight have ended: its writer's,
    /// what's held's, its reader's, its journal reads', its checkpoint's. Each is held across one database operation, never a wait on a
    /// network or a worker, and rings as it ends, so this waits for them (up to `until`) rather than tries and refuses; past `until`,
    /// `project_busy`. A use that asks for the project's gate mid-operation is refused behind a closing transition, and ends at an
    /// encrypt's or a rotate's bound, so this never waits in a circle (`vault::Gate`).
    pub(crate) fn close_connections(&self, checkpoint: bool, until: Instant) -> Result<(), Error> {
        let busy = || Error::new(api::error::Kind::Conflict, "project_busy", "Cozy is still working on this project's database. Try again in a moment.");
        // In the one order every path takes them, writing, held, reading, journal (`held()` takes held then reading, a write writing
        // then held), each tried and all let go when one isn't free: none waited on with another held, as a read between its `held`
        // and its `reading` waited for good on a close that held `reading` (e2e 44106684078).
        let mut taken = None;
        let free = self.shared.ended.until(until, || {
            if self.shared.checkpointing.load(std::sync::atomic::Ordering::Acquire) { return false; }
            if self.shared.flushing.load(std::sync::atomic::Ordering::Acquire) > 0 { return false; }
            let Some(writer) = now(&self.shared.writing.lock) else { return false };
            let Some(held) = now(&self.shared.held.lock) else { return false };
            let Some(reader) = now(&self.shared.reading.lock) else { return false };
            let Some(journal) = now(&self.shared.journal) else { return false };
            if journal.reading > 0 { return false; }
            taken = Some((writer, held, reader, journal));
            true
        });
        let Some((mut writer, mut held, mut reader, mut journal)) = taken.filter(|_| free) else { return Err(busy()) };
        journal.idle.clear();
        drop(journal);
        let reading = reader.take();
        drop(reading);
        if checkpoint {
            let extra;
            let conn = match writer.as_ref() {
                Some(conn) => conn,
                None => {
                    extra = db::connect(&self.db(), false)?;
                    &extra
                }
            };
            let occupied: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))
                .map_err(|e| self.refusal().unwrap_or_else(|| Error::new(api::error::Kind::Unavailable, "vault_database", format!("Cozy couldn't save the project before closing it: {e}."))))?;
            // Calcifer's own readers have closed.
            if occupied != 0 { return Err(busy().cause(super::vault::READ_ELSEWHERE)); }
        }
        let writing = writer.take();
        self.shared.durable.reset_dir_sync();
        *held = None;
        drop(reader);
        drop(held);
        drop(writer);
        drop(writing);
        *self.shared.book.lock().expect("history cache") = None;
        self.shared.films.lock().expect("film cache").clear();
        Ok(())
    }

    /// `stamp` of the project in `dir` while anything holds it. Of one nothing does, its transactions' count, read with nothing opened:
    /// another than any it had open, and it moves with each commit.
    pub(crate) fn stamp_at(dir: &Path) -> String {
        let canonical = durable::canonical(dir).unwrap_or_else(|_| dir.to_owned());
        let owner = super::vault::logical(&canonical);
        let identity = super::vault::mount_identity(&owner);
        let key = (owner, canonical, identity);
        let held = SHARED.lock().unwrap_or_else(|e| e.into_inner()).get(&key).and_then(std::sync::Weak::upgrade);
        match held {
            Some(shared) => Self { dir: dir.to_owned(), tools: PathBuf::new(), shared, unsaved: Mutex::default() }.stamp(),
            None => db::seq_at(&dir.join(db::DB)).map_or_else(String::new, |seq| seq.to_string()),
        }
    }

    /// The project in `dir` as Calcifer holds it, else opened for as long as this lives: for what lands from outside a walk.
    pub(crate) fn at(dir: &Path) -> Self {
        Self { dir: dir.to_owned(), tools: PathBuf::new(), shared: shared(dir), unsaved: Mutex::default() }
    }

    /// The current native project in `dir`, measured with ffprobe from `home`'s tools (else PATH).
    pub(crate) fn open(dir: &Path, home: &Home) -> Result<Self, Error> {
        Self::open_with(dir, home, |_| Ok(())).map(|(folder, ())| folder)
    }

    /// Inspect the loaded canonical state before resuming any local work. In particular a
    /// copy must receive its own identity before deciding whether its inherited walk belongs here.
    pub(crate) fn open_with<T>(dir: &Path, home: &Home, inspect: impl FnOnce(&Self) -> Result<T, Error>) -> Result<(Self, T), Error> {
        let folder = Self { dir: dir.to_owned(), tools: home.tools(), shared: shared(dir), unsaved: Mutex::default() };
        drop(folder.held()?);
        let inspected = inspect(&folder)?;
        folder.unbind_elsewhere()?;
        Ok((folder, inspected))
    }

    /// What's written from now on asks these packages' tools which of their fields are prose.
    pub(crate) fn knows(&self, packages: &Arc<PackagesStore>) {
        drop(self.shared.packages.set(packages.clone()));
    }

    /// Which fields of a box of `tool` are prose.
    pub(super) fn prose<'a>(&'a self, tool: Option<&'a Value>) -> super::crdt::Prose<'a> {
        super::crdt::Prose::of(tool, self.shared.packages.get().map(Arc::as_ref))
    }

    /// Its identity: the document's, as its rows keep it beside it (`db::identity`).
    pub(crate) fn canonical_identity(&self) -> Result<Option<(String, String)>, Error> {
        if let Some(found) = self.held()?.as_ref().and_then(|held| held.stored.crdt.as_ref()).and_then(|doc| doc.identity()) {
            return Ok(Some(found));
        }
        self.reading_db(db::identity)
    }

    /// The public route code is local metadata, separate from the native project id.
    pub(crate) fn public_code(&self) -> Result<Option<String>, Error> {
        self.reading_db(|conn| db::meta(conn, "code"))
    }

    /// Replaces `written` inside the active `Folder::act` transaction without attaching a request-scoped history diff.
    pub(super) fn replace_written(&self, next: Written) -> Result<(), Error> {
        self.writing_written(|written| {
            *written = next;
            Ok(())
        })
    }

    /// The keys its runs were named by (cl-987), its key now last.
    pub(crate) fn keys(&self) -> Result<Vec<String>, Error> {
        self.reading_db(db::keys)
    }

    /// `db::key_review`.
    pub(crate) fn key_review(&self) -> Result<bool, Error> {
        self.reading_db(db::key_review)
    }

    /// Keeps `key` as its key now (`db::set_key`): no part of the project moves.
    pub(crate) fn set_key(&self, key: &str, fresh: bool) -> Result<(), Error> {
        self.write_past(|conn| db::set_key(conn, &self.db(), key, fresh))
    }

    /// `db::set_key_now`: as it opens, kept only when no other program holds its write lock (false), never waited on.
    pub(crate) fn set_key_now(&self, key: &str, fresh: bool) -> Result<bool, Error> {
        if self.reading_db(db::locked_elsewhere)? { return Ok(false); }
        self.write_past(|conn| db::set_key_now(conn, &self.db(), key, fresh))
    }

    /// Rare identity changes (first name or a copied project) invalidate the held native view.
    pub(crate) fn set_identity(&self, id: &str, name: &str, code: &str) -> Result<(), Error> {
        crate::store::blocking(|| {
            let mut turn = self.writer_turn()?;
            db::set_identity(self.writer(&mut turn)?, &self.db(), id, name, Some(code)).map_err(|error| self.said_of_disk(error))?;
            *self.shared.held.lock() = None;
            let commit = self.shared.durable.committed();
            self.flush_turn(turn, commit).map_err(|why| disk_failed(&why))
        })
    }

    /// The board the last render here ended on, as project.db keeps it. A copy's (its original's render) or another Calcifer's is none:
    /// its runs aren't this project's, as what its walk owed isn't (`unbind_elsewhere`).
    pub(crate) fn last_board(&self) -> Option<api::calcifer::project::Board> {
        let kept: KeptBoard = self.reading_db(|conn| db::meta(conn, BOARD)).ok().flatten().and_then(|kept| serde_json::from_str(&kept).ok())?;
        let theirs = kept.bound.as_ref().zip(self.bound()).is_some_and(|(bound, here)| bound.elsewhere(&here));
        (!theirs).then_some(kept.board)
    }

    /// Keeps the board a render ended on, for a read after this project has closed and opened again. It waits for no disk: what it made
    /// is saved already.
    pub(crate) fn keep_board(&self, board: &api::calcifer::project::Board) -> Result<(), Error> {
        let kept = KeptBoard { bound: self.bound(), board: board.clone() };
        self.wrote_past(false, |conn| {
            let failed = |e: rusqlite::Error| Error::new(Kind::Unavailable, "project_db", e.to_string());
            let tx = conn.unchecked_transaction().map_err(failed)?;
            for job in &board.jobs {
                if job.id.is_empty()
                    || matches!(
                        job.state,
                        api::calcifer::project::JobState::Waiting | api::calcifer::project::JobState::Running
                    )
                {
                    continue;
                }
                let k = format!("render-job:{}", job.id);
                if db::meta(&tx, &k).is_some() {
                    db::set_meta(&tx, &self.db(), &k, Some(&serde_json::to_string(job).expect("board job serializes")))?;
                }
            }
            db::set_meta(&tx, &self.db(), BOARD, Some(&serde_json::to_string(&kept).expect("a board serializes")))?;
            tx.commit().map_err(failed)
        })
    }

    /// Persist a terminal job's outcome immediately when tracked by an explicit render action (`render-job:<id>`).
    pub(crate) fn keep_action_job(&self, job: &api::calcifer::project::Job) -> Result<(), Error> {
        if job.id.is_empty()
            || matches!(
                job.state,
                api::calcifer::project::JobState::Waiting | api::calcifer::project::JobState::Running
            )
        {
            return Ok(());
        }
        let k = format!("render-job:{}", job.id);
        let tracked = self.reading_db(|conn| db::meta(conn, &k).is_some())?;
        if !tracked {
            return Ok(());
        }
        let json = serde_json::to_string(job).expect("board job serializes");
        if let Some(act) = acting(self.id()) {
            act.extra.borrow_mut().meta.push((k, Some(json)));
            return Ok(());
        }
        self.write_past(|conn| {
            if db::meta(conn, &k).is_some() {
                db::set_meta(conn, &self.db(), &k, Some(&json))?;
            }
            Ok(())
        })
    }

    /// What becomes of job `id` is kept from here (`keep_action_job`), past its render's board.
    pub(super) fn track_job(&self, id: &str) -> Result<(), Error> {
        self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.push((format!("render-job:{id}"), Some(String::new())));
            Ok(())
        })
    }

    /// What became of job `id` has been read, and is kept no more.
    pub(super) fn untrack_job(&self, id: &str) -> Result<(), Error> {
        self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.push((format!("render-job:{id}"), None));
            Ok(())
        })
    }

    /// The machines its runs go to (cl-873), each by name; none: any machine. A local setting, as its route code is: not the
    /// project's document, so no history step or export carries it.
    pub(crate) fn machines(&self) -> Result<Vec<String>, Error> {
        let unread = |why: String| {
            Error::new(Kind::Unavailable, "project_machines", format!("Cozy can't read which machines this project chose, so its runs go to none: {why}."))
                .remedy("Choose its machines again, or name one for this run.")
                .next("cozy machine use <machine>")
        };
        match self.reading_db(|conn| db::try_meta(conn, MACHINES))?.map_err(|e| unread(e.to_string()))? {
            Some(kept) => serde_json::from_str(&kept).map_err(|e| unread(e.to_string())),
            None => Ok(vec![]),
        }
    }

    /// The machines its runs go to, in one transaction (or the act it's in).
    pub(crate) fn set_machines(&self, machines: &[String]) -> Result<(), Error> {
        let kept = (!machines.is_empty()).then(|| serde_json::to_string(machines).expect("names serialize"));
        self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.extend([(MACHINES.to_owned(), kept), (MACHINES_ENDED.to_owned(), None)]);
            Ok(())
        })
    }

    /// `copies`: whether what was deleted for good still has some.
    pub(super) fn copies(&self) -> Result<Copies, Error> {
        let kept = self.reading_db(|conn| db::try_meta(conn, COPIES))?.map_err(|why| Error::new(Kind::Unavailable, "project_db", why.to_string()))?;
        Ok(match kept.as_deref() {
            None => Copies::NeverLooked,
            Some(COPIES_GONE) => Copies::Gone,
            Some(since) => Copies::Owed { since_ms: since.parse().unwrap_or(i64::MAX) },
        })
    }

    /// In the act that takes a file out of `files/`: its copies are to follow, by the next Cozy if this one stops.
    pub(super) fn owe_copies(&self) -> Result<(), Error> {
        self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.push((COPIES.to_owned(), Some(super::now_ms().to_string())));
            Ok(())
        })
    }

    pub(super) fn copies_gone(&self) -> Result<(), Error> {
        self.write_past(|conn| db::set_meta(conn, &self.db(), COPIES, Some(COPIES_GONE)))
    }

    /// As a Cozy left it that knew nothing of the copies.
    #[cfg(test)]
    pub(super) fn copies_unknown(&self) { self.write_past(|conn| db::set_meta(conn, &self.db(), COPIES, None)).unwrap(); }

    /// Its last machines, `named`, have ended: it has none chosen, which its next run says ([`Self::machines_ended`]).
    pub(crate) fn end_machines(&self, named: &[String]) -> Result<(), Error> {
        self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.extend([(MACHINES.to_owned(), None), (MACHINES_ENDED.to_owned(), Some(named.join(", ")))]);
            Ok(())
        })
    }

    /// What its next run says of its machines, if its last ones ended since it chose them.
    pub(crate) fn machines_ended(&self) -> Option<String> {
        let named = self.reading_db(|conn| db::meta(conn, MACHINES_ENDED)).ok().flatten()?;
        Some(format!("None of the machines chosen for this project is there any more ({named}), so its runs go to any of yours now."))
    }

    /// A run said it, if there was anything to say.
    pub(crate) fn machines_ended_said(&self) {
        if self.machines_ended().is_none() {
            return;
        }
        let said = self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.push((MACHINES_ENDED.to_owned(), None));
            Ok(())
        });
        if let Err(e) = said {
            tracing::warn!(code = %e.code, "a project's next run says again that its machines ended");
        }
    }

    /// How the page looks with it open (cl-1097); none: as everywhere. A local setting, as its machines are.
    pub(crate) fn appearance(&self) -> Option<api::calcifer::Appearance> {
        let kept = self.reading_db(|conn| db::meta(conn, APPEARANCE)).ok().flatten();
        kept.and_then(|kept| serde_json::from_str(&kept).ok())
    }

    pub(crate) fn set_appearance(&self, appearance: Option<&api::calcifer::Appearance>) -> Result<(), Error> {
        let kept = appearance.map(|appearance| serde_json::to_string(appearance).expect("an appearance serializes"));
        self.act(|| {
            acting(self.id()).expect("in its act").extra.borrow_mut().meta.push((APPEARANCE.to_owned(), kept));
            Ok(())
        })
    }

    /// Whether another program holds project.db's write lock, asked this moment with no wait. None while a write of Calcifer's has the
    /// turn, which finds out.
    pub(crate) fn held_elsewhere(&self) -> Option<bool> {
        let mut turn = self.shared.writing.try_lock()?;
        self.writer(&mut turn).ok().map(|conn| db::locked_elsewhere(conn))
    }

    /// Whether `dir` is a project: it holds a `project.db`.
    pub(crate) fn is_project(dir: &Path) -> bool {
        dir.join(db::DB).is_file()
    }

    pub(crate) fn not_a_project(dir: &Path) -> Error {
        Error::new(Kind::NotFound, "project_not_found", format!("{} has no {}, so it isn't a project.", dir.display(), db::DB)).next("cozy new <directory>")
    }

    fn id(&self) -> usize {
        Arc::as_ptr(&self.shared) as usize
    }

    /// Its history, as `read` first reads it, for as long as anything holds the project.
    pub(super) fn book(&self, read: impl FnOnce() -> super::history::Book) -> Arc<super::history::Book> {
        self.shared.book.lock().expect("history cache").get_or_insert_with(|| Arc::new(read())).clone()
    }

    pub(crate) fn db(&self) -> PathBuf {
        self.dir.join(db::DB)
    }

    /// What's held of `project.db`, read now if it wasn't or another connection wrote it, `files/` filled in again if it moved. It
    /// waits on no writer and no disk: a commit holds this only to swap in what it wrote (cl-837, cl-1906).
    fn held(&self) -> Result<UsedGuard<'_, Option<Held>>, Error> {
        self.held_from(None)
    }

    /// `held`, read from its `document` if it was from rows that another build wrote.
    fn held_from(&self, document: Option<&Arc<super::crdt::Document>>) -> Result<UsedGuard<'_, Option<Held>>, Error> {
        if !self.db().is_file() { return Err(Self::not_a_project(&self.dir)); }
        let mut held = self.shared.held.lock();
        let mut reading = self.shared.reading.lock();
        let conn = match &mut *reading {
            Some(conn) => conn,
            none => {
                let conn = db::open(&self.db())?;
                platform::durable::sealed::watched_by(&conn, &self.shared.durable).map_err(|error| db::sql(&self.db(), error))?;
                none.insert(conn)
            }
        };
        if held.as_ref().is_none_or(|held| !held.committing && (document.is_some() && held.stored.borrowed || db::data_version(conn) != held.seen)) {
            let (seen, mut stored) = db::read(conn, &self.db(), document)?;
            // At the heads it was at, its document is the one already decoded: only its log was folded in, or a row beside it written.
            if stored.crdt.is_none() {
                stored.crdt = held.as_ref().and_then(|held| held.stored.crdt.clone()).filter(|doc| same_heads(&doc.heads(), &stored.heads));
            }
            let files = super::stamp(&self.dir.join(FILES));
            self.fill(Arc::make_mut(&mut stored.lock), &stored.measured);
            let loads = held.as_ref().map_or(0, |held| held.loads + 1);
            stored.seq = self.onward(stored.seq);
            *held = Some(Held { seen, loads, stored, files, shown: 0, committing: false });
        }
        drop(reading);
        let now = super::stamp(&self.dir.join(FILES));
        if let Some(held) = held.as_mut().filter(|held| held.files != now) {
            let measured = held.stored.measured.clone();
            self.fill(Arc::make_mut(&mut held.stored.lock), &measured);
            held.files = now;
        }
        Ok(held)
    }

    /// Native CRDT conflicts are kept visible even though an ordinary value read chooses one: as the last commit found them.
    pub(crate) fn crdt_conflicts(&self) -> Result<Vec<String>, Error> {
        Ok(self.held()?.as_ref().map(|held| (*held.stored.conflicts).clone()).unwrap_or_default())
    }

    /// Revision `seq` as it's said of this project, and the highest said since Calcifer began: one put back from a copy, or written anew as it's
    /// encrypted, goes on above that, or a page would take what it says for older than what it shows (cl-1704).
    fn onward(&self, seq: u64) -> u64 {
        static SAID: LazyLock<Mutex<HashMap<PathBuf, u64>>> = LazyLock::new(Mutex::default);
        let mut said = SAID.lock().expect("revisions lock");
        let highest = said.entry(self.shared.key.0.clone()).or_default();
        *highest = if seq < *highest { *highest + 1 } else { seq };
        *highest
    }

    /// The revision: one more with each commit.
    pub(crate) fn seq(&self) -> u64 {
        match self.held() {
            Ok(held) => held.as_ref().map_or(0, |held| held.stored.seq),
            Err(error) => {
                warn!(code = %error.code, "couldn't read project revision seq");
                0
            }
        }
    }

    /// What moves with each commit, this Calcifer's or another connection's that it read again, and with each act that changed what a
    /// read shows and committed nothing.
    pub(crate) fn stamp(&self) -> String {
        match self.held() {
            Ok(held) => held.as_ref().map(|held| format!("{}.{}.{}", held.stored.seq, held.loads, held.shown)).unwrap_or_default(),
            Err(error) => {
                warn!(code = %error.code, "couldn't read project revision stamp");
                String::new()
            }
        }
    }

    /// `change` as one transaction: every write it makes to this project, its history entry and its request's key commit together, or
    /// nothing does. Inside another act of this project, it is part of that one.
    pub(crate) fn act<R>(&self, change: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        self.acted(change, true, false)
    }

    /// `act` that changes only what's beside the document, as the walk: it never reads that, which takes seconds in a large project.
    pub(super) fn act_beside<R>(&self, change: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        self.acted(change, true, true)
    }

    /// `act`, or `act_beside`, waiting for the disk only if `synced`.
    fn acted<R>(&self, change: impl FnOnce() -> Result<R, Error>, synced: bool, beside: bool) -> Result<R, Error> {
        let id = self.id();
        if acting(id).is_some() {
            return change();
        }
        // Only this is compiled anew for each `change`: there are hundreds, and all else an act does is the same for each.
        let (mut change, mut answer) = (Some(change), None);
        self.act_outer(id, &mut || Ok(answer = Some(change.take().expect("called once")()?)), synced, beside)?;
        Ok(answer.expect("an act that didn't fail has its answer"))
    }

    fn act_outer(&self, id: usize, change: &mut dyn FnMut() -> Result<(), Error>, synced: bool, beside: bool) -> Result<(), Error> {
        crate::store::blocking(|| self.act_in_turn(id, change, synced, beside))
    }

    fn act_in_turn(&self, id: usize, change: &mut dyn FnMut() -> Result<(), Error>, synced: bool, beside: bool) -> Result<(), Error> {
        let (asked, mut turn, (base, files, seen)) = loop {
            // What it writes begins from what this build reads in the document, read before its turn: nobody waits for that behind it.
            if !beside && self.held()?.as_ref().expect("held").stored.borrowed { self.loaded()?; }
            let (asked, turn) = (Instant::now(), self.writer_turn()?);
            let held = self.held()?;
            let now = held.as_ref().expect("held");
            if beside || !now.stored.borrowed { break (asked, turn, (now.stored.clone(), now.files.clone(), now.seen)); }
        };
        let (began, wait_ms) = (Instant::now(), ms(asked));
        let act = Rc::new(Acting {
            id,
            base,
            document: RefCell::default(),
            written: RefCell::default(),
            canvas: RefCell::default(),
            lock: RefCell::default(),
            walk: RefCell::default(),
            measured: RefCell::default(),
            extra: RefCell::default(),
            made: RefCell::default(),
            after: RefCell::default(),
            history: RefCell::default(),
            joined: RefCell::default(),
        });
        let done = {
            let _in = In::enter(act.clone());
            change()
        };
        // What it said it answers, taken whether it commits or not: a failed act's words go with it.
        let said = super::keyed::answer_now();
        done?;
        let mut act = Rc::try_unwrap(act).unwrap_or_else(|_| panic!("an act outlives its turn"));
        let mut after = act.base.clone();
        let changed = [act.written.borrow().is_some(), act.canvas.borrow().is_some(), act.lock.borrow().is_some(), act.walk.borrow().is_some(), act.measured.borrow().is_some()];
        if let Some(written) = act.written.into_inner() {
            after.written = Arc::new(written);
        }
        if let Some(mut canvas) = act.canvas.into_inner() {
            let seq = act.base.seq + 1;
            canvas.iter_mut().filter(|(key, row)| act.base.canvas.get(*key) != Some(row)).for_each(|(_, row)| row.seq = seq);
            after.canvas = Arc::new(canvas);
        }
        if let Some(lock) = act.lock.into_inner() {
            after.lock = Arc::new(lock);
        }
        if let Some(walk) = act.walk.into_inner() {
            after.walk = Arc::new(walk);
        }
        if let Some(measured) = act.measured.into_inner() {
            after.measured = Arc::new(measured);
        }
        let mut extra = act.extra.into_inner();
        let joined = act.joined.into_inner();
        let entry = super::history::composed(self, act.made.into_inner(), &after.written, &mut extra);
        if let Some(key) = super::keyed::claimed() {
            extra.key = Some(key);
        }
        extra.answer = said;
        extra.packages = self.shared.packages.get().cloned();
        if !changed.contains(&true) && joined.is_empty() && extra.ops.is_empty() && extra.ops_gone.is_empty() && extra.director_turns.is_empty() && extra.director_turns_gone.is_empty() && extra.director_turn_ids_gone.is_empty() && extra.asked.is_empty() && !extra.asked_cleared && extra.meta.is_empty() && extra.key.is_none() && extra.answer.is_none() {
            return Ok(());
        }
        if act.base.borrowed && db::documented(&act.base, &mut after, &extra) {
            return Err(Error::internal("project_beside", "Cozy made a mistake of its own, so this change isn't saved."));
        }
        // A document decoded in it, or by its history since, at the heads it began from: the commit needn't decode it again.
        if act.base.crdt.is_none() {
            act.base.crdt = act.document.take().or_else(|| self.decoded(&act.base.heads));
        }
        // SQLite's wait on another program's write lock holds the turn alone: every read goes on meanwhile (cl-837).
        let conn = self.writer(&mut turn)?;
        let mut current = false;
        // Readers keep the old view until it's published: through the preparation, an outside writer's BEGIN and the COMMIT, which waits for the disk.
        let committing = |now: bool| if let Some(held) = self.shared.held.lock().as_mut() { held.committing = now };
        let seq = db::commit(conn, &self.db(), &act.base, &mut after, &extra, joined, || current = self.version() == seen, || committing(true)).map_err(|error| {
            committing(false);
            self.said_of_disk(error)
        })?;
        let commit = seq.map(|_| self.shared.durable.committed()).filter(|_| synced);
        let (seq, shown) = {
            let mut held = self.shared.held.lock();
            let held = held.as_mut().expect("held");
            held.committing = false;
            after.seq = seq.unwrap_or(act.base.seq);
            let shown = seq.is_none() && changed[2] && after.lock.files != act.base.lock.files;
            held.shown += u64::from(shown);
            match act.base.borrowed && !held.stored.borrowed && same_heads(&held.stored.heads, &after.heads) {
                // Read from the document since this act beside it began: that stays, with what this one changed.
                true => (held.stored.walk, held.stored.measured, held.stored.seq) = (after.walk, after.measured, after.seq),
                false => held.stored = after,
            }
            held.files = files;
            self.onward(held.stored.seq);
            // What it began from was all there was, and nothing read again since: this commit is the only change. Else the next read
            // reads it all, with what another connection committed.
            if current && held.seen == seen {
                held.seen = self.version();
            }
            (seq, shown)
        };
        self.checkpoint_beside();
        // Update the in-memory history cache while `writing` is still held so concurrent acts
        // never reorder `book.entries`, then release `writing` before group-commit `fdatasync`.
        super::history::committed(self, entry);
        act.history.into_inner().into_iter().for_each(|change| change(self));
        let saved = match commit {
            Some(commit) => self.flush_turn(turn, commit),
            None => {
                drop(turn);
                Ok(())
            }
        };
        // It's committed and everyone sees it, on the disk or not.
        let now = seq.unwrap_or(act.base.seq);
        super::keyed::committed(now);
        for told in act.after.into_inner() {
            told(now);
        }
        if (seq.is_some() || shown) && changed.contains(&true) {
            crate::events::project_changed(&self.dir);
        }
        let held_ms = ms(began);
        if wait_ms + held_ms >= SLOW_MS {
            info!(phase = "project_write", seq = seq.unwrap_or_default(), wait_ms, held_ms);
        }
        saved.map_err(|why| disk_failed(&why))
    }

    part!(reading_written, writing_written, written, Written, false);
    part!(reading_canvas, writing_canvas, canvas, BTreeMap<String, CardRow>, false);
    part!(reading_bare_lock, writing_bare_lock, lock, Lock, false);
    part!(reading_walk, writing_walk, walk, WalkFile, true);
    part!(reading_measured, writing_measured, measured, BTreeMap<String, Measured>, true);

    /// What a write of this act says in its history, kept for the act's end.
    pub(super) fn made(&self, made: impl FnOnce() -> Made) {
        if let Some(act) = acting(self.id()) {
            act.made.borrow_mut().push(made());
        }
    }

    /// `write` to the project's run journal in the act this thread is in, which holds its writer: it commits with the act, or not at
    /// all, and `then` runs once it committed. False: no act of this project is going here.
    pub(crate) fn join_act(&self, write: db::Joined, then: impl FnOnce(u64) + 'static) -> bool {
        let Some(act) = acting(self.id()) else { return false };
        act.joined.borrow_mut().push(write);
        act.after.borrow_mut().push(Box::new(then));
        true
    }

    /// Done once the act this is in commits, given the revision it made: what a stream is told.
    pub(super) fn then(&self, told: impl FnOnce(u64) + 'static) {
        match acting(self.id()) {
            Some(act) => act.after.borrow_mut().push(Box::new(told)),
            None => told(self.seq()),
        }
    }

    /// Done once the act this is in commits and before the next one has its turn: that one copies the history that's held, and puts its copy back.
    pub(super) fn in_history(&self, change: impl FnOnce(&Folder) + 'static) {
        match acting(self.id()) {
            Some(act) => act.history.borrow_mut().push(Box::new(change)),
            None => change(self),
        }
    }

    /// History rows this act writes, and those it deletes.
    pub(super) fn write_ops(&self, ops: Vec<db::OpRow>, gone: Vec<(String, u64)>) -> Result<(), Error> {
        self.act(|| {
            let act = acting(self.id()).expect("in its act");
            let mut extra = act.extra.borrow_mut();
            extra.ops.extend(ops);
            extra.ops_gone.extend(gone);
            Ok(())
        })
    }

    /// Director chat turns this act upserts, and any `box_id` threads cleared (`cl-1846`).
    pub(super) fn write_director_turns(
        &self,
        turns: Vec<db::DirectorTurnRow>,
        gone_boxes: Vec<String>,
    ) -> Result<(), Error> {
        self.act(|| {
            let act = acting(self.id()).expect("in its act");
            let mut extra = act.extra.borrow_mut();
            extra.director_turns.extend(turns);
            extra.director_turns_gone.extend(gone_boxes);
            Ok(())
        })
    }

    /// Read all persisted Director Chat turns for `box_id`, ordered oldest-first.
    pub(super) fn director_turns(&self, box_id: &str) -> Result<Vec<db::DirectorTurnRow>, Error> {
        let db_path = self.db();
        self.reading_db(|conn| db::read_director_turns(conn, &db_path, box_id))?
    }

    /// The boxes with a Director Chat.
    pub(super) fn director_boxes(&self) -> Result<BTreeSet<String>, Error> {
        let db_path = self.db();
        self.reading_db(|conn| db::director_boxes(conn, &db_path))?
    }

    /// Read persisted Autonomous Director Loop state JSON for `box_id` (`cl-1848`).
    pub(super) fn director_loop(&self, box_id: &str) -> Result<Option<String>, Error> {
        let db_path = self.db();
        self.reading_db(|conn| db::read_director_loop(conn, &db_path, box_id))?
    }

    /// Persist Autonomous Director Loop state JSON for `box_id` durably in `project.db` (`cl-1848`).
    pub(super) fn save_director_loop(&self, box_id: &str, record: &str) -> Result<(), Error> {
        let db_path = self.db();
        self.write_past(|conn| db::write_director_loop(conn, &db_path, box_id, record))
    }

    /// Delete persisted Autonomous Director Loop state for `box_id` (`cl-1848`).
    pub(super) fn delete_director_loop(&self, box_id: &str) -> Result<(), Error> {
        let db_path = self.db();
        self.write_past(|conn| db::delete_director_loop(conn, &db_path, box_id))
    }

    /// The connection that writes, opened at the first write, once the project's first open has made `project.db`.
    /// The writer's turn: its project's gate read first, waited for in order (none for the transition's own writes), then the writer.
    fn writer_turn(&self) -> Result<WriterTurn<'_>, Error> {
        let root = self.shared.key.0.clone();
        let read = super::vault::read_for_writer(&root)?;
        Ok(WriterTurn::began(self.shared.writing.lock(), root, read))
    }

    /// `write`, which commits to the project on a connection of its own, in the writer's turn: each act stands wholly before it, or on what it left.
    pub(super) fn beside<R>(&self, write: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        let _turn = self.writer_turn()?;
        write()
    }

    fn writer<'t>(&self, turn: &'t mut Option<rusqlite::Connection>) -> Result<&'t mut rusqlite::Connection, Error> {
        if turn.is_none() {
            drop(self.held()?);
            let mut conn = db::open(&self.db())?;
            let logged = self.shared.logged.clone();
            conn.wal_hook(Some(move |_: &mut rusqlite::hooks::Wal, pages| { logged.store(pages, std::sync::atomic::Ordering::Relaxed); Ok(()) }))
                .map_err(|e| Error::new(Kind::Unavailable, "project_db", format!("Cozy couldn't configure {}: {e}.", self.db().display())))?;
            let mode: String = conn.pragma_query_value(None, "journal_mode", |r| r.get(0)).unwrap_or_default();
            let wal = mode.eq_ignore_ascii_case("wal");
            self.shared.durable.set_wal(wal);
            if wal {
                // In WAL mode commits append to the WAL without inline fdatasync; durable writes
                // flush via `self.shared.durable.wait(commit)` outside `writing` and `held`.
                platform::durable::sealed::flushed_by(&conn, &self.shared.durable)
                    .map_err(|e| Error::new(Kind::Unavailable, "project_db", format!("Cozy couldn't configure {}: {e}.", self.db().display())))?;
            }
            *turn = Some(conn);
        }
        Ok(turn.as_mut().expect("opened"))
    }

    /// Flushes `commit` durably outside `self.shared.writing` while keeping `turn`'s vault read
    /// lease and an active `flushing` count until `fdatasync` completes.
    fn flush_turn(&self, mut turn: WriterTurn<'_>, commit: u64) -> std::io::Result<()> {
        let _flushing = FlushGuard::begin(&self.shared);
        turn.release_writer();
        let flushed = crate::store::blocking(|| self.shared.durable.wait(commit));
        self.tell_refusal();
        flushed
    }

    /// Returns once all that was committed here is on the disk: an answer given again says that what it answers is saved. So may one that an
    /// earlier Calcifer gave, whose log the disk refuses since the project was opened.
    pub(super) fn settled(&self) -> Result<(), Error> {
        crate::store::blocking(|| {
            drop(self.held()?);
            let Some(commit) = self.shared.durable.owes() else { return self.refusal().map_or(Ok(()), Err) };
            let mut turn = self.writer_turn()?;
            self.writer(&mut turn)?;
            self.flush_turn(turn, commit).map_err(|why| disk_failed(&why))
        })
    }

    /// What a person reads while the disk refuses what this project saves.
    pub(super) fn refusal(&self) -> Option<Error> {
        self.shared.durable.refused().map(|why| disk_failed(&why))
    }

    /// Tells whoever has the project open once `refusal` begins or ends.
    fn tell_refusal(&self) {
        let refused = self.shared.durable.refused().is_some();
        if self.shared.refused.swap(refused, Ordering::AcqRel) != refused {
            crate::events::project_settled(&self.dir);
        }
    }

    /// A save of this project whose COMMIT waits for the disk until what this answers is dropped.
    #[cfg(test)]
    pub(crate) fn stuck(&self) -> Stuck {
        const SAVE: &str = "stuck save";
        self.journal_write_ephemeral(|_| Ok(())).unwrap(); // opens the connection that writes
        let ((began, begun), (go, wait)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
        let waits = move || {
            if std::thread::current().name() == Some(SAVE) {
                began.send(()).unwrap();
                let _ = wait.recv();
            }
            false
        };
        self.shared.writing.lock().as_mut().expect("opened").commit_hook(Some(waits)).unwrap();
        let folder = Folder::at(&self.dir);
        let save = move || folder.edit(|written| { written.head.push(("stuck".into(), serde_json::json!(true))); Ok(()) }).unwrap();
        let save = std::thread::Builder::new().name(SAVE.into()).spawn(save).unwrap();
        begun.recv_timeout(std::time::Duration::from_secs(60)).expect("the save's COMMIT");
        Stuck { go: Some(go), save: Some(save) }
    }

    /// `error` of a write: SQLite only says that it failed, not that the disk refused what came before it.
    fn said_of_disk(&self, error: Error) -> Error {
        self.tell_refusal();
        self.refusal().filter(|_| matches!(error.code.as_str(), "project_db" | DISK_FAILED)).unwrap_or(error)
    }

    /// `error` of the project's journal, as its person reads it.
    pub(super) fn said_of_journal(&self, error: crate::Error) -> Error {
        match error {
            crate::Error::Store(crate::store::StoreError::Sqlite(error)) => self.said_of_disk(db::sql(&self.db(), error)),
            crate::Error::Store(crate::store::StoreError::Flush(why)) => disk_failed(&why),
            error => crate::api::Refusal::from(error).0,
        }
    }

    #[cfg(test)]
    pub(crate) fn durable(&self) -> &platform::durable::Durable {
        &self.shared.durable
    }

    /// `data_version` of the connection that reads: any other connection's commit moves it, the one that writes too.
    fn version(&self) -> i64 {
        self.shared.reading.lock().as_ref().map_or(0, db::data_version)
    }

    /// `read` of what `held` doesn't keep, on the connection that only reads: past every writer.
    fn reading_db<R>(&self, read: impl FnOnce(&rusqlite::Connection) -> R) -> Result<R, Error> {
        drop(self.held()?);
        let reading = self.shared.reading.lock();
        Ok(read(reading.as_ref().expect("opened")))
    }

    /// `write` in the writing turn, of what `held` doesn't keep: no part of the project moves, so what it holds stays current but for
    /// another connection's commit.
    fn write_past<R>(&self, write: impl FnOnce(&rusqlite::Connection) -> Result<R, Error>) -> Result<R, Error> {
        self.wrote_past(true, write)
    }

    /// `write_past`, waiting for the disk only if `synced`.
    fn wrote_past<R>(&self, synced: bool, write: impl FnOnce(&rusqlite::Connection) -> Result<R, Error>) -> Result<R, Error> {
        crate::store::blocking(|| {
            let mut turn = self.writer_turn()?;
            let conn = self.writer(&mut turn)?;
            let seen = self.held()?.as_ref().map(|held| held.seen);
            let done = write(conn);
            let mut held = self.shared.held.lock();
            if let Some(held) = held.as_mut().filter(|held| Some(held.seen) == seen) {
                held.seen = self.version();
            }
            drop(held);
            let value = done.map_err(|error| self.said_of_disk(error))?;
            let commit = self.shared.durable.committed();
            if synced {
                self.flush_turn(turn, commit).map_err(|why| disk_failed(&why))?;
            }
            Ok(value)
        })
    }

    /// Whether run `id` is a take's: sent by the project's walk, under its key (`walker::owed_key`). Not one when its journal can't say.
    pub(crate) fn take_run(&self, id: &api::ids::RunId) -> bool {
        use rusqlite::OptionalExtension as _;
        let key: crate::store::Result<Option<String>> =
            self.journal_read(|conn| Ok(conn.query_row("SELECT idempotency_key FROM runs WHERE id = ?1", [id.as_str()], |row| row.get(0)).optional()?));
        key.ok().flatten().is_some_and(|key| super::walker::is_owed_key(&key))
    }

    /// Every history row, oldest first.
    pub(super) fn ops(&self) -> Result<Vec<db::OpRow>, Error> {
        self.loaded()?.ops()
    }

    /// Whether [`Self::ops`] leaves one out that only a newer Cozy can read.
    pub(super) fn ops_unread(&self) -> Result<bool, Error> {
        Ok(self.loaded()?.ops_unread())
    }

    /// Its document as what's held stands, decoded now if nothing has since it was read: its rows serve every read, so only a write, a
    /// merge or history waits on this. A reader waits for none of the decoding, only while a project read from another build's rows is made of it.
    fn loaded(&self) -> Result<Arc<super::crdt::Document>, Error> {
        for _ in 0..3 {
            let (heads, doc) = {
                let held = self.held()?;
                let stored = &held.as_ref().expect("held").stored;
                if let Some(doc) = stored.crdt.as_ref().filter(|_| !stored.borrowed) {
                    return Ok(doc.clone());
                }
                (stored.heads.clone(), stored.crdt.clone())
            };
            let doc = match doc {
                Some(doc) => doc,
                None => Arc::new(db::document_in(&self.db())?),
            };
            if !same_heads(&doc.heads(), &heads) {
                continue;
            }
            let mut held = self.held_from(Some(&doc))?;
            let held = held.as_mut().expect("held");
            if same_heads(&held.stored.heads, &heads) {
                if held.stored.crdt.is_none() {
                    held.stored.crdt = Some(doc.clone());
                }
                return Ok(doc);
            }
        }
        Err(Error::new(Kind::Conflict, "project_changed", "The project kept changing while Cozy was reading it. Reload it and try again."))
    }

    /// The document an act began from, decoded once in it if what's held hadn't been: at its heads.
    fn act_document(&self, act: &Acting) -> Result<Arc<super::crdt::Document>, Error> {
        if let Some(doc) = act.base.crdt.clone().or_else(|| act.document.borrow().clone()).or_else(|| self.decoded(&act.base.heads)) {
            return Ok(doc);
        }
        let doc = Arc::new(db::document_in(&self.db())?);
        if !same_heads(&doc.heads(), &act.base.heads) {
            return Err(Error::new(Kind::Conflict, "project_changed", "The project changed while this edit was being made. Reload it and try again."));
        }
        *act.document.borrow_mut() = Some(doc.clone());
        Ok(doc)
    }

    /// Where the rows a read takes differ from the document they were written with (`db::integrity`): read past what's held.
    pub(crate) fn integrity(&self) -> Result<Vec<String>, Error> {
        db::integrity(&db::connect(&self.db(), true)?, &self.db())
    }

    /// What's held of the document at `heads`, if something here decoded it.
    fn decoded(&self, heads: &[String]) -> Option<Arc<super::crdt::Document>> {
        let held = self.shared.held.lock();
        held.as_ref()?.stored.crdt.clone().filter(|doc| same_heads(&doc.heads(), heads))
    }

    /// What the request under `key` asked and answered here, if it was kept.
    pub(super) fn keyed(&self, key: &str) -> Result<Option<db::Keyed>, Error> {
        self.reading_db(|conn| db::keyed(conn, key))?.map_err(|e| Error::new(Kind::Unavailable, "project_db", e.to_string()))
    }

    /// Reconcile a render action's job rows with persisted terminal records and durable lock versions across all asset names.
    pub(super) fn resolve_action_jobs(&self, jobs: &mut [api::calcifer::project::Job]) -> Result<(), Error> {
        self.reading_db(|conn| {
            for job in jobs.iter_mut() {
                let Some(value) = db::meta(conn, &format!("render-job:{}", job.id)).filter(|s| !s.is_empty()) else { continue };
                let saved: api::calcifer::project::Job = serde_json::from_str(&value)
                    .map_err(|e| Error::new(Kind::Unavailable, "render_outcome_invalid", super::unparsed(&e)))?;
                if saved.id == job.id {
                    *job = saved;
                }
            }
            Ok::<(), Error>(())
        })??;
        let lock = self.lock()?;
        for job in jobs.iter_mut() {
            if job.id.is_empty() {
                continue;
            }
            let mut matched = None;
            for asset in lock.assets.values() {
                if let Some(version) = asset.versions.iter().find(|v| v.id == job.id) {
                    matched = Some((asset, version, false));
                    break;
                }
                if let Some(version) = asset.discarded.iter().find(|v| v.id == job.id) {
                    matched = Some((asset, version, true));
                    break;
                }
            }
            if let Some((asset, version, discarded)) = matched {
                if !asset.name.is_empty() {
                    job.asset.clone_from(&asset.name);
                }
                if matches!(
                    job.state,
                    api::calcifer::project::JobState::Waiting | api::calcifer::project::JobState::Running
                ) {
                    job.number = Some(version.number);
                    job.run = version.run.or(job.run);
                    job.took_ms = (version.execution_ms > 0).then_some(version.execution_ms).or(job.took_ms);
                    job.why = None;
                    if let Some(err) = &version.failure {
                        job.state = api::calcifer::project::JobState::Failed;
                        job.path = None;
                        job.error = Some(err.clone());
                    } else {
                        job.state = api::calcifer::project::JobState::Done;
                        job.path = if discarded {
                            None
                        } else {
                            version.main().and_then(|sha| lock.files.get(sha)).map(|f| f.path.clone()).filter(|p| !p.is_empty())
                        };
                    }
                }
            } else if let Some((_, pending)) = lock.pending.iter().find(|(k, p)| p.job_of(k) == job.id.as_str()) {
                if !pending.asset.is_empty() {
                    job.asset.clone_from(&pending.asset);
                }
                if pending.run > 0 {
                    job.run = Some(pending.run);
                }
            }
        }
        Ok(())
    }

    /// The last lock whose end of the project's work it took down only later (`end_locked`).
    pub(super) fn last_unsaved_lock(&self) -> Result<Option<String>, Error> {
        self.reading_db(|conn| db::try_meta(conn, UNSAVED_LOCK))?.map_err(|error| db::sql(&self.db(), error))
    }

    pub(super) fn keep_unsaved_lock(&self, lock: &str) -> Result<(), Error> {
        self.write_past(|conn| db::set_meta(conn, &self.db(), UNSAVED_LOCK, Some(lock)))
    }

    /// The answer the request under `key` gave, kept on its row.
    pub(super) fn keep_answer(&self, key: &str, digest: &str, status: u16, content_type: &str, body: &[u8]) -> Result<(), Error> {
        self.write_past(|conn| db::keep_answer(conn, key, digest, status, content_type, body).map_err(|e| Error::new(Kind::Unavailable, "project_db", e.to_string())))
    }

    pub(crate) fn journal_read<T>(&self, read: impl FnOnce(&rusqlite::Connection) -> crate::store::Result<T>) -> crate::store::Result<T> {
        crate::store::blocking(|| {
            let protected = |error: Error| crate::store::StoreError::Protected(error.code.to_string());
            if !self.db().is_file() { return Err(protected(Self::not_a_project(&self.dir))); }
            let mut reader = JournalReader::take(&self.shared);
            let conn = match reader.conn.take() {
                Some(conn) => conn,
                // A journal reader is a file open of a current project.db, never a wait on the document's load (a start's purge loads
                // every project's: a run list waited on it, 1.1 s on Paul's laptop, cl-1010). One not yet current is opened as its
                // reader opens it, migrating it, first.
                None => match db::reader(&self.db()) {
                    Ok(conn) => conn,
                    Err(_) => {
                        drop(self.held().map_err(protected)?);
                        db::reader(&self.db()).map_err(protected)?
                    }
                },
            };
            read(reader.conn.insert(conn))
        })
    }

    /// Whether this thread is inside one of this project's acts: its writer is this thread's until the act commits.
    pub(crate) fn acting_here(&self) -> bool {
        acting(self.id()).is_some()
    }

    /// `journal_write` of what `held` keeps too (a run's numbers in its versions and walk, cl-1075): `held` isn't told it saw the
    /// commit, so the next read reads it again, as another connection's.
    pub(crate) fn journal_write_held<T>(&self, write: impl FnOnce(&rusqlite::Transaction<'_>) -> crate::store::Result<T>) -> crate::store::Result<T> {
        crate::store::blocking(|| {
            if self.acting_here() { return Err(crate::store::StoreError::Locked("project_acting".into())); }
            let mut turn = self.writer_turn().map_err(journal_refusal)?;
            let conn = self.writer(&mut turn).map_err(|error| crate::store::StoreError::Protected(error.code.to_string()))?;
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let value = write(&tx)?;
            tx.commit()?;
            let commit = self.shared.durable.committed();
            self.flush_turn(turn, commit).map_err(crate::store::StoreError::Flush)?;
            Ok(value)
        })
    }

    pub(crate) fn journal_write<T>(&self, write: impl FnOnce(&rusqlite::Transaction<'_>) -> crate::store::Result<T>) -> crate::store::Result<T> {
        self.journal_write_with_sync(write, true)
    }

    /// Commits a non-critical UI metadata transaction to `project.db`'s SQLite WAL without
    /// waiting for an `fdatasync` flush (`Durable::wait`) or triggering synchronous WAL
    /// checkpointing. The commit is still ACID and immediately visible to all readers in WAL
    /// mode, and will be flushed by the next durable write or WAL checkpoint. Use ONLY for
    /// reconstructible UI state such as viewport preferences (`project_view`) and unseen marks
    /// (`project_unseen`), or what a run's machine tells again (`RunJournal::journal_observe`).
    pub(crate) fn journal_write_ephemeral<T>(&self, write: impl FnOnce(&rusqlite::Transaction<'_>) -> crate::store::Result<T>) -> crate::store::Result<T> {
        self.journal_write_with_sync(write, false)
    }

    fn journal_write_with_sync<T>(&self, write: impl FnOnce(&rusqlite::Transaction<'_>) -> crate::store::Result<T>, durable: bool) -> crate::store::Result<T> {
        crate::store::blocking(|| {
            // The act holds the writer on this thread: taking it again would never return.
            if self.acting_here() { return Err(crate::store::StoreError::Locked("project_acting".into())); }
            let mut turn = self.writer_turn().map_err(journal_refusal)?;
            let conn = self.writer(&mut turn).map_err(|error| crate::store::StoreError::Protected(error.code.to_string()))?;
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let value = write(&tx)?;
            tx.commit()?;
            {
                let mut held = self.shared.held.lock();
                if let Some(held) = held.as_mut() { held.seen = self.version(); }
            }
            self.checkpoint_beside();
            if durable {
                let commit = self.shared.durable.committed();
                self.flush_turn(turn, commit).map_err(crate::store::StoreError::Flush)?;
            }
            Ok(value)
        })
    }

    /// [`Self::journal_write_ephemeral`] now or not at all: `project_busy` while a transition, another write here or another program
    /// has the database. For what must never hold up who asks (`RunJournal::journal_now`).
    pub(crate) fn journal_write_now<T>(&self, write: impl FnOnce(&rusqlite::Transaction<'_>) -> crate::store::Result<T>) -> crate::store::Result<T> {
        let busy = || crate::store::StoreError::Locked("project_busy".into());
        crate::store::blocking(|| {
            if self.acting_here() { return Err(busy()); }
            let root = self.shared.key.0.clone();
            let read = super::vault::try_read_gate(&root).ok_or_else(busy)?;
            let mut turn = WriterTurn::began(self.shared.writing.try_lock().ok_or_else(busy)?, root, Some(read));
            let conn = self.writer(&mut turn).map_err(|error| crate::store::StoreError::Protected(error.code.to_string()))?;
            let _now = db::BusyTimeoutGuard::zero(conn)?;
            let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
            let (seen, value) = (self.version(), write(&tx)?);
            tx.commit()?;
            if let Some(held) = self.shared.held.lock().as_mut().filter(|held| held.seen == seen) { held.seen = self.version(); }
            self.checkpoint_beside();
            Ok(value)
        })
    }

    /// After a commit: once the WAL holds CHECKPOINT_PAGES, a checkpoint moves them into the database beside the writes, and the next
    /// commit begins the WAL again.
    fn checkpoint_beside(&self) {
        let full = self.shared.logged.load(std::sync::atomic::Ordering::Relaxed) >= crate::store::CHECKPOINT_PAGES;
        if full && !self.shared.checkpointing.swap(true, std::sync::atomic::Ordering::AcqRel) {
            let (shared, path) = (self.shared.clone(), self.db());
            std::thread::spawn(move || {
                let copied = |conn| match shared.checkpoint(&conn) {
                    // It met a save just then, and the next one copies it (cl-1708).
                    Err(error) if error.sqlite_error().is_some_and(|error| error.extended_code == rusqlite::ffi::SQLITE_BUSY_RECOVERY) => Ok(()),
                    done => done.map_err(|error| format!("{:?}", error.sqlite_error_code())),
                };
                let done = db::open(&path).map_err(|error| error.code.to_string()).and_then(copied);
                if let Err(why) = done { tracing::warn!("a project: its log couldn't be copied into its database: {why}"); }
                shared.checkpointing.store(false, std::sync::atomic::Ordering::Release);
                shared.ended.ring();
            });
        }
    }

    /// What the project says: its boxes, as rows.
    pub(crate) fn written(&self) -> Result<Written, Error> {
        self.reading_written(Written::clone)
    }

    /// `seen` of its boxes, with no copy made.
    pub(crate) fn reading_boxes<R>(&self, seen: impl FnOnce(&Written) -> R) -> Result<R, Error> {
        if acting(self.id()).is_some() {
            return self.reading_written(seen);
        }
        let written = {
            let held = self.held()?;
            held.as_ref().expect("held").stored.written.clone()
        };
        // A bounded immutable snapshot, not a cache: building a model from it must
        // not retain the held mutex and delay publication of an independent edit.
        Ok(seen(&written))
    }

    /// `seen` of its boxes and the project document's heads they're at, one snapshot.
    pub(crate) fn reading_document<R>(&self, seen: impl FnOnce(&Written, Vec<String>) -> R) -> Result<R, Error> {
        if let Some(act) = acting(self.id()) {
            let written = act.written.borrow();
            return Ok(seen(written.as_ref().unwrap_or(&*act.base.written), (*act.base.heads).clone()));
        }
        let (written, heads) = {
            let held = self.held()?;
            let held = held.as_ref().expect("held");
            (held.stored.written.clone(), held.stored.heads.clone())
        };
        Ok(seen(&written, (*heads).clone()))
    }

    /// The same snapshot as a node read, without opening a closed project's writer.
    /// The caller holds the project's vault lease and verifies its native identity.
    pub(super) fn inspect_snapshot(&self) -> Result<(String, NodeSnapshot), Error> {
        let (id, mut stored) = db::inspect(&self.db())?;
        self.fill(Arc::make_mut(&mut stored.lock), &stored.measured);
        Ok((id, Self::snapshot_of(&stored)))
    }

    /// The node file is read outside a write, including the fresh read after apply.
    /// Hold the cache mutex only while cloning references to the same commit.
    pub(super) fn node_snapshot(&self) -> Result<NodeSnapshot, Error> {
        let held = self.held()?;
        Ok(Self::snapshot_of(&held.as_ref().expect("held").stored))
    }

    fn snapshot_of(stored: &Stored) -> NodeSnapshot {
        let mut snapshot = NodeSnapshot {
            written: stored.written.clone(), heads: stored.heads.clone(), seq: stored.seq,
            lock: stored.lock.clone(), walk: stored.walk.clone(),
            canvas: stored.canvas.clone(),
        };
        // Lock::asset follows the active walk's old names. An ordinary read
        // needs no copy of the lock or the requests still awaiting a worker.
        if !snapshot.walk.walk.renames.is_empty() {
            Arc::make_mut(&mut snapshot.lock).walk.renames.clone_from(&snapshot.walk.walk.renames);
        }
        snapshot
    }

    /// Those of `seen`, files that a chat was shown or looked at, that are gone for good: the document says so, and neither `files/` nor a machine has them.
    pub(super) fn gone<'a>(&self, lock: &Lock, seen: impl Iterator<Item = &'a String>) -> Result<BTreeSet<String>, Error> {
        let away: BTreeSet<&String> = seen.filter(|sha256| lock.files.get(*sha256).is_none_or(|file| self.missing(file))).collect();
        if away.is_empty() { return Ok(BTreeSet::new()); }
        Ok(self.document()?.map(|doc| doc.purged_among(|file| away.contains(file))).transpose()?.unwrap_or_default())
    }

    /// The project document an act began from: what words typed on an older one merge into (`crdt::Document::typed`).
    pub(super) fn document(&self) -> Result<Option<Arc<super::crdt::Document>>, Error> {
        match acting(self.id()) {
            Some(act) => self.act_document(&act).map(Some),
            None => self.loaded().map(Some),
        }
    }

    /// One change to its boxes. The history hears what it was and is.
    pub(crate) fn edit<R>(&self, change: impl FnOnce(&mut Written) -> Result<R, Error>) -> Result<R, Error> {
        self.act(|| {
            let before = self.written()?;
            let stamp = before.stamp_on_edit(self);
            let answer = self.writing_written(|written| {
                let answer = change(written)?;
                written.in_stored_order();
                // A clean older project needed no write on open. Its first real edit uses current field names.
                if stamp && *written != before {
                    written.stamp_vocab();
                }
                Ok(answer)
            })?;
            let after = self.written()?;
            if before != after {
                self.made(|| Made::Written(before, after));
            }
            Ok(answer)
        })
    }

    /// Its canvas rows, by name key.
    pub(crate) fn canvas(&self) -> Result<BTreeMap<String, CardRow>, Error> {
        self.reading_canvas(BTreeMap::clone)
    }

    /// Its canvas rows and the revision they're of, read at once.
    pub(crate) fn canvas_at(&self) -> Result<(u64, BTreeMap<String, CardRow>), Error> {
        let held = self.held()?;
        let stored = &held.as_ref().expect("held").stored;
        Ok((stored.seq, (*stored.canvas).clone()))
    }

    pub(crate) fn edit_canvas<R>(&self, change: impl FnOnce(&mut BTreeMap<String, CardRow>) -> Result<R, Error>) -> Result<R, Error> {
        self.writing_canvas(change)
    }

    /// The history: this and `update_lock` are the one way to it, whatever holds it. What the walk owes is in it, of the same commit.
    pub(crate) fn lock(&self) -> Result<Lock, Error> {
        let (mut lock, walk) = match acting(self.id()) {
            Some(_) => (self.reading_bare_lock(Lock::clone)?, self.walk_now()?),
            None => {
                let now = self.node_snapshot()?;
                (Lock::clone(&now.lock), WalkFile::clone(&now.walk))
            }
        };
        (lock.pending, lock.walk) = (walk.pending, walk.walk);
        Ok(lock)
    }

    /// `seen` of the lock, with no copy made. What the walk owes isn't in it.
    pub(crate) fn reading_lock<R>(&self, seen: impl FnOnce(&Lock) -> R) -> Result<R, Error> {
        self.reading_bare_lock(seen)
    }

    /// Applies `change` to the lock as it is now, what the walk owes among it.
    pub(crate) fn update_lock(&self, change: impl FnOnce(&mut Lock)) -> Result<(), Error> {
        self.act(|| {
            let walk = self.reading_walk(WalkFile::clone)?;
            let moved = self.writing_bare_lock(|lock| {
                (lock.pending, lock.walk) = (walk.pending.clone(), walk.walk.clone());
                change(lock);
                lock.settle_upscales();
                let owed = (std::mem::take(&mut lock.pending), std::mem::take(&mut lock.walk));
                Ok(owed)
            })?;
            let (pending, owed) = moved;
            if serde_json::to_string(&pending).ok() != serde_json::to_string(&walk.pending).ok() || serde_json::to_string(&owed).ok() != serde_json::to_string(&walk.walk).ok() {
                let bound = self.bound();
                self.writing_walk(|walk| {
                    (walk.pending, walk.walk) = (pending, owed);
                    walk.bind(bound);
                    Ok(())
                })?;
            }
            Ok(())
        })
    }

    /// What the walk owes, with no need to read the rest.
    pub(crate) fn walk_now(&self) -> Result<WalkFile, Error> {
        self.reading_walk(WalkFile::clone)
    }

    /// Applies `change` to what the walk owes, touching nothing of what the project is.
    pub(crate) fn update_walk(&self, change: impl FnOnce(&mut WalkFile)) -> Result<(), Error> {
        let bound = self.bound();
        self.writing_walk(|walk| {
            change(walk);
            walk.bind(bound);
            Ok(())
        })
    }

    /// What the project says of what's kept unread of its walk, until its person dismisses it: how much its takes left in no box too.
    pub(super) fn unread_said(&self, lock: &Lock) -> Result<Option<super::ProjectWarning>, Error> {
        let unread = self.reading_walk(|walk| walk.unread.clone())?;
        if unread.is_empty() {
            return Ok(None);
        }
        let boxed = lock.named(|_| true);
        let loose = lock.runs.iter().filter(|row| !boxed.contains(row.sha256.as_str()) && row.run_id.as_ref().is_some_and(|id| self.take_run(id)));
        let files: BTreeSet<&str> = loose.map(|row| row.sha256.as_str()).collect();
        let bytes = crate::bytes(files.iter().map(|sha256| self.size(lock, sha256)).sum::<u64>() as f64);
        let there = match files.len() {
            0 => String::new(),
            1 => format!(" (1 file so far, {bytes})"),
            many => format!(" ({many} files so far, {bytes})"),
        };
        let said = match unread.iter().any(Value::is_string) {
            true => format!("Cozy couldn't read its record of what was rendering here. Renders that had started still finish: what they make is under Runs in the menu (`cozy run ls`), not in its box{there}. The queue is gone, and so is any question a chat was asking. Render again what you still need."),
            false => {
                let loose = if there.is_empty() { String::new() } else { format!(" What some renders made is under Runs in the menu (`cozy run ls`), not in its box{there}.") };
                format!("Cozy couldn't read part of its record of what was rendering here, and goes on with the rest.{}{loose} Render again what you still need.", pieces_said(&unread))
            }
        };
        Ok(Some(super::ProjectWarning { id: Some(UNREAD.into()), ..super::ProjectWarning::of_project(said) }))
    }

    /// Its person has seen that some of the walk couldn't be read: `seen` of it goes, and no file.
    pub(crate) fn dismiss_unread(&self, seen: &[Value]) -> Result<(), Error> {
        self.act_beside(|| {
            let mut idle = false;
            self.update_walk(|walk| {
                walk.unread.retain(|piece| !seen.contains(piece));
                idle = walk.is_empty() && walk.unread.is_empty();
            })?;
            if idle {
                self.drop_snapshots();
            }
            Ok(())
        })
    }

    /// `act`, waiting for no disk: seen at once, it outlives this process, and the next write that waits takes it along. For what the
    /// walk does again if the power goes first.
    pub(super) fn soon<R>(&self, change: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        self.acted(change, false, false)
    }

    /// `update_walk` around the recording of a run in this same `project.db`, whose own sync keeps this commit too, before the run.
    pub(crate) fn note_walk(&self, change: impl FnOnce(&mut WalkFile)) -> Result<(), Error> {
        self.acted(|| self.update_walk(change), false, true)
    }

    /// Who may go on with this project's walk: this project, under this Calcifer. None where no Calcifer runs, which judges nothing.
    fn bound(&self) -> Option<Bound> {
        let calcifer = CALCIFER.get()?;
        let (project, _) = self.canonical_identity().ok()??;
        Some(Bound { project, calcifer: calcifer.clone() })
    }

    /// What another project (this is a copy) or another Calcifer was doing doesn't go on here: its unended runs end, and what its walk owes
    /// is dropped.
    fn unbind_elsewhere(&self) -> Result<(), Error> {
        let Some(here) = self.bound() else { return Ok(()) };
        // The runs to end, and whether an earlier build left some to go on without saying whose they are.
        let runs = |conn: &rusqlite::Connection| {
            let sent = db::meta(conn, RUNS_OF);
            let copied = crate::store::copied_runs(conn, &here.project, sent.as_ref().is_some_and(|sent| *sent != here.calcifer))?;
            let unsaid = sent.is_none() && crate::store::copied_runs(conn, &here.project, true)?.len() > copied.len();
            Ok((copied, unsaid))
        };
        let failed = |e: crate::store::StoreError| Error::new(Kind::Unavailable, "project_db", e.to_string());
        let (copied, unsaid) = self.journal_read(runs).map_err(failed)?;
        if unsaid || !copied.is_empty() {
            self.journal_write(|tx| {
                let (copied, unsaid) = runs(tx)?;
                if unsaid { sent_here(tx)?; }
                copied.iter().try_for_each(|id| crate::store::end_copied(tx, id))
            }).map_err(failed)?;
        }
        // One just unread says no owner: it came with the runs that did.
        let elsewhere = self.reading_walk(|walk| match &walk.bound {
            Some(bound) => bound.elsewhere(&here),
            None => !walk.unread.is_empty() && !copied.is_empty(),
        })?;
        if !elsewhere {
            return Ok(());
        }
        warn!("a project: its walk is of another project or Calcifer, so it doesn't go on here");
        self.act(|| {
            // What it owed isn't made here: its boxes say so.
            let boxes = self.reading_boxes(Written::names)?;
            self.update_lock(|lock| {
                let mut owed: Vec<String> = lock.walk.asks.iter().flat_map(|ask| ask.takes.iter()).map(|take| take.key.clone()).collect();
                owed.extend(lock.pending.iter().map(|(key, sent)| sent.job_of(key).to_owned()));
                for key in owed { lock.fails(&key, "", Failed::of(asked_elsewhere()), |name| boxes.contains(&name_key(name))); }
            })?;
            self.writing_walk(|walk| {
                let messages = super::chat_line::elsewhere(std::mem::take(&mut walk.walk.messages));
                *walk = WalkFile { walk: Owed { messages, ..Owed::default() }, ..WalkFile::default() };
                walk.bind(Some(here));
                walk.anew = true;
                Ok(())
            })?;
            self.drop_snapshots();
            Ok(())
        })
    }

    /// The snapshot render `ask` was asked with: kept apart, so what the walk owes stays small.
    pub(crate) fn asked(&self, ask: &Ask) -> Result<Written, Error> {
        if let Some(act) = acting(self.id())
            && let Some((_, Some(json))) = act.extra.borrow().asked.iter().rev().find(|(digest, _)| *digest == ask.digest)
        {
            return Written::of_snapshot(json);
        }
        let json = self.reading_db(|conn| db::asked(conn, &ask.digest))?
            .ok_or_else(|| Error::new(Kind::NotFound, "ask_snapshot_missing", format!("The project snapshot that render {} started from is gone.", ask.id)))?;
        Written::of_snapshot(&json)
    }

    /// A render's snapshot (`Written::snapshot`) kept by its digest until the render ends.
    pub(crate) fn keep_snapshot(&self, digest: &str, json: &str) -> Result<(), Error> {
        self.extra(|extra| extra.asked.push((digest.to_owned(), Some(json.to_owned()))))
    }

    pub(crate) fn drop_snapshot(&self, digest: &str) {
        let _ = self.extra(|extra| extra.asked.push((digest.to_owned(), None)));
    }

    /// No render holds any but what's kept of a walk unread.
    pub(crate) fn drop_snapshots(&self) {
        let _ = self.extra(|extra| {
            extra.asked.clear();
            extra.asked_cleared = true;
        });
    }

    /// A text that what's written in this act takes the place of, though it's no change of it (`crdt::Lost`).
    pub(super) fn keep_beside(&self, lost: super::crdt::Lost) -> Result<(), Error> {
        self.extra(|extra| extra.beside.push(lost))
    }

    fn extra(&self, change: impl FnOnce(&mut Extra)) -> Result<(), Error> {
        self.act(|| {
            change(&mut acting(self.id()).expect("in its act").extra.borrow_mut());
            Ok(())
        })
    }

    /// What says a landing couldn't be listed yet.
    pub(crate) fn unsaved(&self) -> Option<String> {
        self.unsaved.lock().expect("unsaved lock").clone()
    }

    pub(crate) fn set_unsaved(&self, why: Option<String>) {
        *self.unsaved.lock().expect("unsaved lock") = why;
    }

    /// Why the files `named` leaves out may be all that's left of this project's takes, not what's done with: the lock lists no version or
    /// run while `files/` holds what nothing names. `reclaim --yes` deletes none of them.
    pub(crate) fn history_lost(&self, lock: &Lock, named: &BTreeSet<String>) -> Option<String> {
        let unnamed = lock.files.values().filter(|file| !named.contains(&file.sha256) && self.file_exists(&file.path)).count();
        if unnamed == 0 || !lock.runs.is_empty() || lock.assets.values().any(Asset::has_versions) {
            return None;
        }
        Some(format!("The project lists no versions, so the {unnamed} unlisted files in {FILES}/ may be all that's left of its takes."))
    }

    /// `lock`'s file table whole, from what needs no record: each file in `files/` names itself, what a version or run names and isn't here has
    /// its hash, and what is measured comes from `measured`, which a read of the file can always make again.
    pub(super) fn fill(&self, lock: &mut Lock, measured: &BTreeMap<String, Measured>) {
        lock.files.retain(|sha256, file| valid_sha256(sha256) && valid_ext(&file.ext));
        for (sha256, file) in &mut lock.files {
            file.sha256.clone_from(sha256);
            file.path = format!("{FILES}/{}{}", hex_of(sha256), file.ext);
            file.here = false;
        }
        for sha256 in lock.listed() {
            if !valid_sha256(&sha256) {
                continue;
            }
            let file = lock.files.entry(sha256.clone()).or_default();
            if !valid_ext(&file.ext) {
                file.ext.clear();
            }
            file.path = format!("{FILES}/{}{}", hex_of(&sha256), file.ext);
            file.sha256 = sha256;
        }
        for entry in std::fs::read_dir(self.dir.join(FILES)).into_iter().flatten().flatten() {
            // Reject symlinks, directories, and non-regular files in `files/`.
            if !entry.file_type().is_ok_and(|kind| kind.is_file()) {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let (hex, ext) = match name.split_once('.') {
                Some((hex, rest)) => (hex, format!(".{rest}")),
                None => (name.as_str(), String::new()),
            };
            // What is named more than its hash and its type is no file of the project's.
            if hex.len() == 64 && hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) && valid_ext(&ext) {
                let file = lock.files.entry(format!("sha256:{hex}")).or_default();
                file.path = format!("{FILES}/{name}");
                file.sha256 = format!("sha256:{hex}");
                file.here = true;
                // It's here: the machine that kept it keeps it no longer, and the next write says so, with no write of its own.
                (file.ext, file.machine, file.length) = Default::default();
            }
        }
        for (sha256, held) in measured {
            if let Some(file) = lock.files.get_mut(sha256) {
                (file.width, file.height, file.fps, file.frames, file.alpha, file.duration_ms) = (held.width, held.height, held.fps, held.frames, held.alpha, held.duration_ms);
                file.display_aspect = held.display_aspect;
                file.audio_measured = held.audio_measured;
                file.sample_rate = held.sample_rate;
            }
        }
    }
    /// `source`, a file a run saved, kept: copied whole before it is named, once per content, and in the lock's table.
    pub(crate) fn keep(&self, source: &Path) -> Result<String, Error> {
        drop(self.held()?);
        let _place = self.files()?;
        let held = self.collecting();
        let sha256 = hash(source)?;
        let path = file_of(&sha256, source);
        self.store(&path, |part| std::fs::copy(source, part).map(drop))?;
        drop(held);
        self.sure(&path)?;
        Ok(sha256)
    }

    /// Returns once the file at `path` in `files/` outlives a power loss. For who stored it or found it there, before a row names it. On a
    /// busy disk this takes long: hold nothing that others wait for.
    pub(super) fn sure(&self, path: &str) -> Result<(), Error> {
        if !self.unsure().contains(path) {
            return Ok(());
        }
        let at = self.path(path).ok_or_else(|| Error::new(Kind::Validation, "project_file_path", format!("invalid project file path {path}")))?;
        crate::store::blocking(|| durable::for_good(&at)).map_err(|e| io_at(&at, e))?;
        self.unsure().remove(path);
        Ok(())
    }

    /// Whoever landed the file at `at` flushed it.
    pub(super) fn flushed(&self, at: &Path) {
        if let Some(path) = at.strip_prefix(&self.dir).ok().and_then(Path::to_str) {
            self.unsure().remove(path);
        }
    }

    pub(super) fn unsure(&self) -> std::sync::MutexGuard<'_, HashSet<String>> {
        self.shared.unsure.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Words a tool answered, kept as `keep` keeps a file it saved: a box of words' version (xs-204).
    pub(crate) fn keep_words(&self, words: &str) -> Result<String, Error> {
        use std::io::Write as _;
        let _place = self.files()?;
        let mut part = tempfile::Builder::new().suffix(".txt").tempfile_in(&self.dir).map_err(|e| io_at(&self.dir, e))?;
        part.write_all(words.as_bytes()).map_err(|e| io_at(part.path(), e))?;
        self.keep(part.path())
    }

    /// A file a run is given, of `sha256`, kept in `files/` unless it's here, and in the lock's table, under what its bytes say it is
    /// else its own extension: a hard link with `link`, else a copy. Answers its path, to be made `sure`.
    pub(crate) fn keep_given(&self, source: &Path, sha256: &str, link: bool) -> Result<String, Error> {
        drop(self.held()?);
        let _place = self.files()?;
        let _held = self.collecting();
        if let Some(there) = self.lock()?.files.remove(sha256).filter(|file| self.file_exists(&file.path)) {
            return Ok(there.path);
        }
        let mut head = Vec::new();
        std::fs::File::open(source).and_then(|file| file.take(8192).read_to_end(&mut head)).map_err(|e| io_at(source, e))?;
        let path = infer::get(&head).map_or_else(|| file_of(sha256, source), |kind| file_named(sha256, kind.extension()));
        self.store(&path, |part| match link && std::fs::hard_link(source, part).is_ok() {
            true => Ok(()),
            false => std::fs::copy(source, part).map(drop),
        })?;
        Ok(path)
    }

    /// `source`, a file Calcifer made beside the project, moved into `files/` under its hash, and in the lock's table.
    pub(crate) fn take(&self, source: &Path) -> Result<String, Error> {
        drop(self.held()?);
        let _place = self.files()?;
        let held = self.collecting();
        let sha256 = hash(source)?;
        let path = file_of(&sha256, source);
        if !self.store(&path, |part| std::fs::rename(source, part))? {
            let _ = std::fs::remove_file(source);
        }
        drop(held);
        self.sure(&path)?;
        Ok(sha256)
    }

    /// What a run landed at `dest`, of `digest`, kept in `files/` by hash: a hard link where the filesystem allows. In this order: what's
    /// `measured` of it in project.db, its file in `files/`, then its row as here and its run's listing, in place of what an earlier revision
    /// of that output was, which it answers: that goes (`drop_unused`) once its run's record names the new one. So a file here is a file measured.
    /// Unsupported folders are refused before their files are changed; a current project's write
    /// contention can still leave a measured file awaiting its listing. No path: nobody claims it, and it isn't kept.
    pub(crate) fn adopt(&self, dest: &Path, digest: &str, made: RunFile, measured: Option<&File>, take: bool) -> Result<(Option<PathBuf>, Vec<String>, Option<Error>), Error> {
        drop(self.held()?);
        // A take's run that no version on record is of, and none the walk has on its way: its take was deleted and purged before this
        // landed (an export that resumed late, cl-1093), so nothing of the project is its and nothing keeps it here. While a run is being
        // sent (a pending one with no number yet), or some of the walk couldn't be read, it can't say whose it is: it lands as before.
        let unclaimed = |walk: &WalkFile| walk.unread.is_empty() && !walk.walk.runs.contains_key(&made.run) && !walk.pending.values().any(|pending| pending.run == 0 || pending.run == made.run);
        if take && self.reading_walk(unclaimed)?
            && !self.reading_lock(|lock| lock.assets.values().flat_map(Asset::on_record).any(|version| made.of(version)))?
        {
            return Ok((None, vec![], None));
        }
        let (path, old, unlisted) = {
            let _place = self.files()?;
            let _held = self.shared.collecting.lock().unwrap_or_else(|e| e.into_inner());
            let path = file_of(digest, dest);
            let at = self.path(&path).ok_or_else(|| Error::new(Kind::Validation, "project_file_path", format!("invalid project file digest {digest}")))?;
            // Held by another program, it's said at once and not waited out: the bytes are kept, and a walk's landing lists them (cl-837).
            let held = (self.held_elsewhere() == Some(true)).then(|| db::held(&self.db()));
            if !valid_cas_file(&at) {
                // `dest` is already SHA-256 verified and `durable::ordered` synced by `outputs.rs`, or a second name of the
                // engine's file, which was both when it was stored and is only checked by its length here,
                // and `project::landed` removes `dest` right after `adopt`: atomic same-mount rename
                // eliminates the 5.7+ MiB FUSE decrypt+re-encrypt copy fallback when `hard_link`
                // isn't supported (e.g. `securefs-lite-v4`).
                self.store_moved(&path, dest)?;
                // What the canvas draws of it, made now (cl-982): an open never waits on it.
                if let Some(measured) = measured.filter(|measured| measured.width > 0) {
                    super::thumbs::landed(at.clone(), digest, measured.field(), measured.lasts_ms() as f64 / 1000.0, false);
                }
            }
            let old = std::cell::RefCell::new(vec![]);
            let listed = |rows: &mut Vec<RunFile>| {
                let earlier = rows.iter().position(|row| row.output == made.output && match (&row.run_id, &made.run_id) {
                    (Some(held), Some(made)) => held == made,
                    (None, None) => row.run == made.run,
                    _ => false,
                });
                match earlier {
                    Some(at) => {
                        let next = RunFile { id: rows[at].id.clone(), ..made.clone() };
                        *old.borrow_mut() = vec![std::mem::replace(&mut rows[at], next).sha256];
                    }
                    None => rows.push(made.clone()),
                }
            };
            // Here as `fill` finds a file in `files/`, with no wait for the next read to list it.
            let here = |lock: &mut Lock| {
                let row = lock.files.entry(digest.to_owned()).or_default();
                (row.sha256, row.path, row.here) = (digest.to_owned(), path.clone(), true);
                (row.ext, row.machine, row.length) = Default::default();
                if let Some(measured) = measured {
                    row.measured_as(measured);
                }
            };
            // A walk's run lands on its version: nothing of the project moves until then. Record
            // measured facts, file presence, and walk/run listing in one SQLite commit. That one isn't waited for: the file counts as
            // saved once `Store::exported` is on disk, in the same database, and this with it. The file itself is flushed before that
            // (`Calcifer::land`).
            let listed = match held {
                Some(why) => Err(why),
                None => self.acted(|| {
                    if let Some(measured) = measured {
                        let fact = Measured::of(measured);
                        let already = self.reading_measured(|held| held.get(digest) == Some(&fact))?;
                        if !already {
                            self.writing_measured(|held| {
                                held.insert(digest.to_owned(), fact);
                                Ok(())
                            })?;
                        }
                    }
                    match self.walk_now()? {
                        walk if walk.walk.runs.contains_key(&made.run) => {
                            self.update_lock(here)?;
                            self.update_walk(|walk| listed(&mut walk.walk.landing))
                        }
                        _ => self.update_lock(|lock| {
                            here(lock);
                            // Its run arrived already and its version lists this file: that version's, as `arrived` makes what landed before
                            // it, never a loose row (cl-1093: a local run's latents land after the rest, and such a row kept them past their
                            // take's purge).
                            let versioned = lock.assets.values().flat_map(Asset::on_record)
                                .any(|version| made.of(version) && version.files.values().any(|file| file.as_str() == digest));
                            if !versioned {
                                listed(&mut lock.runs);
                            }
                        }),
                    }
                }, false, false),
            };
            (at, old.into_inner(), listed.err())
        };
        Ok((Some(path), if unlisted.is_none() { old } else { vec![] }, unlisted))
    }

    /// See `project::only_film`.
    pub(super) fn only_film(&self, run: &api::ids::RunId, film: Option<&str>, earlier: Vec<String>) -> Result<(), Error> {
        let other = |row: &RunFile| row.run_id.as_ref() == Some(run) && row.output == "video" && Some(row.sha256.as_str()) != film;
        let mut gone: Vec<String> = earlier.into_iter().filter(|sha256| Some(sha256.as_str()) != film).collect();
        gone.extend(self.reading_walk(|walk| walk.walk.landing.iter().filter(|row| other(row)).map(|row| row.sha256.clone()).collect::<Vec<_>>())?);
        gone.extend(self.reading_lock(|lock| lock.runs.iter().filter(|row| other(row)).map(|row| row.sha256.clone()).collect::<Vec<_>>())?);
        if gone.is_empty() {
            return Ok(());
        }
        let right = |rows: &mut Vec<RunFile>, film: Option<&str>| match film {
            Some(film) => rows.iter_mut().filter(|row| other(row)).for_each(|row| row.sha256 = film.to_owned()),
            None => rows.retain(|row| !other(row)),
        };
        self.act(|| {
            self.update_walk(|walk| right(&mut walk.walk.landing, film))?;
            self.update_lock(|lock| {
                // What its take has already isn't listed beside it.
                let taken = lock.assets.values().flat_map(Asset::on_record).any(|version| lock.runs.iter().any(|row| other(row) && row.of(version)));
                right(&mut lock.runs, film.filter(|_| !taken));
            })
        })?;
        self.drop_unused(&gone)
    }

    /// See `project::drop_run`.
    pub(super) fn drop_run(&self, run: &api::ids::RunId) -> Result<(), Error> {
        let its = |row: &RunFile| row.run_id.as_ref() == Some(run);
        let mut gone = self.reading_walk(|walk| walk.walk.landing.iter().filter(|row| its(row)).map(|row| row.sha256.clone()).collect::<Vec<_>>())?;
        gone.extend(self.reading_lock(|lock| lock.runs.iter().filter(|row| its(row)).map(|row| row.sha256.clone()).collect::<Vec<_>>())?);
        if gone.is_empty() {
            return Ok(());
        }
        self.act(|| {
            self.update_walk(|walk| walk.walk.landing.retain(|row| !its(row)))?;
            self.update_lock(|lock| lock.runs.retain(|row| !its(row)))
        })?;
        self.drop_unused(&gone)?;
        let here = self.lock()?.files;
        super::purge::forget_derived(&self.dir, &gone.into_iter().filter(|sha256| !here.contains_key(sha256)).collect());
        Ok(())
    }

    /// An output its machine keeps, in the lock's table: its hash, which machine, and no file.
    pub(crate) fn stays(&self, sha256: &str, machine: &str, length: u64, name: &str) -> Result<(), Error> {
        self.update_lock(|lock| lock.away(sha256, machine, length, name, false))
    }

    /// The file `sha256` as the project has it, here or kept by a machine: nothing need come for it.
    pub(crate) fn own(&self, sha256: &str) -> Option<Kept> {
        let file = self.lock().ok()?.files.remove(sha256)?;
        (file.stays() || self.file_exists(&file.path)).then(|| Kept { field: file.field(), file, already: true })
    }

    /// What the file at `at` is, by its bytes: the field that names one of its kind.
    pub(crate) fn field_of(at: &Path) -> Result<&'static str, String> {
        let mut head = Vec::new();
        std::fs::File::open(at).and_then(|file| file.take(8192).read_to_end(&mut head)).map_err(|e| e.to_string())?;
        media(infer::get(&head)).map(|(_, field)| field)
    }

    /// The held file at `at`, of `sha256`, in `files/` and recorded in the lock: a hard link to the store's object, which stays
    /// the store's, else a copy. Err: why not.
    pub(crate) fn take_held(&self, at: &Path, sha256: &str) -> Result<Kept, String> {
        let mut head = Vec::new();
        std::fs::File::open(at).and_then(|file| file.take(8192).read_to_end(&mut head)).map_err(|e| e.to_string())?;
        let (kind, field) = media(infer::get(&head))?;
        let path = file_named(sha256, kind.extension());
        self.recorded(path, sha256.to_owned(), field, |part| match std::fs::hard_link(at, part) {
            Ok(()) => Ok(()),
            // Another disk.
            Err(_) => std::fs::copy(at, part).map(drop),
        })
    }

    /// `staged`, a whole file of `sha256` made in `files/` itself: renamed into its place, so an encrypted folder, which has no hard
    /// links, needn't write it twice. Err: why not.
    pub(crate) fn take_staged(&self, staged: tempfile::NamedTempFile, sha256: String) -> Result<Kept, String> {
        let staged = staged.into_temp_path();
        let mut head = Vec::new();
        std::fs::File::open(&staged).and_then(|file| file.take(8192).read_to_end(&mut head)).map_err(|e| e.to_string())?;
        let (kind, field) = media(infer::get(&head))?;
        self.recorded(file_named(&sha256, kind.extension()), sha256, field, |part| std::fs::rename(&staged, part))
    }

    /// The `http(s)` URL `source`, streamed directly into a `.part` file under `files/` with incremental SHA-256,
    /// its type read from its bytes, and recorded in the lock.
    /// Err: why not, or None if `stopped` ended first: that ends only the download, so once all of it is here it's kept as any other.
    /// A client's own file comes held (`PUT /v1/files`), never by its path.
    pub(crate) async fn import(&self, source: &str, told: Told<'_>, stopped: impl Future<Output = ()>) -> Result<Kept, Option<String>> {
        if !is_url(source) {
            return Err(Some("it isn't an uploaded file's sha256:<hex>, a file in this project, or an http(s) link".into()));
        }
        // On this task, whose own read of the project it's asked beside.
        let temp = crate::store::blocking(|| {
            let files_dir = self.files().map_err(|e| e.into_message())?;
            tempfile::Builder::new().prefix(".import-").suffix(".part").tempfile_in(&files_dir).map_err(|e| e.to_string())
        })?;
        let fetched = tokio::select! {
            fetched = fetch_url_to_file(source, temp, told) => fetched?,
            // What came goes with its file under way (`NamedTempFile`).
            () = stopped => return Err(None),
        };
        crate::store::blocking(|| {
            let sha256 = match fetched.rehash {
                false => fetched.sha256,
                true => hash(fetched.temp.path()).map_err(|e| e.into_message())?,
            };
            self.take_staged(fetched.temp, sha256)
        })
        .map_err(Some)
    }

    /// An import's bytes at `path`, written by `write` unless the project has them under any name, named in the lock.
    fn recorded(
        &self,
        path: String,
        sha256: String,
        field: &'static str,
        write: impl FnOnce(&Path) -> std::io::Result<()>,
    ) -> Result<Kept, String> {
        let _place = self.files().map_err(|e| e.into_message())?;
        let held = self.collecting();
        if let Some(kept) = self.own(&sha256).filter(|kept| self.file_exists(&kept.file.path)) {
            drop(held);
            self.sure(&kept.file.path).map_err(|e| e.into_message())?;
            return Ok(kept);
        }
        let already = !self.store(&path, write).map_err(|e| e.into_message())?;
        drop(held);
        self.sure(&path).map_err(|e| e.into_message())?;
        Ok(Kept { file: File { path, sha256, ..Default::default() }, field, already })
    }

    /// Moves an already-synced `source` directly into `files/` at `path` via same-mount atomic
    /// rename, avoiding `hard_link` fallback copies on filesystems without hard links (e.g.
    /// `securefs-lite-v4`). Falls back to `self.store` if cross-device rename fails; `source`
    /// stays intact on error. A power loss could still take it until whoever lands it has flushed it (`flushed`).
    fn store_moved(&self, path: &str, source: &Path) -> Result<bool, Error> {
        let at = self.path(path).ok_or_else(|| Error::new(Kind::Validation, "project_file_path", format!("invalid project file path {path}")))?;
        if valid_cas_file(&at) {
            return Ok(false);
        }
        let dir = self.files()?;
        if let Ok(meta) = std::fs::symlink_metadata(&at) {
            if meta.file_type().is_symlink() {
                let _ = std::fs::remove_file(&at);
            } else if meta.permissions().readonly() {
                let mut perms = meta.permissions();
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = std::fs::set_permissions(&at, perms);
            }
        }
        let before_files = super::stamp(&dir);
        self.unsure().insert(path.to_owned());
        if durable::rename_over(source, &at).is_ok() {
            sealed(&at);
            self.note_file_stored(path, &before_files);
            return Ok(true);
        }
        self.store(path, |part| match std::fs::hard_link(source, part) {
            Ok(()) => Ok(()),
            Err(_) => std::fs::copy(source, part).map(drop),
        })
    }

    /// `path` (a file's) made by `write` at a part beside it, synced before rename, and then named, unless a valid file is there. A power
    /// loss could still take it until it's `sure`.
    /// Overwrites corrupt 0-byte files for non-empty digests and removes `.part` on error. Whether it wrote it.
    fn store(&self, path: &str, write: impl FnOnce(&Path) -> std::io::Result<()>) -> Result<bool, Error> {
        let at = self.path(path).ok_or_else(|| Error::new(Kind::Validation, "project_file_path", format!("invalid project file path {path}")))?;
        if valid_cas_file(&at) {
            return Ok(false);
        }
        let dir = self.files()?;
        let part = dir.join(format!(".{}.part", at.file_name().expect("a name").to_string_lossy()));
        let _ = std::fs::remove_file(&part);
        let placed = write(&part).and_then(|()| {
            sync_part(&part)?;
            // If a corrupt 0-byte file or stray symlink occupies `at`, ensure it can be replaced.
            if let Ok(meta) = std::fs::symlink_metadata(&at) {
                if meta.file_type().is_symlink() {
                    let _ = std::fs::remove_file(&at);
                } else if meta.permissions().readonly() {
                    let mut perms = meta.permissions();
                    #[allow(clippy::permissions_set_readonly_false)]
                    perms.set_readonly(false);
                    let _ = std::fs::set_permissions(&at, perms);
                }
            }
            let before_files = super::stamp(&dir);
            self.unsure().insert(path.to_owned());
            durable::rename_over(&part, &at)?;
            Ok(before_files)
        });
        let before_files = match placed {
            Ok(before_files) => before_files,
            Err(e) => {
                let _ = std::fs::remove_file(&part);
                return Err(io_at(&at, e));
            }
        };
        sealed(&at);
        self.note_file_stored(path, &before_files);
        Ok(true)
    }

    /// Updates our in-memory `files/` snapshot for the single CAS file we just stored when no
    /// external writer concurrently modified `files/`, avoiding a full `read_dir(files/)` FUSE
    /// scan on the very next `held()` call. Clears `held.files` on any mismatch so the next
    /// `held()` is guaranteed to run `fill()`.
    fn note_file_stored(&self, path: &str, before_files: &str) {
        self.shared.file_sizes.lock().unwrap_or_else(|e| e.into_inner()).remove(path);
        let mut held = self.shared.held.lock();
        let Some(held) = held.as_mut() else {
            return;
        };
        if held.files != before_files {
            held.files.clear();
            return;
        }
        let Some(name) = path.strip_prefix(&format!("{FILES}/")) else {
            held.files.clear();
            return;
        };
        let Some((hex, rest)) = name.split_once('.') else {
            held.files.clear();
            return;
        };
        let ext = format!(".{rest}");
        if hex.len() == 64 && hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) && valid_ext(&ext) {
            let sha256 = format!("sha256:{hex}");
            let measured = held.stored.measured.get(&sha256).cloned();
            let lock = Arc::make_mut(&mut held.stored.lock);
            let file = lock.files.entry(sha256.clone()).or_default();
            file.path = path.to_owned();
            file.sha256 = sha256;
            file.here = true;
            (file.ext, file.machine, file.length) = Default::default();
            if let Some(m) = measured {
                (file.width, file.height, file.fps, file.frames, file.alpha, file.duration_ms) = (m.width, m.height, m.fps, m.frames, m.alpha, m.duration_ms);
                file.display_aspect = m.display_aspect;
                file.audio_measured = m.audio_measured;
                file.sample_rate = m.sample_rate;
            }
            held.files = super::stamp(&self.dir.join(FILES));
        } else {
            held.files.clear();
        }
    }

    /// A validated file path strictly under `files/` (`Component::Normal` only). None if invalid or escaping `files/`.
    pub(crate) fn path(&self, file: &str) -> Option<PathBuf> {
        safe_file_path(&self.dir, file)
    }

    /// Whether `file` is a valid, non-symlink, non-corrupt CAS regular file inside `files/`.
    pub(crate) fn file_exists(&self, file: &str) -> bool {
        self.path(file).is_some_and(|at| valid_cas_file(&at))
    }

    /// Whether a file the lock names should be here and isn't, so a pull is what it needs: what stays on a machine isn't.
    pub(crate) fn missing(&self, file: &File) -> bool {
        !file.stays() && !file.here
    }

    /// Whether files wait to be measured with no ffprobe here to do it: a walk fetches one first.
    pub(crate) fn wants_ffprobe(&self, lock: &Lock) -> bool {
        lock.files.values().any(File::unmeasured) && platform::tools::ffmpeg(&self.tools, &crate::tools::path()).is_none()
    }

    /// How many frames the film at `path` holds, by its file; None with no file there, or no ffprobe to read it. Asked of ffprobe once for
    /// each size and time it has, since a read of a project asks this.
    pub(crate) fn film_frames(&self, path: &Path) -> Option<u64> {
        let meta = std::fs::metadata(path).ok()?;
        let held = (meta.len(), meta.modified().ok()?);
        if let Some((known, frames)) = self.shared.films.lock().expect("films lock").get(path)
            && *known == held
        {
            return *frames;
        }
        let (_, ffprobe) = platform::tools::ffmpeg(&self.tools, &crate::tools::path())?;
        let frames = super::tools::frames_of(&ffprobe, path);
        const FILMS_CACHE_MAX: usize = 512;
        let mut films = self.shared.films.lock().expect("films lock");
        if films.len() >= FILMS_CACHE_MAX && !films.contains_key(path) {
            films.clear();
        }
        films.insert(path.to_owned(), (held, frames));
        frames
    }

    /// Every file `lock` names and nothing has measured, measured once and recorded in `lock`. With no ffprobe here yet they wait for the next read, or a cut, which fetches one first.
    pub(crate) fn measure(&self, lock: &mut Lock) -> Result<(), Error> {
        if !lock.files.values().any(File::unmeasured) {
            return Ok(());
        }
        let Some((found, ffprobe)) = platform::tools::ffmpeg(&self.tools, &crate::tools::path()) else { return Ok(()) };
        let measured: BTreeMap<String, File> = (lock.files.values().filter(|file| file.unmeasured()))
            .filter_map(|file| {
                let path = self.path(&file.path).filter(|at| is_regular_file(at))?;
                let field = file.field();
                let facts = if field == "video" && file.width > 0 && !file.shape_only {
                    // Refresh older measurements from the stream header; the duration and frame count are already known.
                    File { display_aspect: Some(super::tools::display_aspect(&ffprobe, &path)?), ..file.clone() }
                } else {
                    super::tools::measured(&found.path, &ffprobe, &path, field)?
                };
                Some((file.sha256.clone(), facts))
            })
            .collect();
        if measured.is_empty() {
            return Ok(());
        }
        for (sha256, probed) in &measured {
            let front = lock.turns(sha256);
            if let Some(file) = lock.files.get_mut(sha256) {
                let needs_picture = file.width == 0 || file.shape_only;
                file.measured_as(probed);
                // A video that landed: the page plays its preview on a hover. A picture's is made as it lands (`adopt`, an import), not as an
                // older project's files are measured: thousands at once would hold up its pages (web-scale 43380245255).
                if needs_picture && file.field() == "video" && file.width > 0
                    && let Some(path) = self.path(&file.path).filter(|at| is_regular_file(at))
                {
                    super::thumbs::landed(path, sha256, "video", file.lasts_ms() as f64 / 1000.0, front);
                }
            }
        }
        self.record_measured(&measured)
    }

    /// What's known of `kept` as they came, their size from their header or all there is to measure, on their rows not measured yet: in the act that lists them, so the first read of
    /// a picture has its shape and its box is drawn at it, not at a guess it grows from once ffprobe measures it.
    pub(crate) fn keep_shapes<'a>(&self, kept: impl IntoIterator<Item = &'a Kept>) -> Result<(), Error> {
        let shapes: BTreeMap<String, File> = self.reading_bare_lock(|lock| {
            (kept.into_iter())
                .filter(|kept| kept.file.width > 0)
                .filter(|kept| lock.files.get(&kept.file.sha256).is_some_and(|row| row.width == 0))
                .map(|kept| (kept.file.sha256.clone(), File { width: kept.file.width, height: kept.file.height, alpha: kept.file.alpha, shape_only: kept.file.shape_only, ..Default::default() }))
                .collect()
        })?;
        match shapes.is_empty() {
            true => Ok(()),
            false => self.record_measured(&shapes),
        }
    }

    /// What's `measured` of these files by hash, in project.db and on their rows, in one write: what ffprobe says of their bytes, here or not.
    /// Two would let a read between them work out the rows unmeasured, under the revision that stands after.
    fn record_measured(&self, measured: &BTreeMap<String, File>) -> Result<(), Error> {
        let kept = self.reading_measured(|held| measured.iter().all(|(sha256, file)| held.get(sha256) == Some(&Measured::of(file))))?;
        let rows = self.reading_bare_lock(|lock| measured.iter().all(|(sha256, file)| lock.files.get(sha256).is_none_or(|row| Measured::of(row) == Measured::of(file))))?;
        if kept && rows {
            return Ok(());
        }
        self.act(|| {
            if !kept {
                self.writing_measured(|held| {
                    for (sha256, file) in measured {
                        held.insert(sha256.clone(), Measured::of(file));
                    }
                    Ok(())
                })?;
            }
            self.update_lock(|held| {
                for (sha256, file) in measured {
                    if let Some(row) = held.files.get_mut(sha256) {
                        row.measured_as(file);
                    }
                }
            })
        })
    }

    /// The files in `files/` that nothing uses (`named` is every sha256 something does), whatever the lock's table says, their bytes, and how many
    /// of them nothing has a record of. With `delete` those on record go, from disk and from the table: what `reclaim --yes` frees. One with no
    /// record may be all that's left of a take, so it's said and it stays. What a run left in `.runs/` goes only if what stays in `files/`
    /// holds every byte of it, by sha256: else it may be an output's only copy (one `files/` couldn't take, or a folder), and stays, unheld.
    pub(crate) fn sweep(&self, named: &BTreeSet<String>, recorded: &BTreeSet<String>, delete: bool) -> Result<(u64, u64, u64, Vec<Unheld>), Error> {
        let _held = self.collecting();
        let (stats, plan) = self.act(|| {
            let (stats, plan) = self.plan_sweep(named, recorded, delete)?;
            if delete {
                self.update_lock(|lock| {
                    lock.files.retain(|sha256, _| named.contains(sha256));
                    lock.runs.retain(|row| named.contains(&row.sha256));
                })?;
            }
            Ok((stats, plan))
        })?;
        if delete {
            self.apply_sweep(&plan);
        }
        Ok(stats)
    }

    /// Computes what `reclaim` would free without touching disk yet. Called inside `self.act()` while holding `_collecting`.
    /// Call [`Self::apply_sweep`] strictly *after* SQLite commits.
    pub(crate) fn plan_sweep(&self, named: &BTreeSet<String>, recorded: &BTreeSet<String>, delete: bool) -> Result<((u64, u64, u64, Vec<Unheld>), SweepPlan), Error> {
        let lock = self.lock()?;
        let (mut files, mut bytes, mut unrecorded) = (0, 0, 0);
        let mut plan = SweepPlan::default();
        // What stays in `files/`, by the sha256 its name says, which its bytes must say too before anything goes for it.
        let mut held = BTreeMap::new();
        for entry in std::fs::read_dir(self.dir.join(FILES)).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = format!("{FILES}/{name}");
            let Ok(kind) = entry.file_type() else { continue };
            // Reject symlinks and directories in `files/`.
            if kind.is_symlink() || kind.is_dir() || !kind.is_file() {
                continue;
            }
            // Stale `.part` files left behind by crashed `Folder::store` writes (excluding active `.import-` downloads).
            if name.starts_with('.') {
                if delete && name.ends_with(".part") && !name.starts_with(".import-") {
                    plan.files.push(entry.path());
                }
                continue;
            }
            let file = lock.files.values().find(|file| file.path == path);
            let hex = name.split('.').next().unwrap_or_default();
            if hex.len() == 64 && hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) {
                held.insert(format!("sha256:{hex}"), entry.path());
            }
            if file.is_some_and(|file| named.contains(&file.sha256)) {
                continue;
            }
            match file.is_some_and(|file| recorded.contains(&file.sha256)) {
                // Listed, and `delete` leaves it.
                false => {
                    unrecorded += 1;
                    if delete {
                        continue;
                    }
                }
                true => drop(held.remove(&format!("sha256:{hex}"))),
            }
            bytes += entry.metadata().map_or(0, |meta| meta.len());
            files += 1;
            if delete {
                plan.files.push(entry.path());
            }
        }
        let holds = |sha256: &Option<String>| sha256.as_ref().is_some_and(|sha256| held.get(sha256).is_some_and(|at| hash_regular(at).is_ok_and(|bytes| bytes == *sha256)));
        // What runs left where they land, each a file still there or a folder one made.
        let mut unheld = vec![];
        for entry in std::fs::read_dir(self.dir.join(RUNS)).into_iter().flatten().flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let at = entry.path();
            if kind.is_symlink() {
                unheld.push(Unheld { path: format!("{RUNS}/{}", entry.file_name().to_string_lossy()), sha256: None, bytes: 0 });
                continue;
            }
            let folder = kind.is_dir();
            let within = hashed(&at);
            let length = within.iter().map(|(_, length)| length).sum();
            if !within.iter().all(|(sha256, _)| holds(sha256)) {
                let sha256 = within.into_iter().next().and_then(|(sha256, _)| sha256).filter(|_| !folder);
                unheld.push(Unheld { path: format!("{RUNS}/{}", entry.file_name().to_string_lossy()), sha256, bytes: length });
                continue;
            }
            files += within.len() as u64;
            bytes += length;
            if delete {
                if folder {
                    plan.run_dirs.push(at);
                } else {
                    plan.files.push(at);
                }
            }
        }
        Ok(((files, bytes, unrecorded, unheld), plan))
    }

    /// Executes post-commit disk removals planned by [`Self::plan_sweep`] while `_collecting` is still held.
    pub(crate) fn apply_sweep(&self, plan: &SweepPlan) {
        for path in &plan.files {
            if let Err(error) = std::fs::remove_file(path)
                && error.kind() != std::io::ErrorKind::NotFound
            {
                warn!(kind = %error.kind(), "a swept project file stays");
            }
        }
        for dir in &plan.run_dirs {
            if let Err(error) = std::fs::remove_dir_all(dir)
                && error.kind() != std::io::ErrorKind::NotFound
            {
                warn!(kind = %error.kind(), "a swept run folder stays");
            }
        }
        // Gone once nothing is left in it.
        let _ = std::fs::remove_dir(self.dir.join(RUNS));
    }

    /// `files/`, for who writes there: asked before `collecting`, which who reads the project may wait for.
    fn files(&self) -> Result<crate::private_io::Place, Error> { crate::private_io::place(&self.dir.join(FILES)) }

    /// Held while files are deleted: a file isn't kept between.
    pub(super) fn collecting(&self) -> MutexGuard<'_, ()> {
        self.shared.collecting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes on disk of `sha256`, if here. Cached in memory because CAS files in `files/` are immutable.
    pub(crate) fn size(&self, lock: &Lock, sha256: &str) -> u64 {
        let Some(file) = lock.files.get(sha256).filter(|file| file.here) else {
            return 0;
        };
        if let Some(&cached) = self.shared.file_sizes.lock().unwrap_or_else(|e| e.into_inner()).get(&file.path) {
            return cached;
        }
        let len = self
            .path(&file.path)
            .and_then(|at| std::fs::symlink_metadata(at).ok())
            .filter(|meta| meta.file_type().is_file())
            .map_or(0, |meta| meta.len());
        if len > 0 {
            self.shared.file_sizes.lock().unwrap_or_else(|e| e.into_inner()).insert(file.path.clone(), len);
        }
        len
    }

    /// Deletes those of `sha256s` nothing in the lock names any more, nor any run on its way that landed them: a tool's old version, free to make
    /// again.
    /// Live-set check and DB update happen atomically inside `self.act()`, and disk unlinks run strictly after commit.
    pub(crate) fn drop_unused(&self, sha256s: &[String]) -> Result<(), Error> {
        let _held = self.shared.collecting.lock().unwrap_or_else(|e| e.into_inner());
        let (paths, unused) = self.act(|| {
            let lock = self.lock()?;
            let mut named = lock.recorded();
            named.extend(lock.walk.landing.iter().map(|row| row.sha256.clone()));
            if sha256s.iter().any(|digest| !named.contains(digest)) {
                super::media_refs::retain(&super::Doc::load(self)?, &lock, &mut named);
            }
            let unused: BTreeSet<String> = sha256s.iter().filter(|sha256| !named.contains(sha256.as_str())).cloned().collect();
            if unused.is_empty() {
                return Ok((vec![], unused));
            }
            let paths: Vec<(String, PathBuf)> = unused
                .iter()
                .filter_map(|sha256| lock.files.get(sha256))
                .filter_map(|file| Some((file.path.clone(), self.path(&file.path)?)))
                .collect();
            // What was measured of an earlier revision goes with it.
            if self.reading_measured(|held| unused.iter().any(|sha256| held.contains_key(sha256)))? {
                self.writing_measured(|held| {
                    held.retain(|sha256, _| !unused.contains(sha256));
                    Ok(())
                })?;
            }
            self.update_lock(|lock| lock.files.retain(|sha256, _| !unused.contains(sha256)))?;
            Ok((paths, unused))
        })?;
        if !paths.is_empty() {
            let dir = self.dir.join(FILES);
            let before_files = super::stamp(&dir);
            let mut sizes = self.shared.file_sizes.lock().unwrap_or_else(|e| e.into_inner());
            paths.iter().for_each(|(rel, _)| drop(sizes.remove(rel)));
            drop(sizes);
            super::purge::forget_files(&self.dir, &unused, &paths.into_iter().map(|(_, at)| at).collect::<Vec<_>>());
            let mut held = self.shared.held.lock();
            if let Some(held) = held.as_mut() {
                if held.files == before_files {
                    held.files = super::stamp(&dir);
                } else {
                    held.files.clear();
                }
            }
        }
        Ok(())
    }
}

/// Disk deletions planned inside a transaction, executed strictly after SQLite commits.
#[derive(Default)]
pub(crate) struct SweepPlan {
    files: Vec<PathBuf>,
    run_dirs: Vec<PathBuf>,
}

struct Fetched {
    temp: tempfile::NamedTempFile,
    sha256: String,
    rehash: bool,
}

/// Streams `url` directly into `temp`, public addresses only at every hop, up to `URL_MOST`,
/// computing incremental SHA-256.
async fn fetch_url_to_file(url: &str, mut temp: tempfile::NamedTempFile, told: Told<'_>) -> Result<Fetched, String> {
    use std::io::{Seek as _, SeekFrom, Write as _};
    let mut written: u64 = 0;
    let mut hasher = Sha256::new();
    let mut rehash = false;
    let within = |length: u64| {
        if length <= URL_MOST as u64 { return Ok(()); }
        let detail = format!("it's larger than {}, the most Cozy downloads from a link, so download it yourself and import the file", crate::bytes(URL_MOST as f64));
        Err(Refusal { code: Code::SOURCE_NOT_ALLOWED, detail })
    };
    let mut sink = |at: u64, frame: &[u8]| {
        within(at.saturating_add(frame.len() as u64))?;
        let write_io = || -> std::io::Result<()> {
            let file = temp.as_file_mut();
            if at != written {
                file.seek(SeekFrom::Start(at))?;
                file.set_len(at)?;
                written = at;
                rehash = true;
            }
            file.write_all(frame)?;
            Ok(())
        };
        if let Err(e) = crate::store::blocking(write_io) {
            return Err(Refusal { code: Code::IO_FAILED, detail: e.to_string() });
        }
        if !rehash {
            hasher.update(frame);
        }
        written = at + frame.len() as u64;
        told(written, None);
        Ok(())
    };
    // Cl-1375: no whole-transfer 300 s `URL_LONGEST` cutoff; `tensorfs::fetch::get_link` already
    // bounds per-read silence (category a) and `URL_MOST` bounds size.
    match tensorfs::fetch::get_link(url, &mut |whole| within(whole).map(|()| told(0, Some(whole))), &mut sink).await {
        // A refusal's first sentence says it; the rest is for whoever reads the policy.
        Err(refused) => {
            let why = refused.detail.split(". ").next().unwrap_or_default();
            Err(why.strip_prefix(&format!("{}: ", tensorfs::fetch::shown(url))).unwrap_or(why).to_owned())
        }
        Ok(()) => {
            let sha256 = if rehash { String::new() } else { format!("sha256:{}", hex::encode(hasher.finalize())) };
            Ok(Fetched { temp, sha256, rehash })
        }
    }
}

/// Told how much of a link's file is here, and how long it is once that's known.
pub(crate) type Told<'a> = &'a (dyn Fn(u64, Option<u64>) + Sync);

/// SHA-256 hex digest of an empty (0-byte) file.
const EMPTY_SHA256_HEX: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// Whether `sha256` is strictly `"sha256:"` followed by 64 lowercase hex digits.
pub(super) fn valid_sha256(sha256: &str) -> bool {
    sha256
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Whether `ext` is empty or `.` followed by ASCII alphanumeric characters.
pub(super) fn valid_ext(ext: &str) -> bool {
    ext.is_empty()
        || ext
            .strip_prefix('.')
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// Validates that `file` is strictly `files/<64 lowercase hex>[.<alnum>]` with `Component::Normal` only.
pub(super) fn safe_file_path(dir: &Path, file: &str) -> Option<PathBuf> {
    let mut parts = Path::new(file).components();
    let Some(std::path::Component::Normal(first)) = parts.next() else { return None };
    let Some(std::path::Component::Normal(name)) = parts.next() else { return None };
    if first != FILES || parts.next().is_some() {
        return None;
    }
    let name = name.to_str()?;
    if name.is_empty() || name.starts_with('.') || name.contains(['/', '\\', '\0']) {
        return None;
    }
    let (hex, ext) = match name.split_once('.') {
        Some((hex, rest)) => (hex, format!(".{rest}")),
        None => (name, String::new()),
    };
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) || !valid_ext(&ext) {
        return None;
    }
    Some(dir.join(FILES).join(name))
}

/// Whether `at` exists and is a regular file (never a symlink or directory).
pub(super) fn is_regular_file(at: &Path) -> bool {
    std::fs::symlink_metadata(at).is_ok_and(|meta| meta.file_type().is_file())
}

/// Whether `at` is a valid, non-symlink CAS file (a 0-byte file is valid only for the empty SHA-256 digest).
pub(super) fn valid_cas_file(at: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(at) else { return false };
    if !meta.file_type().is_file() {
        return false;
    }
    if meta.len() == 0 {
        let hex = at.file_name().and_then(|n| n.to_str()).map(|n| n.split('.').next().unwrap_or_default());
        return hex == Some(EMPTY_SHA256_HEX);
    }
    true
}

/// Opens `path` without following symlinks and verifies it is a regular file.
pub(crate) fn open_regular(path: &Path) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    let file = durable::open_nofollow(path, &opts).map_err(|e| match e {
        platform::Error::Io { source, .. } => source,
        other => std::io::Error::other(other.to_string()),
    })?;
    if !file.metadata()?.file_type().is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file"));
    }
    Ok(file)
}

/// Flushes a staged `.part` file's data to disk before renaming it into place.
fn sync_part(part: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        struct RestoreReadOnly<'a>(&'a Path);
        impl Drop for RestoreReadOnly<'_> {
            fn drop(&mut self) {
                if let Ok(meta) = std::fs::symlink_metadata(self.0) {
                    let mut perms = meta.permissions();
                    perms.set_readonly(true);
                    let _ = std::fs::set_permissions(self.0, perms);
                }
            }
        }
        let mut _restore = None;
        let file = match std::fs::OpenOptions::new().read(true).write(true).open(part) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                if let Ok(meta) = std::fs::symlink_metadata(part)
                    && meta.permissions().readonly()
                {
                    let mut perms = meta.permissions();
                    #[allow(clippy::permissions_set_readonly_false)]
                    perms.set_readonly(false);
                    std::fs::set_permissions(part, perms)?;
                    _restore = Some(RestoreReadOnly(part));
                    std::fs::OpenOptions::new().read(true).write(true).open(part)?
                } else {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        };
        // Closed before its attribute is restored.
        let flushed = durable::ordered(&file);
        drop(file);
        flushed
    }
    #[cfg(not(windows))]
    {
        let file = match std::fs::OpenOptions::new().read(true).write(true).open(part) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => std::fs::File::open(part)?,
            Err(e) => return Err(e),
        };
        durable::ordered(&file)
    }
}

/// Whether `source` is a URL, not a path.
pub(crate) fn is_url(source: &str) -> bool {
    source.split_once("://").is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
}

/// `sha256` with no scheme.
pub(crate) fn hex_of(sha256: &str) -> &str {
    sha256.trim_start_matches("sha256:")
}

/// The hex prefix of `sha256` a box's `approved` names it by.
pub(crate) fn prefix_of(sha256: &str) -> &str {
    let hex = hex_of(sha256);
    &hex[..PREFIX.min(hex.len())]
}

/// `kind` when it is a picture, video or sound, with the field that names one. Err: why not.
fn media(kind: Option<infer::Type>) -> Result<(infer::Type, &'static str), String> {
    let field = |kind: &infer::Type| match kind.matcher_type() {
        MatcherType::Image => Some("image"),
        MatcherType::Video => Some("video"),
        MatcherType::Audio => Some("audio"),
        _ => None,
    };
    let kind = kind.ok_or("it isn't an image, video or sound file")?;
    let field = field(&kind).ok_or("it isn't an image, video or sound file")?;
    Ok((kind, field))
}

/// A file's path, given its extension.
fn file_named(sha256: &str, ext: &str) -> String {
    let ext = ext.to_ascii_lowercase();
    let suffix = if !ext.is_empty() && ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        format!(".{ext}")
    } else {
        String::new()
    };
    format!("{FILES}/{}{suffix}", hex_of(sha256))
}

/// A file's path: `files/<hex of sha256>.<the source's extension>`.
fn file_of(sha256: &str, source: &Path) -> String {
    let ext = source
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .filter(|e| !e.is_empty() && e.bytes().all(|b| b.is_ascii_alphanumeric()))
        .map(|e| format!(".{e}"))
        .unwrap_or_default();
    format!("{FILES}/{}{ext}", hex_of(sha256))
}

/// Each file at or under `path`, its sha256 and length. Symlinks and unreadable entries have no sha256.
fn hashed(path: &Path) -> Vec<(Option<String>, u64)> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => vec![(None, 0)],
        Ok(meta) if meta.file_type().is_dir() => match std::fs::read_dir(path) {
            Ok(entries) => entries.flat_map(|entry| entry.map_or_else(|_| vec![(None, 0)], |entry| hashed(&entry.path()))).collect(),
            Err(_) => vec![(None, 0)],
        },
        Ok(meta) if meta.file_type().is_file() => vec![(hash_regular(path).ok(), meta.len())],
        _ => vec![(None, 0)],
    }
}

/// A file in `files/` is named for its bytes: read-only, so that writing to it fails rather than make its name a lie.
pub(super) fn sealed(path: &Path) {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_file()
    {
        let mut permissions = meta.permissions();
        permissions.set_readonly(true);
        let _ = std::fs::set_permissions(path, permissions);
    }
}

/// Hashes a regular file without following symlinks.
pub(super) fn hash_regular(path: &Path) -> Result<String, Error> {
    let mut file = open_regular(path).map_err(|e| io_at(path, e))?;
    Ok(hash_reader(&mut file, path, || false)?.expect("nothing stops it"))
}

/// [`hash_regular`], given up as `stop` says so: None.
pub(super) fn hash_unless(path: &Path, stop: impl Fn() -> bool) -> Result<Option<String>, Error> {
    let mut file = open_regular(path).map_err(|e| io_at(path, e))?;
    hash_reader(&mut file, path, stop)
}

/// Each file `hash` read, for tests that count them.
#[cfg(test)]
pub(crate) static HASHED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(vec![]);

pub(crate) fn hash(path: &Path) -> Result<String, Error> {
    #[cfg(test)]
    HASHED.lock().unwrap().push(path.to_owned());
    let mut file = std::fs::File::open(path).map_err(|e| io_at(path, e))?;
    Ok(hash_reader(&mut file, path, || false)?.expect("nothing stops it"))
}

fn hash_reader(file: &mut std::fs::File, path: &Path, stop: impl Fn() -> bool) -> Result<Option<String>, Error> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    while !stop() {
        match file.read(&mut buffer).map_err(|e| io_at(path, e))? {
            0 => return Ok(Some(format!("sha256:{}", hex::encode(hasher.finalize())))),
            n => hasher.update(&buffer[..n]),
        }
    }
    Ok(None)
}

fn io(error: platform::Error) -> Error {
    if let platform::Error::Io { path, source, .. } = &error
        && durable::held(source)
    {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |name| name.to_string_lossy().into_owned());
        return Error::new(Kind::Unavailable, "file_held", format!("{name} is open in another program.")).remedy("Close it, then save again.");
    }
    Error::new(Kind::Unavailable, "project_io", error.to_string())
}

fn io_at(path: &Path, error: std::io::Error) -> Error {
    Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't access {}: {error}.", path.display()))
}

/// Whether two lists of a document's heads name the same ones.
fn same_heads(a: &[String], b: &[String]) -> bool {
    a.iter().collect::<std::collections::BTreeSet<_>>() == b.iter().collect::<std::collections::BTreeSet<_>>()
}

#[cfg(test)]
mod audit_tests {
    use super::*;

    fn init_project(dir: &Path) -> Folder {
        let db_path = dir.join(db::DB);
        db::create(&db_path, &db::Stored::default(), &[], &[]).unwrap();
        db::set_identity(&mut db::open(&db_path).unwrap(), &db_path, "audit-test-id", "Audit Test", None).unwrap();
        Folder::at(dir)
    }

    /// An earlier Calcifer left an answer in the log, and the disk still refuses to have that written anew: the answer isn't given again, and
    /// the project says why. Opened once the disk takes it, it is.
    #[cfg(unix)]
    #[test]
    fn an_answer_that_an_earlier_calcifer_left_waits_for_the_disk() {
        use std::os::unix::fs::PermissionsExt as _;
        if rustix::process::geteuid().is_root() {
            return eprintln!("skipped: root writes to every folder");
        }
        let (dir, left) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let folder = init_project(dir.path());
        folder.keep_answer("key", "asked", 200, "application/json", b"{}").unwrap();
        for name in ["project.db", "project.db-wal", "project.db-shm"] {
            std::fs::copy(dir.path().join(name), left.path().join(name)).unwrap();
        }
        // No new file in it, as on a full disk.
        let mode = |mode| std::fs::set_permissions(left.path(), std::fs::Permissions::from_mode(mode)).unwrap();
        mode(0o555);
        let folder = Folder::at(left.path());
        assert!(folder.keyed("key").unwrap().is_some());
        assert_eq!(folder.settled().unwrap_err().code, DISK_FAILED);
        assert_eq!(folder.refusal().unwrap().code, DISK_FAILED);
        mode(0o755);
        assert_eq!(folder.settled().unwrap_err().code, DISK_FAILED);
        folder.close_connections(false, Instant::now()).unwrap();
        folder.settled().unwrap();
        assert!(folder.refusal().is_none() && folder.keyed("key").unwrap().is_some());
        folder.keep_answer("other", "asked", 200, "application/json", b"{}").unwrap();
    }

    /// Another connection's write beside the document (its log folded in, a key kept) leaves the decoded one held; one of the document
    /// doesn't, and nor does a lock.
    #[test]
    fn a_reread_decodes_the_document_again_only_when_it_moved() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        let loads = || folder.held().unwrap().as_ref().unwrap().loads;
        let (doc, first) = (folder.loaded().unwrap(), loads());
        let mut other = db::open(&folder.db()).unwrap();
        db::set_meta(&other, &folder.db(), "beside", Some("1")).unwrap();
        assert_eq!(loads(), first + 1);
        assert!(Arc::ptr_eq(&folder.loaded().unwrap(), &doc));
        db::set_identity(&mut other, &folder.db(), "audit-test-id", "Renamed", None).unwrap();
        assert_eq!(folder.loaded().unwrap().identity().unwrap().1, "Renamed");
        drop(other);
        // A lock closes it, and nothing of the document stays, nor comes back with the next read.
        folder.close_connections(true, Instant::now() + std::time::Duration::from_secs(5)).unwrap();
        assert!(folder.shared.held.lock().is_none());
        assert!(folder.held().unwrap().as_ref().unwrap().stored.crdt.is_none());
    }

    #[test]
    fn path_validation_rejects_traversal_and_invalid_digests_and_extensions() {
        let dir = tempfile::tempdir().unwrap();
        let folder = Folder::at(dir.path());
        let good_hex = "a".repeat(64);
        let good_sha = format!("sha256:{good_hex}");

        assert!(valid_sha256(&good_sha));
        assert!(!valid_sha256("sha256:../../.ssh/id_rsa"));
        assert!(!valid_sha256(&format!("sha256:{}", "A".repeat(64))));
        assert!(!valid_sha256("sha256:abcd"));
        assert!(!valid_sha256(&good_hex));

        assert!(valid_ext(""));
        assert!(valid_ext(".png"));
        assert!(valid_ext(".mp4"));
        assert!(!valid_ext(".png/../../x"));
        assert!(!valid_ext(".."));
        assert!(!valid_ext("."));
        assert!(!valid_ext(".foo-bar"));

        assert_eq!(folder.path(&format!("files/{good_hex}.png")), Some(dir.path().join("files").join(format!("{good_hex}.png"))));
        assert_eq!(folder.path(&format!("files/{good_hex}")), Some(dir.path().join("files").join(&good_hex)));
        assert!(folder.path("../outside.txt").is_none());
        assert!(folder.path("files/../../outside.txt").is_none());
        assert!(folder.path("/etc/passwd").is_none());
        assert!(folder.path(&format!("files/.{good_hex}.part")).is_none());
        assert!(folder.path("files/not-a-hash.txt").is_none());
    }

    #[test]
    fn db_read_takes_no_traversal_sha256_or_ext_from_lock_files() {
        let dir = tempfile::tempdir().unwrap();
        let _folder = init_project(dir.path());
        let db_path = dir.path().join(db::DB);
        let conn = rusqlite::Connection::open(&db_path).unwrap();

        // A crafted traversal sha256 in lock_files names no file here.
        conn.execute(
            "INSERT INTO lock_files (sha256, record) VALUES (?1, ?2)",
            rusqlite::params!["sha256:../../.ssh/id_rsa", r#"{"ext":".txt"}"#],
        )
        .unwrap();
        assert!(db::read(&conn, &db_path, None).unwrap().1.lock.files.is_empty());

        // Replace with a valid sha256 but crafted traversal ext.
        conn.execute("DELETE FROM lock_files", []).unwrap();
        let valid_sha = format!("sha256:{}", "b".repeat(64));
        conn.execute(
            "INSERT INTO lock_files (sha256, record) VALUES (?1, ?2)",
            rusqlite::params![valid_sha, r#"{"ext":"/../../secret"}"#],
        )
        .unwrap();
        assert_eq!(db::read(&conn, &db_path, None).unwrap().1.lock.files[&valid_sha].ext, "");
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_in_files_and_runs_are_rejected() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let outside = dir.path().join("secret.txt");
        std::fs::write(&outside, b"top-secret").unwrap();

        let project_dir = dir.path().join("proj");
        std::fs::create_dir_all(project_dir.join(FILES)).unwrap();
        let folder = init_project(&project_dir);

        let hex = "c".repeat(64);
        let link_name = format!("{hex}.txt");
        let link_path = project_dir.join(FILES).join(&link_name);
        symlink(&outside, &link_path).unwrap();

        // `fill` must not register symlinks as present files.
        let mut lock = Lock::default();
        folder.fill(&mut lock, &BTreeMap::new());
        assert!(!lock.files.contains_key(&format!("sha256:{hex}")));

        // `file_exists`, `open_regular`, `words`, and `hashed` must all reject the symlink.
        let rel = format!("{FILES}/{link_name}");
        assert!(!folder.file_exists(&rel));
        assert!(open_regular(&link_path).is_err());
        let file = File { sha256: format!("sha256:{hex}"), path: rel, here: true, ..Default::default() };
        assert!(words(&project_dir, &file).is_none());
        assert_eq!(hashed(&link_path), vec![(None, 0)]);
    }

    #[test]
    fn store_cleans_part_on_error_and_self_heals_zero_byte_corrupt_cas_file() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        let payload = b"hello crash-safe cas";
        let sha256 = format!("sha256:{}", hex::encode(Sha256::digest(payload)));
        let rel = file_named(&sha256, "bin");
        let at = folder.path(&rel).unwrap();
        let part = dir.path().join(FILES).join(format!(".{}.part", at.file_name().unwrap().to_string_lossy()));

        // Failed write must clean up its `.part` file.
        let err = folder.store(&rel, |p| {
            std::fs::write(p, b"partial")?;
            Err(std::io::Error::other("simulated crash"))
        });
        assert!(err.is_err());
        assert!(!part.exists(), "failed store must remove .part file");
        assert!(!at.exists());

        // Simulate a 0-byte read-only corrupt file left behind by power loss for a non-empty digest.
        std::fs::create_dir_all(dir.path().join(FILES)).unwrap();
        std::fs::write(&at, b"").unwrap();
        sealed(&at);
        assert!(!valid_cas_file(&at), "0-byte file for non-empty digest must be treated as corrupt");
        assert!(!folder.file_exists(&rel));

        // Re-storing must overwrite the corrupt 0-byte file cleanly.
        let wrote = folder.store(&rel, |p| std::fs::write(p, payload)).unwrap();
        assert!(wrote, "store must overwrite corrupt 0-byte file");
        assert_eq!(std::fs::read(&at).unwrap(), payload);
        assert!(valid_cas_file(&at));

        // A 0-byte file whose digest IS the empty SHA-256 must be accepted and not rewritten.
        let empty_rel = format!("{FILES}/{EMPTY_SHA256_HEX}.bin");
        let empty_at = folder.path(&empty_rel).unwrap();
        let wrote = folder.store(&empty_rel, |p| std::fs::write(p, b"")).unwrap();
        assert!(wrote);
        assert!(valid_cas_file(&empty_at));
        let wrote_again = folder.store(&empty_rel, |p| std::fs::write(p, b"should-not-run")).unwrap();
        assert!(!wrote_again);

        // Hard-linking a sealed read-only source into `.part` must flush and commit cleanly.
        let ro_payload = b"readonly-hardlink-cas";
        let ro_src = dir.path().join("ro-source.bin");
        std::fs::write(&ro_src, ro_payload).unwrap();
        sealed(&ro_src);
        let ro_sha = format!("sha256:{}", hex::encode(Sha256::digest(ro_payload)));
        let ro_rel = file_named(&ro_sha, "bin");
        let ro_at = folder.path(&ro_rel).unwrap();
        let wrote = folder
            .store(&ro_rel, |p| std::fs::hard_link(&ro_src, p).or_else(|_| std::fs::copy(&ro_src, p).map(drop)))
            .unwrap();
        assert!(wrote);
        assert_eq!(std::fs::read(&ro_at).unwrap(), ro_payload);
    }

    /// A file that comes from its machine changes no document, and takes its row away.
    #[test]
    fn a_version_from_before_a_file_came_is_the_older() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("film");
        std::fs::create_dir(&root).unwrap();
        let folder = init_project(&root);
        let landed = dir.path().join("landed.txt");
        std::fs::write(&landed, b"what the render made").unwrap();
        let sha = hash(&landed).unwrap();
        folder.update_lock(|lock| {
            lock.asset_mut("shot", "text").versions.push(Version { number: 1, run: Some(7), files: Files::from([("text".into(), sha.clone())]), ..Default::default() });
        }).unwrap();
        folder.stays(&sha, "m1", 20, "text.txt").unwrap();
        let copied = |to: &str| {
            let to = dir.path().join(to);
            rusqlite::Connection::open(root.join("project.db")).unwrap().execute("VACUUM INTO ?1", [to.to_str().unwrap()]).unwrap();
            to
        };
        let before = copied("before.db");
        assert!(folder.adopt(&landed, &sha, RunFile { run: 7, function: "f".into(), output: "text".into(), sha256: sha.clone(), ..Default::default() }, None, true).unwrap().2.is_none());
        let after = copied("after.db");
        let newer = |one: &Path, other: &Path| crate::project::db::ProjectVersion::of(one).unwrap().newer(crate::project::db::ProjectVersion::of(other).unwrap());
        assert!(newer(&after, &before) && !newer(&before, &after));
    }

    /// A file that isn't on the disk for good is named by nobody before it is: whoever gives the same bytes or finds it by its hash flushes it,
    /// and is refused if the disk refuses.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_that_is_not_sure_is_flushed_by_whoever_finds_it() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        let landed = dir.path().join("landed.txt");
        std::fs::write(&landed, "what a run made").unwrap();
        let sha256 = hash(&landed).unwrap();
        let made = RunFile { run: 7, function: "f".into(), output: "text".into(), sha256: sha256.clone(), ..Default::default() };
        let at = folder.adopt(&landed, &sha256, made, None, false).unwrap().0.unwrap();
        let path = at.strip_prefix(&folder.dir).unwrap().to_str().unwrap().to_owned();
        assert_eq!(folder.unsure().iter().collect::<Vec<_>>(), [&path], "its landing hasn't flushed it yet");
        let refuses = |mode| std::fs::set_permissions(&at, std::fs::Permissions::from_mode(mode)).unwrap();
        refuses(0o000);
        // Nothing is refused to root.
        if std::fs::File::open(&at).is_err() {
            assert!(super::super::keep_file(&folder, &sha256).await.is_err());
            assert!(folder.unsure().contains(&path), "the next one tries again");
        }
        refuses(0o444);
        assert!(super::super::keep_file(&folder, &sha256).await.is_ok());
        assert!(folder.unsure().is_empty());
        folder.unsure().insert(path);
        folder.flushed(&at);
        assert!(folder.unsure().is_empty());
    }

    /// Two runs made the same bytes. One lands its next revision, and what it replaces stays, as the other is still on its way with it.
    #[test]
    fn a_file_that_a_run_on_its_way_landed_stays() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        folder.update_walk(|walk| walk.walk.runs.extend([(7, None), (8, None)])).unwrap();
        let lands = |run: u64, said: &str| {
            let landed = dir.path().join("landed.txt");
            std::fs::write(&landed, said).unwrap();
            let sha256 = hash(&landed).unwrap();
            let made = RunFile { run, function: "f".into(), output: "text".into(), sha256: sha256.clone(), ..Default::default() };
            let (path, replaced, unlisted) = folder.adopt(&landed, &sha256, made, None, true).unwrap();
            assert!(unlisted.is_none());
            folder.drop_unused(&replaced).unwrap();
            path.unwrap()
        };
        let both = lands(7, "the same bytes");
        assert_eq!(lands(8, "the same bytes"), both);
        let next = lands(7, "the next revision");
        assert!(both.exists() && next.exists());
        // What's made of a file goes with it.
        let light = |of: &Path| dir.path().join(".thumbs").join(format!("{}-light.mp4", of.file_stem().unwrap().to_string_lossy()));
        std::fs::create_dir_all(dir.path().join(".thumbs")).unwrap();
        [&both, &next].map(|of| std::fs::write(light(of), b"its copy").unwrap());
        let last = lands(7, "the last revision");
        assert!(last.exists() && !next.exists() && !light(&next).exists() && light(&both).exists());
        // Only the last to let go of it takes it along.
        lands(8, "another revision");
        assert!(!both.exists() && !light(&both).exists() && last.exists());
    }

    #[test]
    fn transactional_drop_unused_and_sweep_plan_only_unlink_post_commit() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        let used_bytes = b"used-file-bytes";
        let dead_bytes = b"dead-file-bytes";
        let used_src = dir.path().join("used.txt");
        let dead_src = dir.path().join("dead.txt");
        std::fs::write(&used_src, used_bytes).unwrap();
        std::fs::write(&dead_src, dead_bytes).unwrap();

        let used_sha = folder.keep(&used_src).unwrap();
        let dead_sha = folder.keep(&dead_src).unwrap();
        let used_path = folder.path(&file_of(&used_sha, &used_src)).unwrap();
        let dead_path = folder.path(&file_of(&dead_sha, &dead_src)).unwrap();

        // Record only `used_sha` on a live asset version.
        folder
            .update_lock(|lock| {
                lock.asset_mut("shot", "text").versions.push(Version {
                    number: 1,
                    files: Files::from([("text".into(), used_sha.clone())]),
                    ..Default::default()
                });
            })
            .unwrap();

        // `drop_unused` must preserve the referenced file and delete the unreferenced one.
        folder.drop_unused(&[used_sha.clone(), dead_sha.clone()]).unwrap();
        assert!(used_path.exists());
        assert!(!dead_path.exists());

        // Stage another unreferenced file plus a stale `.part` and an active `.import-*.part`.
        let dead2_sha = folder.keep(&dead_src).unwrap();
        let stale_part = dir.path().join(FILES).join(format!(".{}.txt.part", hex_of(&dead2_sha)));
        let active_import = dir.path().join(FILES).join(".import-live.part");
        std::fs::write(&stale_part, b"stale").unwrap();
        std::fs::write(&active_import, b"downloading").unwrap();

        // Dry-run `sweep(..., false)` must report the file without deleting it.
        let named = BTreeSet::from([used_sha.clone()]);
        let recorded = BTreeSet::from([used_sha.clone(), dead2_sha.clone()]);
        let (dry_files, _, _, _) = folder.sweep(&named, &recorded, false).unwrap();
        assert_eq!(dry_files, 1);
        assert!(dead_path.exists());

        // `plan_sweep` must NOT touch disk before `apply_sweep` runs.
        let ((files, _, _, _), plan) = folder.plan_sweep(&named, &recorded, true).unwrap();
        assert_eq!(files, 1);
        assert!(dead_path.exists(), "plan_sweep must not unlink before commit");
        assert!(stale_part.exists(), "plan_sweep must not unlink stale .part before commit");

        folder.apply_sweep(&plan);
        assert!(!dead_path.exists());
        assert!(!stale_part.exists(), "stale .part must be pruned by apply_sweep");
        assert!(active_import.exists(), "active .import-*.part must not be pruned");
        assert!(used_path.exists());
    }

    #[test]
    fn version_routed_provenance_round_trips_and_omits_when_none() {
        let plain = Version {
            number: 1,
            tool: Some("flux-2/image@0.1.0".into()),
            ..Default::default()
        };
        let plain_json: serde_json::Value = serde_json::to_value(&plain).unwrap();
        assert!(plain_json.get("routed").is_none());

        let routed = api::calcifer::project::AutoRouteProvenance {
            router_model: Some("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1".into()),
            tool: "sdxl/image".into(),
            checkpoint: Some("crody/nova-anime-xl".into()),
            loras: vec![api::calcifer::project::AutoRouteLora {
                model: "studio/ink-lora".into(),
                strength: Some(0.8),
            }],
            params: BTreeMap::from([("aspect_ratio".into(), serde_json::json!("16:9"))]),
            prompt: "masterpiece, best quality, ranger, ink_lines".into(),
            negative_prompt: Some("worst quality, blurry".into()),
            rationale: Some("Selected anime SDXL checkpoint with ink LoRA.".into()),
            better: None,
            warnings: vec![],
        };
        let auto_ver = Version {
            number: 2,
            tool: Some("_/sdxl/image@0.5.0".into()),
            routed: Some(routed.clone()),
            ..Default::default()
        };
        let bytes = serde_json::to_vec(&auto_ver).unwrap();
        let decoded: Version = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded.routed, Some(routed));
    }

    #[test]
    fn ephemeral_journal_writes_skip_fsync_and_act_readers_never_wait_on_flush_cl1437() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());

        // First durable journal write opens the WAL writer connection and performs one sync.
        folder
            .journal_write(|tx| {
                tx.execute(
                    "INSERT INTO project_view(singleton,document) VALUES(1,?1) ON CONFLICT(singleton) DO UPDATE SET document=excluded.document",
                    [r#"{"viewport":{"x":0,"y":0,"zoom":1}}"#],
                )?;
                Ok(())
            })
            .unwrap();
        let syncs_after_durable = folder.durable().sync_count();
        assert_eq!(syncs_after_durable, 1, "durable journal_write must fsync");

        // Hold `durable.flushed` to simulate a stalled encrypted-FUSE `fdatasync`.
        let flush_held = folder.durable().lock_flushed();

        // Ephemeral writes (PATCH /view, POST .../seen) must commit immediately without fsync
        // and be immediately visible to readers.
        folder
            .journal_write_ephemeral(|tx| {
                tx.execute(
                    "INSERT INTO project_view(singleton,document) VALUES(1,?1) ON CONFLICT(singleton) DO UPDATE SET document=excluded.document",
                    [r#"{"viewport":{"x":42,"y":99,"zoom":2.5}}"#],
                )?;
                Ok(())
            })
            .unwrap();
        assert_eq!(
            folder.durable().sync_count(),
            syncs_after_durable,
            "journal_write_ephemeral must not trigger fdatasync"
        );
        let view_doc: String = folder
            .journal_read(|conn| {
                Ok(conn.query_row("SELECT document FROM project_view WHERE singleton=1", [], |row| row.get(0))?)
            })
            .unwrap();
        assert_eq!(view_doc, r#"{"viewport":{"x":42,"y":99,"zoom":2.5}}"#);

        // A durable `Folder::act` (`edit`) must publish `held` and release BOTH `held` and
        // `writing` before waiting on `durable.wait`, so concurrent readers and ephemeral writes
        // never freeze behind `fdatasync`.
        let edit_dir = dir.path().to_path_buf();
        let act_thread = std::thread::spawn(move || {
            Folder::at(&edit_dir)
                .edit(|written| {
                    written.head.push(("note".into(), serde_json::json!("published-before-fsync")));
                    Ok(())
                })
                .unwrap();
        });

        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let written = folder.written().unwrap();
            if written.head.iter().any(|(k, v)| k == "note" && v == "published-before-fsync") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Folder::written reader stalled while act waited on fdatasync"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // While `act_thread` is still blocked on `flush_held`, `writing` is already free so an
        // ephemeral UI write succeeds immediately.
        folder
            .journal_write_ephemeral(|tx| {
                tx.execute(
                    "INSERT OR IGNORE INTO project_unseen(project,box,number) VALUES(?1,?2,?3)",
                    rusqlite::params!["audit-test-id", "box-1", 1u32],
                )?;
                Ok(())
            })
            .unwrap();
        assert_eq!(folder.durable().sync_count(), syncs_after_durable);

        // Releasing the flush lock lets `act_thread` finish its durable fsync and return.
        drop(flush_held);
        act_thread.join().unwrap();
        assert!(
            folder.durable().sync_count() > syncs_after_durable,
            "durable Folder::act must complete fdatasync before returning"
        );
    }

    /// While the disk holds up a save's COMMIT, each read answers as it was before, and none reads the project again. Once it's through, all have
    /// it. One that fails leaves the project as it was, and what another program saves then is read (cl-1906).
    #[test]
    fn reads_go_on_while_a_commit_waits_for_the_disk() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        let has = |folder: &Folder, key: &str| folder.written().unwrap().head.iter().any(|(had, _)| had == key);
        let loads = |folder: &Folder| folder.held().unwrap().as_ref().unwrap().loads;
        folder.edit(|written| { written.head.push(("first".into(), serde_json::json!(true))); Ok(()) }).unwrap();
        let before = loads(&folder);

        let stuck = folder.stuck();
        let (told, hears) = std::sync::mpsc::channel();
        let at = dir.path().to_path_buf();
        std::thread::spawn(move || {
            let folder = Folder::at(&at);
            folder.lock().unwrap();
            folder.director_turns("box").unwrap();
            folder.journal_read(|_| Ok(())).unwrap();
            told.send((has(&folder, "first"), has(&folder, "stuck"))).unwrap();
        });
        assert_eq!(hears.recv_timeout(std::time::Duration::from_secs(30)).expect("the reads wait for the disk"), (true, false));
        assert!(stuck.waits());
        drop(stuck);
        assert!(has(&folder, "stuck") && loads(&folder) == before);

        folder.shared.writing.lock().as_mut().unwrap().commit_hook(Some(|| true)).unwrap();
        folder.edit(|written| { written.head.push(("refused".into(), serde_json::json!(true))); Ok(()) }).unwrap_err();
        assert!(!has(&folder, "refused") && loads(&folder) == before);
        db::open(&folder.db()).unwrap().execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('of-another', '1')", []).unwrap();
        assert!(loads(&folder) > before);
    }

    /// Saves that follow each other closely outrun each checkpoint beside them, and somebody always reads: the WAL still begins again
    /// (cl-1657).
    #[test]
    fn a_wal_stays_short_while_saves_follow_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let folder = init_project(dir.path());
        let save = |n: usize| {
            let document = format!(r#"{{"of":"{}"}}"#, format!("{n:08}").repeat(50_000)); // every page of it changes
            let write = "INSERT INTO project_view(singleton,document) VALUES(1,?1) ON CONFLICT(singleton) DO UPDATE SET document=excluded.document";
            folder.journal_write(|tx| Ok(tx.execute(write, [&document])?)).unwrap();
            std::fs::metadata(dir.path().join("project.db-wal")).unwrap().len()
        };
        let saved = std::sync::atomic::AtomicBool::new(false);
        let longest = std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| while !saved.load(std::sync::atomic::Ordering::Relaxed) {
                    let reader = db::connect(&folder.db(), true).unwrap();
                    let tx = reader.unchecked_transaction().unwrap();
                    tx.query_row("SELECT length(document) FROM project_view", [], |_| Ok(())).ok();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                });
            }
            let savers = [0, 1, 2, 3].map(|own| scope.spawn(move || (0..375).map(|n| save(4 * n + own)).max().unwrap()));
            let longest = savers.map(|saver| saver.join());
            saved.store(true, std::sync::atomic::Ordering::Relaxed);
            longest.map(Result::unwrap).into_iter().max().unwrap()
        });
        assert!(longest < 150_000_000, "600 MB written, and the WAL had {} MB", longest / 1_000_000);
    }
}
