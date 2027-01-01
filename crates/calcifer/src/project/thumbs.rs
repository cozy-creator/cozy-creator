//! `GET|HEAD /v1/projects/{id}/thumbs/{sha256}?w=&strip=&preview=&wave=&light=&at=`: a small picture of a project's file, by Calcifer's own ffmpeg: a
//! picture with its alpha, a video's poster, a strip of its frames side by side or its preview, a sound's waveform or a video's. Each is kept
//! in its project, in `.thumbs/` beside `files/` (an encrypted project's inside its encrypted store), named by hash, size and strip, so it
//! never changes. What the canvas draws of a file (a picture, a video's poster and its preview) is made as the file lands (cl-982; Paul,
//! 11-13: "all thumbnails should be generated ahead of time, and stored in the project"). A request only reads: one not made yet is drawn
//! next, in the background, and answered `202 thumb_pending` at once, and the `thumb` event tells the project's pages when it's made. So no
//! request, and none of a browser's six connections to Calcifer, waits on ffmpeg. A take's file still on its way here is answered the same
//! (cl-1108): it's drawn as it lands.
use std::{
    collections::{HashMap, HashSet, VecDeque},
    ffi::OsString,
    path::{Path as FsPath, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use api::error::{Error, Kind};
use serde::Deserialize;
use tokio::sync::{Notify, Semaphore};
use tracing::warn;

use super::{RunOwner, folder, host::Host, media_type, tools};
use crate::{
    store::RunJournal,
    api::{Api, Refusal},
    tools::Media,
};

/// The ffmpegs a project's files may have going at once, for this and for measuring.
pub(super) static FFMPEGS: Semaphore = Semaphore::const_new(2);
type Line = LazyLock<(Mutex<Queue>, Notify)>;
/// What's to be drawn: what a page waits on first, then what landed.
static QUEUE: Line = LazyLock::new(Default::default);
/// The light copies to be made, one after the other (`light`): each takes minutes, and holds up no picture.
static COPIES: Line = LazyLock::new(Default::default);

/// Where a project keeps its thumbnails, beside `files/`.
pub(super) const STORE: &str = ".thumbs";
/// What the canvas draws of a picture or a video at rest, and what every list of them does: a box (240 CSS px) at 100% on a screen of
/// twice the density. Drawn wider, a picture is its own file.
const PICTURE: u32 = 512;
const WIDEST: u32 = 2048;
const MOST_FRAMES: u32 = 32;
/// How many are drawn at once, each from a task of its own.
const DRAWERS: usize = 2;
const WAVE_COLOR: &str = "#9aa4b2";
/// Where a poster may come from, through a video, as media-worker samples them.
const POSTER_AT: [f64; 5] = [0.2, 0.35, 0.5, 0.65, 0.8];
/// The spread of a frame's luma, 0 to 255, under which it is black or flat (media-worker's).
const FLAT: f64 = 12.0;
/// The one row of a video's frames that the page asks for, on a timeline and under a pointer on a box (its `ROW_FRAMES`, `ROW_WIDTH`):
/// how many, and how wide each is.
const ROW: (u32, u32) = (16, 256);
/// The ending of the empty file that says a video needs no light copy.
const PLAYS: &str = "plays";
/// What the name of a light copy that isn't finished goes on with.
const UNFINISHED: &str = ".unfinished-";
/// How long a preview lasts, and its longer side.
const PREVIEW_S: f64 = 3.0;
const PREVIEW_SIDE: u32 = 480;

#[derive(Deserialize)]
pub(super) struct Asked {
    /// How wide it is, a strip's frames each: never wider than the file. Held to 16 to 2048; none, what the canvas draws.
    w: Option<u32>,
    /// How many frames of a video, side by side. Held to 1 to 32.
    strip: Option<u32>,
    /// A video's brief preview or an audio file's browser-playable copy.
    #[serde(default)]
    preview: bool,
    /// A video's sound as a waveform: none if it has no sound.
    #[serde(default)]
    wave: bool,
    /// A video's light copy, for the Timeline's player (`light`): `204` if the file itself plays well.
    #[serde(default)]
    light: bool,
    /// A video's picture at this second, as large as the video and never kept: what a person takes from it, where the page shows a copy.
    at: Option<f64>,
    /// A media element's request: each `Range` answer at most a megabyte (`files::Asked`, cl-1220).
    #[serde(default)]
    pieces: bool,
}

/// What to draw of one file.
#[derive(Clone)]
struct Drawing {
    /// Its project, as registered: an encrypted one's root, never the view it's read through now, which a lock and an unlock replace.
    root: PathBuf,
    /// The file, under `root`.
    source: PathBuf,
    sha256: String,
    field: &'static str,
    /// How long it lasts, when that is measured.
    seconds: f64,
    width: u32,
    frames: u32,
    preview: bool,
    wave: bool,
    /// An orbit's: its poster and preview start at its front, frame 0, the picture it turns from (cl-1131).
    front: bool,
    /// Its light copy.
    light: Option<Light>,
}

#[derive(Clone)]
struct Light {
    /// Whose file it is, as the queue names it.
    asset: String,
    /// A run made it.
    ours: bool,
}

impl Drawing {
    fn name(&self) -> String {
        let hex = folder::hex_of(&self.sha256).to_ascii_lowercase();
        let front = if self.front { "-front" } else { "" };
        if self.light.is_some() { return format!("{hex}-light") }
        match (self.preview, self.field, self.frames) {
            (true, "audio", _) => format!("{hex}-audio-playback"),
            (true, ..) => format!("{hex}-preview{front}"),
            _ if self.wave => format!("{hex}-{}-wave", self.width),
            (false, "video", 0) => format!("{hex}-{}-poster{front}", self.width),
            _ => format!("{hex}-{}-{}", self.width, self.frames),
        }
    }

    /// Its store and name: what it's queued under.
    fn key(&self) -> String {
        format!("{}\0{}", self.root.display(), self.name())
    }

    fn line(&self) -> &'static Line {
        if self.light.is_some() { &COPIES } else { &QUEUE }
    }
}

#[derive(Default)]
struct Queue {
    /// Each in its turn; one asked again by a page goes first again, and its later place is passed over.
    jobs: VecDeque<Drawing>,
    /// What's queued, by key: whether it's being drawn.
    held: HashMap<String, bool>,
    /// What ffmpeg couldn't draw, for as long as this Calcifer runs: asked again, it's refused, not drawn again.
    failed: HashSet<String>,
    /// By project: what waits for a lock queued on it, or holding it, to let go. Drawn then, or forgotten if it locked: no drawer waits
    /// on one project's lock, so the others' thumbnails go on (cl-1025).
    waiting: HashMap<PathBuf, Vec<Drawing>>,
}

pub(super) async fn thumb(
    State(api): State<Arc<Api>>,
    Path((id, named)): Path<(String, String)>,
    Query(asked): Query<Asked>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let folder = &project.folder;
    let hex = folder::hex_of(&named).to_ascii_lowercase();
    let here = {
        let lock = folder.lock().map_err(Refusal)?;
        lock.files
            .get(&format!("sha256:{hex}"))
            .and_then(|file| {
                let path = folder.path(&file.path).filter(|at| std::fs::symlink_metadata(at).is_ok_and(|meta| meta.file_type().is_file()))?;
                Some((file.field(), file.lasts_ms() as f64 / 1000.0, path, lock.turns(&file.sha256), (asked.light && file.field() == "video").then(|| Light::of(&lock, &file.sha256))))
            })
    };
    let Some((field, seconds, source, turns, light)) = here else {
        // A take's file still on its way here, its run ended on its machine (cl-1108): not drawn yet, as one being drawn isn't. It's
        // drawn as it lands, and the `thumb` event says so.
        let digest = format!("sha256:{hex}");
        // Its journal read waits its turn on the project: refused there (a lock has it), it's refused here.
        let owed = RunOwner::of(&project, &api.calcifer).store().and_then(|store| store.owes_file(&digest));
        if let Err(crate::store::StoreError::Locked(code)) = &owed && code == "project_locked" {
            return Err(Refusal(Error::new(Kind::Conflict, "project_locked", "the project is locked").next("cozy vault unlock")));
        }
        if owed.unwrap_or(false) {
            return Ok(pending());
        }
        return Err(Refusal(Error::new(Kind::NotFound, "file_missing", format!("This project has no file {named}."))));
    };
    // What ffmpeg draws: a picture, a video and a sound. A text tool's answer is none, refused at once rather than drawn and failed.
    if !matches!(field, "image" | "video" | "audio") {
        return Err(Refusal(Error::new(Kind::Validation, "thumb_unsupported", format!("{named} is {field}, and Cozy makes thumbnails only of pictures, videos and sounds."))));
    }
    if let Some(at) = asked.at.filter(|at| field == "video" && at.is_finite()) {
        return taken(&api, &project.root, source, at).await.map_err(Refusal);
    }
    let preview = asked.preview && matches!(field, "video" | "audio");
    let wave = asked.wave && field == "video" && !preview;
    let frames = asked.strip.filter(|_| field == "video" && !preview && !wave).map_or(0, |n| n.clamp(1, MOST_FRAMES));
    let private = super::vault::encrypted(&project.root);
    let source = super::vault::logical(&source);
    let width = asked.w.unwrap_or(PICTURE).clamp(16, WIDEST);
    let front = turns && field == "video";
    let drawing = Drawing { root: project.root.clone(), source, sha256: format!("sha256:{hex}"), field, seconds, width, frames, preview, wave, front, light };
    let name = drawing.name();
    let Some(at) = kept(&folder.dir.join(STORE), &name) else {
        // Drawn next: `202 thumb_pending` now, which is no picture and no error, and the page hears `thumb` when it's there.
        if ask(drawing, true) {
            return Ok(pending());
        }
        let mut failed = Refusal(Error::new(Kind::Validation, "thumb_failed", "ffmpeg can't make a thumbnail of this file.")).into_response();
        failed.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return Ok(failed);
    };
    if at.extension().is_some_and(|ext| ext == PLAYS) {
        return Ok((StatusCode::NO_CONTENT, [(header::CACHE_CONTROL, HeaderValue::from_static("no-store"))]).into_response());
    }
    let unreadable = |e: std::io::Error| Refusal(Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't read {}: {e}.", at.display())));
    let opened = std::fs::File::open(&at).map_err(unreadable)?;
    let len = opened.metadata().map_err(unreadable)?.len();
    let mut response = crate::files::send(opened, len, media_type(&at), &format!("\"{name}\""), &headers, asked.pieces).map_err(unreadable)?;
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(if private { "private, no-store" } else { crate::files::IMMUTABLE }));
    Ok(response)
}

/// The picture that a player of `source` shows at second `at`, as it looks there.
async fn taken(api: &Arc<Api>, root: &FsPath, source: PathBuf, at: f64) -> Result<Response, Error> {
    let (ffmpeg, ffprobe) = Host::new(api).ffmpeg().await?;
    let access = super::vault::admit_root(root).await?;
    let (dir, source) = (super::vault::resolve_path(root)?.join(STORE), super::vault::resolve_path(&source)?);
    let png = tokio::task::spawn_blocking(move || {
        let _access = access.here();
        let failed = |why: String| Error::new(Kind::Validation, "frame_missing", format!("Cozy couldn't take a picture from this video: {why}."));
        let (from, looks) = super::light::shown(&ffprobe, &source, at).map_err(failed)?;
        // By its file, so it goes with that, whatever becomes of Cozy meanwhile.
        let called = format!("{}-frame", source.file_stem().unwrap_or_default().to_string_lossy());
        let dir = crate::private_io::place(&dir)?;
        let take = |look: &String| tools::frame(&ffmpeg, &source, Some(from), Some(look), (&dir, &called));
        let (picture, _) = take(&looks[0]).or_else(|why| looks.get(1).map_or(Err(why), take))?;
        std::fs::read(picture.path()).map_err(|e| failed(e.to_string()))
    })
    .await
    .map_err(|e| Error::internal("thumb_failed", e.to_string()))??;
    Ok(([(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "private, no-store")], png).into_response())
}

/// `202 Accepted`, `thumb_pending`: a thumbnail not there yet, which the page waits for, its `thumb` event or a while, as no error.
fn pending() -> Response {
    let mut pending = Refusal(Error::new(Kind::NotFound, "thumb_pending", "Cozy is still making this thumbnail. The thumb event says when it's ready.")).into_response();
    *pending.status_mut() = StatusCode::ACCEPTED;
    pending.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    pending
}

/// A file that just landed at `source` (`<project>/files/<hex>.<ext>`), measured as a `field`: newly landed images jump to the front of
/// the queue ahead of background backlog; videos follow after what pages wait on. `front`: an orbit's.
pub(super) fn landed(source: PathBuf, sha256: &str, field: &str, seconds: f64, front: bool) {
    let source = super::vault::logical(&source);
    let Some(root) = source.parent().and_then(FsPath::parent).map(FsPath::to_owned) else { return };
    let field = match field {
        "image" => "image",
        "video" => "video",
        _ => return,
    };
    let sha256 = format!("sha256:{}", folder::hex_of(sha256).to_ascii_lowercase());
    let picture = Drawing { root, source, sha256, field, seconds, width: PICTURE, frames: 0, preview: false, wave: false, front: front && field == "video", light: None };
    // Its frames before its preview: a timeline shows them at once, and a preview waits for a pointer.
    let more = (field == "video").then(|| [Drawing { width: ROW.1, frames: ROW.0, ..picture.clone() }, Drawing { width: 0, preview: true, ..picture.clone() }]);
    ask(picture, field == "image");
    more.into_iter().flatten().for_each(|drawing| {
        ask(drawing, false);
    });
}

/// `drawing` queued, `first` when a page waits on it. False: ffmpeg couldn't draw it.
fn ask(drawing: Drawing, first: bool) -> bool {
    let (key, line) = (drawing.key(), drawing.line());
    let mut queue = line.0.lock().expect("thumbnail queue");
    if queue.failed.contains(&key) {
        return false;
    }
    match queue.held.get(&key) {
        Some(true) => return true,
        Some(false) if !first => return true,
        _ => {}
    }
    queue.held.insert(key, false);
    match first {
        true => queue.jobs.push_front(drawing),
        false => queue.jobs.push_back(drawing),
    }
    drop(queue);
    line.1.notify_one();
    true
}

/// The next to draw, marked as being drawn.
fn next(line: &Line) -> Option<Drawing> {
    let mut queue = line.0.lock().expect("thumbnail queue");
    while let Some(drawing) = queue.jobs.pop_front() {
        let key = drawing.key();
        if queue.held.get(&key) == Some(&false) {
            queue.held.insert(key, true);
            return Some(drawing);
        }
    }
    None
}

/// Draws what's queued, `DRAWERS` at a time, and tells each project's pages of each it drew, or couldn't. What Calcifer kept before
/// thumbnails and clips were kept in their projects goes.
pub(crate) fn previews(api: Arc<Api>) {
    let home = api.machines.hubs.home();
    let old = [home.cache_dir(), home.root().join("cache")].into_iter().flat_map(|cache| ["thumbs", "clips"].map(|made| cache.join(made))).collect::<Vec<_>>();
    tokio::task::spawn_blocking(move || old.into_iter().for_each(|made| drop(std::fs::remove_dir_all(made))));
    for line in std::iter::repeat_n(&QUEUE, DRAWERS).chain([&COPIES]) {
        let api = api.clone();
        tokio::spawn(async move {
            loop {
                let Some(drawing) = next(line) else {
                    line.1.notified().await;
                    continue;
                };
                let (key, root, sha256) = (drawing.key(), drawing.root.clone(), drawing.sha256.clone());
                let made = match make(Host::new(&api), drawing.clone()).await {
                    Ok(Some(made)) => Ok(made),
                    Ok(None) => {
                        wait_for_project(drawing);
                        continue;
                    }
                    Err(error) => {
                        // Said, as a page only hears it failed (cl-1054: a Mac stored none, and nothing said why). Not an encrypted
                        // project's: what failed can name its files.
                        if !super::vault::encrypted(&root) && error.kind != Kind::Conflict { warn!("thumbnail {} not made: {}: {}", drawing.name(), error.code, error.message); }
                        Err(error)
                    }
                };
                {
                    let mut queue = line.0.lock().expect("thumbnail queue");
                    queue.held.remove(&key);
                    // What a lock or an unlock cut short, or no ffmpeg here yet, is drawn when it's asked again; what else failed isn't.
                    if made.as_ref().is_err_and(|error| !matches!(error.kind, Kind::Conflict | Kind::Unavailable)) {
                        queue.failed.insert(key);
                    }
                }
                crate::events::thumb(&super::project_id(&root), &sha256);
            }
        });
    }
}

/// `drawing`, set aside until its project's lock lets go: then queued first again, or forgotten if the project locked, as a lock or an
/// unlock forgets what it cut short (a page asks for it again). One waiter a project.
fn wait_for_project(drawing: Drawing) {
    let (root, line) = (drawing.root.clone(), drawing.line());
    let mut queue = line.0.lock().expect("thumbnail queue");
    let waiting = queue.waiting.entry(root.clone()).or_default();
    let first = waiting.is_empty();
    waiting.push(drawing);
    drop(queue);
    if !first {
        return;
    }
    tokio::spawn(async move {
        let open = super::vault::admit_root(&root).await.is_ok();
        let mut queue = line.0.lock().expect("thumbnail queue");
        for drawing in queue.waiting.remove(&root).unwrap_or_default() {
            let key = drawing.key();
            match open {
                true => {
                    queue.held.insert(key, false);
                    queue.jobs.push_front(drawing);
                }
                false => drop(queue.held.remove(&key)),
            }
        }
        drop(queue);
        line.1.notify_waiters();
    });
}

/// A moment's admission to `drawing`'s project, now or not at all: `None` while a lock waits for it or holds it, and the drawing waits
/// its turn on a task of its own (`wait_for_project`). Waiting here would hold up every other project's thumbnails behind one
/// project's lock (cl-1025). A plain project has that gate too: its storage can change.
fn admitted(drawing: &Drawing) -> Result<Option<super::vault::Read>, Error> {
    super::vault::try_admit_root(&drawing.root)
}

/// The thumbnail called `name` in `dir`, if it is there.
fn kept(dir: &FsPath, name: &str) -> Option<PathBuf> {
    ["webp", "png", "jpg", "mp4", "flac", PLAYS].iter().map(|ext| dir.join(format!("{name}.{ext}"))).find(|at| at.is_file())
}

/// An encrypted project keeps its thumbnails and clips inside its store. What lies in its folder `root` instead goes: they're made again there.
/// Only what's called as they are, and nothing that a link leads to.
pub(super) fn clear_outside(root: &FsPath) {
    let own = root.join(crate::private_io::OWN);
    let there = |at: &FsPath| std::fs::symlink_metadata(at).is_ok_and(|meta| meta.is_dir());
    if there(&own) && let Err(error) = std::fs::remove_dir_all(&own) { warn!(kind = %error.kind(), "clips outside their project's store stay"); }
    let dir = root.join(STORE);
    if !there(&dir) { return; }
    let ours = |name: &str| name.starts_with(".making") || name.split_once('-').is_some_and(|(hex, _)| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()));
    for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_file()) && ours(&entry.file_name().to_string_lossy()) && let Err(error) = std::fs::remove_file(entry.path()) {
            warn!(kind = %error.kind(), "a thumbnail outside its project's store stays");
        }
    }
    // Anything else in it keeps it.
    let _ = std::fs::remove_dir(&dir);
}

/// `drawing` drawn into its project's store, unless it's there already. `None`: a lock waits for its project, or holds it.
async fn make(host: Host, mut drawing: Drawing) -> Result<Option<PathBuf>, Error> {
    let name = drawing.name();
    {
        let Some(_access) = admitted(&drawing)? else { return Ok(None) };
        let dir = super::vault::resolve_path(&drawing.root)?.join(STORE);
        if let Some(at) = kept(&dir, &name) {
            return Ok(Some(at));
        }
    }
    // Standard lossless WebP and 8-bit PNG images thumbnail in-process without spawning ffmpeg
    // or waiting behind video thumbnails on `FFMPEGS`.
    if drawing.field == "image" {
        let Some(access) = admitted(&drawing)? else { return Ok(None) };
        let dir = super::vault::resolve_path(&drawing.root)?.join(STORE);
        let source = super::vault::resolve_path(&drawing.source)?;
        let width = drawing.width;
        let thumb_name = name.clone();
        let fast = tokio::task::spawn_blocking(move || {
            let _access = access.here();
            draw_image_fast(&source, width, &dir, &thumb_name)
        })
        .await
        .map_err(|e| Error::new(Kind::Internal, "thumb_failed", e.to_string()))?;
        if let Some(at) = fast {
            return Ok(Some(at));
        }
    }
    // ffmpeg first, holding no turn and nothing of the project, then its turn: waiting for the ffmpeg Calcifer's start installs never
    // holds up another project's thumbnail (red 44170838119), and a lock queued on the project waits for neither (cl-1025).
    let (ffmpeg, ffprobe) = host.ffmpeg().await?;
    if let Some(light) = drawing.light.clone() {
        return lighten(&host, drawing, light, ffmpeg, ffprobe).await;
    }
    let permit = FFMPEGS.acquire().await.expect("ffmpeg's turns never close");
    let Some(access) = admitted(&drawing)? else { return Ok(None) };
    let dir = super::vault::resolve_path(&drawing.root)?.join(STORE);
    drawing.source = super::vault::resolve_path(&drawing.source)?;
    tokio::task::spawn_blocking(move || {
        // Held by this blocking task now: its own reads of the project (a tool it starts) are granted beside it.
        let _access = access.here();
        let _permit = permit;
        // The source path can disappear while waiting for FFmpeg. Only a successful draw is kept; a failed one is said by its drawer.
        crate::tools::quietly(|| draw(&ffmpeg, &ffprobe, &drawing, &dir, &name))
            .map_err(|why| Error::new(Kind::Validation, "thumb_failed", format!("ffmpeg can't make a thumbnail of this file: {why}.")))
    })
    .await
    .map_err(|e| Error::new(Kind::Internal, "thumb_failed", e.to_string()))?
    .map(Some)
}

impl Light {
    fn of(lock: &folder::Lock, sha256: &str) -> Self {
        let held = lock.assets.values().filter(|asset| asset.files().any(|file| file == sha256));
        let (mut asset, mut ours) = (String::new(), false);
        for one in held {
            if asset.is_empty() { asset.clone_from(&one.name); }
            ours |= one.on_record().any(|version| version.run.is_some() && !version.imported && version.made().any(|file| file == sha256));
        }
        Self { asset, ours }
    }
}

/// The light copy that's being made, by its file, for who deletes that.
static LIGHTENING: Mutex<Option<(String, Arc<super::light::Making>)>> = Mutex::new(None);
/// Held while one is made: however that ends, whoever waits for its end hears of it.
struct Lightening(Arc<super::light::Making>);

impl Lightening {
    fn of(sha256: &str, making: &Arc<super::light::Making>) -> Self {
        *LIGHTENING.lock().expect("light copy") = Some((sha256.to_owned(), making.clone()));
        Self(making.clone())
    }
}

impl Drop for Lightening {
    fn drop(&mut self) {
        *LIGHTENING.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.0.over();
    }
}

/// How often it's looked whether anybody waits for the project, or the file is gone.
const LOOKS: std::time::Duration = std::time::Duration::from_millis(500);

/// No light copy of one of `files` is made any more as this returns, so nothing of Cozy's holds them open for one.
pub(super) fn end_copies_of(files: &std::collections::BTreeSet<String>) {
    let now = LIGHTENING.lock().expect("light copy").as_ref().filter(|(sha256, _)| files.contains(sha256)).map(|(_, making)| making.clone());
    if let Some(making) = now { making.end_and_wait(); }
}

/// `make` of a light copy, listed in the queue while it's made, or word that the file needs none. It takes minutes, so it's made under the
/// project's gate, a plain one's too, and ends for whoever waits there. It's made anew once they let go.
async fn lighten(host: &Host, drawing: Drawing, light: Light, ffmpeg: PathBuf, ffprobe: PathBuf) -> Result<Option<PathBuf>, Error> {
    let Some(access) = super::vault::try_admit_root(&drawing.root)? else { return Ok(None) };
    let (dir, source) = (super::vault::resolve_path(&drawing.root)?.join(STORE), super::vault::resolve_path(&drawing.source)?);
    let (calcifer, stopped) = (host.api().calcifer.clone(), host.api().stopped());
    let making = Arc::new(super::light::Making::default());
    let ending = making.clone();
    let stopping = tokio::spawn(async move {
        stopped.await;
        ending.end();
    });
    let made = tokio::task::spawn_blocking(move || {
        let _access = access.here();
        let listed = Lightening::of(&drawing.sha256, &making);
        let waited_for = || super::vault::lock_waiting(&drawing.root);
        let made = std::thread::scope(|threads| {
            let (going, over) = std::sync::mpsc::channel::<()>();
            let (waited_for, source, making) = (&waited_for, &source, &making);
            // What ffmpeg says of itself isn't waited for: it's silent while it puts a long film in order.
            threads.spawn(move || while over.recv_timeout(LOOKS) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                if waited_for() || !source.is_file() { making.end(); }
            });
            let made = crate::tools::quietly(|| lightened(making, &drawing, &light, calcifer, &ffmpeg, &ffprobe, source, &dir));
            drop(going);
            made
        });
        // What's made of a file goes with it: who deletes one ends its copy, then takes the file, then what was made of it meanwhile.
        let made = made.and_then(|at| if source.is_file() { Ok(at) } else { drop(std::fs::remove_file(at)); Err("its file is gone".into()) });
        drop(listed);
        match made {
            Ok(at) => Ok(Some(at)),
            Err(_) if waited_for() => Ok(None),
            Err(why) if making.ended() || !source.is_file() => Err(Error::new(Kind::Conflict, "thumb_ended", why)),
            Err(why) => Err(Error::new(Kind::Validation, "thumb_failed", format!("ffmpeg can't make a light copy of this file: {why}."))),
        }
    })
    .await;
    stopping.abort();
    made.map_err(|e| Error::new(Kind::Internal, "thumb_failed", e.to_string()))?
}

/// The light copy of `source` in `dir`, or the file that says it needs none.
#[allow(clippy::too_many_arguments)]
fn lightened(making: &super::light::Making, drawing: &Drawing, light: &Light, calcifer: Arc<crate::Calcifer>, ffmpeg: &FsPath, ffprobe: &FsPath, source: &FsPath, dir: &FsPath) -> Result<PathBuf, String> {
    let _place = crate::private_io::place(dir).map_err(|e| e.into_message())?;
    let needs = super::light::needed(making, ffprobe, source, light.ours)?;
    let ext = if needs.is_some() { "mp4" } else { PLAYS };
    // One is made at a time: what lies there is left from one that Cozy's end cut short. Each is called by its file, and goes with it.
    let left = std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|entry| entry.file_name().to_string_lossy().contains(UNFINISHED));
    left.for_each(|entry| drop(std::fs::remove_file(entry.path())));
    let out = tempfile::Builder::new().prefix(&format!("{}{UNFINISHED}", drawing.name())).suffix(&format!(".{ext}")).tempfile_in(dir).map_err(|e| e.to_string())?;
    if let Some(needs) = needs {
        let project = super::Located::named(&super::project_id(&drawing.root), &drawing.root);
        let row = crate::doing::Listed::of(calcifer, "local", Some(&project), api::calcifer::OperationKind::Edit, &light.asset, 0);
        row.aside();
        row.stage("a light copy for the Timeline");
        super::light::copy(making, ffmpeg, source, &needs, out.path(), &|frames| if drawing.seconds > 0.0 { row.share(frames as f64 / (drawing.seconds * needs.fps)); })?;
    }
    let at = dir.join(format!("{}.{ext}", drawing.name()));
    out.persist(&at).map_err(|e| e.error.to_string())?;
    Ok(at)
}

/// Fast pure-Rust thumbnailer for standard lossless WebP (`VP8L`) and 8-bit PNG images.
/// Returns `None` on unsupported formats (JPEG/EXIF, GIF, lossy WebP, exotic PNG) or I/O errors
/// so callers fall back cleanly to `ffmpeg`.
fn draw_image_fast(source: &FsPath, max_width: u32, dir: &FsPath, name: &str) -> Option<PathBuf> {
    use std::io::Write as _;
    let (src_w, src_h, rgba) = tools::decode_image_rgba_fast(source)?;
    let dst_w = src_w.min(max_width).max(1) as usize;
    let dst_h = if src_w <= max_width {
        src_h.max(1) as usize
    } else if src_h <= 1 {
        1
    } else {
        // Match ffmpeg `scale='min(iw,w)':-2`: proportional height rounded to nearest even >= 2.
        let scaled = ((f64::from(src_h) * (dst_w as f64) / f64::from(src_w)) / 2.0).round() as usize * 2;
        scaled.max(2).min(src_h as usize)
    };
    let resized = if dst_w == src_w as usize && dst_h == src_h as usize {
        rgba
    } else {
        downscale_rgba_area(&rgba, src_w as usize, src_h as usize, dst_w, dst_h)
    };
    let encoded = cozy_runtime::strassen_media::encode_webp_rgba(&resized, dst_w as u32, dst_h as u32).ok()?;
    let _place = crate::private_io::place(dir).ok()?;
    let mut part = tempfile::Builder::new().prefix(".making").suffix(".webp").tempfile_in(dir).ok()?;
    part.write_all(&encoded).ok()?;
    let at = dir.join(format!("{name}.webp"));
    part.persist(&at).ok()?;
    Some(at)
}

/// Anti-aliased premultiplied-alpha box/area downscaler (`dst_w <= src_w`, `dst_h <= src_h`)
/// using an L1-resident single-row accumulator with zero intermediate full-image allocations.
fn downscale_rgba_area(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let inv_area = 1.0_f32 / (scale_x * scale_y);
    let has_alpha = cozy_runtime::strassen_media::rgba8_has_transparency(src);

    // Precompute horizontal span + edge overlap weights per output column.
    let mut x_spans: Vec<(usize, usize, f32, f32)> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let sx0 = dx as f32 * scale_x;
        let sx1 = ((dx + 1) as f32 * scale_x).min(src_w as f32);
        let ix0 = (sx0.floor() as usize).min(src_w - 1);
        let ix1 = (sx1.ceil() as usize).clamp(ix0 + 1, src_w);
        let w_first = ((ix0 + 1) as f32).min(sx1) - sx0;
        let w_last = if ix1 > ix0 + 1 { sx1 - (ix1 - 1) as f32 } else { w_first };
        x_spans.push((ix0, ix1, w_first, w_last));
    }

    let mut dst = vec![0u8; dst_w * dst_h * 4];
    let mut row_acc = vec![[0.0_f32; 4]; dst_w];

    for dy in 0..dst_h {
        let sy0 = dy as f32 * scale_y;
        let sy1 = ((dy + 1) as f32 * scale_y).min(src_h as f32);
        let iy0 = (sy0.floor() as usize).min(src_h - 1);
        let iy1 = (sy1.ceil() as usize).clamp(iy0 + 1, src_h);
        row_acc.fill([0.0; 4]);

        for sy in iy0..iy1 {
            let vy = ((sy + 1) as f32).min(sy1) - (sy as f32).max(sy0);
            let row = &src[sy * src_w * 4..(sy + 1) * src_w * 4];
            if !has_alpha {
                for (dx, &(ix0, ix1, w_first, w_last)) in x_spans.iter().enumerate() {
                    let mut r = 0.0_f32;
                    let mut g = 0.0_f32;
                    let mut b = 0.0_f32;
                    let p0 = ix0 * 4;
                    r += f32::from(row[p0]) * w_first;
                    g += f32::from(row[p0 + 1]) * w_first;
                    b += f32::from(row[p0 + 2]) * w_first;
                    if ix1 > ix0 + 2 {
                        for sx in (ix0 + 1)..(ix1 - 1) {
                            let p = sx * 4;
                            r += f32::from(row[p]);
                            g += f32::from(row[p + 1]);
                            b += f32::from(row[p + 2]);
                        }
                    }
                    if ix1 > ix0 + 1 {
                        let pl = (ix1 - 1) * 4;
                        r += f32::from(row[pl]) * w_last;
                        g += f32::from(row[pl + 1]) * w_last;
                        b += f32::from(row[pl + 2]) * w_last;
                    }
                    let acc = &mut row_acc[dx];
                    acc[0] += r * vy;
                    acc[1] += g * vy;
                    acc[2] += b * vy;
                }
            } else {
                for (dx, &(ix0, ix1, w_first, w_last)) in x_spans.iter().enumerate() {
                    let mut r = 0.0_f32;
                    let mut g = 0.0_f32;
                    let mut b = 0.0_f32;
                    let mut a = 0.0_f32;
                    for sx in ix0..ix1 {
                        let wx = if sx == ix0 {
                            w_first
                        } else if sx + 1 == ix1 {
                            w_last
                        } else {
                            1.0
                        };
                        let p = sx * 4;
                        let alpha = f32::from(row[p + 3]) * wx;
                        r += f32::from(row[p]) * alpha;
                        g += f32::from(row[p + 1]) * alpha;
                        b += f32::from(row[p + 2]) * alpha;
                        a += alpha;
                    }
                    let acc = &mut row_acc[dx];
                    acc[0] += r * vy;
                    acc[1] += g * vy;
                    acc[2] += b * vy;
                    acc[3] += a * vy;
                }
            }
        }

        let dst_row = &mut dst[dy * dst_w * 4..(dy + 1) * dst_w * 4];
        if !has_alpha {
            for (dx, acc) in row_acc.iter().enumerate() {
                let p = dx * 4;
                dst_row[p] = (acc[0] * inv_area + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[p + 1] = (acc[1] * inv_area + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[p + 2] = (acc[2] * inv_area + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[p + 3] = 255;
            }
        } else {
            for (dx, acc) in row_acc.iter().enumerate() {
                let p = dx * 4;
                let alpha = (acc[3] * inv_area + 0.5).clamp(0.0, 255.0) as u8;
                if acc[3] > 1e-6 {
                    let inv_a = 1.0_f32 / acc[3];
                    dst_row[p] = (acc[0] * inv_a + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[p + 1] = (acc[1] * inv_a + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[p + 2] = (acc[2] * inv_a + 0.5).clamp(0.0, 255.0) as u8;
                }
                dst_row[p + 3] = alpha;
            }
        }
    }
    dst
}

/// Runs ffmpeg writing its one picture over `out`. Err: what it said.
fn run(ffmpeg: &FsPath, before: &[OsString], after: &[OsString], out: &FsPath) -> Result<(), String> {
    ran(ffmpeg, &[before, after, &strs(&["-frames:v", "1", "-update", "1"])].concat(), out)
}

/// Runs ffmpeg with `args` writing over `out`. Err: what it said.
fn ran(ffmpeg: &FsPath, args: &[OsString], out: &FsPath) -> Result<(), String> {
    // Bounded threads per fallback ffmpeg job (video/JPEG): fast while keeping cores free for the page.
    let done = Media::new(ffmpeg).args(["-y", "-v", "error", "-nostdin", "-filter_threads", "2"]).args(args).args(["-threads", "2"]).arg(out).output();
    let done = done.map_err(|e| e.to_string())?;
    match done.status.success() && written(out) {
        true => Ok(()),
        false => Err(String::from_utf8_lossy(&done.stderr).lines().next().unwrap_or("it wrote nothing").to_owned()),
    }
}

/// Whether ffmpeg wrote anything into `out`: it can succeed without.
fn written(out: &FsPath) -> bool {
    std::fs::metadata(out).is_ok_and(|meta| meta.len() > 0)
}

fn strs(args: &[&str]) -> Vec<OsString> {
    args.iter().map(OsString::from).collect()
}

/// `source` as ffmpeg's input, which may read nothing else: what a machine made can be a playlist in a picture's name, and a canvas
/// draws each file unasked.
fn input(source: &str) -> Vec<OsString> {
    Media::reading(source)
}

/// Draws `drawing` as the thumbnail called `name`, whole or not there at all.
fn draw(ffmpeg: &FsPath, ffprobe: &FsPath, drawing: &Drawing, dir: &FsPath, name: &str) -> Result<PathBuf, String> {
    let _place = crate::private_io::place(dir).map_err(|e| e.into_message())?;
    let source = drawing.source.to_string_lossy().into_owned();
    let width = drawing.width;
    let scale = format!("scale='min(iw,{width})':-2");
    let part = |ext: &str| tempfile::Builder::new().prefix(".making").suffix(&format!(".{ext}")).tempfile_in(dir).map_err(|e| e.to_string());
    // A video's sound under its clip on a timeline: quiet sound drawn on a square-root scale, so it shows. A column a sample at least:
    // shorter sound, or none's flat line, is padded with silence, as showwavespic refuses fewer samples than its width.
    let picture = format!("[0:a:0]apad=whole_len={width},showwavespic=s={width}x{}:colors={WAVE_COLOR}{}", (width / 4).max(16), if drawing.wave { ":scale=sqrt" } else { "" });
    let wave = || -> Result<(tempfile::NamedTempFile, &str), String> {
        let out = part("png")?;
        run(ffmpeg, &input(&source), &strs(&["-filter_complex", &picture]), out.path())?;
        Ok((out, "png"))
    };
    let (out, ext) = match drawing.field {
        "audio" if drawing.preview => {
            let out = part("flac")?;
            run(ffmpeg, &input(&source), &strs(&["-map", "0:a:0", "-c:a", "flac"]), out.path())?;
            (out, "flac")
        }
        "audio" => wave()?,
        // No sound in it: a flat line, kept like any other, so it isn't asked of ffmpeg again.
        "video" if drawing.wave => match wave() {
            Ok(drawn) => drawn,
            Err(_) => {
                let out = part("png")?;
                run(ffmpeg, &strs(&["-f", "lavfi", "-t", "0.1", "-i", "anullsrc=r=8000:cl=mono"]), &strs(&["-filter_complex", &picture]), out.path())?;
                (out, "png")
            }
        },
        "video" if drawing.preview => {
            let out = part("mp4")?;
            let seconds = seconds(ffprobe, drawing);
            let at = if drawing.front { 0.0 } else { poster_at(ffmpeg, &source, seconds, None).0 };
            preview(ffmpeg, &source, seconds, at, out.path())?;
            (out, "mp4")
        }
        "video" => {
            let out = part("jpg")?;
            let drawn = match drawing.frames {
                0 if drawing.front => poster(ffmpeg, &source, 0.0, &scale, out.path()),
                0 => still(ffmpeg, &source, seconds(ffprobe, drawing), &scale, out.path()),
                frames => strip(ffmpeg, ffprobe, drawing, &source, frames, &scale, out.path()),
            };
            match drawn {
                Ok(()) => (out, "jpg"),
                // No picture in it: a sound in a video's clothes.
                Err(why) => wave().map_err(|_| why)?,
            }
        }
        _ => {
            let ext = if tools::has_alpha(ffprobe, &drawing.source) { "png" } else { "jpg" };
            let out = part(ext)?;
            // Turned by its EXIF as a browser draws it, here, and by nothing of FFmpeg's own, whichever version it is.
            let upright = match tools::orientation(&drawing.source) {
                2 => "hflip,",
                3 => "hflip,vflip,",
                4 => "vflip,",
                5 => "transpose=cclock_flip,",
                6 => "transpose=clock,",
                7 => "transpose=clock_flip,",
                8 => "transpose=cclock,",
                _ => "",
            };
            run(ffmpeg, &[strs(&["-noautorotate"]), input(&source)].concat(), &strs(&["-vf", &format!("{upright}{scale}"), "-q:v", "3"]), out.path())?;
            (out, ext)
        }
    };
    let at = dir.join(format!("{name}.{ext}"));
    out.persist(&at).map_err(|e| e.error.to_string())?;
    Ok(at)
}

/// How long a video lasts: as measured, else as ffprobe says now.
fn seconds(ffprobe: &FsPath, drawing: &Drawing) -> f64 {
    match drawing.seconds > 0.0 {
        true => drawing.seconds,
        false => tools::seconds_of(ffprobe, &drawing.source).unwrap_or(0.0),
    }
}

/// A video's poster at `out`: drawn as its frame is looked at, so again only when the one chosen isn't the last looked at.
fn still(ffmpeg: &FsPath, source: &str, seconds: f64, scale: &str, out: &FsPath) -> Result<(), String> {
    match poster_at(ffmpeg, source, seconds, Some((scale, out))) {
        (_, true) if written(out) => Ok(()),
        (at, _) => poster(ffmpeg, source, at, scale, out),
    }
}

/// Where a video's poster is, as media-worker picks one: the first of `POSTER_AT` that isn't black or flat, else the busiest, as the first
/// frame is often black or a cut. Each is kept off the end, past the last frame's start. And whether `drawn` holds that frame.
fn poster_at(ffmpeg: &FsPath, source: &str, seconds: f64, drawn: Option<(&str, &FsPath)>) -> (f64, bool) {
    let (mut busiest, mut last) = ((-1.0, 0.0), None);
    for fraction in POSTER_AT.iter().filter(|_| seconds > 0.0) {
        let at = ((seconds * fraction).min(seconds - 0.25).max(0.0) * 1000.0).round() / 1000.0;
        let looked = spread(ffmpeg, source, at, drawn);
        last = looked.map(|_| at);
        let Some(spread) = looked else { continue };
        if spread > busiest.0 {
            busiest = (spread, at);
        }
        if spread >= FLAT {
            break;
        }
    }
    (busiest.1, drawn.is_some() && last == Some(busiest.1))
}

/// How far the luma of the frame at `at` spreads, 0 to 255, measured on 64×36 of it: near 0 for black and flat frames. The frame itself is
/// drawn as `poster` draws it, at the scale and in the file of `drawn`.
fn spread(ffmpeg: &FsPath, source: &str, at: f64, drawn: Option<(&str, &FsPath)>) -> Option<f64> {
    const LOOK: &str = "scale=64:36,format=gray";
    let mut look = Media::new(ffmpeg);
    look.args(strs(&["-y", "-v", "error", "-nostdin", "-filter_threads", "2", "-ss", &format!("{at:.3}")])).input(source);
    let grey = ["-frames:v", "1", "-f", "rawvideo", "-"];
    match drawn {
        None => look.args(strs(&["-map", "0:v:0", "-vf", LOOK])).args(strs(&grey)),
        Some((scale, out)) => look
            .args(strs(&["-filter_complex", &format!("[0:v:0]split[a][b];[a]{LOOK}[grey];[b]{scale}[still]"), "-map", "[grey]"]))
            .args(strs(&grey))
            .args(strs(&["-map", "[still]", "-q:v", "3", "-frames:v", "1", "-update", "1", "-threads", "2"]))
            .arg(out),
    };
    let done = look.output().ok()?;
    let grey: Vec<f64> = done.stdout.iter().map(|&luma| f64::from(luma)).collect();
    if !done.status.success() || grey.is_empty() {
        return None;
    }
    let mean = grey.iter().sum::<f64>() / grey.len() as f64;
    Some((grey.iter().map(|luma| (luma - mean).powi(2)).sum::<f64>() / grey.len() as f64).sqrt())
}

/// The frame at `at`; the first if that fails, as a length can mislead.
fn poster(ffmpeg: &FsPath, source: &str, at: f64, scale: &str, out: &FsPath) -> Result<(), String> {
    let after = strs(&["-map", "0:v:0", "-vf", scale, "-q:v", "3"]);
    let opening = input(source);
    if at > 0.0 && run(ffmpeg, &[strs(&["-ss", &format!("{at:.3}")]), opening.clone()].concat(), &after, out).is_ok() {
        return Ok(());
    }
    run(ffmpeg, &opening, &after, out)
}

/// `PREVIEW_S` of the video from its poster's frame on, or to its end: small, silent, and quick to start, for a page to loop while the pointer
/// is on it. Its first frame is the poster, so nothing jumps when it starts.
fn preview(ffmpeg: &FsPath, source: &str, seconds: f64, at: f64, out: &FsPath) -> Result<(), String> {
    let lasts = if seconds > at { (seconds - at).min(PREVIEW_S) } else { PREVIEW_S };
    let fit = format!("scale='min({PREVIEW_SIDE},iw)':'min({PREVIEW_SIDE},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,format=yuv420p");
    let before = strs(&["-threads", "1", "-ss", &format!("{at:.3}")]);
    let encode = strs(&["-t", &format!("{lasts:.3}"), "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", &fit, "-c:v", "libx264", "-preset", "veryfast", "-crf", "28"]);
    let container = strs(&["-threads", "1", "-movflags", "+faststart", "-f", "mp4"]);
    ran(ffmpeg, &[before, input(source), encode, container].concat(), out)
}

/// `frames` evenly through the video, side by side: a seek to each, which leaves a long take cheap. A seek past its last frame gives
/// nothing, and ffmpeg then writes nothing and says nothing: a clip of few frames, or a length that outruns the video. So those are
/// decoded once, whatever they hold, and a length that outran it leaves the rest of the row black.
fn strip(ffmpeg: &FsPath, ffprobe: &FsPath, drawing: &Drawing, source: &str, frames: u32, scale: &str, out: &FsPath) -> Result<(), String> {
    let seconds = seconds(ffprobe, drawing);
    let at = |n: u32| seconds * (f64::from(n) + 0.5) / f64::from(frames);
    let inputs: Vec<OsString> = (0..frames).flat_map(|n| [strs(&["-threads", "1", "-ss", &format!("{:.3}", at(n))]), input(source)].concat()).collect();
    let scaled: String = (0..frames).map(|n| format!("[{n}:v:0]{scale},setsar=1[s{n}];")).collect();
    let joined: String = (0..frames).map(|n| format!("[s{n}]")).collect();
    let graph = format!("{scaled}{joined}hstack=inputs={frames}[out]");
    let graph = if frames == 1 { format!("[0:v:0]{scale},setsar=1[out]") } else { graph };
    let after = |graph: &str| strs(&["-filter_complex", graph, "-map", "[out]", "-q:v", "3"]);
    run(ffmpeg, &inputs, &after(&graph), out).or_else(|_| {
        let rate = if seconds > 0.0 { f64::from(frames) / seconds } else { f64::from(frames) };
        run(ffmpeg, &input(source), &after(&format!("[0:v:0]fps={rate:.6},{scale},setsar=1,tile={frames}x1[out]")), out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A video on a timeline shows its row of frames at once: it's made as the file lands, before the preview that waits for a pointer.
    #[test]
    fn a_video_that_lands_gets_its_row_of_frames() {
        let hex = "5e".repeat(32);
        landed(PathBuf::from(format!("/nowhere/files/{hex}.mp4")), &hex, "video", 10.0, false);
        let queue = QUEUE.0.lock().unwrap();
        let names: Vec<String> = queue.jobs.iter().filter(|job| job.sha256.ends_with(&hex)).map(Drawing::name).collect();
        assert_eq!(names, [format!("{hex}-512-poster"), format!("{hex}-256-16"), format!("{hex}-preview")]);
    }

    /// Of a folder whose project is encrypted only thumbnails go, and with the last of them their own folder.
    #[test]
    fn only_thumbnails_outside_their_store_go() {
        let dir = tempfile::tempdir().unwrap();
        let (root, hex) = (dir.path(), "ab".repeat(32));
        clear_outside(root);
        let store = root.join(STORE);
        std::fs::create_dir(&store).unwrap();
        let ours = [format!("{hex}-512-0.webp"), format!("{hex}-512-poster.jpg"), format!("{hex}-preview.mp4"), ".makingX1y2z3.png".to_owned()];
        let others = ["notes.txt", "holiday-1.png", "abab-512-0.webp"];
        for name in ours.iter().map(String::as_str).chain(others) { std::fs::write(store.join(name), b"x").unwrap(); }
        std::fs::write(root.join(format!("{hex}-512-0.webp")), b"x").unwrap();
        std::fs::create_dir(store.join(format!("{hex}-kept"))).unwrap();
        let clips = root.join(crate::private_io::OWN).join("clips");
        std::fs::create_dir_all(&clips).unwrap();
        std::fs::write(clips.join("cut.mp4"), b"x").unwrap();
        clear_outside(root);
        assert!(!clips.parent().unwrap().exists());
        let left = |at: &FsPath| std::fs::read_dir(at).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(left(&store), others.iter().map(|name| (*name).to_owned()).chain([format!("{hex}-kept")]).collect());
        assert!(left(root).contains(&format!("{hex}-512-0.webp")));
        others.iter().for_each(|name| std::fs::remove_file(store.join(name)).unwrap());
        std::fs::remove_dir(store.join(format!("{hex}-kept"))).unwrap();
        clear_outside(root);
        assert!(!store.exists());
        #[cfg(unix)]
        {
            let elsewhere = dir.path().join("elsewhere");
            std::fs::create_dir(&elsewhere).unwrap();
            std::fs::write(elsewhere.join(&ours[0]), b"x").unwrap();
            std::os::unix::fs::symlink(&elsewhere, &store).unwrap();
            clear_outside(root);
            assert!(elsewhere.join(&ours[0]).exists());
        }
    }

    /// What a person takes from a player is the frame it stands at, wherever in that frame, whatever the rate, and where frames aren't evenly long.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn a_picture_taken_is_the_frame_that_was_shown() {
        let dir = tempfile::tempdir().unwrap();
        let (ffmpeg, ffprobe) = (FsPath::new("ffmpeg"), FsPath::new("ffprobe"));
        for (rate, uneven) in [("24", false), ("30000/1001", false), ("60", false), ("30", true)] {
            let video = dir.path().join("video.mp4");
            let keeps = if uneven { "select='lt(n,10)+not(mod(n,7))+not(mod(n,11))'" } else { "null" };
            ran(ffmpeg, &strs(&["-f", "lavfi", "-i", &format!("testsrc2=s=160x90:r={rate}:d=3"), "-vf", keeps, "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p"]), &video).unwrap();
            let times = Media::new(ffprobe).args(["-v", "error", "-select_streams", "V:0", "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0"]).input(&video).output().unwrap();
            let times: Vec<f64> = String::from_utf8(times.stdout).unwrap().lines().filter_map(|time| time.trim_end_matches(',').parse().ok()).collect();
            for n in [0, 1, 12, times.len() - 2] {
                let wanted = dir.path().join("wanted.png");
                ran(ffmpeg, &[input(&video.to_string_lossy()), strs(&["-vf", &format!("select=eq(n\\,{n})"), "-frames:v", "1", "-update", "1"])].concat(), &wanted).unwrap();
                for within in [0.1, 0.5, 0.95] {
                    let (from, looks) = super::super::light::shown(ffprobe, &video, times[n] + within * (times[n + 1] - times[n])).unwrap();
                    let (taken, past) = tools::frame(ffmpeg, &video, Some(from), Some(&looks[0]), (dir.path(), "frame")).unwrap();
                    assert!(!past && std::fs::read(taken.path()).unwrap() == std::fs::read(&wanted).unwrap(), "{rate}, uneven {uneven}: {n} and {within}");
                }
            }
        }
    }

    /// A project with two videos that need a light copy, each long in the making, and what's asked for one of them.
    async fn with_long_ones(base: &FsPath) -> (Arc<Api>, Arc<super::super::Project>, [Drawing; 2]) {
        let (api, project, _) = super::super::plain_tests::stage(base).await;
        let drawings = ["testsrc2", "testsrc"].map(|picture| {
            let video = base.join("long.mp4");
            ran(FsPath::new("ffmpeg"), &strs(&["-f", "lavfi", "-i", &format!("{picture}=s=1280x720:r=24:d=240"), "-c:v", "libx264", "-preset", "ultrafast", "-g", "250", "-sc_threshold", "0", "-pix_fmt", "yuv420p"]), &video).unwrap();
            let sha256 = project.folder.keep(&video).unwrap();
            let source = project.folder.path(&project.folder.lock().unwrap().files[&sha256].path).unwrap();
            Drawing { root: project.root.clone(), source, sha256, field: "video", seconds: 240.0, width: 0, frames: 0, preview: false, wave: false, front: false, light: Some(Light { asset: "long".into(), ours: false }) }
        });
        (api, project, drawings)
    }

    fn lights(project: &super::super::Project) -> Vec<String> {
        let held = std::fs::read_dir(project.folder.dir.join(STORE)).into_iter().flatten().flatten();
        held.map(|entry| entry.file_name().to_string_lossy().into_owned()).filter(|name| name.contains("light")).collect()
    }

    async fn begun(project: &super::super::Project) {
        let begins = async { while lights(project).is_empty() { tokio::time::sleep(std::time::Duration::from_millis(5)).await } };
        tokio::time::timeout(std::time::Duration::from_secs(60), begins).await.expect("it begins");
    }

    /// Whoever takes a project for themselves waits for no light copy of it, an ordinary project's either, and finds none half made. None
    /// begins meanwhile.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    async fn a_light_copy_makes_way_for_who_needs_the_project() {
        let base = tempfile::tempdir().unwrap();
        let (api, project, [one, other]) = with_long_ones(base.path()).await;
        let making = tokio::spawn(make(Host::new(&api), one));
        begun(&project).await;
        let root = project.root.clone();
        let waited = tokio::time::timeout(std::time::Duration::from_secs(5), tokio::task::spawn_blocking(move || super::super::vault::reads_ended(&root))).await;
        assert!(waited.is_ok() && making.await.unwrap().unwrap().is_none() && lights(&project).is_empty(), "{:?}", lights(&project));
        let root = project.root.clone();
        let (takes, taken) = std::sync::mpsc::channel::<()>();
        let (holds, held) = tokio::sync::oneshot::channel();
        let holder = std::thread::spawn(move || {
            let _alone = super::super::vault::try_transition(&root).expect("nobody reads it");
            holds.send(()).unwrap();
            let _ = taken.recv();
        });
        held.await.unwrap();
        assert!(make(Host::new(&api), other).await.unwrap().is_none() && lights(&project).is_empty());
        drop(takes);
        holder.join().unwrap();
        api.down().await.unwrap();
    }

    /// A video that goes for good while its copy is made leaves none, whether its deletion ends the copy or only takes the file, and also where
    /// a chat still names it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    async fn a_light_copy_goes_with_its_video() {
        let base = tempfile::tempdir().unwrap();
        let (api, project, [one, other]) = with_long_ones(base.path()).await;
        for (drawing, whole) in [(one, true), (other, false)] {
            let (freed, source) = (std::collections::BTreeSet::from([drawing.sha256.clone()]), drawing.source.clone());
            let making = tokio::spawn(make(Host::new(&api), drawing));
            begun(&project).await;
            // ffmpeg has the video open by now: it writes.
            let writes = || lights(&project).iter().any(|name| std::fs::metadata(project.folder.dir.join(STORE).join(name)).is_ok_and(|meta| meta.len() > 0));
            tokio::time::timeout(std::time::Duration::from_secs(60), async { while !writes() { tokio::time::sleep(std::time::Duration::from_millis(5)).await } }).await.expect("it writes");
            let began = std::time::Instant::now();
            if whole {
                super::super::purge::forget_files(&project.folder.dir, &freed, &[source]);
                assert!(lights(&project).is_empty() && began.elapsed().as_secs() < 5, "{:?}", lights(&project));
            } else {
                std::fs::remove_file(source).unwrap();
            }
            assert!(making.await.unwrap().is_err() && lights(&project).is_empty() && began.elapsed().as_secs() < 5, "{:?}", lights(&project));
        }
        api.down().await.unwrap();
    }

    /// Drawn as it's looked at, a still is the frame `poster` draws of the moment chosen; a faint one in the middle is drawn again.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn a_still_is_the_frame_it_was_chosen_by() {
        let dir = tempfile::tempdir().unwrap();
        let (ffmpeg, scale) = (FsPath::new("ffmpeg"), "scale='min(iw,200)':-2");
        let at = |name: &str| dir.path().join(name);
        for (source, moment, once) in [
            ("testsrc2=s=320x180:r=10:d=10", 2.0, true),
            ("testsrc2=s=320x180:r=10:d=10,drawbox=c=black:t=fill:enable='lt(t,4)'", 5.0, true),
            ("color=gray:s=320x180:r=10:d=10,drawbox=w=160:c=0x8c8c8c:t=fill:enable='between(t,3,4)'", 3.5, false),
        ] {
            let (video, drawn, wanted) = (at("video.mp4"), at("drawn.jpg"), at("wanted.jpg"));
            ran(ffmpeg, &strs(&["-f", "lavfi", "-i", source, "-c:v", "libx264", "-pix_fmt", "yuv420p"]), &video).unwrap();
            let video = video.to_string_lossy();
            assert_eq!(poster_at(ffmpeg, &video, 10.0, Some((scale, &drawn))), (moment, once), "{source}");
            still(ffmpeg, &video, 10.0, scale, &drawn).unwrap();
            poster(ffmpeg, &video, moment, scale, &wanted).unwrap();
            assert!(std::fs::read(&drawn).unwrap() == std::fs::read(&wanted).unwrap(), "{source}");
        }
    }
}
