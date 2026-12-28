//! Whom a shot takes over from another shot of its plan (`ShotRef::whom`): looked for in that shot's film and cut out of it before the shot is
//! made, so that they look the same in both (cl-1848).
use std::{collections::BTreeMap, path::{Path, PathBuf}};

use api::{calcifer::goes::{FINDER, FOUND, Still}, error::Error, machine::Priority};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{Shot, ShotRef, Timeline};

use super::{CANCELED, GONE, Kind, STOPPING, Target, UNMADE, UNSENT, Walk, cannot, folder, format, vault};
use crate::vlm;

/// The least of a film that's searched, in seconds: one frame may be blurred or show them from behind.
pub(super) const LEAST_S: f64 = 1.0;

/// By a reference's place among its shot's: the picture of whom it names, its hash and its file.
pub(super) type Cutouts = BTreeMap<usize, (String, PathBuf)>;

/// Owned description of one cutout needed from an upstream shot's film (`cl-1848`).
#[derive(Clone, Debug)]
pub(super) struct CutoutSpec {
    pub at: usize,
    pub name: String,
    pub film: String,
    pub look: Value,
}

impl CutoutSpec {
    /// What their picture is kept as: another film, moment or description is another picture. It begins with its film's hash, by which it goes with that
    /// film (`copies`).
    pub(super) fn kept_as(&self) -> String {
        cutout_key(&self.film, &self.look)
    }

    pub(super) fn kept(&self, dir: &Path) -> Result<Option<(String, PathBuf)>, Error> {
        find_cached_cutout(dir, &self.kept_as())
    }
}

/// Shared J8-safe `clips` cache directory for derived artifacts (`private_io::cache(..., "clips")`).
pub(super) fn cutout_cache_dir(
    folder: &folder::Folder,
    home: &platform::paths::Home,
) -> Result<PathBuf, Error> {
    crate::private_io::cache(
        crate::private_io::of_path(&folder.dir)?.as_ref(),
        home.cache_dir().join("clips"),
        "clips",
    )
}

/// Filename stem `<source_64_hex>-<look_16_hex>` so `purge::forget_derived` cleans it up with its film.
pub(super) fn cutout_key(film_sha: &str, look: &Value) -> String {
    let hex = |digest: &str| digest.trim_start_matches("sha256:").to_owned();
    format!("{}-{:.16}", hex(film_sha), hex(&format::digest(look)))
}

/// Look up an already-cached cutout by stem inside `dir`.
pub(super) fn find_cached_cutout(dir: &Path, key: &str) -> Result<Option<(String, PathBuf)>, Error> {
    let file = ["png", "webp", "jpg"]
        .iter()
        .map(|ext| dir.join(key).with_extension(ext))
        .find(|file| file.is_file());
    file.map(|file| Ok((folder::hash(&file)?, file))).transpose()
}

/// Look up any derived image in `dir` matching exact `sha256:` content digest (for VLM/upload staging).
pub(super) fn find_cached_cutout_by_sha(dir: &Path, sha256: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| ["png", "webp", "jpg"].contains(&e))
            && folder::hash(&p).ok().as_deref() == Some(sha256)
        {
            return Some(p);
        }
    }
    None
}

/// Resolve all subject/place cutouts requested by `shot.refs` against upstream shots' rendered films.
pub(super) fn wanted_for_shot(name: &str, timeline: &Timeline, shot: &Shot) -> Result<Vec<CutoutSpec>, Error> {
    let fps = timeline.fps.as_f64();
    let mut all = vec![];
    for (at, one) in shot.refs.iter().enumerate() {
        let (ShotRef::ShotFrame { shot_id, selector, place, .. }, Some((who, looks))) = (one, one.whom()) else { continue };
        let missing = || cannot(name, format!("shot {shot_id} has no film yet to take {who} over from"));
        let up = timeline.shot(shot_id).ok_or_else(missing)?;
        let film = up.take.as_ref().ok_or_else(missing)?;
        let from = selector.resolve_editorial_frame(up.frames, timeline.fps).map_err(|why| cannot(name, why.to_string()))?;
        let second = |frame: u32| f64::from(film.content_offset_frames + frame) / fps;
        let (began, until) = (second(0), second(up.frames));
        let from = second(from).min(until - LEAST_S).max(began);
        let look = json!({"looks": format!("{who}: {looks}"), "place": place, "from_s": from, "until_s": until});
        all.push(CutoutSpec { at, name: who.to_owned(), film: film.video_sha256.clone(), look });
    }
    Ok(all)
}

impl Walk {
    /// The pictures of whom `shot` of box `name` takes over from other shots, and a warning for each who isn't in that shot's film: this one is made
    /// without them. An error if that couldn't be looked for.
    pub(super) async fn cut_out(&self, job: &str, name: &str, timeline: &Timeline, shot: &Shot, target: &Target, priority: Priority) -> Result<(Cutouts, Vec<String>), Error> {
        let wanted = wanted_for_shot(name, timeline, shot)?;
        let (mut cut, mut warnings) = (Cutouts::new(), vec![]);
        if wanted.is_empty() {
            return Ok((cut, warnings));
        }
        let kept_in = || cutout_cache_dir(self.folder(), self.host.home());
        let stopped = || Error::new(Kind::Validation, CANCELED, "The timeline render was canceled.");
        // Another shot made at the same time may want the same people.
        let _one_at_a_time = tokio::select! {
            turn = self.looking.lock() => turn,
            () = self.canceled(job) => return Err(stopped()),
        };
        let mut films: BTreeMap<&str, Vec<&CutoutSpec>> = BTreeMap::new();
        {
            let access = vault::admit_work(&self.project).await?;
            tokio::task::block_in_place(|| {
                let _read = access.here();
                let dir = kept_in()?;
                for one in &wanted {
                    match one.kept(&dir)? {
                        Some(kept) => drop(cut.insert(one.at, kept)),
                        None => films.entry(one.film.as_str()).or_default().push(one),
                    }
                }
                Ok::<_, Error>(())
            })?;
        }
        let api = self.host.api();
        for (film, whom) in films {
            let names = whom.iter().map(|one| one.name.as_str()).collect::<Vec<_>>().join(", ");
            let _row = self.films(name, &format!("looking for {names} in another shot"));
            let taking = crate::Taking::new(&api.calcifer);
            let began = taking.clone();
            let place = crate::enhance::Place {
                project: Some(self.project.id.clone()),
                on: target.on.clone(),
                hub: target.hub.clone(),
                downloads: self.may_download(job, true),
                priority,
                began: Some(Box::new(move |run| began.began(run))),
                ..Default::default()
            };
            let asks = Map::from_iter([("video".to_owned(), json!(film)), ("look_for".to_owned(), whom.iter().map(|one| one.look.clone()).collect())]);
            let search = async { self.host.wait(&vlm::run_call(&api, place, FINDER, asks).await?.id).await };
            let answered = tokio::select! {
                answered = search => answered,
                () = self.canceled(job) => return Err(stopped()),
            };
            if *api.stop_signal().borrow() || vault::closes(&self.project).await {
                return Err(Error::internal(STOPPING, "The project is closing. This goes on once it's open again."));
            }
            let run = match answered {
                Ok(run) => run,
                // No machine took it: the video is still owed and has its turn again, as after a shot that wasn't sent.
                Err(why) if (why.code == UNSENT && why.metadata.is_some()) || ([UNSENT].iter().chain(&GONE).any(|code| why.code == *code) && self.place_again(job)) => {
                    if let Some(missed) = why.metadata.clone().and_then(|missed| serde_json::from_value(missed).ok()) {
                        self.project.walker.lock().expect("walker lock").missed.insert(job.to_owned(), missed);
                    }
                    return Err(Error::new(Kind::Unavailable, UNMADE, "Nobody could be looked for."));
                }
                // What looks for them isn't on this computer, and is large: the person is asked, as for the video's own models.
                Err(why) if let Some(bytes) = vlm::unagreed(&why).filter(|_| !self.asks_nobody(job)) => {
                    self.waits_for_word(job, name, bytes, &["Qwen4".to_owned()], true)?;
                    return Err(Error::new(Kind::Unavailable, UNMADE, "Its person is asked first."));
                }
                // One that failed says nothing of who is in the film: the shot isn't made, and paid, without them. The next render looks again.
                Err(why) => {
                    let said = format!("{name}: Cozy couldn't look for {names} in another shot: {}", why.message);
                    return Err(why.with_message(said));
                }
            };
            let access = vault::admit_work(&self.project).await?;
            tokio::task::block_in_place(|| {
                let _read = access.here();
                let dir = kept_in()?;
                for (n, still) in Still::of(&run) {
                    let Some(one) = whom.get(n) else { continue };
                    let lost = |why: String| cannot(name, format!("the picture of {} that was found can't be kept: {why}", one.name));
                    let file = run.output.iter().find(|output| output.name == FOUND && output.index == still.index).and_then(|output| output.path.as_deref());
                    let file = vault::resolve_path(file.ok_or_else(|| lost("it didn't arrive here".into()))?)?;
                    keep_cutout(&dir, &one.kept_as(), &file).map_err(|why| lost(why.to_string()))?;
                    cut.extend(one.kept(&dir)?.map(|kept| (one.at, kept)));
                }
                drop(taking);
                Ok::<_, Error>(())
            })?;
            let label = shot.label.as_deref().unwrap_or(&shot.id);
            warnings.extend(whom.iter().filter(|one| !cut.contains_key(&one.at)).map(|one| {
                format!("No picture of {} was found in the shot they were in: in {label}, they may look different.", one.name)
            }));
        }
        Ok((cut, warnings))
    }
}

/// `file` as `dir/<name>`, with its own ending, whole or not at all.
pub(super) fn keep_cutout(dir: &Path, name: &str, file: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut whole = tempfile::NamedTempFile::new_in(dir)?;
    std::io::copy(&mut std::fs::File::open(file)?, &mut whole)?;
    let ending = file.extension().and_then(|ending| ending.to_str()).filter(|ending| ["png", "webp", "jpg"].contains(ending)).unwrap_or("png");
    whole.persist(dir.join(name).with_extension(ending)).map(drop).map_err(|error| error.error)
}
