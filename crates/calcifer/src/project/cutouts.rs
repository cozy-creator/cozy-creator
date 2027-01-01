//! Whom a shot takes over from another shot of its plan (`ShotRef::whom`): looked for in that shot's film and cut out of it before the shot is
//! made, so that they look the same in both (cl-1848).
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

use api::{calcifer::{Run, goes::{FINDER, FOUND, Still}}, error::Error, machine::Priority};
use axum::{
    extract::{Path as RoutePath, State},
    http::{HeaderMap, HeaderValue, header},
    response::Response,
};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{
    Shot, ShotRef, Timeline, unwrap_single_mention,
};

use super::{
    CANCELED, Doc, GONE, Kind, STOPPING, Target, UNMADE, UNSENT, Walk, cannot, folder, format,
    graph,
    media_type, vault, video_timeline,
};
use crate::{api::{Api, Refusal}, vlm};

/// The least of a film that's searched, in seconds: one frame may be blurred or show them from behind.
pub(super) const LEAST_S: f64 = 1.0;

/// By a reference's place among its shot's: the picture of whom it names, its hash and its file.
pub(super) type Cutouts = BTreeMap<usize, (String, PathBuf)>;

/// One picture that a shot needs of another shot's film.
pub(super) struct Wanted {
    pub at: usize,
    pub name: String,
    /// The film they're in, and what's asked of it.
    pub film: String,
    pub look: Value,
}

impl Wanted {
    /// What their picture is kept as: another film, moment or description is another picture. It begins with its film's hash, by which it goes with that
    /// film (`copies`).
    fn kept_as(&self) -> String { cutout_key(&self.film, &self.look) }

    pub(super) fn kept(&self, dir: &Path) -> Result<Option<(String, PathBuf)>, Error> { find_cached_cutout(dir, &self.kept_as()) }

    /// Is there once they were looked for and weren't found. It says that to a person; the next render looks again.
    pub(super) fn unfound(&self, dir: &Path) -> PathBuf {
        dir.join(self.kept_as()).with_extension("unfound")
    }
}

/// Where the pictures cut out of the project's films are kept.
pub(super) fn cutout_cache_dir(folder: &folder::Folder, home: &platform::paths::Home) -> Result<PathBuf, Error> {
    crate::private_io::cache(crate::private_io::of_path(&folder.dir)?.as_ref(), home.cache_dir().join("clips"), "clips")
}

/// What the picture that `look` asks of film `film` is kept as.
pub(super) fn cutout_key(film: &str, look: &Value) -> String {
    let hex = |digest: &str| digest.trim_start_matches("sha256:").to_owned();
    format!("{}-{:.16}", hex(film), hex(&format::digest(look)))
}

pub(super) fn find_cached_cutout(dir: &Path, key: &str) -> Result<Option<(String, PathBuf)>, Error> {
    let file = ["png", "webp", "jpg"].iter().map(|ext| dir.join(key).with_extension(ext)).find(|file| file.is_file());
    file.map(|file| Ok((folder::hash(&file)?, file))).transpose()
}

fn wanted_for(at: usize, one: &ShotRef, timeline: &Timeline, name: &str) -> Result<Option<Wanted>, Error> {
    let (ShotRef::ShotFrame { shot_id, selector, place, .. }, Some((who, looks))) = (one, one.whom()) else { return Ok(None) };
    let missing = || cannot(name, format!("shot {shot_id} has no film yet to take {who} over from"));
    let up = timeline.shot(shot_id).ok_or_else(missing)?;
    let film = up.take.as_ref().ok_or_else(missing)?;
    let from = selector.resolve_editorial_frame(up.frames, timeline.fps).map_err(|why| cannot(name, why.to_string()))?;
    let fps = timeline.fps.as_f64();
    let second = |frame: u32| f64::from(film.content_offset_frames + frame) / fps;
    let (began, until) = (second(0), second(up.frames));
    let from = second(from).min(until - LEAST_S).max(began);
    let look = json!({"looks": format!("{who}: {looks}"), "place": place, "from_s": from, "until_s": until});
    Ok(Some(Wanted { at, name: who.to_owned(), film: film.video_sha256.clone(), look }))
}

/// The pictures that `shot` needs of other shots' films.
pub(super) fn wanted_for_shot(name: &str, timeline: &Timeline, shot: &Shot) -> Result<Vec<Wanted>, Error> {
    shot.refs.iter().enumerate().filter_map(|(at, one)| wanted_for(at, one, timeline, name).transpose()).collect()
}

/// `GET /v1/projects/{id}/assets/{name}/shots/{shot}/refs/{index}/picture`: the picture of one of a
/// shot's references — its cached cutout when one was cut out of the source shot's film, else the
/// referenced frame extracted into `clips/<film-64-hex>-...`. Its header `Cozy-Picture` says which:
/// `cutout`, `frame`, or the whole frame of somebody who's `unsought` (not looked for yet) or
/// `unfound` (looked for, and H3 gets no picture of them). Returns 404 without starting any GPU work
/// when the source shot has no playing film yet.
pub(super) async fn picture(
    State(api): State<Arc<Api>>,
    RoutePath((id, name, shot_id, index)): RoutePath<(String, String, String, usize)>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let access = vault::admit_work(&project).await.map_err(Refusal)?;
    let home = api.machines.hubs.home().clone();
    let (opened, len, mime, digest, shows) = tokio::task::spawn_blocking(move || {
        let _read = access.here();
        let ((digest, path), shows) = resolve_ref_picture(&project.folder, &home, &name, &shot_id, index)?;
        let missing = |e: std::io::Error| {
            Refusal(Error::new(Kind::NotFound, "file_missing", format!("{} is missing: {e}.", path.display())))
        };
        let opened = folder::open_regular(&path).map_err(missing)?;
        let len = opened.metadata().map_err(missing)?.len();
        Ok::<_, Refusal>((opened, len, media_type(&path), digest, shows))
    })
    .await
    .map_err(|e| Refusal(Error::internal("ref_picture", e.to_string())))??;
    let hex = folder::hex_of(&digest);
    let mut response = crate::files::send(opened, len, mime, &format!("\"{hex}\""), &headers, false)
        .map_err(|e| Refusal(Error::new(Kind::Unavailable, "project_io", format!("Cozy couldn't read reference picture: {e}."))))?;
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
    response.headers_mut().insert("cozy-picture", HeaderValue::from_static(shows));
    Ok(response)
}

fn resolve_ref_picture(
    folder: &folder::Folder,
    home: &platform::paths::Home,
    name: &str,
    shot_id: &str,
    index: usize,
) -> Result<((String, PathBuf), &'static str), Refusal> {
    let (doc, lock) = (Doc::load(folder).map_err(Refusal)?, folder.lock().map_err(Refusal)?);
    let i = doc
        .find(name)
        .ok_or_else(|| Refusal(Error::new(Kind::NotFound, "asset_unknown", format!("There's no {name} in this project."))))?;
    let missing = || Refusal(Error::new(Kind::NotFound, "ref_picture_missing", "This reference has no picture yet."));
    let Some(raw_plan) = &doc.assets[i].video_timeline else { return Err(missing()) };
    let Ok(mut plan) = Timeline::from_value(raw_plan) else { return Err(missing()) };
    let stand = doc.stand(&lock);
    let order = plan
        .schedule()
        .map(|schedule| schedule.order)
        .unwrap_or_else(|_| plan.shots.iter().map(|s| s.id.clone()).collect());
    video_timeline::shots_now(&plan, &order, &doc, &lock, &stand, i, &BTreeSet::new(), None).put_in(&mut plan);
    let Some(shot) = plan.shot(shot_id) else { return Err(missing()) };
    let Some(one) = shot.refs.get(index) else { return Err(missing()) };
    let mut shows = "frame";
    let (target_id, selector) = match one {
        ShotRef::ShotFrame { shot_id: target_id, selector, .. } => {
            if let Ok(Some(wanted)) = wanted_for(index, one, &plan, &doc.assets[i].name) {
                let clips_dir = cutout_cache_dir(folder, home).map_err(Refusal)?;
                if let Some(kept) = wanted.kept(&clips_dir).map_err(Refusal)? {
                    return Ok((kept, "cutout"));
                }
                shows = if wanted.unfound(&clips_dir).is_file() { "unfound" } else { "unsought" };
            }
            (target_id.as_str(), *selector)
        }
        ShotRef::Mention { mention, .. } => {
            let Some(inner) = unwrap_single_mention(mention) else { return Err(missing()) };
            let Some(parsed) = graph::mention(inner) else { return Err(missing()) };
            let Some(selector) = parsed.frame() else { return Err(missing()) };
            (parsed.name, selector)
        }
        ShotRef::Digest { .. } => return Err(missing()),
    };
    let Some(up) = plan.shot(target_id) else { return Err(missing()) };
    let Some(film) = up.take.as_ref() else { return Err(missing()) };
    let Ok(local_frame) = selector.resolve_editorial_frame(up.frames, plan.fps) else { return Err(missing()) };
    let Some(video_path) = lock
        .files
        .get(&film.video_sha256)
        .filter(|f| folder.file_exists(&f.path))
        .and_then(|f| folder.path(&f.path))
    else {
        return Err(missing());
    };
    let file_frame = (film.content_offset_frames + local_frame) as usize;
    match video_timeline::extract_frame_ref(folder, home, &video_path, &film.video_sha256, file_frame) {
        Ok(kept) => Ok((kept, shows)),
        Err(err) if err.kind == Kind::Validation => Err(missing()),
        Err(err) => Err(Refusal(err)),
    }
}

impl Walk {
    /// Search `asks` of film `film` by `finder`, over, and its hold on what it made until that's kept: what `name`, made by `job`, needs first. `whom` are looked for, for a person: `Mara in Quay`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn searched(&self, job: &str, name: &str, film: &str, (finder, mut asks): (&str, Map<String, Value>), whom: &str, target: &Target, priority: Priority) -> Result<(Run, Arc<crate::Taking>), Error> {
        let api = self.host.api();
        let _row = self.films(name, &format!("looking for {whom}"));
        let taking = crate::Taking::new(&api.calcifer, film);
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
        asks.insert("video".to_owned(), json!(film));
        let search = async { self.host.wait(&vlm::run_call(&api, place, finder, asks).await?.id).await };
        let answered = tokio::select! {
            answered = search => answered,
            () = self.canceled(job) => return Err(Error::new(Kind::Validation, CANCELED, "The render was canceled.")),
        };
        if *api.stop_signal().borrow() || vault::closes(&self.project).await {
            return Err(Error::internal(STOPPING, "The project is closing. This goes on once it's open again."));
        }
        match answered {
            Ok(run) => Ok((run, taking)),
            // No machine took it: the video is still owed and has its turn again, as after a shot that wasn't sent.
            Err(why) if (why.code == UNSENT && why.metadata.is_some()) || ([UNSENT].iter().chain(&GONE).any(|code| why.code == *code) && self.place_again(job)) => {
                if let Some(missed) = why.metadata.clone().and_then(|missed| serde_json::from_value(missed).ok()) {
                    self.project.walker.lock().expect("walker lock").missed.insert(job.to_owned(), missed);
                }
                Err(Error::new(Kind::Unavailable, UNMADE, "Nobody could be looked for."))
            }
            // What looks for them isn't on this computer, and is large: the person is asked, as for the video's own models.
            Err(why) if let Some(bytes) = vlm::unagreed(&why).filter(|_| !self.asks_nobody(job)) => {
                self.waits_for_word(job, name, bytes, &["Qwen4".to_owned()], true)?;
                Err(Error::new(Kind::Unavailable, UNMADE, "Its person is asked first."))
            }
            // One that failed says nothing of who is in the film: the shot isn't made, and paid, without them. The next render looks again.
            Err(why) => {
                let said = format!("{name}: Cozy couldn't look for {whom}: {}", why.message);
                Err(why.with_message(said))
            }
        }
    }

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
        let mut films: BTreeMap<&str, Vec<&Wanted>> = BTreeMap::new();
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
        // Another shot of this render was refused the same model: its person is being asked, once for both.
        if !films.is_empty() && self.project.walker.lock().expect("walker lock").asked.contains_key(job) {
            return Err(Error::new(Kind::Unavailable, UNMADE, "Its person is asked first."));
        }
        for (film, whom) in films {
            let names = whom.iter().map(|one| one.name.as_str()).collect::<Vec<_>>().join(", ");
            let asks = Map::from_iter([("look_for".to_owned(), whom.iter().map(|one| one.look.clone()).collect())]);
            let (run, taking) = self.searched(job, name, film, (FINDER, asks), &format!("{names} in another shot"), target, priority).await?;
            let access = vault::admit_work(&self.project).await?;
            tokio::task::block_in_place(|| {
                let _read = access.here();
                let dir = kept_in()?;
                keep_found(name, &run, &dir, |n| whom.get(n).map(|one| (one.kept_as(), one.name.as_str())))?;
                for one in &whom {
                    cut.extend(one.kept(&dir)?.map(|kept| (one.at, kept)));
                }
                for one in whom.iter().filter(|one| !cut.contains_key(&one.at)) {
                    std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(one.unfound(&dir), "")).map_err(|why| cannot(name, why.to_string()))?;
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

/// Keeps in `dir` what search `run` found, once it's all here (`Host::wait`): `whom` says of the n-th it was asked for what their picture is kept as, and
/// their name. An error if one that was found can't be kept: that isn't nobody found.
pub(super) fn keep_found<'a>(name: &str, run: &Run, dir: &Path, whom: impl Fn(usize) -> Option<(String, &'a str)>) -> Result<(), Error> {
    for (n, still) in Still::of(run) {
        let Some((key, who)) = whom(n) else { continue };
        let lost = |why: String| cannot(name, format!("the picture of {who} that was found can't be kept: {why}"));
        let file = run.output.iter().find(|output| output.name == FOUND && output.index == still.index).and_then(|output| output.path.as_deref());
        let file = vault::resolve_path(file.ok_or_else(|| lost("it didn't arrive here".into()))?)?;
        keep_cutout(dir, &key, &file).map_err(|why| lost(why.to_string()))?;
    }
    Ok(())
}

/// `file` as `dir/<name>`, with its own ending, whole or not at all.
pub(super) fn keep_cutout(dir: &Path, name: &str, file: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut whole = tempfile::NamedTempFile::new_in(dir)?;
    std::io::copy(&mut std::fs::File::open(file)?, &mut whole)?;
    let ending = file.extension().and_then(|ending| ending.to_str()).filter(|ending| ["png", "webp", "jpg"].contains(ending)).unwrap_or("png");
    whole.persist(dir.join(name).with_extension(ending)).map(drop).map_err(|error| error.error)
}
