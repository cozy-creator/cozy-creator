//! Whom a shot takes over from another shot of its plan (`ShotRef::whom`): looked for in that shot's film and cut out of it before the shot is
//! made, so that they look the same in both (cl-1848).
use std::{collections::BTreeMap, path::{Path, PathBuf}};

use api::{calcifer::goes::{FINDER, FOUND, Still}, error::Error, machine::Priority};
use serde_json::{Map, Value, json};
use strassen_media::timeline::{Shot, ShotRef, Timeline};

use super::{CANCELED, GONE, Kind, STOPPING, Target, UNMADE, UNSENT, Walk, cannot, folder, format, vault};
use crate::vlm;

/// The least of a film that's searched, in seconds: one frame may be blurred or show them from behind.
const LEAST_S: f64 = 1.0;

/// By a reference's place among its shot's: the picture of whom it names, its hash and its file.
pub(super) type Cutouts = BTreeMap<usize, (String, PathBuf)>;

struct Wanted<'a> {
    at: usize,
    name: &'a str,
    /// The film they're in, and what's asked of it.
    film: &'a str,
    look: Value,
}

impl Wanted<'_> {
    /// What their picture is kept as: another film, moment or description is another picture. It begins with its film's hash, by which it goes with that
    /// film (`copies`).
    fn kept_as(&self) -> String {
        let hex = |digest: &str| digest.trim_start_matches("sha256:").to_owned();
        format!("{}-{:.16}", hex(self.film), hex(&format::digest(&self.look)))
    }

    fn kept(&self, dir: &Path) -> Result<Option<(String, PathBuf)>, Error> {
        let file = ["png", "webp", "jpg"].iter().map(|ext| dir.join(self.kept_as()).with_extension(ext)).find(|file| file.is_file());
        file.map(|file| Ok((folder::hash(&file)?, file))).transpose()
    }
}

fn wanted<'a>(name: &str, timeline: &'a Timeline, shot: &'a Shot) -> Result<Vec<Wanted<'a>>, Error> {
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
        all.push(Wanted { at, name: who, film: &film.video_sha256, look });
    }
    Ok(all)
}

impl Walk {
    /// The pictures of whom `shot` of box `name` takes over from other shots, and a warning for each who isn't in that shot's film: this one is made
    /// without them. An error if that couldn't be looked for.
    pub(super) async fn cut_out(&self, job: &str, name: &str, timeline: &Timeline, shot: &Shot, target: &Target, priority: Priority) -> Result<(Cutouts, Vec<String>), Error> {
        let wanted = wanted(name, timeline, shot)?;
        let (mut cut, mut warnings) = (Cutouts::new(), vec![]);
        if wanted.is_empty() {
            return Ok((cut, warnings));
        }
        let kept_in = || crate::private_io::cache(crate::private_io::of_path(&self.folder().dir)?.as_ref(), self.host.home().cache_dir().join("clips"), "clips");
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
                        None => films.entry(one.film).or_default().push(one),
                    }
                }
                Ok::<_, Error>(())
            })?;
        }
        let api = self.host.api();
        // Another shot of this render was refused the same model: its person is being asked, once for both.
        if !films.is_empty() && self.project.walker.lock().expect("walker lock").asked.contains_key(job) {
            return Err(Error::new(Kind::Unavailable, UNMADE, "Its person is asked first."));
        }
        for (film, whom) in films {
            let names = whom.iter().map(|one| one.name).collect::<Vec<_>>().join(", ");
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
                    keep(&dir, &one.kept_as(), &file).map_err(|why| lost(why.to_string()))?;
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
fn keep(dir: &Path, name: &str, file: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut whole = tempfile::NamedTempFile::new_in(dir)?;
    std::io::copy(&mut std::fs::File::open(file)?, &mut whole)?;
    let ending = file.extension().and_then(|ending| ending.to_str()).filter(|ending| ["png", "webp", "jpg"].contains(ending)).unwrap_or("png");
    whole.persist(dir.join(name).with_extension(ending)).map(drop).map_err(|error| error.error)
}
