//! What a watched film is looked at beside (cl-1910): the picture that H3 was given of whoever its shot takes over, and how the shot ends that it goes on
//! from. Without them Qwen4 judged "the same one" by its own words about a film it no longer saw.
use std::collections::BTreeSet;

use api::error::{Error, Kind};
use strassen_media::timeline::{ShotRef, extract_watch_frames_png, watch_picture_png};

use super::{Doc, Project, cutouts, director_loop::WATCH_FRAME_MAX_EDGE, video_timeline};

/// One picture beside a film.
pub(super) struct Beside {
    /// What it shows, as Qwen4 is told.
    pub shows: String,
    /// The film it's from.
    pub film: String,
    /// None: H3 had no picture of them either.
    pub png: Option<Vec<u8>>,
}

fn unreadable(why: impl std::fmt::Display) -> Error { Error::new(Kind::Validation, "watch_shot_beside", format!("Couldn't read a picture to compare the film with: {why}")) }

/// What film `film_id` of shot `shot_id` is looked at beside. Nothing if it was made for something else than the shot says now: H3 was given other pictures.
pub(super) fn beside(project: &Project, home: &platform::paths::Home, name: &str, shot_id: &str, film_id: &str) -> Result<Vec<Beside>, Error> {
    let folder = &project.folder;
    let (doc, lock) = (Doc::load(folder)?, folder.lock()?);
    let Some(i) = doc.find(name) else { return Ok(vec![]) };
    let Some(mut plan) = doc.assets[i].video_timeline.as_ref().and_then(|raw| video_timeline::parse(raw).ok().flatten()) else { return Ok(vec![]) };
    let Ok(schedule) = plan.schedule() else { return Ok(vec![]) };
    let now = video_timeline::shots_now(&plan, &schedule.order, &doc, &lock, &doc.stand(&lock), i, &BTreeSet::new(), None);
    now.put_in(&mut plan);
    let Some(shot) = plan.shot(shot_id) else { return Ok(vec![]) };
    let film = lock.asset(&doc.assets[i].name).and_then(|held| held.films_of(&shot.id).into_iter().find(|film| film.id == film_id));
    let suits = |of: &super::folder::OfShot| now.says.get(&shot.id).is_some_and(|says| of.suits(says, shot.frames));
    if !film.and_then(|film| film.of_shot.as_ref()).is_some_and(suits) {
        return Ok(vec![]);
    }
    let dir = cutouts::cutout_cache_dir(folder, home)?;
    let mut all = Vec::new();
    for one in cutouts::wanted_for_shot(name, &plan, shot)? {
        let Some(ShotRef::ShotFrame { shot_id: from, .. }) = shot.refs.get(one.at) else { continue };
        let png = one.kept(&dir)?.map(|(_, path)| watch_picture_png(&path, WATCH_FRAME_MAX_EDGE).map_err(unreadable)).transpose()?;
        let shows = match &png {
            Some(_) => format!("`{}` as cut out of shot `{from}`: the picture H3 was given of them", one.name),
            None => {
                let why = if one.unfound(&dir).is_file() { "wasn't found" } else { "hasn't been looked for yet" };
                format!("`{}` {why} in shot `{from}`: there's no picture of them, so say nothing of whether it's the same one", one.name)
            }
        };
        all.push(Beside { shows, film: one.film, png });
    }
    if let Some(from) = &shot.continue_from
        && let Some(up) = plan.shot(&from.shot_id)
        && let Some(take) = &up.take
        && let Some(path) = lock.files.get(&take.video_sha256).filter(|file| folder.file_exists(&file.path)).and_then(|file| folder.path(&file.path))
    {
        let last = take.content_offset_frames + from.out_frame.unwrap_or(up.frames).saturating_sub(1);
        let still = extract_watch_frames_png(&path, &[f64::from(last) / plan.fps.as_f64().max(1.0)], WATCH_FRAME_MAX_EDGE, None).map_err(unreadable)?;
        let png = still.into_iter().next().map(|(_, png)| png);
        all.push(Beside { shows: format!("how shot `{}` ends, from where this one goes on", from.shot_id), film: take.video_sha256.clone(), png });
    }
    Ok(all)
}
