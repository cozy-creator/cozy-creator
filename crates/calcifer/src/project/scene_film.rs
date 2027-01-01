//! A Scene as the page plays it (cl-1959): where everybody is, and each shot's grey clip and first picture. All of it is drawn in memory as it's asked
//! for, and nothing of it is kept on any disk.
use std::{process::Command, sync::Arc};

use api::{calcifer::project::{SceneFilm, SceneMoment, ScenePerson, SceneShot, SceneThing}, error::{Error, Kind}};
use axum::{Json, extract::{Path, State}, http::{HeaderValue, header}, response::{IntoResponse, Response}};
use scene::{Checked, Pose, Shot, Stance};
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use strassen_media::image::encode_png_rgb;

use super::{host::Host, scene_plan, thumbs, vault};
use crate::api::{Api, Refusal};

/// A clip's size is what the video model takes.
const SIZE: (usize, usize) = (1280, 704);
const STILL: (usize, usize) = (480, 264);
const A_SECOND: f64 = 4.;

fn refused(kind: Kind, code: &'static str, said: impl Into<String>) -> Refusal {
    Refusal(Error::new(kind, code, said.into()))
}

/// The Scene of box `name`, and what names it as it is now.
async fn read(api: &Arc<Api>, id: &str, name: &str) -> Result<(scene_plan::Plan, String), Refusal> {
    let project = api.projects.get(api, id)?;
    let access = vault::admit_work(&project).await.map_err(Refusal)?;
    let held = tokio::task::block_in_place(|| {
        let _read = access.here();
        project.folder.reading_boxes(|written| written.get(name).and_then(|held| held.get(scene_plan::FIELD)).filter(|scene| !scene.is_null()).cloned())
    }).map_err(Refusal)?;
    let held: Value = held.ok_or_else(|| refused(Kind::NotFound, "scene_unknown", format!("{name} is no Scene.")))?;
    let plan = scene_plan::read(&held).map_err(|_| refused(Kind::Validation, "scene_broken", format!("{name} can't be drawn as it stands.")))?;
    let rev = Sha256::digest(held.to_string()).iter().take(8).map(|byte| format!("{byte:02x}")).collect();
    Ok((plan, rev))
}

/// The top of somebody's head.
fn crown(height: f64, body: &Stance) -> [f64; 3] {
    let (s, c) = body.turn.to_radians().sin_cos();
    let (off, up) = match body.pose {
        Pose::Stands => (0., height + 0.04),
        Pose::Sits => (0., 0.98),
        Pose::Lies => (0.78, 0.34),
    };
    [body.at[0] - s * off, body.at[1] + c * off, body.z + up]
}

fn moment(scene: &Checked, room: usize, t: f64, filmed: Option<&Shot>) -> SceneMoment {
    let camera = filmed.map(|shot| shot.camera(t));
    let people = scene.places(room, t).people.into_iter().zip(&scene.people).filter_map(|(body, person)| {
        let body = body?;
        let head = camera.and_then(|camera| {
            let [x, y, ahead] = camera.point(crown(person.height, &body), SIZE.0, SIZE.1);
            let at = [x / SIZE.0 as f64, y / SIZE.1 as f64];
            (ahead > 0.1 && (0. ..=1.).contains(&at[0]) && (-0.2..=1.).contains(&at[1])).then_some(at)
        });
        Some(ScenePerson { name: person.name.clone(), at: body.at, turn: body.turn, head })
    }).collect();
    SceneMoment { people, camera: camera.map(|camera| [[camera.pos[0], camera.pos[1]], [camera.aim[0], camera.aim[1]]]) }
}

fn film(plan: &scene_plan::Plan, rev: String) -> Result<SceneFilm, String> {
    let (scene, shots) = plan.scene()?;
    let (mut from, mut all) = (0., vec![]);
    for shot in &shots {
        let seconds = f64::from(shot.seconds);
        let filmed = scene.shots.iter().find(|held| held.name == shot.name);
        let Some(room) = filmed.map(|held| held.room) else {
            // Nobody and nothing of it is there, and so there's nothing of it on the plan either.
            all.push(SceneShot { name: shot.name.clone(), place: shot.place.clone(), seconds, goes_on: shot.goes_on, filmed: false, room: shot.room.map(|[w, d, _]| [w, d]), things: vec![], does: shot.stories.clone(), moments: vec![] });
            from += seconds;
            continue;
        };
        let begins = scene.places(room, from + 0.01);
        let things = scene.things.iter().zip(begins.things).filter(|(thing, _)| !thing.name.is_empty()).filter_map(|(thing, laid)| {
            let ([x, y, _], turn) = laid?;
            let [w, d, _] = thing.size;
            Some(SceneThing { name: thing.name.clone(), at: [x, y], size: if turn.to_radians().sin().abs() > 0.7 { [d, w] } else { [w, d] } })
        }).collect();
        let moments = (0..=(seconds * A_SECOND) as u32).map(|i| moment(&scene, room, from + (f64::from(i) / A_SECOND).min(seconds - 0.01), filmed)).collect();
        all.push(SceneShot { name: shot.name.clone(), place: shot.place.clone(), seconds, goes_on: shot.goes_on, filmed: true, room: shot.room.map(|[w, d, _]| [w, d]), things, does: shot.stories.clone(), moments });
        from += seconds;
    }
    let people = scene.people.iter().map(|person| (person.name.clone(), format!("#{}", person.colour.map(|part| format!("{part:02x}")).concat()))).collect();
    Ok(SceneFilm { rev, people, shots: all })
}

pub(super) async fn show(State(api): State<Arc<Api>>, Path((id, name)): Path<(String, String)>) -> Result<Json<SceneFilm>, Refusal> {
    let (plan, rev) = read(&api, &id, &name).await?;
    let film = tokio::task::block_in_place(|| film(&plan, rev)).map_err(|why| refused(Kind::Validation, "scene_broken", format!("{name}: {why}")))?;
    Ok(Json(film))
}

/// `{n}.mp4`, a shot's clip, or `{n}.png`, its first picture.
pub(super) async fn picture(State(api): State<Arc<Api>>, Path((id, name, file)): Path<(String, String, String)>) -> Result<Response, Refusal> {
    let unknown = || refused(Kind::NotFound, "scene_shot_unknown", format!("{name} has no {file}."));
    let (number, ext) = file.split_once('.').and_then(|(number, ext)| Some((number.parse::<usize>().ok()?.checked_sub(1)?, ext))).ok_or_else(unknown)?;
    let (plan, _) = read(&api, &id, &name).await?;
    let broken = |why: String| refused(Kind::Validation, "scene_broken", format!("{name}: {why}"));
    let (scene, at) = tokio::task::block_in_place(|| {
        let (scene, shots) = plan.scene().map_err(broken)?;
        let at = shots.get(number).and_then(|shot| scene.shots.iter().position(|held| held.name == shot.name));
        Ok::<_, Refusal>((scene, at))
    })?;
    let at = at.ok_or_else(unknown)?;
    let (bytes, kind) = match ext {
        "png" => {
            let shot = &scene.shots[at];
            let drawn = tokio::task::block_in_place(|| {
                // Its middle: whoever comes in is there by then.
                let t = (shot.from + shot.to) / 2.;
                let picture = scene.draw(shot.room, t, &shot.camera(t), STILL.0, STILL.1);
                encode_png_rgb(&picture.data, picture.width as u32, picture.height as u32)
            });
            (drawn.map_err(|why| refused(Kind::Internal, "scene_picture", why.to_string()))?, "image/png")
        }
        "mp4" => {
            let (ffmpeg, _) = Host::new(&api).ffmpeg().await.map_err(Refusal)?;
            let _turn = thumbs::FFMPEGS.acquire().await.expect("ffmpeg turns never close");
            let drawn = tokio::task::spawn_blocking(move || scene.clip(at, SIZE.0, SIZE.1, Command::new(ffmpeg))).await;
            let drawn = drawn.map_err(|why| refused(Kind::Internal, "scene_clip", why.to_string()))?;
            (drawn.map_err(|why| refused(Kind::Internal, "scene_clip", why.to_string()))?, "video/mp4")
        }
        _ => return Err(unknown()),
    };
    let mut response = bytes.into_response();
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
    Ok(response)
}
