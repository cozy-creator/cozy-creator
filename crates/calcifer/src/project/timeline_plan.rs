//! `plan_timeline`, by which a chat makes a film (cl-1913): it makes and changes shots, which are Video boxes of their own, and says what the film
//! on a Timeline shows, one clip after another. All of a call is written in one transaction, by the way that `cozy apply` writes, or nothing is and
//! every fault is named.
use std::{collections::BTreeSet, sync::Arc};

use api::{
    calcifer::{
        node::{self, Apply},
        project::{Clip, Timeline, Track},
        tool::{EDIT, EDIT_FPS, FieldRole, PLATFORM, Tool, ToolField},
    },
    error::{Error, Kind},
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use super::{
    Project,
    apply::{self, Worked},
    folder::{self, Folder, Lock, NodeSnapshot},
    format,
    functions::{self, Takes},
    graph::{self, Graph, name_key},
    chat::Saw,
    history, nodes, tools, vlm_routes,
    written::{Boxed, Written},
};
use crate::{
    api::Api,
    toolbox,
};

/// What a model reads of it.
pub(super) const ABOUT: &str = include_str!("timeline_plan.md");
/// How far the film may be from the length its person asked for, in seconds.
const NEAR_S: f64 = 0.5;

/// What's wrong with a call, for the model to mend.
#[derive(Clone, Debug, PartialEq)]
struct Wrong {
    path: String,
    message: String,
}

fn wrong(path: impl Into<String>, message: impl Into<String>) -> Wrong {
    Wrong { path: path.into(), message: message.into() }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShotAsked {
    shot: String,
    prompt: Option<String>,
    seconds: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClipAsked {
    clip: String,
    from_s: Option<f64>,
    to_s: Option<f64>,
    seconds: Option<f64>,
}

/// A call.
#[derive(Debug, Default)]
struct Asked {
    name: String,
    length_s: Option<f64>,
    aspect_ratio: Option<String>,
    shots: Vec<ShotAsked>,
    film: Option<Vec<ClipAsked>>,
}

pub(super) fn parameters() -> Value {
    json!({
        "type": "object",
        "required": ["name"],
        "additionalProperties": false,
        "properties": {
            "name": {"type": "string", "description": "The Timeline's name. One that no box has makes a new Timeline"},
            "length_s": {"type": "number", "description": "How long the whole film is to be, in seconds, only if the person said so"},
            "aspect_ratio": {"type": "string", "description": "The film's shape, such as 16:9 or 9:16, only if the person said something of it"},
            "shots": {
                "type": "array",
                "description": "The shots to make or to change. A name that no box has makes a new shot",
                "items": {
                    "type": "object",
                    "required": ["shot"],
                    "additionalProperties": false,
                    "properties": {
                        "shot": {"type": "string", "description": "Its name: letters, digits, _ and -, such as Quay_at_dawn"},
                        "prompt": {"type": "string", "description": "All its words. A new shot needs them"},
                        "seconds": {"type": "number", "description": "How long it is. A new shot needs it, here or in `film`"},
                    },
                },
            },
            "film": {
                "type": "array",
                "description": "All clips of the film in their order, those that stay too. Left out: the clips stay, and new shots go to the end",
                "items": {
                    "type": "object",
                    "required": ["clip"],
                    "additionalProperties": false,
                    "properties": {
                        "clip": {"type": "string", "description": "The name of a shot, or of any video or picture of the project"},
                        "from_s": {"type": "number", "description": "Only a part of it: where in it that begins"},
                        "to_s": {"type": "number", "description": "Only a part of it: where in it that ends"},
                        "seconds": {"type": "number", "description": "How long it plays. A shot is made that long"},
                    },
                },
            },
        },
    })
}

fn items<T: DeserializeOwned>(given: &Map<String, Value>, key: &str, wrongs: &mut Vec<Wrong>) -> Option<Vec<T>> {
    let list = given.get(key)?.as_array()?;
    let read = list.iter().enumerate().filter_map(|(n, item)| T::deserialize(item).map_err(|why| wrongs.push(wrong(format!("{key}[{n}]"), why.to_string()))).ok());
    Some(read.collect())
}

/// `given`, held to `parameters` but for what's in its lists, or all that's wrong with those.
fn parse(given: &Map<String, Value>) -> Result<Asked, Vec<Wrong>> {
    let mut wrongs = vec![];
    let words = |key: &str| given.get(key).and_then(Value::as_str).map(str::trim).filter(|words| !words.is_empty()).map(str::to_owned);
    let asked = Asked {
        name: words("name").unwrap_or_default(),
        length_s: given.get("length_s").and_then(Value::as_f64),
        aspect_ratio: words("aspect_ratio"),
        shots: items(given, "shots", &mut wrongs).unwrap_or_default(),
        film: items(given, "film", &mut wrongs),
    };
    if wrongs.is_empty() { Ok(asked) } else { Err(wrongs) }
}

/// What the model reads of them.
fn told(wrongs: &[Wrong]) -> Error {
    let lines: Vec<String> = wrongs.iter().map(|one| if one.path.is_empty() { one.message.clone() } else { format!("{}: {}", one.path, one.message) }).collect();
    Error::new(Kind::Validation, "function_call", format!("Mend all of this and call it again:\n{}", lines.join("\n")))
}

pub(super) fn is_timeline(held: &Boxed) -> bool {
    held.get("tool").and_then(Value::as_str).is_some_and(|tool| node::plain(tool.trim()).trim_start_matches("_/") == EDIT)
}

fn clips_of(held: &Boxed) -> Vec<Clip> {
    held.get("tracks").map(tools::clips_of).unwrap_or_default()
}

fn fps_of(held: &Boxed) -> f64 {
    tools::Canvas::of(&held.map(), &mut vec![]).fps
}

fn bare(name: &str) -> &str {
    name.trim().trim_start_matches('<').trim_end_matches('>').trim()
}

/// The box a clip is of, without its take.
fn shows(clip: &Clip) -> &str {
    let inner = bare(&clip.clip);
    graph::mention(inner).map_or(inner, |read| read.name)
}

fn kind_of(held: &Boxed, lock: &Lock, folder: &Folder) -> String {
    nodes::view(held, lock, folder).kind.to_string()
}

/// What box `held` has made, or its take `version`: whether it's a picture, and how long it lasts otherwise. None: nothing, or nobody knows yet.
fn made_of(held: &Boxed, version: Option<u32>, lock: &Lock) -> Option<(bool, f64)> {
    let asset = lock.asset(&held.name)?;
    let take = version.map_or_else(|| asset.latest_succeeded(), |number| asset.versions.iter().find(|version| version.number == number))?;
    let file = lock.files.get(take.main()?)?;
    let picture = file.field() == "image";
    (picture || file.lasts_ms() > 0).then(|| (picture, file.lasts_ms() as f64 / 1000.0))
}

/// How many frames of the film a clip fills. None: nobody can say yet.
fn frames_of(clip: &Clip, fps: f64, written: &Written, lock: &Lock, lasts: impl Fn(&Boxed) -> Option<f64>) -> Option<u64> {
    if let Some(frames) = clip.frames {
        return Some(frames);
    }
    let first = clip.first.unwrap_or_default();
    if let Some(out) = clip.out {
        return Some(out.saturating_sub(first));
    }
    let held = written.get(shows(clip))?;
    let seconds = match made_of(held, graph::mention(bare(&clip.clip)).and_then(|read| read.version), lock) {
        Some((true, _)) => tools::STILL_S,
        Some((false, seconds)) => seconds,
        None => lasts(held)?,
    };
    Some(((seconds * fps).round() as u64).saturating_sub(first))
}

/// The films that show box `name`, each with its clips in order: which is the first shot, only that says.
pub(super) fn films_of(written: &Written, name: &str) -> Vec<(String, Vec<String>)> {
    let films = written.boxes.iter().filter(|held| is_timeline(held)).map(|held| (held.name.clone(), clips_of(held).iter().map(|clip| bare(&clip.clip).to_owned()).collect::<Vec<_>>()));
    films.filter(|(_, clips)| clips.iter().any(|clip| name_key(graph::mention(clip).map_or(clip, |read| read.name)) == name_key(name))).collect()
}

/// The clips of the film on `held`, each by its box and take, in order.
pub(super) fn clips(held: &Boxed) -> Vec<String> {
    clips_of(held).iter().map(|clip| bare(&clip.clip).to_owned()).collect()
}

/// How long box `name` plays by itself. None: a picture, or nobody knows yet.
pub(super) fn lasts(api: &Api, read: &NodeSnapshot, name: &str) -> Option<f64> {
    let length = |held: &Boxed| {
        let tool = toolbox::installed_tool(api, held.get("tool")?.as_str()?)?;
        let field = length_of(&tool)?;
        held.get(&field.field).or(field.default.as_ref())?.as_f64()
    };
    let made = |held: &Boxed| made_of(held, None, &read.lock);
    let held = read.written.get(name.split('.').next()?)?;
    match made(held) {
        Some((true, _)) => None,
        Some((false, seconds)) => Some(seconds),
        None => length(held),
    }
}

/// The film on `held` in a line: how long it is, and its shots in order with the length of each.
pub(super) fn line(written: &Written, lock: &Lock, held: &Boxed) -> String {
    let fps = fps_of(held);
    let clips = clips_of(held);
    let each: Vec<Option<f64>> = clips.iter().map(|clip| frames_of(clip, fps, written, lock, |_| None).map(|frames| (frames as f64 / fps * 100.0).round() / 100.0)).collect();
    let shots = clips.iter().zip(&each).enumerate().map(|(n, (clip, seconds))| format!("{} {}{}", n + 1, bare(&clip.clip), seconds.map_or_else(String::new, |seconds| format!(" {seconds} s")))).collect::<Vec<_>>().join(", ");
    let all = each.into_iter().sum::<Option<f64>>().map_or_else(String::new, |all| format!("{all} s: "));
    format!("{all}{shots}")
}

/// What the films would lose with box `name`, in a sentence each: its clips, or who their shots show.
pub(super) fn uses(written: &Written, name: &str) -> Vec<String> {
    let is = |other: &str| name_key(other) == name_key(name);
    let mentions = |shot: &str| written.get(shot).is_some_and(|held| graph::mentions_in(&Value::Object(held.map())).iter().filter_map(|inner| graph::mention(inner)).any(|read| is(read.name)));
    let films = written.boxes.iter().filter(|held| is_timeline(held) && !is(&held.name));
    films.flat_map(|film| {
        let clips = clips_of(film);
        let at: Vec<String> = clips.iter().enumerate().filter(|(_, clip)| is(shows(clip))).map(|(n, _)| (n + 1).to_string()).collect();
        let shots: BTreeSet<&str> = clips.iter().map(shows).filter(|shot| !is(shot) && mentions(shot)).collect();
        let numbered = history::listing(&at.iter().map(String::as_str).collect::<Vec<_>>());
        let clip = (!at.is_empty()).then(|| format!("It's clip {numbered} of {} in the film {}, which would have a gap there.", clips.len(), film.name));
        let shown = (!shots.is_empty()).then(|| format!("In the film {}, {} what it shows, and couldn't any more once rendered again.", film.name, match shots.len() {
            1 => format!("the shot {} uses", shots.first().expect("one")),
            _ => format!("the shots {} use", history::listing(&shots.iter().copied().collect::<Vec<_>>())),
        }));
        clip.into_iter().chain(shown).collect::<Vec<_>>()
    }).collect()
}

/// The words a call `given` has for each shot, and the box and its field they go to if it's there.
pub(super) fn prompts<'a>(api: &Api, written: &'a Written, given: &'a Map<String, Value>) -> Vec<(Option<(&'a Boxed, String)>, &'a str)> {
    let shots = given.get("shots").and_then(Value::as_array).into_iter().flatten();
    shots.filter_map(|shot| {
        let held = shot.get("shot").and_then(Value::as_str).and_then(|name| written.get(bare(name)));
        Some((held.and_then(|held| Some((held, prompt_of(api, held)?))), shot.get("prompt")?.as_str()?))
    }).collect()
}

/// The field its tool reads the words of `held` from.
pub(super) fn prompt_of(api: &Api, held: &Boxed) -> Option<String> {
    Some(field_of(&toolbox::installed_tool(api, held.get("tool")?.as_str()?)?, FieldRole::Prompt)?.field.clone())
}

/// Where box `name` plays: each film, the number of its first clip there, and how many the film has.
pub(super) fn places_of(written: &Written, name: &str) -> Vec<(String, usize, usize)> {
    let shows = |clip: &String| name_key(graph::mention(clip).map_or(clip.as_str(), |read| read.name)) == name_key(name);
    films_of(written, name).into_iter().filter_map(|(film, clips)| Some((film, clips.iter().position(shows)? + 1, clips.len()))).collect()
}

/// The film on Timeline `name` as a chat reads it, with what each of its shots says, and those shots as it knows them then. None: the box is no Timeline.
pub(super) fn state(folder: &Folder, name: &str) -> Result<Option<(Map<String, Value>, Vec<Saw>)>, Error> {
    let NodeSnapshot { written, lock, heads, .. } = folder.node_snapshot()?;
    let Some(held) = written.get(name).filter(|held| is_timeline(held)) else { return Ok(None) };
    let (fps, clips) = (fps_of(held), clips_of(held));
    let at = |frames: u64| (frames as f64 / fps * 100.0).round() / 100.0;
    let film: Vec<Value> = clips.iter().map(|clip| {
        let mut said = Map::from_iter([("clip".to_owned(), json!(bare(&clip.clip)))]);
        let points = [("from_s", clip.first), ("to_s", clip.out), ("seconds", clip.frames)];
        said.extend(points.into_iter().filter_map(|(key, frames)| Some((key.to_owned(), json!(at(frames?))))));
        Value::Object(said)
    }).collect();
    let mut told = BTreeSet::new();
    let mut known = vec![];
    let shots: Vec<Value> = clips.iter().filter_map(|clip| written.get(shows(clip))).filter(|held| told.insert(held.name.clone())).map(|held| {
        let fields: Map<String, Value> = held.map().into_iter().filter(|(field, value)| !PLATFORM.contains(&field.as_str()) && !value.is_null()).collect();
        let takes = lock.asset(&held.name).map_or(0, |asset| asset.versions.len());
        known.push(Saw { name: held.name.clone(), id: held.id.clone(), etag: held.etag(), rev: Some(node::rev_of(&heads)), only: None, left: vec![] });
        json!({ "shot": held.name, "kind": kind_of(held, &lock, folder), "takes": takes, "fields": fields })
    }).collect();
    let lasts: Option<u64> = clips.iter().map(|clip| frames_of(clip, fps, &written, &lock, |_| None)).sum();
    Ok(Some((Map::from_iter([("length_s".to_owned(), json!(lasts.map(at))), ("film".to_owned(), film.into()), ("shots".to_owned(), shots.into())]), known)))
}

pub(super) fn field_of(tool: &Tool, role: FieldRole) -> Option<&ToolField> {
    tool.fields.iter().find(|field| field.role == Some(role))
}

fn length_of(tool: &Tool) -> Option<&ToolField> {
    field_of(tool, FieldRole::Duration)
}

/// Whether `tool` makes a video out of words and a length.
fn makes_shots(tool: &Tool) -> bool {
    tool.makes == "video" && field_of(tool, FieldRole::Prompt).is_some() && length_of(tool).is_some()
}

/// The model a new shot gets: that of the newest video, else the built-in one ranked first.
fn maker(api: &Api, written: &Written) -> Option<Tool> {
    let newest = written.boxes.iter().rev().filter_map(|held| held.get("tool")?.as_str()).filter(|tool| !tool.trim().is_empty());
    let newest = newest.filter_map(|tool| toolbox::installed_tool(api, tool)).find(|tool| tool.function.is_empty() && makes_shots(tool));
    newest.or_else(|| {
        let mut models: Vec<Tool> = api::builtins::tools().into_iter().filter(|tool| tool.function.is_empty() && !tool.hidden_in_palette && makes_shots(tool)).collect();
        // The first of those ranked alike, as they're listed.
        models.sort_by_key(|tool| std::cmp::Reverse(tool.router_priority));
        models.into_iter().next()
    })
}

/// A name for a box, out of the one the model gave.
pub(super) fn as_name(given: &str) -> String {
    let name: String = bare(given).chars().map(|c| if c.is_alphanumeric() || matches!(c, '_' | '-') { c } else { '_' }).collect();
    name.trim_matches('_').to_owned()
}

/// A call worked out against the project as it was read.
struct Draft {
    /// The Timeline, by the name it has or gets.
    name: String,
    /// What's written: the shots, and the Timeline itself.
    nodes: Map<String, Value>,
    made: Vec<String>,
    changed: Vec<String>,
    /// Shots whose words it writes over.
    over: Vec<String>,
    before: Vec<Clip>,
    after: Vec<Clip>,
    /// What there is to know of it.
    notes: Vec<String>,
    /// Of the film. None: not all of it can be known yet.
    length_s: Option<f64>,
}

/// Which box of `written` a clip or a shot names, without a take.
fn boxed<'a>(written: &'a Written, name: &str) -> Option<&'a Boxed> {
    let inner = bare(name);
    written.get(graph::mention(inner).map_or(inner, |read| read.name))
}

/// The shots and the film of `asked` with how long a clip plays said of its shot.
fn meant(api: &Api, read: &NodeSnapshot, asked: &Asked, fps: f64) -> (Vec<ShotAsked>, Option<Vec<ClipAsked>>, Vec<Wrong>) {
    let NodeSnapshot { written, lock, .. } = read;
    let (mut shots, mut film, mut wrongs) = (asked.shots.clone(), asked.film.clone(), vec![]);
    let same = |a: &str, b: &str| name_key(&as_name(a)) == name_key(&as_name(b));
    let tool = |held: &Boxed| held.get("tool").and_then(Value::as_str).map(str::trim).filter(|tool| !tool.is_empty()).map(str::to_owned);
    // One whose tool isn't here may be a shot.
    let no_shot = |held: &Boxed| tool(held).is_none_or(|tool| toolbox::installed_tool(api, &tool).is_some_and(|tool| !makes_shots(&tool)));
    for (n, clip) in film.iter_mut().flatten().enumerate() {
        let Some(seconds) = clip.seconds.filter(|seconds| *seconds > 0.0) else { continue };
        let version = graph::mention(bare(&clip.clip)).and_then(|read| read.version);
        let here = shots.iter().position(|shot| version.is_none() && same(&shot.shot, &clip.clip));
        let there = boxed(written, &clip.clip);
        let from = clip.from_s.unwrap_or_default();
        match (here, there, there.and_then(|held| made_of(held, version, lock))) {
            (Some(at), ..) => shots[at].seconds = Some(seconds),
            // A picture stands as long as it's told to.
            (None, _, Some((true, _))) => continue,
            (None, Some(held), Some((false, most))) if from + seconds > most + 0.05 => match version.is_none() && !no_shot(held) {
                true => shots.push(ShotAsked { shot: held.name.clone(), prompt: None, seconds: Some(seconds) }),
                false => wrongs.push(wrong(format!("film[{n}].seconds"), format!("{} lasts only {most:.1} seconds.", bare(&clip.clip)))),
            },
            (None, Some(_), Some(_)) => clip.to_s = Some(from + seconds),
            (None, Some(held), None) if version.is_none() && !no_shot(held) => shots.push(ShotAsked { shot: held.name.clone(), prompt: None, seconds: Some(seconds) }),
            _ => continue,
        }
        clip.seconds = None;
    }
    (shots, film, wrongs)
}

fn draft(api: &Api, folder: &Folder, read: &NodeSnapshot, asked: &Asked) -> Result<Draft, Vec<Wrong>> {
    let NodeSnapshot { written, heads, lock, .. } = read;
    let held = written.get(bare(&asked.name));
    let timeline = held.map_or_else(|| as_name(&asked.name), |held| held.name.clone());
    if held.is_some_and(|held| !is_timeline(held)) {
        return Err(vec![wrong("name", format!("{timeline} is no Timeline. Name one, or give a name that no box has for a new one."))]);
    }
    if !graph::is_name(&timeline) {
        return Err(vec![wrong("name", format!("{:?} can't be a name: only letters, digits, _ and -.", asked.name))]);
    }
    let (rev, fps) = (node::rev_of(heads), held.map_or(EDIT_FPS as f64, fps_of));
    let before = held.map(clips_of).unwrap_or_default();
    let shape = asked.aspect_ratio.clone().map(Value::from).or_else(|| held?.get("aspect_ratio").filter(|shape| !shape.is_null()).cloned());
    let (shots, film, mut wrongs) = meant(api, read, asked, fps);
    let (mut nodes, mut notes) = (Map::new(), vec![]);
    // A name for a new shot that no box has, for one that's taken.
    let free = |name: &str| format::free_of(|wanted| written.get(wanted).is_some() || name_key(wanted) == name_key(&timeline) || shots.iter().any(|shot| name_key(bare(&shot.shot)) == name_key(wanted)), lock, name);
    let (mut made, mut changed, mut over) = (vec![], vec![], vec![]);
    // The shots of this call: the name each has, its frames in the film, and all that it says.
    let mut set: Vec<(String, Option<u64>, Value)> = vec![];

    for (n, shot) in shots.iter().enumerate() {
        let at = |key: &str| format!("shots[{n}].{key}");
        let there = written.get(bare(&shot.shot));
        let name = there.map_or_else(|| as_name(&shot.shot), |held| held.name.clone());
        if name_key(&name) == name_key(&timeline) {
            wrongs.push(wrong(at("shot"), format!("{name} is the Timeline itself. Give the shot another name, such as {}.", free(&name))));
            continue;
        }
        if there.is_none() && !graph::is_name(&name) {
            wrongs.push(wrong(at("shot"), format!("{:?} can't be a name: only letters, digits, _ and -.", shot.shot)));
            continue;
        }
        if set.iter().any(|(held, ..)| name_key(held) == name_key(&name)) {
            wrongs.push(wrong(at("shot"), format!("{name} stands here twice.")));
            continue;
        }
        let has = there.and_then(|held| held.get("tool")?.as_str()).map(str::trim).filter(|tool| !tool.is_empty());
        let (id, tool) = match (there, has) {
            (Some(_), None) => {
                wrongs.push(wrong(at("shot"), format!("{name} was brought in by the person, so it has no words to change. To show it, name it in `film` alone. A new shot needs another name, such as {}.", free(&name))));
                continue;
            }
            (Some(_), Some(has)) => (has.to_owned(), toolbox::installed_tool(api, has)),
            (None, _) => maker(api, written).map(|tool| (tool.id.clone(), Some(tool))).unwrap_or_default(),
        };
        let Some(tool) = tool else {
            wrongs.push(wrong(at("shot"), if there.is_some() { format!("What makes {name} isn't on this computer, so use write_box for it.") } else { "There's no model here that makes videos.".into() }));
            continue;
        };
        let (Some(words), Some(length), true) = (field_of(&tool, FieldRole::Prompt), length_of(&tool), makes_shots(&tool)) else {
            wrongs.push(wrong(at("shot"), format!("{name} is another box, and no shot: nothing makes a video of its words. A new shot needs another name, such as {}.", free(&name))));
            continue;
        };
        let mut block = Map::new();
        match shot.prompt.as_deref().map(str::trim).filter(|prompt| !prompt.is_empty()) {
            Some(prompt) => {
                let (characters, pictures) = super::meant::unmentioned(read, prompt, &name);
                if !characters.is_empty() {
                    wrongs.push(wrong(at("prompt"), super::meant::mention(&characters)));
                }
                if !pictures.is_empty() {
                    notes.push(format!("{name}: {}", super::meant::may_mean(&pictures)));
                }
                let said = there.and_then(|held| held.get(&words.field)?.as_str()).filter(|said| !said.trim().is_empty());
                if said.is_some_and(|said| said != prompt) {
                    over.push(name.clone());
                }
                block.insert(words.field.clone(), prompt.into());
            }
            None if there.is_none() => wrongs.push(wrong(at("prompt"), format!("{name} is a new shot, so it needs its words."))),
            None => {}
        }
        match (shot.seconds, length.longest.or(length.max)) {
            (Some(seconds), Some(most)) if seconds > most => wrongs.push(wrong(at("seconds"), format!("{} makes at most {most} seconds in one shot. Divide it.", vlm_routes::resolve_tool_interface(api, &tool.id).map_or(tool.id.clone(), |(_, title, ..)| title)))),
            // Shorter than its model makes, it's made at that length and cut in the film.
            (Some(seconds), _) if seconds > 0.0 => {
                block.insert(length.field.clone(), json!(seconds.max(length.min.unwrap_or(0.0))));
            }
            (Some(_), _) => wrongs.push(wrong(at("seconds"), "A length has to be above 0.")),
            (None, _) if there.is_none() => wrongs.push(wrong(at("seconds"), format!("{name} is a new shot, so it needs a length."))),
            (None, _) => {}
        }
        if let (Some(shape), Some(field)) = (&shape, field_of(&tool, FieldRole::Shape))
            && (there.is_none() || asked.aspect_ratio.is_some())
        {
            block.insert(field.field.clone(), shape.clone());
        }
        let frames = shot.seconds.map(|seconds| ((seconds * fps).round() as u64).max(1));
        set.push((name.clone(), frames, json!(block)));
        match there {
            Some(_) => changed.push(name.clone()),
            None => made.push(name.clone()),
        }
        let mut node = Map::from_iter([(id, Value::Object(block))]);
        if there.is_some() {
            node.insert("rev".into(), rev.clone().into());
        }
        nodes.insert(name, Value::Object(node));
    }
    // The film's shape goes for all its shots.
    for held in before.iter().filter(|_| asked.aspect_ratio.is_some()).filter_map(|clip| written.get(shows(clip))) {
        let Some(tool) = held.get("tool").and_then(Value::as_str) else { continue };
        let field = toolbox::installed_tool(api, tool).filter(makes_shots).and_then(|tool| Some(field_of(&tool, FieldRole::Shape)?.field.clone()));
        if let Some(field) = field.filter(|_| !nodes.contains_key(&held.name)) {
            nodes.insert(held.name.clone(), json!({ tool: { field: shape }, "rev": rev }));
            changed.push(held.name.clone());
        }
    }
    let of_call = |name: &str| set.iter().find(|(held, ..)| name_key(held) == name_key(name));

    // A clip of a shot whose length this call says shows all of that, whatever it showed before.
    let whole = |name: &str, frames: u64| Clip { clip: format!("<{name}>"), out: Some(frames), ..Clip::default() };
    let after: Vec<Clip> = match &film {
        None => {
            let stay = before.iter().map(|clip| match of_call(shows(clip)) {
                Some((_, Some(frames), _)) => Clip { clip: clip.clip.clone(), out: Some(clip.first.unwrap_or_default() + frames), ..clip.clone() },
                _ => clip.clone(),
            });
            let new = set.iter().filter(|(name, ..)| made.contains(name)).filter_map(|(name, frames, _)| Some(whole(name, (*frames)?)));
            stay.chain(new).collect()
        }
        Some(film) => {
            let mut was: Vec<Option<&Clip>> = before.iter().map(Some).collect();
            let at = |seconds: f64| (seconds * fps).round() as u64;
            film.iter().enumerate().filter_map(|(n, clip)| {
                let path = |key: &str| format!("film[{n}].{key}");
                let inner = bare(&clip.clip);
                let of = graph::mention(inner).map_or_else(|| as_name(inner), |read| read.name.to_owned());
                let (call, there) = (of_call(&of), written.get(&of));
                if call.is_none() && there.is_none() {
                    wrongs.push(wrong(path("clip"), format!("There's no {of}. Name a shot of this call or a box of the project.")));
                    return None;
                }
                let kind = there.map_or_else(|| "video".to_owned(), |held| kind_of(held, lock, folder));
                let version = graph::mention(inner).and_then(|read| read.version);
                let named = there.map_or(&of, |held| &held.name);
                // One that stays keeps all that this call doesn't say: its length, its cut, how it lies in the frame, and its take.
                // Of two uses of one box it's the one with the take that's named, else the first.
                let uses = |held: &Option<&Clip>| held.is_some_and(|held| name_key(shows(held)) == name_key(&of));
                let of_take = |held: &Option<&Clip>| uses(held) && held.and_then(|held| graph::mention(bare(&held.clip))).and_then(|read| read.version) == version;
                let at_use = was.iter().position(of_take).or_else(|| was.iter().position(uses));
                let old = at_use.and_then(|at| was[at].take()).cloned();
                let new = old.is_none();
                let mut laid = old.unwrap_or_else(|| Clip { clip: format!("<{named}>"), ..Clip::default() });
                if let Some(take) = version {
                    laid.clip = format!("<{named}.{take}>");
                }
                match kind.as_str() {
                    "image" => {
                        if let Some(seconds) = clip.seconds.or(clip.to_s) {
                            laid.frames = Some(at(seconds).max(1));
                        } else if new {
                            laid.frames = Some(at(tools::STILL_S));
                        }
                        return Some(laid);
                    }
                    "video" => {}
                    "edit" if name_key(&of) != name_key(&timeline) => {}
                    _ => {
                        wrongs.push(wrong(path("clip"), format!("{of} is no video and no picture ({kind}), so the film can't show it.")));
                        return None;
                    }
                }
                if clip.from_s.is_some() || clip.to_s.is_some() {
                    let (first, out) = (at(clip.from_s.unwrap_or_default()), clip.to_s.map(at));
                    if out.is_some_and(|out| out <= first) {
                        wrongs.push(wrong(path("to_s"), "It has to end after it begins."));
                        return None;
                    }
                    (laid.first, laid.out) = (Some(first).filter(|first| *first > 0), out);
                } else if let Some((_, Some(frames), _)) = call {
                    (laid.first, laid.out) = (None, Some(*frames));
                }
                Some(laid)
            }).collect()
        }
    };

    let left: Vec<&str> = made.iter().filter(|name| !after.iter().any(|clip| name_key(shows(clip)) == name_key(name))).map(String::as_str).collect();
    if film.is_some() && !left.is_empty() {
        wrongs.push(wrong("film", format!("It doesn't show {}, which you're making. Name every shot you make as a clip, in its place, or leave `film` out.", history::listing(&left))));
    }

    // What the words mention, and whether two boxes need each other.
    let names: Vec<&str> = written.boxes.iter().map(|held| held.name.as_str()).chain(made.iter().map(String::as_str)).collect();
    let index = |name: &str| names.iter().position(|held| name_key(held) == name_key(name));
    let says = |name: &str| of_call(name).map_or_else(|| written.get(name).map(|held| Value::Object(held.map())), |(.., block)| {
        let mut all = written.get(name).map(Boxed::map).unwrap_or_default();
        all.extend(block.as_object().cloned().unwrap_or_default());
        Some(Value::Object(all))
    }).unwrap_or_default();
    for (n, shot) in shots.iter().enumerate() {
        let told: BTreeSet<&str> = shot.prompt.as_deref().map(graph::bracketed).into_iter().flatten().collect();
        for inner in told {
            let of = graph::mention(inner).map_or(inner, |read| read.name);
            if index(of).is_none() {
                let mut near = names.clone();
                near.sort_by_key(|name| graph::edits(&name_key(of), &name_key(name)));
                let near = near.into_iter().take(3).map(|name| format!("<{name}>")).collect::<Vec<_>>().join(", ");
                wrongs.push(wrong(format!("shots[{n}].prompt"), format!("<{inner}> names no box. Only the name of a box stands in < >, such as {near}.")));
            }
        }
    }
    let upstream: Vec<Vec<usize>> = names.iter().enumerate().map(|(i, name)| {
        let read = graph::mentions_in(&says(name));
        let of = read.iter().filter_map(|inner| graph::mention(inner)).filter(|read| read.version.is_none()).filter_map(|read| index(read.name));
        of.filter(|read| *read != i).collect::<BTreeSet<_>>().into_iter().collect()
    }).collect();
    let fixed = vec![vec![]; names.len()];
    for (reader, read) in Graph::new(upstream, &fixed).closing {
        if [reader, read].iter().any(|i| of_call(names[*i]).is_some()) {
            wrongs.push(wrong("shots", format!("{} and {} need each other, over what they mention, so neither can be made first. Take one mention out.", names[reader], names[read])));
        }
    }

    let lasts = |held: &Boxed| {
        let tool = toolbox::installed_tool(api, held.get("tool")?.as_str()?)?;
        let field = length_of(&tool)?;
        held.get(&field.field).or(field.default.as_ref())?.as_f64()
    };
    let known: Option<u64> = after.iter().map(|clip| frames_of(clip, fps, written, lock, lasts)).sum();
    let length = known.map(|frames| frames as f64 / fps);
    if let (Some(asked), Some(length)) = (asked.length_s, length)
        && wrongs.is_empty()
        && (length - asked).abs() > NEAR_S
    {
        wrongs.push(wrong("length_s", {
            let each = after.iter().filter_map(|clip| Some(format!("{} {:.1}", shows(clip), frames_of(clip, fps, written, lock, lasts)? as f64 / fps))).collect::<Vec<_>>().join(", ");
            let by = (length - asked).abs();
            format!("The film would last {length:.1} seconds and not {asked}: {each}. That's {by:.1} too {}, so {} by {by:.1} in all.", if length < asked { "short" } else { "long" }, if length < asked { "make shots longer, or add one," } else { "make shots shorter, or leave one out," })
        }));
    }
    if !wrongs.is_empty() {
        return Err(wrongs);
    }
    let mut block = Map::from_iter([("timeline".to_owned(), json!(Timeline { tracks: vec![Track { clips: after.clone() }] }))]);
    if let Some(shape) = &asked.aspect_ratio {
        block.insert("aspect_ratio".into(), json!(shape));
    }
    let tool = held.and_then(|held| held.get("tool")?.as_str()).unwrap_or(EDIT).to_owned();
    let mut node = Map::from_iter([(tool, Value::Object(block))]);
    if held.is_some() {
        node.insert("rev".into(), rev.into());
    }
    nodes.insert(timeline.clone(), Value::Object(node));
    Ok(Draft { name: timeline, nodes, made, changed, over, before, after, notes, length_s: length.map(|length| (length * 100.0).round() / 100.0) })
}

/// What a call would take from the person, for its model to judge whether they asked for that: words of theirs written over, and clips of their
/// boxes taken out of the film or cut otherwise. What the chat did for this same message, which `edit` names, is its own.
pub(super) fn takes(api: &Api, project: &Project, edit: &str, given: &Map<String, Value>) -> Result<Option<Takes>, Error> {
    let (folder, read) = (&project.folder, project.folder.node_snapshot()?);
    // One that's wrong takes nothing, as it isn't done.
    let Some(Draft { name, over, before, after, .. }) = parse(given).ok().and_then(|asked| draft(api, folder, &read, &asked).ok()) else { return Ok(None) };
    let theirs = |name: &str, field: Option<&str>| read.written.get(name).is_some_and(|held| !history::is_chats(folder, edit, held, field));
    let words = |name: &str| prompt_of(api, read.written.get(name)?);
    let shots = prompts(api, &read.written, given);
    let drops = shots.iter().filter_map(|(held, new)| held.as_ref().map(|(held, field)| functions::dropped(folder, held, field, new))).flatten().collect();
    // A Timeline it made for this message has nothing of theirs yet.
    let its_own = read.written.get(&name).is_some_and(|held| history::is_chats(folder, edit, held, None));
    let before = if its_own { vec![] } else { before };
    let on = |clips: &[Clip], name: &str| clips.iter().any(|clip| name_key(shows(clip)) == name_key(name));
    let over: BTreeSet<&str> = over.iter().map(String::as_str).filter(|name| theirs(name, words(name).as_deref())).collect();
    let off: BTreeSet<&str> = before.iter().map(shows).filter(|name| !on(&after, name) && theirs(name, None)).collect();
    // Each clip as it was, but for one that's as it was still: another length, another take, or one use of two gone.
    let mut still = after.clone();
    let cut: Vec<&Clip> = before.iter().filter(|clip| still.iter().position(|held| held == *clip).map(|at| still.remove(at)).is_none()).collect();
    let cut = cut.into_iter();
    let cut: BTreeSet<&str> = cut.map(shows).filter(|name| on(&after, name) && theirs(name, None) && !over.contains(name)).collect();
    let said = [("write over the words of", over), ("take out of the film", off), ("cut otherwise", cut)];
    let said: Vec<String> = said.into_iter().filter(|(_, names)| !names.is_empty()).map(|(does, names)| format!("{does} {}", history::listing(&names.into_iter().collect::<Vec<_>>()))).collect();
    Ok((!said.is_empty()).then(|| Takes { does: format!("{}, on", said.join(", and ")), name, kind: "timeline".into(), drops, ..Takes::default() }))
}

/// What a call comes to, nothing of it written yet.
pub(super) struct Work {
    worked: Worked,
    pub name: String,
    /// The shots it makes and changes.
    pub shots: Vec<String>,
    /// What its model reads once it's written, and its person.
    pub output: String,
    pub said: String,
}

/// `knows`: whether the caller knows a box as it is, whose words or length the call changes.
pub(super) async fn work(api: &Arc<Api>, project: &Arc<Project>, given: &Map<String, Value>, knows: &(dyn Fn(&Boxed) -> Result<(), Error> + Send + Sync)) -> Result<Work, Error> {
    let read = project.folder.node_snapshot()?;
    let asked = parse(given).map_err(|wrongs| told(&wrongs))?;
    let Draft { name, nodes, made, changed, notes: told_too, length_s, .. } = draft(api, &project.folder, &read, &asked).map_err(|wrongs| told(&wrongs))?;
    let new = read.written.get(&name).is_none();
    changed.iter().filter_map(|shot| read.written.get(shot)).try_for_each(knows)?;
    drop(read);
    let worked = apply::worked(api, project, &Apply { nodes, ..Apply::default() }).await?;
    let answer = &worked.answer;
    if !answer.errors.is_empty() {
        return Err(told(&answer.errors.iter().map(|said| wrong(&said.path, format!("{} {}", said.message, said.remedy).trim())).collect::<Vec<_>>()));
    }
    if !answer.conflicts.is_empty() {
        return Err(Error::new(Kind::Conflict, apply::RACED, format!("{name} changed while this was worked out. Call it again.")));
    }
    // One that was named and is as it was isn't said to have changed.
    let same = |name: &String| answer.nodes.iter().any(|node| node.did == "unchanged" && name_key(&node.name) == name_key(name));
    let changed: Vec<String> = changed.into_iter().filter(|name| !same(name)).collect();
    let mut notes: Vec<String> = [&answer.warnings, &answer.notes, &answer.kept].into_iter().flatten().map(|said| format!("{}: {}", said.path, said.message)).collect();
    notes.extend(told_too);
    let list = |names: &[String]| history::listing(&names.iter().map(String::as_str).collect::<Vec<_>>());
    let did = [("made", &made), ("changed", &changed)].into_iter().filter(|(_, names)| !names.is_empty()).map(|(did, names)| format!("{did} {}", list(names)));
    let did = did.collect::<Vec<_>>().join(", ");
    let said = format!("{} {name}{}{did}", if new { "Made" } else { "Changed" }, if did.is_empty() { "" } else { ": " });
    let output = json!({ "timeline": name, "length_s": length_s, "made": made, "changed": changed, "notes": notes }).to_string();
    Ok(Work { worked, name, shots: made.into_iter().chain(changed).collect(), output, said })
}

impl Work {
    /// Written, in its caller's act: all of it, or none.
    pub(super) fn write(&self, project: &Arc<Project>) -> Result<(), Error> {
        self.worked.write(project)
    }

    /// What follows its write, once that has committed.
    pub(super) async fn done(self, api: &Arc<Api>, project: &Arc<Project>) -> Result<(), Error> {
        self.worked.done(api, project).await.map(drop)
    }
}
