//! What the assistant of a Timeline does to it (cl-1913): it makes and changes shots, which are Video boxes of their own, and says what the film
//! shows, one clip after another. All of a call is written in one transaction, by the way that `cozy apply` writes, or nothing is and every fault
//! is named.
use std::{collections::BTreeSet, sync::Arc};

use api::{
    calcifer::{
        node::{self, Apply},
        project::{Clip, Timeline, Track},
        tool::{EDIT, FieldRole, PLATFORM, Tool, ToolField},
    },
    error::Error,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use super::{
    Project,
    apply::{self, Worked},
    assets,
    folder::{self, Folder, Lock, NodeSnapshot},
    functions::Takes,
    graph::{self, Graph, name_key},
    history, nodes, tools,
    written::{Boxed, Written},
};
use crate::{
    api::{Api, Refusal},
    toolbox,
};

pub(super) const TOOL: &str = "plan_timeline";
const GUIDE: &str = include_str!("timeline_plan_guide.md");
/// How far the film may be from the length its person asked for, in seconds.
const NEAR_S: f64 = 0.5;

/// What's wrong with a call, for the model to mend.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct Wrong {
    pub path: String,
    pub message: String,
}

fn wrong(path: impl Into<String>, message: impl Into<String>) -> Wrong {
    Wrong { path: path.into(), message: message.into() }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShotAsked {
    shot: String,
    prompt: Option<String>,
    seconds: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClipAsked {
    clip: String,
    from_s: Option<f64>,
    to_s: Option<f64>,
    seconds: Option<f64>,
}

/// A call of `TOOL`.
#[derive(Debug, Default)]
pub(super) struct Asked {
    pub summary: String,
    length_s: Option<f64>,
    aspect_ratio: Option<String>,
    shots: Vec<ShotAsked>,
    film: Option<Vec<ClipAsked>>,
    delete: Vec<String>,
}

pub(super) fn schema() -> Value {
    json!({
        "name": TOOL,
        "description": "Makes and changes shots and says what the film on this Timeline shows. Give only what is to change. All of it is done, or nothing, and then you are told what to mend. It renders nothing.",
        "parameters": {
            "type": "object",
            "required": ["summary"],
            "additionalProperties": false,
            "properties": {
                "summary": {"type": "string", "minLength": 1, "maxLength": 120, "description": "What this does, for the person, such as: Three shots of a storm at sea"},
                "length_s": {"type": "number", "exclusiveMinimum": 0, "description": "How long the whole film is to be, in seconds, only if the person said so"},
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
                            "seconds": {"type": "number", "exclusiveMinimum": 0, "description": "How long it is. A new shot needs it"},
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
                            "from_s": {"type": "number", "minimum": 0, "description": "Only a part of it: where in it that begins"},
                            "to_s": {"type": "number", "exclusiveMinimum": 0, "description": "Only a part of it: where in it that ends"},
                            "seconds": {"type": "number", "exclusiveMinimum": 0, "description": "Only for a picture: how long it stands"},
                        },
                    },
                },
                "delete": {"type": "array", "items": {"type": "string"}, "description": "Shots to throw away. One that has takes already keeps them and only leaves the film"},
            },
        },
    })
}

fn items<T: DeserializeOwned>(given: &mut Map<String, Value>, key: &str, wrongs: &mut Vec<Wrong>) -> Option<Vec<T>> {
    let list = match given.remove(key)? {
        Value::Null => return None,
        Value::Array(list) => list,
        _ => {
            wrongs.push(wrong(key, "This has to be a list."));
            return None;
        }
    };
    let read = list.into_iter().enumerate().filter_map(|(n, item)| {
        // A clip by its name alone says what it is.
        let item = match (key, item) {
            ("film", Value::String(clip)) => json!({ "clip": clip }),
            (_, item) => item,
        };
        serde_json::from_value(item).map_err(|why| wrongs.push(wrong(format!("{key}[{n}]"), why.to_string()))).ok()
    });
    Some(read.collect())
}

/// A call's arguments, or all that's wrong with their form.
pub(super) fn parse(arguments: &str) -> Result<Asked, Vec<Wrong>> {
    let mut given = match serde_json::from_str(arguments) {
        Ok(Value::Object(given)) => given,
        Ok(_) => return Err(vec![wrong("", "The arguments have to be a JSON object.")]),
        Err(why) => return Err(vec![wrong("", format!("The arguments aren't valid JSON: {why}"))]),
    };
    let mut wrongs = vec![];
    let shots = items(&mut given, "shots", &mut wrongs).unwrap_or_default();
    let film = items(&mut given, "film", &mut wrongs);
    let delete = items(&mut given, "delete", &mut wrongs).unwrap_or_default();
    let mut words = |key: &str| match given.remove(key) {
        None | Some(Value::Null) => None,
        Some(Value::String(words)) => Some(words.trim().to_owned()).filter(|words| !words.is_empty()),
        Some(_) => {
            wrongs.push(wrong(key, "This has to be text."));
            None
        }
    };
    let (summary, aspect_ratio) = (words("summary"), words("aspect_ratio"));
    let length_s = match given.remove("length_s") {
        None | Some(Value::Null) => None,
        Some(length) => length.as_f64().filter(|length| *length > 0.0).or_else(|| {
            wrongs.push(wrong("length_s", "This has to be a number of seconds above 0."));
            None
        }),
    };
    if summary.is_none() {
        wrongs.push(wrong("summary", "Say in a few words what this does."));
    }
    wrongs.extend(given.keys().map(|key| wrong(key, "There's no such argument. There are: summary, length_s, aspect_ratio, shots, film, delete.")));
    match wrongs.is_empty() {
        true => Ok(Asked { summary: summary.unwrap_or_default(), length_s, aspect_ratio, shots, film, delete }),
        false => Err(wrongs),
    }
}

/// What the model reads of a call that wrote nothing.
pub(super) fn refused(wrongs: &[Wrong], again: bool, last: bool) -> String {
    let what = match (last, again) {
        (true, _) => "Nothing was written. Don't call it again for this message: tell the person what stands in the way.",
        (_, true) => "Nothing was written. This was the same call as before: change what `errors` names.",
        _ => "Nothing was written. Mend all of this and call it again.",
    };
    json!({ "ok": false, "errors": wrongs, "instruction": what }).to_string()
}

pub(super) fn is_timeline(held: &Boxed) -> bool {
    held.get("tool").and_then(Value::as_str).is_some_and(|tool| node::plain(tool.trim()).trim_start_matches("_/") == EDIT)
}

/// The Timeline with this id, or else of this name.
fn timeline<'a>(written: &'a Written, box_id: &str, name: &str) -> Option<&'a Boxed> {
    let by_id = written.boxes.iter().find(|held| !box_id.is_empty() && held.id == box_id);
    by_id.or_else(|| written.get(name)).filter(|held| is_timeline(held))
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
    let made = lock.asset(&held.name).and_then(folder::Asset::latest_succeeded).and_then(folder::Version::main).and_then(|sha256| lock.files.get(sha256));
    let seconds = match made {
        Some(file) if file.field() == "image" => tools::STILL_S,
        Some(file) if file.lasts_ms() > 0 => file.lasts_ms() as f64 / 1000.0,
        _ => lasts(held)?,
    };
    Some(((seconds * fps).round() as u64).saturating_sub(first))
}

/// The Timeline as the assistant reads it, and by which it's told what changed since. None: the box is no Timeline.
pub(super) fn state(folder: &Folder, box_id: &str, name: &str) -> Result<Option<Value>, Error> {
    let NodeSnapshot { written, lock, .. } = folder.node_snapshot()?;
    let Some(held) = timeline(&written, box_id, name) else { return Ok(None) };
    let (fps, clips) = (fps_of(held), clips_of(held));
    let at = |frames: u64| (frames as f64 / fps * 100.0).round() / 100.0;
    let film: Vec<Value> = clips.iter().map(|clip| {
        let mut said = Map::from_iter([("clip".to_owned(), json!(bare(&clip.clip)))]);
        let points = [("from_s", clip.first), ("to_s", clip.out), ("seconds", clip.frames)];
        said.extend(points.into_iter().filter_map(|(key, frames)| Some((key.to_owned(), json!(at(frames?))))));
        Value::Object(said)
    }).collect();
    let mut told = BTreeSet::new();
    let shots: Vec<Value> = clips.iter().filter_map(|clip| written.get(shows(clip))).filter(|held| told.insert(held.name.clone())).map(|held| {
        let fields: Map<String, Value> = held.map().into_iter().filter(|(field, value)| !PLATFORM.contains(&field.as_str()) && !value.is_null()).collect();
        let takes = lock.asset(&held.name).map_or(0, |asset| asset.versions.len());
        json!({ "shot": held.name, "kind": kind_of(held, &lock, folder), "takes": takes, "fields": fields })
    }).collect();
    let known: Option<u64> = clips.iter().map(|clip| frames_of(clip, fps, &written, &lock, |_| None)).sum();
    Ok(Some(json!({ "length_s": known.map(at), "aspect_ratio": held.get("aspect_ratio"), "film": film, "shots": shots })))
}

/// What somebody else did to the Timeline between two of the assistant's answers, a line each.
fn changed(was: &Value, now: &Value) -> Vec<String> {
    let shots = |of: &Value| -> Vec<(String, Value)> {
        of["shots"].as_array().into_iter().flatten().map(|shot| (shot["shot"].as_str().unwrap_or_default().to_owned(), shot["fields"].clone())).collect()
    };
    let (before, after) = (shots(was), shots(now));
    let find = |of: &[(String, Value)], name: &str| of.iter().find(|(held, _)| name_key(held) == name_key(name)).map(|(_, fields)| fields.clone());
    let mut lines: Vec<String> = before.iter().filter(|(name, _)| find(&after, name).is_none()).map(|(name, _)| format!("{name} is gone from the Timeline.")).collect();
    for (name, fields) in &after {
        let Some(had) = find(&before, name) else {
            lines.push(format!("{name} is new on the Timeline."));
            continue;
        };
        let keys: BTreeSet<&String> = [&had, fields].into_iter().filter_map(Value::as_object).flat_map(Map::keys).collect();
        let other: Vec<&str> = keys.into_iter().filter(|key| had.get(*key) != fields.get(*key)).map(String::as_str).collect();
        if !other.is_empty() {
            lines.push(format!("{name}: other {}.", other.join(", ")));
        }
    }
    if was["film"] != now["film"] {
        lines.push("The clips stand in another order, or are cut otherwise.".into());
    }
    if was["aspect_ratio"] != now["aspect_ratio"] {
        lines.push("The film has another shape.".into());
    }
    lines
}

/// What stands before the person's message: what changed since the assistant's last answer (`was`), and the Timeline as it is.
pub(super) fn told(api: &Api, folder: &Folder, box_id: &str, name: &str, was: Option<&Value>) -> Result<String, Error> {
    let now = state(folder, box_id, name)?.unwrap_or_default();
    // It has that already, from an earlier message and its own calls since: said again each time, it would fill the chat.
    if was == Some(&now) {
        return Ok(format!("The Timeline {name} is as you left it."));
    }
    let written = folder.node_snapshot()?.written;
    let mut out = String::new();
    let lines = was.map(|was| changed(was, &now)).unwrap_or_default();
    if !lines.is_empty() {
        out += &format!("Since your last answer, the person changed or undid this. Leave it so, unless they ask otherwise:\n- {}\n\n", lines.join("\n- "));
    }
    if let Some(maker) = maker(api, &written) {
        let most = length_of(&maker).and_then(|field| field.longest.or(field.max)).map(|most| format!(", at most {most} seconds each")).unwrap_or_default();
        out += &format!("New shots are made by {}{most}.\n\n", maker.package_title);
    }
    out += &format!("The Timeline {name} now:\n{}", serde_json::to_string_pretty(&now).unwrap_or_default());
    Ok(out)
}

pub(super) fn system() -> String {
    format!("{}\n\n{}", GUIDE.trim(), super::functions::MATERIAL)
}

fn field_of(tool: &Tool, role: FieldRole) -> Option<&ToolField> {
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
fn as_name(given: &str) -> String {
    let name: String = bare(given).chars().map(|c| if c.is_alphanumeric() || matches!(c, '_' | '-') { c } else { '_' }).collect();
    name.trim_matches('_').to_owned()
}

/// What a call comes to, worked out against the project as it is: nothing of it written yet.
pub(super) struct Work {
    worked: Worked,
    /// Boxes to delete, by name and id.
    delete: Vec<(String, String)>,
    /// What it would take from the person, for a question whether they asked for that.
    pub takes: Option<Takes>,
    /// There's nothing of the person's on the Timeline yet.
    pub first: bool,
    /// What the model reads once it's written.
    pub output: String,
}

/// `asked` of the Timeline `box_id`, for the message whose edits are tagged `tag`. Err inside: what the model has to mend.
pub(super) async fn work(api: &Arc<Api>, project: &Arc<Project>, box_id: &str, name: &str, asked: &Asked, tag: &str) -> Result<Result<Work, Vec<Wrong>>, Error> {
    let folder = &project.folder;
    let NodeSnapshot { written, heads, lock, .. } = folder.node_snapshot()?;
    let Some(held) = timeline(&written, box_id, name) else {
        return Err(Error::new(api::error::Kind::NotFound, "asset_unknown", "This Timeline isn't in the project any more."));
    };
    let (rev, fps, before) = (node::rev_of(&heads), fps_of(held), clips_of(held));
    let its = |held: &Boxed, field: Option<&str>| history::is_chats(folder, tag, held, field);
    let has_takes = |held: &Boxed| lock.asset(&held.name).is_some_and(|asset| !asset.versions.is_empty());
    let shape = asked.aspect_ratio.clone().map(Value::from).or_else(|| held.get("aspect_ratio").filter(|shape| !shape.is_null()).cloned());
    let (mut wrongs, mut nodes) = (vec![], Map::new());
    let (mut made, mut changed, mut over) = (vec![], vec![], vec![]);
    // The shots of this call: the name each has, its frames in the film, and all that it says.
    let mut set: Vec<(String, Option<u64>, Value)> = vec![];

    for (n, shot) in asked.shots.iter().enumerate() {
        let at = |key: &str| format!("shots[{n}].{key}");
        let there = written.get(bare(&shot.shot));
        let name = there.map_or_else(|| as_name(&shot.shot), |held| held.name.clone());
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
                wrongs.push(wrong(at("shot"), format!("{name} was brought in by the person, so it has no words to change. Give a new shot another name.")));
                continue;
            }
            (Some(_), Some(has)) => (has.to_owned(), toolbox::tool_of(api, has, &folder.dir).await?),
            (None, _) => match maker(api, &written) {
                Some(tool) => (tool.id.clone(), tool),
                None => return Err(Error::new(api::error::Kind::Unavailable, "no_video_model", "There's no model here that makes videos.")),
            },
        };
        let (Some(words), Some(length), true) = (field_of(&tool, FieldRole::Prompt), length_of(&tool), makes_shots(&tool)) else {
            wrongs.push(wrong(at("shot"), format!("{name} is no shot: nothing makes a video of its words. Give a new shot another name.")));
            continue;
        };
        let mut block = Map::new();
        match shot.prompt.as_deref().map(str::trim).filter(|prompt| !prompt.is_empty()) {
            Some(prompt) => {
                let said = there.and_then(|held| held.get(&words.field)?.as_str()).filter(|said| !said.trim().is_empty());
                if let (Some(held), Some(said)) = (there, said)
                    && said != prompt
                    && !its(held, Some(&words.field))
                {
                    over.push(name.clone());
                }
                block.insert(words.field.clone(), prompt.into());
            }
            None if there.is_none() => wrongs.push(wrong(at("prompt"), format!("{name} is a new shot, so it needs its words."))),
            None => {}
        }
        match (shot.seconds, length.longest.or(length.max)) {
            (Some(seconds), Some(most)) if seconds > most => wrongs.push(wrong(at("seconds"), format!("{} makes at most {most} seconds in one shot. Divide it.", tool.package_title))),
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

    let mut delete: Vec<(String, String)> = vec![];
    for (n, name) in asked.delete.iter().enumerate() {
        match written.get(bare(name)) {
            Some(gone) if of_call(&gone.name).is_some() => wrongs.push(wrong(format!("delete[{n}]"), format!("{} is changed by this same call.", gone.name))),
            Some(gone) if before.iter().any(|clip| name_key(shows(clip)) == name_key(&gone.name)) => delete.push((gone.name.clone(), gone.id.clone())),
            _ => wrongs.push(wrong(format!("delete[{n}]"), format!("There's no {} on this Timeline.", bare(name)))),
        }
    }
    let goes = |name: &str| delete.iter().any(|(gone, _)| name_key(gone) == name_key(name));

    // A clip of a shot whose length this call says shows all of that, whatever it showed before.
    let whole = |name: &str, frames: u64| Clip { clip: format!("<{name}>"), out: Some(frames), ..Clip::default() };
    let after: Vec<Clip> = match &asked.film {
        None => {
            let stay = before.iter().filter(|clip| !goes(shows(clip))).map(|clip| match of_call(shows(clip)) {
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
                if goes(&of) || call.is_none() && there.is_none() {
                    wrongs.push(wrong(path("clip"), format!("There's no {of}. Name a shot of this call or a box of the project.")));
                    return None;
                }
                let kind = there.map_or_else(|| "video".to_owned(), |held| kind_of(held, &lock, folder));
                let mention = graph::mention(inner).and_then(|read| read.version).map_or_else(|| format!("<{}>", there.map_or(&of, |held| &held.name)), |take| format!("<{of}.{take}>"));
                match kind.as_str() {
                    "image" => return Some(Clip { clip: mention, frames: Some(at(clip.seconds.or(clip.to_s).unwrap_or(tools::STILL_S)).max(1)), ..Clip::default() }),
                    "video" => {}
                    "edit" if there.is_some_and(|there| there.id != held.id) => {}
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
                    return Some(Clip { clip: mention, first: Some(first).filter(|first| *first > 0), out, ..Clip::default() });
                }
                if let Some((_, Some(frames), _)) = call {
                    return Some(whole(there.map_or(&of, |held| &held.name), *frames));
                }
                // One that stays is cut as it was.
                let stays = was.iter_mut().find(|held| held.is_some_and(|held| name_key(shows(held)) == name_key(&of)));
                Some(stays.and_then(Option::take).cloned().unwrap_or(Clip { clip: mention, ..Clip::default() }))
            }).collect()
        }
    };

    // What the words mention, and whether two boxes need each other.
    let names: Vec<&str> = written.boxes.iter().map(|held| held.name.as_str()).filter(|name| !goes(name)).chain(made.iter().map(String::as_str)).collect();
    let index = |name: &str| names.iter().position(|held| name_key(held) == name_key(name));
    let says = |name: &str| of_call(name).map_or_else(|| written.get(name).map(|held| Value::Object(held.map())), |(.., block)| {
        let mut all = written.get(name).map(Boxed::map).unwrap_or_default();
        all.extend(block.as_object().cloned().unwrap_or_default());
        Some(Value::Object(all))
    }).unwrap_or_default();
    for (n, shot) in asked.shots.iter().enumerate() {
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
    let known: Option<u64> = after.iter().map(|clip| frames_of(clip, fps, &written, &lock, lasts)).sum();
    let length = known.map(|frames| frames as f64 / fps);
    if let (Some(asked), Some(length)) = (asked.length_s, length)
        && wrongs.is_empty()
        && (length - asked).abs() > NEAR_S
    {
        wrongs.push(wrong("length_s", format!("The film would last {length:.1} seconds and not {asked}. Change the seconds of its shots so that they add up.")));
    }
    if !wrongs.is_empty() {
        return Ok(Err(wrongs));
    }

    let mut block = Map::from_iter([("timeline".to_owned(), json!(Timeline { tracks: vec![Track { clips: after.clone() }] }))]);
    if let Some(shape) = &asked.aspect_ratio {
        block.insert("aspect_ratio".into(), json!(shape));
    }
    let tool = held.get("tool").and_then(Value::as_str).unwrap_or(EDIT).to_owned();
    nodes.insert(held.name.clone(), json!({ tool: block, "rev": rev }));
    let worked = apply::worked(api, project, &Apply { nodes, ..Apply::default() }).await?;
    let answer = &worked.answer;
    let faults: Vec<Wrong> = answer.errors.iter().map(|said| wrong(&said.path, format!("{} {}", said.message, said.remedy).trim())).collect();
    if !faults.is_empty() {
        return Ok(Err(faults));
    }
    if !worked.writes && !answer.conflicts.is_empty() {
        return Err(raced());
    }

    let on = |clips: &[Clip], name: &str| clips.iter().any(|clip| name_key(shows(clip)) == name_key(name));
    let theirs = |name: &str| written.get(name).is_some_and(|held| !its(held, None));
    let mut takes = vec![];
    if !over.is_empty() {
        takes.push(format!("write over the words of {}", history::listing(&over.iter().map(String::as_str).collect::<Vec<_>>())));
    }
    let off: BTreeSet<&str> = before.iter().map(shows).filter(|name| !on(&after, name) && !goes(name) && theirs(name)).collect();
    if !off.is_empty() {
        takes.push(format!("take {} out of the film", history::listing(&off.into_iter().collect::<Vec<_>>())));
    }
    let cut = before.iter().filter(|clip| clip.first.is_some() || clip.out.is_some()).filter(|clip| of_call(shows(clip)).is_none() && theirs(shows(clip)));
    let cut: BTreeSet<&str> = cut.filter(|clip| on(&after, shows(clip)) && !after.contains(clip)).map(shows).collect();
    if !cut.is_empty() {
        takes.push(format!("cut {} otherwise", history::listing(&cut.into_iter().collect::<Vec<_>>())));
    }
    let lost: Vec<&str> = delete.iter().map(|(name, _)| name.as_str()).filter(|name| theirs(name)).collect();
    if !lost.is_empty() {
        takes.push(format!("take {} away", history::listing(&lost)));
    }
    let takes = (!takes.is_empty()).then(|| Takes { does: format!("{} on", takes.join(", and ")), name: held.name.clone(), kind: "timeline".into() });
    let first = before.iter().filter_map(|clip| written.get(shows(clip))).all(|held| its(held, None) && !has_takes(held));

    let mut notes: Vec<String> = [&answer.warnings, &answer.notes, &answer.kept].into_iter().flatten().map(|said| format!("{}: {}", said.path, said.message)).collect();
    notes.extend(made.iter().filter(|name| !on(&after, name)).map(|name| format!("{name} was made, but the film doesn't show it.")));
    // What was made is never deleted by a chat: neither a shot with takes nor what the person brought in.
    let kept = |name: &str| written.get(name).is_some_and(|held| has_takes(held) || held.get("tool").is_none());
    notes.extend(delete.iter().filter(|(name, _)| kept(name)).map(|(name, _)| format!("{name} has takes, so it only left the film.")));
    delete.retain(|(name, _)| !kept(name));
    let gone: Vec<&String> = delete.iter().map(|(name, _)| name).collect();
    let length = length.map(|length| (length * 100.0).round() / 100.0);
    let output = json!({ "ok": true, "length_s": length, "made": made, "changed": changed, "deleted": gone, "notes": notes }).to_string();
    Ok(Ok(Work { worked, delete, takes, first, output }))
}

/// The project changed while a call was worked out: it's worked out again.
fn raced() -> Error {
    Error::new(api::error::Kind::Conflict, apply::RACED, "The Timeline changed while this was worked out.")
}

impl Work {
    /// Written, in its caller's act: all of it, or none.
    pub(super) fn write(&self, api: &Arc<Api>, project: &Arc<Project>) -> Result<(), Error> {
        self.worked.write(project)?;
        for (name, id) in &self.delete {
            if !project.folder.reading_boxes(|written| written.get(name).is_some_and(|held| held.id == *id))? {
                return Err(raced());
            }
            assets::deleted(api, project, &project.id, name).map_err(|Refusal(why)| why)?;
        }
        Ok(())
    }

    /// What follows its write, once that has committed.
    pub(super) async fn done(self, api: &Arc<Api>, project: &Arc<Project>) {
        if let Err(why) = self.worked.done(api, project).await {
            tracing::warn!("after an edit of a Timeline: {}", why.code);
        }
    }
}
