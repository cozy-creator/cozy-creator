//! `plan_timeline`, by which a chat makes a film (cl-1913): it makes and changes shots, which are Video boxes of their own, and says what the film
//! on a Timeline shows, one clip after another. All of a call is written in one transaction, by the way that `cozy apply` writes, or nothing is and
//! every fault is named.
use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};

use api::{
    calcifer::{
        node::{self, Apply},
        project::{Clip, Timeline},
        tool::{EDIT, EDIT_FPS, FieldRole, PLATFORM, Tool, ToolField},
    },
    error::{Error, Kind},
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use super::{
    Project,
    apply::{self, Worked},
    folder::{Folder, Lock, NodeSnapshot, WalkFile},
    format, functions,
    graph::{self, name_key},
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
/// How far off it may be, as a part of what the call's own shots last, for these to be made to fit.
const FITS: f64 = 0.35;
/// How long a new shot is that says nothing of it, in seconds: the page's `SLOT_S`.
const USUAL_S: f64 = 10.0;
/// The slots of a shot's words that name the one it goes on from.
const FOLLOWING: [&str; 2] = ["pickup", "first_frame"];
/// What a shot that goes on from another carries in of it, of the longest that its model makes.
const CARRIED_S: f64 = 1.0;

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
    expanded: Option<String>,
    seconds: Option<f64>,
    follows: Option<Follows>,
    after: Option<String>,
    picture: Option<String>,
}

/// How a shot comes after another one. It stands in the shot's words, as what they mention: nothing else keeps it.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Follows {
    GoesOn,
    LastPicture,
    Meets,
    SamePlace,
    NewPlace,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangeAsked {
    clip: String,
    #[serde(rename = "do")]
    how: How,
    after: Option<String>,
    nth: Option<usize>,
    from_s: Option<f64>,
    to_s: Option<f64>,
    seconds: Option<f64>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum How {
    PutIn,
    TakeOut,
    Move,
    Change,
}

/// A call.
#[derive(Clone, Debug, Default)]
struct Asked {
    name: String,
    length_s: Option<f64>,
    /// How long the film is to be, said in this call or in one before it for the same message.
    meant_s: Option<f64>,
    aspect_ratio: Option<String>,
    shots: Vec<ShotAsked>,
    changes: Vec<ChangeAsked>,
}

pub(super) fn parameters() -> Value {
    json!({
        "type": "object",
        "required": ["name"],
        "additionalProperties": false,
        "properties": {
            "name": {"type": "string", "description": "The Timeline's name, or one for a new film"},
            "length_s": {"type": "number", "description": "How long the film is to be, in seconds, only if the person said so"},
            "aspect_ratio": {"type": "string", "description": "Such as 16:9 or 9:16, only if the person said something of it"},
            "shots": {
                "type": "array",
                "description": "The shots to make or to change",
                "items": {
                    "type": "object",
                    "required": ["shot"],
                    "additionalProperties": false,
                    "properties": {
                        "shot": {"type": "string", "description": "Its name, a new one for a new shot"},
                        "prompt": {"type": "string", "description": "The shot in a few sentences that hold all that matters, for a new shot"},
                        "expanded": {"type": "string", "description": "The same in full, in its model's own form, as the guide says. Every box it names is named in prompt too"},
                        "seconds": {"type": "number", "description": "How long it is"},
                        "follows": {"type": "string", "enum": ["goes_on", "last_picture", "meets", "same_place", "new_place"], "description": "How it comes after another shot. goes_on: the same take runs on with its motion, no cut. last_picture: begins on its last picture. meets: that one ends on this one's `picture`, so they meet there whichever is made anew. same_place: a cut to another angle, with the same place and people. new_place: somewhere else"},
                        "after": {"type": "string", "description": "That other shot. Left out: the one before"},
                        "picture": {"type": "string", "description": "The picture it begins on, made before with write_box: that of its camera angle. With goes_on or last_picture it ends on it"},
                    },
                },
            },
            "changes": {
                "type": "array",
                "description": "What changes in which clips the film shows, done in this order. All it doesn't name stay as they are. New shots go to the end by themselves",
                "items": {
                    "type": "object",
                    "required": ["clip", "do"],
                    "additionalProperties": false,
                    "properties": {
                        "clip": {"type": "string", "description": "The name of a shot, or of any video or picture"},
                        "do": {"type": "string", "enum": ["put_in", "take_out", "move", "change"], "description": "change: how long it plays, or which part of it"},
                        "after": {"type": "string", "description": "With put_in or move: the clip it then comes after, or start. Left out: the end"},
                        "nth": {"type": "integer", "description": "Which one, if the film shows it more than once: 2 for the second"},
                        "from_s": {"type": "number", "description": "Only a part of it: from here"},
                        "to_s": {"type": "number", "description": "Only a part of it: to here"},
                        "seconds": {"type": "number", "description": "How long it plays"},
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

/// The Timeline that a call named, with the length it gave.
pub(super) fn asked_length(given: &Value) -> Option<(String, f64)> {
    Some((name_key(&as_name(given.get("name")?.as_str()?)), given.get("length_s")?.as_f64().filter(|length| *length > 0.0)?))
}

/// `given`, held to `parameters` but for what's in its lists, or all that's wrong with those.
fn parse(given: &Map<String, Value>) -> Result<Asked, Vec<Wrong>> {
    let mut wrongs = vec![];
    let words = |key: &str| given.get(key).and_then(Value::as_str).map(str::trim).filter(|words| !words.is_empty()).map(str::to_owned);
    let asked = Asked {
        name: words("name").unwrap_or_default(),
        length_s: given.get("length_s").and_then(Value::as_f64),
        meant_s: None,
        aspect_ratio: words("aspect_ratio"),
        shots: items(given, "shots", &mut wrongs).unwrap_or_default(),
        changes: items(given, "changes", &mut wrongs).unwrap_or_default(),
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

/// How many frames `clips` last together, black before those that are put later, to the end of the row that ends last. None: nobody can say of
/// one of them.
fn film_frames(clips: &[Clip], frames: impl Fn(&Clip) -> Option<u64>) -> Option<u64> {
    let mut ends: BTreeMap<Option<i32>, u64> = BTreeMap::new();
    for clip in clips {
        let end = ends.entry(clip.row).or_default();
        *end = clip.at.unwrap_or_default().max(*end) + frames(clip)?;
    }
    Some(ends.into_values().max().unwrap_or_default())
}

/// `clips` of a Timeline apart: those of the film's own row, which a plan is of, and those in other rows, which it leaves alone.
fn by_row(clips: Vec<Clip>) -> (Vec<Clip>, Vec<Clip>) {
    clips.into_iter().partition(|clip| clip.row.is_none())
}

/// The films that show box `name`, each with the clips of its own row in order: which is the first shot, only that says.
pub(super) fn films_of(written: &Written, name: &str) -> Vec<(String, Vec<String>)> {
    let films = written.boxes.iter().filter(|held| is_timeline(held)).map(|held| (held.name.clone(), clips_of(held)));
    let films = films.filter(|(_, clips)| clips.iter().any(|clip| name_key(shows(clip)) == name_key(name)));
    films.map(|(film, clips)| (film, by_row(clips).0.iter().map(|clip| bare(&clip.clip).to_owned()).collect())).collect()
}

/// The film on Timeline `name` as a chat reads it, and below that the words of each of its shots. None: the box is no Timeline.
pub(super) fn state(folder: &Folder, name: &str) -> Result<Option<(Map<String, Value>, String)>, Error> {
    let NodeSnapshot { written, lock, walk, .. } = folder.node_snapshot()?;
    let Some(held) = written.get(name).filter(|held| is_timeline(held)) else { return Ok(None) };
    let (fps, clips) = (fps_of(held), clips_of(held));
    let at = |frames: u64| (frames as f64 / fps * 100.0).round() / 100.0;
    let say = |clip: &Clip| {
        let mut said = Map::from_iter([("clip".to_owned(), json!(bare(&clip.clip)))]);
        let points = [("from_s", clip.first), ("to_s", clip.out), ("seconds", clip.frames), ("begins_at_s", clip.at)];
        said.extend(points.into_iter().filter_map(|(key, frames)| Some((key.to_owned(), json!(at(frames?))))));
        said.extend(clip.row.map(|row| ("rows_above_the_film".to_owned(), json!(row))));
        Value::Object(said)
    };
    let (own, others) = by_row(clips.clone());
    let (mut told, mut words) = (BTreeSet::new(), vec![]);
    let shots: Vec<Value> = clips.iter().filter_map(|clip| written.get(shows(clip))).filter(|held| told.insert(held.name.clone())).map(|held| {
        let mut fields: Map<String, Value> = held.map().into_iter().filter(|(field, value)| !PLATFORM.contains(&field.as_str()) && !value.is_null()).collect();
        if let Some(Value::String(said)) = fields.remove("prompt") {
            words.push(format!("{}:\n{said}", held.name));
        }
        json!({ "shot": held.name, "kind": kind_of(held, &lock, folder), "state": stands(held, &lock, &walk), "fields": fields })
    }).collect();
    let lasts = film_frames(&clips, |clip| frames_of(clip, fps, &written, &lock, |_| None));
    let chain = chain(own.iter().map(|clip| (shows(clip), written.get(shows(clip)).and_then(|held| held.get("prompt")?.as_str()).unwrap_or_default())), &|name| written.get(name).is_some());
    let mut read = Map::from_iter([("length_s".to_owned(), json!(lasts.map(at))), ("film".to_owned(), own.iter().map(say).collect())]);
    if !others.is_empty() {
        read.insert("in_other_rows".to_owned(), others.iter().map(say).collect());
    }
    read.extend([("chain".to_owned(), chain.into()), ("shots".to_owned(), shots.into())]);
    Ok(Some((read, words.join("\n\n"))))
}

/// `now`, a shot's words, as they say that it follows `source` (its words and its name). Only by what holds however often that's made anew: its end. `takes`: which slots its model has.
fn said_to_follow(now: &str, follows: Follows, source: Option<(&str, &str)>, takes: impl Fn(&str) -> bool, is_box: &dyn Fn(&str) -> bool) -> Result<String, String> {
    let words = without(now, &FOLLOWING);
    let words = words.as_str();
    let Some((theirs, of)) = source.filter(|_| follows != Follows::NewPlace) else { return Ok(words.to_owned()) };
    Ok(match follows {
        Follows::GoesOn if !takes("pickup") => return Err(format!("its model can't go on from {of}.")),
        Follows::LastPicture if !takes("first_frame") => return Err(format!("its model can't begin on a picture of {of}.")),
        // `draft` writes both of them.
        Follows::Meets => words.to_owned(),
        Follows::GoesOn => slotted(words, of, &format!("<pickup:{of}>")),
        Follows::LastPicture => slotted(words, of, &format!("<first-frame:{of}:last>")),
        _ if shown_in(words, is_box).iter().any(|name| name_key(name) == name_key(of) || shown_in(theirs, is_box).iter().any(|other| name_key(other) == name_key(name))) => words.to_owned(),
        _ => return Err(format!("it names no box that {of} names too, so nothing keeps the place and the people the same. Name their boxes in both.")),
    })
}

/// `words` without what they name for `slots`. In the middle of a sentence the name stays, or it would have a hole: a picture as one it shows, a shot
/// in plain words.
fn without(words: &str, slots: &[&str]) -> String {
    let named = graph::mentions(words).into_iter().filter_map(|inner| Some((inner, graph::mention(inner)?))).filter(|(_, read)| read.slot_key().is_some_and(|slot| slots.contains(&slot.as_str())));
    named.fold(words.trim().to_owned(), |words, (inner, read)| {
        let said = format!("<{inner}>");
        // Before the words, where such names stand, also behind another of them.
        let links = |ahead: &str| graph::mentions(ahead).into_iter().fold(ahead.to_owned(), |ahead, one| match graph::mention(one).and_then(|read| read.slot_key()) {
            Some(_) => ahead.replace(&format!("<{one}>"), ""),
            None => ahead,
        }).trim().is_empty();
        let before = words.split_once(&said).filter(|(ahead, _)| links(ahead)).map(|(ahead, rest)| (ahead, rest.trim_start()))
            .filter(|(_, rest)| rest.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '<' | '"' | '[')));
        match before {
            Some((ahead, rest)) => format!("{ahead}{rest}"),
            None if read.slot_key().as_deref() == Some("pickup") || read.span.is_some() => words.replace(&said, read.name),
            None => words.replace(&said, &format!("<{}>", read.name)),
        }
    }).trim().to_owned()
}

/// Whether box `held` has a full text.
fn in_full(held: Option<&Boxed>) -> bool {
    held.and_then(|held| held.get(format::ENHANCED)?.as_object()).is_some_and(|full| !full.is_empty())
}

/// `words` with what `was` says of where the shot begins, goes on from or ends, unless they say so themselves.
fn with_slots(words: &str, was: &str) -> String {
    let slot = |inner: &str| match graph::mention(inner)?.slot_key()?.as_str() {
        "pickup" | "first_frame" => Some("start"),
        "last_frame" => Some("end"),
        _ => None,
    };
    let says: Vec<&str> = graph::mentions(words).into_iter().filter_map(slot).collect();
    let kept = graph::mentions(was).into_iter().filter(|inner| slot(inner).is_some_and(|slot| !says.contains(&slot)));
    kept.fold(words.to_owned(), |words, inner| match graph::mention(inner) {
        Some(read) => slotted(&words, read.name, &format!("<{inner}>")),
        None => words,
    })
}

/// `words` with box `name` named once, for what `slot` says of it: where they name it plainly already, else before them. Named twice, it would be sent
/// twice, as what the shot begins on and as somebody in it.
fn slotted(words: &str, name: &str, slot: &str) -> String {
    let plain: Vec<&str> = graph::mentions(words).into_iter().filter(|inner| graph::mention(inner).is_some_and(|read| read.slot_key().is_none() && name_key(read.name) == name_key(name))).collect();
    let Some(first) = plain.first() else { return format!("{slot} {words}") };
    let once = words.replacen(&format!("<{first}>"), slot, 1);
    plain.iter().fold(once, |words, inner| words.replace(&format!("<{inner}>"), name))
}

/// What `field` says in the one block of `node`, as a call writes it.
fn words_of<'a>(node: &'a Value, field: &str) -> Option<&'a str> {
    node.as_object()?.values().find_map(|block| block.get(field)?.as_str())
}

/// The boxes a shot's words show, not what it goes on from or begins on: of all it writes in angle brackets, what `is_box`.
fn shown_in<'a>(words: &'a str, is_box: &dyn Fn(&str) -> bool) -> Vec<&'a str> {
    let mut names: Vec<&str> = vec![];
    for read in graph::mentions(words).into_iter().filter_map(graph::mention).filter(|read| read.slot_key().is_none() && is_box(read.name)) {
        if !names.iter().any(|name| name_key(name) == name_key(read.name)) {
            names.push(read.name);
        }
    }
    names
}

/// What hangs together in a film, a line for each shot, by what its words mention: from `shots`, each with its words, as they play.
fn chain<'a>(shots: impl Iterator<Item = (&'a str, &'a str)>, is_box: &dyn Fn(&str) -> bool) -> Vec<String> {
    let (mut lines, mut seen): (Vec<String>, Vec<(&str, Vec<&str>)>) = (vec![], vec![]);
    let mut ended: Vec<&str> = vec![];
    for (name, words) in shots {
        if seen.iter().any(|(shot, _)| name_key(shot) == name_key(name)) {
            continue;
        }
        let slot = |key: &str| graph::mentions(words).into_iter().filter_map(graph::mention).find(|read| read.slot_key().as_deref() == Some(key));
        let shows = shown_in(words, is_box);
        let known: Vec<String> = shows.iter().filter(|one| seen.iter().any(|(shot, shown)| name_key(shot) == name_key(one) || shown.iter().any(|other| name_key(other) == name_key(one)))).map(|one| format!("<{one}>")).collect();
        let by = if known.is_empty() { "nothing from the shots before".to_owned() } else { format!("{} as before", known.join(", ")) };
        lines.push(match (slot("pickup"), slot("first_frame")) {
            (Some(from), _) => format!("{name}: goes on from {}", from.name),
            (_, Some(from)) if from.span.is_none() => format!("{name}: begins on <{}>{}, {by}", from.name, if ended.iter().any(|on| name_key(on) == name_key(from.name)) { ", where a shot before ends" } else { "" }),
            (_, Some(from)) => format!("{name}: begins on the last picture of {}, {by}", from.name),
            _ if seen.is_empty() => format!("{name}: the first, shows {}", if shows.is_empty() { "no box".into() } else { shows.iter().map(|one| format!("<{one}>")).collect::<Vec<_>>().join(", ") }),
            _ => format!("{name}: a cut, {by}"),
        });
        ended.extend(slot("last_frame").map(|on| on.name));
        seen.push((name, shows));
    }
    lines
}

/// The shots of Timeline `name` in whose words `text` stands. None: it's no Timeline, or it stands in none.
pub(super) fn shots_with(written: &Written, name: &str, text: &str) -> Vec<String> {
    let film = written.get(name).filter(|held| is_timeline(held) && !text.is_empty());
    let mut found: Vec<String> = vec![];
    for held in film.into_iter().flat_map(clips_of).filter_map(|clip| written.get(shows(&clip))) {
        if !found.contains(&held.name) && held.get("prompt").and_then(Value::as_str).is_some_and(|words| words.contains(text)) {
            found.push(held.name.clone());
        }
    }
    found
}

/// How far a shot is: being made, not made, failed, or the take that plays, with whether its words have changed since that was made, or what it follows was made anew.
fn stands(held: &Boxed, lock: &Lock, walk: &WalkFile) -> String {
    if walk.makes(&held.name) {
        return "being made".into();
    }
    let Some(asset) = lock.asset(&held.name) else { return "not made".into() };
    let last = asset.versions.iter().max_by_key(|version| version.number);
    if let Some(why) = last.and_then(|version| version.failure.as_ref()) {
        return format!("failed: {}", why.message);
    }
    let Some(take) = asset.latest_succeeded() else { return "not made".into() };
    let now = held.get("prompt").and_then(Value::as_str).unwrap_or_default();
    let older = asset.text_of(take.number).is_some_and(|was| was.trim() != now.trim());
    let follows = graph::mentions(now).into_iter().filter_map(graph::mention).filter(|read| read.slot_key().is_some_and(|slot| FOLLOWING.contains(&&*slot)));
    let anew = follows.map(|read| read.name).find(|name| lock.asset(name).and_then(|asset| asset.latest_succeeded()).is_some_and(|source| source.created_at_ms > take.created_at_ms));
    let anew = anew.map_or_else(String::new, |name| format!(", older than {name}, which it goes on from"));
    format!("take {}{}{anew}", take.number, if older { ", older than its words" } else { "" })
}

/// The boxes Timeline `name` shows, in the order they play. None of a box that's no Timeline.
pub(super) fn shots(written: &Written, name: &str) -> Vec<String> {
    let clips = written.get(name).filter(|held| is_timeline(held)).map(clips_of).unwrap_or_default();
    clips.iter().filter_map(|clip| Some(written.get(shows(clip))?.name.clone())).collect()
}

/// The shots of Timeline `name` a take of which is on its way.
pub(super) fn being_made(written: &Written, walk: &WalkFile, name: &str) -> Vec<String> {
    let mut making: Vec<String> = vec![];
    shots(written, name).into_iter().filter(|shot| walk.makes(shot)).for_each(|shot| if !making.contains(&shot) { making.push(shot) });
    making
}

/// The shots of Timeline `name` that have no take yet and none on its way, in the order they play. None: it's no Timeline.
pub(super) fn unmade(written: &Written, lock: &Lock, walk: &WalkFile, name: &str) -> Option<Vec<String>> {
    let film = written.get(name).filter(|held| is_timeline(held))?;
    let mut shots: Vec<String> = vec![];
    for held in clips_of(film).iter().filter_map(|clip| written.get(shows(clip))) {
        let brought = held.get("tool").and_then(Value::as_str).is_none_or(|tool| tool.trim().is_empty());
        if !brought && !shots.contains(&held.name) && lock.asset(&held.name).and_then(|asset| asset.latest_succeeded()).is_none() && !walk.makes(&held.name) {
            shots.push(held.name.clone());
        }
    }
    Some(shots)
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

/// A call worked out against the project as it was read.
struct Draft {
    /// The Timeline, by the name it has or gets.
    name: String,
    /// What's written: the shots, and the Timeline itself.
    nodes: Map<String, Value>,
    made: Vec<String>,
    changed: Vec<String>,
    /// Clips of boxes that were there already and that the film didn't show.
    put_in: Vec<String>,
    /// What there is to know of it.
    notes: Vec<String>,
    /// What hangs together in the film (`chain`).
    chain: Vec<String>,
    /// Shots by name, each with its short words and its prompt in full.
    expanded: Vec<(String, String, String)>,
    /// Of the film. None: not all of it can be known yet.
    length_s: Option<f64>,
}

/// The box that `name` means, as it's called or as it's said.
fn held_as<'a>(written: &'a Written, name: &str) -> Option<&'a Boxed> {
    written.get(bare(name)).or_else(|| written.get(&as_name(name)))
}

/// Which box of `written` a clip or a shot names, without a take.
fn boxed<'a>(written: &'a Written, name: &str) -> Option<&'a Boxed> {
    written.get(&named_in(bare(name)))
}

/// The name in `inner`, which may say a take or a part of its time too. `Harbour.Night` is a name of its own.
fn named_in(inner: &str) -> String {
    graph::mention(inner).filter(|read| read.part.is_none()).map_or_else(|| as_name(inner), |read| read.name.to_owned())
}

/// The shots and the changes of `asked` as they're meant, with what there is to know of that: a shot called as the film is gets a name of its own, a box
/// that's no shot is shown as it is, and how long a clip plays is said of its shot.
fn meant(api: &Api, folder: &Folder, read: &NodeSnapshot, asked: &Asked, timeline: &str) -> (Vec<ShotAsked>, Vec<ChangeAsked>, Vec<String>) {
    let NodeSnapshot { written, lock, .. } = read;
    let (mut shots, mut changes, mut notes) = (asked.shots.clone(), asked.changes.clone(), vec![]);
    let same = |a: &str, b: &str| name_key(&as_name(a)) == name_key(&as_name(b));
    // Once it has one, that's meant from then on.
    let had = written.get(timeline).map(clips_of).unwrap_or_default().iter().map(|clip| shows(clip).to_owned()).find(|name| {
        name_key(name).strip_prefix(&name_key(timeline)).and_then(|rest| rest.strip_prefix([' ', '_'])).is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
    });
    let free = had.unwrap_or_else(|| format::free_of(|name| written.get(name).is_some() || same(name, timeline) || asked.shots.iter().any(|shot| same(&shot.shot, name)), lock, timeline));
    for name in shots.iter_mut().map(|shot| &mut shot.shot).chain(changes.iter_mut().flat_map(|change| [Some(&mut change.clip), change.after.as_mut()]).flatten()).filter(|name| same(name, timeline)) {
        *name = free.clone();
    }
    let (own, others) = by_row(written.get(timeline).map(clips_of).unwrap_or_default());
    let fps = written.get(timeline).map_or(EDIT_FPS as f64, fps_of);
    let lies_in = |clips: &[Clip], name: &str| clips.iter().any(|clip| name_key(shows(clip)) == name_key(name));
    changes.retain(|change| {
        let name = boxed(written, &change.clip).map_or_else(|| named_in(bare(&change.clip)), |held| held.name.clone());
        let stays = lies_in(&others, &name) && !lies_in(&own, &name);
        if stays {
            notes.push(format!("{name} lies in another row and stays there as it is: `changes` is only for the film's own row."));
        }
        !stays
    });
    let tool = |held: &Boxed| held.get("tool").and_then(Value::as_str).map(str::trim).filter(|tool| !tool.is_empty()).map(str::to_owned);
    // One whose tool isn't here may be a shot.
    let no_shot = |held: &Boxed| tool(held).is_none_or(|tool| toolbox::installed_tool(api, &tool).is_some_and(|tool| !makes_shots(&tool)));
    // Called as a picture is, with words of its own, it's the shot that begins on that picture: a film isn't made of stills by mistake.
    let mut begun: Vec<(String, String)> = vec![];
    for shot in &mut shots {
        let Some(held) = held_as(written, &shot.shot).filter(|held| kind_of(held, lock, folder) == "image") else { continue };
        let name = format!("{}_shot", held.name);
        let there = written.get(&name);
        if there.is_some_and(&no_shot) || there.is_none() && shot.prompt.is_none() { continue }
        if there.is_none() {
            notes.push(format!("{} is a picture, so its shot is called {name} and begins on it.", held.name));
            if shot.picture.is_none() && !matches!(shot.follows, Some(Follows::GoesOn | Follows::LastPicture)) {
                shot.picture = Some(held.name.clone());
            }
        }
        shot.shot.clone_from(&name);
        begun.push((held.name.clone(), name));
    }
    for of in changes.iter_mut().flat_map(|change| [Some(&mut change.clip), change.after.as_mut()]).flatten() {
        if let Some((_, name)) = begun.iter().find(|(picture, _)| same(picture, of) && !lies_in(&own, picture)) {
            of.clone_from(name);
        }
    }
    shots.retain(|shot| {
        let Some(held) = held_as(written, &shot.shot).filter(|held| no_shot(held)) else { return true };
        notes.push(format!("{} is no shot, so it stays as it is, and put_in shows it in the film.", held.name));
        false
    });
    for clip in changes.iter_mut().filter(|change| change.how != How::TakeOut) {
        let Some(seconds) = clip.seconds.filter(|seconds| *seconds > 0.0) else { continue };
        let version = graph::mention(bare(&clip.clip)).and_then(|read| read.version);
        let there = boxed(written, &clip.clip);
        let uses: Vec<Option<&Clip>> = own.iter().filter(|held| name_key(shows(held)) == name_key(&there.map_or_else(|| named_in(bare(&clip.clip)), |held| held.name.clone()))).map(Some).collect();
        let lies = meant_use(clip, &uses);
        let from = clip.from_s.or_else(|| Some(uses[lies?]?.first? as f64 / fps)).unwrap_or_default();
        // A shot that the film shows elsewhere too keeps its length, where it's long enough: only this clip gets shorter.
        let called = shots.iter().find(|shot| same(&shot.shot, &clip.clip)).and_then(|shot| shot.seconds);
        if uses.len() > usize::from(lies.is_some()) && version.is_none() && called.or_else(|| planned_s(api, there?)).is_some_and(|all| from + seconds <= all + 0.05) {
            (clip.from_s, clip.to_s, clip.seconds) = (Some(from), Some(from + seconds), None);
            continue;
        }
        match (shots.iter().position(|shot| version.is_none() && same(&shot.shot, &clip.clip)), there, there.and_then(|held| made_of(held, version, lock))) {
            (Some(at), ..) => shots[at].seconds = Some(seconds),
            // A picture stands as long as it's told to.
            (None, _, Some((true, _))) => continue,
            (None, Some(held), made) if version.is_none() && !no_shot(held) && made.is_none_or(|(_, most)| from + seconds > most + 0.05) => shots.push(ShotAsked { shot: held.name.clone(), prompt: None, expanded: None, seconds: Some(seconds), follows: None, after: None, picture: None }),
            (None, Some(held), Some((false, most))) => {
                if from + seconds > most + 0.05 {
                    notes.push(format!("{} ends after {most:.1} s, as long as it is.", held.name));
                }
                (clip.from_s, clip.to_s) = (Some(from), Some((from + seconds).min(most)));
            }
            _ => continue,
        }
        clip.seconds = None;
    }
    (shots, changes, notes)
}

/// Which of `uses` of one box a change means: the one that's counted, or the one with the take that's named, else the first. None: none of them.
fn meant_use(change: &ChangeAsked, uses: &[Option<&Clip>]) -> Option<usize> {
    let take = |inner: &str| graph::mention(bare(inner)).and_then(|read| read.version);
    match change.nth {
        Some(nth) => Some(nth.saturating_sub(1)).filter(|at| *at < uses.len()),
        None => uses.iter().position(|was| was.is_some_and(|was| take(&was.clip) == take(&change.clip))).or((!uses.is_empty()).then_some(0)),
    }
}

/// How long a shot is that isn't made yet, as it's planned.
fn planned_s(api: &Api, held: &Boxed) -> Option<f64> {
    let tool = toolbox::installed_tool(api, held.get("tool")?.as_str()?)?;
    let field = length_of(&tool)?;
    held.get(&field.field).or(field.default.as_ref())?.as_f64()
}

/// A place in the film: the clip that lies there already, if any, and what the call says of it.
struct Place<'a> {
    name: String,
    was: Option<&'a Clip>,
    asked: Option<(usize, &'a ChangeAsked)>,
}

/// The film once `changes` are made to the clips `before`, with the `new` shots at its end.
fn arranged<'a>(written: &Written, before: &'a [Clip], new: Vec<String>, changes: &'a [ChangeAsked], notes: &mut Vec<String>) -> Vec<Place<'a>> {
    let named = |inner: &str| boxed(written, inner).map_or_else(|| named_in(bare(inner)), |held| held.name.clone());
    let is = |place: &Place, name: &str| name_key(&place.name) == name_key(name);
    let mut places: Vec<Place> = before.iter().map(|clip| Place { name: shows(clip).to_owned(), was: Some(clip), asked: None }).collect();
    let placed = |name: &String| changes.iter().any(|change| change.how == How::PutIn && name_key(&named(&change.clip)) == name_key(name));
    places.extend(new.into_iter().filter(|name| !placed(name)).map(|name| Place { name, was: None, asked: None }));
    for (n, change) in changes.iter().enumerate() {
        let name = named(&change.clip);
        let uses: Vec<usize> = (0..places.len()).filter(|at| is(&places[*at], &name)).collect();
        let at = meant_use(change, &uses.iter().map(|at| places[*at].was).collect::<Vec<_>>()).map(|at| uses[at]);
        let after = change.after.as_deref().filter(|after| !bare(after).is_empty());
        let moves = change.how == How::Move || change.how == How::PutIn && after.is_some();
        let mut place = match at {
            None if change.how == How::PutIn => Place { name, was: None, asked: None },
            None => {
                notes.push(if uses.is_empty() { format!("{name} isn't in the film.") } else { format!("{name} is in the film only {} times.", uses.len()).replace("1 times", "once") });
                continue;
            }
            Some(at) => places.remove(at),
        };
        if change.how == How::TakeOut { continue }
        if at.is_some() && !moves && change.how == How::PutIn && place.was.is_some() && change.from_s.or(change.to_s).or(change.seconds).is_none() {
            notes.push(format!("{} is in the film already and stays where it is.", place.name));
        }
        if place.asked.is_none() || change.from_s.or(change.to_s).or(change.seconds).is_some() {
            place.asked = Some((n, change));
        }
        let behind = after.filter(|_| moves).and_then(|after| {
            let of = named(after);
            let at = places.iter().rposition(|place| is(place, &of)).map(|at| at + 1).or_else(|| (name_key(&of) == "start").then_some(0));
            if at.is_none() {
                notes.push(format!("The film has no clip {of} that {} could come after.", place.name));
            }
            at
        });
        let stays = at.filter(|_| !moves || after.is_some());
        places.insert(behind.or(stays).unwrap_or(places.len()), place);
    }
    places
}

/// `fit`: by how much the shots of the call are made longer or shorter than it says, so that the film has its length.
fn draft(api: &Api, folder: &Folder, read: &NodeSnapshot, asked: &Asked, fit: f64) -> Result<Draft, Vec<Wrong>> {
    let NodeSnapshot { written, heads, lock, .. } = read;
    let held = held_as(written, &asked.name);
    let timeline = held.map_or_else(|| as_name(&asked.name), |held| held.name.clone());
    if held.is_some_and(|held| !is_timeline(held)) {
        return Err(vec![wrong("name", format!("{timeline} is no Timeline. Name one, or give a name that no box has for a new one."))]);
    }
    if !graph::is_name(&timeline) {
        return Err(vec![wrong("name", format!("{:?} can't be a name: only letters, digits, _ and -.", asked.name))]);
    }
    let (rev, fps) = (node::rev_of(heads), held.map_or(EDIT_FPS as f64, fps_of));
    // Only the film's own row is planned; what lies in others stays as it is.
    let (before, others) = by_row(held.map(clips_of).unwrap_or_default());
    let lies_in = |clips: &[Clip], name: &str| clips.iter().any(|clip| name_key(shows(clip)) == name_key(name));
    let elsewhere = |name: &str| lies_in(&others, name) && !lies_in(&before, name);
    let shape = asked.aspect_ratio.clone().map(Value::from).or_else(|| held?.get("aspect_ratio").filter(|shape| !shape.is_null()).cloned());
    let (shots, changes, mut notes) = meant(api, folder, read, asked, &timeline);
    let mut new: Vec<String> = vec![];
    // A new film takes every shot. From one that's there, somebody may have taken a shot out: that one comes back by put_in alone.
    for (shot, there) in shots.iter().map(|shot| (shot, held_as(written, &shot.shot))).filter(|(_, there)| held.is_none() || there.is_none()) {
        let name = there.map_or_else(|| as_name(&shot.shot), |held| held.name.clone());
        if !new.iter().any(|one| name_key(one) == name_key(&name)) { new.push(name) }
    }
    let places = arranged(written, &before, new, &changes, &mut notes);
    let (mut nodes, mut wrongs) = (Map::new(), vec![]);
    let (mut made, mut changed): (Vec<String>, Vec<String>) = (vec![], vec![]);
    let (mut expanded, mut ends): (Vec<(String, String)>, Vec<(String, String, String, String)>) = (vec![], vec![]);
    // The shots of this call: the name each has, and its frames in the film.
    let mut set: Vec<(String, Option<u64>)> = vec![];
    // Those it gives other words: the full text there was is for the old ones.
    let mut reworded: Vec<String> = vec![];

    let is_box = |name: &str| written.get(name).is_some() || shots.iter().any(|shot| name_key(&as_name(&shot.shot)) == name_key(name));

    for (n, shot) in shots.iter().enumerate() {
        let at = |key: &str| format!("shots[{n}].{key}");
        let there = held_as(written, &shot.shot);
        let name = there.map_or_else(|| as_name(&shot.shot), |held| held.name.clone());
        if there.is_none() && !graph::is_name(&name) {
            wrongs.push(wrong(at("shot"), format!("{:?} can't be a name: only letters, digits, _ and -.", shot.shot)));
            continue;
        }
        let tool = there.map_or_else(|| maker(api, written), |held| toolbox::installed_tool(api, held.get("tool")?.as_str()?));
        let Some((tool, words, length)) = tool.as_ref().and_then(|tool| Some((tool, field_of(tool, FieldRole::Prompt)?, length_of(tool)?))) else {
            wrongs.push(wrong(at("shot"), if there.is_some() { format!("What makes {name} isn't on this computer.") } else { "There's no model here that makes videos.".into() }));
            continue;
        };
        let id = there.and_then(|held| held.get("tool")?.as_str()).map_or_else(|| tool.id.clone(), |has| has.trim().to_owned());
        let mut block = Map::new();
        let said = there.and_then(|held| held.get(&words.field)?.as_str()).filter(|said| !said.trim().is_empty());
        // Given again as they were first written, they lack only what this function has put into them since.
        let plain = |words: &str| without(words, &["pickup", "first_frame", "last_frame"]);
        let given = |words: &Option<String>| words.as_deref().map(str::trim).filter(|words| !words.is_empty()).map(str::to_owned);
        let (mut short, mut full) = (given(&shot.prompt), given(&shot.expanded));
        if full.is_none() && short.as_deref().is_some_and(|words| functions::is_full(&tool.package, said.unwrap_or_default(), words)) {
            full = short.take();
            notes.push(format!("{name}{}", functions::ITS_PLACE));
        }
        if let Some(prompt) = short.as_deref().filter(|prompt| said.is_none_or(|said| plain(said) != plain(prompt))) {
            // Other words, and still what it goes on from, begins on and ends on.
            block.insert(words.field.clone(), with_slots(prompt, said.unwrap_or_default()).into());
            reworded.push(name.clone());
        }
        let mut before_name = None;
        if let Some(follows) = shot.follows {
            let before_it = || {
                let order: Vec<&str> = places.iter().map(|place| &*place.name).chain(shots.iter().map(|shot| bare(&shot.shot)).filter(|shot| !elsewhere(shot))).collect();
                let at = order.iter().position(|one| name_key(&as_name(one)) == name_key(&name))?;
                order[..at].last().map(|one| (*one).to_owned())
            };
            let inner = shot.after.as_deref().map(bare).filter(|after| !after.is_empty()).map(str::to_owned).or_else(before_it);
            let known = inner.as_deref().map(named_in).and_then(|of| {
                let of = of.as_str();
                let of = written.get(of).map_or_else(|| as_name(of), |held| held.name.clone());
                let there = written.get(&of).is_some() || shots.iter().any(|shot| name_key(&as_name(&shot.shot)) == name_key(&of));
                (there && name_key(&of) != name_key(&name)).then_some(of)
            });
            before_name = known.clone();
            let now = block.get(&words.field).and_then(Value::as_str).or(said).unwrap_or_default().to_owned();
            match known {
                None if follows != Follows::NewPlace => notes.push(match &inner {
                    Some(inner) => format!("{name} follows nothing yet: there's no other shot called {inner}. Give its `follows` and `after` again once there is."),
                    None => format!("{name} is the first shot, so it comes after none."),
                }),
                known => {
                    let source = known.map(|of| (written.get(&of).and_then(|held| held.get(&words.field)?.as_str()).map(str::to_owned).or_else(|| shots.iter().find(|shot| name_key(&as_name(&shot.shot)) == name_key(&of))?.prompt.clone()).unwrap_or_default(), of));
                    let takes = |slot: &str| tool.pickup.is_some() && slot == "pickup" || tool.fields.iter().any(|field| graph::slot_field_key(&field.field) == slot);
                    match said_to_follow(&now, follows, source.as_ref().map(|(words, of)| (words.as_str(), of.as_str())), takes, &is_box) {
                        Ok(words_now) if words_now != now => drop(block.insert(words.field.clone(), words_now.into())),
                        Ok(_) => {}
                        Err(why) => notes.push(format!("{name}: {why}")),
                    }
                }
            }
        }
        let meets = shot.follows == Some(Follows::Meets);
        if meets || shot.picture.is_some() {
            let picture = shot.picture.as_deref().and_then(|name| held_as(written, name)).filter(|held| kind_of(held, lock, folder) == "image");
            // Pictures and shots may be written in any order: the rest of the shot stands.
            if let Some(picture) = picture {
                ends.extend(before_name.clone().filter(|_| meets).map(|before| (before, picture.name.clone(), tool.id.clone(), words.field.clone())));
                // What goes on from a shot has its beginning from there, so it ends on the picture.
                let now = block.get(&words.field).and_then(Value::as_str).or(said).unwrap_or_default();
                let on = match shot.follows {
                    Some(Follows::GoesOn | Follows::LastPicture) => slotted(&without(now, &["last_frame"]), &picture.name, &format!("<last-frame:{}>", picture.name)),
                    _ => slotted(&without(now, &FOLLOWING), &picture.name, &format!("<first-frame:{}>", picture.name)),
                };
                block.insert(words.field.clone(), on.into());
            } else {
                let of = shot.picture.as_deref().map(bare).filter(|of| !of.is_empty()).map_or_else(|| "no picture is named".to_owned(), |of| format!("there's no image box called {of}"));
                notes.push(format!("{name} has no picture yet: {of}. Make it with write_box, then give {name} its `picture` again, and nothing else of it."));
            }
        }
        // What goes on carries some of the shot before in, and has that much less room of its own.
        let carried = if shot.follows == Some(Follows::GoesOn) { CARRIED_S } else { 0.0 };
        let most = length.longest.filter(|_| carried == 0.0).or(length.max).unwrap_or(f64::MAX) - carried;
        let seconds = shot.seconds.filter(|seconds| *seconds > 0.0).or(there.is_none().then_some(USUAL_S)).map(|seconds| {
            // Made longer only as far as its model makes it in one go.
            let most = length.max.filter(|_| fit > 1.0).map_or(f64::MAX, |max| seconds.max(max - carried));
            if fit == 1.0 || elsewhere(&name) { seconds } else { ((seconds * fit * 10.0).round() / 10.0).min(most) }
        });
        if seconds.is_some_and(|seconds| seconds > most) {
            notes.push(format!("{name} is {most} s, the longest its model makes."));
        }
        let seconds = seconds.map(|seconds| seconds.min(most));
        if let Some(seconds) = seconds {
            // Shorter than its model makes, it's made at that length and cut in the film.
            block.insert(length.field.clone(), json!(seconds.max(length.min.unwrap_or(0.0))));
        }
        if let (Some(shape), Some(field)) = (&shape, field_of(tool, FieldRole::Shape))
            && (there.is_none() || asked.aspect_ratio.is_some())
        {
            block.insert(field.field.clone(), shape.clone());
        }
        let frames = seconds.map(|seconds| ((seconds * fps).round() as u64).max(1));
        // Said twice, the last stands.
        set.retain(|(held, _)| name_key(held) != name_key(&name));
        set.push((name.clone(), frames));
        let did = if there.is_some() { &mut changed } else { &mut made };
        if !did.contains(&name) {
            did.push(name.clone());
        }
        let mut node = Map::from_iter([(id, Value::Object(block))]);
        if let Some(full) = full {
            expanded.push((name.clone(), full));
        }
        if there.is_some() {
            node.insert("rev".into(), rev.clone().into());
        }
        nodes.insert(name, Value::Object(node));
    }
    // Where shots meet, the one before ends on the picture, whether this call makes it or it's there already.
    for (before, picture, usual, field) in ends {
        let held = written.get(&before);
        let now = nodes.get(&before).and_then(|node| words_of(node, &field)).or_else(|| held?.get(&field)?.as_str()).unwrap_or_default();
        let now = slotted(&without(now, &["last_frame"]), &picture, &format!("<last-frame:{picture}>"));
        let of = held.and_then(|held| held.get("tool")?.as_str()).unwrap_or(&usual).trim().to_owned();
        let node = nodes.entry(before.clone()).or_insert_with(|| json!({ "rev": rev }));
        if let Some(node) = node.as_object_mut() {
            node.entry(of).or_insert_with(|| json!({}))[&field] = now.into();
        }
        if held.is_some() && !changed.contains(&before) {
            changed.push(before);
        }
    }
    // The film's shape goes for all its shots.
    for held in before.iter().chain(&others).filter(|_| asked.aspect_ratio.is_some()).filter_map(|clip| written.get(shows(clip))) {
        let Some(tool) = held.get("tool").and_then(Value::as_str) else { continue };
        let field = toolbox::installed_tool(api, tool).filter(makes_shots).and_then(|tool| Some(field_of(&tool, FieldRole::Shape)?.field.clone()));
        if let Some(field) = field.filter(|_| !nodes.contains_key(&held.name)) {
            nodes.insert(held.name.clone(), json!({ tool: { field: shape }, "rev": rev }));
            changed.push(held.name.clone());
        }
    }
    let of_call = |name: &str| set.iter().find(|(held, _)| name_key(held) == name_key(name));

    // A clip of a shot whose length this call says shows all of that, whatever it showed before.
    let whole = |name: &str, frames: u64| Clip { clip: format!("<{name}>"), out: Some(frames), ..Clip::default() };
    let stays = |clip: &Clip| match of_call(shows(clip)) {
        Some((_, Some(frames))) => Clip { out: Some(clip.first.unwrap_or_default() + frames), ..clip.clone() },
        _ => clip.clone(),
    };
    let at = |seconds: f64| (seconds * fps).round() as u64;
    let mut after: Vec<Clip> = places.iter().filter_map(|place| {
        let Some((n, clip)) = place.asked else {
            return match place.was {
                Some(was) => Some(stays(was)),
                None => of_call(&place.name).and_then(|(name, frames)| Some(whole(name, (*frames)?))),
            };
        };
        let path = |key: &str| format!("changes[{n}].{key}");
        let inner = bare(&clip.clip);
        let of = named_in(inner);
        let (call, there) = (of_call(&of), written.get(&of));
        if call.is_none() && there.is_none() && place.was.is_none() {
            notes.push(format!("The film leaves out {of}: there's no such shot and no such box yet."));
            return None;
        }
        let kind = there.map_or_else(|| "video".to_owned(), |held| kind_of(held, lock, folder));
        let version = graph::mention(inner).and_then(|read| read.version);
        let named = there.map_or(&of, |held| &held.name);
        // One that stays keeps all that this call doesn't say: its length, its cut, how it lies in the frame, and its take.
        let old = place.was.cloned();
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
            // The end that isn't named stays as it was cut, where it can.
            let (from, to) = (clip.from_s.map(at), clip.to_s.map(at));
            let first = from.or(laid.first.filter(|first| to.is_none_or(|to| to > *first))).unwrap_or_default();
            let out = to.or(laid.out.filter(|_| clip.to_s.is_none())).filter(|out| *out > first);
            (laid.first, laid.out) = (Some(first).filter(|first| *first > 0), out);
        } else if let Some((_, Some(frames))) = call {
            (laid.first, laid.out) = (None, Some(*frames));
        }
        Some(laid)
    }).collect();

    let lasts = |held: &Boxed| planned_s(api, held);
    // A clip that a person put later keeps its place behind the clip it stood behind, and follows any other one.
    let ahead = |clips: &[Clip], n: usize| n.checked_sub(1).map(|n| name_key(shows(&clips[n])));
    for n in 0..after.len() {
        let stays = before.iter().enumerate().any(|(was, held)| held.at == after[n].at && name_key(shows(held)) == name_key(shows(&after[n])) && ahead(&before, was) == ahead(&after, n));
        if !stays {
            after[n].at = None;
        }
    }
    let known = film_frames(&after, |clip| frames_of(clip, fps, written, lock, lasts));
    // Once they're made to fit, a second or two in a minute isn't worth another call.
    let near = |want: f64| if fit == 1.0 && asked.length_s.is_some() { NEAR_S } else { NEAR_S.max(want * 0.03) };
    let length = known.map(|frames| frames as f64 / fps);
    if after.is_empty() {
        let out = set.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", ");
        notes.push(if out.is_empty() { format!("{timeline} shows no clip.") } else { format!("{timeline} shows no clip, so none of these: {out}. put_in shows them.") });
    } else if let (Some(want), Some(length)) = (asked.meant_s, length)
        && (length - want).abs() > near(want)
    {
        // Models can't add up: nearly right, the shots of this call are made to fit, each by the same part.
        let ours: f64 = after.iter().filter_map(|clip| of_call(shows(clip))?.1).sum::<u64>() as f64 / fps;
        if asked.length_s.is_some() && fit == 1.0 && wrongs.is_empty() && ours > 0.0 && (length - want).abs() <= ours * FITS {
            // One that's as long as its model makes stays so, and the others take its part.
            let (mut fit, mut last) = ((ours + want - length) / ours, None);
            for _ in 0..6 {
                let fitted = draft(api, folder, read, asked, fit)?;
                let Some(length) = fitted.length_s else { break };
                let there = (length - want).abs() <= NEAR_S;
                last = Some(fitted);
                if there { break }
                fit += (want - length) / ours;
            }
            // As near as its shots come: what's still missing is said.
            if let Some(fitted) = last { return Ok(fitted) }
        }
        // The gaps as well, or it would shorten a shot for one.
        let mut end = 0;
        let mut each: Vec<String> = vec![];
        for clip in &after {
            let frames = frames_of(clip, fps, written, lock, lasts).unwrap_or_default();
            let gap = clip.at.unwrap_or_default().saturating_sub(end);
            if gap > 0 {
                each.push(format!("a gap of {:.1}", gap as f64 / fps));
            }
            each.push(format!("{} {:.1}", shows(clip), frames as f64 / fps));
            end += gap + frames;
        }
        let mend = match length < want {
            true if fit > 1.0 => format!("None of them gets longer in one go: add shots that last {:.0} seconds together", want - length),
            true => "Add shots, or make some longer".to_owned(),
            false => "Take shots out, or make some shorter".to_owned(),
        };
        notes.push(format!("The film lasts {length:.1} seconds and not {want}: {}. {mend}.", each.join(", ")));
    }
    let others: Vec<Clip> = others.iter().map(|clip| if elsewhere(shows(clip)) { stays(clip) } else { clip.clone() }).collect();
    if let (Some(_), Some(own), Some(all)) = (asked.length_s, known, film_frames(&others, |clip| frames_of(clip, fps, written, lock, lasts)))
        && all > own
    {
        notes.push(format!("A clip in another row goes on for {:.1} seconds after the film's own.", (all - own) as f64 / fps));
    }
    if !wrongs.is_empty() {
        return Err(wrongs);
    }
    let played: Vec<String> = after.iter().map(|clip| shows(clip).to_owned()).collect();
    let mut put_in: Vec<String> = played.iter().filter(|name| !lies_in(&before, name) && written.get(name).is_some()).cloned().collect();
    put_in.dedup();
    let mut block = Map::from_iter([("timeline".to_owned(), json!(Timeline { tracks: tools::tracks_of(after.into_iter().chain(others).collect()) }))]);
    if let Some(shape) = &asked.aspect_ratio {
        block.insert("aspect_ratio".into(), json!(shape));
    }
    let tool = held.and_then(|held| held.get("tool")?.as_str()).unwrap_or(EDIT).to_owned();
    let mut node = Map::from_iter([(tool, Value::Object(block))]);
    if held.is_some() {
        node.insert("rev".into(), rev.into());
    }
    let chain = chain(played.iter().map(|name| {
        let new = nodes.get(name).and_then(|node| words_of(node, "prompt"));
        (name.as_str(), new.or_else(|| written.get(name)?.get("prompt")?.as_str()).unwrap_or_default())
    }), &is_box);
    nodes.insert(timeline.clone(), Value::Object(node));
    // Each beside the short words it was written with, as this call leaves them, which name all that it names.
    let there: Vec<String> = written.boxes.iter().map(|held| held.name.clone()).chain(set.iter().map(|(name, _)| name.clone())).collect();
    let mut kept = vec![];
    for (name, full) in expanded {
        let mut short = nodes.get(&name).and_then(|node| words_of(node, "prompt")).or_else(|| written.get(&name)?.get("prompt")?.as_str()).unwrap_or_default().to_owned();
        let (named, said) = functions::named_in_both(&short, &full, &name, &there);
        if named != short && let Some(block) = nodes.get_mut(&name).and_then(Value::as_object_mut).and_then(|node| node.values_mut().find_map(Value::as_object_mut)) {
            block.insert("prompt".into(), named.clone().into());
            short = named;
        }
        notes.extend(said.into_iter().map(|said| format!("{name}: {said}")));
        match nodes.get(&name).and_then(Value::as_object).is_some_and(|node| node.keys().any(|id| ::api::calcifer::tool::is_auto(id))) {
            true => notes.push(format!("{name}: {}", functions::NOT_KEPT)),
            false => kept.push((name, short, full)),
        }
    }
    let expanded = kept;
    for shot in shots.iter() {
        let pictures = written.boxes.iter().filter(|held| kind_of(held, lock, folder) == "image").map(|held| held.name.as_str());
        notes.extend(shot.prompt.as_deref().and_then(|words| functions::plainly_named(words, pictures)).map(|said| format!("{}: {said}", shot.shot)));
        let gone = [&shot.prompt, &shot.expanded].into_iter().flatten().flat_map(|words| functions::unfound(words, &is_box)).map(|name| format!("<{name}>")).collect::<BTreeSet<_>>();
        if !gone.is_empty() {
            notes.push(format!("{} names what no box is called: {}. Nobody sees it so: make it, or name a box that's there.", shot.shot, gone.into_iter().collect::<Vec<_>>().join(", ")));
        }
    }
    // Which shots have still to be written in full.
    if !set.is_empty() {
        let full = |name: &str| expanded.iter().any(|(held, ..)| name_key(held) == name_key(name)) || in_full(written.get(name)) && !reworded.iter().any(|one| name_key(one) == name_key(name));
        let shot = |name: &str| nodes.contains_key(name) || written.get(name).is_some_and(|held| held.get("tool").is_some() && kind_of(held, lock, folder) == "video");
        let left: Vec<&str> = played.iter().map(String::as_str).filter(|name| shot(name) && !full(name)).collect();
        if !left.is_empty() {
            notes.push(format!("Still without `expanded`: {}. Give each its full text with plan_timeline, as its `expanded` beside the `shot` and nothing else, one call for each.", left.join(", ")));
        }
    }
    // The full text is what its model gets: whom it doesn't name comes out as somebody else.
    for (name, short, full) in &expanded {
        // Where it begins on a picture there's nothing to go on from.
        let on = graph::mentions(short).into_iter().filter_map(graph::mention).find(|read| read.slot_key().as_deref() == Some("first_frame"));
        if let Some(on) = on.filter(|_| ["video continuation", "goes on without a cut"].iter().any(|said| full.contains(said))) {
            notes.push(format!("{name} begins on {}, but its `expanded` says that the take goes on. Give it again as a shot of its own, or make it follow with goes_on and no `picture`.", on.name));
        }
        let there = shown_in(full, &is_box);
        let gone: Vec<String> = shown_in(short, &is_box).into_iter().filter(|one| !there.iter().any(|other| name_key(other) == name_key(one))).map(|one| format!("<{one}>")).collect();
        if !gone.is_empty() {
            notes.push(format!("{name}'s `expanded` doesn't name {}, as its `prompt` does. Give it again with them.", gone.join(", ")));
        }
    }
    if fit != 1.0 && asked.length_s.zip(length).is_some_and(|(want, length)| (length - want).abs() <= near(want)) {
        notes.push(format!("The shots didn't add up to {} seconds, so each was made {}, by the same part or as far as its model goes.", asked.length_s.unwrap_or_default(), if fit > 1.0 { "longer" } else { "shorter" }));
    }
    Ok(Draft { name: timeline, nodes, made, changed, put_in, notes, chain, expanded, length_s: length.map(|length| (length * 100.0).round() / 100.0) })
}

/// What a call comes to, nothing of it written yet.
pub(super) struct Work {
    worked: Worked,
    pub name: String,
    /// What its model reads once it's written, and its person.
    pub output: String,
    pub said: String,
    expanded: Vec<(String, String, String)>,
}

pub(super) async fn work(api: &Arc<Api>, project: &Arc<Project>, given: &Map<String, Value>, lengths: &[(String, f64)]) -> Result<Work, Error> {
    let read = project.folder.node_snapshot()?;
    let mut asked = parse(given).map_err(|wrongs| told(&wrongs))?;
    let of = name_key(&as_name(&asked.name));
    asked.meant_s = asked.length_s.or_else(|| lengths.iter().find(|(name, _)| *name == of).map(|(_, length)| *length));
    let new: Vec<String> = asked.shots.iter().map(|shot| name_key(&as_name(&shot.shot))).collect();
    let is_box = |name: &str| read.written.get(name).is_some() || new.contains(&name_key(name));
    for words in asked.shots.iter_mut().flat_map(|shot| [&mut shot.prompt, &mut shot.expanded]).flatten() {
        *words = functions::spelled(words, &is_box);
    }
    let Draft { name, nodes, made, changed, put_in, notes: told_too, chain, expanded, length_s } = draft(api, &project.folder, &read, &asked, 1.0).map_err(|wrongs| told(&wrongs))?;
    let new = read.written.get(&name).is_none();
    let has = |name: &str, full: &str| read.written.get(name).and_then(|held| held.get(format::ENHANCED)?.as_object()).is_some_and(|all| all.values().any(|held| held.get("prompt").and_then(Value::as_str) == Some(full.trim())));
    let in_full: Vec<String> = expanded.iter().filter(|(name, _, full)| !has(name, full)).map(|(name, ..)| name_key(name)).collect();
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
    let changed: Vec<String> = changed.into_iter().filter(|name| !same(name) || in_full.contains(&name_key(name))).collect();
    let mut notes: Vec<String> = [&answer.warnings, &answer.notes, &answer.kept].into_iter().flatten().map(|said| format!("{}: {}", said.path, said.message)).collect();
    notes.extend(told_too);
    let list = |names: &[String]| history::listing(&names.iter().map(String::as_str).collect::<Vec<_>>());
    let did = [("made", &made), ("changed", &changed), ("put in", &put_in)].into_iter().filter(|(_, names)| !names.is_empty()).map(|(did, names)| format!("{did} {}", list(names)));
    let did = did.collect::<Vec<_>>().join(", ");
    let said = format!("{} {name}{}{did}", if new { "Made" } else { "Changed" }, if did.is_empty() { "" } else { ": " });
    let output = json!({ "timeline": name, "length_s": length_s, "made": made, "changed": changed, "chain": chain, "notes": notes }).to_string();
    Ok(Work { worked, name, output, said, expanded })
}

impl Work {
    /// Written, in its caller's act: all of it, or none.
    pub(super) fn write(&self, project: &Arc<Project>) -> Result<(), Error> {
        self.worked.write(project)?;
        self.expanded.iter().try_for_each(|(name, short, full)| vlm_routes::keep_expansion(&project.folder, name, short, full).map(drop))
    }

    /// What follows its write, once that has committed.
    pub(super) async fn done(self, api: &Arc<Api>, project: &Arc<Project>) -> Result<(), Error> {
        self.worked.done(api, project).await.map(drop)
    }
}
