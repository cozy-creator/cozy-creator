//! A box's Scene (cl-1955) as the project holds it, and the assistant's functions that tell one (cl-1957). What it says and how each function changes
//! it is the crate `scene-plan`'s; here is where it's kept, and when a chat is offered what.
use api::{
    calcifer::node::{self, Apply},
    error::{Error, Kind},
};
pub(super) use scene_plan::plan::Plan;
use scene_plan::{kinds, plan};
use serde_json::{Map, Value, json};
use std::io::Write as _;
use strassen_media::image::encode_png_rgb;

use super::{
    apply,
    folder::NodeSnapshot,
    functions::{At, Args, Written as Wrote},
    Project, graph, history, vault,
    written::Boxed,
};

pub(super) const FIELD: &str = "scene";
/// The one function of these that's there before there is a Scene.
pub(super) const BEGIN: &str = "begin_scene";
/// How a Scene is told, which the model reads as it begins one.
const GUIDE: &str = include_str!("scene_guide.md");

/// The Scene in `value`, or all that's wrong with it, each with where in it.
pub(super) fn read(value: &Value) -> Result<plan::Plan, Vec<(String, String)>> {
    plan::read(value)
}

fn is_scene(held: &Boxed) -> bool {
    held.get(super::format::NODE_KIND).and_then(Value::as_str) == Some(FIELD)
}

/// Whether the project has one: only then a chat is offered what changes it.
pub(super) fn any(boxes: &[super::format::Asset]) -> bool {
    boxes.iter().any(|held| held.node_kind.as_deref() == Some(FIELD))
}

/// A shot of the Scene in pictures, as one of the project's files, and what to say with it.
pub(super) async fn drawn(project: &Project, name: &str, scene: &Value, number: Option<u32>) -> Result<(String, String), Error> {
    let plan = plan::read(scene).map_err(|_| wrong(format!("{name} can't be drawn as it stands.")))?;
    let access = vault::admit_work(project).await?;
    let (number, shot, place, sha256) = tokio::task::block_in_place(|| {
        let _read = access.here();
        let (number, shot, place, picture) = plan.picture(number.map(|number| number as usize), 640, 360).map_err(|why| wrong(format!("{name}: {why}")))?;
        let png = encode_png_rgb(&picture.data, picture.width as u32, picture.height as u32).map_err(|why| Error::new(Kind::Internal, "scene_picture", why.to_string()))?;
        // Beside its other files and nowhere else: an encrypted project's are encrypted there.
        let dir = &project.folder.dir;
        let io = |why: std::io::Error| Error::new(Kind::Internal, "scene_picture", why.to_string());
        let mut part = tempfile::Builder::new().suffix(".png").tempfile_in(dir).map_err(io)?;
        part.write_all(&png).map_err(io)?;
        Ok::<_, Error>((number, shot, place, project.folder.keep(part.path())?))
    })?;
    Ok((format!("{name}, shot {number} \"{shot}\" in {place}, four pictures: as it begins, in its middle, and below as it ends and from above then. From above the front is below, and an arrow shows where somebody looks:"), sha256))
}

/// Name, what a model reads of it, its arguments and those it needs.
type Row = (&'static str, &'static str, Value, &'static [&'static str]);

/// The functions, in the words that the trials of cl-1955 settled on.
pub(super) fn rows() -> Vec<Row> {
    let text = |about: &str| json!({"type": "string", "description": about});
    let one = |of: &[&str], about: &str| json!({"type": "string", "enum": of, "description": about});
    let pose = || one(&["stands", "sits", "lies"], "How they are then");
    let facing = || text("The name of whom or what they look at");
    let of = || text("The name of the thing or person that where belongs to; left out for a wall, side or the middle");
    let story = || text("What happens, in a short sentence");
    let stands: Vec<&str> = kinds::WHERE.into_iter().filter(|at| !["held by", "in"].contains(at)).collect();
    let things = kinds::THINGS.map(|kind| kind.0);
    let places = kinds::PLACES.map(|kind| kind.0);
    let (sizes, views) = (["close", "medium", "wide"], ["any", "face", "back", "looking left", "looking right"]);
    let size = || one(&sizes, "A face, to the waist, or all of them whole");
    let colour = || text("The main colour of their own clothes as #rrggbb, from their description: their figure is drawn in it. Only for somebody new");
    let names = |about: &str| json!({"type": "array", "items": {"type": "string"}, "description": about});
    let seconds = |about: &str| json!({"type": "integer", "minimum": 4, "maximum": 15, "description": about});
    vec![
        (BEGIN, "Begins a 3D scene: a film planned as a crude 3D play, with who stands where in each shot, before any picture is made. Call it first when somebody asks for a 3D scene, or to see who stands where. Answers how it's told.", json!({"name": text("A name for it, as a box"), "seconds": {"type": "integer", "minimum": 5, "maximum": 600, "description": "How long the film is to be, as it was asked for"}, "story": {"type": "array", "minItems": 1, "description": "The whole film first, as a list of shots in their order. Together they last as long as the film, and nothing happens twice", "items": {"type": "object", "properties": {"what": text("Where, who and what happens"), "seconds": seconds("How long")}, "required": ["what", "seconds"], "additionalProperties": false}}}), &["name", "seconds", "story"]),
        ("new_place", "Makes a place of the film, empty.", json!({"name": text("Its name"), "kind": one(&places, "How large"), "light": text("Its light, in a sentence")}), &["name", "kind", "light"]),
        ("put_thing", "Puts a thing somewhere, without anybody doing it: it's there from the beginning.", json!({"name": text("Its name"), "kind": one(&things, "What it is, or what comes nearest in size"), "place": text("The place"), "where": one(&kinds::WHERE, "How it stands to of. held by: somebody has it in their hand. in: it's in a bag or box, out of sight"), "of": of()}), &["name", "kind", "place", "where"]),
        ("put_person", "Puts a person somewhere, without their walking there: where they are at the beginning, or in a new shot. Whoever comes in later isn't put: they come with go.", json!({"name": text("Their name"), "place": text("The place"), "where": one(&stands, "How they stand to of"), "of": of(), "pose": pose(), "facing": facing(), "colour": colour()}), &["name", "place", "where", "pose"]),
        ("shot", "Begins the next shot. What people do after that, happens in it, one after the other.", json!({"name": text("Two or three words"), "place": text("The place"), "seconds": seconds("How long"), "begins": one(&["cut", "goes on"], "A cut to a new view, or the camera runs on from the shot before"), "shows": names("Names of whom and what the picture is to show, the most important first"), "size": size(), "view": one(&views, "How we see the first of them. any: from where all can be seen"), "over": text("Over whose shoulder, if so")}), &["name", "place", "seconds", "begins", "shows", "size", "view"]),
        ("go", "Somebody walks somewhere, in this shot. Whoever isn't here yet, comes in.", json!({"who": text("Who"), "where": one(&stands, "How it stands to of"), "of": of(), "from": text("Only for whoever comes in: the door or thing they come in by"), "pose": pose(), "facing": facing(), "colour": colour(), "story": story()}), &["who", "where", "story"]),
        ("change", "Somebody sits down, stands up, lies down or turns to somebody, where they are.", json!({"who": text("Who"), "pose": pose(), "facing": facing(), "story": story()}), &["who", "story"]),
        ("take", "Somebody takes a thing into their hand, also out of somebody else's.", json!({"who": text("Who"), "thing": text("What"), "story": story()}), &["who", "thing", "story"]),
        ("lay", "Somebody puts down what they hold.", json!({"who": text("Who"), "thing": text("What"), "where": one(&["on", "in", "at", "in front of", "left of", "right of"], "How it lies to of"), "of": of(), "story": story()}), &["who", "thing", "where", "of", "story"]),
        ("leave", "Somebody walks to the door and goes out of this place.", json!({"who": text("Who"), "by": text("The door or thing they leave by"), "story": story()}), &["who", "story"]),
        ("camera", "The camera moves on to another view, in this shot.", json!({"shows": names("Whom and what it shows then"), "size": size(), "view": one(&views, "How we see the first of them")}), &["shows", "size", "view"]),
        ("who_is_where", "Says where everybody is now and what they hold.", json!({}), &[]),
        ("what_shows", "Says what a shot shows.", json!({"shot": text("Its name")}), &["shot"]),
        ("take_back", "Takes back the last thing done in the last shot, or that shot if nothing is done in it.", json!({}), &[]),
        ("open_shot", "Opens a shot of the finished film to change it. Everything done in it is taken out and told anew with go, change, take, lay, leave and camera; its name, length and view can be given anew too. Nothing else changes. Close it with close_shot.", json!({"shot": text("Its name, or: the beginning, to change where people and things are before the first shot"), "seconds": seconds("Only if it changes"), "begins": one(&["cut", "goes on"], "Only if it changes"), "shows": names("Only if it changes: whom and what the picture is to show"), "size": one(&sizes, "Only if it changes"), "view": one(&views, "Only if it changes")}), &["shot"]),
        ("close_shot", "Closes what open_shot opened, and only that: any other shot ends by itself as the next one begins. Answers what the shots after it make of the change.", json!({}), &[]),
        ("remove", "Takes somebody or something out, while the beginning is open: they aren't there from then on. Or takes out a whole shot.", json!({"name": text("Who, what, or the shot's name")}), &["name"]),
        ("tell_shot", "Says what is done in a shot, call by call.", json!({"shot": text("Its name")}), &["shot"]),
        ("finish", "Say that the story is told. Answers how long the film is.", json!({}), &[]),
    ]
}

fn wrong(said: impl Into<String>) -> Error {
    Error::new(Kind::Validation, "function_call", said.into())
}

/// The box a call is about: the one it names, else the only Scene there is.
fn about(read: &NodeSnapshot, named: Option<&str>) -> Result<String, Error> {
    let scenes: Vec<&Boxed> = read.written.boxes.iter().filter(|held| is_scene(held)).collect();
    let all = || scenes.iter().map(|held| held.name.as_str()).collect::<Vec<_>>().join(", ");
    match (named, scenes.as_slice()) {
        (_, []) => Err(wrong(format!("There's no Scene yet. Call {BEGIN} first."))),
        (Some(name), _) => read.written.get(name).filter(|held| is_scene(held)).map(|held| held.name.clone()).ok_or_else(|| wrong(format!("There's no Scene called {name}. There are: {}.", all()))),
        (None, [one]) => Ok(one.name.clone()),
        (None, _) => Err(wrong(format!("Say which Scene in `scene`. There are: {}.", all()))),
    }
}

/// The story's shots, a line each: a person reads them on the box, and so does the chat later on. A box's description names nobody, so `<Lena>` is Lena.
fn listed(story: &[Value]) -> String {
    let line = |(i, shot): (usize, &Value)| format!("{}. {}, {} s", i + 1, shot["what"].as_str().unwrap_or_default().trim_end_matches('.').replace(['<', '>'], ""), shot["seconds"]);
    story.iter().enumerate().map(line).collect::<Vec<_>>().join("\n")
}

/// How long the story's shots are together, and what to do if that isn't the film's length. `same`: it's the list that stood there.
fn comes_to(story: &[Value], seconds: Option<u32>, same: bool) -> String {
    let all: u64 = story.iter().filter_map(|shot| shot["seconds"].as_u64()).sum();
    let asked = u64::from(seconds.unwrap_or_default());
    if all.abs_diff(asked) * 10 <= asked {
        return String::new();
    }
    let sum = format!(" The shots of your list last {all} seconds together.");
    if same {
        return format!("{sum} It's the same list as before, so go on with it: make the places and the shots, and tell more of the story where it belongs.");
    }
    // None lasts longer than 15 seconds.
    let least = asked.div_ceil(15);
    let more = if (story.len() as u64) < least { format!("it takes at least {least} shots, and you have {}", story.len()) } else { "give shots more seconds, or tell more of the story where it belongs".to_owned() };
    format!("{sum} Before anything else call {BEGIN} again with a list that lasts {asked}: {more}.")
}

/// The Scene that has a shot called `shot`, and the shot's number.
pub(super) fn with_shot(read: &NodeSnapshot, shot: &str) -> Option<(String, u32)> {
    read.written.boxes.iter().filter(|held| is_scene(held)).find_map(|held| Some((held.name.clone(), plan::read(held.get(FIELD)?).ok()?.number_of(shot)? as u32)))
}

/// What a call of one of them comes to, nothing of it written yet.
pub(super) async fn call(at: &At<'_>, args: &Args<'_>, function: &str) -> Result<Wrote, Error> {
    let read = at.project.folder.node_snapshot()?;
    let mut given: Map<String, Value> = args.given().clone();
    let begins = function == BEGIN;
    let name = if begins { args.name("name")?.to_owned() } else { about(&read, given.remove("scene").as_ref().and_then(Value::as_str))? };
    let held = read.written.get(&name);
    if begins {
        if !graph::is_name(&name) {
            return Err(wrong(format!("{name:?} can't be a box's name: only letters, digits, _ and -.")));
        }
        if held.is_some_and(|held| !is_scene(held)) {
            return Err(wrong(format!("{name} is another box. Give the Scene a name that no box has.")));
        }
    }
    let was = match held.and_then(|held| held.get(FIELD)).filter(|scene| !scene.is_null()) {
        None => plan::Plan::default(),
        Some(scene) => plan::read(scene).map_err(|wrongs| wrong(format!("{name} can't be changed as it stands: {}", wrongs.into_iter().map(|(at, why)| format!("{at}: {why}")).collect::<Vec<_>>().join(" "))))?,
    };
    // The whole film is told anew from it.
    let (next, said) = tokio::task::block_in_place(|| was.call(if begins { "begin" } else { function }, &given)).map_err(wrong)?;
    if let Some((_, why)) = next.wrong().into_iter().next() {
        return Err(wrong(why));
    }
    let story = if begins { given.get("story").and_then(Value::as_array).cloned().unwrap_or_default() } else { vec![] };
    let list = listed(&story);
    let same = begins && held.and_then(|held| held.get("description")?.as_str()) == Some(list.as_str());
    let output = match (begins, held) {
        (false, _) => said,
        (true, None) => format!("{said}{}\n\n{GUIDE}", comes_to(&story, next.seconds, same)),
        (true, Some(_)) => format!("{said}{}", comes_to(&story, next.seconds, same)),
    };
    if next == was && held.is_some() && (!begins || same) {
        return Ok(Wrote { name, output, said: "Read the Scene".into(), worked: None });
    }
    let mut node = Map::from_iter([("kind".to_owned(), json!(FIELD)), (FIELD.to_owned(), json!(next))]);
    if begins {
        node.insert("description".into(), list.into());
    }
    if held.is_some() {
        node.insert("rev".into(), node::rev_of(&read.heads).into());
    }
    let worked = apply::worked(at.api, at.project, &Apply { nodes: Map::from_iter([(name.clone(), Value::Object(node))]), ..Apply::default() }).await?;
    if let Some(said) = worked.answer.errors.first() {
        return Err(wrong(format!("{}: {}", said.path, said.message)));
    }
    if !worked.answer.conflicts.is_empty() {
        return Err(Error::new(Kind::Conflict, apply::RACED, format!("{name} changed while this was worked out. Call it again.")));
    }
    let said = if held.is_some() { format!("Changed the Scene {}", history::listing(&[name.as_str()])) } else { format!("Made the Scene {name}") };
    Ok(Wrote { name, output, said, worked: Some(worked) })
}

#[cfg(test)]
#[path = "scene_plan_tests.rs"]
pub(super) mod tests;
