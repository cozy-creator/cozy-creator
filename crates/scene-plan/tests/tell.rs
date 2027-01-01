//! Twelve stories told by hand, as calls: what each answers, and where everybody and everything is as each shot begins and ends (`stories.json`, from
//! the JavaScript pattern); and calls that are refused, or go through though they're loosely said.
use scene::{Pose, Scene};
use scene_plan::film::Cast;
use scene_plan::plan::Plan;
use scene_plan::tell::{Call, Shot, Teller, View, Where};
use serde_json::Value;

fn text(v: &Value) -> Option<String> {
    v.as_str().map(str::to_owned)
}

fn view(v: &Value) -> View {
    let shows = v["shows"].as_array().into_iter().flatten().filter_map(text).collect();
    View { shows, size: text(&v["size"]).unwrap(), from: text(&v["view"]).filter(|view| view != "any"), over: text(&v["over"]) }
}

fn pose(v: &Value) -> Option<Pose> {
    Some(match v.as_str()? {
        "sits" => Pose::Sits,
        "lies" => Pose::Lies,
        _ => Pose::Stands,
    })
}

fn call(call: &Value) -> Call {
    let a = &call["args"];
    let named = |key: &str| text(&a[key]).unwrap();
    let to = || Where { at: named("where"), of: text(&a["of"]) };
    let (pose, facing, seconds) = (pose(&a["pose"]), text(&a["facing"]), a["seconds"].as_u64().unwrap_or_default() as u32);
    match call["name"].as_str().unwrap() {
        "begin" => Call::Begin { seconds },
        "new_place" => Call::NewPlace { name: named("name"), kind: named("kind"), light: named("light") },
        "put_thing" => Call::PutThing { name: named("name"), kind: named("kind"), place: named("place"), to: to() },
        "put_person" => Call::PutPerson { name: named("name"), place: named("place"), to: to(), pose, facing },
        "shot" => Call::Shot { name: named("name"), place: named("place"), seconds, goes_on: a["begins"] == "goes on", view: view(a) },
        "go" => Call::Go { who: named("who"), to: to(), from: text(&a["from"]), pose, facing, story: named("story") },
        "change" => Call::Change { who: named("who"), pose, facing, story: named("story") },
        "take" => Call::Take { who: named("who"), thing: named("thing"), story: named("story") },
        "lay" => Call::Lay { who: named("who"), thing: named("thing"), to: to(), story: named("story") },
        "leave" => Call::Leave { who: named("who"), by: text(&a["by"]), story: named("story") },
        "camera" => Call::Camera { view: view(a) },
        "who_is_where" => Call::WhoIsWhere,
        "finish" => Call::Finish,
        other => panic!("{other}"),
    }
}

/// An answer without what the picture shows, which the camera decides: that sentence, and those on whose head isn't seen.
fn told(says: &str) -> String {
    let Some((before, after)) = says.split_once("The picture shows ") else { return says.to_owned() };
    // A name can have a full stop in it, so what comes after is known by how it begins.
    let begins = [" There's no ", " There's nobody ", " Their "];
    let next = begins.iter().filter_map(|start| after.find(start)).min();
    let about = |end: &str| after.find(end).map(|at| after[..at].rfind(". ").map_or(0, |from| from + 1));
    let elsewhere = [" is in ", " isn't in ", " aren't in "].into_iter().filter_map(about).min();
    let rest = next.into_iter().chain(elsewhere).min().map_or("", |at| &after[at..]);
    format!("{} {}", before.trim(), rest.trim()).trim().to_owned()
}

/// The same call as an edit of what's kept.
fn kept(plan: &mut Plan, one: &Value) -> String {
    match plan.call(one["name"].as_str().unwrap(), one["args"].as_object().unwrap()) {
        Ok((next, said)) => {
            *plan = next;
            said
        }
        Err(why) => format!("Not done: {why}"),
    }
}

fn says(teller: &mut Teller, one: &Value) -> String {
    teller.call(&call(one)).unwrap_or_else(|why| format!("Not done: {why}"))
}

/// Where the shots have everybody and everything at their beginning and end, beside what the pattern says: what differs, and how many were looked at.
fn compared(id: &str, shots: &[Shot], theirs: &Value, wrong: &mut Vec<String>) -> usize {
    let mut places = 0;
        let cast = Cast::of(shots);
        let scene = Scene { rooms: cast.rooms.clone(), people: cast.people.clone(), things: cast.things.clone(), shots: vec![] }.checked().unwrap();
        let mut from = 0.;
        for (shot, theirs) in shots.iter().zip(theirs.as_array().unwrap()) {
            let room = cast.places.iter().position(|place| *place == shot.place).unwrap();
            for (when, t) in [("begins", 0.), ("ends", f64::from(shot.seconds) - 0.001)] {
                let now = scene.places(room, from + t);
                let (people, things) = (&theirs[when]["people"], &theirs[when]["things"]);
                let number = |v: &Value| v.as_f64().unwrap();
                let mut same = |what: &str, ours: Option<Vec<f64>>, theirs: Option<Vec<f64>>| {
                    places += usize::from(theirs.is_some());
                    let close = match (&ours, &theirs) {
                        (Some(ours), Some(theirs)) => ours.iter().zip(theirs).all(|(a, b)| (a - b).abs() < 5e-3),
                        (None, None) => true,
                        _ => false,
                    };
                    if !close {
                        wrong.push(format!("{id}, shot {} {when}, {what}: {ours:.3?}, and the pattern {theirs:.3?}", shot.name));
                    }
                };
                for (name, held) in cast.names.iter().zip(&now.people) {
                    let v = &people[name];
                    let turned = |turn: f64| (turn - v["turn"].as_f64().unwrap_or_default() + 180.).rem_euclid(360.) - 180.;
                    let ours = held.map(|held| vec![held.at[0], held.at[1], held.z, f64::from(u8::from(Some(held.pose) == pose(&v["pose"]))), turned(held.turn) / 100.]);
                    same(name, ours, v.is_object().then(|| vec![number(&v["at"][0]), number(&v["at"][1]), number(&v["z"]), 1., 0.]));
                }
                for (name, held) in cast.kinds.iter().zip(&now.things) {
                    let v = &things[name];
                    same(name, held.map(|(at, _)| at.to_vec()), v.is_object().then(|| vec![number(&v["at"][0]), number(&v["at"][1]), number(&v["z"])]));
                }
            }
            from += f64::from(shot.seconds);
        }
    places
}

#[test]
fn twelve_stories_are_told_as_the_pattern_tells_them() {
    let all: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let (mut wrong, mut places) = (vec![], 0);
    for story in all["stories"].as_array().unwrap() {
        let id = story["id"].as_str().unwrap();
        // Call after call, and as the project keeps it: each call an edit, and the film told anew from what's kept then.
        let (mut teller, mut plan) = (Teller::default(), Plan::default());
        for (n, one) in story["calls"].as_array().unwrap().iter().enumerate() {
            let theirs = told(one["says"].as_str().unwrap());
            let ours = told(&says(&mut teller, one));
            if ours != theirs {
                wrong.push(format!("{id} {n} {} {}:\n  {ours}\n  {theirs}", one["name"], one["args"]));
            }
            let kept = told(&kept(&mut plan, one));
            if kept != theirs {
                wrong.push(format!("{id} {n} {} {}, kept:\n  {kept}\n  {theirs}", one["name"], one["args"]));
            }
        }
        places += compared(id, &teller.ended(), &story["shots"], &mut wrong);
        // Written down and read again it's the same film.
        let again = scene_plan::plan::read(&serde_json::to_value(&plan).unwrap()).unwrap();
        assert_eq!(again, plan, "{id}");
        places += compared(&format!("{id}, kept"), &again.film().shots(), &story["shots"], &mut wrong);
    }
    println!("{places} places");
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn what_cannot_be_done_is_said_and_what_is_loosely_said_goes_through() {
    let all: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let mut wrong = vec![];
    for one in all["spoiled"].as_array().unwrap().iter().chain(all["eased"].as_array().unwrap()) {
        let mut teller = Teller::default();
        let mut plan = Plan::default();
        let both = one["calls"].as_array().unwrap().iter().map(|call| [says(&mut teller, call), kept(&mut plan, call)]).last().unwrap();
        let theirs = told(one["last_says"].as_str().unwrap());
        for (ours, how) in both.iter().map(|ours| told(ours)).zip(["told", "kept"]) {
            if ours != theirs {
                wrong.push(format!("{}, {how}:\n  {ours}\n  {theirs}", one["why"]));
            }
        }
    }
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
}

/// A finished film changed afterwards, a shot and the beginning: the rest stays, and what it comes to is said.
#[test]
fn a_finished_film_is_changed_in_one_place() {
    let all: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let first = all["stories"].as_array().unwrap().iter().find(|story| story["id"] == all["changed"]["first"]).unwrap();
    let mut plan = Plan::default();
    first["calls"].as_array().unwrap().iter().for_each(|one| drop(kept(&mut plan, one)));
    let before = plan.clone();
    let mut wrong = vec![];
    for (n, one) in all["changed"]["then"].as_array().unwrap().iter().enumerate() {
        let (ours, theirs) = (told(&kept(&mut plan, one)), one["says"].as_str().unwrap());
        // What a call leaves out the pattern writes as undefined, and it says otherwise that nothing was told.
        let theirs = told(&theirs.replace(", pose: undefined", "").replace(", from: undefined", "").replace("Tilda,Benno", "Tilda, Benno"));
        let same = ours.replace("Tilda,Benno", "Tilda, Benno") == theirs || theirs.starts_with("Nothing was told") && ours.contains("what's done in it stays as it was");
        if !same {
            wrong.push(format!("{n} {} {}:\n  {ours}\n  {theirs}", one["name"], one["args"]));
        }
    }
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
    let changed: Vec<&String> = before.shots.iter().filter(|(name, shot)| plan.shots.get(*name) != Some(shot)).map(|held| held.0).collect();
    assert_eq!(changed, ["e", "h"], "one told anew, one taken out");
    assert_eq!(plan.open, None);
}

/// Each figure is in its own clothes' colour, its head lighter. Who has none gets one unlike the others'.
#[test]
fn a_figure_wears_its_own_colour() {
    let mut plan = Plan::default();
    for (name, args) in [
        ("new_place", serde_json::json!({"name": "Pier", "kind": "outdoors", "light": "noon"})),
        ("put_person", serde_json::json!({"name": "Amara", "place": "Pier", "where": "in the middle", "pose": "stands", "colour": "#f0e6d2"})),
        ("put_person", serde_json::json!({"name": "Joost", "place": "Pier", "where": "left of", "of": "Amara", "pose": "stands", "colour": "#c9704a"})),
        ("put_person", serde_json::json!({"name": "Wim", "place": "Pier", "where": "right of", "of": "Amara", "pose": "stands"})),
        ("shot", serde_json::json!({"name": "a", "place": "Pier", "seconds": 5, "begins": "cut", "shows": ["Amara"], "size": "wide", "view": "any"})),
    ] {
        plan = plan.call(name, args.as_object().unwrap()).unwrap().0;
    }
    let cast = plan.cast();
    assert_eq!(cast.names, ["Amara", "Joost", "Wim"]);
    let [amara, joost, wim] = &cast.people[..] else { unreachable!() };
    assert_eq!((amara.colour, amara.head), ([240, 230, 210], [245, 238, 225]));
    assert_eq!(joost.colour, [201, 112, 74]);
    assert_eq!(wim.colour, [74, 124, 158], "the one furthest from both");
}
