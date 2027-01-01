//! Twelve stories told by hand, as calls: what each answers, and where everybody and everything is as each shot begins and ends (`stories.json`, from
//! the JavaScript pattern); and calls that are refused, or go through though they're loosely said.
use scene::{Pose, Scene};
use scene_plan::film::Cast;
use scene_plan::tell::{Call, Teller, View, Where};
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

/// An answer without what the picture shows, which the camera decides.
fn told(says: &str) -> String {
    let (before, after) = says.split_once("The picture shows ").map_or((says, ""), |(before, after)| (before, after.split_once(". ").map_or("", |(_, rest)| rest)));
    let mut rest = after;
    while let Some((first, more)) = rest.split_once(". ").or_else(|| rest.strip_suffix('.').map(|first| (first, ""))).filter(|(first, _)| first.contains("'s head is hidden by ") || first.ends_with(" is outside the picture")) {
        rest = more;
    }
    format!("{before} {rest}").split_whitespace().collect::<Vec<_>>().join(" ")
}

fn says(teller: &mut Teller, one: &Value) -> String {
    teller.call(&call(one)).unwrap_or_else(|why| format!("Not done: {why}"))
}

#[test]
fn twelve_stories_are_told_as_the_pattern_tells_them() {
    let all: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let (mut wrong, mut places) = (vec![], 0);
    for story in all["stories"].as_array().unwrap() {
        let id = story["id"].as_str().unwrap();
        let mut teller = Teller::default();
        for (n, one) in story["calls"].as_array().unwrap().iter().enumerate() {
            let (ours, theirs) = (told(&says(&mut teller, one)), told(one["says"].as_str().unwrap()));
            if ours != theirs {
                wrong.push(format!("{id} {n} {} {}:\n  {ours}\n  {theirs}", one["name"], one["args"]));
            }
        }
        let shots = teller.ended();
        let cast = Cast::of(&shots);
        let scene = Scene { rooms: cast.rooms.clone(), people: cast.people.clone(), things: cast.things.clone(), shots: vec![] }.checked().unwrap();
        let mut from = 0.;
        for (shot, theirs) in shots.iter().zip(story["shots"].as_array().unwrap()) {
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
        let last = one["calls"].as_array().unwrap().iter().map(|call| says(&mut teller, call)).last().unwrap();
        let (ours, theirs) = (told(&last), told(one["last_says"].as_str().unwrap()));
        if ours != theirs {
            wrong.push(format!("{}:\n  {ours}\n  {theirs}", one["why"]));
        }
    }
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
}
