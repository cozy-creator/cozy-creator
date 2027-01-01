//! What the JavaScript pattern's solver was given and answered while twelve stories were told (`solve.json`), and what ours answers.
use scene::{Pose, Side};
use scene_plan::solve::{Act, Body, Dir, Done, Gaze, Go, PersonIn, Put, Source, Step, Thing, ThingIn, To, solve};
use serde_json::{Map, Value};

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or_default()
}

fn text(v: &Value) -> Option<String> {
    v.as_str().map(str::to_owned)
}

fn two(v: &Value) -> [f64; 2] {
    [number(&v[0]), number(&v[1])]
}

fn three(v: &Value) -> [f64; 3] {
    [number(&v[0]), number(&v[1]), number(&v[2])]
}

fn pose(v: &Value) -> Option<Pose> {
    Some(match v.as_str()? {
        "sits" => Pose::Sits,
        "lies" => Pose::Lies,
        _ => Pose::Stands,
    })
}

fn wall(v: &Value) -> Option<Side> {
    Some(match v.as_str()? {
        "back" => Side::Back,
        "front" => Side::Front,
        "left" => Side::Left,
        _ => Side::Right,
    })
}

fn side(v: &Value) -> Option<Dir> {
    Some(match v.as_str()? {
        "front" => Dir::Front,
        "behind" => Dir::Behind,
        "left" => Dir::Left,
        _ => Dir::Right,
    })
}

fn put(v: &Value) -> Put {
    if let Some(side) = wall(&v["wall"]) {
        return Put::Wall { side, along: number(&v["along"]) };
    }
    if let Some(of) = text(&v["in"]) {
        return Put::In(of);
    }
    if let Some(who) = text(&v["held_by"]) {
        return Put::HeldBy(who);
    }
    if let Some(of) = text(&v["on"]) {
        return Put::On { of, near: text(&v["near"]) };
    }
    match text(&v["at"]) {
        Some(of) => Put::Beside { of, side: side(&v["side"]), gap: v["gap"].as_f64() },
        None => Put::At(two(&v["at"])),
    }
}

fn go(v: &Value) -> Go {
    let to = match (text(&v["on"]), text(&v["at"])) {
        (Some(of), _) => Some(To::On { of, end: side(&v["end"]) }),
        (None, Some(of)) if of == "outside" => Some(To::Outside),
        (None, Some(of)) => Some(To::Beside { of, side: side(&v["side"]) }),
        (None, None) => v["at"].is_array().then(|| To::At(two(&v["at"]))),
    };
    let names: Vec<String> = match &v["faces"] {
        Value::Array(names) => names.iter().filter_map(text).collect(),
        one => text(one).into_iter().collect(),
    };
    let faces = match names.first().map(String::as_str) {
        None => None,
        Some("us") => Some(Gaze::Us),
        Some("left") => Some(Gaze::Left),
        Some("right") => Some(Gaze::Right),
        Some("away") => Some(Gaze::Away),
        Some(_) => Some(Gaze::At(names)),
    };
    Go { to, pose: pose(&v["pose"]), faces, from: text(&v["from"]) }
}

fn entries(v: &Value) -> impl Iterator<Item = (&String, &Value)> {
    v.as_object().into_iter().flat_map(Map::iter)
}

fn source(given: &Value) -> Source {
    let thing = |v: &Value| match v.get("fixed") {
        Some(is) => ThingIn::Is(Thing { size: three(&is["size"]), round: is["shape"] == "round", at: two(&is["at"]), z: number(&is["z"]), turn: number(&is["turn"]), wall: wall(&is["wall"]), held: None }),
        None => ThingIn::Put { size: three(&v["size"]), round: v["shape"] == "round", up: number(&v["up"]), to: put(v) },
    };
    let person = |v: &Value| match v.get("fixed") {
        Some(is) => {
            let body = Body { spot: two(&is["spot"]), z: number(&is["z"]), pose: pose(&is["pose"]).unwrap(), turn: number(&is["turn"]), look: text(&is["look"]), front: is["front"].as_f64(), gone: is["gone"] == true, seat: false };
            PersonIn::Is(body, Go { to: None, ..go(v) })
        }
        None => PersonIn::Put(go(v)),
    };
    let people: Vec<(String, PersonIn)> = entries(&given["people"]).map(|(name, v)| (name.clone(), person(v))).collect();
    let things: Vec<(String, ThingIn)> = entries(&given["things"]).map(|(name, v)| (name.clone(), thing(v))).collect();
    let steps = given["beats"].as_array().unwrap().iter().map(|beat| Step {
        t: number(&beat["t"]),
        lasts: number(&beat["lasts"]),
        acts: entries(beat).filter(|(_, v)| v.is_object()).map(|(name, v)| if people.iter().any(|held| held.0 == *name) { Act::Person(name.clone(), go(v)) } else { Act::Thing(name.clone(), put(v)) }).collect(),
    }).collect();
    Source { room: given["room"].is_array().then(|| three(&given["room"])), things, people, steps }
}

#[test]
fn it_works_out_what_the_pattern_does() {
    let all: Vec<Value> = serde_json::from_str(include_str!("solve.json")).unwrap();
    let mut wrong = vec![];
    for (n, pair) in all.iter().enumerate() {
        let answer = &pair["answer"];
        let mut off = vec![];
        let mut same = |what: String, ours: &[f64], theirs: &[f64]| if ours.len() != theirs.len() || ours.iter().zip(theirs).any(|(a, b)| (a - b).abs() > 2e-3) { off.push(format!("{what}: {ours:.3?}, and the pattern {theirs:.3?}")) };
        let turned = |a: f64, b: f64| ((a - b + 180.).rem_euclid(360.) - 180.).abs();
        match solve(&source(&pair["given"])) {
            Err(why) => off.push(why),
            Ok(ours) => {
                for (name, thing) in &ours.things {
                    let theirs = &answer["things"][name];
                    if thing.held.is_some() || theirs["held"].is_string() {
                        same(format!("{name} is held by {:?}, {}", thing.held, theirs["held"]), &[f64::from(u8::from(thing.held == text(&theirs["held"])))], &[1.]);
                    } else {
                        same(name.clone(), &[thing.at[0], thing.at[1], thing.z, thing.turn], &[number(&theirs["at"][0]), number(&theirs["at"][1]), number(&theirs["z"]), number(&theirs["turn"])]);
                    }
                }
                let body = |what: &str, body: &Body, v: &Value, turn: &str, same: &mut dyn FnMut(String, &[f64], &[f64])| {
                    same(format!("{what} {:?} {}", body.pose, v["pose"]), &[body.spot[0], body.spot[1], body.z, f64::from(u8::from(Some(body.pose) == pose(&v["pose"])))], &[number(&v["at"][0]), number(&v["at"][1]), number(&v["z"]), 1.]);
                    same(format!("{what} to the front {:?} {}", body.front, v["front"]), &[body.front.unwrap_or(-1.)], &[v["front"].as_f64().unwrap_or(-1.)]);
                    same(format!("{what} turned {} {}", body.turn, v[turn]), &[turned(body.turn, number(&v[turn]))], &[0.]);
                };
                for (name, held) in ours.people.iter().filter(|(_, body)| !body.gone) {
                    body(name, held, &answer["people"][name], "turn", &mut same);
                }
                for (i, (_, _, done)) in ours.steps.iter().enumerate() {
                    let theirs = &answer["beats"][i];
                    for one in done {
                        match one {
                            Done::Gone(name) => same(format!("step {i}: {name} goes"), &[1.], &[f64::from(u8::from(theirs[name]["gone"] == true))]),
                            Done::Thing(name, thing) => {
                                let v = &theirs[name];
                                same(format!("step {i}: {name} held {:?} {}", thing.held, v["held"]), &[f64::from(u8::from(thing.held == text(&v["held"])))], &[1.]);
                                if thing.held.is_none() {
                                    same(format!("step {i}: {name}"), &[thing.at[0], thing.at[1], thing.z], &[number(&v["at"][0]), number(&v["at"][1]), number(&v["z"])]);
                                }
                            }
                            Done::Person { name, from, via, body: held, .. } => {
                                let v = &theirs[name];
                                if v["at"].is_array() {
                                    body(&format!("step {i}: {name}"), held, v, "faces", &mut same);
                                } else {
                                    same(format!("step {i}: {name} turned"), &[turned(held.turn, number(&v["faces"]))], &[0.]);
                                }
                                let flat = |v: &Value| v.as_array().into_iter().flatten().flat_map(two).collect::<Vec<_>>();
                                same(format!("step {i}: {name} by way of"), via.as_flattened(), &flat(&v["via"]));
                                same(format!("step {i}: {name} comes from"), from.as_ref().map_or(&[], |from| &from[..]), &v["from"].as_array().map(|from| from.iter().map(number).collect::<Vec<_>>()).unwrap_or_default());
                            }
                        }
                    }
                }
            }
        }
        if !off.is_empty() {
            wrong.push(format!("{n}: {}", off.join("; ")));
        }
    }
    assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), all.len(), wrong.join("\n"));
}
