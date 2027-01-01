//! Eighteen stories told by hand, as calls: what each answers, and where everybody and everything is as each shot begins and ends (`stories.json`, from
//! the JavaScript pattern); and calls that are refused, or go through though they're loosely said.
use scene::{Pose, Scene};
use scene_plan::film::Cast;
use scene_plan::plan::Plan;
use scene_plan::tell::Shot;
use serde_json::{Value, json};

fn pose(pose: Pose) -> &'static str {
    match pose {
        Pose::Stands => "stands",
        Pose::Sits => "sits",
        Pose::Lies => "lies",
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

/// An answer without whom somebody faces.
fn gazeless(says: &str) -> String {
    let Some((before, after)) = says.split_once(", faces ") else { return says.to_owned() };
    format!("{before}{}", &after[after.find([',', '.']).unwrap_or(after.len())..])
}

/// Ours as the pattern would say it: it doesn't say where a thing is after it's taken, laid or put, and "at the basket" of who sits on the floor.
fn plainer(ours: String, theirs: &str, one: &Value) -> String {
    let ours = ours.replace(" on the floor beside ", " at ");
    match one["name"].as_str().unwrap() {
        "take" | "lay" if ours.ends_with(theirs) => theirs.to_owned(),
        "put_thing" if !ours.starts_with("Not done") && ours.contains(one["args"]["name"].as_str().unwrap()) => theirs.to_owned(),
        _ => ours,
    }
}

/// A call as an edit of what's kept.
fn kept(plan: &mut Plan, one: &Value) -> String {
    match plan.call(one["name"].as_str().unwrap(), one["args"].as_object().unwrap()) {
        Ok((next, said)) => {
            *plan = next;
            said
        }
        Err(why) => format!("Not done: {why}"),
    }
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
                    let ours = held.map(|held| vec![held.at[0], held.at[1], held.z, f64::from(u8::from(pose(held.pose) == v["pose"])), turned(held.turn) / 100.]);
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
fn eighteen_stories_are_told_as_the_pattern_tells_them() {
    let all: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let (mut wrong, mut places) = (vec![], 0);
    for story in all["stories"].as_array().unwrap() {
        let id = story["id"].as_str().unwrap();
        let mut plan = Plan::default();
        for (n, one) in story["calls"].as_array().unwrap().iter().enumerate() {
            let theirs = told(one["says"].as_str().unwrap());
            let ours = told(&kept(&mut plan, one));
            let ours = plainer(ours, &theirs, one);
            // Put somewhere, too, they face whom they were told to, where the pattern names whoever else stands that way.
            let (ours, theirs) = match one["args"]["facing"].as_str() {
                Some(facing) if one["name"] == "put_person" && ours.contains(&format!(", faces {facing}.")) => (gazeless(&ours), gazeless(&theirs)),
                _ => (ours, theirs),
            };
            // Qwen4 took "isn't in any place yet or any more" for somebody who hadn't got out.
            let same = ours == theirs || one["name"] == "leave" && ours.contains(" has gone out of ") && theirs.ends_with(" isn't in any place yet or any more.");
            if !same {
                wrong.push(format!("{id} {n} {} {}:\n  {ours}\n  {theirs}", one["name"], one["args"]));
            }
        }
        // Written down and read again it's the same film.
        let again = scene_plan::plan::read(&serde_json::to_value(&plan).unwrap()).unwrap();
        assert_eq!(again, plan, "{id}");
        places += compared(id, &again.film().shots(), &story["shots"], &mut wrong);
    }
    println!("{places} places");
    assert!(wrong.is_empty(), "{} differ:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn what_cannot_be_done_is_said_and_what_is_loosely_said_goes_through() {
    let all: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let mut wrong = vec![];
    for one in ["spoiled", "eased", "seats"].iter().flat_map(|kind| all[*kind].as_array().unwrap()) {
        let mut plan = Plan::default();
        let last = one["calls"].as_array().unwrap().iter().map(|call| kept(&mut plan, call)).last().unwrap();
        let (ours, theirs) = (told(&last), told(one["last_says"].as_str().unwrap()));
        let ours = plainer(ours, &theirs, one["calls"].as_array().unwrap().last().unwrap());
        // The same said otherwise, and what Calcifer says, which has the list.
        let theirs = match one["why"].as_str().unwrap() {
            "a thing put while the shot waits" => "door is at the left wall in Room, from the first picture on.".to_owned(),
            "a list that's too short" => "The film is to be 120 seconds long.".to_owned(),
            _ => theirs,
        };
        if ours != theirs {
            wrong.push(format!("{}:\n  {ours}\n  {theirs}", one["why"]));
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
        ("new_place", json!({"name": "Pier", "kind": "outdoors", "light": "noon"})),
        ("put_person", json!({"name": "Amara", "place": "Pier", "where": "in the middle", "pose": "stands", "colour": "#f0e6d2"})),
        ("put_person", json!({"name": "Joost", "place": "Pier", "where": "left of", "of": "Amara", "pose": "stands", "colour": "#c9704a"})),
        ("put_person", json!({"name": "Wim", "place": "Pier", "where": "right of", "of": "Amara", "pose": "stands"})),
        ("shot", json!({"name": "a", "place": "Pier", "seconds": 5, "begins": "cut", "shows": ["Amara"], "size": "wide", "view": "any"})),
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

/// As Qwen4 called them in Cozy, where the pattern's answers led it astray: who's put into a shot that has just begun is there as it begins, whom
/// somebody was told to look at is named and not who else stands that way, and a shot needs no closing.
#[test]
fn what_qwen4_calls_leads_on() {
    let mut plan = Plan::default();
    let mut says = |name: &str, args: Value| kept(&mut plan, &json!({"name": name, "args": args}));
    says("new_place", json!({"name": "Gallery", "kind": "hall", "light": "bright"}));
    says("put_thing", json!({"name": "pedestal", "kind": "pedestal", "place": "Gallery", "where": "in the middle"}));
    says("put_thing", json!({"name": "vase", "kind": "pot", "place": "Gallery", "where": "on", "of": "pedestal"}));
    says("put_person", json!({"name": "Hugo", "place": "Gallery", "where": "left of", "of": "pedestal", "pose": "stands", "facing": "vase"}));
    says("shot", json!({"name": "a", "place": "Gallery", "seconds": 8, "begins": "cut", "shows": ["Gallery", "vase", "Hugo"], "size": "wide", "view": "any"}));
    let said = says("put_person", json!({"name": "Liv", "place": "Gallery", "where": "right of", "of": "pedestal", "pose": "stands", "facing": "vase"}));
    assert_eq!(said, "Liv stands at pedestal in Gallery, faces vase. Liv is there from the first picture on. It's so from the beginning of shot a, which goes on.");
    let said = says("put_person", json!({"name": "Hugo", "place": "Gallery", "where": "behind", "of": "pedestal", "pose": "stands", "facing": "Liv"}));
    assert_eq!(said, "Hugo stands at pedestal in Gallery, faces Liv. It's so from the beginning of shot a, which goes on.");
    assert_eq!(says("take", json!({"who": "Liv", "thing": "vase", "story": "Liv picks it up"})), "Liv holds vase. Liv stands at pedestal in Gallery, faces pedestal, holds vase.");
    assert_eq!(says("take", json!({"who": "Liv", "thing": "vase", "story": "Liv has it"})), "Not done: Liv holds vase already.");
    assert!(says("close_shot", json!({})).starts_with("Nothing is open: a shot ends by itself as the next one begins."));
    assert!(says("shot", json!({"name": "b", "place": "Gallery", "seconds": 8, "begins": "goes on", "shows": ["Liv"], "size": "medium", "view": "any"})).starts_with("Shot b begins, the film is 16"));
}

/// A shot that's open and has nothing done in it can't be taken back, and one that another computer took out counts as closed.
#[test]
fn an_opened_shot_that_is_gone_is_closed() {
    let mut plan = Plan::default();
    let says = |plan: &mut Plan, name: &str, args: Value| kept(plan, &json!({"name": name, "args": args}));
    says(&mut plan, "new_place", json!({"name": "Pier", "kind": "outdoors", "light": "noon"}));
    says(&mut plan, "put_person", json!({"name": "Wim", "place": "Pier", "where": "in the middle", "pose": "stands"}));
    for (shot, facing) in [("a", "left"), ("b", "right")] {
        says(&mut plan, "shot", json!({"name": shot, "place": "Pier", "seconds": 5, "begins": "cut", "shows": ["Wim"], "size": "wide", "view": "any"}));
        says(&mut plan, "change", json!({"who": "Wim", "facing": facing, "story": "He turns"}));
    }
    says(&mut plan, "open_shot", json!({"shot": "b"}));
    let opened = plan.clone();
    assert!(says(&mut plan, "take_back", json!({})).starts_with("Taken back: change Wim."));
    assert_eq!(says(&mut plan, "take_back", json!({})), "Not done: Nothing is done in shot b now. To take out the shot itself, call close_shot and then remove.");

    for (name, args) in [
        ("change", json!({"who": "Wim", "facing": "us", "story": "He turns"})),
        ("take_back", json!({})),
        ("put_person", json!({"name": "Ada", "place": "Pier", "where": "left of", "of": "Wim", "pose": "stands"})),
        ("put_thing", json!({"name": "rope", "kind": "bag", "place": "Pier", "where": "held by", "of": "Wim"})),
        ("close_shot", json!({})),
        ("who_is_where", json!({})),
    ] {
        let mut plan = opened.clone();
        plan.shots.remove("b");
        let said = says(&mut plan, name, args);
        assert!(!said.starts_with("Not done"), "{name}: {said}");
        assert!(name == "who_is_where" || plan.open.is_none(), "{name}");
    }
}

/// Where something or somebody came to be is said from the worked-out places, not from the words of the call: Qwen4 put a bag "in front of Brandt",
/// was told nothing of it, and never knew that it stood on the desk; and "lies at bed" was the floor.
#[test]
fn an_answer_says_where_it_is_now() {
    let mut plan = Plan::default();
    let mut says = |name: &str, args: Value| kept(&mut plan, &json!({"name": name, "args": args}));
    says("new_place", json!({"name": "office", "kind": "room", "light": "night"}));
    says("put_thing", json!({"name": "desk", "kind": "desk", "place": "office", "where": "in the middle"}));
    says("put_thing", json!({"name": "bed", "kind": "bed", "place": "office", "where": "at the left wall"}));
    assert_eq!(says("put_thing", json!({"name": "box", "kind": "small_box", "place": "office", "where": "on", "of": "desk"})), "box is on desk in office.");
    assert_eq!(says("put_thing", json!({"name": "bag", "kind": "bag", "place": "office", "where": "held by", "of": "Samira"})), "Samira holds bag.");
    assert_eq!(says("put_thing", json!({"name": "crate", "kind": "parcel", "place": "office", "where": "right of", "of": "bed"})), "crate is on the floor beside bed in office.");
    says("put_person", json!({"name": "Samira", "place": "office", "where": "in front of", "of": "desk", "pose": "stands", "facing": "desk"}));
    says("put_person", json!({"name": "Brandt", "place": "office", "where": "right of", "of": "Samira", "pose": "stands", "facing": "Samira"}));
    says("shot", json!({"name": "a", "place": "office", "seconds": 15, "begins": "cut", "shows": ["Samira"], "size": "wide", "view": "any"}));
    assert!(says("take", json!({"who": "Samira", "thing": "box", "story": "s"})).starts_with("Samira holds box. Samira stands"));
    assert!(says("lay", json!({"who": "Samira", "thing": "box", "where": "in", "of": "bag", "story": "s"})).starts_with("box is in bag, which Samira holds. Samira stands"));
    says("shot", json!({"name": "b", "place": "office", "seconds": 15, "begins": "cut", "shows": ["Samira"], "size": "wide", "view": "any"}));
    let said = says("lay", json!({"who": "Samira", "thing": "bag", "where": "in front of", "of": "Brandt", "story": "s"}));
    println!("{said}");
    assert!(said.starts_with("bag is on the floor beside Brandt in office. Samira stands") || said.starts_with("bag is on desk in office. Samira stands"), "{said}");
    let (_, held) = plan.scene().unwrap();
    let after = &held.last().unwrap().worked.after.things.iter().find(|held| held.0 == "bag").unwrap().1.thing;
    assert_eq!(said.contains("on the floor"), after.z < 0.05, "{said}, at {}", after.z);
    let mut says = |name: &str, args: Value| kept(&mut plan, &json!({"name": name, "args": args}));
    assert!(says("go", json!({"who": "Brandt", "where": "at", "of": "bed", "pose": "lies", "story": "s"})).starts_with("Brandt lies on bed in office"));
}
