//! The cameras of the twelve stories: as many heads as in the JavaScript pattern's pictures (`heads.json`: of each shot, whose are seen as it begins, in
//! its middle and as it ends). Which side a camera takes isn't compared, as two are often nearly as good.
use std::time::Instant;

use scene::{Checked, Shot, What};
use scene_plan::plan::Plan;
use serde_json::{Value, json};

fn told(calls: &Value) -> Plan {
    calls.as_array().unwrap().iter().fold(Plan::default(), |plan, one| {
        let args = one["args"].as_object().unwrap();
        plan.call(one["name"].as_str().unwrap(), args).map_or(plan, |done| done.0)
    })
}

/// Who is in the picture's room at second `t`, and whose head is seen.
fn heads(scene: &Checked, shot: &Shot, t: f64) -> (usize, Vec<String>) {
    let there = scene.places(shot.room, t).people.iter().flatten().count();
    let seen = scene.seen(shot.room, t, &shot.camera(t), 320, 180).into_iter().filter(|seen| seen.seen > 0.3 && seen.at.iter().all(|v| (0.02..0.98).contains(v)));
    (there, seen.filter_map(|seen| if let What::Person(i) = seen.what { Some(scene.people[i].name.clone()) } else { None }).collect())
}

#[test]
fn the_cameras_show_as_much_as_the_patterns() {
    let stories: Value = serde_json::from_str(include_str!("stories.json")).unwrap();
    let pattern: Value = serde_json::from_str(include_str!("heads.json")).unwrap();
    let (mut ours, mut theirs, mut there, mut lost) = (0, 0, 0, vec![]);
    for story in stories["stories"].as_array().unwrap() {
        let id = story["id"].as_str().unwrap();
        let plan = told(&story["calls"]);
        let began = Instant::now();
        let (scene, shots) = plan.scene().unwrap();
        println!("{id}: {} shots in {} ms", shots.len(), began.elapsed().as_millis());
        assert_eq!(scene.shots.len(), shots.len(), "{id}: every shot has a camera");
        for (shot, pattern) in scene.shots.iter().zip(pattern[id].as_array().unwrap()) {
            let long = shot.to - shot.from;
            for (t, pattern) in [0.05, long / 2., long - 0.05].into_iter().zip(pattern.as_array().unwrap()) {
                let (all, seen) = heads(&scene, shot, shot.from + t);
                there += all;
                ours += seen.len();
                theirs += pattern.as_array().unwrap().len();
                let missing: Vec<&str> = pattern.as_array().unwrap().iter().filter_map(Value::as_str).filter(|name| !seen.iter().any(|held| held == name)).collect();
                if !missing.is_empty() {
                    lost.push(format!("{id} {} at {t}: {}", shot.name, missing.join(", ")));
                }
            }
            let keys: Vec<Value> = shot.camera.iter().map(|(t, camera)| json!([t, camera.pos, camera.aim])).collect();
            println!("CAMERA {}", json!({"story": id, "shot": shot.name, "even": shot.even, "keys": keys}));
        }
    }
    println!("{there} heads are there, {ours} are seen, and {theirs} in the pattern's pictures. Seen only there:\n{}", lost.join("\n"));
    assert!(ours as f64 >= 0.97 * theirs as f64, "{ours} heads are seen, and {theirs} in the pattern's pictures");
}

/// The picture is told in words with the shot, and when the camera is to show somebody who isn't there, nothing changes.
#[test]
fn what_the_picture_shows_is_said() {
    let calls = json!([
        {"name": "new_place", "args": {"name": "Shed", "kind": "small_room", "light": "dusk"}},
        {"name": "put_thing", "args": {"name": "bench", "kind": "workbench", "place": "Shed", "where": "in the middle"}},
        {"name": "put_person", "args": {"name": "Petra", "place": "Shed", "where": "behind", "of": "bench", "pose": "stands", "facing": "us"}},
    ]);
    let plan = told(&calls);
    let call = |plan: &Plan, name: &str, args: Value| plan.call(name, args.as_object().unwrap());
    let (plan, said) = call(&plan, "shot", json!({"name": "a", "place": "Shed", "seconds": 6, "begins": "cut", "shows": ["Petra", "bench"], "size": "medium", "view": "any"})).unwrap();
    assert!(said.ends_with("The picture shows Petra's head, bench."), "{said}");
    assert!(call(&plan, "camera", json!({"shows": ["Joris"], "size": "close", "view": "face"})).unwrap_err().starts_with("Nobody and nothing of Joris is here"));
    let (plan, said) = call(&plan, "camera", json!({"shows": ["Petra"], "size": "close", "view": "face"})).unwrap();
    assert!(said.starts_with("The camera moves on. The picture shows Petra's head"), "{said}");
    let (_, _, _, picture) = plan.picture(None, 64, 36).unwrap();
    assert_eq!((picture.width, picture.height, picture.data.len()), (128, 72, 128 * 72 * 3));
}
