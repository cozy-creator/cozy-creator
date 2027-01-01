use std::path::Path;
use std::process::Command;
use std::time::Instant;

use scene::{Camera, Checked, Look, Person, Pose, Rests, Room, Scene, Seen, Shape, Shot, Side, Stance, Step, Thing, What};
use serde_json::Value;
use strassen_media::image::try_decode_png;
use strassen_media::{Mp4Reader, RgbImage, encode_png_rgb};

const TILE: (usize, usize) = (336, 192);
const ROOM: Room = Room { width: 10., depth: 12., height: 3. };

struct Proof {
    name: String,
    scene: Scene,
    looks: Vec<(usize, f64)>,
}

/// The scenes in pattern.json: the film of two minutes is the last one. pattern.png has what the JavaScript pattern drew for each look, six in a row.
fn proofs() -> Vec<Proof> {
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let n = |v: &Value| v.as_f64().unwrap();
    let index = |v: &Value| v.as_u64().unwrap() as usize;
    let two = |v: &Value| [n(&v[0]), n(&v[1])];
    let three = |v: &Value| [n(&v[0]), n(&v[1]), n(&v[2])];
    let colour = |v: &Value| three(v).map(|c| c as u8);
    let text = |v: &Value| v.as_str().unwrap().to_owned();
    let person = |p: &Value| Person {
        name: text(&p["name"]),
        height: n(&p["height"]),
        colour: colour(&p["colour"]),
        head: colour(&p["colour"]),
        steps: (list(&p["steps"]).iter())
            .map(|s| Step {
                t: n(&s["t"]),
                takes: n(&s["takes"]),
                by: list(&s["by"]).iter().map(two).collect(),
                to: s["to"].is_object().then(|| Stance {
                    room: index(&s["to"]["place"]),
                    at: two(&s["to"]["at"]),
                    z: n(&s["to"]["z"]),
                    turn: n(&s["to"]["turn"]),
                    pose: match s["to"]["pose"].as_str() {
                        Some("sits") => Pose::Sits,
                        Some("lies") => Pose::Lies,
                        _ => Pose::Stands,
                    },
                    look: None,
                    front: None,
                }),
            })
            .collect(),
    };
    let rests = |to: &Value| match to["held"].as_u64() {
        Some(who) => Rests::HeldBy(who as usize),
        None => Rests::At { room: index(&to["place"]), at: two(&to["at"]), z: n(&to["z"]), turn: n(&to["turn"]) },
    };
    let thing = |o: &Value| Thing {
        name: text(&o["name"]),
        shape: if o["round"] == true { Shape::Round } else { Shape::Box },
        size: three(&o["size"]),
        colour: colour(&o["colour"]),
        wall: o["wall"].as_str().map(|w| match w {
            "back" => Side::Back,
            "front" => Side::Front,
            "left" => Side::Left,
            _ => Side::Right,
        }),
        steps: list(&o["steps"]).iter().map(|s| (n(&s["t"]), rests(&s["to"]))).collect(),
    };
    let shot = |h: &Value| Shot {
        name: text(&h["name"]),
        room: index(&h["place"]),
        from: n(&h["from"]),
        to: n(&h["to"]),
        even: h["even"] == true,
        camera: list(&h["keys"]).iter().map(|k| (n(&k["t"]), Camera { pos: three(&k["pos"]), aim: three(&k["aim"]), lens: n(&k["lens"]) })).collect(),
    };
    let all: Value = serde_json::from_str(include_str!("pattern.json")).unwrap();
    (list(&all).iter())
        .map(|s| {
            let shots: Vec<_> = list(&s["shots"]).iter().map(shot).collect();
            Proof {
                name: text(&s["name"]),
                looks: list(&s["looks"]).iter().map(|l| (shots.iter().position(|shot| l[0] == shot.name.as_str()).unwrap(), n(&l[1]))).collect(),
                scene: Scene {
                    rooms: list(&s["rooms"]).iter().map(three).map(|[width, depth, height]| Room { width, depth, height }).collect(),
                    people: list(&s["people"]).iter().map(person).collect(),
                    things: list(&s["things"]).iter().map(thing).collect(),
                    shots,
                },
            }
        })
        .collect()
}

fn film() -> Scene {
    proofs().pop().unwrap().scene
}

fn whole(rooms: usize, people: Vec<Person>, things: Vec<Thing>) -> Checked {
    Scene { rooms: vec![ROOM; rooms], people, things, shots: vec![] }.checked().unwrap()
}

/// For whoever wants to look: target/tmp.
fn save(name: &str, bytes: &[u8]) {
    std::fs::write(Path::new(env!("CARGO_TARGET_TMPDIR")).join(name), bytes).unwrap();
}

fn save_picture(name: &str, p: &RgbImage) {
    save(name, &encode_png_rgb(&p.data, p.width as u32, p.height as u32).unwrap());
}

#[test]
fn it_draws_what_the_javascript_pattern_draws() {
    let (width, _, pattern) = try_decode_png(include_bytes!("pattern.png"), false).unwrap();
    let mut ours = RgbImage { width: width as usize, height: pattern.len() / 3 / width as usize, data: vec![0; pattern.len()] };
    let (mut i, mut worst) = (0, Vec::new());
    for proof in proofs() {
        let scene = proof.scene.checked().unwrap();
        for &(shot, t) in &proof.looks {
            let shot = &scene.shots[shot];
            let (name, picture) = (&shot.name, scene.draw(shot.room, t, &shot.camera(t), TILE.0, TILE.1));
            let mut others = 0;
            for y in 0..TILE.1 {
                let start = ((i / 6 * TILE.1 + y) * ours.width + i % 6 * TILE.0) * 3;
                let row = &picture.data[y * TILE.0 * 3..][..TILE.0 * 3];
                others += row.chunks(3).zip(pattern[start..].chunks(3)).filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 1)).count();
                ours.data[start..][..row.len()].copy_from_slice(row);
            }
            let share = 100. * others as f64 / (TILE.0 * TILE.1) as f64;
            println!("{} {name} at {t} s: {share:.2} % of the points differ", proof.name);
            worst.push((share, proof.name == "film", format!("{} {name}", proof.name)));
            i += 1;
        }
    }
    save_picture("pattern-ours.png", &ours);
    // The pattern has no eyes, no hand at what somebody holds, and doesn't turn it with them.
    for (share, holds, name) in worst {
        assert!(share < if holds { 3. } else { 0.5 }, "{name}: {share:.2} %");
    }
}

fn stands(at: [f64; 2], turn: f64) -> Stance {
    Stance { room: 0, at, z: 0., turn, pose: Pose::Stands, look: None, front: None }
}

fn person(steps: Vec<Step>) -> Person {
    Person { name: "Ada".into(), height: 1.72, colour: [201, 112, 74], head: [214, 148, 119], steps }
}

fn placed(at: [f64; 2], turn: f64) -> Person {
    person(vec![Step { t: 0., takes: 0., by: vec![], to: Some(stands(at, turn)) }])
}

fn block(at: [f64; 2], z: f64, size: [f64; 3], colour: [u8; 3]) -> Thing {
    Thing { name: String::new(), shape: Shape::Box, size, colour, wall: None, steps: vec![(0., Rests::At { room: 0, at, z, turn: 0. })] }
}

fn close(a: f64, b: f64, by: f64) {
    assert!((a - b).abs() <= by, "{a} isn't {b}");
}

#[test]
fn a_camera_sees_things_where_they_are_by_hand() {
    // 35 mm: half the picture's height is 10.125 / 35 of the distance. 5 m away that's 1.4464 m, so 900 points show 2.8929 m: 311.11 a metre.
    let camera = Camera { pos: [0., -5., 1.6], aim: [0., 0., 1.6], lens: 35. };
    let mut target = block([1., 0.], 1.1, [0.1, 0.001, 0.1], [255, 0, 0]);
    let scene = whole(1, vec![], vec![target.clone()]);
    let picture = scene.draw(0, 0., &camera, 1600, 900);
    let red: Vec<_> = (0..1600 * 900).filter(|i| picture.data[i * 3] > 0 && picture.data[i * 3 + 1] == 0).collect();
    let middle = |f: fn(usize) -> usize| red.iter().map(|i| f(*i) as f64 + 0.5).sum::<f64>() / red.len() as f64;
    close(middle(|i| i % 1600), 800. + 311.11, 1.);
    // Its middle is at 1.15 m, 0.45 m below the camera.
    close(middle(|i| i / 1600), 450. + 0.45 * 311.11, 1.);
    close((red.len() as f64).sqrt(), 31.1, 1.);

    // Somebody who looks at us holds it in the right hand: on the left of the picture, 0.12 m, and 0.36 m nearer than they stand.
    target.steps = vec![(0., Rests::HeldBy(0))];
    let picture = whole(1, vec![placed([0., 0.], 0.)], vec![target]).draw(0, 0., &camera, 1600, 900);
    let red: Vec<_> = (0..1600 * 900).filter(|i| picture.data[i * 3] > 0 && picture.data[i * 3 + 1] == 0).collect();
    close(red.iter().map(|i| (i % 1600) as f64 + 0.5).sum::<f64>() / red.len() as f64, 800. - 0.12 * 311.11 * 5. / 4.64, 1.);

    // Travelling 4 m in 4 s: after one second an eased way is 5/32 done, an even one a quarter.
    let far = Camera { pos: [4., -5., 1.6], aim: [4., 0., 1.6], lens: 70. };
    let mut shot = Shot { name: String::new(), room: 0, from: 10., to: 16., camera: vec![(0., camera), (4., far)], even: false };
    close(shot.camera(11.).pos[0], 0.625, 1e-9);
    close(shot.camera(12.).aim[0], 2., 1e-9);
    // Halfway the picture shows the mean of both heights, 1 and 1/2: 35 / 0.75.
    close(shot.camera(12.).lens, 46.667, 1e-3);
    assert_eq!((shot.camera(9.), shot.camera(15.)), (camera, far));
    shot.even = true;
    close(shot.camera(11.).pos[0], 1., 1e-9);
}

#[test]
fn it_says_which_heads_and_things_are_seen_and_what_hides_them() {
    let camera = Camera { pos: [0., -5., 1.6], aim: [0., 0., 1.6], lens: 35. };
    let grey = [90, 90, 90];
    // Ada in the middle; one behind her; one half behind a cupboard, looking right; one outside the picture; one with a box before the face.
    let people = vec![placed([0., 0.], 0.), placed([0., 3.], 180.), placed([1.5, 0.], 90.), placed([4.5, -3.], 0.), placed([-1.5, 0.], 270.)];
    let mut held = block([0., 0.], 0., [0.06; 3], grey);
    held.steps = vec![(0., Rests::HeldBy(0))];
    let things = vec![
        block([1.75, -0.5], 0., [0.8, 0.1, 2.], grey),
        block([-1.35, -0.5], 1.2, [0.6, 0.1, 0.8], grey),
        // A ring 9 m away, one behind Ada, one outside, the one in Ada's hand, and a table that reaches behind the camera.
        block([-4., 4.], 1.6, [0.02; 3], grey),
        block([0., 1.], 1.2, [0.02; 3], grey),
        block([-8., 0.], 1., [0.02; 3], grey),
        held,
        block([0., -4.5], 0., [1., 3., 1.3], grey),
    ];
    let scene = whole(1, people, things);
    let all = scene.seen(0, 0., &camera, 1600, 900);
    let find = |what| all.iter().find(|s| s.what == what);
    let head = |i| find(What::Person(i)).unwrap();
    let thing = |i| find(What::Thing(i)).unwrap();
    assert_eq!((find(What::Person(3)), find(What::Thing(4))), (None, None));
    let [ada, behind, half, boxed] = [0, 1, 2, 4].map(head);
    // The head is 0.263 m high, its middle 1.635 m above the ground.
    close(ada.size[1], 0.263 * 311.11 / 900., 0.003);
    close(ada.at[0], 0.5, 0.001);
    close(ada.at[1], 0.5 - 0.035 * 311.11 / 900., 0.002);
    assert!(ada.seen > 0.97 && ada.hidden_by.is_none() && ada.turned.unwrap().abs() < 1., "{ada:?}");
    assert!(behind.seen == 0. && behind.hidden_by == Some(What::Person(0)) && behind.turned.unwrap().abs() > 179., "{behind:?}");
    assert!((0.2..0.8).contains(&half.seen) && half.hidden_by == Some(What::Thing(0)), "{half:?}");
    // They look right, and stand 1.5 m to the right of the camera and 5 m away: further from us than in profile.
    close(half.turned.unwrap(), 90. + (1.5_f64 / 5.).atan().to_degrees(), 0.1);
    assert!(boxed.seen == 0. && boxed.hidden_by == Some(What::Thing(1)) && boxed.turned.unwrap() < 0., "{boxed:?}");

    // 9 m away a metre is 172.84 points. The ring shows its front of 2 cm and, 4 m to the side, 4/9 of its right side: 5 points.
    let [ring, lost, in_hand, table] = [2, 3, 5, 6].map(thing);
    close(ring.at[0], 0.5 - 4. * 172.84 / 1600., 0.001);
    close(ring.size[0], 0.02 * 13. / 9. * 172.84 / 1600., 0.0001);
    assert!(ring.seen > 0.95 && ring.hidden_by.is_none() && ring.turned.is_none(), "{ring:?}");
    assert!(lost.seen == 0. && lost.hidden_by == Some(What::Person(0)), "{lost:?}");
    assert!(in_hand.seen > 0.5, "{in_hand:?}");
    assert!(table.size[0] > 1. && (0. ..1.).contains(&table.at[1]) && table.seen > 0.9, "{table:?}");
    // The counter fills more than a third of this picture and reaches behind its camera.
    let night = proofs().swap_remove(0).scene.checked().unwrap();
    let radio = night.shots.iter().find(|shot| shot.name == "The_radio").unwrap();
    let counter = night.things.iter().position(|thing| thing.name == "counter").unwrap();
    let counter = *night.seen(0, 6.4, &radio.camera(6.4), 1344, 768).iter().find(|s| s.what == What::Thing(counter)).unwrap();
    assert!(counter.seen > 0.5 && counter.size[0] > 1., "{counter:?}");
    // The same in a small picture.
    let small = scene.seen(0, 0., &camera, 160, 90);
    assert_eq!(small.len(), all.len());
    for (a, b) in small.iter().zip(&all) {
        assert_eq!((a.what, a.hidden_by), (b.what, b.hidden_by));
        close(a.seen, b.seen, 1e-6);
    }
}

#[test]
fn a_scene_that_is_not_whole_is_refused_with_a_sentence() {
    type Spoil = fn(&mut Scene);
    let spoiled: [(&str, Spoil); 19] = [
        ("The Scene has no room.", |s| s.rooms.clear()),
        ("Room 1 is 3 by 0 m and 5 m high.", |s| s.rooms[1].depth = 0.),
        ("Irena is in room 2 at second 69, but there are only 2, counted from 0.", |s| s.people[0].steps.iter_mut().filter_map(|step| step.to.as_mut()).filter(|to| to.room == 1).for_each(|to| to.room = 2)),
        ("Room 0 is 0.0001 by 4.5 m and 2.7 m high.", |s| s.rooms[0].width = 1e-4),
        ("table has the number -20000, and 10000 is the most.", |s| s.things[0].steps[0].1 = Rests::At { room: 0, at: [-2e4, 0.], z: 0., turn: 0. }),
        ("Irena looks at thing 9 at second 0, but there are only 7, counted from 0.", |s| s.people[0].steps[0].to.as_mut().unwrap().look = Some(Look::Thing(9))),
        ("Irena is 0 m tall.", |s| s.people[0].height = 0.),
        ("Irena has a number that isn't one.", |s| s.people[0].steps[1].takes = f64::NAN),
        ("Irena has a number that isn't one.", |s| s.people[0].steps[1].by = vec![[f64::INFINITY, 0.]]),
        ("Irena has second 0 behind second 20.", |s| s.people[0].steps.swap(0, 1)),
        ("Irena takes -1 seconds for a step at second 20.", |s| s.people[0].steps[1].takes = -1.),
        ("ring is held by person 5 at second 0, but there are only 2, counted from 0.", |s| s.things.iter_mut().find(|o| o.name == "ring").unwrap().steps[0].1 = Rests::HeldBy(5)),
        ("table has the size [1.4, 0.0, 0.75].", |s| s.things[0].size[1] = 0.),
        ("Fight has no camera.", |s| s.shots[0].camera.clear()),
        ("Fight is in room 7 at second 0, but there are only 2, counted from 0.", |s| s.shots[0].room = 7),
        ("Fight begins at second 0 and ends at second 0.", |s| s.shots[0].to = 0.),
        ("Fight is 121 seconds long, and 120 is the most.", |s| s.shots[0].to = 121.),
        ("Fight has a lens of 0 mm.", |s| s.shots[0].camera[0].1.lens = 0.),
        ("Fight has a camera that looks at where it stands.", |s| s.shots[0].camera[0].1.aim = s.shots[0].camera[0].1.pos),
    ];
    for (sentence, spoil) in spoiled {
        let mut scene = film();
        spoil(&mut scene);
        assert_eq!(scene.checked().unwrap_err(), sentence);
    }
}

/// Where somebody's head is on the floor, seen from high above.
fn spots(scene: &Checked, room: usize, t: f64) -> Vec<(usize, [f64; 2])> {
    let camera = Camera { pos: [0., 0., 200.], aim: [0.; 3], lens: 10.125 * 200. / 5. };
    let person = |s: &Seen| match s.what {
        What::Person(i) => Some((i, [(s.at[0] - 0.5) * 10., (0.5 - s.at[1]) * 10.])),
        _ => None,
    };
    scene.seen(room, t, &camera, 1000, 1000).iter().filter_map(person).collect()
}

#[test]
fn people_come_by_the_door_walk_round_the_table_and_go() {
    let step = |t, takes, by: &[[f64; 2]], to| Step { t, takes, by: by.to_vec(), to };
    let steps = vec![
        step(2., 4., &[[-4., 0.], [0., 0.]], Some(stands([0., 4.], 0.))),
        step(8., 0., &[], Some(Stance { room: 1, ..stands([1., 1.], 0.) })),
        step(9., 0., &[], None),
    ];
    let scene = whole(2, vec![person(steps)], vec![]);
    let at = |t| spots(&scene, 0, t).first().map(|s| s.1);
    assert_eq!(at(1.9), None);
    let near = |t, [x, y]: [f64; 2]| {
        let [a, b] = at(t).unwrap();
        close(a, x, 0.1);
        close(b, y, 0.1);
    };
    near(2.001, [-4., 0.]);
    // Halfway of 8 m is the corner; a quarter of the time is 5/32 of the way.
    near(3., [-2.75, 0.]);
    near(4., [0., 0.]);
    near(5., [0., 2.75]);
    near(7., [0., 4.]);
    assert_eq!((at(8.), spots(&scene, 1, 8.5).len(), spots(&scene, 1, 9.).len()), (None, 1, 0));
}

#[test]
fn who_turns_back_halfway_goes_back_from_there() {
    let step = |t, takes, to| Step { t, takes, by: vec![], to: Some(stands(to, 0.)) };
    let steps = vec![step(0., 0., [-4., 0.]), step(0., 10., [4., 0.]), step(5., 5., [-4., 0.])];
    let scene = whole(1, vec![person(steps)], vec![]);
    let x = |t| spots(&scene, 0, t)[0].1[0];
    close(x(4.999), 0., 0.08);
    close(x(5.), 0., 0.08);
    // A fifth of the time is 0.104 of the 4 m.
    close(x(6.), -0.416, 0.08);
    close(x(10.), -4., 0.08);
}

/// One looks at another who walks past, and turns along with them. What they hold goes along: a ladder at the side, a box over the table.
#[test]
fn a_gaze_follows_and_nothing_held_sinks() {
    let looks = |t, takes, turn, look| Step { t, takes, by: vec![], to: Some(Stance { look, ..stands([0., 0.], turn) }) };
    let walker = person(vec![Step { t: 0., takes: 0., by: vec![], to: Some(stands([3., -3.], 0.)) }, Step { t: 2., takes: 4., by: vec![], to: Some(stands([3., 3.], 0.)) }]);
    let held = |by, size| Thing { steps: vec![(0., Rests::HeldBy(by))], ..block([0.; 2], 0., size, [90; 3]) };
    let watcher = person(vec![looks(0., 0., 180., None), looks(1., 1., 0., Some(Look::Person(1)))]);
    let scene = whole(1, vec![watcher, walker], vec![block([-0.12, -0.36], 0., [0.8, 0.5, 1.1], [90; 3]), held(0, [0.1, 0.1, 0.2]), held(1, [0.5, 0.4, 2.])]);
    let turn = |t| scene.places(0, t).people[0].unwrap().turn.rem_euclid(360.);
    // To the walker at the front on the right, halfway there the short way from behind; then past, and behind on the right.
    close(turn(0.5), 180., 1e-9);
    close(turn(1.5), 112.5, 1e-6);
    close(turn(2.), 45., 1e-6);
    close(turn(4.), 90., 1e-6);
    close(turn(7.), 135., 1e-6);
    let things = |t| scene.places(0, t).things;
    // Looking away, the box is over the floor in the hand; once over the table it lies just above its top.
    close(things(0.5)[1].unwrap().0[2], 1.02 - 0.1, 1e-9);
    let ladder = things(0.)[2].unwrap().0;
    close(ladder[0], 3. - 0.4, 1e-9);
    close(ladder[1], -3. - 0.16, 1e-9);
    close(ladder[2], 1.02 - 0.95, 1e-9);
    assert_eq!(scene.places(0, 0.).things[0], Some(([-0.12, -0.36, 0.], 0.)));
}

/// What's lifted from a high table stays above it.
#[test]
fn what_is_lifted_stays_above_its_table() {
    let box_held = Thing { steps: vec![(0., Rests::HeldBy(0))], ..block([0.; 2], 0., [0.3, 0.2, 0.3], [90; 3]) };
    let scene = whole(1, vec![placed([0., 0.], 0.)], vec![block([-0.1, -0.5], 0., [0.8, 0.5, 1.1], [90; 3]), box_held]);
    close(scene.places(0, 0.).things[1].unwrap().0[2], 1.14, 1e-9);
}

#[test]
fn from_one_seat_to_another_they_walk_on_the_floor() {
    let camera = Camera { pos: [0., -5., 1.6], aim: [0., 0., 1.6], lens: 35. };
    let rests = |x, z, pose| Some(Stance { z, pose, ..stands([x, 0.], 0.) });
    let step = |t, takes, to| Step { t, takes, by: vec![], to };
    let steps = vec![step(0., 0., rests(-2., 0.45, Pose::Sits)), step(1., 4., rests(2., 0.45, Pose::Sits)), step(6., 4., rests(-2., 0.5, Pose::Lies))];
    let scene = whole(1, vec![person(steps)], vec![]);
    let head = |t| scene.seen(0, t, &camera, 1600, 900)[0];
    // Halfway they're in the middle, but for the nose, and as high as somebody who stands there: 1.635 m.
    for t in [3., 8.] {
        close(head(t).at[0], 0.5, 0.012);
        close(head(t).at[1], 0.5 - 0.035 * 311.11 / 900., 0.001);
    }
    assert!(head(5.5).turned.is_some() && head(10.).turned.is_none());
}

#[test]
fn a_film_of_two_minutes_runs_on_over_every_cut() {
    let mut scene = film();
    assert_eq!((scene.shots.len(), scene.shots.last().unwrap().to), (9, 120.));
    // Matteo's chair is there from the shot on in which he sits down; it isn't part of what goes on.
    scene.things.retain(|thing| !thing.name.is_empty());
    let scene = scene.checked().unwrap();
    for cut in scene.shots.windows(2).filter(|pair| pair[1].room == 0) {
        assert_eq!(cut[0].to, cut[1].from);
        let picture = |t| scene.draw(0, t, &cut[1].camera(t), 672, 384);
        assert!(picture(cut[1].from - 0.002) == picture(cut[1].from), "the room jumps at the cut to {}", cut[1].name);
    }
    let in_room = |room, t| spots(&scene, room, t).iter().map(|s| s.0).collect::<Vec<_>>();
    // Irena leaves with her bag and comes out on the stairs with it, while Matteo stays; the ring lies on the table until he takes it.
    assert_eq!((in_room(0, 64.), in_room(1, 64.)), (vec![0, 1], vec![]));
    assert_eq!((in_room(0, 72.), in_room(1, 72.), in_room(1, 119.)), (vec![1], vec![0], vec![0]));
    let seen = |room, t, camera: &Camera, name: &str| {
        let i = scene.things.iter().position(|thing| thing.name == name).unwrap();
        scene.seen(room, t, camera, 1344, 768).into_iter().find(|s| s.what == What::Thing(i))
    };
    let stairs = Camera { pos: [1.2, -2.8, 1.5], aim: [0., 0., 1.], lens: 20. };
    assert!(seen(1, 72., &stairs, "bag").unwrap().seen > 0.2);
    let table = scene.shots.iter().find(|shot| shot.name == "The_ring").unwrap().camera(42.);
    assert!(seen(0, 64., &table, "bag").is_some() && seen(0, 72., &table, "bag").is_none());
    let ring = |t| seen(0, t, &table, "ring").unwrap();
    assert!(ring(56.) == ring(81.) && ring(81.) == ring(100.) && ring(100.).seen > 0.5);
    assert!(ring(110.) == ring(119.) && ring(110.).at != ring(100.).at);
}

#[test]
fn a_clip_comes_back_through_a_pipe() {
    let frames = |seconds| Shot { name: String::new(), room: 0, from: 3., to: 3. + seconds, camera: vec![], even: false }.frames();
    assert_eq!([0.1, 5., 124. / 24., 15.].map(frames), [5, 124, 124, 362]);

    let mut scene = film();
    scene.shots[4].to = 61.;
    let scene = scene.checked().unwrap();
    let (shot, clip) = (&scene.shots[4], scene.clip(4, 672, 384, Command::new("ffmpeg")).unwrap());
    let file = tempfile::Builder::new().suffix(".mp4").tempfile().unwrap();
    std::fs::write(file.path(), clip).unwrap();
    let film = Mp4Reader::read_video_frames_rgb8(file.path(), 0, None).unwrap();
    assert_eq!((film.width, film.height, film.frame_count), (672, 384, 107));
    let drawn = scene.draw(0, shot.from + 60. / 24., &shot.camera(shot.from + 60. / 24.), 672, 384).data;
    let read = &film.data[60 * drawn.len()..][..drawn.len()];
    let off = drawn.iter().zip(read).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / drawn.len() as f64;
    assert!(off < 2., "{off}");

    let failed = scene.clip(4, 671, 384, Command::new("ffmpeg")).unwrap_err().to_string();
    assert!(failed.contains("not divisible by 2"), "{failed}");
}

/// Full size, to be looked at and timed: `cargo test --release -p scene -- --ignored --nocapture`.
#[test]
#[ignore = "for the eye and the clock"]
fn full_size() {
    const SIZE: (usize, usize) = (1344, 768);
    let mut times = Vec::new();
    for Proof { name, scene, looks } in proofs() {
        let scene = scene.checked().unwrap();
        for (shot, t) in looks {
            let (shot, camera) = (&scene.shots[shot], scene.shots[shot].camera(t));
            let start = Instant::now();
            let picture = (0..10).map(|_| scene.draw(shot.room, t, &camera, SIZE.0, SIZE.1)).last().unwrap();
            times.push(start.elapsed().as_secs_f64() * 100.);
            save_picture(&format!("{name}-{}-{t}.png", shot.name), &picture);
            println!("{name} {} {t}: {:.1} ms", shot.name, times.last().unwrap());
            let start = Instant::now();
            let seen = scene.seen(shot.room, t, &camera, SIZE.0, SIZE.1);
            println!("{} seen in {:.1} ms", seen.len(), start.elapsed().as_secs_f64() * 1000.);
            for s in seen {
                let what = match s.what {
                    What::Person(i) => &scene.people[i].name,
                    What::Thing(i) => &scene.things[i].name,
                    What::Room => unreachable!(),
                };
                println!("  {what}: {s:.2?}");
            }
        }
        for room in 0..scene.rooms.len() {
            save_picture(&format!("{name}-plan-{room}.png"), &scene.plan(room, scene.shots.iter().rfind(|shot| shot.room == room).unwrap().from + 0.1, SIZE.0, SIZE.1));
        }
        for (i, shot) in scene.shots.iter().enumerate().filter(|_| name == "film" || name == "night") {
            let start = Instant::now();
            save(&format!("{name}-{}.mp4", shot.name), &scene.clip(i, SIZE.0, SIZE.1, Command::new("ffmpeg")).unwrap());
            println!("{name} {}: {} frames in {:.1} s", shot.name, shot.frames(), start.elapsed().as_secs_f64());
        }
    }
    times.sort_by(f64::total_cmp);
    println!("a frame of {SIZE:?}: {:.1} to {:.1} ms, {:.1} in the middle", times[0], times[times.len() - 1], times[times.len() / 2]);
}
