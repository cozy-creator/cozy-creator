use std::path::Path;
use std::process::Command;
use std::time::Instant;

use scene::{Camera, Hider, Person, Pose, Rests, Room, Scene, Shape, Shot, Side, Stance, Step, Thing};
use serde_json::Value;
use strassen_media::image::try_decode_png;
use strassen_media::{Mp4Reader, RgbImage, encode_png_rgb};

const TILE: (usize, usize) = (336, 192);
const ROOM: Room = Room { width: 10., depth: 12., height: 3. };

struct Proof {
    name: String,
    scene: Scene,
    shots: Vec<(String, Shot)>,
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
        room: index(&h["place"]),
        from: n(&h["from"]),
        to: n(&h["to"]),
        even: h["even"] == true,
        camera: list(&h["keys"]).iter().map(|k| (n(&k["t"]), Camera { pos: three(&k["pos"]), aim: three(&k["aim"]), lens: n(&k["lens"]) })).collect(),
    };
    let all: Value = serde_json::from_str(include_str!("pattern.json")).unwrap();
    (list(&all).iter())
        .map(|s| {
            let shots: Vec<_> = list(&s["shots"]).iter().map(|h| (text(&h["name"]), shot(h))).collect();
            Proof {
                name: text(&s["name"]),
                scene: Scene {
                    rooms: list(&s["rooms"]).iter().map(three).map(|[width, depth, height]| Room { width, depth, height }).collect(),
                    people: list(&s["people"]).iter().map(person).collect(),
                    things: list(&s["things"]).iter().map(thing).collect(),
                },
                looks: list(&s["looks"]).iter().map(|l| (shots.iter().position(|(name, _)| l[0] == name.as_str()).unwrap(), n(&l[1]))).collect(),
                shots,
            }
        })
        .collect()
}

fn film() -> Proof {
    proofs().pop().unwrap()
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
        for &(shot, t) in &proof.looks {
            let (name, shot) = &proof.shots[shot];
            let picture = proof.scene.draw(shot.room, t, &shot.camera(t), TILE.0, TILE.1);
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
    Stance { room: 0, at, z: 0., turn, pose: Pose::Stands }
}

fn person(steps: Vec<Step>) -> Person {
    Person { name: "Ada".into(), height: 1.72, colour: [201, 112, 74], steps }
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
    let scene = Scene { rooms: vec![ROOM], people: vec![], things: vec![block([1., 0.], 1.1, [0.1, 0.001, 0.1], [255, 0, 0])] };
    let picture = scene.draw(0, 0., &camera, 1600, 900);
    let red: Vec<_> = (0..1600 * 900).filter(|i| picture.data[i * 3] > 0 && picture.data[i * 3 + 1] == 0).collect();
    let middle = |f: fn(usize) -> usize| red.iter().map(|i| f(*i) as f64 + 0.5).sum::<f64>() / red.len() as f64;
    close(middle(|i| i % 1600), 800. + 311.11, 1.);
    // Its middle is at 1.15 m, 0.45 m below the camera.
    close(middle(|i| i / 1600), 450. + 0.45 * 311.11, 1.);
    close((red.len() as f64).sqrt(), 31.1, 1.);

    // Somebody who looks at us holds it in the right hand: on the left of the picture, 0.12 m, and 0.36 m nearer than they stand.
    let mut held = scene;
    held.people.push(placed([0., 0.], 0.));
    held.things[0].steps = vec![(0., Rests::HeldBy(0))];
    let picture = held.draw(0, 0., &camera, 1600, 900);
    let red: Vec<_> = (0..1600 * 900).filter(|i| picture.data[i * 3] > 0 && picture.data[i * 3 + 1] == 0).collect();
    close(red.iter().map(|i| (i % 1600) as f64 + 0.5).sum::<f64>() / red.len() as f64, 800. - 0.12 * 311.11 * 5. / 4.64, 1.);

    // Travelling 4 m in 4 s: after one second an eased way is 5/32 done, an even one a quarter.
    let far = Camera { pos: [4., -5., 1.6], aim: [4., 0., 1.6], lens: 70. };
    let mut shot = Shot { room: 0, from: 10., to: 16., camera: vec![(0., camera), (4., far)], even: false };
    close(shot.camera(11.).pos[0], 0.625, 1e-9);
    close(shot.camera(12.).aim[0], 2., 1e-9);
    // Halfway the picture shows the mean of both heights, 1 and 1/2: 35 / 0.75.
    close(shot.camera(12.).lens, 46.667, 1e-3);
    assert_eq!((shot.camera(9.), shot.camera(15.)), (camera, far));
    shot.even = true;
    close(shot.camera(11.).pos[0], 1., 1e-9);
}

#[test]
fn it_says_whose_head_is_seen_and_hidden_by_whom() {
    let camera = Camera { pos: [0., -5., 1.6], aim: [0., 0., 1.6], lens: 35. };
    let scene = Scene {
        rooms: vec![ROOM],
        // Ada in the middle; one behind her; one half behind a cupboard, looking right; one outside the picture; one with a box over the head.
        people: vec![placed([0., 0.], 0.), placed([0., 3.], 180.), placed([1.5, 0.], 90.), placed([4.5, -3.], 0.), placed([-1.5, 0.], 270.)],
        things: vec![block([1.75, -0.5], 0., [0.8, 0.1, 2.], [90, 90, 90]), block([-1.35, -0.5], 1.2, [0.6, 0.1, 0.8], [90, 90, 90])],
    };
    let heads = scene.heads(0, 0., &camera, 1600, 900);
    assert_eq!(heads.iter().map(|h| h.person).collect::<Vec<_>>(), [0, 1, 2, 4]);
    let [ada, behind, half, boxed] = heads[..] else { unreachable!() };
    // The head is 0.263 m high, its middle 1.635 m above the ground.
    close(ada.tall, 0.263 * 311.11 / 900., 0.003);
    close(ada.at[0], 0.5, 0.001);
    close(ada.at[1], 0.5 - 0.035 * 311.11 / 900., 0.001);
    assert!(ada.seen > 0.97 && ada.hidden_by.is_none() && ada.turned.unwrap().abs() < 1., "{ada:?}");
    assert!(behind.seen == 0. && behind.hidden_by == Some(Hider::Person(0)) && behind.turned.unwrap().abs() > 179., "{behind:?}");
    assert!((0.2..0.8).contains(&half.seen) && half.hidden_by == Some(Hider::Thing(0)), "{half:?}");
    // They look right, with the head 1.52 m to the right of the camera and 5 m away: further from us than in profile.
    close(half.turned.unwrap(), 90. + (1.52_f64 / 5.).atan().to_degrees(), 0.1);
    assert!(boxed.seen == 0. && boxed.hidden_by == Some(Hider::Thing(1)) && boxed.turned.unwrap() < 0., "{boxed:?}");
}

/// Where somebody's head is on the floor, seen from high above.
fn spots(scene: &Scene, room: usize, t: f64) -> Vec<(usize, [f64; 2])> {
    let camera = Camera { pos: [0., 0., 200.], aim: [0.; 3], lens: 10.125 * 200. / 5. };
    (scene.heads(room, t, &camera, 1000, 1000).iter()).map(|h| (h.person, [(h.at[0] - 0.5) * 10., (0.5 - h.at[1]) * 10.])).collect()
}

#[test]
fn people_come_by_the_door_walk_round_the_table_and_go() {
    let step = |t, takes, by: &[[f64; 2]], to| Step { t, takes, by: by.to_vec(), to };
    let scene = Scene {
        rooms: vec![ROOM; 2],
        people: vec![person(vec![
            step(2., 4., &[[-4., 0.], [0., 0.]], Some(stands([0., 4.], 0.))),
            step(8., 0., &[], Some(Stance { room: 1, ..stands([1., 1.], 0.) })),
            step(9., 0., &[], None),
        ])],
        things: vec![],
    };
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
    let scene = Scene { rooms: vec![ROOM], people: vec![person(steps)], things: vec![] };
    let x = |t| spots(&scene, 0, t)[0].1[0];
    close(x(4.999), 0., 0.05);
    close(x(5.), 0., 0.05);
    // A fifth of the time is 0.104 of the 4 m.
    close(x(6.), -0.416, 0.05);
    close(x(10.), -4., 0.05);
}

#[test]
fn from_one_seat_to_another_they_walk_on_the_floor() {
    let camera = Camera { pos: [0., -5., 1.6], aim: [0., 0., 1.6], lens: 35. };
    let rests = |x, z, pose| Some(Stance { z, pose, ..stands([x, 0.], 0.) });
    let step = |t, takes, to| Step { t, takes, by: vec![], to };
    let steps = vec![step(0., 0., rests(-2., 0.45, Pose::Sits)), step(1., 4., rests(2., 0.45, Pose::Sits)), step(6., 4., rests(-2., 0.5, Pose::Lies))];
    let scene = Scene { rooms: vec![ROOM], people: vec![person(steps)], things: vec![] };
    let head = |t| scene.heads(0, t, &camera, 1600, 900)[0];
    // Halfway they're in the middle and as high as somebody who stands there: 1.635 m.
    for t in [3., 8.] {
        close(head(t).at[0], 0.5, 0.01);
        close(head(t).at[1], 0.5 - 0.035 * 311.11 / 900., 0.001);
    }
    assert!(head(5.5).turned.is_some() && head(10.).turned.is_none());
}

#[test]
fn a_film_of_two_minutes_runs_on_over_every_cut() {
    let Proof { mut scene, shots, .. } = film();
    assert_eq!((shots.len(), shots.last().unwrap().1.to), (9, 120.));
    // Matteo's chair is there from the shot on in which he sits down; it isn't part of what goes on.
    scene.things.retain(|thing| !thing.name.is_empty());
    let count = |t: f64, room: usize, camera: &Camera, name: &str| {
        let mut scene = scene.clone();
        scene.things.iter_mut().find(|thing| thing.name == name).unwrap().colour = [255, 0, 0];
        let picture = scene.draw(room, t, camera, 1344, 768);
        picture.data.chunks(3).filter(|p| p[0] > 0 && p[1] == 0 && p[2] == 0).count()
    };
    for cut in shots.windows(2).filter(|pair| pair[1].1.room == 0) {
        let (name, shot) = &cut[1];
        assert_eq!(cut[0].1.to, shot.from);
        let picture = |t| scene.draw(0, t, &shot.camera(t), 672, 384);
        assert!(picture(shot.from - 0.002) == picture(shot.from), "the room jumps at the cut to {name}");
    }
    let shot = |name: &str| &shots.iter().find(|s| s.0 == name).unwrap().1;
    let in_room = |room, t| spots(&scene, room, t).iter().map(|s| s.0).collect::<Vec<_>>();
    // Irena leaves with her bag and comes out on the stairs with it, while Matteo stays; the ring lies on the table until he takes it.
    assert_eq!((in_room(0, 64.), in_room(1, 64.)), (vec![0, 1], vec![]));
    assert_eq!((in_room(0, 72.), in_room(1, 72.), in_room(1, 119.)), (vec![1], vec![0], vec![0]));
    let stairs = Camera { pos: [1.2, -2.8, 1.5], aim: [0., 0., 1.], lens: 20. };
    assert!(count(72., 1, &stairs, "bag") > 100);
    let table = shot("The_ring").camera(42.);
    assert!(count(64., 0, &table, "bag") > 100 && count(72., 0, &table, "bag") == 0);
    let ring = |t| count(t, 0, &table, "ring");
    assert!(ring(56.) > 0 && ring(56.) == ring(81.) && ring(81.) == ring(100.));
    assert!(ring(110.) > 0 && ring(110.) != ring(100.) && ring(110.) == ring(119.));
}

#[test]
fn a_clip_comes_back_through_a_pipe() {
    let frames = |seconds| Shot { room: 0, from: 3., to: 3. + seconds, camera: vec![], even: false }.frames();
    assert_eq!([0.1, 5., 124. / 24., 15.].map(frames), [5, 124, 124, 362]);

    let Proof { scene, shots, .. } = film();
    let shot = Shot { to: 61., ..shots[4].1.clone() };
    let clip = scene.clip(&shot, 672, 384, Command::new("ffmpeg")).unwrap();
    let file = tempfile::Builder::new().suffix(".mp4").tempfile().unwrap();
    std::fs::write(file.path(), clip).unwrap();
    let film = Mp4Reader::read_video_frames_rgb8(file.path(), 0, None).unwrap();
    assert_eq!((film.width, film.height, film.frame_count), (672, 384, 107));
    let drawn = scene.draw(0, shot.from + 60. / 24., &shot.camera(shot.from + 60. / 24.), 672, 384).data;
    let read = &film.data[60 * drawn.len()..][..drawn.len()];
    let off = drawn.iter().zip(read).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / drawn.len() as f64;
    assert!(off < 2., "{off}");

    let failed = scene.clip(&shot, 671, 384, Command::new("ffmpeg")).unwrap_err().to_string();
    assert!(failed.contains("not divisible by 2"), "{failed}");
}

/// Full size, to be looked at and timed: `cargo test --release -p scene -- --ignored --nocapture`.
#[test]
#[ignore = "for the eye and the clock"]
fn full_size() {
    const SIZE: (usize, usize) = (1344, 768);
    let mut times = Vec::new();
    for Proof { name, scene, shots, looks } in proofs() {
        for (shot, t) in looks {
            let (shot_name, shot) = &shots[shot];
            let start = Instant::now();
            let picture = (0..10).map(|_| scene.draw(shot.room, t, &shot.camera(t), SIZE.0, SIZE.1)).last().unwrap();
            times.push(start.elapsed().as_secs_f64() * 100.);
            save_picture(&format!("{name}-{shot_name}-{t}.png"), &picture);
            println!("{name} {shot_name} {t}: {:.1} ms, {:?}", times.last().unwrap(), scene.heads(shot.room, t, &shot.camera(t), SIZE.0, SIZE.1));
        }
        for room in 0..scene.rooms.len() {
            save_picture(&format!("{name}-plan-{room}.png"), &scene.plan(room, shots.iter().rfind(|s| s.1.room == room).unwrap().1.from + 0.1, SIZE.0, SIZE.1));
        }
        for (shot_name, shot) in shots.iter().filter(|_| name == "film" || name == "night") {
            let start = Instant::now();
            save(&format!("{name}-{shot_name}.mp4"), &scene.clip(shot, SIZE.0, SIZE.1, Command::new("ffmpeg")).unwrap());
            println!("{name} {shot_name}: {} frames in {:.1} s", shot.frames(), start.elapsed().as_secs_f64());
        }
    }
    times.sort_by(f64::total_cmp);
    println!("a frame of {SIZE:?}: {:.1} to {:.1} ms, {:.1} in the middle", times[0], times[times.len() - 1], times[times.len() / 2]);
}
