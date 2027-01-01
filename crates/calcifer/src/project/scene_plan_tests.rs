use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Value, json};

use super::read;
use crate::project::{apply, assets, plain_tests::{self, deep}};

/// Two people at a kiosk: one brings an umbrella, lays it on the counter and leaves.
pub(in crate::project) fn kiosk() -> Value {
    json!({
        "seconds": 14,
        "places": {"Kiosk": {"nth": 1.0, "kind": "small_room", "light": "grey morning"}},
        "people": {
            "Orla": {"colour": "#c8b090", "start": {"nth": 2.0, "place": "Kiosk", "where": "behind", "of": "counter", "pose": "stands", "facing": "us"}},
            "Bastian": {},
        },
        "things": {
            "counter": {"kind": "counter", "start": {"nth": 1.0, "place": "Kiosk", "where": "in the middle"}},
            "umbrella": {"kind": "umbrella", "start": {"nth": 3.0, "place": "Kiosk", "where": "held by", "of": "Bastian"}},
        },
        "shots": {
            "He comes": {"nth": 1.0, "place": "Kiosk", "seconds": 10, "view": {"shows": ["Orla", "Bastian"], "size": "wide"}, "does": [
                {"do": "go", "who": "Bastian", "to": {"nth": 0.0, "where": "in front of", "of": "counter", "facing": "Orla"}, "story": "Bastian comes in"},
                {"do": "lay", "who": "Bastian", "thing": "umbrella", "to": {"nth": 0.0, "where": "on", "of": "counter"}, "story": "He lays the umbrella down"},
            ]},
            "He goes": {"nth": 2.0, "place": "Kiosk", "seconds": 6, "goes_on": true, "view": {"shows": ["umbrella"], "size": "close"}, "does": [
                {"do": "leave", "who": "Bastian", "story": "Bastian leaves"},
                {"do": "camera", "view": {"shows": ["Orla"], "size": "medium", "from": "face"}},
            ]},
        },
    })
}

#[test]
fn what_is_wrong_with_a_scene_is_said_in_a_sentence() {
    let plan = read(&kiosk()).unwrap();
    assert_eq!(plan.in_order().iter().map(|shot| shot.0.as_str()).collect::<Vec<_>>(), ["He comes", "He goes"]);
    assert_eq!(serde_json::to_value(&plan).unwrap(), kiosk(), "read and written it's the same");

    let spoiled: [(&str, Value, &str, &str); 8] = [
        ("/things/counter/start/place", json!("Bakery"), "things.counter.start.place", "There's no place called Bakery."),
        ("/things/counter/kind", json!("altar"), "things.counter.kind", "There's no kind of thing called altar."),
        ("/people/Orla/colour", json!("cream"), "people.Orla.colour", "A colour is written as #rrggbb, not cream."),
        ("/shots/He goes/view/shows", json!([]), "shots.He goes.view.shows", "Say whom or what the picture shows."),
        ("/shots/He goes/place", json!("Bakery"), "shots.He goes.place", "There's no place called Bakery."),
        ("/shots/He comes/seconds", json!(16), "shots.He comes.seconds", "A shot lasts 1 to 15 seconds, not 16."),
        ("/people/Umbrella", json!({}), "things.umbrella", "There's a person called umbrella already. Each needs a name of its own."),
        ("/seconds", json!(0), "seconds", "A film lasts 1 to 600 seconds, not 0."),
    ];
    for (at, to, path, why) in spoiled {
        let mut scene = kiosk();
        let (held, key) = at.rsplit_once('/').unwrap();
        scene.pointer_mut(held).unwrap()[key.parse::<usize>().map_or_else(|_| key.to_owned(), |n| n.to_string()).as_str()] = to;
        assert_eq!(read(&scene).unwrap_err(), [(path.to_owned(), why.to_owned())], "{at}");
    }
    let mut unknown = kiosk();
    unknown["shots"]["He goes"]["speed"] = json!(2);
    assert!(read(&unknown).unwrap_err()[0].1.starts_with("This is no Scene: unknown field `speed`"));
}

/// As a file writes one: made, read back, one person changed beside another's change, refused with where the fault is, and taken back by Undo.
#[test]
fn a_scene_is_a_box_like_any_other() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let write = async |node: Value| apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"nodes": {"Morning": node}}).to_string()))).await.unwrap_or_else(|why| panic!("{:?}", why.0)).0;
        let held = || project.folder.written().unwrap().get("Morning").and_then(|held| held.get("scene").cloned());

        let made = write(json!({"kind": "scene", "scene": kiosk()})).await;
        assert!(made.errors.is_empty() && made.conflicts.is_empty(), "{made:?}");
        assert_eq!(held(), Some(kiosk()));
        let doc = crate::project::format::Doc::load(&project.folder).unwrap();
        assert!(doc.warnings.is_empty(), "it isn't said to be empty: {:?}", doc.warnings.iter().map(|warning| &warning.message).collect::<Vec<_>>());
        let read = project.folder.node_snapshot().unwrap();
        let view = crate::project::nodes::view(read.written.get("Morning").unwrap(), &read.lock, &project.folder);
        assert_eq!((view.kind.as_str(), view.scene.as_ref(), view.fields.is_empty()), ("scene", Some(&kiosk()), true));
        drop(read);

        let mut moved = kiosk();
        moved["people"]["Orla"]["start"]["pose"] = json!("sits");
        let blind = write(json!({"scene": moved})).await;
        assert_eq!(blind.errors.iter().map(|said| said.message.as_str()).collect::<Vec<_>>(), ["no rev; run `cozy get Morning` first"]);
        assert_eq!(held(), Some(kiosk()));
        let rev = || api::calcifer::node::rev_of(&project.folder.node_snapshot().unwrap().heads);
        let changed = write(json!({"scene": moved, "rev": rev()})).await;
        assert!(changed.errors.is_empty() && changed.conflicts.is_empty(), "{changed:?}");
        assert_eq!(held(), Some(moved.clone()));

        let mut wrong = moved.clone();
        wrong["people"]["Orla"]["start"]["place"] = json!("Bakery");
        let refused = write(json!({"scene": wrong, "rev": rev()})).await;
        assert_eq!(refused.errors.iter().map(|said| (said.path.as_str(), said.message.as_str())).collect::<Vec<_>>(), [("Morning.scene.people.Orla.start.place", "There's no place called Bakery.")]);
        assert_eq!(held(), Some(moved));
        let elsewhere = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(json!({"nodes": {"Note": {"kind": "text", "text": "a", "scene": kiosk()}}}).to_string()))).await.unwrap_or_else(|why| panic!("{:?}", why.0)).0;
        assert_eq!(elsewhere.errors[0].path, "Note.scene");

        // By the page's way too, which goes past `apply`.
        let patch = async |fields: Value, tool: Option<&str>| {
            let body = Bytes::from(json!({"fields": fields, "tool": tool}).to_string());
            assets::patch(State(api.clone()), Path((project.id.clone(), "Morning".to_owned())), Ok(body)).await.map(drop).map_err(|why| why.0.message.to_string())
        };
        let only = Err("Only a box of the kind scene holds a Scene.".to_owned());
        assert_eq!(patch(json!({"node_kind": "image"}), None).await, only);
        assert_eq!(patch(json!({}), Some("cozy/auto")).await, Err("This scene box can't use cozy/auto.".to_owned()));
        assert_eq!(patch(json!({"node_kind": "image", "scene": null}), None).await, Ok(()));
        assert_eq!(patch(json!({"scene": kiosk()}), None).await, only);
        api.down().await.unwrap();
    });
}

/// Locked and opened again, an encrypted project has its Scene, and outside of it nothing says a word of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encrypted_projects_scene_is_there_after_a_lock() {
    use crate::project::vault::locking_tests::{VAULT_TEST_SERIAL, locks, make_api, open_test_vault, opened_again};
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let api = make_api(temp.path());
    let vault = open_test_vault(&api, temp.path(), "film", "one");
    let project = api.projects.open(&api, &vault.root).unwrap();
    let mut scene = kiosk();
    scene["places"]["Kiosk"]["light"] = json!("a lamp called Quillfeather");
    let nodes = json!({"nodes": {"Morning": {"kind": "scene", "scene": scene}}});
    let made = apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap_or_else(|why| panic!("{:?}", why.0)).0;
    assert!(made.errors.is_empty(), "{made:?}");
    // The view is a pretended one here, as is what it's kept in: a real one is gone, or encrypted. The lock leaves closed, empty folders in the third.
    let pretended = [project.folder.dir.clone(), vault.root.join("project.vault.data"), api.machines.hubs.home().vault_views().unwrap()].map(|dir| platform::durable::canonical(&dir).unwrap());
    drop(project);
    locks(&api, &vault);

    let mut left = vec![temp.path().to_owned()];
    while let Some(dir) = left.pop() {
        if pretended.contains(&platform::durable::canonical(&dir).unwrap()) { continue }
        for file in std::fs::read_dir(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display())).map(|file| file.unwrap().path()) {
            if file.is_dir() {
                left.push(file);
            } else if let Ok(bytes) = std::fs::read(&file) {
                assert!(!String::from_utf8_lossy(&bytes).contains("Quillfeather"), "{} names the Scene's lamp", file.display());
            }
        }
    }
    opened_again(&api, &vault);
    let project = api.projects.open(&api, &vault.root).unwrap();
    assert_eq!(project.folder.written().unwrap().get("Morning").and_then(|held| held.get("scene").cloned()), Some(scene));
}

/// Told through the functions, as a client of the API calls them: the first makes the box and says how it's done, each later one is an edit of it with
/// an Undo of its own, and one that can't be done changes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_scene_is_told_through_the_functions() {
    use crate::project::functions;
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let call = async |name: &str, arguments: Value| {
        let body = Bytes::from(json!({ "arguments": arguments }).to_string());
        functions::call(State(api.clone()), Path((project.id.clone(), name.to_owned())), Ok(body)).await.map(|did| did.0.output).map_err(|why| why.0.message.to_string())
    };
    let held = |name: &str| project.folder.written().unwrap().get(name).and_then(|held| held.get("scene").cloned());
    assert_eq!(call("who_is_where", json!({})).await.unwrap_err(), "There's no Scene yet. Call begin_scene first.");
    let begun = call("begin_scene", json!({"name": "Morning", "seconds": 14, "story": [{"what": "Kiosk: <Bastian> brings an umbrella back.", "seconds": 10}, {"what": "He leaves", "seconds": 4}]})).await.unwrap();
    assert!(begun.starts_with("The film is to be 14 seconds long.") && begun.contains("You plan a film as a crude 3D play"), "{begun}");
    let calls = [
        ("new_place", json!({"name": "Kiosk", "kind": "small_room", "light": "grey morning"}), "Kiosk is there, empty."),
        ("put_thing", json!({"name": "counter", "kind": "counter", "place": "Kiosk", "where": "in the middle"}), "counter is in the middle in Kiosk."),
        ("put_person", json!({"name": "Orla", "place": "Kiosk", "where": "behind", "of": "counter", "pose": "stands", "facing": "us", "colour": "#c8b090"}), "Orla stands at counter in Kiosk, faces counter. Orla is there from the first picture on."),
        ("put_thing", json!({"name": "umbrella", "kind": "umbrella", "place": "Kiosk", "where": "held by", "of": "Bastian"}), "Bastian holds umbrella."),
        ("shot", json!({"name": "He comes", "place": "Kiosk", "seconds": 10, "begins": "cut", "shows": ["Orla", "Bastian"], "size": "wide", "view": "any"}), "Shot He comes begins, the film is 10 of 14 seconds long. Bastian isn't in Kiosk now. The picture shows Orla's head, counter."),
        ("go", json!({"who": "Bastian", "where": "in front of", "of": "counter", "facing": "Orla", "story": "Bastian comes in"}), "Bastian stands at counter in Kiosk, faces Orla, holds umbrella."),
        ("lay", json!({"who": "Bastian", "thing": "umbrella", "where": "on", "of": "counter", "story": "He lays the umbrella down"}), "umbrella is on counter in Kiosk. Bastian stands at counter in Kiosk, faces Orla."),
    ];
    for (name, arguments, said) in calls {
        assert_eq!(call(name, arguments).await.as_deref(), Ok(said), "{name}");
    }
    let told = held("Morning").unwrap();
    let wanted = kiosk();
    assert_eq!((&told["people"]["Orla"], &told["shots"]["He comes"]["does"]), (&wanted["people"]["Orla"], &wanted["shots"]["He comes"]["does"]));
    assert_eq!(call("take", json!({"who": "Bastian", "thing": "till", "story": "s"})).await.unwrap_err(), "There's no thing called till. Or call put_thing for it first, such as held by somebody. There are: counter, umbrella.");
    assert_eq!(held("Morning"), Some(told.clone()), "nothing changed");

    // Read again later, in another conversation.
    let read = call("read_box", json!({"name": "Morning"})).await.unwrap();
    assert!(read.contains("1. Kiosk: Bastian brings an umbrella back, 10 s\\n2. He leaves, 4 s"), "{read}");
    assert!(read.ends_with("10 of 14 seconds\nPlaces: Kiosk (grey morning)\nPeople: Bastian, Orla\nThings: counter, umbrella\n1. He comes, in Kiosk, 10 s: Bastian comes in; He lays the umbrella down"), "{read}");

    // What it looks like from above, as a file of the project's.
    let looked = functions::call(State(api.clone()), Path((project.id.clone(), "look_at".to_owned())), Ok(Bytes::from(json!({"arguments": {"name": "Morning"}}).to_string()))).await.map_err(|why| why.0.message.to_string()).unwrap().0;
    assert!(looked.output.starts_with("Morning, shot 1 \"He comes\" in Kiosk, four pictures: as it begins,"), "{}", looked.output);
    let picture = std::fs::read(project.folder.dir.join(looked.file.unwrap().path)).unwrap();
    assert_eq!(strassen_media::image::try_decode_png(&picture, false).map(|(width, height, _)| (width, height)), Some((1280, 720)));
    assert!(call("look_at", json!({"name": "he comes"})).await.unwrap().starts_with("Morning, shot 1"), "by the shot's name");
    // On the counter, though that's no place.
    assert_eq!(call("put_thing", json!({"name": "cup", "kind": "cup", "place": "counter", "where": "on"})).await.as_deref(), Ok("cup is on counter in Kiosk. It's so from the beginning of shot He comes, which goes on."));
    assert_eq!(call("look_at", json!({"name": "Morning", "take": 4})).await.unwrap_err(), "Morning: It has no shot 4, only 1.");

    // A second one: from then on a call says which.
    let begun = call("begin_scene", json!({"name": "Evening", "seconds": 20, "story": [{"what": "Dusk", "seconds": 5}]})).await.unwrap();
    assert!(begun.contains("The shots of your list last 5 seconds together. Before anything else call begin_scene again with a list that lasts 20: it takes at least 2 shots, and you have 1."), "{begun}");
    // The same once more changes nothing, and it isn't asked for again and again.
    let again = call("begin_scene", json!({"name": "Evening", "seconds": 20, "story": [{"what": "Dusk", "seconds": 5}]})).await.unwrap();
    assert!(again.contains("It's the same list as before, so go on with it"), "{again}");
    call("begin_scene", json!({"name": "Evening", "seconds": 20, "story": [{"what": "Dusk", "seconds": 8}, {"what": "Night falls", "seconds": 12}]})).await.unwrap();
    assert!(call("read_box", json!({"name": "Evening"})).await.unwrap().contains("1. Dusk, 8 s\\n2. Night falls, 12 s"), "the better list stands there");
    assert_eq!(call("finish", json!({})).await.unwrap_err(), "Say which Scene in `scene`. There are: Morning, Evening.");
    assert_eq!(call("finish", json!({"scene": "Morning"})).await.as_deref(), Ok("The film is 10 of 14 seconds long."));
    api.down().await.unwrap();
}

/// The page's film of a Scene (cl-1959): where everybody is, and each shot's clip and still, which leave nothing behind in the project.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_scene_is_played_from_memory() {
    use crate::project::scene_film;
    use axum::{body::to_bytes, http::header};
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let made = Bytes::from(json!({"nodes": {"Morning": {"kind": "scene", "scene": kiosk()}}}).to_string());
    assert!(apply::apply(State(api.clone()), Path(project.id.clone()), Ok(made)).await.unwrap_or_else(|why| panic!("{:?}", why.0)).0.errors.is_empty());
    let files = || {
        let (mut all, mut left) = (vec![], vec![root.path().to_owned()]);
        while let Some(dir) = left.pop() {
            for file in std::fs::read_dir(dir).unwrap().map(|file| file.unwrap().path()) {
                if file.is_dir() { left.push(file) } else if file.extension().is_some_and(|ext| ext == "png" || ext == "mp4") { all.push(file) }
            }
        }
        all.sort();
        all
    };
    let before = files();
    let film = scene_film::show(State(api.clone()), Path((project.id.clone(), "Morning".to_owned()))).await.map_err(|why| why.0.message.to_string()).unwrap().0;
    assert_eq!(film.shots.iter().map(|shot| (shot.name.as_str(), shot.seconds, shot.goes_on, shot.filmed, shot.moments.len())).collect::<Vec<_>>(), [("He comes", 10., false, true, 41), ("He goes", 6., true, true, 25)]);
    assert_eq!((film.people["Orla"].as_str(), film.shots[0].does[0].1.as_str()), ("#c8b090", "Bastian comes in"));
    let orla = &film.shots[0].moments[0].people[0];
    assert!(orla.name == "Orla" && orla.head.is_some_and(|at| at.iter().all(|v| (0. ..1.).contains(v))), "{orla:?}");
    for (file, kind, begins) in [("1.png", "image/png", &b"\x89PNG"[..]), ("2.mp4", "video/mp4", &b"ftyp"[..])] {
        let answer = scene_film::picture(State(api.clone()), Path((project.id.clone(), "Morning".to_owned(), file.to_owned()))).await.map_err(|why| why.0.message.to_string()).unwrap();
        assert_eq!((answer.headers()[header::CONTENT_TYPE].to_str().unwrap(), answer.headers()[header::CACHE_CONTROL].to_str().unwrap()), (kind, "private, no-store"));
        let bytes = to_bytes(answer.into_body(), usize::MAX).await.unwrap();
        assert!(bytes[..12].windows(4).any(|part| part == begins), "{file}");
    }
    let gone = scene_film::picture(State(api.clone()), Path((project.id.clone(), "Morning".to_owned(), "3.mp4".to_owned()))).await.unwrap_err();
    assert_eq!(&*gone.0.code, "scene_shot_unknown");
    assert_eq!(files(), before, "nothing of it is on the disk");
    api.down().await.unwrap();
}
