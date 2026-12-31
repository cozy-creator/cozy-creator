//! A box saved before a video's timeline had more than one shot renders exactly as it did, until somebody changes its timeline (cl-1845).
//!
//! `old_boxes/0.30.0-rc.768.zip` is a project that Cozy 0.30.0-rc.768 saved, with a made-up box of each kind (`boxes.json`). Each is rendered here,
//! and every request that reaches a machine, Qwen4's rewrites and divisions among them, is compared field by field with what the RC before that
//! change sent, `eb541c7882` (`sent.json`). What Qwen4 is asked is as #6447 made it, taken from this test's run on that RC alone, `b356790636`: a length
//! or sound that nobody set isn't said as if they had, and is named among `inferable_params`. Then each is rendered once more after its timeline was read and saved back, as a change on the page does:
//! what is another then is meant so, and written down with its reason (`on_purpose.json`).
//!
//! The boxes of other models (`others` in `boxes.json`) are put into that project before it's opened, and what they sent is from the RC before a box held a
//! model, `fd017ba3b2`. Among them, for what a box names (cl-1919): as many pictures as Klein takes, one frame of a clip, a part of one, and a Character.
use std::{collections::BTreeMap, path::Path as FsPath, sync::Arc, time::{Duration, Instant}};

use api::{calcifer::goes::{Goes, segment_seed}, machine as v1};
use axum::{body::Bytes, extract::{Path, Query, State}};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{Project, assets, files_room_tests::rental, migrate_tests::build_test_api, nodes, plain_tests::{deep, has_qwen4}};
use crate::{api::Api, store::{RunFilter, RunJournal as _, RunRow}};

const SAVED: &[u8] = include_bytes!("old_boxes/0.30.0-rc.768.zip");
const BOXES: &str = include_str!("old_boxes/boxes.json");
const SENT: &str = include_str!("old_boxes/sent.json");
/// What differs on purpose, mostly once a box's timeline was saved again: by render, why, and each field with what it is now.
const ON_PURPOSE: &str = include_str!("old_boxes/on_purpose.json");
const ENHANCER: &str = "prompt-enhancer/";
/// Nothing more is on its way once this passes without a new run.
const QUIET: Duration = Duration::from_millis(1500);
/// Most of a render is waiting for what else comes.
const AT_ONCE: usize = 8;

fn sha256(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

fn files_under(dir: &FsPath, found: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => files_under(&entry.path(), found),
            Ok(kind) if kind.is_file() => found.push(entry.path()),
            _ => {}
        }
    }
}

/// Which frames of the film `at` holds: each of its frames says its number, in how light its two halves are.
fn cut(at: &FsPath) -> String {
    let run = |program: &str, args: &[&str]| {
        let ran = std::process::Command::new(program).args(["-v", "error"]).args(args).output().unwrap();
        assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
        ran.stdout
    };
    let at = at.to_str().unwrap();
    let grey = run("ffmpeg", &["-i", at, "-vf", "scale=8:2:flags=area,format=yuv420p,extractplanes=y", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]);
    let level = |lightness: u8| (u32::from(lightness).saturating_sub(40) + 4) / 8;
    let shown: Vec<u32> = grey.chunks_exact(16).map(|frame| level(frame[1]) * 18 + level(frame[6])).collect();
    let streams = run("ffprobe", &["-show_entries", "stream=codec_type,width,height,r_frame_rate", "-of", "compact=p=0:nk=1", at]);
    let steps = shown.windows(2).all(|pair| pair[1] == pair[0] + 1);
    format!(
        "frames {} to {} of the film{}, {}", shown[0], shown[shown.len() - 1], if steps { "" } else { ", not one by one" },
        String::from_utf8(streams).unwrap().split_whitespace().collect::<Vec<_>>().join(" and "),
    )
}

/// `value` with each hash, seed and path that is another in each run named by what it is.
fn named(value: &mut Value, of: &impl Fn(&str) -> Option<String>, seeds: &[u64]) {
    match value {
        Value::String(text) => if let Some(name) = of(text) { *text = name },
        Value::Array(all) => all.iter_mut().for_each(|one| named(one, of, seeds)),
        Value::Object(all) => {
            let other_length = all.get("digest").and_then(Value::as_str).is_some_and(|digest| of(digest).is_some());
            for (key, one) in all.iter_mut() {
                match key.as_str() {
                    "seed" if one.as_u64().is_some_and(|seed| !seeds.contains(&seed)) => *one = json!("drawn"),
                    "length" if other_length => *one = json!("its own"),
                    _ => named(one, of, seeds),
                }
            }
        }
        _ => {}
    }
}

/// What each part after the first of a long shot asks for, once the ones before it are made.
fn later_parts(mut goes: Goes) -> Vec<Value> {
    let mut parts = vec![];
    for (n, end) in goes.ends().to_vec().into_iter().enumerate() {
        let output = |name: &str| v1::Product { output: name.into(), digest: sha256(format!("{name} {n}").as_bytes()), rev: 1, length: 9, ..Default::default() };
        let made = v1::Outcome {
            status: "succeeded".into(), result: v1::Json::parse(&json!({"video": {"num_frames": end}}).to_string()).ok(),
            outputs: vec![output("video"), output("latents")], ..Default::default()
        };
        goes.done(&made, n as u32 + 1).unwrap();
        if goes.whole() { break }
        let looks_for = goes.looks_for();
        let (payload, files, _) = goes.go(true);
        parts.push(json!({"looks_for": looks_for, "payload": payload, "inputs": files}));
    }
    parts
}

/// The stand-in for Qwen4: what it answers `asked`.
fn answer(target: &str, asked: &Value) -> Value {
    if !target.contains("/divide") {
        return json!({"prompt": format!("Rewritten: {}", asked["prompt"].as_str().unwrap()), "params": {"aspect_ratio": "9:16"}});
    }
    let segments: Vec<Value> = (1..=asked["segments"].as_array().unwrap().len())
        .map(|n| json!({"happens": format!("Part {n}."), "ends": format!("End {n}."), "in_picture": ["Performer"], "place_in_picture": n != 2})).collect();
    let same = json!({"look": "Photorealistic film.", "people": ["<Performer>"], "place": "A quay.", "light": "", "camera": "", "sound": "", "music": ""});
    json!({"same": same, "segments": segments, "warnings": []})
}

/// A refusal's sentence, without the part of Cozy it came from.
fn sentence(refused: &str) -> &str {
    refused.trim_start_matches("media config error: ")
}

/// What's done with a box before it's rendered.
#[derive(Clone, Copy, PartialEq)]
enum How {
    AsItWas,
    /// Its timeline is read and saved back.
    SavedBack,
    /// Its clip is said in the words, `<Edit:Film>`, and not in the field that only an edit has (cl-1912).
    InWords,
}

/// Everything a machine is asked when the box of `case` is rendered with `ask`: whole requests, Qwen4's first.
async fn sent(case: String, mut ask: Value, how: How) -> Value {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("project");
    zip::ZipArchive::new(std::io::Cursor::new(SAVED)).unwrap().extract(&dir).unwrap();
    let others = &serde_json::from_str::<Value>(BOXES).unwrap()["others"];
    if let Some(held) = others.get(&case) {
        let said = held.to_string();
        for (name, held) in others.as_object().unwrap().iter().filter(|(name, _)| **name == case || said.contains(&format!("<{name}>"))) {
            let (tool, fields) = held.as_object().unwrap().iter().next().unwrap();
            let fields = fields.as_object().unwrap();
            super::folder::Folder::at(&dir).edit(|written| match tool.is_empty() {
                // With the takes that it has: a look typed anew may have none.
                true => written.restored(super::written::Boxed { id: "project-000000000000000000000000000ce9e5".into(), name: name.clone(), fields: fields.clone().into_iter().collect(), at: None }),
                false => written.added(name, tool, fields).map(drop),
            }).unwrap();
        }
    }
    let mut held = vec![];
    files_under(&dir, &mut held);
    let own: Vec<String> = held.iter().map(|file| sha256(&std::fs::read(file).unwrap())).collect();
    let api = build_test_api(root.path());
    let project = api.projects.open(&api, &dir).unwrap();
    rental(&api, "rental", 1, Some(1 << 40));
    has_qwen4(&api);

    let asked = ask.as_object_mut().unwrap();
    let name = asked.remove("box").and_then(|name| name.as_str().map(str::to_owned)).unwrap_or(case);
    let read = nodes::read(State(api.clone()), Path(project.id.clone()), Query(serde_json::from_value(json!({"names": name})).unwrap())).await.unwrap().0;
    let node = serde_json::to_value(read).unwrap()["nodes"][&name].clone();
    if how == How::InWords {
        let fields = node.as_object().unwrap().values().find(|fields| fields["plate"].is_string()).expect("its clip is in the field");
        let words = format!("{} {}", fields["plate"].as_str().unwrap().replacen('<', "<Edit:", 1), fields["prompt"].as_str().unwrap_or_default());
        let body = Bytes::from(json!({"fields": {"plate": null, "prompt": words}}).to_string());
        assets::patch(State(api.clone()), Path((project.id.clone(), name.clone())), Ok(body)).await.unwrap_or_else(|why| panic!("{name}: {}", why.0.message));
    }
    if how == How::SavedBack {
        let body = Bytes::from(json!({"fields": {"video_timeline": node["video_timeline"]}}).to_string());
        if let Err(refused) = assets::patch(State(api.clone()), Path((project.id.clone(), name.clone())), Ok(body)).await {
            api.down().await.unwrap();
            return json!([{"its timeline isn't saved": sentence(&refused.0.message)}]);
        }
    }
    let mut seeds: Vec<u64> = asked.get("seeds").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).collect();
    seeds.extend((0..9).map(|part| segment_seed(7, part)));
    let wants = asked.get("n").and_then(Value::as_u64).unwrap_or(1) as usize;
    asked.remove("as");
    asked.entry("names").or_insert_with(|| json!([name]));
    asked.insert("on".to_owned(), json!(["rental"]));
    if let Err(refused) = super::render(&api, &project.id, serde_json::from_value(ask).unwrap()).await {
        api.down().await.unwrap();
        return json!([{"refused": sentence(&refused.0.message)}]);
    }

    let mut found: BTreeMap<u64, Value> = BTreeMap::new();
    let (began, mut last) = (Instant::now(), Instant::now());
    loop {
        for (row, prompt) in unseen(&api, &project, &found).await {
            let mut said = json!({
                "target": row.target, "kind": row.kind, "machine": row.machine, "pinned": row.pinned, "spec": row.spec, "staged": row.inputs.iter().map(|(digest, _)| digest).collect::<Vec<_>>(),
                "warnings": row.warnings, "asked": prompt.asked, "later parts": prompt.goes.map(|goes| later_parts(*goes)),
            });
            // Cozy's own note that a run is a shot's: no machine is told it, and a render of a box had no such run.
            said["asked"].as_object_mut().unwrap().remove("shot");
            if row.target.contains(ENHANCER) {
                super::rewrite_tests::rewrite_ends(&api, &api.projects.store(&api, &project.id).await.unwrap(), &row, Ok(answer(&row.target, &said["spec"]["payload"])));
            }
            let mut files = vec![];
            files_under(root.path(), &mut files);
            let other = |text: &str| {
                if text.contains(api::release()) { return Some(text.replace(api::release(), "this release")) }
                if text.contains(root.path().to_str().unwrap()) { return Some("a path here".to_owned()) }
                let hex = text.strip_prefix("sha256:").filter(|_| !own.iter().any(|held| held == text))?;
                let film = files.iter().find(|file| std::fs::read(file).is_ok_and(|bytes| hex::encode(Sha256::digest(&bytes)) == hex))?;
                Some(cut(film))
            };
            named(&mut said, &other, &seeds);
            found.insert(row.number, said);
            last = Instant::now();
        }
        let ended = project.jobs.board().ended.and_then(|ended| ended.error).map(|error| sentence(&error.message).to_owned());
        let shots = found.values().filter(|said| !said["target"].as_str().unwrap().contains(ENHANCER)).count();
        if last.elapsed() > QUIET && (shots >= wants || ended.is_some()) || began.elapsed() > Duration::from_secs(60) {
            api.down().await.unwrap();
            let mut all: Vec<Value> = found.into_values().chain(ended.map(|why| json!({"ended": why}))).collect();
            all.sort_by_cached_key(|said| (!said["target"].as_str().unwrap_or("~").contains(ENHANCER), said.to_string()));
            return json!(all);
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The runs that are ready to be sent and aren't in `found` yet: those with their last words.
async fn unseen(api: &Arc<Api>, project: &Project, found: &BTreeMap<u64, Value>) -> Vec<(RunRow, crate::runs::Prompt)> {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let (rows, ..) = store.runs(&RunFilter { limit: 99, ..Default::default() }).unwrap();
    let new = rows.into_iter().filter(|row| !found.contains_key(&row.number));
    let ready = new.map(|row| (api.calcifer.prompt(&row).unwrap(), row)).filter(|(prompt, row)| {
        prompt.unwritten.is_none() && prompt.goes.as_ref().is_none_or(|goes| !goes.waits(row.attempt))
    });
    // Its words are written with its prompt: the row is read after it.
    ready.map(|(prompt, row)| (store.run(row.id.as_str()).unwrap().unwrap(), prompt)).collect()
}

/// The requests of one render by the function they ask for, so that one more or less moves no other.
fn by_function(all: &Value) -> Value {
    let mut by: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for one in all.as_array().into_iter().flatten() {
        by.entry(one["target"].as_str().and_then(|target| target.rsplit('/').next()).unwrap_or("none")).or_default().push(one);
    }
    json!(by)
}

/// Every field of `was` and `now` that isn't the same, by its place: what it was, and what it is.
fn differs(at: &str, was: &Value, now: &Value, said: &mut BTreeMap<String, (Value, Value)>) {
    let nothing = &Value::Null;
    match (was, now) {
        (Value::Object(old), Value::Object(new)) => {
            let keys: std::collections::BTreeSet<&String> = old.keys().chain(new.keys()).collect();
            for key in keys {
                differs(&format!("{at}/{key}"), old.get(key).unwrap_or(nothing), new.get(key).unwrap_or(nothing), said);
            }
        }
        (Value::Array(old), Value::Array(new)) => for n in 0..old.len().max(new.len()) {
            differs(&format!("{at}/{n}"), old.get(n).unwrap_or(nothing), new.get(n).unwrap_or(nothing), said);
        },
        _ if was != now => drop(said.insert(at.to_owned(), (was.clone(), now.clone()))),
        _ => {}
    }
}

/// Also the line that a long shot was divided from (cl-1914): it's the first part's name. That no machine gets it is `old_boxes_go_as_they_did`'s.
#[test]
fn every_word_typed_in_an_old_timeline_is_in_what_its_read_as() {
    // The film's hash is put in as the project is made; here any will do.
    let boxes: Value = serde_json::from_str(&BOXES.replace("\"FILM\"", &format!("\"sha256:{}\"", "0".repeat(64)))).unwrap();
    let mut names = BTreeMap::new();
    for (case, held) in boxes["nodes"].as_object().unwrap() {
        let old = &held["video_timeline"];
        if old["version"] != 1 { continue }
        let now = super::video_timeline::served(old);
        assert_eq!(now["version"], 2, "{case} isn't read: {now}");
        // Left out where there's none.
        let shots = now["shots"].as_array().map_or(&[][..], Vec::as_slice);
        let there = |words: &str| shots.iter().flat_map(|shot| [&shot["prompt"], &shot["label"]]).filter_map(Value::as_str).any(|said| said.contains(words.trim()));
        for span in old["generate"].as_array().unwrap() {
            for words in [&span["prompt"]].into_iter().chain(span["segments"].as_array().into_iter().flatten().map(|part| &part["prompt"])).filter_map(Value::as_str) {
                assert!(there(words), "{case}: {words:?} is gone: {now}");
            }
        }
        names.extend(shots.iter().filter_map(|shot| Some((case.as_str(), shot["label"].as_str()?.to_owned()))));
    }
    let divided = [("divided_elsewhere", "A trawler comes in."), ("long_divided", "<Performer> mends a net, then rows out for half a minute.")];
    assert_eq!(names, divided.map(|(case, line)| (case, line.to_owned())).into(), "only a divided shot gets a name");
}

#[test]
fn old_boxes_go_as_they_did() {
    assert!(strassen_media::ffmpeg_available() && strassen_media::ffprobe_available(), "an edit's part of its film is cut with ffmpeg");
    deep(async {
        let _serial = super::vault::locking_tests::VAULT_TEST_SERIAL.lock().await;
        let boxes: Value = serde_json::from_str(BOXES).unwrap();
        let (before, on_purpose): (Value, Value) = (serde_json::from_str(SENT).unwrap(), serde_json::from_str(ON_PURPOSE).unwrap());
        let (mut all, mut found, mut said) = (Map::new(), Map::new(), vec![]);
        let mut renders = vec![];
        for (case, ask) in boxes["asked"].as_object().unwrap() {
            let has_timeline = !boxes["nodes"][ask["box"].as_str().unwrap_or(case)]["video_timeline"].is_null();
            let has_clip = boxes["nodes"][ask["box"].as_str().unwrap_or(case)]["minimax-h3/edit"]["plate"].is_string();
            let hows = [How::AsItWas, How::SavedBack, How::InWords].into_iter().filter(|how| match how {
                How::AsItWas => true,
                How::SavedBack => has_timeline,
                How::InWords => has_clip && !has_timeline,
            });
            renders.extend(hows.map(|how| (case.clone(), ask.clone(), how)));
        }
        for some in renders.chunks(AT_ONCE) {
            let going: Vec<_> = some.iter().cloned().map(|(case, ask, how)| tokio::spawn(sent(case, ask, how))).collect();
            for ((case, ask, how), going) in some.iter().zip(going) {
                let (render, now) = (format!("{case}{}", match how { How::AsItWas => "", How::SavedBack => ", saved back", How::InWords => ", in words" }), going.await.unwrap());
                let mut fields = BTreeMap::new();
                differs("", &by_function(&before[ask["as"].as_str().unwrap_or(case)]), &by_function(&now), &mut fields);
                all.insert(render.clone(), now);
                let meant = &on_purpose[&render]["fields"];
                for at in meant.as_object().into_iter().flat_map(Map::keys).filter(|at| !fields.contains_key(*at)) {
                    said.push(format!("{render}{at}\n    goes as it did, though it's written down as another on purpose"));
                }
                for (at, (was, is)) in &fields {
                    if meant.get(at) != Some(is) { said.push(format!("{render}{at}\n    was {was}\n    now {is}")); }
                }
                if !fields.is_empty() {
                    let fields: Map<String, Value> = fields.into_iter().map(|(at, (_, is))| (at, is)).collect();
                    found.insert(render.clone(), json!({"why": on_purpose[&render]["why"], "fields": fields}));
                }
            }
        }
        for (name, what) in [("old_boxes_sent.json", &all), ("old_boxes_differ.json", &found)] {
            std::fs::write(std::env::temp_dir().join(name), serde_json::to_vec_pretty(what).unwrap()).unwrap();
        }
        assert!(said.is_empty(), "{} fields aren't sent as they were (all of what's sent now is in {}):\n{}", said.len(), std::env::temp_dir().display(), said.join("\n"));
    });
}
