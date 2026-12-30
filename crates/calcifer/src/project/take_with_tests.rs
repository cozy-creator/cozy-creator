//! A take made with another tool than its box's own (cl-1912): what it sends, what it leaves of the box, and what asks it again.
use std::time::Duration;

use reqwest::Method;
use serde_json::{Value, json};

use super::{
    director_loop_tests::snapshot_tree_files, folder::{Files, Version}, plain_tests::{self, deep}, timeline_kept_tests::{Film, without_ffmpeg},
    vault::locking_tests::{VAULT_TEST_SERIAL, locks, open_test_vault, silent_machine},
};
use crate::store::{RunFilter, RunJournal as _, RunRow, State};

const TYPED: &str = "The lantern on the third bollard goes out.";
const REWRITTEN: &str = "A lantern gutters on its bollard and goes dark; the harbour hushes.";

/// `film`'s box has a finished clip, which is picked, beside the timeline it's made with.
fn has_a_clip(film: &Film) {
    let clip = film.project.folder.keep(&film.clip).unwrap();
    film.project.folder.update_lock(|lock| {
        lock.asset_mut("Movie", "video").versions.push(Version { id: "take-1".into(), number: 1, files: Files::from([("video".into(), clip.clone())]), ..Default::default() });
    }).unwrap();
    film.project.folder.edit(|written| written.selected_version("Movie", 1, Some("take-1"), &clip)).unwrap();
}

/// The document's boxes, to the byte.
fn boxes(film: &Film) -> String { film.project.folder.written().unwrap().snapshot().1 }

fn retake() -> Value {
    json!({"tool": "minimax-h3/retake", "fields": {"video": "<self.1>", "start_s": 1.0, "end_s": 3.0, "prompt": TYPED}})
}

/// The next run of `target` after run `after` that its machine has.
async fn next(film: &Film, target: &str, after: u64) -> RunRow {
    let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
    let runs = || store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0;
    let found = async {
        loop {
            if let Some(run) = runs().into_iter().find(|run| run.number > after && run.target.contains(target) && run.state == State::Accepted) { return run }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), found).await.unwrap_or_else(|_| {
        let runs: Vec<_> = runs().iter().map(|run| (run.number, run.target.clone(), format!("{:?}", run.state))).collect();
        panic!("no run of {target}: {runs:?}, {:?}", film.project.jobs.board().ended)
    })
}

fn sent(run: &RunRow) -> Value { serde_json::from_str(run.spec.payload.as_ref().unwrap().get()).unwrap() }

/// A take of the box made with other words, which are rewritten before it's sent.
async fn rewritten(film: &Film) -> RunRow {
    let with = json!({"tool": "minimax-h3/generate", "fields": {"prompt": TYPED}});
    film.asks(Method::POST, "runs", json!({"names": ["Movie"], "on": ["rental"], "with": with})).await;
    let rewrite = next(film, "prompt-enhancer", 0).await;
    film.api.calcifer.ended_here(&rewrite.id, Ok(json!({"prompt": REWRITTEN})));
    next(film, "minimax-h3/generate", 0).await
}

async fn retried(film: &Film, run: &RunRow) {
    let said = reqwest::Client::new().post(format!("{}/runs/{}/retry", film.at, run.number)).header("Idempotency-Key", format!("again-{}", run.number)).send().await.unwrap();
    assert!(said.status().is_success(), "{}", said.text().await.unwrap());
}

/// A word that nothing knows is refused, not rendered as a plain mention. The installed package that declares it makes it known, in a box of any model:
/// the best ranked of two, and for good, also where the package isn't.
#[test]
fn an_installed_packages_word_runs_it_in_any_models_box() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        has_a_clip(&film);
        film.asks(Method::POST, "assets", json!({"name": "clean", "exact": true, "tool": "minimax-h3", "fields": {"prompt": "<Enhance:Movie>"}})).await;
        let runs = async || film.asks(Method::GET, "assets/clean", json!({})).await["asset"]["runs"].clone();
        let model = async || { super::model::of(&film.api, &film.project).await.unwrap(); };
        model().await;
        assert_eq!(runs().await["refused"], "Nothing here knows Enhance. Write <Movie> to mention it.");
        not_rendered(&film, "clean", "clean: Nothing here knows Enhance.").await;

        for (package, rank) in [("acme/a-plain", 1), ("acme/clean", 9)] {
            installed(&film, package, "1.0.0", json!([sharpens("Enhance", rank)]));
        }
        model().await;
        let known = runs().await;
        assert_eq!((&known["tool"], &known["by"], &known["keyword"], &known["on"]), (&json!("acme/clean/sharpen"), &json!("keyword"), &json!("Enhance"), &json!("Movie")), "{known}");
        let doc = super::Doc::load(&film.project.folder).unwrap();
        let clean = &doc.assets[doc.find("clean").unwrap()];
        assert_eq!((clean.named(), &clean.inputs["video"], clean.inputs.get("prompt")), ("minimax-h3", &json!("<Movie>"), None));
        assert_eq!(doc.workflows.keys().collect::<Vec<_>>(), ["acme/clean"]);

        // Its next release calls it something else.
        installed(&film, "acme/clean", "1.1.0", json!([sharpens("Polish", 9)]));
        film.asks(Method::PATCH, "assets/clean", json!({"fields": {"prompt": "<Polish:Movie>"}})).await;
        model().await;
        assert_eq!(runs().await["keyword"], "Polish");
    });
}

/// `package`'s `release` with `functions`, installed as a person would.
fn installed(film: &Film, package: &str, release: &str, functions: Value) {
    film.api.packages.install(crate::packages_store::InstallInput { package: package.into(), version: release.into(), summary: "Clean".into(), wasm_bytes: b"\0asm\x01\0\0\0".to_vec(),
        expected_sha256: None, interface_doc: json!({"format": "cozy.package/1", "package": package, "release": release, "functions": functions}), wit_version: None, signature: None, origin: None }).unwrap();
    super::package_came(&film.api);
}

fn sharpens(word: &str, rank: i32) -> Value {
    json!({"name": "sharpen", "module": "clean", "export": "sharpen", "tool": {"label": word, "router_priority": rank},
        "workflows": [{"keyword": word, "does": "sharper", "field": "video", "kinds": ["video"], "on_take": true}],
        "request": {"fields": [{"name": "video", "type": {"asset": "video"}, "wire": "required"}]}, "result": {"fields": [{"name": "video", "type": {"asset": "video"}}]}})
}

/// Box `name`'s words are refused before anything is planned: no run, no time.
async fn not_rendered(film: &Film, name: &str, why: &str) {
    let ask = async |what: &str, body: Value| {
        let said = reqwest::Client::new().post(format!("{}/{what}", film.at)).json(&body).send().await.unwrap();
        (said.status(), said.text().await.unwrap())
    };
    let (status, said) = ask("runs", json!({"names": [name], "on": ["rental"]})).await;
    assert!(status.is_client_error() && said.contains(why), "{status} {said}");
    assert!(film.project.folder.walk_now().unwrap().walk.asks.is_empty());
    let (status, said) = ask("fit", json!({"names": [name]})).await;
    assert!(status.is_success() && !said.contains("run_ms"), "{status} {said}");
}

/// Two releases of one package on their way at once, neither installed here, and each turn right after the other's: each finds the other's
/// declaration kept, and both are sent all the same.
#[test]
fn two_releases_of_one_package_are_both_sent() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = super::migrate_tests::build_test_api(root.path());
        let dir = root.path().join("harbour");
        std::fs::create_dir(&dir).unwrap();
        let at = super::made_new(&api, &dir, "harbour", false).unwrap();
        let project = api.projects.open(&api, &at).unwrap();
        let releases = [("1.0.0", "Slow"), ("2.0.0", "Fast")].map(|(release, word)| {
            let mut other = sharpens(word, 1);
            other["name"] = json!("other");
            let film = json!({"name": "film", "module": "reel", "export": "film", "ordinary": true, "tool": {"label": "Film"},
                "request": {"fields": [{"name": "prompt", "type": "str", "wire": "required"}]}, "result": {"fields": [{"name": "video", "type": {"asset": "video"}}]}});
            let interface = json!({"format": "cozy.package/1", "package": "acme/reel", "release": release, "functions": [film, other]});
            let parsed = ::api::interface::Interface::parse(&interface).unwrap();
            (release, ::api::hub::cards::Card::from_wasm(release.into(), "", "", "", 1, interface, parsed))
        });
        project.folder.edit(|written| {
            for (release, _) in &releases {
                written.added(&format!("film-{}", &release[..1]), &format!("acme/reel@{release}"), json!({"node_kind": "video", "prompt": "a harbour"}).as_object().unwrap())?;
            }
            Ok(())
        }).unwrap();
        let (mut declared, mut sent) = (std::collections::HashSet::new(), [false; 2]);
        for turn in 0..12 {
            let n = turn % 2;
            if sent[n] { continue }
            let (doc, lock, (release, card)) = (super::Doc::load(&project.folder).unwrap(), project.folder.lock().unwrap(), &releases[n]);
            let i = doc.find(&format!("film-{}", &release[..1])).unwrap();
            let function = doc.assets[i].tool.as_deref().unwrap().strip_prefix("acme/reel/").map(str::to_owned);
            let package = super::host::Package::of_card("acme/reel".into(), function, card, false);
            sent[n] = !super::read_tags(&doc, &project.folder, &lock, i, &package, false, || declared.insert(n));
        }
        assert_eq!(sent, [true; 2], "one of them is planned again for ever");
    });
}

/// An edit of something that isn't there: a model that declares an edit refuses it, and another leaves it out, says so and renders.
#[test]
fn an_edit_of_nothing_is_refused_where_the_model_declares_one() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let made = async |name: &str, tool: &str| film.asks(Method::POST, "assets", json!({"name": name, "exact": true, "tool": tool, "fields": {"prompt": "make <Edit:Gone> winter", "rewriter": "off"}})).await;
        made("clip", "minimax-h3").await;
        not_rendered(&film, "clip", "clip: There's no Gone here.").await;
        made("picture", "qwen-image-2").await;
        film.asks(Method::POST, "runs", json!({"names": ["picture"], "on": ["rental"]})).await;
        let run = next(&film, "qwen-image-2/image", 0).await;
        let said: Vec<String> = film.project.folder.walk_now().unwrap().pending.values().flat_map(|pending| pending.version.warnings.clone()).collect();
        assert!(said.iter().any(|said| said.contains("Gone") && said.contains("continued without it")), "{said:?}");
        assert!(!sent(&run)["prompt"].to_string().contains("Gone"), "{}", sent(&run));
    });
}

/// Another maker's edit gets the clip in the field it declares, whatever that's called. A clip that isn't there is said, and nothing is made without it.
#[test]
fn another_makers_edit_gets_its_clip() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        has_a_clip(&film);
        let makes = |name: &str, more: Value| {
            let mut function = json!({"name": name, "module": "reel", "export": name, "tool": {"label": name}, "result": {"fields": [{"name": "video", "type": {"asset": "video"}}]},
                "request": {"fields": [{"name": "prompt", "type": {"prompt": {"kinds": ["image"]}}, "wire": "required"}]}});
            function.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            function
        };
        installed(&film, "acme/reel", "1.0.0", json!([
            makes("film", json!({"ordinary": true})),
            makes("rework", json!({"supports_edit": true, "workflows": [{"keyword": "Edit", "does": "Changes it", "field": "clip", "kinds": ["video"], "called": "the clip", "bare": true}],
                "request": {"fields": [{"name": "clip", "type": {"asset": "video"}, "wire": "required"}, {"name": "prompt", "type": {"prompt": {"kinds": ["image"]}}, "wire": "required"}]}})),
        ]));
        let calls = async |words: &str| {
            film.asks(Method::PATCH, "assets/reel", json!({"fields": {"prompt": words}})).await;
            super::model::of(&film.api, &film.project).await.unwrap();
            let doc = super::Doc::load(&film.project.folder).unwrap();
            let asset = &doc.assets[doc.find("reel").unwrap()];
            (asset.tool.clone().unwrap(), asset.inputs.get("clip").cloned(), asset.inputs["prompt"].clone())
        };
        film.asks(Method::POST, "assets", json!({"name": "reel", "exact": true, "tool": "acme/reel", "fields": {"node_kind": "video", "prompt": "a harbour"}})).await;
        assert_eq!(calls("a harbour").await, ("acme/reel/film".into(), None, json!("a harbour")));
        assert_eq!(calls("make <Edit:Movie> winter").await, ("acme/reel/rework".into(), Some(json!("<Movie>")), json!("make the clip winter")));
        assert_eq!(calls("make <Edit:Movei> winter").await.0, "acme/reel");
        not_rendered(&film, "reel", "reel: There's no Movei here.").await;
    });
}

/// A part of a finished clip is made anew in its own box: failed, canceled and asked again it's the same action each time, and nothing of it
/// is in the box, whose pick stays.
#[test]
fn a_part_made_anew_leaves_its_box_as_it_was() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        // Free too, but not the one named.
        silent_machine(&film.api, "other", root.path().join("other.key")).await;
        has_a_clip(&film);
        let (before, draft) = (boxes(&film), film.project.draft_seed("Movie"));

        film.asks(Method::POST, "runs", json!({"names": ["Movie"], "on": ["rental"], "with": retake()})).await;
        let first = next(&film, "minimax-h3/retake", 0).await;
        let asked = sent(&first);
        assert!(asked["prompt"].to_string().contains(TYPED) && !asked.to_string().contains("ferry"), "{asked}");
        assert_eq!((&asked["start_s"], &asked["end_s"], first.machine.as_deref()), (&json!(1.0), &json!(3.0), Some("rental")), "{asked}");
        assert!(asked["video"].to_string().contains(film.project.folder.keep(&film.clip).unwrap().trim_start_matches("sha256:")), "{asked}");
        assert_eq!(boxes(&film), before, "on its way");
        let going = film.asks(Method::GET, "assets/Movie", json!({})).await["asset"]["takes"].clone();
        assert_eq!((going.as_array().unwrap().len(), &going[0]["with"]), (1, &retake()), "any window can ask for it again: {going}");
        assert!(film.project.draft_seed("Movie") == draft && asked["seed"].as_u64().is_some_and(|seed| seed != draft), "it took the seed that the box's next render was made ready with");

        film.loses(first.number).await;
        film.is_over().await;
        assert_eq!(film.versions(), [(1, false), (2, true)]);
        assert_eq!(boxes(&film), before, "failed");

        retried(&film, &first).await;
        let second = next(&film, "minimax-h3/retake", first.number).await;
        assert_eq!(sent(&second), asked, "the same action, its words and seed too");
        film.asks(Method::POST, "cancel", json!({"names": ["Movie"]})).await;
        let store = film.api.projects.store(&film.api, &film.project.id).await.unwrap();
        let events = store.settle(second.id.as_str(), &serde_json::from_value(json!({"status": "canceled"})).unwrap(), 1).unwrap();
        film.api.calcifer.publish(&second.id, events);
        film.api.calcifer.wake(&second.id);
        film.is_over().await;
        assert_eq!((film.versions().len(), boxes(&film)), (2, before.clone()), "canceled");

        retried(&film, &second).await;
        let third = next(&film, "minimax-h3/retake", second.number).await;
        assert_eq!(sent(&third), asked);
        film.makes(third.number).await;
        film.lands(3).await;
        assert_eq!(boxes(&film), before, "landed");
        let row = film.asks(Method::GET, "assets/Movie", json!({})).await;
        let landed = row["asset"]["prefixes"].as_array().unwrap().iter().max_by_key(|take| take["number"].as_u64()).unwrap();
        assert_eq!((&landed["with"], &row["asset"]["approved"]), (&json!("minimax-h3/retake"), &json!(1)), "{landed}");
        let made = row["versions"].as_array().unwrap().iter().max_by_key(|take| take["number"].as_u64()).unwrap();
        assert!(made["made_by"].as_str().unwrap().contains("minimax-h3/retake") && made["fields"]["prompt"] == TYPED, "{made}");
        film.api.down().await.unwrap();
    });
}

/// Where such a take's words are rewritten, the rewrite is that take's too, and asked again it isn't written anew.
#[test]
fn its_rewrite_is_no_boxs_and_is_kept_for_a_retry() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        let before = boxes(&film);
        let first = rewritten(&film).await;
        assert!(sent(&first)["prompt"].to_string().contains(REWRITTEN), "{}", sent(&first));
        assert_eq!(boxes(&film), before);
        film.loses(first.number).await;
        film.is_over().await;
        retried(&film, &first).await;
        let second = next(&film, "minimax-h3/generate", first.number).await;
        assert_eq!((sent(&second), film.runs().await, boxes(&film)), (sent(&first), 3, before), "one rewrite and two takes");
        film.api.down().await.unwrap();
    });
}

/// Its estimate is of what it sends, and what can't be one take of that box is refused before anything is sent.
#[test]
fn it_is_estimated_as_it_is_sent_and_only_for_what_the_box_holds() {
    if without_ffmpeg() { return }
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let film = Film::of(root.path()).await;
        has_a_clip(&film);
        let with = serde_json::from_value(retake()).unwrap();
        let mut written = film.project.folder.written().unwrap();
        super::take_with::put(&film.api, &film.project.folder, &["Movie".into()], &with, &mut written).await.unwrap();
        let asking = super::Asking::of_written(&film.api, &film.project.folder, written).unwrap();
        let on = [api::calcifer::On::Machine("rental".into())];
        let package = super::host::Host::new(&film.api).foreseen("https://hub.test", "minimax-h3/retake", &film.project.folder.dir, &on).await.unwrap();
        let foreseen = asking.request("Movie", &package, "retake").unwrap();
        assert_eq!((&foreseen["start_s"], &foreseen["end_s"]), (&json!(1.0), &json!(3.0)), "{foreseen}");

        for (what, more, code) in [
            ("a picture's tool", json!({"with": {"tool": "seedvr2/upscale_image", "fields": {"image": "<self.1>"}}}), "asset_tool_kind"),
            ("one of its shots", json!({"with": retake(), "video_shot": "s1"}), "take_with"),
            ("two boxes", json!({"with": retake(), "names": ["Movie", "Performer"]}), "take_with"),
        ] {
            let mut asked = json!({"names": ["Movie"], "on": ["rental"]});
            asked.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            let refused = super::render(&film.api, &film.project.id, serde_json::from_value(asked).unwrap()).await.map_err(|refused| refused.0).unwrap_err();
            assert_eq!(refused.code, code, "{what}: {refused:?}");
        }
        assert_eq!(film.runs().await, 0);
        film.api.down().await.unwrap();
    });
}

/// In an encrypted project the action's words, its rewrite and its box's name are nowhere but in the project, open or locked.
#[test]
fn an_encrypted_projects_action_is_nowhere_else() {
    if without_ffmpeg() { return }
    deep(async {
        let _serial = VAULT_TEST_SERIAL.lock().await;
        let root = tempfile::tempdir().unwrap();
        let api = super::migrate_tests::build_test_api(root.path());
        let vault = open_test_vault(&api, root.path(), "harbour", "a strong vault passphrase");
        let film = Film::within(api.clone(), api.projects.open(&api, &vault.root).unwrap(), root.path()).await;
        has_a_clip(&film);
        let before = boxes(&film);
        let run = rewritten(&film).await;
        film.loses(run.number).await;
        film.is_over().await;
        assert_eq!(boxes(&film), before);

        let view = film.project.folder.dir.clone();
        let holding = |except: &[&std::path::Path]| -> Vec<_> {
            snapshot_tree_files(root.path()).into_iter().filter(|file| !except.iter().any(|at| file.starts_with(at))).filter(|file| {
                let bytes = std::fs::read(file).unwrap_or_default();
                [TYPED, REWRITTEN].iter().any(|said| bytes.windows(said.len()).any(|part| part == said.as_bytes()))
            }).collect()
        };
        assert!(holding(&[]).iter().any(|file| file.starts_with(&view)), "the search is blind: the open project holds them");
        assert_eq!(holding(&[&view]), Vec::<std::path::PathBuf>::new(), "while it's open");
        let Film { project, .. } = film;
        drop(project);
        locks(&api, &vault);
        assert_eq!(holding(&[&view, &vault.root.join("project.vault.data")]), Vec::<std::path::PathBuf>::new(), "locked");
        api.down().await.unwrap();
    });
}
