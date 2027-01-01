//! A function without a model of its own is quoted what those it calls need (cl-1763).
use std::{sync::Arc, time::Duration};

use api::{calcifer::On, canonical_prompt::EnhancerMode, machine as v1};
use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Map, Value, json};

use crate::{api::Api, enhance::PromptFor, store::{RunFilter, RunJournal as _}};
use super::{Project, assets, chat_fit_tests, files_room_tests::rental, fit, host::Host, migrate_tests::build_test_api, plain_tests::{self, deep}};

const QWEN4: &str = "openuncensored/qwen4-35b-a3b-uncensored";
const GB: u64 = 1_000_000_000;

/// A prompt's rewrite on two machines alike, only the second with Qwen4. The first would have to download it, and the rewrite goes to the
/// second. A machine without room for Qwen4 isn't sent one. The target's own rewriter is another model, which neither has.
#[test]
fn a_rewrite_is_quoted_the_model_it_calls() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let hub = "https://hub.test";
        let default = crate::vlm::default_qwen4_checkpoint();
        assert_eq!(default.split('@').next(), Some(QWEN4));
        fit::weighs(hub, default, 37 * GB);
        fit::weighs(hub, "prunaai/p-h3-image@0.2.1", 90 * GB);
        for (n, name) in [(1, "bare"), (2, "has-qwen4"), (3, "full")] {
            rental(&api, name, n, Some(1 << 40));
            let mut frame = api.machines.live_frame(name).unwrap();
            if name == "has-qwen4" {
                let held = v1::Checkpoint { tree: format!("sha256:{default}"), manifest: "sha256:header".into(), role: "model".into(), bytes: 37 * GB, held_bytes: 37 * GB, ..Default::default() };
                frame.models = vec![v1::Model { model: QWEN4.into(), checkpoints: vec![held], ..Default::default() }];
            }
            if name == "full" {
                frame.disk = Some(v1::Disk { free_bytes: 5 * GB, ..Default::default() });
            }
            api.machines.stream_test_frame(name, frame);
        }
        let host = Host::new(&api);
        let package = host.foreseen(hub, "prompt-enhancer/enhance", root.path(), &[]).await.unwrap();
        let reads = async |function: &str, request: Value| {
            let models = fit::checkpoints(&api, hub, &package, function, &Map::new(), Some(&request), None).await;
            models.into_iter().map(|model| (model.model, model.bytes / GB, model.components)).collect::<Vec<_>>()
        };
        let qwen4 = vec![(QWEN4.to_owned(), 37, vec![])];
        assert_eq!(reads("enhance", json!({"prompt": "a boat"})).await, qwen4);
        assert_eq!(reads("divide", json!({"prompt": "a boat", "segments": [{"start_s": 0, "end_s": 15}]})).await, qwen4);
        let official = json!({"prompt": "a boat", "mode": "official", "checkpoint": "prunaai/p-h3-image@0.2.1:prompt_upsampler"});
        assert_eq!(reads("enhance", official.clone()).await, [("prunaai/p-h3-image".to_owned(), 90, vec!["prompt_upsampler".to_owned()])]);

        let goes = async |on: &[&str]| {
            let set: Vec<On> = on.iter().map(|name| On::Machine((*name).into())).collect();
            let (chosen, offers, said, _) = super::run_on(&api, &set, false, hub, &package, "enhance", Some(&json!({"prompt": "a boat"})), &[], None, 1, 0, true, None, v1::Priority::Normal, 1, false, &[]).await;
            assert!(said.is_empty(), "{said:?}");
            let fetches: Vec<u64> = offers[0].iter().map(|offer| offer.fetch_bytes / GB).collect();
            (chosen.map(|(on, _)| on.to_string()).map_err(|refused| refused.code.clone()), fetches)
        };
        assert_eq!(goes(&["bare", "has-qwen4"]).await, (Ok("has-qwen4".into()), vec![37, 0]));
        assert_eq!(goes(&["full"]).await.0, Err("machine_disk_full".into()));

        // P-H3-Image's own rewriter is a part of its checkpoint: a machine that holds just that part has nothing to fetch.
        let part = |missing: u64| v1::ReadComponent { name: "prompt_upsampler".into(), bytes: 9 * GB, missing, ..Default::default() };
        let mut upsampler = fit::checkpoints(&api, hub, &package, "enhance", &Map::new(), Some(&official), None).await;
        upsampler[0].bytes = 9 * GB;
        let fetch = |components: Vec<v1::ReadComponent>| {
            let held = v1::Checkpoint { tree: upsampler[0].checkpoint.clone(), role: "model".into(), bytes: 90 * GB, held_bytes: 9 * GB, components, ..Default::default() };
            let mut frame = api.machines.live_frame("full").unwrap();
            frame.models = vec![v1::Model { model: "prunaai/p-h3-image".into(), checkpoints: vec![held], ..Default::default() }];
            let job = v1::EstimateJob { function: "_/prompt-enhancer/enhance".into(), models: upsampler.clone(), ..Default::default() };
            let quote = api::estimate::quote(&frame, 0, &[job], &Default::default()).remove(0);
            (quote.fetch_bytes / GB, quote.refusal.map(|refusal| refusal.code))
        };
        assert_eq!(fetch(vec![part(0)]), (0, None));
        assert_eq!(fetch(vec![part(9 * GB)]).1.as_deref(), Some("machine_disk_full"));
        api.down().await.unwrap();
    });
}

/// Once a machine has run a function that calls others, the next is quoted that run's time without its calls' waits (cl-1822). One of a
/// `.wasm` package has no `measurements`.
#[test]
fn a_run_of_calls_times_the_next_without_its_waits() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let dir = root.path().join("film");
        std::fs::create_dir_all(&dir).unwrap();
        super::made_new(&api, &dir, "Film", false).unwrap();
        let film = api.projects.open(&api, &dir).unwrap().id.clone();
        let hub = "https://hub.test";
        fit::weighs(hub, crate::vlm::default_qwen4_checkpoint(), 37 * GB);
        rental(&api, "card", 1, Some(1 << 40));
        let store = api.projects.store(&api, &film).await.unwrap();
        let ran = |byte: u8, target: &str, input: Value, measurements: Option<Value>| {
            let (id, key) = (crate::RunId::mint([byte; 12]), format!("k-{byte}"));
            let payload = v1::Json::parse(&input.to_string()).unwrap();
            store.submit(&key, &key, crate::store::NewRun {
                project: Some(film.clone()), id: id.clone(), kind: api::calcifer::Kind::Call, target: target.into(), hub: None, machine: None, pinned: false,
                spec: v1::RunSpec { payload: Some(payload), ..Default::default() }, out_dir: super::landing(&dir), warnings: vec![], inputs: vec![], wants: None,
                agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
            }).unwrap();
            store.place(id.as_str(), "card").unwrap();
            assert!(store.mark_sent(id.as_str(), "card").unwrap());
            store.accept(id.as_str(), "card", &v1::RunState { id: id.to_string(), number: u64::from(byte), state: "running".into(), started_at_ms: 1, ..Default::default() }).unwrap();
            let measurements = measurements.map(|own| v1::Json::parse(&own.to_string()).unwrap());
            let outcome = v1::Outcome { status: "succeeded".into(), execution_ms: 53_888, waited_ms: 39_888, gpu: "NVIDIA H100".into(), measurements, ..Default::default() };
            store.settle(id.as_str(), &outcome, 1).unwrap();
        };
        ran(1, "_/prompt-enhancer/enhance@0.30.0", json!({"prompt": "a boat"}), Some(json!({"execution": null, "attribution": {"stages": {"Writing": {"started_unix_ms": 1, "ended_unix_ms": 53_000, "total_ms": 53_000}}}})));
        ran(2, "journeys/ends/tell@0.1.0", json!({"prompt": "a boat"}), None);
        ran(3, "journeys/ends/draw@0.1.0", json!({"prompt": "a boat", "steps": 4}), None);
        let ask = api::calcifer::RunRequest {
            target: "prompt-enhancer/enhance".into(), on: vec![On::Machine("card".into())], project: Some(film.clone()), hub: hub.into(),
            input: json!({"prompt": "a train"}).as_object().cloned(), ..Default::default()
        };
        let said = crate::runs::estimate_asked(&api, "next", &ask, Default::default()).await.map_err(|refused| refused.0.into_message()).unwrap().0;
        let quoted = &said.machines[0];
        let takes = quoted.finish_ms.unwrap() - quoted.start_ms.unwrap();
        assert!((13_990..=14_010).contains(&takes) && quoted.basis == v1::Basis::Measured, "{quoted:?}");
        let scope = crate::private_io::of_path(&dir).unwrap();
        let takes = async |steps: u32| {
            let input = json!({"prompt": "a train", "steps": steps}).as_object().unwrap().clone();
            crate::private_io::context(scope.clone(), async { api.calcifer.away_ms("journeys/ends/draw", &input) }).await
        };
        // Nothing of it scales with its steps, so its 4 say nothing of 40.
        assert_eq!((takes(4).await, takes(40).await), (vec![("NVIDIA H100".to_owned(), 14_000.0)], vec![]));
        let (runs, own) = crate::private_io::context(scope.clone(), async { api.calcifer.prior_runs("journeys/ends/tell@0.1.0", "card") }).await;
        assert_eq!((runs.iter().map(|run| run.ms).collect::<Vec<_>>(), own), (vec![14_000.0], 1));
        drop(store);
        api.down().await.unwrap();
    });
}

/// While a run only waits for a download its machine says anew what that has left, and the run, which says nothing itself, shows it with
/// its own 14 s after it (cl-1832).
#[test]
fn a_waiting_runs_time_left_follows_its_download() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        rental(&api, "card", 1, Some(1 << 40));
        let says = |eta_s: Option<i64>| {
            let mut frame = api.machines.live_frame("card").unwrap();
            frame.activity = vec![v1::Operation { id: "download qwen4".into(), eta_s, ..Default::default() }];
            api.machines.stream_test_frame("card", frame);
        };
        let calcifer = &api.calcifer;
        let (id, now) = (crate::RunId::mint([1; 12]), crate::store::now_ms() as f64);
        let mut clock = crate::eta::Clock::new(None);
        clock.quoted(crate::eta::Quoted { start_at: Some(now), finish_at: Some(now + 14_000.0), basis: v1::Basis::Measured, size: Default::default() });
        clock.started(now);
        crate::lock(&calcifer.live).entry(id.clone()).or_default().clock = Some(clock);
        let progress = api::calcifer::Progress { stage: "waiting for qwen4 to download".into(), waiting_on: vec!["download qwen4".into()], at_ms: now as i64, ..Default::default() };
        let left_s = || {
            let live = crate::lock(&calcifer.live);
            (live[&id].clock.as_ref().unwrap().estimate(crate::store::now_ms() as f64).map(|estimate| (estimate.left_ms / 1e3).round()), live[&id].progress.as_ref().unwrap().eta_s)
        };
        says(None);
        calcifer.progress_waiting(&id, progress, None);
        assert_eq!(left_s(), (None, None));
        for (eta_s, left) in [(180, 194.0), (175, 189.0), (240, 254.0)] {
            says(Some(eta_s));
            calcifer.tick(&id, "card");
            let (own, shown) = left_s();
            assert!(own.is_some_and(|own| (own - left).abs() <= 1.0) && shown.is_some_and(|shown| shown > 180), "{own:?}, {shown:?} at {eta_s}");
        }
        api.down().await.unwrap();
    });
}

/// An official rewriter's checkpoint is sent as its machine would find it (`resolve_official_plan`, whose test names the same), and one
/// chosen on the box by the part that's read of it, so that its quote never counts the rest.
#[test]
fn an_official_rewriter_is_sent_its_checkpoint_by_name() {
    let sent = |target: &str, picture: bool, made: Value| {
        let (package, entrypoint) = target.split_once('/').unwrap();
        let builtin = api::builtins::find(package).unwrap();
        let interface = builtin.interface();
        let callable = interface.callables.iter().find(|callable| callable.name == entrypoint).unwrap();
        let media = if picture { json!([{"slot": 1, "role": "edit", "kind": "image", "label": "<image1>", "asset": "sha256:1"}]) } else { json!([]) };
        let canonical = serde_json::from_value(json!({"prompt": "a boat", "media": media})).unwrap();
        let (made, empty) = (made.as_object().unwrap().clone(), Map::new());
        let prompt = PromptFor {
            package: builtin.package, entrypoint, model_target: target, callable, interface: Some(&interface), made: &made,
            canonical: &canonical, bundle: None, pinned_references: &[], explicit_inputs: &empty, explicit_fields: None, mode: EnhancerMode::Official,
        };
        prompt.rewriting().unwrap().input["checkpoint"].as_str().unwrap().to_owned()
    };
    assert_eq!(sent("p-h3-image/generate", false, json!({})), "prunaai/p-h3-image@0.2.1:prompt_upsampler");
    assert_eq!(sent("flux.3-klein/image", false, json!({})), "black-forest-labs/flux-3-klein-upsampler@0.2.0");
    assert_eq!(sent("qwen-image-2/image", false, json!({})), "pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0");
    assert_eq!(sent("qwen-image-2/image", true, json!({})), "darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0");
    assert_eq!(sent("minimax-h3-image/generate", false, json!({})), "minimaxai/minimax-h3-image-pe@0.1.0");
    let chosen = json!({"models": {"expander": {"ref": "prunaai/p-h3-image@0.2.2"}}});
    assert_eq!(sent("p-h3-image/generate", false, chosen), "prunaai/p-h3-image@0.2.2:prompt_upsampler");
}

/// A render whose rewriter has no room waits for it, saying so, as one whose own model has none (cl-1762): it isn't rendered with the
/// prompt as typed. Once there's room it goes on by itself.
#[test]
fn a_render_waits_for_room_for_its_rewriter() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = waits_for_its_rewriter(root.path()).await;
        free(&api, 87);
        let (target, _) = soon(plain_tests::first_run(&api, &project)).await;
        assert!(target.contains("prompt-enhancer/enhance"), "{target}");
        api.down().await.unwrap();
    });
}

/// cr-760: what its package won't make on any machine ends with the package's words. It waits neither for room, which there isn't, nor for
/// another machine, and nothing is sent.
#[test]
fn a_render_that_its_package_wont_make_ends_with_its_words() {
    deep(async {
        crate::runs::tests::packages_are_asked();
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        fit::weighs(&api.machines.hubs.default_origin(), "lightricks/ltx-2.5@0.2.0", 38 * GB);
        let made = json!({"name": "Long", "exact": true, "tool": "ltx-2.5/generate", "fields": {"prompt": "Rain on a tin roof.", "resolution": "1080p", "duration_s": 20}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        project.folder.set_machines(&["rental".into()]).unwrap();
        renders(&api, &project, json!({"names": ["Long"], "on": []})).await;
        let ends = async {
            loop {
                if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) { break error.message.clone() }
                assert_eq!(held(&project), [""; 0], "it waits");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let said = soon(ends).await;
        assert!(said.contains("up to 12 seconds"), "{said}");
        let store = api.projects.store(&api, &project.id).await.unwrap();
        assert!(store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.is_empty(), "something was sent");
        api.down().await.unwrap();
    });
}

/// Told to go with its prompt as it was written, it goes with no more room than before, and its record says so. The next render of its box
/// asks for a rewrite again.
#[test]
fn a_render_that_waits_for_its_rewriter_can_go_as_written() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = waits_for_its_rewriter(root.path()).await;
        super::as_written(State(api.clone()), Path((project.id.clone(), "Shot".into()))).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (target, _) = soon(plain_tests::first_run(&api, &project)).await;
        assert!(target.contains("minimax-h3"), "{target}");
        let run = api.projects.store(&api, &project.id).await.unwrap().run_by_number(1).unwrap().unwrap();
        assert_eq!(json!(api.calcifer.prompt(&run).unwrap().asked), json!({"rewriter": "off"}));
        renders(&api, &project, json!({"names": ["Shot"], "on": ["rental"]})).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        api.down().await.unwrap();
    });
}

/// This computer runs and is like the rental, with `free` GB free and `take` GB of models. Until what it answers is dropped.
pub(super) fn here(api: &Api, free: u64, take: u64) -> platform::lock::Held {
    let lock = api.machines.local.births().ancestors().nth(2).unwrap().join("machine/agent.lock");
    std::fs::create_dir_all(lock.parent().unwrap()).unwrap();
    let runs = platform::lock::LockFile::new(lock).claim().unwrap().expect("no machine runs here yet");
    // As Cozy starts it notes beside everything else that no machine runs here: that comes first, or this one would be taken for stopped.
    while api.calcifer.maintenance_store().machine("local").unwrap().is_none() { std::thread::sleep(Duration::from_millis(5)); }
    rental(api, "local", 2, Some(1 << 40));
    let mut frame = api.machines.frame("local").unwrap();
    frame.node.worker_id = "local's".into();
    frame.disk = Some(v1::Disk { total_bytes: 1000 * GB, free_bytes: free * GB, reserve_bytes: 50 * GB, models_bytes: take * GB, ..Default::default() });
    api.machines.stream_test_frame("local", frame);
    api.calcifer.machine_changed();
    runs
}

/// Where each job stands, for a test that waited in vain.
fn stands(project: &Project) -> String {
    let walker = project.walker.lock().unwrap();
    let jobs = walker.graph.jobs.iter().map(|job| {
        let key = &job.key;
        let on = |offer: Option<&crate::placement::Offer>| offer.map(|offer| offer.machine.to_string());
        format!("{} {:?}: placed {:?}, sent {:?}, held {:?}, unquoted {:?}, unplanned {:?}, quoted {}, quoting {}, waiting {}", job.asset, job.state, on(walker.placed.get(key).map(|placed| &placed.soonest)),
            on(walker.sent.get(key)), walker.unable.get(key).map(super::HeldBack::line), walker.unquoted.get(key).map(|unquoted| &unquoted.why), walker.unplanned.get(key),
            walker.quotables.contains_key(key), walker.quoting.contains(key), walker.waiting.contains(key))
    });
    format!("{}\nsilent {:?}\nerrors {:?}", jobs.collect::<Vec<_>>().join("\n"), walker.silent, project.jobs.board().errors)
}

pub(super) async fn comes<T>(project: &Project, what: &str, come: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(60), come).await.unwrap_or_else(|_| panic!("{what} didn't come\n{}", stands(project)))
}

/// What the box `name` asks its person before it downloads anything here, once it does.
async fn asks(project: &Project, name: &str) -> (String, Option<u64>) {
    let asked = async {
        loop {
            assert!(project.folder.walk_now().unwrap().pending.values().all(|pending| pending.asset != name || pending.run == 0), "{name} was sent");
            let walk = project.folder.walk_now().unwrap();
            let asks = super::queue(project, &walk).into_iter().find(|row| row.name == name).and_then(|row| row.asks);
            if let Some(asks) = asks {
                return (format!("{} {}", asks.line, asks.detail), asks.budget.map(|budget| budget.offered_bytes / GB));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    comes(project, &format!("{name}'s question"), asked).await
}

/// `name`'s renders don't wait for a word any more. One that was sent may be over at once: nothing takes it here.
async fn goes(project: &Project, name: &str) {
    let placed = |walker: &super::Walker| walker.graph.jobs.iter().filter(|job| job.asset == name).all(|job| job.state != super::walker::State::Waiting || walker.placed.contains_key(&job.key));
    comes(project, &format!("{name}'s place"), async { while !placed(&project.walker.lock().unwrap()) { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
}

/// `name`'s person agrees to what its box shows now, as its button does.
async fn agrees(api: &Arc<Api>, project: &Project, name: &str, mut said: Value) {
    let shown = super::queue(project, &project.folder.walk_now().unwrap()).into_iter().find(|row| row.name == name).and_then(|row| row.asks);
    if let Some(asks) = shown { (said["bytes"], said["models"]) = (json!(asks.bytes), json!(asks.models)); }
    super::downloads(State(api.clone()), Path((project.id.clone(), name.into())), Ok(Bytes::from(said.to_string()))).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
}

/// Before the first large download a person hears once how much Cozy's models may take of their computer, Qwen4 counted that rewrites the
/// prompt, and every box that waits goes on when they agree. The same box on a rental asks nothing (cl-1762).
#[test]
fn a_person_agrees_once_to_what_models_take_of_their_computer() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        for (name, tool) in [("Shot", "minimax-h3/generate"), ("Boat", "p-h3-image/generate"), ("Away", "minimax-h3/generate")] {
            makes(&api, &project, name, tool).await;
        }
        let _runs = here(&api, 300, 80);
        renders(&api, &project, json!({"names": ["Shot"], "on": ["local"]})).await;
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true})).await;
        assert_eq!(asks(&project, "Shot").await, ("Cozy keeps its models on this computer, up to 130 GB. They take 80 GB of that now. 300 GB is free, and 50 GB of \
            that always stays free. This downloads 43 GB first (Qwen4, MiniMax H3).".into(), Some(130)));
        let (boat, offered) = asks(&project, "Boat").await;
        assert!(boat.contains("up to 100 GB.") && boat.contains("This downloads 6 GB first (") && !boat.contains("Qwen4") && offered == Some(100), "{boat}");
        renders(&api, &project, json!({"names": ["Away"], "on": ["rental"], "no_enhance": true})).await;
        goes(&project, "Away").await;
        // What a terminal asks ends with what sets it, as nobody is there to agree.
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true, "downloads": true})).await;
        let ended = |project: &Project| project.folder.lock().unwrap().asset("Boat").and_then(|held| held.failed.as_ref()).is_some_and(|failed| failed.error.message.contains("To agree: `cozy config set machine.models_budget 100GB`"));
        comes(&project, "its end", async { while !ended(&project) { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        agrees(&api, &project, "Shot", json!({"budget_bytes": 130 * GB})).await;
        goes(&project, "Shot").await;
        goes(&project, "Boat").await;
        assert_eq!(api.machines.models_budget(), Some(130 * GB));
        api.down().await.unwrap();
    });
}

/// Without room for its model a person's render waits, and says that it goes on by itself. One that nobody is there for ends with why. Not
/// while a model in use there takes the room, which Cozy clears once it's over: several boxes rendered in one go come one after the other.
#[test]
fn a_script_waits_for_no_room_that_never_comes() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        for name in ["Mine", "Script", "Next", "Last"] { makes(&api, &project, name, "p-h3-image/generate").await; }
        let large = api::calcifer::ConfigSetRequest { key: "machine.models_budget".into(), value: Some("500GB".into()) };
        let _ = crate::settings::patch(State(api.clone()), axum::Json(large)).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let _runs = here(&api, 53, 40);
        let has = |model: &str| {
            let mut frame = api.machines.frame("local").unwrap();
            frame.models = vec![v1::Model { model: model.into(), total_bytes: 40 * GB, unique_bytes: 40 * GB, ..Default::default() }];
            api.machines.stream_test_frame("local", frame);
            api.calcifer.machine_changed();
        };
        let render = async |name: &str, unattended: bool| renders(&api, &project, json!({"names": [name], "on": ["local"], "no_enhance": true, "downloads": true, "unattended": unattended})).await;
        let failed = |name: &str| project.folder.lock().unwrap().asset(name).and_then(|held| held.failed.clone()).map(|failed| failed.error);
        let says = |name: &str| project.jobs.board().said.iter().filter(|said| said.names == [name]).map(|said| said.message.clone()).collect::<Vec<_>>();
        let waits = async |n: usize| comes(&project, "its wait", async { while held(&project).len() != n { tokio::time::sleep(Duration::from_millis(20)).await } }).await;

        // Another run uses it: it goes by itself after that.
        has("prunaai/another");
        render("Mine", false).await;
        waits(1).await;
        render("Next", true).await;
        waits(2).await;
        assert!(says("Mine")[0].ends_with("It waits, and goes on by itself once there's room."), "{:?}", says("Mine"));
        // Qwen4 never does.
        has(QWEN4);
        comes(&project, "its end", async { while failed("Next").is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        let why = failed("Next").unwrap();
        assert_eq!((&*why.code, why.message.contains("This needs 6 GB of models, and this computer has room for 3 GB. 53 GB is free, and Cozy leaves 50 GB free.")), ("machine_disk_full", true), "{why:?}");
        // Another's model is coming and has taken some of the room: nothing is decided before that's over.
        let coming = |comes: bool| {
            let mut frame = api.machines.frame("local").unwrap();
            let download = v1::Operation { id: "one".into(), kind: "download".into(), subject: "prunaai/another".into(), bytes_done: GB, bytes_total: 9 * GB, ..Default::default() };
            frame.activity = if comes { vec![download] } else { vec![] };
            api.machines.stream_test_frame("local", frame);
            api.calcifer.machine_changed();
        };
        coming(true);
        render("Script", true).await;
        waits(2).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(failed("Script").is_none(), "{:?}", failed("Script"));
        coming(false);
        comes(&project, "the script's end", async { while failed("Script").is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        // It said that it waits only while it did: one that nothing comes for ends without that.
        let waited = |name: &str| says(name).iter().filter(|said| said.contains("It waits")).count();
        assert_eq!(waited("Script"), 1);
        render("Last", true).await;
        comes(&project, "the last one's end", async { while failed("Last").is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!(waited("Last"), 0);
        // The person's still waits.
        assert_eq!((held(&project).len(), failed("Mine").is_none()), (1, true));

        // It may go to a rental too, which has no room either: as long as somebody's run goes on there, it waits.
        let on_rental = |runs: bool| {
            let mut frame = api.machines.frame("rental").unwrap();
            frame.queue = Some(if runs { vec![v1::Queued { run: "theirs".into(), function: "org/video/generate".into(), running: true, ..Default::default() }] } else { vec![] });
            frame.disk = Some(v1::Disk { total_bytes: 1000 * GB, free_bytes: 13 * GB, reserve_bytes: 10 * GB, ..Default::default() });
            api.machines.stream_test_frame("rental", frame);
            api.calcifer.machine_changed();
        };
        makes(&api, &project, "Either", "p-h3-image/generate").await;
        on_rental(true);
        renders(&api, &project, json!({"names": ["Either"], "on": ["local", "rental"], "no_enhance": true, "downloads": true, "unattended": true})).await;
        waits(2).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(failed("Either").is_none(), "{:?}", failed("Either"));
        on_rental(false);
        comes(&project, "its end with both idle", async { while failed("Either").is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        // Nor while the rental doesn't answer, and it says that it waits for it too.
        api.machines.unreachable("rental", "connection refused".into());
        makes(&api, &project, "Silent", "p-h3-image/generate").await;
        renders(&api, &project, json!({"names": ["Silent"], "on": ["local", "rental"], "no_enhance": true, "downloads": true, "unattended": true})).await;
        waits(2).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(failed("Silent").is_none(), "{:?}", failed("Silent"));
        assert!(says("Silent")[0].ends_with("It waits, and goes on by itself once there's room or rental answers."), "{:?}", says("Silent"));
        // Nor while a machine that could take it is still on its way, and goes there once it's up.
        api.calcifer.maintenance_store().put_machine(&crate::runs::tests::rented(root.path(), "late", api::calcifer::MachineState::Booting)).unwrap();
        makes(&api, &project, "Late", "p-h3-image/generate").await;
        renders(&api, &project, json!({"names": ["Late"], "on": ["local", "late"], "no_enhance": true, "downloads": true, "unattended": true})).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(failed("Late").is_none(), "{:?}", failed("Late"));
        // It answers, and with room there each goes there.
        api.machines.observe("rental", api.machines.frame("rental").unwrap());
        free(&api, 60);
        makes(&api, &project, "There", "p-h3-image/generate").await;
        renders(&api, &project, json!({"names": ["There"], "on": ["local", "rental"], "no_enhance": true, "downloads": true, "unattended": true})).await;
        goes(&project, "There").await;
        goes(&project, "Silent").await;
        assert!(failed("There").is_none_or(|why| why.code != "machine_disk_full"), "{:?}", failed("There"));
        api.down().await.unwrap();
    });
}

/// Models may take 60 GB of this computer, which has 26 of them.
async fn little(root: &std::path::Path) -> (Arc<Api>, Arc<Project>, platform::lock::Held) {
    let (api, project) = room_for_10(root).await;
    for (name, tool) in [("Shot", "minimax-h3/generate"), ("Again", "minimax-h3/generate"), ("Boat", "p-h3-image/generate")] {
        makes(&api, &project, name, tool).await;
    }
    let small = api::calcifer::ConfigSetRequest { key: "machine.models_budget".into(), value: Some("60GB".into()) };
    let _ = crate::settings::patch(State(api.clone()), axum::Json(small)).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
    let runs = here(&api, 300, 26);
    (api, project, runs)
}

/// With less than Cozy needs to run well it asks before each download, but not again for a model that comes already. A render that finds no
/// room on its rental and goes to this computer instead asks too.
#[test]
fn within_a_small_budget_each_download_is_asked_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _runs) = little(root.path()).await;
        free(&api, 10);
        renders(&api, &project, json!({"names": ["Shot"], "on": ["rental", "local"], "no_enhance": true})).await;
        assert_eq!(asks(&project, "Shot").await, ("This downloads 6 GB first (MiniMax H3). Cozy's models take 26 GB of the 60 GB they may use here.".into(), None));
        renders(&api, &project, json!({"names": ["Again"], "on": ["local"], "no_enhance": true})).await;
        assert!(asks(&project, "Again").await.0.starts_with("This downloads 6 GB first (MiniMax H3)."));
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true})).await;
        assert!(asks(&project, "Boat").await.0.starts_with("This downloads 6 GB first (P-H3-Image)."));
        agrees(&api, &project, "Shot", json!({})).await;
        goes(&project, "Shot").await;
        goes(&project, "Again").await;
        assert!(asks(&project, "Boat").await.0.starts_with("This downloads 6 GB first (P-H3-Image)."));
        api.down().await.unwrap();
    });
}

/// What's here is known here: the Hub isn't asked how large it is, nor waited for, and only a model that's missing is asked about.
#[test]
fn the_hub_is_asked_only_about_models_that_are_not_here() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = format!("http://{}", listen.local_addr().unwrap());
        let api = super::migrate_tests::build_test_api_with(root.path(), &hub, None);
        let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counts = asked.clone();
        // It knows of nothing.
        tokio::spawn(async move {
            while let Ok((mut asks, _)) = listen.accept().await {
                counts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = tokio::io::AsyncWriteExt::write_all(&mut asks, b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").await;
            }
        });
        let _runs = here(&api, 300, 80);
        let read = super::Host::new(&api).foreseen(&hub, "flux.3-klein/image", root.path(), &[]).await.unwrap_or_else(|_| panic!("it's built in"));
        let interface = read.interface();
        let image = interface.callables.iter().find(|callable| callable.name == "image").unwrap();
        let slots = image.models.iter().chain(interface.call_slots(image)).filter_map(|slot| slot.default.clone());
        let written: Vec<String> = slots.chain([crate::vlm::default_qwen4_checkpoint().to_owned()]).collect();
        let holds = |written: &[String]| {
            let mut frame = api.machines.frame("local").unwrap();
            let held = v1::Checkpoint { complete: Some(true), bytes: 5 * GB, held_bytes: 5 * GB, ..Default::default() };
            frame.models = written.iter().map(|written| v1::Model { model: written.split('@').next().unwrap().into(), checkpoints: vec![held.clone()], ..Default::default() }).collect();
            api.machines.stream_test_frame("local", frame);
        };
        let request = json!({"prompt": "A boat leaves."});
        let rewriting = crate::enhance::rewriting_ahead(&read.name, "image", &interface, &serde_json::Map::new(), false, api::canonical_prompt::EnhancerMode::Qwen4).unwrap();
        let said = async || super::downloads_here(&api, &hub, root.path(), &read, "image", Some(&request), &[], Some(&rewriting)).await;
        holds(&written);
        assert_eq!(said().await.map_err(|refused| refused.message.clone()), Ok(None));
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 0, "the Hub was asked");
        let reads = async || {
            let frame = api.machines.frame("local").unwrap();
            fit::checkpoints(&api, &hub, &read, "image", &serde_json::Map::new(), Some(&request), Some(&frame)).await;
            asked.load(std::sync::atomic::Ordering::SeqCst)
        };
        assert_eq!(reads().await, 0, "the Hub was asked");
        holds(&[]);
        assert!(reads().await > 0, "nobody asked for the models that are missing");
        // No budget is offered that couldn't be enough: the disk has no room for it.
        written.iter().for_each(|written| fit::weighs(&hub, written, 40 * GB));
        let mut frame = api.machines.frame("local").unwrap();
        frame.disk = frame.disk.map(|disk| v1::Disk { free_bytes: 104 * GB, models_bytes: 0, ..disk });
        api.machines.stream_test_frame("local", frame);
        let refused = said().await.unwrap_err();
        assert!(refused.code == "machine_disk_full" && refused.message.contains("this computer has room for 54 GB."), "{refused:?}");
        api.down().await.unwrap();
    });
}

/// The plan foresaw too little, and this computer's machine refuses the run: its box asks for what the machine said, nothing is sent before
/// that's agreed to, and one word is enough. What a terminal asked for ends instead, and its box says why.
#[test]
fn what_a_machine_would_download_unagreed_is_asked_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _runs) = little(root.path()).await;
        // It takes a call and says nothing, so what's sent there waits until the test ends it.
        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let local = api.machines.named("local").unwrap().unwrap();
        let endpoint = local.endpoint.clone().map(|endpoint| crate::store::Endpoint { address: silent.local_addr().unwrap().to_string(), ..endpoint });
        api.calcifer.maintenance_store().put_machine(&crate::store::MachineRow { endpoint, ..local }).unwrap();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = async |after: u64| {
            let newest = || store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.into_iter().next().filter(|run| run.number > after);
            comes(&project, "its run", async { while newest().is_none() { tokio::time::sleep(Duration::from_millis(5)).await } }).await;
            let run = newest().unwrap();
            assert_eq!(run.state, crate::store::State::Queued, "{:?}", run.reason);
            run
        };
        let refuses = |run: &crate::store::RunRow| {
            store.place(run.id.as_str(), "local").unwrap();
            store.mark_sent(run.id.as_str(), "local").unwrap();
            store.accept(run.id.as_str(), "local", &v1::RunState { id: run.id.to_string(), number: run.number, state: "preparing".into(), ..Default::default() }).unwrap();
            let reason = v1::Reason { code: crate::vlm::UNAGREED.into(), message: "This downloads 9 GB first.".into(), needs_bytes: 9 * GB, ..Default::default() };
            let refused = v1::Outcome { status: "failed".into(), reason: Some(reason), ..Default::default() };
            api.calcifer.publish(&run.id, store.settle(run.id.as_str(), &refused, 1).unwrap());
        };
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true})).await;
        asks(&project, "Boat").await;
        agrees(&api, &project, "Boat", json!({})).await;
        let first = sent(0).await;
        assert_eq!(first.spec.downloads.bytes, 6 * GB);
        refuses(&first);
        // Owed again, with the machine's figure.
        let asked = || project.walker.lock().unwrap().asked.values().any(|held| held.asks.bytes == 9 * GB) && project.folder.walk_now().unwrap().pending.is_empty();
        comes(&project, "its question", async { while !asked() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        let said = asks(&project, "Boat").await.0;
        assert!(said.starts_with("This downloads 9 GB first (P-H3-Image)."), "{said}");
        agrees(&api, &project, "Boat", json!({})).await;
        let second = sent(first.number).await;
        assert_eq!(second.spec.downloads.bytes, 9 * GB);
        assert_ne!(second.spec.downloads.word, first.spec.downloads.word, "it is another yes");

        renders(&api, &project, json!({"names": ["Shot"], "on": ["local"], "no_enhance": true, "downloads": true})).await;
        let third = sent(second.number).await;
        refuses(&third);
        let ended = |name: &str| project.folder.lock().unwrap().asset(name).and_then(|held| held.failed.clone()).is_some_and(|failed| failed.error.message.contains("This downloads 9 GB first.") && !failed.error.message.contains("raw prompt"));
        comes(&project, "its end", async { while !ended("Shot") { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        // So does one whose prompt's rewrite would.
        renders(&api, &project, json!({"names": ["Again"], "on": ["local"], "downloads": true})).await;
        let rewrite = sent(third.number).await;
        assert!(!rewrite.target.contains("minimax-h3"), "{}", rewrite.target);
        refuses(&rewrite);
        comes(&project, "the end of the other", async { while !ended("Again") { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        drop(silent);
        api.down().await.unwrap();
    });
}

/// Between what a person read and their press the question grew: nothing is agreed to, no budget is set, and the box asks for the new figure.
#[test]
fn a_yes_counts_only_for_what_was_shown() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _runs) = little(root.path()).await;
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true})).await;
        asks(&project, "Boat").await;
        let shown = || super::queue(&project, &project.folder.walk_now().unwrap()).into_iter().find_map(|row| row.asks).unwrap();
        let old = shown();
        assert_eq!((old.bytes, &old.models), (6 * GB, &vec!["P-H3-Image".to_owned()]));
        let key = project.walker.lock().unwrap().graph.jobs.iter().find(|job| job.asset == "Boat").unwrap().key.clone();
        super::Walk::new(&api, &project).waits_for_word(&key, "Boat", 50 * GB, &old.models, false).unwrap();
        let says = async |asks: &api::calcifer::project::Asks, budget: Option<u64>| {
            let said = json!({"bytes": asks.bytes, "models": asks.models, "budget_bytes": budget});
            super::downloads(State(api.clone()), Path((project.id.clone(), "Boat".into())), Ok(Bytes::from(said.to_string()))).await.map_err(|refused| refused.0)
        };
        let refused = says(&old, Some(200 * GB)).await.unwrap_err();
        assert_eq!((&*refused.code, &*refused.message), ("downloads_changed", "It downloads 50 GB now, not what you agreed to."));
        tokio::time::sleep(Duration::from_millis(500)).await;
        let walk = project.folder.walk_now().unwrap();
        assert!(walk.pending.values().all(|pending| pending.run == 0) && walk.walk.asks.iter().all(|ask| ask.agreed.is_empty()), "it went on with the old yes");
        assert_eq!((api.machines.models_budget(), shown().bytes), (Some(60 * GB), 50 * GB));
        // One for another model isn't one for this either.
        let other = api::calcifer::project::Asks { models: vec!["Qwen4".into()], ..shown() };
        assert_eq!(says(&other, None).await.unwrap_err().code, "downloads_changed");
        says(&shown(), None).await.unwrap();
        goes(&project, "Boat").await;
        api.down().await.unwrap();
    });
}

/// The chat of a video's box asks its person in the page before Qwen4 comes to their own computer. The message they typed goes on once they
/// agree, and by itself; a yes to another figure does nothing, and one that's stopped asks no more.
#[test]
fn a_videos_chat_asks_before_qwen4_comes_here() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        makes(&api, &project, "Movie", "minimax-h3/generate").await;
        let _runs = here(&api, 300, 0);
        let frame = api.machines.frame("local").unwrap();
        crate::runs::tests::up(&api, root.path(), "local");
        api.machines.stream_test_frame("local", frame);
        let routes = super::routes(&api).with_state(api.clone());
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}/assets/Movie", listen.local_addr().unwrap(), project.id);
        tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        let post = |what: &str, body: Value| {
            let sent = reqwest::Client::new().post(format!("{at}/{what}")).json(&body).send();
            async move { let said = sent.await.unwrap(); (said.status().as_u16(), said.json::<Value>().await.unwrap_or_default()) }
        };
        let thread = async || reqwest::get(format!("{at}/director")).await.unwrap().json::<Value>().await.unwrap();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        // The `n`th question to Qwen4, once this computer's machine has it.
        let asked = async |n: usize| loop {
            let runs = store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0;
            if runs.len() == n && runs[0].state == crate::store::State::Accepted { break runs.into_iter().next().unwrap() }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let refuses = |run: &crate::store::RunRow| {
            let reason = v1::Reason { code: crate::vlm::UNAGREED.into(), message: "This downloads 37 GB first.".into(), needs_bytes: 37 * GB, ..Default::default() };
            let refused = v1::Outcome { status: "failed".into(), reason: Some(reason), ..Default::default() };
            api.calcifer.publish(&run.id, store.settle(run.id.as_str(), &refused, 1).unwrap());
        };
        let asks = async || loop {
            let said = thread().await;
            if said["asks"].is_object() { break said["asks"].clone() }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let says = json!({"message": "Make it rain.", "on": ["local"]});
        use api::calcifer::project::DirectorNow::{Asks, Begun};
        let shows = async || super::model::of(&api, &project).await.unwrap().state(&project, true).assets.into_iter().find(|row| row.name == "Movie").unwrap().director;

        let going = tokio::spawn(post("director", says.clone()));
        let first = comes(&project, "its question to Qwen4", asked(1)).await;
        assert_eq!(first.spec.downloads.bytes, 0);
        refuses(&first);
        let shown = comes(&project, "what it asks", asks()).await;
        assert_eq!((shown["bytes"].as_u64(), &shown["models"], shown["budget"]["offered_bytes"].as_u64()), (Some(37 * GB), &json!(["Qwen4"]), Some(100 * GB)), "{shown}");
        assert_eq!(shows().await, Some(Asks));
        let (status, refused) = post("downloads", json!({"bytes": 6 * GB, "models": ["Qwen4"], "budget_bytes": 100 * GB})).await;
        assert_eq!((status, refused["error"]["code"].as_str(), api.machines.models_budget()), (409, Some("downloads_changed"), None), "{refused}");
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.len(), 1, "it went on without a word");
        assert_eq!(post("downloads", json!({"bytes": shown["bytes"], "models": shown["models"], "budget_bytes": 100 * GB})).await.0, 204);
        let second = comes(&project, "its question again", asked(2)).await;
        assert_eq!(second.spec.downloads.bytes, 37 * GB);
        assert!(thread().await["asks"].is_null() && shows().await == Some(Begun), "it still asks");
        api.calcifer.ended_here(&second.id, Ok(json!({"text": "It rains now."})));
        let (status, answer) = comes(&project, "its answer", going).await.unwrap();
        assert_eq!((status, answer["turn"]["answer_text"].as_str()), (200, Some("It rains now.")), "{answer}");

        // Stopped while it asks.
        let small = api::calcifer::ConfigSetRequest { key: "machine.models_budget".into(), value: Some("60GB".into()) };
        let _ = crate::settings::patch(State(api.clone()), axum::Json(small)).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let going = tokio::spawn(post("director", says));
        refuses(&comes(&project, "its next question", asked(3)).await);
        assert!(comes(&project, "what it asks next", asks()).await["budget"].is_null());
        // More for Cozy's models, with nothing that was shown, answers no question and is refused for none.
        assert_eq!(post("downloads", json!({"budget_bytes": 80 * GB})).await.0, 204);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!((api.machines.models_budget(), store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.len()), (Some(80 * GB), 3));
        assert!(thread().await["asks"].is_object(), "it took that for a yes");
        assert_eq!(post("director/stop", json!({})).await.0, 200);
        comes(&project, "its end", going).await.unwrap();
        assert!(thread().await["asks"].is_null() && project.director_asks.lock().unwrap().is_empty() && shows().await == Some(Begun), "it asks on");
        api.down().await.unwrap();
    });
}

/// A yes to the model that rewrites a prompt, or that Auto chooses with, is none to the model of the render it's for. Once more has to be
/// asked for on the way, what was agreed to before is used up.
#[test]
fn a_yes_holds_for_what_it_was_given_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _runs) = little(root.path()).await;
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true})).await;
        asks(&project, "Boat").await;
        let walk = super::Walk::new(&api, &project);
        let key = project.walker.lock().unwrap().graph.jobs.iter().find(|job| job.asset == "Boat").unwrap().key.clone();
        let may = || [true, false].map(|on_its_way| walk.may_download(&key, on_its_way).bytes / GB);
        walk.waits_for_word(&key, "Boat", 37 * GB, &[], true).unwrap();
        assert_eq!(may(), [0, 0]);
        agrees(&api, &project, "Boat", json!({})).await;
        assert_eq!(may(), [37, 0]);
        // The walk clears what was answered, and would clear a question that comes meanwhile with it.
        let cleared = async { while !project.walker.lock().unwrap().asked.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } };
        comes(&project, "its next turn", cleared).await;
        walk.waits_for_word(&key, "Boat", 50 * GB, &[], false).unwrap();
        agrees(&api, &project, "Boat", json!({})).await;
        assert_eq!(may(), [37, 50]);
        walk.waits_for_word(&key, "Boat", 40 * GB, &[], true).unwrap();
        assert_eq!(may(), [0, 0]);
        api.down().await.unwrap();
    });
}

/// A terminal goes on within a small budget, and says before the first byte what it downloads.
#[test]
fn a_terminal_says_what_it_downloads_within_a_small_budget() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _runs) = little(root.path()).await;
        renders(&api, &project, json!({"names": ["Boat"], "on": ["local"], "no_enhance": true, "downloads": true})).await;
        let said = |project: &Project| project.jobs.board().said.iter().any(|said| said.message.starts_with("Boat: This downloads 6 GB first (P-H3-Image)."));
        comes(&project, "what it downloads", async { while !said(&project) { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        goes(&project, "Boat").await;
        api.down().await.unwrap();
    });
}

/// The rental has room for its model only if its own text encoder went, which the run holds there. It waits, and isn't sent, refused and
/// sent again without end. Once another model can go it's sent.
#[test]
fn a_model_that_a_render_reads_makes_no_room_for_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        let interface = api::builtins::find("flux-3-klein").unwrap().interface();
        let image = interface.callables.iter().find(|callable| callable.name == "image").unwrap();
        let slots = || image.models.iter().chain(interface.call_slots(image));
        for slot in slots() {
            let size = match slot.param.as_str() { "model" => 11, "text_encoder" => 5, _ => continue };
            fit::weighs(&api.machines.hubs.default_origin(), slot.default.as_deref().unwrap_or_default(), size * GB);
        }
        let reads = slots().find(|slot| slot.param == "text_encoder").unwrap().default.clone().unwrap();
        // 13 GB of room with the 5 GB of `goes` that can go.
        let holds = |goes: &str| {
            let mut frame = api.machines.frame("rental").unwrap();
            let model = |written: &str| {
                let going_bytes = if written == goes { 5 * GB } else { 0 };
                let held = v1::Checkpoint { tree: format!("sha256:{written}"), manifest: format!("sha256:of {written}"), role: "model".into(), bytes: 5 * GB, held_bytes: 5 * GB, going_bytes, ..Default::default() };
                v1::Model { model: written.split('@').next().unwrap().into(), checkpoints: vec![held], ..Default::default() }
            };
            frame.models = [reads.as_str(), "org/another@1.0.0"].map(model).into();
            frame.disk = Some(v1::Disk { total_bytes: 500 * GB, free_bytes: 58 * GB, reserve_bytes: 50 * GB, reclaimable_bytes: 5 * GB, ..Default::default() });
            api.machines.stream_test_frame("rental", frame);
            api.calcifer.machine_changed();
        };
        holds(&reads);
        makes(&api, &project, "Still", "flux.3-klein/image").await;
        renders(&api, &project, json!({"names": ["Still"], "on": ["rental"], "no_enhance": true})).await;
        let waits = async {
            while held(&project).is_empty() {
                assert!(project.folder.walk_now().unwrap().pending.values().all(|pending| pending.run == 0), "it was sent");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        comes(&project, "its wait for room", waits).await;
        assert_eq!(held(&project), ["This needs 11 GB of models, and rental has room for 8 GB."]);
        holds("org/another@1.0.0");
        comes(&project, "its run", plain_tests::first_run(&api, &project)).await;
        api.down().await.unwrap();
    });
}

/// It goes as soon as Settings say that nothing rewrites prompts.
#[test]
fn a_render_that_waits_for_its_rewriter_goes_once_settings_turn_it_off() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = waits_for_its_rewriter(root.path()).await;
        let off = api::calcifer::ConfigSetRequest { key: "calcifer.prompt_enhancer".into(), value: Some("off".into()) };
        let _ = crate::settings::patch(State(api.clone()), axum::Json(off)).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        let (target, _) = soon(plain_tests::first_run(&api, &project)).await;
        assert!(target.contains("minimax-h3"), "{target}");
        api.down().await.unwrap();
    });
}

/// While it waits it downloads nothing, so another box has the room for its own models, though not for both boxes'.
#[test]
fn a_render_that_waits_for_its_rewriter_holds_up_no_other() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = waits_for_its_rewriter(root.path()).await;
        renders(&api, &project, json!({"names": ["Boat"], "on": ["rental"], "no_enhance": true})).await;
        let goes = async {
            tokio::select! {
                (target, _) = plain_tests::first_run(&api, &project) => target,
                () = async { while held(&project).len() < 2 { tokio::time::sleep(Duration::from_millis(20)).await } } => panic!("it waits too: {:?}", held(&project)),
            }
        };
        let target = soon(goes).await;
        assert!(target.contains("p-h3-image"), "{target}");
        // The other's models take 6 GB of the room, and it says so once they're coming.
        let still = held(&project);
        assert!(matches!(&still[..], [why] if why == REWRITER_WAITS || *why == REWRITER_WAITS.replace("10 GB", "4 GB")), "{still:?}");
        api.down().await.unwrap();
    });
}

/// A render that has no room goes to a machine that's rented for it, and that never comes up (cl-1799). Neither it nor its prompt's
/// rewrite is left in Calcifer's queue without a word: it waits as it did before, its box says what became of the machine, and it's sent
/// once there's room.
#[test]
fn a_render_whose_rental_never_came_waits_as_before() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = waits_for_its_rewriter(root.path()).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let went = |target: &str, machine: &str| {
            let rows = store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0;
            rows.iter().any(|run| run.target.contains(target) && run.machine.as_deref() == Some(machine))
        };
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(120), waited).await.unwrap_or_else(|_| {
                let runs = store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0;
                let runs: Vec<_> = runs.into_iter().map(|run| (run.target, run.machine, run.state, run.reason)).collect();
                panic!("never: {what}; {:?}, {runs:?}", held(&project))
            });
        };
        // A rental with room, which nobody ever reached.
        let reached_by_nobody = |name: &str, n: u8| {
            rental(&api, name, n, Some(1 << 40));
            let state = rusqlite::Connection::open(api.machines.hubs.home().calcifer().join("state.db")).unwrap();
            assert_eq!(state.execute("UPDATE machines SET served = 0 WHERE name = ?1", [name]).unwrap(), 1);
        };
        let missed = |name: &str| super::queue(&project, &project.folder.walk_now().unwrap()).into_iter().find(|row| row.name == name).and_then(|row| row.no_room?.missed);
        // The machine a run was just sent to ends, and its place in the queue is looked at before it's noted who asked for it.
        let looks = tokio::spawn(api.machines.clone().place_runs());
        let ends = async |name: &str, taken: Vec<(api::ids::RunId, api::calcifer::Event)>| {
            let mut heard = api.calcifer.subscribe();
            api.calcifer.machine_ended(name, "no rtx-a4000 x1 is on sale from any provider").unwrap();
            for (run, event) in taken { api.calcifer.publish(&run, vec![event]); }
            let left = async { while !matches!(heard.recv().await.unwrap().1, api::calcifer::Event::Waiting { reason, .. } if reason.contains("it on a new rental")) {} };
            tokio::time::timeout(Duration::from_secs(60), left).await.unwrap_or_else(|_| panic!("nobody looked for {name}"));
            // And again for each event it still had: none is left to make it look once it's noted.
            tokio::time::sleep(Duration::from_millis(500)).await;
        };
        // One that had served and stops: its prompt's rewrite is lost there, and the render isn't sent as it was typed.
        rental(&api, "served", 5, Some(1 << 40));
        project.folder.set_machines(&["rental".into(), "served".into()]).unwrap();
        api.calcifer.machine_changed();
        until("its rewrite goes to the one that serves", &|| went("prompt-enhancer/enhance", "served")).await;
        api.calcifer.machine_ended("served", "its provider stopped it").unwrap();
        until("it waits for room for its rewriter again", &|| held(&project) == [REWRITER_WAITS]).await;
        assert!(missed("Shot").is_none() && !went("minimax-h3", "rental"));
        for (n, target, name) in [(2, "prompt-enhancer/enhance", "for-the-rewrite"), (3, "minimax-h3", "for-the-render")] {
            if n == 3 {
                free(&api, 52);
                super::as_written(State(api.clone()), Path((project.id.clone(), "Shot".into()))).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
                until("its own model has no room", &|| held(&project) == ["This needs 6 GB of models, and rental has room for 2 GB."]).await;
            }
            let (waits, unnoted) = (held(&project), api.calcifer.unnoted.lock().await);
            reached_by_nobody(name, n);
            project.folder.set_machines(&["rental".into(), name.into()]).unwrap();
            api.calcifer.machine_changed();
            until("it goes to the new one", &|| went(target, name)).await;
            assert_eq!((missed("Shot"), held(&project).len()), (None, 0));
            // A run's own driver can put it back before the machine's end gets to it.
            let taken = if n == 2 { store.requeue_machine(name, "it ended", &|_| None).unwrap() } else { vec![] };
            assert_eq!(taken.is_empty(), n != 2);
            let back = taken.first().map(|(run, _)| run.clone());
            ends(name, taken).await;
            // Nobody has noted yet where it was to go, and its machine isn't on it any more.
            if let Some(back) = back.map(|run| api.calcifer.run_now(&run).unwrap()) {
                assert!(api.machines.never_came(&back).is_some(), "which rental it was is forgotten");
                assert_eq!(back.placed, None, "no plan sent it there");
            }
            drop(unnoted);
            until("it waits as before", &|| missed("Shot").is_some()).await;
            assert_eq!(missed("Shot").unwrap().line, "The new rental didn't come up: no rtx-a4000 x1 is on sale from any provider.");
            assert_eq!(held(&project), waits);
            if n == 3 {
                let rows = store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0;
                let sent = rows.iter().find(|row| row.target.contains(target)).unwrap();
                assert_eq!(api.calcifer.run_now(&sent.id).unwrap().placed.map(|placed| placed.machine).as_deref(), Some(name), "its plan's choice, written after it came back");
            }
            assert!(project.jobs.board().ended.is_none() && project.folder.lock().unwrap().asset("Shot").is_none_or(|shot| shot.versions.is_empty()), "no take failed");
        }
        // One that was asked on the new machine alone waits as well, for any machine. This computer is one now, but has no GPU: the rental's room is what's said.
        let unnoted = api.calcifer.unnoted.lock().await;
        reached_by_nobody("for-boat-alone", 4);
        renders(&api, &project, json!({"names": ["Boat"], "on": ["for-boat-alone"], "no_enhance": true})).await;
        until("it goes there", &|| went("p-h3-image", "for-boat-alone")).await;
        ends("for-boat-alone", vec![]).await;
        drop(unnoted);
        until("it waits too", &|| held(&project).len() == 2 && missed("Boat").is_some()).await;
        assert_eq!(missed("Boat").unwrap().line, "The new rental didn't come up: no rtx-a4000 x1 is on sale from any provider.");
        assert_eq!(held(&project)[1], "This needs 6 GB of models, and rental has room for 2 GB.");
        free(&api, 60);
        until("it's sent once there's room", &|| went("minimax-h3", "rental")).await;
        assert!(missed("Shot").is_none());
        looks.abort();
        api.down().await.unwrap();
    });
}

/// A render waits for room on the machine its person named, though another has it (cl-1861). Once that machine has ended, it goes to the other
/// (cl-920), and says so.
#[test]
fn a_render_whose_named_machine_ends_while_it_waits_goes_to_another() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        makes(&api, &project, "Boat", "p-h3-image/generate").await;
        rental(&api, "full", 2, Some(1 << 40));
        free_on(&api, "full", 52);
        renders(&api, &project, json!({"names": ["Boat"], "on": ["full"], "no_enhance": true})).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        // Asked again, with room on the other: it stays.
        api.calcifer.machine_changed();
        tokio::time::sleep(Duration::from_secs(1)).await;
        let sent = || project.folder.walk_now().unwrap().pending.values().map(|pending| pending.run).find(|run| *run > 0);
        assert_eq!((held(&project).len(), sent()), (1, None));

        api.calcifer.machine_ended("full", "its provider took it back").unwrap();
        soon(async { while sent().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        assert_eq!(store.run_by_number(sent().unwrap()).unwrap().unwrap().machine.as_deref(), Some("rental"));
        let said = project.jobs.board().said;
        assert!(said.iter().any(|said| said.message.starts_with("full has ended. Cozy will send this render to ")), "{said:?}");
        api.down().await.unwrap();
    });
}

/// Cozy is closed, and the rental that a render was sent to ends. Once the project is open again the render comes back, its box says why, and
/// it's sent once there's room (cl-1830): whether the queue is looked at before its walk goes on, or after (cl-1799).
#[test]
fn a_render_whose_rental_ended_while_cozy_was_closed_comes_back() {
    deep(async {
        for looked_at_first in [false, true] { comes_back_after_a_restart(looked_at_first).await; }
    });
}

async fn comes_back_after_a_restart(looked_at_first: bool) {
    let root = tempfile::tempdir().unwrap();
    let (api, project) = room_for_10(root.path()).await;
    makes(&api, &project, "Boat", "p-h3-image/generate").await;
    project.folder.set_machines(&["full".into()]).unwrap();
    rental(&api, "gone", 2, Some(1 << 40));
    renders(&api, &project, json!({"names": ["Boat"], "on": ["gone"], "no_enhance": true})).await;
    let sent = async { while !project.folder.walk_now().unwrap().pending.values().any(|sent| sent.run > 0) { tokio::time::sleep(Duration::from_millis(20)).await } };
    tokio::time::timeout(Duration::from_secs(60), sent).await.expect("it isn't sent");
    let dir = project.folder.dir.clone();
    api.down().await.unwrap();
    drop((api, project));

    let api = build_test_api(root.path());
    // One that Cozy didn't know as it started, or it would be asked how it is.
    rental(&api, "full", 3, Some(1 << 40));
    free_on(&api, "full", 52);
    // Nobody ever reached it: it has an address here only so that the render was sent.
    let state = rusqlite::Connection::open(api.machines.hubs.home().calcifer().join("state.db")).unwrap();
    assert_eq!(state.execute("UPDATE machines SET served = 0 WHERE name = 'gone'", []).unwrap(), 1);
    api.calcifer.machine_ended("gone", "no rtx-a4000 x1 is on sale from any provider").unwrap();
    let mut heard = api.calcifer.subscribe();
    let project = api.projects.open(&api, &dir).unwrap();
    let store = super::journal::RunOwner::of(&project, &api.calcifer).store().unwrap();
    api.calcifer.attach_project(&store).unwrap();
    if !looked_at_first { super::take_up(&api, &store).unwrap(); }
    let looks = tokio::spawn(api.machines.clone().place_runs());
    if looked_at_first {
        let left = async { while !matches!(heard.recv().await.unwrap().1, api::calcifer::Event::Waiting { reason, .. } if reason.contains("it on a new rental")) {} };
        tokio::time::timeout(Duration::from_secs(60), left).await.expect("nobody looked");
        // And again for each event the loop still had: none is left to make it look.
        tokio::time::sleep(Duration::from_millis(500)).await;
        super::take_up(&api, &store).unwrap();
    }
    let line = || super::queue(&project, &project.folder.walk_now().unwrap()).into_iter().find(|row| row.name == "Boat")
        .and_then(|row| row.no_machine.map(|held| held.line).or_else(|| Some(row.no_room?.missed?.line)));
    let back = async { while line().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } };
    if tokio::time::timeout(Duration::from_secs(60), back).await.is_err() {
        let rows = store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0;
        let rows: Vec<_> = rows.into_iter().map(|run| (run.target, run.machine, run.state, run.reason)).collect();
        panic!("it isn't back ({looked_at_first}): {rows:?}, {:?}", super::queue(&project, &project.folder.walk_now().unwrap()))
    }
    assert!(line().unwrap().starts_with("The new rental didn't come up: no rtx-a4000 x1 is on sale from any provider."), "{:?}", line());
    free_on(&api, "full", 60);
    let goes_on = async { while !store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0.iter().any(|run| run.machine.as_deref() == Some("full")) { tokio::time::sleep(Duration::from_millis(20)).await } };
    tokio::time::timeout(Duration::from_secs(60), goes_on).await.expect("it isn't sent again");
    looks.abort();
    api.down().await.unwrap();
}

/// A panic in a project's walk ends that walk, and not the project (cl-1830): it's said, and the next render goes, with what the walk owed.
#[test]
fn a_walk_that_panics_ends_and_its_project_goes_on() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        free(&api, 52);
        for name in ["Boat", "Buoy"] { makes(&api, &project, name, "p-h3-image/generate").await; }
        project.folder.set_machines(&["rental".into()]).unwrap();
        renders(&api, &project, json!({"names": ["Boat"], "on": [], "no_enhance": true})).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;

        breaks_its_walk(&api, &project).await;
        free(&api, 60);
        renders(&api, &project, json!({"names": ["Buoy"], "on": [], "no_enhance": true})).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = || store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0.len();
        tokio::time::timeout(Duration::from_secs(60), async { while sent() < 2 { tokio::time::sleep(Duration::from_millis(20)).await } }).await.expect("the two aren't sent");
        api.down().await.unwrap();
    });
}

/// Boat's render waits, Ship is deleted, and Boat is called Ship (cl-1833): it's made with its own words, not the deleted box's, also if Cozy is
/// restarted meanwhile.
#[test]
fn a_render_keeps_its_words_as_its_box_takes_a_deleted_ones_name() {
    for restarted in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let at = root.path().to_owned();
        deep(async move {
            let (api, project) = room_for_10(&at).await;
            free(&api, 52);
            for (name, prompt) in [("Boat", "A rowing boat on a lake."), ("Ship", "A steamer at sea.")] {
                let made = json!({"name": name, "exact": true, "tool": "p-h3-image/generate", "fields": {"prompt": prompt}});
                let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
            }
            project.folder.set_machines(&["rental".into()]).unwrap();
            renders(&api, &project, json!({"names": ["Boat"], "on": [], "no_enhance": true})).await;
            soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
            assets::deleted(&api, &project, &project.id, "Ship").map_err(|refused| refused.0).unwrap();
            super::rename_now(&project, &project.id, super::Rename { from: "Boat".into(), to: "Ship".into() }).map_err(|refused| refused.0).unwrap();
            if restarted {
                // It would be waited for: nobody answers there.
                api.calcifer.machine_ended("rental", "its provider stopped it").unwrap();
            } else {
                free(&api, 60);
                is_the_rowing_boat(&api, &project).await;
            }
            chat_fit_tests::exits(&api).await;
        });
        if !restarted { continue }
        // A Cozy of its own, as the first one's process has ended.
        let at = root.path().to_owned();
        deep(async move {
            let api = build_test_api(&at);
            let project = api.projects.open(&api, &at.join("project")).unwrap();
            // One that Cozy didn't know as it started, or it would be asked how it is.
            rental(&api, "roomy", 6, Some(1 << 40));
            free_on(&api, "roomy", 60);
            project.folder.set_machines(&["roomy".into()]).unwrap();
            let store = super::journal::RunOwner::of(&project, &api.calcifer).store().unwrap();
            api.calcifer.attach_project(&store).unwrap();
            super::take_up(&api, &store).unwrap();
            is_the_rowing_boat(&api, &project).await;
            api.down().await.unwrap();
        });
    }
}

/// Cozy exits while a render waits for room (cl-1833): its walk goes no further, though there's room before the process has ended, and the render
/// is still owed.
#[test]
fn a_walk_stops_as_cozy_exits() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        free(&api, 52);
        makes(&api, &project, "Boat", "p-h3-image/generate").await;
        project.folder.set_machines(&["rental".into()]).unwrap();
        renders(&api, &project, json!({"names": ["Boat"], "on": [], "no_enhance": true})).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        chat_fit_tests::exits(&api).await;
        free(&api, 60);
        tokio::time::sleep(Duration::from_secs(3)).await;
        let walk = project.folder.walk_now().unwrap();
        assert!(walk.pending.is_empty() && walk.walk.asks.iter().map(|ask| ask.takes.len()).sum::<usize>() == 1, "{:?}, {:?}", walk.pending.keys(), walk.walk.asks);
    });
}

/// `project`'s render is made, with Boat's words.
async fn is_the_rowing_boat(api: &Arc<Api>, project: &Project) {
    let sent = tokio::time::timeout(Duration::from_secs(60), plain_tests::first_run(api, project)).await;
    let (_, payload) = sent.unwrap_or_else(|_| {
        let walk = project.folder.walk_now().unwrap();
        panic!("it isn't made; {:?}; {:?}", super::queue(project, &walk), walk.walk.asks)
    });
    assert!(payload.to_string().contains("rowing boat"), "{payload}");
}

/// A walk ended with an error, and a box whose render it still owed is renamed before the next Render (cl-1833): it's made all the same. One left
/// under a name its words don't have, as Cozy did until then, says so.
#[test]
fn a_render_owed_while_no_walk_goes_follows_its_boxs_name() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        free(&api, 52);
        for name in ["Boat", "Buoy"] { makes(&api, &project, name, "p-h3-image/generate").await; }
        project.folder.set_machines(&["rental".into()]).unwrap();
        renders(&api, &project, json!({"names": ["Boat"], "on": [], "no_enhance": true})).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        breaks_its_walk(&api, &project).await;
        super::rename_now(&project, &project.id, super::Rename { from: "Boat".into(), to: "Skiff".into() }).map_err(|refused| refused.0).unwrap();

        makes(&api, &project, "Raft", "p-h3-image/generate").await;
        project.folder.update_walk(|walk| {
            let takes = &mut walk.walk.asks[0].takes;
            takes.push(super::folder::Take { key: super::new_key(), asset: "Raft".into(), ..takes[0].clone() });
        }).unwrap();

        free(&api, 60);
        renders(&api, &project, json!({"names": ["Buoy"], "on": [], "no_enhance": true})).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = || store.runs(&crate::store::RunFilter { limit: 9, ..Default::default() }).unwrap().0.len();
        tokio::time::timeout(Duration::from_secs(60), async { while sent() < 2 { tokio::time::sleep(Duration::from_millis(20)).await } }).await.expect("only one is made");
        let lock = project.folder.lock().unwrap();
        assert_eq!(lock.asset("Raft").and_then(|held| held.failed.as_ref()).map(|failed| failed.error.code.as_str()), Some("render_placeless"));
        api.down().await.unwrap();
    });
}

/// `project`'s walk, which owes something, ends with an error: a job whose place isn't there makes it panic (cl-1830).
async fn breaks_its_walk(api: &Arc<Api>, project: &Project) {
    let ask = project.folder.walk_now().unwrap().walk.asks[0].id.clone();
    {
        let mut walker = project.walker.lock().unwrap();
        let id = walker.graph.adopt(&ask, "of a box that isn't there", "Boat", Some(1_000), &Default::default(), false);
        assert!(walker.graph.put_back(id));
    }
    api.calcifer.machine_changed();
    let ended = || project.jobs.board().ended.and_then(|ended| ended.error);
    tokio::time::timeout(Duration::from_secs(60), async { while ended().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await.expect("it goes on as if nothing were");
    assert_eq!(ended().unwrap().code, "walk_panicked");
    assert!(!*project.walking.lock().unwrap() && project.walker.lock().is_ok());
}

/// A prompt's rewrite that is lost again and again isn't asked without end (cl-1799). Its machine stays, and only its engine starts anew each
/// time: the render goes on with the prompt as it was typed. It comes back though no rental failed to come: the render ends, and says why.
#[test]
fn a_rewrite_that_is_lost_each_time_is_not_asked_without_end() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = waits_for_its_rewriter(root.path()).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let runs = |target: &str| {
            let (rows, ..) = store.runs(&crate::store::RunFilter { limit: 20, ..Default::default() }).unwrap();
            rows.into_iter().filter(|run| run.target.contains(target)).collect::<Vec<_>>()
        };
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async {
                while !is() {
                    api.machines.place_unplaced().await;
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            tokio::time::timeout(Duration::from_secs(120), waited).await.unwrap_or_else(|_| {
                let runs: Vec<_> = runs("").into_iter().map(|run| (run.target, run.machine, run.state, run.attempt, run.reason)).collect();
                panic!("never: {what}; {:?}, {runs:?}", held(&project))
            });
        };
        // The one rewrite that's under way, once it's on the machine that stays.
        let on_it = || runs("prompt-enhancer/enhance").into_iter().find(|run| run.state != crate::store::State::Settled && run.machine.as_deref() == Some("stays"));
        rental(&api, "stays", 5, Some(1 << 40));
        project.folder.set_machines(&["rental".into(), "stays".into()]).unwrap();
        api.calcifer.machine_changed();
        let begun = v1::RunState { number: 7, state: "running".into(), started_at_ms: crate::store::now_ms() as u64, ..Default::default() };
        until("it goes as it was typed", &|| {
            if let Some(run) = on_it() {
                store.mark_sent(run.id.as_str(), "stays").unwrap();
                if matches!(store.accept(run.id.as_str(), "stays", &begun).unwrap(), crate::store::Acceptance::Fresh(_)) {
                    api.calcifer.requeue(&run.id, "stays has no record of it", false);
                }
            }
            !runs("minimax-h3").is_empty()
        }).await;
        assert_eq!(runs("prompt-enhancer/enhance").len(), 1);

        renders(&api, &project, json!({"names": ["Boat"], "on": []})).await;
        for asked in 0..=super::PLACED_AGAIN {
            until(&format!("Boat's rewrite is asked again, {asked}"), &|| on_it().is_some()).await;
            let back = v1::Reason { code: super::UNSENT.into(), message: "No machine can take it.".into(), ..Default::default() };
            api.calcifer.fail(&on_it().unwrap().id, back).unwrap();
        }
        let failed = || project.folder.lock().unwrap().asset("Boat").and_then(|boat| boat.failed.clone());
        until("the render ends", &|| failed().is_some()).await;
        let error = failed().unwrap().error;
        assert_eq!((error.message.as_str(), error.remedy.as_deref()), ("The prompt couldn't be rewritten.", Some("No machine can take it.")));
        assert_eq!((runs("prompt-enhancer/enhance").len(), runs("p-h3-image").len()), (2 + super::PLACED_AGAIN as usize, 0));
        api.down().await.unwrap();
    });
}

/// Twice no usable answer (cl-1819): Ideogram reads its prompt in a form of its own, so nothing is sent to it and the box says why, until its
/// person has the words sent as they are. Klein reads plain words, and goes on with theirs.
#[test]
fn a_prompt_that_isnt_in_its_models_form_isnt_sent() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        rental(&api, "stays", 5, Some(1 << 40));
        project.folder.set_machines(&["stays".into()]).unwrap();
        for (name, tool) in [("Poster", "ideogram-4-6/generate"), ("Moth", "flux.3-klein/image")] { makes(&api, &project, name, tool).await; }
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let runs = |target: &str| {
            let (rows, ..) = store.runs(&crate::store::RunFilter { limit: 20, ..Default::default() }).unwrap();
            rows.into_iter().filter(|run| run.target.contains(target)).collect::<Vec<_>>()
        };
        let until = async |what: &str, is: &(dyn Fn() -> bool + Sync)| {
            let waited = async { while !is() { tokio::time::sleep(Duration::from_millis(20)).await } };
            tokio::time::timeout(Duration::from_secs(60), waited).await.unwrap_or_else(|_| panic!("never: {what}; {:?}", project.jobs.board()));
        };
        let why = "Qwen-4 gave no usable answer, twice: it only repeats the request.";
        for (at, name) in ["Poster", "Moth"].into_iter().enumerate() {
            renders(&api, &project, json!({"names": [name], "on": []})).await;
            until("its prompt is to be rewritten", &|| runs("prompt-enhancer/enhance").len() == at + 1).await;
            let asked = runs("prompt-enhancer/enhance").into_iter().find(|run| run.state != crate::store::State::Settled).unwrap();
            if name == "Poster" {
                // Its box gets the name of one that's gone while its prompt is rewritten (cl-1833).
                makes(&api, &project, "Banner", "flux.3-klein/image").await;
                super::assets::deleted(&api, &project, &project.id, "Banner").map_err(|refused| refused.0).unwrap();
                let walking = project.walking.lock().unwrap();
                super::renamed_under(&project, &project.id, super::Rename { from: "Poster".into(), to: "Banner".into() }, *walking).map_err(|refused| refused.0).unwrap();
            }
            api.calcifer.fail(&asked.id, v1::Reason { code: "request_refused".into(), message: why.into(), ..Default::default() }).unwrap();
            match name {
                "Poster" => until("the render ends", &|| project.folder.lock().unwrap().asset("Banner").is_some_and(|held| held.failed.is_some())).await,
                _ => until("it goes as it was typed", &|| runs("flux.3-klein").len() == 1).await,
            }
        }
        let error = project.folder.lock().unwrap().asset("Banner").unwrap().failed.clone().unwrap().error;
        assert_eq!((&*error.code, &*error.message, error.remedy.as_deref()), ("prompt_unwritten", "The prompt couldn't be rewritten for Ideogram 4.6.", Some(why)));
        assert!(runs("ideogram").is_empty());
        let boxed = project.folder.node_snapshot().unwrap();
        assert!(!format!("{:?}", boxed.written.get("Banner")).contains("rewriter_label"), "nothing is kept as its rewrite");

        // Retry: by the same seed it'd get the same answer again.
        let seed = |run: &crate::store::RunRow| serde_json::from_str::<Value>(run.spec.payload.as_ref().unwrap().get()).unwrap()["seed"].as_u64();
        assert_eq!(runs("prompt-enhancer/enhance").iter().map(seed).collect::<Vec<_>>(), [None, None]);
        // The board begins anew with each walk: the first failure may be on it still, or not.
        let failed = || project.jobs.board().jobs.into_iter().filter(|job| job.asset == "Banner" && job.error.is_some()).map(|job| job.id).collect::<Vec<_>>();
        let before = failed();
        renders(&api, &project, json!({"names": ["Banner"], "on": []})).await;
        until("it's asked again", &|| runs("prompt-enhancer/enhance").len() == 3).await;
        let again = runs("prompt-enhancer/enhance").into_iter().find(|run| run.state != crate::store::State::Settled).unwrap();
        assert!(seed(&again).is_some_and(|seed| seed > 1), "{:?}", seed(&again));
        api.calcifer.fail(&again.id, v1::Reason { code: "request_refused".into(), message: why.into(), ..Default::default() }).unwrap();
        until("that render ends", &|| failed().iter().any(|id| !before.contains(id))).await;

        renders(&api, &project, json!({"names": ["Banner"], "on": [], "no_enhance": true})).await;
        until("the typed words are sent", &|| runs("ideogram").len() == 1).await;
        assert_eq!(runs("prompt-enhancer/enhance").len(), 3);
        api.down().await.unwrap();
    });
}

/// A shot longer than H3 makes in one go needs Qwen4 as well, on its own machine, to divide its words. It waits for room for both together,
/// says so, and can't go with its words as they are. One whose words are divided on its timeline needs no Qwen4, and goes meanwhile.
#[test]
fn a_long_shot_waits_for_room_for_what_divides_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        for name in ["Long", "Cut"] {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A cat walks for half a minute.", "duration_s": 30}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let segments: Vec<Value> = [0, 243, 481, 720].windows(2).map(|at| json!({"start": at[0], "end": at[1], "prompt": "It walks", "ends": "It stands"})).collect();
        let shot = json!({"id": "a", "start": 0, "end": 720, "cut": true, "prompt": "A cat walks.", "same": {"look": "Anime"}, "segments": segments});
        let timeline = json!({"fields": {"video_timeline": {"version": 1, "frames": 720, "fps": {"num": 24, "den": 1}, "generate": [shot]}}});
        assets::patch(State(api.clone()), Path((project.id.clone(), "Cut".into())), Ok(Bytes::from(timeline.to_string()))).await.map(drop).unwrap_or_else(|refused| panic!("{:?}", refused.0));

        let waits = |room: u32| [format!("This needs 43 GB of models, Qwen4 among them, and rental has room for {room} GB.")];
        renders(&api, &project, json!({"names": ["Long"], "on": ["rental"]})).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!(held(&project), waits(10));
        let queued = super::queue(&project, &project.folder.walk_now().unwrap()).remove(0).no_room.unwrap();
        assert!(queued.rewriter.is_none() && queued.detail.contains("would happen again in each of them"), "{queued:?}");
        super::as_written(State(api.clone()), Path((project.id.clone(), "Long".into()))).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        // Room for Qwen4 alone isn't enough.
        for (gb, room) in [(88, 38), (60, 10)] {
            free(&api, gb);
            soon(async { while held(&project) != waits(room) { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        }

        renders(&api, &project, json!({"names": ["Cut"], "on": ["rental"]})).await;
        soon(plain_tests::first_run(&api, &project)).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let divides = |number: u64| store.run_by_number(number).unwrap().map(|run| api.calcifer.prompt(&run).unwrap().goes.is_some_and(|g| g.divide));
        assert_eq!((divides(1), held(&project).len()), (Some(false), 1));

        free(&api, 93);
        soon(async { while divides(2).is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!((divides(2), held(&project)), (Some(true), vec![]));
        api.down().await.unwrap();
    });
}

/// Two boxes of 30 s, `Cat` and `Dog`, which H3 makes in three segments each, rendered together on one rental that takes what it's sent. `cut`: their
/// words are divided on their timelines, else Qwen4 is asked.
async fn two_long_shots(root: &std::path::Path, cut: bool) -> (Arc<Api>, Arc<Project>, Arc<crate::compute_machine::tests::Told>) {
    let (api, project) = room_for_10(root).await;
    free(&api, 300);
    let told = crate::runs::tests::up(&api, root, "rental");
    for name in ["Cat", "Dog"] {
        let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": format!("{name}: a walk of half a minute."), "duration_s": 30}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        if !cut { continue }
        let segments: Vec<Value> = [0, 243, 481, 720].windows(2).enumerate().map(|(n, at)| json!({"start": at[0], "end": at[1], "prompt": format!("{name} part {}", n + 1), "ends": "It stands"})).collect();
        let shot = json!({"id": "a", "start": 0, "end": 720, "cut": true, "prompt": format!("{name}: a walk of half a minute."), "same": {"look": "Anime"}, "segments": segments});
        let timeline = json!({"fields": {"video_timeline": {"version": 1, "frames": 720, "fps": {"num": 24, "den": 1}, "generate": [shot]}}});
        assets::patch(State(api.clone()), Path((project.id.clone(), name.into())), Ok(Bytes::from(timeline.to_string()))).await.map(drop).unwrap_or_else(|refused| panic!("{:?}", refused.0));
    }
    renders(&api, &project, json!({"names": ["Cat", "Dog"], "on": ["rental"]})).await;
    (api, project, told)
}

/// Which segment of which shot each request of H3's was that `told`'s machine got, in their order, and the id it went under. Words that are no
/// segment's stand as they are.
fn segments_sent(told: &crate::compute_machine::tests::Told) -> Vec<(String, String)> {
    let asked = told.asked.lock().unwrap();
    let words = asked.iter().flatten().filter_map(|run| {
        let sent: Value = serde_json::from_str(run.spec.payload.as_ref()?.get()).unwrap();
        sent.get("duration_s")?;
        Some((sent["prompt"]["text"].as_str().or(sent["prompt"].as_str())?.to_owned(), run.id.clone()))
    });
    let named = |text: String| ["Cat", "Dog"].iter().flat_map(|name| (1..4).map(move |n| format!("{name} part {n}"))).find(|part| {
        text.contains(part.as_str())
    }).unwrap_or(text);
    words.map(|(text, id)| (named(text), id)).collect()
}

/// The words of `name`'s shot are divided, once Qwen4 was asked on the machine.
async fn divides(api: &Arc<Api>, project: &Project, name: &str) {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let asked = async { loop {
        let runs = store.runs(&RunFilter { limit: 99, ..Default::default() }).unwrap().0;
        let of = |run: &crate::store::RunRow| run.target.ends_with("/divide") && run.state == crate::store::State::Accepted && run.spec.payload.as_ref().unwrap().get().contains(name);
        if let Some(run) = runs.into_iter().find(of) { break run }
        tokio::time::sleep(Duration::from_millis(20)).await;
    } };
    let run = comes(project, &format!("the question to divide {name}"), asked).await;
    let segments: Vec<Value> = (1..4).map(|n| json!({"happens": format!("{name} part {n}."), "ends": "It stands.", "in_picture": [], "place_in_picture": true})).collect();
    let same = json!({"look": "Anime", "people": [], "place": "", "light": "", "camera": "", "sound": "", "music": ""});
    api.calcifer.ended_here(&run.id, Ok(json!({"same": same, "segments": segments, "warnings": []})));
}

/// The machine has made what it was sent as `id`, once it's recorded that it took it.
async fn made(api: &Arc<Api>, project: &Project, told: &crate::compute_machine::tests::Told, id: &str) {
    use sha2::Digest as _;
    let store = api.projects.store(api, &project.id).await.unwrap();
    let taken = || store.run(id.split('~').next().unwrap()).unwrap().filter(|run| run.state == crate::store::State::Accepted && run.sent_id().as_str() == id);
    let run = comes(project, &format!("the word that {id} was taken"), async { loop {
        if let Some(run) = taken() { break run }
        tokio::time::sleep(Duration::from_millis(20)).await;
    } }).await;
    let goes = api.calcifer.prompt(&run).unwrap().goes.unwrap();
    let film = Bytes::from(format!("the film of {id}"));
    let video = v1::Product { output: "video".into(), digest: format!("sha256:{}", hex::encode(sha2::Sha256::digest(&film))), rev: 1, length: film.len() as u64, media_type: "video/mp4".into(), ..Default::default() };
    let result = json!({"video": {"num_frames": goes.ends()[goes.made.len()]}});
    told.made.lock().unwrap().insert((id.to_owned(), "video".into()), film);
    told.ends.lock().unwrap().insert(id.to_owned(), v1::Outcome { status: "succeeded".into(), result: v1::Json::parse(&result.to_string()).ok(), outputs: vec![video], ..Default::default() });
}

async fn sent_so_far(project: &Project, told: &crate::compute_machine::tests::Told, count: usize) -> Vec<(String, String)> {
    comes(project, &format!("segment {count}"), async { while segments_sent(told).len() < count { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
    segments_sent(told)
}

/// Both shots are made to their ends, and each segment was sent once, in its order.
async fn to_their_ends(api: &Arc<Api>, project: &Project, told: &crate::compute_machine::tests::Told) {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let mut done = std::collections::BTreeSet::new();
    let ends = async { loop {
        for (_, id) in segments_sent(told) {
            if !told.ends.lock().unwrap().contains_key(&id) && done.insert(id.clone()) { made(api, project, told, &id).await; }
        }
        let shots: Vec<_> = store.runs(&RunFilter { limit: 99, ..Default::default() }).unwrap().0.into_iter().filter(|run| run.target.contains("minimax-h3")).collect();
        if shots.iter().all(|run| run.state == crate::store::State::Settled) { break shots.into_iter().map(|run| run.status).collect::<Vec<_>>() }
        tokio::time::sleep(Duration::from_millis(20)).await;
    } };
    let ended = comes(project, "their ends", ends).await;
    assert!(ended.len() == 2 && ended.iter().all(|status| *status == Some(api::calcifer::Status::Completed)), "{ended:?}");
    let sent = segments_sent(told);
    for name in ["Cat", "Dog"] {
        let of: Vec<&str> = sent.iter().map(|(words, _)| words.as_str()).filter(|words| words.starts_with(name)).collect();
        assert_eq!(of, [1, 2, 3].map(|n| format!("{name} part {n}")), "{sent:?}");
    }
}

/// Runs that go to a machine together are sent in one admission. A long shot whose words Qwen4 still divides isn't among them: it would be
/// sent as its first segment with all of its words. It goes by itself once they're divided.
#[test]
fn a_long_shot_is_sent_once_its_words_are_divided() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, told) = two_long_shots(root.path(), false).await;
        divides(&api, &project, "Cat").await;
        let sent = sent_so_far(&project, &told, 1).await;
        assert_eq!(sent.iter().map(|(words, _)| words.as_str()).collect::<Vec<_>>(), ["Cat part 1"]);
        divides(&api, &project, "Dog").await;
        let sent = sent_so_far(&project, &told, 2).await;
        assert_eq!(sent.iter().map(|(words, _)| words.as_str()).collect::<Vec<_>>(), ["Cat part 1", "Dog part 1"]);
        to_their_ends(&api, &project, &told).await;
        api.down().await.unwrap();
    });
}

/// A long shot whose segment is made waits for that film to come here, before its next is written or it's done. Another run of its batch that's
/// sent meanwhile doesn't take the old segment along again.
#[test]
fn a_segment_that_is_made_isnt_sent_again_with_another_run() {
    deep(async {
        for held in [1, 3] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, told) = two_long_shots(root.path(), true).await;
            let sent = sent_so_far(&project, &told, 2).await;
            let id = |name: &str| sent.iter().find(|(words, _)| words.starts_with(name)).unwrap_or_else(|| panic!("{sent:?}")).1.clone();
            let (cat, first) = (id("Cat"), id("Dog"));
            let dog = |n: usize| if n == 1 { first.clone() } else { format!("{first}~{n}") };
            // An update asked by hand as their first parts are made lets both films go on to their ends, and goes then by itself.
            let begun = || api.calcifer.film_begun("rental", None).unwrap();
            comes(&project, "their start", async { while !begun() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
            assert!(api.calcifer.film_begun("rental", Some(&project.id)).unwrap() && !api.calcifer.film_begun("rental", Some("another")).unwrap() && !api.calcifer.film_begun("local", None).unwrap());
            let by_hand = api::calcifer::MachineUpdate { gpu_memory_limit: Some(0), ..Default::default() };
            api.machines.update("by-hand", "rental", by_hand).await.unwrap();
            let waits_for = |id: &crate::store::RunRow, what: &str| api.calcifer.record(id).unwrap().waiting.is_some_and(|why| why.contains(what));
            let update = || api.calcifer.maintenance_store().keyed("by-hand").unwrap().unwrap();
            comes(&project, "the update's wait", async { while !waits_for(&update(), "a film to be finished") { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
            // What another project asks for meanwhile comes after it.
            let dir = root.path().join("another");
            std::fs::create_dir(&dir).unwrap();
            super::made_new(&api, &dir, "Another", false).unwrap();
            let another = api.projects.open(&api, &dir).unwrap();
            makes(&api, &another, "Boat", "p-h3-image/generate").await;
            renders(&api, &another, json!({"names": ["Boat"], "on": ["rental"], "no_enhance": true})).await;
            let store = api.projects.store(&api, &another.id).await.unwrap();
            let boat = || store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().find(|run| run.target.contains("p-h3-image"));
            comes(&another, "its wait", async { while !boat().is_some_and(|boat| waits_for(&boat, "to finish updating")) { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
            for n in 1..held {
                made(&api, &project, &told, &dog(n)).await;
                sent_so_far(&project, &told, 2 + n).await;
            }
            told.slow.send_modify(|slow| drop(slow.insert((dog(held), "video".into()))));
            made(&api, &project, &told, &dog(held)).await;
            let store = api.projects.store(&api, &project.id).await.unwrap();
            let waits = || store.run(&first).unwrap().is_some_and(|run| run.state == crate::store::State::Queued && api.calcifer.prompt(&run).unwrap().goes.unwrap().made.len() == held);
            comes(&project, "the wait for its film", async { while !waits() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
            made(&api, &project, &told, &cat).await;
            let sent = sent_so_far(&project, &told, 2 + held).await;
            assert_eq!(sent[1 + held..].iter().map(|(words, _)| words.as_str()).collect::<Vec<_>>(), ["Cat part 2"], "{held}: {sent:?}");
            assert!(waits());
            assert!(begun() && update().state == crate::store::State::Queued);
            told.slow.send_modify(|slow| slow.clear());
            to_their_ends(&api, &project, &told).await;
            comes(&project, "the update", async { while update().state == crate::store::State::Queued { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
            assert!(!begun() && boat().unwrap().state == crate::store::State::Queued);
            api.down().await.unwrap();
        }
    });
}

/// A short one that's ready at once goes by itself, and takes no long one along whose words aren't divided.
#[test]
fn a_short_video_takes_no_long_one_along() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        free(&api, 300);
        let told = crate::runs::tests::up(&api, root.path(), "rental");
        for (name, fields) in [("Cat", json!({"prompt": "Cat: a walk of half a minute.", "duration_s": 30})), ("Boat", json!({"prompt": "A boat leaves.", "duration_s": 5, "rewriter": "off"}))] {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": fields});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        renders(&api, &project, json!({"names": ["Cat", "Boat"], "on": ["rental"]})).await;
        let words = |sent: Vec<(String, String)>| sent.into_iter().map(|(words, _)| words).collect::<Vec<_>>();
        assert_eq!(words(sent_so_far(&project, &told, 1).await), ["A boat leaves."]);
        divides(&api, &project, "Cat").await;
        assert_eq!(words(sent_so_far(&project, &told, 2).await), ["A boat leaves.", "Cat part 1"]);
        api.down().await.unwrap();
    });
}

const REWRITER_WAITS: &str = "Qwen4, which rewrites the prompt, needs 37 GB, and rental has room for 10 GB.";

/// A project and a rental with room for 10 GB. H3 needs 6 GB there, P-H3-Image as well, and Qwen4 37.
pub(super) async fn room_for_10(root: &std::path::Path) -> (Arc<Api>, Arc<Project>) {
    let (api, project, _) = plain_tests::stage(root).await;
    rental(&api, "rental", 1, Some(1 << 40));
    let hub = api.machines.hubs.default_origin();
    fit::weighs(&hub, crate::vlm::default_qwen4_checkpoint(), 37 * GB);
    for package in ["minimax-h3", "p-h3-image"] {
        let interface = api::builtins::find(package).unwrap().interface();
        let generate = interface.callables.iter().find(|callable| callable.name == "generate").unwrap();
        let own = generate.models.iter().chain(interface.call_slots(generate)).find(|slot| ["model", "base_model"].contains(&slot.param.as_str())).unwrap();
        fit::weighs(&hub, own.default.as_deref().unwrap(), 6 * GB);
    }
    free(&api, 60);
    (api, project)
}

/// `room_for_10`, whose box `Shot` waits for Qwen4. Nobody has rendered `Boat` yet.
async fn waits_for_its_rewriter(root: &std::path::Path) -> (Arc<Api>, Arc<Project>) {
    let (api, project) = room_for_10(root).await;
    makes(&api, &project, "Boat", "p-h3-image/generate").await;
    makes(&api, &project, "Shot", "minimax-h3/generate").await;
    project.folder.set_machines(&["rental".into()]).unwrap();
    renders(&api, &project, json!({"names": ["Shot"], "on": []})).await;
    let waits = async {
        while held(&project).is_empty() {
            assert!(project.folder.walk_now().unwrap().pending.values().all(|pending| pending.run == 0), "it was sent as it was typed");
            assert!(project.jobs.board().ended.is_none(), "{:?}", project.jobs.board().ended);
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    soon(waits).await;
    assert_eq!(held(&project), [REWRITER_WAITS]);
    (api, project)
}

/// Why each box that waits for room does.
pub(super) fn held(project: &Project) -> Vec<String> {
    project.walker.lock().unwrap().unable.values().map(|held| crate::placement::no_room_why(&held.offer).0).collect()
}

/// The rental has `free` GB of its disk free, and 50 of them stay free.
pub(super) fn free(api: &Api, free: u64) {
    free_on(api, "rental", free);
}

fn free_on(api: &Api, name: &str, free: u64) {
    let mut frame = api.machines.frame(name).unwrap();
    frame.node.worker_id = format!("{name}'s");
    frame.disk = Some(v1::Disk { total_bytes: 500 * GB, free_bytes: free * GB, reserve_bytes: 50 * GB, ..Default::default() });
    api.machines.stream_test_frame(name, frame);
    api.calcifer.machine_changed();
}

pub(super) async fn makes(api: &Arc<Api>, project: &Project, name: &str, tool: &str) {
    let made = json!({"name": name, "exact": true, "tool": tool, "fields": {"prompt": "A lit street at night."}});
    let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
}

pub(super) async fn renders(api: &Arc<Api>, project: &Project, ask: Value) {
    super::render(api, &project.id, serde_json::from_value(ask).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
}

pub(super) async fn soon<T>(what: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(300), what).await.expect("it still waits")
}

/// A render asked for right after the walk planned for another is planned before it's sent (cl-1788): it waits too, as the rental has no
/// room for its model. Each comes in the moment in which the one before was found to have none.
#[test]
fn a_render_that_comes_after_the_plan_waits_for_the_next() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        rental(&api, "rental", 1, Some(1 << 40));
        fit::weighs(&api.machines.hubs.default_origin(), "prunaai/p-h3-image@0.2.1", 12 * GB);
        let mut frame = api.machines.frame("rental").unwrap();
        frame.disk = Some(v1::Disk { total_bytes: 500 * GB, free_bytes: 10 * GB, ..Default::default() });
        api.machines.stream_test_frame("rental", frame);
        let names: Vec<String> = (1..=8).map(|n| format!("shot{n}")).collect();
        for name in &names {
            let made = json!({"name": name, "exact": true, "tool": "p-h3-image/generate", "fields": {"prompt": "A lit street at night."}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        for (before, name) in names.iter().enumerate() {
            let ask = serde_json::from_value(json!({"names": [name], "on": ["rental"], "no_enhance": true})).unwrap();
            super::render(&api, &project.id, ask).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            let waits = async {
                while project.walker.lock().unwrap().unable.len() <= before {
                    let walk = project.folder.walk_now().unwrap();
                    let sent: Vec<&str> = walk.pending.values().filter(|pending| pending.run > 0).map(|pending| pending.asset.as_str()).collect();
                    assert!(sent.is_empty(), "sent with no plan: {sent:?}");
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            };
            tokio::time::timeout(std::time::Duration::from_secs(300), waits).await.unwrap_or_else(|_| panic!("{name} never waited"));
        }
        api.down().await.unwrap();
    });
}

/// `cozy run minimax-h3/edit` is there at once, and waits for its prompt's rewrite as any run does; the kind of edit that this chooses decides
/// which adapter its machine reads. With nothing set a person hears first what it downloads to their computer; on a rental nothing asks.
#[test]
fn an_edits_run_is_there_while_its_kind_is_chosen() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = room_for_10(root.path()).await;
        free(&api, 300);
        crate::runs::tests::up(&api, root.path(), "rental");
        let _runs = here(&api, 300, 0);
        // It takes each run, and is as free as before.
        let frame = api.machines.frame("local").unwrap();
        crate::runs::tests::up(&api, root.path(), "local");
        api.machines.stream_test_frame("local", frame);
        let interface = api::builtins::find("minimax-h3").unwrap().interface();
        let edit = interface.callables.iter().find(|callable| callable.name == "edit").unwrap();
        let each_weighs = |bytes| {
            for slot in edit.models.iter().chain(interface.call_slots(edit)).filter_map(|slot| slot.default.as_deref()).chain([crate::vlm::default_qwen4_checkpoint()]) {
                fit::weighs(&api.machines.hubs.default_origin(), slot, bytes);
            }
        };
        each_weighs(6 * GB);
        let plate = super::files_room_tests::made(&project, "Clip", "video", &hex::encode(<sha2::Sha256 as sha2::Digest>::digest(vec![0; 1 << 20])), 1 << 20, true);
        let routes = super::routes(&api).with_state(api.clone());
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{}/runs/submit", listen.local_addr().unwrap(), project.id);
        tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        let asks = std::sync::Mutex::new(None);
        let run = |on: Value, prompt: &str| {
            // LoRAs for two kinds of edit, neither of which the rewriter chooses.
            let lora = |slot: &str| json!({"lora": [{"ref": edit.models.iter().find(|own| own.param == slot).unwrap().default, "strength": 0.5}]});
            let models = json!({"head_swap": lora("head_swap"), "motion_transfer": lora("motion_transfer")});
            let body = json!({"target": "minimax-h3/edit", "on": on, "rewriter": "qwen4", "input": {"plate": plate, "prompt": prompt, "models": models}});
            asks.lock().unwrap().replace(body.clone());
            let asked = reqwest::Client::new().post(&at).header("idempotency-key", on.to_string()).json(&body).send();
            async move { asked.await.unwrap().json::<Value>().await.unwrap() }
        };
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let that = |target: &str, on: &str| store.runs(&RunFilter { limit: 9, ..Default::default() }).unwrap().0.into_iter().find(|run| run.target.contains(target) && run.machine.as_deref() == Some(on));
        // Its machine has it: before that no end of it counts.
        let rewrite_on = async |on: &str| loop {
            if let Some(rewrite) = that("prompt-enhancer", on).filter(|run| run.state == crate::store::State::Accepted) { break rewrite }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        for (on, code) in [(json!(["local"]), "models_budget_unset"), (json!(["local", "new:rtx-4090"]), "on_set")] {
            let refused = comes(&project, &format!("a refusal on {on}"), run(on.clone(), "Replace the person with a clown")).await;
            assert_eq!((refused["error"]["code"].as_str(), store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.is_empty()), (Some(code), true), "{refused}");
        }
        let said = comes(&project, "its answer, before its rewrite", run(json!(["rental"]), "Turn it into a watercolour")).await;
        assert_eq!((said["run"]["status"].as_str(), said["preparing"].as_bool().unwrap_or_default()), (Some("queued"), false), "{said}");
        let id = said["run"]["id"].as_str().unwrap().to_owned();
        let rewrite = comes(&project, "its rewrite", rewrite_on("rental")).await;
        let edit = || store.run(&id).unwrap().unwrap();
        assert_eq!(api.calcifer.record(&edit()).unwrap().waiting.as_deref(), Some("waiting for Qwen4 to rewrite your prompt"));
        api.calcifer.ended_here(&rewrite.id, Ok(json!({"prompt": "A watercolour.", "params": {"edit": "style_transfer"}})));
        comes(&project, "its kind", async { loop {
            let sent: Value = serde_json::from_str(edit().spec.payload.unwrap().get()).unwrap();
            if sent["edit"] == "style_transfer" { break }
            tokio::time::sleep(Duration::from_millis(20)).await;
        } }).await;
        let told: Vec<String> = store.events_after(&id, 0).unwrap().into_iter().map(|event| serde_json::to_string(&event).unwrap()).filter(|event| event.contains("isn't used")).collect();
        assert_eq!(told.len(), 2, "{told:?}");
        for (told, slot) in told.iter().zip(["head_swap", "motion_transfer"]) {
            assert!(told.contains("warning") && told.contains(&format!("What you chose for {slot} isn't used, as edit is style_transfer.")), "{told}");
        }
        // How long it takes is asked before anybody chose its kind: nothing is said of what goes unused, unless the kind is set.
        for (kind, says) in [(Value::Null, 0), (json!("style_transfer"), 2)] {
            let mut ask = asks.lock().unwrap().clone().unwrap();
            (ask["project"], ask["input"]["edit"]) = (json!(project.id), kind);
            let estimate = crate::runs::estimate_asked(&api, "how long", &serde_json::from_value(ask).unwrap(), serde_json::from_value(json!({})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0)).0;
            assert_eq!(estimate.notes.iter().filter(|note| note.message.contains("isn't used")).count(), says, "{:?}", estimate.notes);
        }
        // This computer's machine finds more to download for the rewrite than could be foreseen: the run ends with how to agree to it.
        each_weighs(1 << 20);
        let said = comes(&project, "its answer here", run(json!(["local"]), "Replace the person with a knight")).await;
        let id = said["run"]["id"].as_str().unwrap_or_else(|| panic!("{said}")).to_owned();
        let rewrite = comes(&project, "its rewrite here", rewrite_on("local")).await;
        let how = "This downloads 37 GB first. To agree: `cozy config set machine.models_budget 100GB`, and run it again.";
        api.calcifer.ended_here(&rewrite.id, Err(api::error::Error::new(api::error::Kind::Conflict, crate::vlm::UNAGREED, how)));
        let ended = comes(&project, "its refusal", async { loop {
            let run = store.run(&id).unwrap().unwrap();
            if run.state == crate::store::State::Settled { break run }
            tokio::time::sleep(Duration::from_millis(20)).await;
        } }).await;
        let reason = api.calcifer.record(&ended).unwrap().reason.unwrap();
        assert_eq!((&*reason.code, &*reason.message), (crate::vlm::UNAGREED, how));
        comes(&project, "its end", api.down()).await.unwrap();
    });
}

/// A run goes with the releases it may come to call, also through its package's own functions and through those it calls, each once.
#[test]
fn a_run_goes_with_the_releases_it_calls() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let install = |n: u8, name: &str, functions: &[(&str, Value)]| {
            let functions: Vec<Value> = functions.iter().map(|(name, calls)| json!({"name": name, "tool": {"label": name, "named": "filter"}, "request": {"fields": [{"name": "prompt", "type": "str", "wire": "required"}]}, "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}, "calls": calls})).collect();
            api.packages.install(crate::packages_store::InstallInput {
                package: name.into(), version: "1.0.0".into(), summary: String::new(), wasm_bytes: vec![0, b'a', b's', b'm', 1, 0, 0, 0, 0, 2, 1, n], expected_sha256: None,
                interface_doc: json!({"format": "cozy.package/1", "package": name, "release": "1.0.0", "functions": functions}),
                wit_version: None, signature: None, origin: Some("local".into()),
            }).unwrap();
        };
        let other = format!("sha256:{}", "a".repeat(64));
        install(3, "acme/third", &[("cut", json!([{"package": "acme/second", "function": "draw"}]))]);
        install(4, "acme/fourth", &[("cut", json!([]))]);
        let fourth = api.packages.resolve_installed("acme/fourth").unwrap().digest;
        install(1, "acme/first", &[
            ("make", json!([{"package": "acme/first", "function": "part"}, {"package": "_/flux.3-klein", "function": "image"}, {"package": "acme/third", "function": "cut", "release": "1.0.0"}])),
            ("part", json!([{"package": "acme/second", "function": "draw"}, {"package": "acme/unknown", "function": "run", "release": "3.0.0"}])),
            ("same", json!([{"package": "acme/fourth", "function": "cut", "release": "1.0.0", "release_digest": fourth}])),
            ("other", json!([{"package": "acme/fourth", "function": "cut", "release": "1.0.0", "release_digest": other}])),
            ("alone", json!([])),
        ]);
        install(2, "acme/second", &[("draw", json!([{"package": "acme/third", "function": "cut", "release": "1.0.0"}])), ("more", json!([{"package": "acme/fourth", "function": "cut"}]))]);

        let (host, hub, on) = (Host::new(&api), "http://127.0.0.1:9", On::Machine("local".into()));
        let read = host.read_published(hub, "acme/first", &on).await.unwrap();
        let goes = async |function: &str| {
            let mut staged = vec![];
            let source = |callee: &super::host::Renderer, _: &mut Vec<_>| {
                assert_eq!(callee.digest, api.packages.resolve_installed(&callee.package).unwrap().digest);
                Ok(v1::Release { card: "a-card".into(), ..v1::Release::of(&callee.package, &callee.release, &callee.digest) })
            };
            let found = host.releases_called(hub, &read.function(function).unwrap(), &on, &mut staged, source).await.unwrap();
            assert!(found.iter().all(|release| release.release == "1.0.0" && release.card == "a-card"));
            found.into_iter().map(|release| release.package).collect::<Vec<_>>()
        };
        // The one that's called without a release stands first, though it's found last.
        assert_eq!(goes("make").await, ["acme/second", "acme/third"]);
        // Listed by a digest it's that one, or it's left to the machine.
        assert_eq!(goes("same").await, ["acme/fourth"]);
        assert!(goes("other").await.is_empty());
        assert!(goes("alone").await.is_empty());
        api.down().await.unwrap();
    });
}
