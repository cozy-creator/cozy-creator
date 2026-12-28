//! What Calcifer's own LLM runs are sent in a project whose boxes are called what their words say, read from the run each records.
use std::{future::Future, sync::Arc, time::Duration};

use api::{calcifer::{MachineKind, MachineState, On, RunRequest}, canonical_prompt::{CanonicalPrompt, EnhancerMode}, machine::{self as v1, Priority}};
use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{Project, assets, folder::{self, File, Files, Version}, made_new, migrate_tests::build_test_api};
use crate::{
    api::Api,
    enhance::{Place, PromptFor},
    store::{MachineRow, RunFilter, RunJournal as _, Trust},
};

/// A project with a text box called Slogan and a picture called Performer (answered with its file's hash), and a machine still
/// booting: a run is recorded and waits for it.
pub(super) async fn stage(root: &std::path::Path) -> (Arc<Api>, Arc<Project>, String) {
    let api = build_test_api(root);
    let dir = root.join("project");
    std::fs::create_dir(&dir).unwrap();
    made_new(&api, &dir, "Poster", false).unwrap();
    let project = api.projects.open(&api, &dir).unwrap();
    for made in [
        json!({"name": "Slogan", "exact": true, "kind": "text", "fields": {"text": "Open late"}}),
        json!({"name": "Performer", "exact": true, "kind": "image"}),
    ] {
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
    }
    let hash = hex::encode(Sha256::digest(b"a face"));
    let (sha, path) = (format!("sha256:{hash}"), format!("{}/{hash}.png", folder::FILES));
    std::fs::create_dir_all(dir.join(folder::FILES)).unwrap();
    std::fs::write(dir.join(&path), b"a face").unwrap();
    project.folder.update_lock(|lock| {
        lock.files.insert(sha.clone(), File { sha256: sha.clone(), path, here: true, ..Default::default() });
        lock.asset_mut("Performer", "image").versions.push(Version { number: 1, files: Files::from([("image".into(), sha.clone())]), ..Default::default() });
    }).unwrap();
    rental(&api, root);
    (api, project, sha)
}

/// A machine still booting, called rental: a run on it is recorded and waits. One on this computer's machine would start that, and it
/// takes the one store of whoever runs the tests from every other test.
pub(super) fn rental(api: &Api, root: &std::path::Path) {
    api.calcifer.maintenance_store().put_machine(&MachineRow {
        name: "rental".into(), kind: MachineKind::Rental, trust: Trust::Own, hub: String::new(), rental_id: None, endpoint: None,
        key: root.join("pod.key"), state: MachineState::Booting, served: true, reason: None, tier: None,
    }).unwrap();
}

/// The first run of `project` to be recorded: what it runs, and its payload.
pub(super) async fn first_run(api: &Arc<Api>, project: &Project) -> (String, Value) {
    loop {
        let store = api.projects.store(api, &project.id).await.unwrap();
        let (rows, ..) = store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap();
        if let Some(row) = rows.into_iter().next() {
            return (row.target, serde_json::from_str(row.spec.payload.as_ref().unwrap().get()).unwrap());
        }
        if let Some(error) = project.jobs.board().ended.and_then(|ended| ended.error) {
            panic!("the render ended without a run: {}", error.message);
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The payload of the run `asked` records, asserting its resolved target contains `expected_target`.
async fn sent(
    api: &Arc<Api>,
    project: &Project,
    expected_target: &str,
    asked: impl Future<Output = String> + Send + 'static,
) -> Value {
    let mut asking = tokio::spawn(asked);
    let (target, payload) = tokio::select! {
        ran = first_run(api, project) => ran,
        ended = &mut asking => panic!("no run was recorded: {}", ended.unwrap()),
        () = tokio::time::sleep(Duration::from_secs(60)) => panic!("no run was recorded"),
    };
    asking.abort();
    assert!(
        target.contains(expected_target),
        "expected target containing {expected_target:?}, got {target:?}"
    );
    payload
}

/// How urgent the newest run of `project` is.
pub(super) async fn priority(api: &Arc<Api>, project: &Project) -> Priority {
    let store = api.projects.store(api, &project.id).await.unwrap();
    store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0[0].spec.priority
}

/// Runs `test` on Calcifer's own stack size, which submitting a run needs in a debug build (`serve::runtime`, cl-1069).
/// When it returns, nothing `test` started goes on, as when Calcifer's process ends.
pub(super) fn deep<T: Send + 'static>(test: impl Future<Output = T> + Send + 'static) -> T {
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_stack_size(32 << 20).enable_all().build().unwrap();
    runtime.block_on(async { tokio::spawn(test).await.unwrap() })
}

/// STR-9: a compiled prompt's `<Performer>` is the label of the picture sent with it, whatever the project calls its boxes.
#[test]
fn a_compiled_prompt_keeps_its_labels_beside_boxes_of_the_same_name() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, sha) = stage(root.path()).await;
        let canonical: CanonicalPrompt = serde_json::from_value(json!({
            "prompt": "A turn by <Performer>, under <Slogan>.",
            "media": [{"slot": 1, "role": "reference", "kind": "image", "label": "<Performer>", "asset": sha}],
        })).unwrap();
        let (asking, id) = (api.clone(), project.id.clone());
        let payload = sent(&api, &project, "prompt-enhancer/enhance", async move {
            let builtin = api::builtins::find("minimax-h3").unwrap();
            let interface = builtin.interface();
            let callable = interface.callables.iter().find(|callable| callable.name == "edit").unwrap();
            let empty = Map::new();
            let prompt = PromptFor {
                package: builtin.package, entrypoint: "edit", model_target: "minimax-h3/edit", callable, interface: Some(&interface),
                made: &empty, canonical: &canonical, explicit_inputs: &empty, explicit_fields: None, mode: EnhancerMode::Qwen4,
            };
            let place = Place { project: Some(id), on: vec![On::Machine("rental".into())], ..Place::default() };
            format!("{:?}", asking.enhancer.enhance(&asking, prompt, place, false, true).await)
        }).await;
        assert_eq!(payload["prompt"], json!("A turn by <Performer>, under <Slogan>."));
        assert_eq!(payload["media"][0]["label"], json!("<Performer>"));
        assert_eq!(payload["images"], json!([sha]));
        assert_eq!(payload["mode"], json!("qwen4"));
        assert_eq!(payload["target_model"], json!("minimax-h3/edit"));
    });
}

/// A Refresh is sent with a seed of its own, so its words are others. Any other rewrite has none: the same words come from the same prompt,
/// and are made once.
#[test]
fn a_refresh_is_sent_with_a_seed() {
    deep(async {
        for force in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (api, project, _) = stage(root.path()).await;
            let made = json!({"name": "Shot", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street at night."}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
            let ask = json!({"mode": "qwen4", "on": ["rental"], "force": force});
            let asked = super::vlm_routes::enhance_asset(State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(ask.to_string())));
            let payload = sent(&api, &project, "prompt-enhancer/enhance", async move { asked.await.map_or_else(|refusal| format!("{:?}", refusal.0), |said| said.0.to_string()) }).await;
            assert_eq!(payload.get("seed").map(|seed| seed.as_u64().unwrap() > 0), force.then_some(true), "{payload}");
        }
    });
}

/// A box's length goes as far as its model does in several goes, written by `cozy apply` or changed on the box. What's over that is held
/// to it and said, as any other number is to its own bound (cl-1580).
#[test]
fn a_box_is_as_long_as_its_model_makes_in_several_goes() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let quoted = async |name: String| {
            let asking = super::Asking::of(&api, &project.folder).unwrap();
            // The usual 5 s aren't written.
            let kept = asking.doc.inputs_of(asking.doc.find(&name).unwrap()).remove("duration_s").unwrap_or(json!(5));
            let rental = vec![On::Machine("rental".into())];
            let job = super::job_of(&super::host::Host::new(&api), &project.folder.dir, "k".into(), rental, "https://hub.test", "minimax-h3/generate", Map::new(), Some((&asking, &name))).await.unwrap();
            (kept, job.goes)
        };
        for (asked, kept, goes) in [(60, 60, 5), (2000, 907, 64), (15, 15, 1), (2, 5, 1)] {
            let name = format!("Shot{asked}");
            let nodes = json!({"nodes": {name.clone(): {"kind": "video", "minimax-h3/generate": {"prompt": "A cat walks.", "duration_s": asked}}}});
            let applied = super::apply::apply(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(nodes.to_string()))).await.unwrap().0;
            assert!(applied.applied && applied.errors.is_empty(), "{applied:?}");
            let said: Vec<&str> = applied.warnings.iter().filter(|said| said.path == format!("{name}.duration_s")).map(|said| said.message.as_str()).collect();
            let held = match asked { 2000 => vec!["2000 is over 907 s, so 907"], 2 => vec!["2 is under 5 s, so 5"], _ => vec![] };
            assert_eq!(said, held);
            assert_eq!(quoted(name).await, (json!(kept), goes), "{asked}");
        }
        let patch = json!({"fields": {"duration_s": 60}});
        assets::patch(State(api.clone()), Path((project.id.clone(), "Shot15".into())), Ok(Bytes::from(patch.to_string()))).await.map(drop).unwrap_or_else(|refused| panic!("{:?}", refused.0));
        assert_eq!(quoted("Shot15".into()).await, (json!(60), 5));
    });
}

/// A person's own rewriter that knows no seed isn't sent one by a Refresh: it would refuse the whole call (cl-1740).
#[test]
fn a_rewriter_is_only_sent_what_it_declares() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let builtin = api::builtins::find("prompt-enhancer").unwrap().interface_value();
        let mut request = api::interface::entrypoint(&builtin, "enhance").unwrap()["request"].clone();
        let fields = request["fields"].as_array_mut().unwrap();
        let all = fields.len();
        fields.retain(|field| field["name"] != "seed");
        assert_eq!(fields.len(), all - 1, "Cozy's own knows it");
        let interface = json!({
            "format": "cozy.package.interface/1", "application": "own:app",
            "entrypoints": [{
                "name": "rewrite", "tool": {"label": "My rewriter"}, "request": request, "result": {"fields": [{"name": "text", "type": "str"}]},
                "invocable": {"module": "own", "export": "rewrite"},
            }],
        });
        std::fs::write(root.path().join("module.wasm"), [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]).unwrap();
        std::fs::write(root.path().join("interface.json"), interface.to_string()).unwrap();
        let install = json!({"package": "acme/own", "version": "0.1.0", "path": root.path().join("module.wasm")});
        let _ = crate::toolbox::install_package(State(api.clone()), Ok(Bytes::from(install.to_string()))).await.unwrap();

        let (asking, id) = (api.clone(), project.id.clone());
        let payload = sent(&api, &project, "acme/own/rewrite", async move {
            let canonical: CanonicalPrompt = serde_json::from_value(json!({"prompt": "A boat.", "media": []})).unwrap();
            let builtin = api::builtins::find("minimax-h3").unwrap();
            let interface = builtin.interface();
            let callable = interface.callables.iter().find(|callable| callable.name == "generate").unwrap();
            let empty = Map::new();
            let prompt = PromptFor {
                package: builtin.package, entrypoint: "generate", model_target: "minimax-h3/generate", callable, interface: Some(&interface),
                made: &empty, canonical: &canonical, explicit_inputs: &empty, explicit_fields: None, mode: EnhancerMode::Custom("acme/own/rewrite".into()),
            };
            let place = Place { project: Some(id), on: vec![On::Machine("rental".into())], ..Place::default() };
            format!("{:?}", asking.enhancer.enhance(&asking, prompt, place, true, true).await)
        }).await;
        assert_eq!((&payload["prompt"], payload.get("seed")), (&json!("A boat."), None));
    });
}

/// A box's rewrite runs on the machine its request names, and nowhere else.
#[test]
fn a_rewrite_runs_on_the_machine_it_is_asked_for() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let made = json!({"name": "Shot", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street at night."}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let asked = super::vlm_routes::enhance_asset(
            State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"]}).to_string())),
        );
        sent(&api, &project, "prompt-enhancer/enhance", async move { asked.await.map_or_else(|refusal| format!("{:?}", refusal.0), |said| said.0.to_string()) }).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let (rows, ..) = store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap();
        assert_eq!((rows[0].machine.as_deref(), rows[0].pinned), (Some("rental"), true));
        assert_eq!(rows[0].spec.priority, Priority::Interactive, "someone pressed Enhance");
    });
}

/// The Hub says how large Qwen4 is.
fn qwen4_weighs(api: &Api) {
    super::fit::weighs(&api.machines.hubs.default_origin(), crate::vlm::default_qwen4_checkpoint(), 37_000_000_000);
}

/// The machine called rental (`files_room_tests::rental`) has Qwen4.
pub(super) fn has_qwen4(api: &Api) {
    qwen4_weighs(api);
    let qwen4 = crate::vlm::default_qwen4_checkpoint();
    let mut frame = api.machines.live_frame("rental").unwrap();
    let held = v1::Checkpoint { tree: format!("sha256:{qwen4}"), manifest: "sha256:header".into(), role: "model".into(), bytes: 37_000_000_000, held_bytes: 37_000_000_000, ..Default::default() };
    frame.models = vec![v1::Model { model: qwen4.split('@').next().unwrap().into(), checkpoints: vec![held], ..Default::default() }];
    api.machines.stream_test_frame("rental", frame);
}

/// A rewrite made while its prompt is typed goes to an idle machine, as urgent as a render's: a render can come to wait for that very run.
#[test]
fn a_rewrite_made_ahead_goes_as_a_renders_does() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let made = json!({"name": "Shot", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street at night."}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        let typed = || super::vlm_routes::enhance_asset(
            State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
        );
        // Nobody pressed anything, so nothing is downloaded for it: not where Qwen4 is missing, nor while the Hub doesn't say how large it is.
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        let put_off = async |why: &str| {
            let said = typed().await.unwrap().0;
            assert!(said["status"] == "skipped" && said["note"].as_str().unwrap().contains(why), "{said}");
        };
        put_off("rental may not have the model for it").await;
        qwen4_weighs(&api);
        put_off("rental has to download 37").await;
        has_qwen4(&api);
        let ask = || {
            let typed = typed();
            tokio::spawn(async move { typed.await.map_or_else(|refusal| format!("{:?}", refusal.0), |said| said.0.to_string()) })
        };
        let first = ask();
        let (target, _) = tokio::time::timeout(Duration::from_secs(60), first_run(&api, &project)).await.expect("no run was recorded");
        assert!(target.contains("prompt-enhancer/enhance"), "{target}");
        assert_eq!(priority(&api, &project).await, Priority::Normal);

        // Typing goes on: the page asks for the new words' as it lets go of the first, which its machine works on. That one holds up nothing.
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let newest = || store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.remove(0).id;
        let run = newest();
        store.place(run.as_str(), "rental").unwrap();
        store.mark_sent(run.as_str(), "rental").unwrap();
        store.accept(run.as_str(), "rental", &v1::RunState { id: run.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
        let mut second = ask();
        first.abort();
        let went = async { while newest() == run { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::select! {
            () = went => {}
            said = &mut second => panic!("put off: {said:?}"),
            () = tokio::time::sleep(Duration::from_secs(60)) => panic!("never sent"),
        }
        second.abort();
    });
}

/// Let go in the very moment its run is recorded, a rewrite made ahead is canceled before it's the box's next one's turn: that one would
/// find a busy machine, be put off, and nobody asks again.
#[test]
fn a_rewrite_let_go_as_its_run_is_recorded_is_canceled_before_the_next_ones_turn() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let made = json!({"name": "Shot", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street at night."}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        qwen4_weighs(&api);
        has_qwen4(&api);
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let mut before = vec![];
        for _ in 0..10 {
            let mut told = api.calcifer.subscribe();
            let typed = super::vlm_routes::enhance_asset(
                State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
            );
            let typed = tokio::spawn(async move { typed.await.map_or_else(|refusal| format!("{:?}", refusal.0), |said| said.0.to_string()) });
            let recorded = async {
                loop {
                    let (id, _) = told.recv().await.unwrap();
                    if !before.contains(&id) && store.run(id.as_str()).unwrap().is_some_and(|run| run.target.contains("prompt-enhancer/enhance")) {
                        return id;
                    }
                }
            };
            let run = tokio::time::timeout(Duration::from_secs(60), recorded).await.expect("no run was recorded");
            typed.abort();
            let turn = project.ahead.lock().unwrap()["Shot"].clone();
            let _turn = tokio::time::timeout(Duration::from_secs(60), turn.lock()).await.expect("its turn never ends");
            assert!(store.run(run.as_str()).unwrap().unwrap().cancel_requested, "not canceled, after {} that were", before.len());
            before.push(run);
        }
    });
}

/// `cozy route` sends the user's own words, so the router reads what a text box they mention says.
#[test]
fn cozy_route_still_reads_the_text_boxes_its_prompt_mentions() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let body = json!({"prompt": "a poster that says <Slogan>", "project": project.id}).to_string();
        let asked = crate::prompts_route::route(State(api.clone()), Ok(Bytes::from(body)));
        let payload = sent(&api, &project, "qwen4/ask", async move { asked.await.map_or_else(|refusal| format!("{:?}", refusal.0), |_| "it answered".into()) }).await;
        let prompt = payload["prompt"].as_str().unwrap();
        assert!(prompt.contains("a poster that says Open late"), "{prompt}");
        assert!(!prompt.contains("<Slogan>"), "{prompt}");
        assert_eq!(priority(&api, &project).await, Priority::Interactive);
    });
}

/// Only Calcifer says a request's words are plain, that someone waits for its answer, and that nobody pressed anything for it: a client that
/// sends any of it says nothing.
#[test]
fn no_client_can_send_what_calcifer_says_of_a_run() {
    let asked: RunRequest = serde_json::from_value(json!({"target": "qwen4/ask", "plain": true, "priority": "interactive", "ahead": true})).unwrap();
    assert!(!asked.plain && !asked.ahead && asked.priority == Priority::Normal);
    let said = RunRequest { plain: true, ahead: true, priority: Priority::Interactive, ..asked };
    assert_eq!(serde_json::to_value(said).unwrap(), json!({"target": "qwen4/ask"}));
}
