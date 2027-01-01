//! What Calcifer's own LLM runs are sent in a project whose boxes are called what their words say, read from the run each records.
use std::{future::Future, sync::Arc, time::Duration};

use api::{calcifer::{MachineKind, MachineState, On, RunRequest}, canonical_prompt::{CanonicalPrompt, EnhancerMode}, machine::{self as v1, Priority}};
use axum::{body::Bytes, extract::{Path, State}};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{Project, Walk, assets, folder::{self, File, Files, Version}, made_new, migrate_tests::build_test_api, vault};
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
                made: &empty, canonical: &canonical, bundle: None, pinned_references: &[], explicit_inputs: &empty, explicit_fields: None, mode: EnhancerMode::Qwen4,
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
                made: &empty, canonical: &canonical, bundle: None, pinned_references: &[], explicit_inputs: &empty, explicit_fields: None, mode: EnhancerMode::Custom("acme/own/rewrite".into()),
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

/// A rewrite made while its prompt is typed queues at `Priority::Batch` (`Flex`) even when the
/// machine is busy running a render, supersedes cleanly on further edits so at most 1 speculative
/// run exists per box, and yields to Render/Refresh via withdraw-and-reask or coalesce (`cl-1855`).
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
        // The first one's request goes before it's noted whose its run is, though its machine works on it by then.
        let unnoted = api.calcifer.unnoted.lock().await;
        let first = ask();
        let (target, _) = tokio::time::timeout(Duration::from_secs(60), first_run(&api, &project)).await.expect("no run was recorded");
        assert!(target.contains("prompt-enhancer/enhance"), "{target}");
        assert_eq!(priority(&api, &project).await, Priority::Batch);

        // Typing goes on: the box's prompt changes and the page asks for the new words' rewrite while
        // the previous speculative run is still active on the machine. The old slot is superseded
        // cleanly and waits for the old run to cancel before submitting the replacement (at most 1).
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let newest = || store.runs(&RunFilter { limit: 1, ..Default::default() }).unwrap().0.remove(0).id;
        let run = newest();
        store.place(run.as_str(), "rental").unwrap();
        store.mark_sent(run.as_str(), "rental").unwrap();
        store.accept(run.as_str(), "rental", &v1::RunState { id: run.to_string(), number: 1, state: "running".into(), ..Default::default() }).unwrap();
        let patch_body = json!({"fields": {"prompt": "A lit street at night in rain."}}).to_string();
        assets::patch(State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(patch_body)))
            .await
            .unwrap();
        let mut second = ask();
        first.abort();
        tokio::select! {
            said = &mut second => panic!("put off: {said:?}"),
            () = tokio::time::sleep(Duration::from_millis(500)) => assert!(newest() == run, "both at once"),
        }
        drop(unnoted);
        let went = async { while newest() == run { tokio::time::sleep(Duration::from_millis(20)).await } };
        tokio::select! {
            () = went => {}
            said = &mut second => panic!("put off: {said:?}"),
            () = tokio::time::sleep(Duration::from_secs(60)) => panic!("never sent"),
        }
        second.abort();
    });
}

/// Busy-machine queueing, Machine Queue display (box name + waiting state + Cancel), withdraw-and-reask
/// on Refresh/Render, and zero-ready-machine no-auto-rent (`cl-1855`).
#[test]
fn speculative_enhance_queues_on_busy_machine_and_withdraws_on_refresh_cl1855() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let made = json!({"name": "Shot", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street at night."}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();

        // 1. With zero ready machines (rental is Booting), speculative enhance refuses cleanly without renting.
        let zero_ready = super::vlm_routes::enhance_asset(
            State(api.clone()),
            Path((project.id.clone(), "Shot".into())),
            Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(zero_ready["status"], json!("skipped"));
        assert!(
            zero_ready["note"].as_str().unwrap_or_default().contains("No ready GPU machine"),
            "{zero_ready}"
        );

        // 2. Make rental Ready + holding Qwen-4, and put an active running render on rental (so it's BUSY!).
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        has_qwen4(&api);
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let busy_render_id = api::ids::RunId::mint([7; 12]);
        store
            .submit(
                "active-render",
                "active-render",
                crate::store::NewRun {
                    project: Some(project.id.clone()),
                    id: busy_render_id.clone(),
                    kind: api::calcifer::Kind::Call,
                    target: "minimax-h3/generate".into(),
                    hub: None,
                    machine: Some("rental".into()),
                    pinned: true,
                    spec: v1::RunSpec { priority: Priority::Normal, ..Default::default() },
                    out_dir: super::landing(&project.root),
                    warnings: vec![],
                    inputs: vec![],
                    wants: None,
                    agreed: None,
                    stays: vec![],
                    batch: String::new(),
                    job: None,
                    task: crate::store::Task::None,
                },
            )
            .unwrap();
        store.mark_sent(busy_render_id.as_str(), "rental").unwrap();
        store
            .accept(
                busy_render_id.as_str(),
                "rental",
                &v1::RunState { id: busy_render_id.to_string(), number: 1, state: "running".into(), ..Default::default() },
            )
            .unwrap();
        assert!(api.machines.ready("rental") && !api.machines.idle("rental"), "rental must be Ready + Busy");

        // 3. Speculative enhance queues at Priority::Batch instead of skipping!
        let api_spec = api.clone();
        let proj_id = project.id.clone();
        let spec_task = tokio::spawn(async move {
            super::vlm_routes::enhance_asset(
                State(api_spec),
                Path((proj_id, "Shot".into())),
                Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
            )
            .await
        });

        let wait_enhance_run = async |want_priority: Priority| {
            loop {
                let (rows, ..) = store.runs(&RunFilter { limit: 10, ..Default::default() }).unwrap();
                if let Some(row) = rows.into_iter().find(|r| {
                    r.target.contains("prompt-enhancer/enhance") && r.spec.priority == want_priority
                }) {
                    return row;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let batch_row = tokio::time::timeout(Duration::from_secs(30), wait_enhance_run(Priority::Batch))
            .await
            .expect("speculative enhance must queue on busy ready machine");
        assert_eq!(batch_row.spec.priority, Priority::Batch, "speculative enhance must queue at Priority::Batch");

        // Wait until `began` registers run metadata and box live status shows `queued` + `Qwen-4`.
        tokio::time::timeout(Duration::from_secs(10), async {
            while api.enhancer.run_display_label(&batch_row.id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("run metadata must register box label");
        let state = super::model::of(&api, &project).await.unwrap().state(&project, true);
        let shot = state.assets.iter().find(|a| a.name == "Shot").unwrap();
        let enhancing = shot.enhancing.as_ref().expect("box must expose live enhancing status while queued");
        assert_eq!(enhancing.phase, "queued");
        assert_eq!(enhancing.rewriter_label, "Qwen-4");

        // Machine Queue must show the queued speculative row with box name `"Shot"` and `state == "queued"`,
        // even if the degree-0 orchestrator is accepted on CPU (`state: "running"`, no GPU grant yet).
        let mut frame = api.machines.live_frame("rental").unwrap();
        frame.runs.push(v1::RunState {
            id: batch_row.id.to_string(),
            number: 2,
            state: "running".into(),
            ..Default::default()
        });
        api.machines.stream_test_frame("rental", frame);
        let listed = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_pic = listed.iter().find(|m| m.name == "rental").unwrap();
        let queued_live = rental_pic
            .status
            .as_ref()
            .unwrap()
            .runs
            .iter()
            .find(|r| r.id == batch_row.id.as_str())
            .expect("queued speculative rewrite must appear in Machine Queue");
        assert_eq!(queued_live.state, "queued", "orchestrator waiting on GPU must display as queued, not running");
        assert!(
            queued_live
                .run
                .as_ref()
                .unwrap()
                .display_label
                .contains("Shot"),
            "Machine Queue row must name the box: {:?}",
            queued_live.run.as_ref().unwrap().display_label
        );

        // 4. Explicit Refresh (Interactive) withdraws the waiting Batch run and asks again at Interactive!
        let api_ref = api.clone();
        let proj_id2 = project.id.clone();
        let refresh_task = tokio::spawn(async move {
            super::vlm_routes::enhance_asset(
                State(api_ref),
                Path((proj_id2, "Shot".into())),
                Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": false, "force": false}).to_string())),
            )
            .await
        });

        let interactive_row = tokio::time::timeout(Duration::from_secs(15), wait_enhance_run(Priority::Interactive))
            .await
            .expect("Refresh while Batch is waiting must withdraw Batch and submit an Interactive run");
        assert_ne!(interactive_row.id, batch_row.id);

        // The withdrawn Batch run must be canceled and hidden immediately from Machine Queue!
        tokio::time::timeout(Duration::from_secs(10), async {
            while !store.run(batch_row.id.as_str()).unwrap().unwrap().cancel_requested {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("withdrawn Batch run must be canceled promptly");
        let listed_after = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_after = listed_after.iter().find(|m| m.name == "rental").unwrap();
        assert!(
            !rental_after
                .status
                .as_ref()
                .unwrap()
                .runs
                .iter()
                .any(|r| r.id == batch_row.id.as_str()),
            "withdrawn Batch row must disappear cleanly from Machine Queue"
        );

        // Complete the Interactive replacement run and verify both callers receive the single answer.
        let outcome = json!({
            "status": "succeeded",
            "result": {
                "prompt": "A rain-slicked neon street at midnight, cinematic 35mm.",
                "rewriter": "qwen4",
                "rewriter_label": "Qwen-4",
                "checkpoint": "openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1"
            }
        });
        if interactive_row.machine.is_none() {
            store.place(interactive_row.id.as_str(), "rental").unwrap();
        }
        store.mark_sent(interactive_row.id.as_str(), "rental").unwrap();
        store
            .accept(
                interactive_row.id.as_str(),
                "rental",
                &v1::RunState { id: interactive_row.id.to_string(), number: 3, state: "running".into(), ..Default::default() },
            )
            .unwrap();
        let events = store
            .settle(interactive_row.id.as_str(), &serde_json::from_value(outcome).unwrap(), 1)
            .unwrap();
        api.calcifer.publish(&interactive_row.id, events);

        let spec_res = tokio::time::timeout(Duration::from_secs(15), spec_task).await.unwrap().unwrap().unwrap().0;
        let ref_res = tokio::time::timeout(Duration::from_secs(15), refresh_task).await.unwrap().unwrap().unwrap().0;
        assert_eq!(spec_res["status"], json!("enhanced"));
        assert_eq!(ref_res["status"], json!("enhanced"));
        assert_eq!(
            ref_res["prompt"],
            json!("A rain-slicked neon street at midnight, cinematic 35mm.")
        );

        // 5. Machine Queue Cancel (`api::cancel`) on a queued speculative run clears BOTH the
        // Machine Queue row AND the box's live `enhancing` status with calm `"canceled"` status.
        let patch_body = json!({"fields": {"prompt": "A quiet foggy harbor at dawn."}}).to_string();
        assets::patch(State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(patch_body)))
            .await
            .unwrap();
        let api_spec2 = api.clone();
        let proj_id3 = project.id.clone();
        let spec_task2 = tokio::spawn(async move {
            super::vlm_routes::enhance_asset(
                State(api_spec2),
                Path((proj_id3, "Shot".into())),
                Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
            )
            .await
        });
        let batch_row2 = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let (rows, ..) = store.runs(&RunFilter { limit: 10, ..Default::default() }).unwrap();
                if let Some(row) = rows.into_iter().find(|r| {
                    r.target.contains("prompt-enhancer/enhance")
                        && r.spec.priority == Priority::Batch
                        && r.id != batch_row.id
                }) {
                    return row;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("second speculative enhance must queue");
        tokio::time::timeout(Duration::from_secs(10), async {
            while api.enhancer.run_display_label(&batch_row2.id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        // Cancel directly via Machine Queue's run-cancel API!
        let _ = crate::api::cancel(
            State(api.clone()),
            Path(crate::api::RunPath::for_project(
                project.id.clone(),
                batch_row2.id.to_string(),
            )),
        )
        .await
        .unwrap();
        let state_canceled = super::model::of(&api, &project).await.unwrap().state(&project, true);
        let shot_canceled = state_canceled.assets.iter().find(|a| a.name == "Shot").unwrap();
        assert!(
            shot_canceled.enhancing.is_none(),
            "Machine Queue Cancel must clear box enhancing status immediately"
        );
        let spec_res2 = tokio::time::timeout(Duration::from_secs(15), spec_task2).await.unwrap().unwrap().unwrap().0;
        assert!(
            matches!(spec_res2["status"].as_str(), Some("superseded" | "canceled")),
            "Machine Queue Cancel must not flash skipped warning: {spec_res2}"
        );

        api.down().await.unwrap();
    });
}

/// Canceled `Priority::Batch` runs that hold a GPU — and canceled non-speculative-rewrite `Batch`
/// runs (such as chat summarization or shot division) — MUST remain visible in Machine Queue as
/// canceling until settled; ONLY a canceled speculative prompt-enhancement rewrite that was still
/// waiting for a GPU disappears immediately (`cl-1855`).
#[test]
fn canceled_batch_runs_stay_visible_while_holding_gpu_or_non_rewrite_cl1855() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let made = json!({"name": "Shot", "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": "A lit street at night."}});
        let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();

        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        has_qwen4(&api);
        let store = api.projects.store(&api, &project.id).await.unwrap();

        let insert_accepted = |key: &str, id: api::ids::RunId, target: &str, priority: Priority, number: u64| {
            store
                .submit(
                    key,
                    key,
                    crate::store::NewRun {
                        project: Some(project.id.clone()),
                        id: id.clone(),
                        kind: api::calcifer::Kind::Call,
                        target: target.into(),
                        hub: None,
                        machine: Some("rental".into()),
                        pinned: true,
                        spec: v1::RunSpec { priority, ..Default::default() },
                        out_dir: super::landing(&project.root),
                        warnings: vec![],
                        inputs: vec![],
                        wants: None,
                        agreed: None,
                        stays: vec![],
                        batch: String::new(),
                        job: None,
                        task: crate::store::Task::None,
                    },
                )
                .unwrap();
            store.mark_sent(id.as_str(), "rental").unwrap();
            store
                .accept(
                    id.as_str(),
                    "rental",
                    &v1::RunState { id: id.to_string(), number, state: "running".into(), ..Default::default() },
                )
                .unwrap();
        };

        // Keep rental busy with an active Normal render so speculative rewrites queue at Batch.
        let busy_render_id = api::ids::RunId::mint([11; 12]);
        insert_accepted("busy-render", busy_render_id, "minimax-h3/generate", Priority::Normal, 1);
        assert!(api.machines.ready("rental") && !api.machines.idle("rental"));

        let wait_new_enhance = async |exclude: Option<&api::ids::RunId>| {
            loop {
                let (rows, ..) = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap();
                if let Some(row) = rows.into_iter().find(|r| {
                    r.target.contains("prompt-enhancer/enhance")
                        && r.spec.priority == Priority::Batch
                        && exclude.is_none_or(|prev| &r.id != prev)
                }) {
                    return row;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };

        // (a) Canceled speculative rewrite STILL WAITING for a GPU disappears immediately.
        let api_w = api.clone();
        let proj_w = project.id.clone();
        let wait_task = tokio::spawn(async move {
            super::vlm_routes::enhance_asset(
                State(api_w),
                Path((proj_w, "Shot".into())),
                Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
            )
            .await
        });
        let batch_waiting = tokio::time::timeout(Duration::from_secs(15), wait_new_enhance(None))
            .await
            .expect("waiting speculative rewrite must be recorded");
        tokio::time::timeout(Duration::from_secs(10), async {
            while api.enhancer.run_display_label(&batch_waiting.id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        if batch_waiting.machine.is_none() {
            store.place(batch_waiting.id.as_str(), "rental").unwrap();
        }
        store.mark_sent(batch_waiting.id.as_str(), "rental").unwrap();
        store
            .accept(
                batch_waiting.id.as_str(),
                "rental",
                &v1::RunState { id: batch_waiting.id.to_string(), number: 2, state: "running".into(), ..Default::default() },
            )
            .unwrap();
        let mut frame = api.machines.live_frame("rental").unwrap();
        frame.runs.push(v1::RunState {
            id: batch_waiting.id.to_string(),
            number: 2,
            state: "running".into(),
            ..Default::default()
        });
        api.machines.stream_test_frame("rental", frame);

        let _ = crate::api::cancel(
            State(api.clone()),
            Path(crate::api::RunPath::for_project(project.id.clone(), batch_waiting.id.to_string())),
        )
        .await
        .unwrap();
        let wait_row = store.run(batch_waiting.id.as_str()).unwrap().unwrap();
        assert!(wait_row.cancel_requested && wait_row.state == crate::store::State::Accepted);

        let listed_held = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_held = listed_held.iter().find(|m| m.name == "rental").unwrap();
        assert!(
            !rental_held.status.as_ref().unwrap().runs.iter().any(|r| r.id == batch_waiting.id.as_str()),
            "canceled speculative rewrite still waiting for a GPU must disappear immediately (frame.runs path)"
        );
        // Also verify project_runs_on fallback path (absent from frame.runs).
        let mut frame_no_wait = api.machines.live_frame("rental").unwrap();
        frame_no_wait.runs.retain(|r| r.id != batch_waiting.id.as_str());
        api.machines.stream_test_frame("rental", frame_no_wait);
        let listed_proj = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_proj = listed_proj.iter().find(|m| m.name == "rental").unwrap();
        assert!(
            !rental_proj.status.as_ref().unwrap().runs.iter().any(|r| r.id == batch_waiting.id.as_str()),
            "canceled speculative rewrite still waiting for a GPU must disappear immediately (project_runs_on path)"
        );
        wait_task.abort();

        // (b) Canceled speculative rewrite HOLDING A GPU stays listed in Machine Queue as canceling.
        let patch_body = json!({"fields": {"prompt": "A stormy lighthouse at midnight."}}).to_string();
        assets::patch(State(api.clone()), Path((project.id.clone(), "Shot".into())), Ok(Bytes::from(patch_body)))
            .await
            .unwrap();
        let api_g = api.clone();
        let proj_g = project.id.clone();
        let gpu_task = tokio::spawn(async move {
            super::vlm_routes::enhance_asset(
                State(api_g),
                Path((proj_g, "Shot".into())),
                Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
            )
            .await
        });
        let batch_on_gpu = tokio::time::timeout(Duration::from_secs(15), wait_new_enhance(Some(&batch_waiting.id)))
            .await
            .expect("second speculative rewrite must be recorded");
        tokio::time::timeout(Duration::from_secs(10), async {
            while api.enhancer.run_display_label(&batch_on_gpu.id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        if batch_on_gpu.machine.is_none() {
            store.place(batch_on_gpu.id.as_str(), "rental").unwrap();
        }
        store.mark_sent(batch_on_gpu.id.as_str(), "rental").unwrap();
        store
            .accept(
                batch_on_gpu.id.as_str(),
                "rental",
                &v1::RunState { id: batch_on_gpu.id.to_string(), number: 3, state: "running".into(), gpus: vec![0], ..Default::default() },
            )
            .unwrap();
        let mut frame_gpu = api.machines.live_frame("rental").unwrap();
        frame_gpu.runs.push(v1::RunState {
            id: batch_on_gpu.id.to_string(),
            number: 3,
            state: "running".into(),
            gpus: vec![0],
            ..Default::default()
        });
        api.machines.stream_test_frame("rental", frame_gpu);

        let _ = crate::api::cancel(
            State(api.clone()),
            Path(crate::api::RunPath::for_project(project.id.clone(), batch_on_gpu.id.to_string())),
        )
        .await
        .unwrap();

        let listed_gpu = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_gpu = listed_gpu.iter().find(|m| m.name == "rental").unwrap();
        let canceling_gpu = rental_gpu
            .status
            .as_ref()
            .unwrap()
            .runs
            .iter()
            .find(|r| r.id == batch_on_gpu.id.as_str())
            .expect("canceled Batch speculative rewrite holding GPU 0 must stay visible as canceling");
        assert_eq!(canceling_gpu.gpus, vec![0]);
        assert_eq!(canceling_gpu.state, "running");
        assert!(canceling_gpu.run.as_ref().unwrap().cancel_requested);

        // Also verify project_runs_on fallback when GPU 0 is reported via StatusFrame.queue.
        let mut frame_q = api.machines.live_frame("rental").unwrap();
        frame_q.runs.retain(|r| r.id != batch_on_gpu.id.as_str());
        frame_q.queue = Some(vec![v1::Queued {
            run: batch_on_gpu.id.to_string(),
            running: true,
            width: 1,
            gpus: vec![0],
            ..Default::default()
        }]);
        api.machines.stream_test_frame("rental", frame_q);
        let listed_q = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_q = listed_q.iter().find(|m| m.name == "rental").unwrap();
        let canceling_q = rental_q
            .status
            .as_ref()
            .unwrap()
            .runs
            .iter()
            .find(|r| r.id == batch_on_gpu.id.as_str())
            .expect("canceled Batch speculative rewrite holding GPU 0 via queue must stay visible");
        assert_eq!(canceling_q.gpus, vec![0]);
        assert!(canceling_q.run.as_ref().unwrap().cancel_requested);

        // Once settled as canceled, it disappears from Machine Queue cleanly.
        let canceled_outcome: v1::Outcome = serde_json::from_value(json!({"status": "canceled"})).unwrap();
        let events = store.settle(batch_on_gpu.id.as_str(), &canceled_outcome, 1).unwrap();
        api.calcifer.publish(&batch_on_gpu.id, events);
        let listed_settled = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_settled = listed_settled.iter().find(|m| m.name == "rental").unwrap();
        assert!(
            !rental_settled
                .status
                .as_ref()
                .unwrap()
                .runs
                .iter()
                .any(|r| r.id == batch_on_gpu.id.as_str()),
            "settled canceled Batch rewrite must leave Machine Queue"
        );
        gpu_task.abort();

        // (c) Canceled non-speculative-rewrite Batch runs (chat summarization and shot division)
        // stay visible as canceling even when they do not currently hold a GPU.
        let chat_batch_id = api::ids::RunId::mint([12; 12]);
        let divide_batch_id = api::ids::RunId::mint([13; 12]);
        insert_accepted("chat-summary", chat_batch_id.clone(), "qwen4/ask", Priority::Batch, 4);
        insert_accepted("shot-divide", divide_batch_id.clone(), "_/prompt-enhancer/divide", Priority::Batch, 5);
        store.request_cancel(chat_batch_id.as_str()).unwrap();
        store.request_cancel(divide_batch_id.as_str()).unwrap();
        let mut frame_non_rw = api.machines.live_frame("rental").unwrap();
        frame_non_rw.runs.push(v1::RunState {
            id: chat_batch_id.to_string(),
            number: 4,
            state: "queued".into(),
            ..Default::default()
        });
        api.machines.stream_test_frame("rental", frame_non_rw);

        let listed_non_rw = api.machines.list_for(false, &[project.id.clone()]).await.unwrap().machines;
        let rental_non_rw = listed_non_rw.iter().find(|m| m.name == "rental").unwrap();
        let runs_non_rw = &rental_non_rw.status.as_ref().unwrap().runs;
        let chat_live = runs_non_rw
            .iter()
            .find(|r| r.id == chat_batch_id.as_str())
            .expect("canceled chat-summary Batch run must stay listed as canceling");
        assert!(chat_live.run.as_ref().unwrap().cancel_requested);
        let divide_live = runs_non_rw
            .iter()
            .find(|r| r.id == divide_batch_id.as_str())
            .expect("canceled divide Batch run must stay listed as canceling");
        assert!(divide_live.run.as_ref().unwrap().cancel_requested);

        api.down().await.unwrap();
    });
}

/// When an explicit render joins an in-flight prompt enhancement and that rewrite's run is
/// canceled in Machine Queue, the render proceeds with the typed prompt and records a clear
/// user-visible take note on the project board (while the speculative drawer stays calm) (`cl-1855`).
#[test]
fn joined_render_records_take_note_when_in_flight_rewrite_is_canceled_cl1855() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        let nodes = json!({
            "nodes": {
                "Shot": {
                    "kind": "video",
                    "minimax-h3/generate": { "prompt": "A lit street at night." },
                    "rewriter": "qwen4"
                }
            }
        });
        let applied = super::apply::apply(
            State(api.clone()),
            Path(project.id.clone()),
            Ok(Bytes::from(nodes.to_string())),
        )
        .await
        .unwrap()
        .0;
        assert!(applied.applied && applied.errors.is_empty(), "{applied:?}");

        // Idle ready machine holding Qwen-4; rewrite enters Computing once accepted with a GPU grant.
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        has_qwen4(&api);
        let store = api.projects.store(&api, &project.id).await.unwrap();

        let api_spec = api.clone();
        let proj_id = project.id.clone();
        let spec_task = tokio::spawn(async move {
            super::vlm_routes::enhance_asset(
                State(api_spec),
                Path((proj_id, "Shot".into())),
                Ok(Bytes::from(json!({"mode": "qwen4", "on": ["rental"], "speculative": true}).to_string())),
            )
            .await
        });

        let rewrite_row = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let (rows, ..) = store.runs(&RunFilter { limit: 10, ..Default::default() }).unwrap();
                if let Some(row) = rows
                    .into_iter()
                    .find(|r| r.target.contains("prompt-enhancer/enhance"))
                {
                    return row;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("speculative rewrite run must be recorded");
        tokio::time::timeout(Duration::from_secs(10), async {
            while api.enhancer.run_display_label(&rewrite_row.id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("speculative rewrite must register its box label");

        // Let the fake machine accept the run and emit its GPU grant before waiting for Computing.
        if rewrite_row.machine.is_none() {
            store.place(rewrite_row.id.as_str(), "rental").unwrap();
        }
        store.mark_sent(rewrite_row.id.as_str(), "rental").unwrap();
        let accepted = store
            .accept(
                rewrite_row.id.as_str(),
                "rental",
                &v1::RunState {
                    id: rewrite_row.id.to_string(),
                    number: 1,
                    state: "running".into(),
                    gpus: vec![0],
                    ..Default::default()
                },
            )
            .unwrap();
        let mut frame = api.machines.live_frame("rental").unwrap();
        frame.runs.push(v1::RunState {
            id: rewrite_row.id.to_string(),
            number: 1,
            state: "running".into(),
            gpus: vec![0],
            ..Default::default()
        });
        api.machines.stream_test_frame("rental", frame);
        {
            let mut live = crate::lock(&api.calcifer.live);
            let entry = live.entry(rewrite_row.id.clone()).or_default();
            entry.had_gpu = true;
            entry.width = 1;
            entry.gpu_indices = vec![0];
            entry.waits_no_more();
        }
        match accepted {
            crate::store::Acceptance::Fresh(events) => api.calcifer.publish(&rewrite_row.id, events),
            other => panic!("expected fake machine to accept speculative rewrite run, got {other:?}"),
        }
        let _ = api.calcifer.events.send((
            rewrite_row.id.clone(),
            ::api::calcifer::Event::Waiting { reason: String::new(), gpus: None },
        ));

        tokio::time::timeout(Duration::from_secs(10), async {
            while api.enhancer.is_run_waiting(&rewrite_row.id) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("speculative rewrite on idle machine must enter computing state");

        // Explicit render joins the computing rewrite (no duplicate enhance run submitted).
        super::render(
            &api,
            &project.id,
            serde_json::from_value(json!({"names": ["Shot"], "on": ["rental"]})).unwrap(),
        )
        .await
        .unwrap_or_else(|refused| panic!("{:?}", refused.0));
        tokio::time::timeout(Duration::from_secs(15), async {
            while project.rewriting.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("render must join the in-flight rewrite");

        let enhance_count = store
            .runs(&RunFilter { limit: 20, ..Default::default() })
            .unwrap()
            .0
            .into_iter()
            .filter(|r| r.target.contains("prompt-enhancer/enhance"))
            .count();
        assert_eq!(enhance_count, 1, "render must coalesce onto the computing rewrite");

        // Cancel the rewrite run in Machine Queue and settle it as canceled.
        let _ = crate::api::cancel(
            State(api.clone()),
            Path(crate::api::RunPath::for_project(project.id.clone(), rewrite_row.id.to_string())),
        )
        .await
        .unwrap();
        let canceled_outcome: v1::Outcome = serde_json::from_value(json!({"status": "canceled"})).unwrap();
        let events = store.settle(rewrite_row.id.as_str(), &canceled_outcome, 1).unwrap();
        api.calcifer.publish(&rewrite_row.id, events);

        // Render proceeds with the typed prompt...
        let render_row = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let (rows, ..) = store.runs(&RunFilter { limit: 10, ..Default::default() }).unwrap();
                if let Some(row) = rows
                    .into_iter()
                    .find(|r| r.target.contains("minimax-h3/generate"))
                {
                    return row;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("render must fall back to typed prompt after rewrite cancel");
        let payload: Value = serde_json::from_str(render_row.spec.payload.as_ref().unwrap().get()).unwrap();
        let sent_prompt = payload["prompt"]["text"]
            .as_str()
            .or_else(|| payload["prompt"].as_str())
            .unwrap_or_default();
        assert_eq!(sent_prompt, "A lit street at night.");

        // ...and records a clear user-visible take note explaining enhancement was canceled.
        let board = project.jobs.board();
        let note = board
            .said
            .iter()
            .find(|s| s.names.iter().any(|n| n == "Shot") && s.message.to_lowercase().contains("canceled"))
            .unwrap_or_else(|| panic!("expected canceled prompt-enhancement note for Shot, got: {:?}", board.said));
        assert!(
            note.message.contains("Prompt enhancement") && note.message.contains("typed prompt"),
            "unexpected take note: {}",
            note.message
        );

        // Meanwhile, the speculative drawer caller stays calm (no skipped warning banner).
        let spec_res = tokio::time::timeout(Duration::from_secs(15), spec_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .0;
        assert!(
            matches!(spec_res["status"].as_str(), Some("superseded" | "canceled")),
            "speculative drawer must not flash skipped warning: {spec_res}"
        );

        api.down().await.unwrap();
    });
}

/// The newest rewrite recorded for the box whose words are `words`, at `priority`, other than `but`.
async fn rewrite_of(api: &Arc<Api>, project: &Project, words: &str, priority: Priority, but: &[&crate::RunId]) -> crate::store::RunRow {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let of_it = |row: &crate::store::RunRow| row.target.contains("prompt-enhancer/enhance") && row.spec.priority == priority && !but.contains(&&row.id)
        && row.spec.payload.as_ref().is_some_and(|payload| payload.get().contains(words));
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let found = store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter().find(of_it);
            if let Some(row) = found.filter(|row| api.enhancer.run_display_label(&row.id).is_some()) { return row; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }).await.unwrap_or_else(|_| panic!("no rewrite of {words:?} at {priority:?}"))
}

/// A rewrite made ahead is Calcifer's: it keeps its place once whoever asked has gone on to another box, and a changed setting asks for it as
/// the box is then. New words end it, and a render takes its place as long as it has no GPU, though its machine had nothing to do (cl-1855).
#[test]
fn a_rewrite_made_ahead_outlasts_its_asker_and_follows_its_box() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        super::files_room_tests::rental(&api, "rental", 1, Some(1 << 40));
        has_qwen4(&api);
        for (name, words) in [("One", "A lit street."), ("Two", "A dark lake.")] {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": words}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let ended = async |id: &crate::RunId| {
            for _ in 0..500 {
                if store.run(id.as_str()).unwrap().unwrap().cancel_requested { return true; }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            false
        };
        let patch = async |fields: Value| {
            let _ = assets::patch(State(api.clone()), Path((project.id.clone(), "One".into())), Ok(Bytes::from(json!({"fields": fields}).to_string()))).await.unwrap();
        };
        let mut first = vec![];
        for (name, words) in [("One", "A lit street."), ("Two", "A dark lake.")] {
            let ask = json!({"mode": "qwen4", "speculative": true}).to_string();
            let asker = tokio::spawn(super::vlm_routes::enhance_asset(State(api.clone()), Path((project.id.clone(), name.into())), Ok(Bytes::from(ask))));
            first.push(rewrite_of(&api, &project, words, Priority::Batch, &[]).await);
            asker.abort();
            let _ = asker.await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(first.iter().all(|row| !store.run(row.id.as_str()).unwrap().unwrap().cancel_requested), "both keep their place");
        assert!(api.enhancer.is_run_waiting(&first[0].id), "no GPU yet: it only stands in line, on an idle machine too");

        patch(json!({"aspect_ratio": "9:16"})).await;
        let as_it_is = rewrite_of(&api, &project, "A lit street.", Priority::Batch, &[&first[0].id]).await;
        assert!(as_it_is.spec.payload.as_ref().unwrap().get().contains("9:16") && ended(&first[0].id).await);
        patch(json!({"starred": true})).await;
        super::render(&api, &project.id, serde_json::from_value(json!({"names": ["One"], "on": ["rental"]})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        rewrite_of(&api, &project, "A lit street.", Priority::Normal, &[]).await;
        assert!(ended(&as_it_is.id).await, "the render asks for it itself");

        assert!(!store.run(first[1].id.as_str()).unwrap().unwrap().cancel_requested, "the other box's still stands");
        let _ = assets::patch(State(api.clone()), Path((project.id.clone(), "Two".into())), Ok(Bytes::from(json!({"fields": {"prompt": "Rain."}}).to_string()))).await.unwrap();
        assert!(ended(&first[1].id).await, "new words end it");
        api.down().await.unwrap();
    });
}

/// A render that may go to several machines waits here for a free GPU, but not for rewrites made ahead, which would follow each other
/// there: as soon as there's nothing else before it one goes to each machine, and the others stay for whichever is free first (cl-1855).
#[test]
fn a_render_for_several_machines_waits_for_no_rewrite_made_ahead() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        for (name, n) in [("rental", 1), ("other", 2)] { super::files_room_tests::rental(&api, name, n, Some(1 << 40)); }
        let names = ["One", "Two", "Three", "Four", "Five"];
        for name in names {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": format!("A lit street, {name}.")}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let does = |jobs: &[(&str, Priority)]| for name in ["rental", "other"] {
            let mut frame = api.machines.live_frame(name).unwrap();
            let now = super::now_ms() as i64;
            frame.queue = Some(jobs.iter().enumerate().map(|(i, (run, priority))| v1::Queued {
                run: (*run).into(), function: "_/minimax-h3/generate".into(), widths: vec![1], running: i == 0, width: u32::from(i == 0),
                started_at_unix_ms: if i == 0 { now } else { 0 }, gpu_at_unix_ms: if i == 0 { now } else { 0 }, priority: *priority, ..Default::default()
            }).collect());
            api.machines.stream_test_frame(name, frame);
            api.machines.arrivals.send_modify(|n| *n += 1);
        };
        does(&[("film", Priority::Normal), ("first", Priority::Batch), ("second", Priority::Batch)]);
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = || store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter()
            .filter(|row| row.target.contains("minimax-h3/generate")).map(|row| row.machine.unwrap_or_default()).collect::<Vec<_>>();
        super::render(&api, &project.id, serde_json::from_value(json!({"names": names, "on": ["rental", "other"], "no_enhance": true, "downloads": true})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(sent().is_empty(), "another's film is on both");
        // Neither says yet what it was sent.
        for _ in 0..3 {
            does(&[("first", Priority::Batch), ("second", Priority::Batch)]);
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let mut on = sent();
        on.sort();
        let plan = || project.walker.lock().unwrap().placed.values().map(|placed| format!("{:?}", placed.soonest)).collect::<Vec<_>>();
        assert!(!on.is_empty() && on.windows(2).all(|two| two[0] != two[1]), "one to each machine, before the second rewrite: {on:?}, {:?}", plan());
        api.down().await.unwrap();
    });
}

/// A render that may go to one machine only takes the next turn there: another that may go elsewhere too isn't sent there beside it (cl-1855).
#[test]
fn a_render_for_one_machine_takes_its_turn_there() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        for (name, n) in [("rental", 1), ("other", 2)] { super::files_room_tests::rental(&api, name, n, Some(1 << 40)); }
        for name in ["Either", "Only"] {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": format!("A lit street, {name}.")}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let does = |name: &str, jobs: &[Priority]| {
            let mut frame = api.machines.live_frame(name).unwrap();
            let now = super::now_ms() as i64;
            frame.queue = Some(jobs.iter().enumerate().map(|(i, priority)| v1::Queued {
                run: format!("{name}-{i}"), function: "_/minimax-h3/generate".into(), widths: vec![1], running: i == 0, width: u32::from(i == 0),
                started_at_unix_ms: if i == 0 { now } else { 0 }, gpu_at_unix_ms: if i == 0 { now } else { 0 }, priority: *priority, ..Default::default()
            }).collect());
            api.machines.stream_test_frame(name, frame);
        };
        does("other", &[Priority::Normal; 4]);
        does("rental", &[Priority::Normal]);
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = || store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter()
            .filter(|row| row.target.contains("minimax-h3/generate")).map(|row| row.machine.unwrap_or_default()).collect::<Vec<_>>();
        let renders = async |name: &str, on: Value| {
            super::render(&api, &project.id, serde_json::from_value(json!({"names": [name], "on": on, "no_enhance": true, "downloads": true})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
            tokio::time::sleep(Duration::from_secs(2)).await;
        };
        renders("Either", json!(["rental", "other"])).await;
        let plan = || project.walker.lock().unwrap().placed.values().map(|placed| placed.soonest.machine.to_string()).collect::<Vec<_>>();
        assert_eq!((sent(), plan()), (vec![], vec!["rental".to_owned()]), "it waits, for the rental as things are");
        // Nobody is told of it: the next render's pass sees it with both renders there.
        does("rental", &[Priority::Batch; 2]);
        renders("Only", json!(["rental"])).await;
        assert_eq!(sent(), ["rental"], "both went there");
        api.down().await.unwrap();
    });
}

/// A render whose person named its machines goes to those alone, and rewrites made ahead hold back none: named to one, it goes there at once,
/// behind another's film; named to two, to the one with nothing but rewrites before it, though a third has nothing to do (cl-1861, cl-1855).
#[test]
fn a_named_render_goes_to_its_machines_alone_and_waits_for_no_rewrite_made_ahead() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = stage(root.path()).await;
        for (name, n) in [("rental", 1), ("other", 2), ("free", 3)] { super::files_room_tests::rental(&api, name, n, Some(1 << 40)); }
        for name in ["One", "Two", "Three"] {
            let made = json!({"name": name, "exact": true, "tool": "minimax-h3/generate", "fields": {"prompt": format!("A lit street, {name}.")}});
            let _ = assets::create(State(api.clone()), Path(project.id.clone()), Ok(Bytes::from(made.to_string()))).await.unwrap();
        }
        let does = |name: &str, jobs: &[(&str, Priority)]| {
            let mut frame = api.machines.live_frame(name).unwrap();
            let now = super::now_ms() as i64;
            frame.queue = Some(jobs.iter().enumerate().map(|(i, (run, priority))| v1::Queued {
                run: (*run).into(), function: "_/minimax-h3/generate".into(), widths: vec![1], running: i == 0, width: u32::from(i == 0),
                started_at_unix_ms: if i == 0 { now } else { 0 }, gpu_at_unix_ms: if i == 0 { now } else { 0 }, priority: *priority, ..Default::default()
            }).collect());
            api.machines.stream_test_frame(name, frame);
            api.machines.arrivals.send_modify(|n| *n += 1);
        };
        let busy = || {
            does("rental", &[("film", Priority::Normal), ("first", Priority::Batch)]);
            does("other", &[("second", Priority::Batch), ("third", Priority::Batch)]);
            does("free", &[]);
        };
        busy();
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let sent = |words: &str| store.runs(&RunFilter { limit: 20, ..Default::default() }).unwrap().0.into_iter()
            .filter(|row| row.target.contains("minimax-h3/generate") && row.spec.payload.as_ref().is_some_and(|payload| payload.get().contains(words)))
            .map(|row| row.machine.unwrap_or_default()).collect::<Vec<_>>();
        let render = async |names: Value, on: Value| {
            super::render(&api, &project.id, serde_json::from_value(json!({"names": names, "on": on, "no_enhance": true, "downloads": true})).unwrap()).await.unwrap_or_else(|refused| panic!("{:?}", refused.0));
        };
        let again = async || for _ in 0..3 {
            busy();
            tokio::time::sleep(Duration::from_secs(1)).await;
        };
        render(json!(["One"]), json!(["rental"])).await;
        again().await;
        assert_eq!(sent("street, One."), ["rental"], "at once, where it was named to");
        render(json!(["Two", "Three"]), json!(["rental", "other"])).await;
        again().await;
        let on = [sent("street, Two."), sent("street, Three.")].concat();
        assert_eq!(on, ["other"], "one before the rewrites there, the next waits here, and none goes to the free one");
        api.down().await.unwrap();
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

/// Cozy stops while a step of one project hangs: the others still have time to close, their databases written whole.
#[test]
fn a_step_that_hangs_leaves_the_other_projects_time_to_close() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let opened = ["hangs", "other"].map(|name| {
            let dir = root.path().join(name);
            std::fs::create_dir(&dir).unwrap();
            made_new(&api, &dir, name, false).unwrap();
            api.projects.open(&api, &dir).unwrap()
        });
        let _hangs = opened[0].step().unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
        tokio::task::block_in_place(|| api.projects.close_all_open(until));
        assert!(std::time::Instant::now() + std::time::Duration::from_secs(1) < until, "the hanging step took it all");
        for project in &opened {
            let log = project.folder.dir.join(format!("{}-wal", super::db::DB));
            assert_eq!(std::fs::metadata(&log).map_or(0, |log| log.len()), 0, "{}", log.display());
        }
        api.down().await.unwrap();
    });
}

/// A frame is taken out of a film while somebody waits for the project: the frame is kept first, and neither waits for the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_frame_taken_holds_up_nobody_who_waits_for_the_project() {
    let base = tempfile::tempdir().unwrap();
    let (api, project, _) = stage(base.path()).await;
    let walk = Walk::new(&api, &project);
    let (ffmpeg, _) = walk.host.ffmpeg().await.unwrap();
    let film = base.path().join("film.mkv");
    // One key frame: the frame near its end takes a while to come to.
    assert!(std::process::Command::new(ffmpeg).args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=60", "-c:v", "libx264", "-preset", "ultrafast", "-g", "9999", "-sc_threshold", "0"]).arg(&film).status().unwrap().success());
    let taken = tokio::spawn(async move { walk.frame("Still", &film, Some(59.0)).await });
    let root = project.root.clone();
    let reads = async { while vault::try_transition(&root).is_some() { tokio::time::sleep(Duration::from_millis(1)).await } };
    tokio::time::timeout(Duration::from_secs(30), reads).await.expect("the frame is being taken");
    let waits = tokio::task::spawn_blocking(move || vault::reads_ended(&root));
    let (taken, waited) = tokio::time::timeout(Duration::from_secs(30), async { (taken.await.unwrap(), waits.await) }).await.expect("each waits for the other");
    waited.unwrap();
    let taken = folder::hex_of(&taken.unwrap()).to_owned();
    assert!(project.folder.dir.join(folder::FILES).read_dir().unwrap().any(|file| file.unwrap().file_name().to_string_lossy().starts_with(&taken)));
    api.down().await.unwrap();
}
