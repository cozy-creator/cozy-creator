//! What a box on Auto is made with, where Qwen4's answer is given by the test (cr-820).
use std::{sync::Arc, time::Duration};

use api::{calcifer::project::AutoRouteProvenance, machine as v1};
use serde_json::json;

use super::{Project, called_models_tests::{comes, free, held, here, makes, renders, room_for_10, soon}, files_room_tests::rental, fit, plain_tests::deep};
use crate::{api::Api, runs::tests::up, store::{RunFilter, RunJournal as _, RunRow}};

const GB: u64 = 1_000_000_000;
/// Klein takes 2 GB in all, Qwen-Image 69.
const WEIGHTS: [(&str, u64); 6] = [
    ("black-forest-labs/flux-3-klein@0.1.0", 1), ("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0", 1),
    ("qwen/qwen-image-2.1@0.1.0", 57), ("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1", 10), ("madebyollin/texture-fix-vae@0.3.0", 1), ("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1", 1),
];
const BOTH: &str = r#"{"tool":"qwen-image-2/image","rationale":"It writes the sign best.","others":["flux.3-klein/image"]}"#;
const QWEN_ALONE: &str = r#"{"tool":"qwen-image-2/image"}"#;

/// A rental with room for 10 GB, and what the models take.
async fn stage(root: &std::path::Path) -> (Arc<Api>, Arc<Project>) {
    let (api, project) = room_for_10(root).await;
    let hub = api.machines.hubs.default_origin();
    // The others are too large for it. One whose size nobody says would count as if there were room.
    for package in ["ideogram-4-6", "minimax-h3-image", "p-h3-image"] {
        let interface = api::builtins::find(package).unwrap().interface();
        for model in interface.callables.iter().flat_map(|callable| &callable.models).filter_map(|slot| slot.default.as_deref()) {
            fit::weighs(&hub, api::model_ref::components(model).0, 30 * GB);
        }
    }
    WEIGHTS.iter().for_each(|(model, gb)| fit::weighs(&hub, model, gb * GB));
    up(&api, root, "rental");
    (api, project)
}

/// `machine` holds all of `models` and nothing else, and is as `too` makes it.
fn holds(api: &Api, machine: &str, models: &[(&str, u64)], too: impl Fn(&mut v1::StatusFrame)) {
    let mut frame = api.machines.frame(machine).unwrap();
    frame.models = models.iter().map(|(written, gb)| {
        let (model, release) = written.split_once('@').unwrap_or((written, ""));
        let held = v1::Checkpoint { tree: format!("sha256:{written}"), manifest: "sha256:header".into(), release: release.into(), role: "model".into(), bytes: gb * GB, held_bytes: gb * GB, complete: Some(true), ..Default::default() };
        v1::Model { model: model.into(), checkpoints: vec![held], ..Default::default() }
    }).collect();
    too(&mut frame);
    api.machines.stream_test_frame(machine, frame);
    api.calcifer.machine_changed();
}

/// A LoRA (`lora`) or checkpoint (`model`) for Klein, as the Hub's list has it.
fn on_the_hub(api: &Api, name: &str, role: &str) {
    let card = json!({"model": {"org": "acme", "name": name, "created_at": "2026-12-01T00:00:00Z", "role": role, "family": "flux-3-klein", "triggers": [], "strength": 0.8, "tags": ["ink"]}, "releases": [], "checkpoints": []});
    api.machines.hubs.model_tags.record_card(&api.machines.hubs.default_origin(), &serde_json::from_value(card).unwrap());
}

/// Another rental, with room for everything.
fn second(api: &Arc<Api>, root: &std::path::Path) {
    rental(api, "second", 7, Some(1 << 40));
    let mut frame = api.machines.frame("second").unwrap();
    frame.node.worker_id = "second's".into();
    frame.disk = Some(v1::Disk { total_bytes: 900 * GB, free_bytes: 600 * GB, reserve_bytes: 50 * GB, ..Default::default() });
    api.machines.stream_test_frame("second", frame);
    up(api, root, "second");
}

async fn makes_auto(api: &Arc<Api>, project: &Project, on: &[&str]) {
    makes(api, project, "Box", "cozy/auto").await;
    project.folder.edit(|written| written.set("Box", json!({"node_kind": "image"}).as_object().unwrap())).unwrap();
    renders(api, project, json!({"names": ["Box"], "on": on, "no_enhance": true})).await;
}

async fn runs(api: &Arc<Api>, project: &Project) -> Vec<RunRow> {
    let store = api.projects.store(api, &project.id).await.unwrap();
    let (mut runs, ..) = store.runs(&RunFilter { limit: 16, ..Default::default() }).unwrap();
    runs.sort_by_key(|run| run.number);
    runs
}

/// The project's `n`th run, once it's asked.
async fn nth(api: &Arc<Api>, project: &Project, n: usize) -> RunRow {
    comes(project, "its run", async { loop {
        if let Some(run) = runs(api, project).await.into_iter().nth(n) { return run }
        assert!(project.jobs.board().ended.is_none(), "{:?}", project.jobs.board().ended);
        tokio::time::sleep(Duration::from_millis(20)).await;
    } }).await
}

/// Qwen4 is asked, and says `answer`.
async fn answers(api: &Arc<Api>, project: &Project, answer: &str) -> RunRow {
    let run = nth(api, project, 0).await;
    assert!(run.target.contains("qwen4/ask"), "{}", run.target);
    let store = api.projects.store(api, &project.id).await.unwrap();
    let machine = run.machine.clone().unwrap();
    store.mark_sent(run.id.as_str(), &machine).unwrap();
    let running = v1::RunState { id: run.id.to_string(), number: run.number, state: "running".into(), ..Default::default() };
    store.accept(run.id.as_str(), &machine, &running).unwrap();
    api.calcifer.ended_here(&run.id, Ok(json!({"texts": [answer], "finish_reason": "stop"})));
    run
}

/// The run that makes the box, and what's kept with its take.
async fn made(api: &Arc<Api>, project: &Project, n: usize) -> (RunRow, AutoRouteProvenance) {
    let run = nth(api, project, n).await;
    let routed = soon(async { loop {
        let walk = project.folder.walk_now().unwrap();
        if let Some(pending) = walk.pending.values().find(|pending| pending.asset == "Box" && pending.run == run.number) { return pending.version.routed.clone() }
        tokio::time::sleep(Duration::from_millis(20)).await;
    } }).await;
    (run, routed.expect("Auto chose for it"))
}

/// The second model Qwen4 named makes it where the first has no room; its take says which would have suited better, and Qwen4 is asked once.
#[test]
fn a_model_without_room_leaves_it_to_the_next() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        free(&api, 300);
        makes_auto(&api, &project, &["rental"]).await;
        let asked = nth(&api, &project, 0).await;
        free(&api, 60);
        answers(&api, &project, BOTH).await;
        let (run, routed) = made(&api, &project, 1).await;
        assert!(run.target.contains("flux.3-klein/image"), "{}", run.target);
        let better = routed.better.unwrap();
        assert_eq!((better.tool.as_str(), better.rationale.as_deref()), ("qwen-image-2/image", Some("It writes the sign best.")));
        assert_eq!(better.line, "Qwen Image 2.1 would suit this better and takes 69 GB.");
        assert_eq!((routed.tool.as_str(), routed.rationale, routed.warnings), ("flux.3-klein/image", None, vec![]));
        assert_eq!(runs(&api, &project).await.len(), 2);
        // Told a size or what's installed, Qwen4 goes by that.
        assert!(!["here:", "size:", " GB"].iter().any(|word| asked.spec.payload.as_ref().unwrap().get().contains(word)));
        api.down().await.unwrap();
    });
}

/// With no other named it waits, as a box that names the model does, and nothing of it is sent.
#[test]
fn a_box_on_auto_waits_for_room_as_any_other() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        free(&api, 300);
        makes_auto(&api, &project, &["rental"]).await;
        nth(&api, &project, 0).await;
        free(&api, 60);
        answers(&api, &project, QWEN_ALONE).await;
        soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!(held(&project), ["This needs 69 GB of models, and rental has room for 10 GB."]);
        assert_eq!(runs(&api, &project).await.len(), 1);
        free(&api, 300);
        let (run, routed) = made(&api, &project, 1).await;
        assert!(run.target.contains("qwen-image-2/image") && routed.better.is_none(), "{}: {routed:?}", run.target);
        assert_eq!(runs(&api, &project).await.len(), 2, "Qwen4 is asked once");
        api.down().await.unwrap();
    });
}

/// It goes to the one of its machines that has room for it.
#[test]
fn a_box_on_auto_goes_where_there_is_room() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        second(&api, root.path());
        makes_auto(&api, &project, &["rental", "second"]).await;
        answers(&api, &project, BOTH).await;
        let (run, routed) = made(&api, &project, 1).await;
        assert_eq!((run.machine.as_deref(), run.target.contains("qwen-image-2/image"), routed.better), (Some("second"), true, None));
        api.down().await.unwrap();
    });
}

/// No machine has room for Qwen4: the fixed order counts, its first has no room either, and its take says why nobody was asked.
#[test]
fn without_room_for_qwen4_the_first_that_can_run_makes_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        makes_auto(&api, &project, &["rental"]).await;
        let (run, routed) = made(&api, &project, 0).await;
        assert!(run.target.contains("flux.3-klein/image"), "{}", run.target);
        assert_eq!((routed.better, routed.router_model), (None, None));
        let [why] = routed.warnings.as_slice() else { panic!("{:?}", routed.warnings) };
        assert!(why.starts_with("Qwen4 couldn't be asked which model suits: ") && why.contains("37 GB") && !why.contains("no GPU"), "{why}");
        api.down().await.unwrap();
    });
}

/// On a person's own computer the one that's there makes it, though the better one would have room; with both there, the better one.
#[test]
fn what_is_on_ones_own_computer_goes_first() {
    deep(async {
        for (there, chosen) in [(&WEIGHTS[..2], "flux.3-klein/image"), (&WEIGHTS[..], "qwen-image-2/image")] {
            let root = tempfile::tempdir().unwrap();
            let (api, project) = stage(root.path()).await;
            let _runs = here(&api, 800, 100);
            holds(&api, "local", &[there, &[(crate::vlm::default_qwen4_checkpoint(), 37)]].concat(), |_| {});
            up(&api, root.path(), "local");
            makes_auto(&api, &project, &["local"]).await;
            answers(&api, &project, BOTH).await;
            let (run, routed) = made(&api, &project, 1).await;
            assert!(run.target.contains(chosen), "{} isn't {chosen}", run.target);
            assert_eq!(routed.better.is_some(), there.len() == 2);
            api.down().await.unwrap();
        }
    });
}

/// Where Qwen4 can't be asked and nothing else has room either, the box waits; once there's room Qwen4 is asked, and what it says counts.
#[test]
fn qwen4_is_asked_once_a_waiting_box_has_room() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        free(&api, 50);
        makes_auto(&api, &project, &["rental"]).await;
        comes(&project, "the wait for room", async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert!(runs(&api, &project).await.is_empty());
        free(&api, 300);
        answers(&api, &project, r#"{"tool":"flux.3-klein/image","rationale":"It suits."}"#).await;
        let (run, routed) = made(&api, &project, 1).await;
        assert!(run.target.contains("flux.3-klein/image"), "{}", run.target);
        assert_eq!((routed.rationale.as_deref(), routed.warnings), (Some("It suits."), vec![]));
        api.down().await.unwrap();
    });
}

/// A checkpoint that lies on a machine without a GPU isn't there for Auto; a LoRA of the person's own is, wherever the box goes.
#[test]
fn what_lies_on_a_machine_without_a_gpu_isnt_there_for_auto() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        on_the_hub(&api, "ink", "lora");
        ["bare", "there"].iter().for_each(|model| on_the_hub(&api, model, "model"));
        let _runs = here(&api, 800, 100);
        holds(&api, "local", &[("acme/ink", 1), ("acme/bare", 1), WEIGHTS[0], WEIGHTS[1]], |frame| frame.gpus.clear());
        holds(&api, "rental", &[("acme/there", 1)], |_| {});
        for on in [vec!["local", "rental"], vec!["rental"]] {
            let on = on.into_iter().map(|name| api::calcifer::On::Machine(name.into())).collect();
            let input = crate::router::RouteInput { node_kind: "image".into(), original_prompt: "an ink drawing".into(), mentions: vec![], user_params: Default::default(), images: vec![], on };
            let prepared = crate::router::prepare_route_with_api(&api, Some(&project.id), "", input, false).await.unwrap();
            assert_eq!(prepared.catalog.loras.iter().map(|lora| lora.model.as_str()).collect::<Vec<_>>(), ["acme/ink"]);
            assert_eq!(prepared.catalog.checkpoints.iter().map(|model| model.model.as_str()).collect::<Vec<_>>(), ["acme/there"]);
        }
        api.down().await.unwrap();
    });
}

/// On a rental the best model makes it, though another one lies there already. So it does where the person's own computer could make it as well:
/// that has the other one installed, but the best would go to the rental.
#[test]
fn on_a_rental_the_best_goes_before_what_lies_there() {
    deep(async {
        for on in [vec!["rental"], vec!["local", "rental"]] {
            let root = tempfile::tempdir().unwrap();
            let (api, project) = stage(root.path()).await;
            let _runs = here(&api, 800, 100);
            up(&api, root.path(), "local");
            free(&api, 300);
            ["local", "rental"].iter().for_each(|machine| holds(&api, machine, &WEIGHTS[..2], |_| {}));
            makes_auto(&api, &project, &on).await;
            answers(&api, &project, BOTH).await;
            let (run, routed) = made(&api, &project, 1).await;
            assert_eq!((run.machine.as_deref(), run.target.contains("qwen-image-2/image"), routed.better), (Some("rental"), true, None), "{on:?}: {}", run.target);
            api.down().await.unwrap();
        }
    });
}

/// Where the rental has no room for the best and it would be downloaded to the person's own computer, what's installed makes it.
#[test]
fn nothing_is_downloaded_to_ones_own_computer_for_a_better_model() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        let _runs = here(&api, 800, 100);
        up(&api, root.path(), "local");
        free(&api, 300);
        holds(&api, "local", &WEIGHTS[..2], |_| {});
        makes_auto(&api, &project, &["local", "rental"]).await;
        nth(&api, &project, 0).await;
        free(&api, 60);
        answers(&api, &project, BOTH).await;
        let (run, routed) = made(&api, &project, 1).await;
        assert!(run.target.contains("flux.3-klein/image") && routed.better.is_some(), "{}", run.target);
        api.down().await.unwrap();
    });
}

/// How much the better model takes is said for the machine that had no room for it, not for one that couldn't make the box at all.
#[test]
fn the_better_model_is_measured_where_it_had_no_room() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project) = stage(root.path()).await;
        let _runs = here(&api, 800, 100);
        holds(&api, "local", &WEIGHTS[2..], |frame| frame.gpus.clear());
        up(&api, root.path(), "local");
        free(&api, 300);
        makes_auto(&api, &project, &["local", "rental"]).await;
        nth(&api, &project, 0).await;
        free(&api, 60);
        answers(&api, &project, BOTH).await;
        let (run, routed) = made(&api, &project, 1).await;
        assert_eq!((run.machine.as_deref(), run.target.contains("flux.3-klein/image")), (Some("rental"), true));
        assert_eq!(routed.better.unwrap().line, "Qwen Image 2.1 would suit this better and takes 69 GB.");
        api.down().await.unwrap();
    });
}

/// A LoRA that only one of a person's machines has may be chosen, and the box goes there. Where that one can't make it, the LoRA goes along, as
/// one that a person names does.
#[test]
fn a_lora_that_one_machine_has_is_used() {
    deep(async {
        for (full, goes_to) in [(false, "second"), (true, "rental")] {
            let root = tempfile::tempdir().unwrap();
            let (api, project) = stage(root.path()).await;
            second(&api, root.path());
            free(&api, 300);
            on_the_hub(&api, "ink", "lora");
            fit::weighs(&api.machines.hubs.default_origin(), "acme/ink", GB / 2);
            holds(&api, "rental", &WEIGHTS[..2], |_| {});
            holds(&api, "second", &[&WEIGHTS[..2], &[("acme/ink", 1)]].concat(), |_| {});
            makes_auto(&api, &project, &["rental", "second"]).await;
            nth(&api, &project, 0).await;
            if full {
                holds(&api, "second", &[("acme/ink", 1)], |frame| frame.disk = Some(v1::Disk { total_bytes: 900 * GB, free_bytes: 50 * GB, reserve_bytes: 50 * GB, ..Default::default() }));
            }
            let asked = answers(&api, &project, r#"{"tool":"flux.3-klein/image","loras":[{"model":"acme/ink","strength":0.8}]}"#).await;
            assert!(asked.spec.payload.unwrap().get().contains("- acme/ink | fam:flux-3-klein"));
            let (run, routed) = made(&api, &project, 1).await;
            assert_eq!((run.machine.as_deref(), routed.loras.iter().map(|lora| lora.model.as_str()).collect::<Vec<_>>()), (Some(goes_to), vec!["acme/ink"]), "{full}");
            api.down().await.unwrap();
        }
    });
}

/// Of models that all suit, Cozy's own go before somebody else's package, unless the person names that. What Qwen4 said stays with the take.
#[test]
fn common_models_go_first_unless_another_is_named() {
    let plan = |tool: &str, title: &str, words: &str| -> crate::router::AutoRoutePlan {
        let provenance = json!({"tool": tool, "prompt": words, "rationale": format!("{title} suits.")});
        serde_json::from_value(json!({"model_key": tool, "tool": tool, "title": title, "prompt_field": "prompt", "models_override": null, "lora_override": null, "params": {}, "prompt": words, "negative_prompt": null, "provenance": provenance})).unwrap()
    };
    let first = |words: &str, tools: &[(&str, &str)]| {
        let mut plans: Vec<_> = tools.iter().map(|(tool, title)| plan(tool, title, words)).collect();
        super::auto::common_first(&mut plans);
        assert_eq!(plans.len(), tools.len());
        (plans[0].tool.clone(), plans[0].provenance.rationale.clone().unwrap())
    };
    let (theirs, klein, ideogram) = (("acme/photo-xl/generate", "Photo XL"), ("flux.3-klein/image", "FLUX.3 Klein"), ("ideogram-4-6/image", "Ideogram 4.6"));
    assert_eq!(first("a kettle", &[theirs, klein, ideogram]), ("flux.3-klein/image".into(), "Common models go first on another machine. Qwen4 had named Photo XL: Photo XL suits.".into()));
    assert_eq!(first("a kettle", &[ideogram, theirs]).0, "ideogram-4-6/image");
    for named in ["a fox, made with photo xl", "a fox by acme/photo-xl"] {
        assert_eq!(first(named, &[theirs, klein]), ("acme/photo-xl/generate".into(), "Photo XL suits.".into()));
    }
    assert_eq!(first("a kettle", &[theirs]).0, "acme/photo-xl/generate", "nothing else suits");
}
