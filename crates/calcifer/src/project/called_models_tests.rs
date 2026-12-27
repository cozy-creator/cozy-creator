//! A function without a model of its own is quoted what those it calls need (cl-1763).
use api::{calcifer::On, canonical_prompt::EnhancerMode, machine as v1};
use serde_json::{Map, Value, json};

use crate::enhance::PromptFor;
use super::{files_room_tests::rental, fit, host::Host, migrate_tests::build_test_api, plain_tests::deep};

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
            let models = fit::checkpoints(&api, hub, &package, function, &Map::new(), Some(&request)).await;
            models.into_iter().map(|model| (model.model, model.bytes / GB, model.components)).collect::<Vec<_>>()
        };
        let qwen4 = vec![(QWEN4.to_owned(), 37, vec![])];
        assert_eq!(reads("enhance", json!({"prompt": "a boat"})).await, qwen4);
        assert_eq!(reads("divide", json!({"prompt": "a boat", "segments": [{"start_s": 0, "end_s": 15}]})).await, qwen4);
        let official = json!({"prompt": "a boat", "mode": "official", "checkpoint": "prunaai/p-h3-image@0.2.1:prompt_upsampler"});
        assert_eq!(reads("enhance", official.clone()).await, [("prunaai/p-h3-image".to_owned(), 90, vec!["prompt_upsampler".to_owned()])]);

        let goes = async |on: &[&str]| {
            let set: Vec<On> = on.iter().map(|name| On::Machine((*name).into())).collect();
            let (chosen, offers, said, _) = super::run_on(&api, &set, hub, &package, "enhance", Some(&json!({"prompt": "a boat"})), &[], v1::JobSize::default(), 0, true, None, v1::Priority::Normal, 1, false, &[]).await;
            assert!(said.is_empty(), "{said:?}");
            let fetches: Vec<u64> = offers[0].iter().map(|offer| offer.fetch_bytes / GB).collect();
            (chosen.map(|(on, _)| on.to_string()).map_err(|refused| refused.code.clone()), fetches)
        };
        assert_eq!(goes(&["bare", "has-qwen4"]).await, (Ok("has-qwen4".into()), vec![37, 0]));
        assert_eq!(goes(&["full"]).await.0, Err("machine_disk_full".into()));

        // P-H3-Image's own rewriter is a part of its checkpoint: a machine that holds just that part has nothing to fetch.
        let part = |missing: u64| v1::ReadComponent { name: "prompt_upsampler".into(), bytes: 9 * GB, missing, ..Default::default() };
        let mut upsampler = fit::checkpoints(&api, hub, &package, "enhance", &Map::new(), Some(&official)).await;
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
            canonical: &canonical, explicit_inputs: &empty, explicit_fields: None, mode: EnhancerMode::Official,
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
