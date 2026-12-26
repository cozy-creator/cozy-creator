//! A function without a model of its own is quoted what those it calls need (cl-1763).
use api::{calcifer::On, machine as v1};
use serde_json::{Map, Value, json};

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
        assert_eq!(reads("enhance", official).await, [("prunaai/p-h3-image".to_owned(), 90, vec!["prompt_upsampler".to_owned()])]);

        let goes = async |on: &[&str]| {
            let set: Vec<On> = on.iter().map(|name| On::Machine((*name).into())).collect();
            let (chosen, offers, said) = super::run_on(&api, &set, hub, &package, "enhance", Some(&json!({"prompt": "a boat"})), &[], v1::JobSize::default(), 0, true, None, v1::Priority::Normal, 1, false, &[]).await;
            assert!(said.is_empty(), "{said:?}");
            let fetches: Vec<u64> = offers[0].iter().map(|offer| offer.fetch_bytes / GB).collect();
            (chosen.map(|(on, _)| on.to_string()).map_err(|refused| refused.code.clone()), fetches)
        };
        assert_eq!(goes(&["bare", "has-qwen4"]).await, (Ok("has-qwen4".into()), vec![37, 0]));
        assert_eq!(goes(&["full"]).await.0, Err("machine_disk_full".into()));
        api.down().await.unwrap();
    });
}
