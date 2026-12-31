//! A run is quoted by the size of the picture it edits (cl-1808).
use api::{calcifer::{MachineEstimate, On, RunRequest}, machine as v1};
use serde_json::json;

use super::{files_room_tests::rental, fit, made_new, migrate_tests::build_test_api, plain_tests::deep};

/// An edit that names no size takes its picture's. A machine that took 35.6 s for one at 4 megapixels says about 240 s for a photo of 12,
/// which took 237.5 s there. One whose only run is from before the function declared `work` has no time for either.
#[test]
fn an_edit_is_quoted_by_its_pictures_size() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let api = build_test_api(root.path());
        let film = root.path().join("film");
        std::fs::create_dir_all(&film).unwrap();
        made_new(&api, &film, "Film", false).unwrap();
        let film = api.projects.open(&api, &film).unwrap().id.clone();
        let hub = "https://hub.test";
        fit::weighs(hub, "ideogram-ai/ideogram-4-6-dev@0.1.0", 1);
        fit::weighs(hub, "qwen/qwen3-vl-8b-instruct@0.1.1", 1);
        let before = v1::TimedRun { width: 1, size: v1::JobSize { values: [("steps".to_owned(), 12.0)].into(), ..Default::default() }, ms: 9_000.0, ..Default::default() };
        let size = v1::JobSize { values: [("steps".to_owned(), 12.0), ("work".to_owned(), 38.24)].into(), ..Default::default() };
        let ran = v1::TimedRun { width: 1, size, ms: 35_634.0, ..Default::default() };
        for (machine, card, runs) in [("card", "NVIDIA RTX PRO 4500 Blackwell", vec![before.clone(), ran]), ("updated", "NVIDIA GeForce RTX 4090", vec![before])] {
            rental(&api, machine, 1, None);
            api.machines.stream_test_frame(machine, v1::StatusFrame {
                node: v1::NodeStatus { phase: v1::NodePhase::Ready, version: api::release().into(), ..Default::default() },
                gpus: vec![v1::Gpu { name: card.into(), memory_bytes: 32 << 30, ..Default::default() }],
                serving_gpus: 1,
                times: Some(vec![v1::Timed { function: "_/ideogram-4-6/generate".into(), runs, ..Default::default() }]),
                ..Default::default()
            });
        }
        let mut photo = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        photo.extend([4000u32.to_be_bytes(), 3000u32.to_be_bytes()].concat());
        photo.extend(b"\x08\x02\0\0\0\0\0\0\0\0\0\0\0IEND\xaeB`\x82");
        let photo = crate::runs::files::hold_in(&api, &film, &photo).unwrap().to_string();
        let quoted = async |machine: &str, more: serde_json::Value| -> MachineEstimate {
            let mut input = json!({"prompt": {"text": "Give image 1 a hat", "references": [{"key": "cat", "type": "image", "role": "edit", "file": photo}]}});
            input.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            let ask = RunRequest {
                target: "ideogram-4-6/generate".into(), on: vec![On::Machine(machine.into())], project: Some(film.clone()), hub: hub.into(),
                input: input.as_object().cloned(), no_enhance: true, ..Default::default()
            };
            let said = crate::runs::estimate_asked(&api, "photo", &ask, Default::default()).await.map_err(|refused| refused.0.into_message()).unwrap().0;
            said.machines[0].clone()
        };
        let takes_s = async |more| {
            let machine = quoted("card", more).await;
            (machine.finish_ms.unwrap() - machine.start_ms.unwrap()) as f64 / 1e3
        };
        let own = takes_s(json!({})).await;
        assert!((own / 237.5 - 1.0).abs() < 0.05, "{own}");
        let four = takes_s(json!({"megapixels": 4})).await;
        assert!((four / 69.0 - 1.0).abs() < 0.05, "{four}");
        for more in [json!({}), json!({"megapixels": 4})] {
            let machine = quoted("updated", more).await;
            assert_eq!((machine.finish_ms, machine.basis), (None, v1::Basis::None));
        }
        api.down().await.unwrap();
    });
}
