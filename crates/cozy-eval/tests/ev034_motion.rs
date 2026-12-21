use cozy_eval::manifest::BenchmarkSuite;
use serde_json::{Value, json};

fn suite(track: &str, direction: Option<&str>) -> Value {
    let mut item = json!({"id":"motion", "track":track, "prompt":"controlled sequence"});
    if let Some(direction) = direction {
        item["required_motion"] = json!(direction);
    }
    json!({"suite_name":"motion-fixture", "items":[item]})
}

#[test]
fn motion_is_a_typed_video_only_requirement() {
    assert!(serde_json::from_value::<BenchmarkSuite>(suite("video", Some("maybe"))).is_err());
    let image: BenchmarkSuite = serde_json::from_value(suite("t2i", Some("left"))).unwrap();
    assert!(image.validate().is_err());
    for direction in [None, Some("left"), Some("right"), Some("up"), Some("down")] {
        let original = suite("video", direction);
        let decoded: BenchmarkSuite = serde_json::from_value(original.clone()).unwrap();
        decoded.validate().unwrap();
        let item = &serde_json::to_value(decoded).unwrap()["items"][0];
        assert_eq!(
            item.get("required_motion"),
            original["items"][0].get("required_motion")
        );
    }
}
