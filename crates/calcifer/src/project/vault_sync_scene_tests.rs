//! A Scene that two computers change before they sync (cl-1955): what stands in it by different names merges.
use super::*;
use crate::project::scene_plan::tests::kiosk;
use serde_json::{Value, json};
use undo::ask;

fn scene(dir: &FsPath) -> Value {
    names::opened(dir).written.boxes[0].get("scene").cloned().unwrap()
}

/// One computer turns Orla and the other sends Bastian elsewhere, and each adds a shot. All of it stands on both, and Undo takes back the
/// newest change alone, whichever computer made it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_computers_move_two_people() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| {
            written.stamp_vocab();
            written.boxes[0].fields = vec![("node_kind".to_owned(), json!("scene")), ("scene".to_owned(), kiosk())];
        });
        f.replicas().await;
        let (a, b) = (calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await);
        let shot = |nth: f64| json!({"nth": nth, "place": "Kiosk", "seconds": 5, "view": {"shows": ["counter"], "size": "wide"}});
        let (mut on_a, mut on_b) = (kiosk(), kiosk());
        on_a["shots"]["Before"] = shot(0.5);
        on_b["shots"]["After"] = shot(3.0);
        for (of, first, change) in [(&a, on_a, ("Orla", "facing", "Bastian")), (&b, on_b, ("Bastian", "place", "Kiosk"))] {
            let mut then = first.clone();
            then["people"][change.0][change.1] = json!(change.2);
            for scene in [first, then] {
                let (status, said) = ask("PATCH", of, "assets/one", json!({"fields": {"scene": scene}})).await;
                assert_eq!(status, 200, "{said}");
            }
        }
        for of in if b_first { [&b, &a, &b] } else { [&a, &b, &a] } {
            f.sync_open(&of.1, &of.0).await.unwrap();
        }
        let mut both = kiosk();
        both["shots"]["Before"] = shot(0.5);
        both["shots"]["After"] = shot(3.0);
        both["people"]["Orla"]["facing"] = json!("Bastian");
        both["people"]["Bastian"]["place"] = json!("Kiosk");
        assert_eq!((scene(&a.1), scene(&b.1)), (both.clone(), both.clone()), "B first {b_first}");

        let (status, said) = ask("POST", &a, "history/undo", json!({})).await;
        assert_eq!(status, 200, "{said}");
        both["people"]["Bastian"] = json!({});
        assert_eq!(scene(&a.1), both, "B first {b_first}");
    }
}
