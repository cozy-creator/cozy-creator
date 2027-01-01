//! A box's drafts through Calcifer's real routes and `project.db`.
use std::time::Instant;

use serde_json::{Value, json};

use super::{super::plain_tests, *};

struct Page {
    http: reqwest::Client,
    at: String,
}

impl Page {
    async fn of(api: &Arc<Api>, id: &str) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}/v1/projects/{id}", listener.local_addr().unwrap());
        let routes = super::super::routes(api).with_state(api.clone());
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        Self { http: reqwest::Client::new(), at }
    }

    async fn put(&self, name: &str, id: &str, number: u32, active: bool, words: &str) -> reqwest::Response {
        self.put_at(name, id, number, 1000 + i64::from(number), active, words).await
    }

    async fn put_at(&self, name: &str, id: &str, number: u32, at_ms: i64, active: bool, words: &str) -> reqwest::Response {
        let draft = json!({ "number": number, "at_ms": at_ms, "active": active, "tool": "fixture/image", "fields": { "prompt": words } });
        self.http.put(format!("{}/assets/{name}/drafts/{id}", self.at)).json(&draft).send().await.unwrap()
    }

    async fn delete(&self, path: &str) -> reqwest::Response {
        self.http.delete(format!("{}/{path}", self.at)).send().await.unwrap()
    }

    async fn post(&self, path: &str, body: Value) {
        let answer = self.http.post(format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        assert!(answer.status().is_success(), "{path}: {}", answer.text().await.unwrap());
    }

    async fn drafts_or_none(&self, name: &str) -> Option<usize> {
        let read: Value = self.http.post(format!("{}/read", self.at)).json(&json!({ "names": [name] })).send().await.unwrap().json().await.unwrap();
        read["found"][0]["drafts"]["takes"].as_array().map(Vec::len)
    }

    async fn patch(&self, path: &str, body: Value) -> Value {
        let answer = self.http.patch(format!("{}/{path}", self.at)).json(&body).send().await.unwrap();
        let (status, said) = (answer.status(), answer.text().await.unwrap());
        assert!(status.is_success(), "{path}: {said}");
        serde_json::from_str(&said).unwrap()
    }

    /// Its drafts as a page reads them with the box: each one's id, whether it's active, and its words.
    async fn drafts(&self, name: &str) -> (u64, Vec<(String, bool, String)>) {
        let read: Value = self.http.post(format!("{}/read", self.at)).json(&json!({ "names": [name] })).send().await.unwrap().json().await.unwrap();
        let drafts: Drafts = serde_json::from_value(read["found"][0]["drafts"].clone()).unwrap_or_default();
        (drafts.rev, drafts.takes.into_iter().map(|draft| (draft.id, draft.active, draft.fields["prompt"].as_str().unwrap().to_owned())).collect())
    }
}

fn said_by(id: &str, active: bool, words: &str) -> (String, bool, String) {
    (id.into(), active, words.into())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drafts_stay_with_their_box() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let (id, dir) = (project.id.clone(), project.folder.dir.clone());
    let page = Page::of(&api, &id).await;

    let first: Drafts = page.put("Performer", "a", 2, true, "Red").await.json().await.unwrap();
    let second: Drafts = page.put("Performer", "b", 3, true, "Blue").await.json().await.unwrap();
    assert!(second.rev > first.rev);
    let both = vec![said_by("b", true, "Blue"), said_by("a", false, "Red")];
    let (rev, takes) = page.drafts("Performer").await;
    assert_eq!((takes, rev >= second.rev), (both.clone(), true), "one is active, and what's read is no earlier than what was written");
    let again: Drafts = page.put("Performer", "b", 3, true, "Blue").await.json().await.unwrap();
    assert_eq!(again.takes, second.takes, "said twice is said once");

    page.post("rename", json!({ "from": "Performer", "to": "Singer" })).await;
    assert_eq!(page.drafts("Singer").await.1, both);

    drop(project);
    api.projects.close_all_open(Instant::now() + std::time::Duration::from_secs(10));
    let project = api.projects.open(&api, &dir).unwrap();
    let (rev, takes) = page.drafts("Singer").await;
    assert_eq!(takes, both, "read again from project.db");
    assert!(rev > again.rev, "what's read after a restart is later than anything before it");

    assert!(page.delete("assets/Singer").await.status().is_success());
    page.post("history/undo", json!({})).await;
    assert_eq!(page.drafts("Singer").await.1, both, "back with its box");

    assert!(page.delete("assets/Singer/drafts/a").await.status().is_success());
    assert!(page.delete("assets/Singer/drafts/a").await.status().is_success(), "gone already");
    assert_eq!(page.drafts("Singer").await.1, [said_by("b", true, "Blue")]);

    assert!(page.delete("assets/Singer").await.status().is_success());

    assert_eq!(page.put("Singer", "c", 4, true, "Green").await.status(), 404);
    assert!(page.put("Slogan", "a.b", 1, true, "Green").await.status().is_client_error());

    // Creation chronology (`at_ms DESC`) governs draft ordering even when an older draft carries a higher speculative number (cl-1854).
    let _: Drafts = page.put_at("Slogan", "older-high", 9, 2000, false, "Older").await.json().await.unwrap();
    let latest: Drafts = page.put_at("Slogan", "newer-low", 2, 5000, true, "Newer").await.json().await.unwrap();
    let expected = vec![said_by("newer-low", true, "Newer"), said_by("older-high", false, "Older")];
    assert_eq!(latest.takes.iter().map(|d| (d.id.clone(), d.active, d.fields["prompt"].as_str().unwrap().to_owned())).collect::<Vec<_>>(), expected);
    assert_eq!(page.drafts("Slogan").await.1, expected);
    drop(project);
    api.projects.close_all_open(Instant::now() + std::time::Duration::from_secs(10));
    let _reopened = api.projects.open(&api, &dir).unwrap();
    assert_eq!(page.drafts("Slogan").await.1, expected, "creation order survives restart");
}

/// What box `name` says itself.
fn says(project: &Project, name: &str) -> (Option<String>, Map<String, Value>) {
    project.folder.reading_boxes(|written| said(written.get(name).unwrap())).unwrap()
}

fn picture(words: &str, shape: &str) -> Value {
    json!({ "prompt": words, "aspect_ratio": shape })
}

/// A Scene is its box's, whichever draft is open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_scene_stays_as_a_draft_is_opened() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    let scene = crate::project::scene_plan::tests::kiosk();
    page.post("assets", json!({ "name": "Morning", "exact": true, "kind": "scene", "tool": "", "fields": { "scene": scene } })).await;
    assert!(page.put("Morning", "a", 1, false, "Red").await.status().is_success());
    page.patch("assets/Morning/drafts/a", json!({ "active": true })).await;
    assert_eq!(project.folder.reading_boxes(|written| written.get("Morning").unwrap().get("scene").cloned()).unwrap(), Some(scene));
}

/// Another draft opened: the box says it whole, what it said stays, and one Undo takes that back. Its other fields stay whichever is open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opening_a_draft_keeps_what_the_box_said() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "Red", "steps": 4, "description": "The singer" } })).await;
    let drafts: Drafts = page.http.put(format!("{}/assets/Performer/drafts/b", page.at)).json(&json!({ "tool": "fixture/other", "fields": picture("Blue", "1:1") })).send().await.unwrap().json().await.unwrap();
    assert_eq!((drafts.takes[0].number, drafts.takes[0].at_ms > 0), (2, true), "after its take, and now");

    let answer: DraftPatched = serde_json::from_value(page.patch("assets/Performer/drafts/b", json!({ "active": true })).await).unwrap();
    let [blue, red] = &answer.drafts.takes[..] else { panic!("{:?}", answer.drafts) };
    let (red, blue) = if blue.active { (red, blue) } else { (blue, red) };
    assert_eq!((red.tool.as_deref(), &red.fields["prompt"], &red.fields["steps"], red.active), (Some("fixture/image"), &json!("Red"), &json!(4), false), "what it said is a draft");
    assert!(!red.fields.contains_key("description"));
    assert_eq!(says(&project, "Performer"), (Some("fixture/other".into()), picture("Blue", "1:1").as_object().unwrap().clone()));
    let described = || project.folder.reading_boxes(|written| written.get("Performer").unwrap().get("description").cloned()).unwrap();
    assert_eq!(described(), Some(json!("The singer")));

    // Typed in the open one, it's the box's; left, it's in the draft.
    page.patch(&format!("assets/Performer/drafts/{}", blue.id), json!({ "fields": { "prompt": "Sky blue" } })).await;
    assert_eq!(says(&project, "Performer").1["prompt"], "Sky blue");
    let back: DraftPatched = serde_json::from_value(page.patch(&format!("assets/Performer/drafts/{}", red.id), json!({ "active": true })).await).unwrap();
    assert_eq!(back.drafts.takes.iter().map(|draft| (draft.active, draft.fields["prompt"].as_str().unwrap())).collect::<std::collections::BTreeSet<_>>(), [(true, "Red"), (false, "Sky blue")].into());
    let (tool, fields) = says(&project, "Performer");
    assert_eq!((tool.as_deref(), &fields["prompt"], &fields["steps"], fields.contains_key("aspect_ratio")), (Some("fixture/image"), &json!("Red"), &json!(4), false));

    page.post("history/undo", json!({})).await;
    assert_eq!(says(&project, "Performer").1["prompt"], "Sky blue", "one step");
    assert_eq!(described(), Some(json!("The singer")));
    let open = page.drafts("Performer").await.1.into_iter().find(|(_, active, _)| *active).unwrap();
    assert_eq!(open.0, "b");

    assert_eq!(page.http.patch(format!("{}/assets/Performer/drafts/none", page.at)).json(&json!({ "active": true })).send().await.unwrap().status(), 404);
    let whole = page.http.patch(format!("{}/assets/Performer", page.at)).json(&json!({ "fields": { "drafts": {} } })).send().await.unwrap();
    assert!(whole.status().is_client_error(), "nobody writes them past their routes");
}

/// Typed in a draft that isn't open, on a project that went on since: it lands there and merges, and the box says what it did.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn typing_lands_in_the_draft_it_names() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.put("Performer", "a", 2, true, "Red").await;
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "Red" } })).await;
    page.put("Performer", "b", 3, false, "a fox in the snow").await;
    let heads = project.folder.reading_document(|_, heads| heads).unwrap();
    let typed = |at: u32, insert: &str| json!({ "typed": { "heads": heads, "fields": { "prompt": [{ "at": at, "delete": 0, "insert": insert }] } } });
    page.patch("assets/Performer/drafts/b", typed(2, "red ")).await;
    let answer = page.patch("assets/Performer/drafts/b", typed(17, " at dusk")).await;
    assert_eq!(answer["fields"]["prompt"], "a red fox in the snow at dusk");
    assert_eq!(page.drafts("Performer").await.1, [said_by("b", false, "a red fox in the snow at dusk"), said_by("a", true, "Red")]);
    assert_eq!(says(&project, "Performer").1["prompt"], "Red");

    // A mention in one follows a rename, as the box's own does.
    page.patch("assets/Performer/drafts/b", json!({ "fields": { "prompt": "<Slogan> on a wall" } })).await;
    page.post("rename", json!({ "from": "Slogan", "to": "Motto" })).await;
    assert_eq!(page.drafts("Performer").await.1[0].2, "<Motto> on a wall");
}

/// Words meant for a draft by its name are on that draft's own words, though another was open where they were typed and another window has opened it since.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draft_named_gets_its_words_though_it_was_opened_meanwhile() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    let heads = || project.folder.reading_document(|_, heads| heads).unwrap();
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "a red fox", "aspect_ratio": "1:1" } })).await;
    page.put("Performer", "a", 1, true, "a red fox").await;
    page.put("Performer", "b", 2, false, "a lighthouse").await;
    let shown = heads();
    page.patch("assets/Performer/drafts/b", json!({ "active": true })).await;
    let typed = |at: u32, insert: &str| json!({ "heads": shown, "fields": { "prompt": [{ "at": at, "delete": 0, "insert": insert }] } });
    page.patch("assets/Performer/drafts/b", json!({ "typed": typed(12, " in fog"), "fields": { "aspect_ratio": "16:9" } })).await;
    page.patch("assets/Performer/drafts/b", json!({ "typed": typed(2, "tall ") })).await;
    let said_now = says(&project, "Performer").1;
    assert_eq!((&said_now["prompt"], &said_now["aspect_ratio"]), (&json!("a tall lighthouse in fog"), &json!("16:9")));
    // And the other way round: typed where it was open, on the box's words of then, a rewrite's too.
    page.patch("assets/Performer", json!({ "fields": { "enhanced": { "flux.3-klein/image": { "prompt": "A lighthouse, lit" } } } })).await;
    let shown = heads();
    page.patch("assets/Performer/drafts/a", json!({ "active": true })).await;
    let away = json!({ "heads": shown, "fields": { "prompt": [{ "at": 24, "delete": 0, "insert": " at dawn" }], "enhanced.flux.3-klein/image.prompt": [{ "at": 14, "delete": 0, "insert": "softly " }] } });
    page.patch("assets/Performer/drafts/b", json!({ "typed": away })).await;
    let b = project.folder.reading_boxes(|written| list(written.get("Performer").unwrap()).into_iter().find(|draft| draft.id == "b").unwrap()).unwrap();
    assert_eq!((&b.fields["prompt"], &b.fields["enhanced"]["flux.3-klein/image"]["prompt"]), (&json!("a tall lighthouse in fog at dawn"), &json!("A lighthouse, softly lit")));
    page.patch("assets/Performer/drafts/b", json!({ "active": true })).await;
    let drafts = project.folder.reading_boxes(|written| list(written.get("Performer").unwrap())).unwrap();
    let fox = drafts.iter().find(|draft| draft.id == "a").unwrap();
    assert_eq!((&fox.fields["prompt"], &fox.fields["aspect_ratio"], drafts.len()), (&json!("a red fox"), &json!("1:1"), 2));
}

/// One window that goes to another draft as the page does, and then changes a setting and types before it has read the box again: both are in the box.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_right_after_opening_another_draft_is_in_that_one() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "a red fox", "aspect_ratio": "1:1" } })).await;
    page.put("Performer", "a", 1, true, "a red fox").await;
    let read_at = project.folder.reading_document(|_, heads| heads).unwrap();
    page.put("Performer", "a", 1, false, "a red fox").await;
    let went = page.patch("assets/Performer", json!({ "fields": { "prompt": "a lighthouse" }, "made_on": { "prompt": read_at } })).await;
    page.put("Performer", "b", 2, true, "a lighthouse").await;
    page.patch("assets/Performer", json!({ "fields": { "aspect_ratio": "16:9" }, "made_on": { "aspect_ratio": read_at } })).await;
    page.patch("assets/Performer", json!({ "typed": { "heads": went["heads"], "fields": { "prompt": [{ "at": 12, "delete": 0, "insert": " in fog" }] } } })).await;
    assert_eq!(says(&project, "Performer").1, *picture("a lighthouse in fog", "16:9").as_object().unwrap());
    let drafts = project.folder.reading_boxes(|written| list(written.get("Performer").unwrap())).unwrap();
    assert_eq!(drafts.iter().map(|draft| (draft.id.as_str(), draft.active)).collect::<Vec<_>>(), [("b", true), ("a", false)]);
    assert_eq!(drafts[1].fields["prompt"], "a red fox");
}

/// A draft is opened, and deleted while it's open: its words are the box's alone then, and Undo of the opening leaves them there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_opening_a_draft_thats_deleted_since_loses_no_words() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "a red fox" } })).await;
    page.put("Performer", "a", 1, true, "a red fox").await;
    page.put("Performer", "b", 2, false, "a lighthouse").await;
    page.patch("assets/Performer/drafts/b", json!({ "active": true })).await;
    page.delete("assets/Performer/drafts/b").await;
    page.http.post(format!("{}/history/undo", page.at)).json(&json!({})).send().await.unwrap();
    let words: Vec<String> = project.folder.reading_boxes(|written| {
        let held = written.get("Performer").unwrap();
        list(held).iter().filter(|draft| !draft.active).map(|draft| draft.fields["prompt"].clone()).chain(held.get("prompt").cloned()).map(|words| words.as_str().unwrap().to_owned()).collect()
    }).unwrap();
    assert_eq!(words, ["a red fox", "a lighthouse"]);
}

/// A draft is closed, and then the box or the draft is written on: Undo of the closing doesn't cover what the draft says with what the box does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_closing_a_draft_covers_none_of_its_words() {
    for of_box in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let page = Page::of(&api, &project.id).await;
        page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "a red fox" } })).await;
        page.put("Performer", "a", 1, true, "a red fox").await;
        page.patch("assets/Performer/drafts/a", json!({ "active": false })).await;
        let read: Value = page.http.get(format!("{}/history?limit=1", page.at)).send().await.unwrap().json().await.unwrap();
        let (path, words) = if of_box { ("assets/Performer", "a brass lamp") } else { ("assets/Performer/drafts/a", "a red fox at dusk") };
        page.patch(path, json!({ "fields": { "prompt": words } })).await;
        page.http.post(format!("{}/history/undo", page.at)).json(&json!({ "entry": read["entries"][0]["id"] })).send().await.unwrap();
        let (says, draft) = project.folder.reading_boxes(|written| {
            let held = written.get("Performer").unwrap();
            (held.get("prompt").cloned(), list(held).remove(0))
        }).unwrap();
        let right = if of_box { ("a brass lamp", "a red fox") } else { ("a red fox", "a red fox at dusk") };
        assert_eq!((says, &draft.fields["prompt"], draft.active), (Some(json!(right.0)), &json!(right.1), false));
    }
}

/// What was written in a draft is undone in that one, whichever is open by then, and the box goes on saying what it does. What was changed there since stays.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_goes_back_in_the_draft_that_was_written_in() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "a red fox", "aspect_ratio": "1:1" } })).await;
    page.put("Performer", "a", 1, true, "a red fox").await;
    page.put("Performer", "b", 2, false, "a lighthouse").await;
    let state = || {
        let drafts = project.folder.reading_boxes(|written| list(written.get("Performer").unwrap())).unwrap();
        let of = |fields: &Map<String, Value>| [&fields["prompt"], fields.get("aspect_ratio").unwrap_or(&Value::Null)].map(|said| said.as_str().unwrap_or("-").to_owned());
        let closed = drafts.iter().find(|draft| !draft.active).unwrap();
        (of(&says(&project, "Performer").1), closed.id.clone(), of(&closed.fields))
    };
    let is = |says: [&str; 2], id: &str, closed: [&str; 2]| (says.map(str::to_owned), id.to_owned(), closed.map(str::to_owned));
    let last = async || {
        let read: Value = page.http.get(format!("{}/history?limit=1", page.at)).send().await.unwrap().json().await.unwrap();
        read["entries"][0]["id"].as_str().unwrap().to_owned()
    };
    let steps = async |way: &str, entry: &str| page.http.post(format!("{}/history/{way}", page.at)).json(&json!({ "entry": entry })).send().await.unwrap().status().as_u16();
    let opens = async |id: &str| drop(page.patch(&format!("assets/Performer/drafts/{id}"), json!({ "active": true })).await);

    // Written while it wasn't open. The other window goes there and back.
    page.patch("assets/Performer/drafts/b", json!({ "fields": { "prompt": "a lighthouse at dusk", "aspect_ratio": "16:9" } })).await;
    let closed = last().await;
    opens("b").await;
    opens("a").await;
    assert_eq!(steps("undo", &closed).await, 200);
    assert_eq!(state(), is(["a red fox", "1:1"], "b", ["a lighthouse", "-"]));
    assert_eq!(steps("redo", &closed).await, 200);
    assert_eq!(state(), is(["a red fox", "1:1"], "b", ["a lighthouse at dusk", "16:9"]));
    // It's open by now: then its words are the box's.
    opens("b").await;
    assert_eq!(steps("undo", &closed).await, 200);
    assert_eq!(state(), is(["a lighthouse", "-"], "a", ["a red fox", "1:1"]));
    // And redone once it's closed again.
    opens("a").await;
    assert_eq!(steps("redo", &closed).await, 200);
    assert_eq!(state(), is(["a red fox", "1:1"], "b", ["a lighthouse at dusk", "16:9"]));

    // Written while it was open, undone once it's closed.
    opens("b").await;
    page.patch("assets/Performer", json!({ "fields": { "prompt": "a lighthouse in fog", "aspect_ratio": "4:3" } })).await;
    let open = last().await;
    opens("a").await;
    assert_eq!(steps("undo", &open).await, 200);
    assert_eq!(state(), is(["a red fox", "1:1"], "b", ["a lighthouse at dusk", "16:9"]));
    assert_eq!(steps("redo", &open).await, 200);
    assert_eq!(state(), is(["a red fox", "1:1"], "b", ["a lighthouse in fog", "4:3"]));

    // Written anew since, it's refused, as one that's named goes back whole or not at all.
    page.patch("assets/Performer/drafts/b", json!({ "fields": { "prompt": "two brass lamps" } })).await;
    assert_eq!((steps("undo", &open).await, steps("undo", &closed).await), (409, 409));
    assert_eq!(state(), is(["a red fox", "1:1"], "b", ["two brass lamps", "4:3"]));
    page.delete("assets/Performer/drafts/b").await;
    assert_eq!(steps("undo", &closed).await, 409);
    assert_eq!(says(&project, "Performer").1, *picture("a red fox", "1:1").as_object().unwrap());
}

/// Several drafts of several boxes are one act and one Undo, or none if one is refused. What a person was writing stays, open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn several_drafts_are_one_step() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.post("assets", json!({ "name": "Ferry", "exact": true, "kind": "image" })).await;
    page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "Mine, half wr" } })).await;
    let one = |name: &str, words: &str, open| DraftWrite { name: name.into(), tool: Some("fixture/image".into()), fields: Map::from_iter([("prompt".into(), json!(words))]), from: Some("answer-1".into()), open, ..Default::default() };
    let by_chat = |writes: Vec<DraftWrite>| {
        let (api, project) = (api.clone(), project.clone());
        async move { super::super::history::as_chat("Assistant", "chat:1".into(), async { write(&api, &project, &writes) }).await }
    };

    assert!(by_chat(vec![one("Ferry", "A ferry", true), one("Nowhere", "x", false)]).await.is_err());
    assert_eq!(page.drafts_or_none("Ferry").await, None, "none of them");
    let written = by_chat(vec![one("Performer", "At night", false), one("Performer", "At noon", false), one("Ferry", "A ferry", true)]).await.unwrap();
    assert_eq!(written.iter().map(|(_, number)| *number).collect::<Vec<_>>(), [3, 4, 1], "the person's own was the 2nd");
    let words = |drafts: Vec<(String, bool, String)>| drafts.into_iter().map(|(_, active, words)| (active, words)).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(words(page.drafts("Performer").await.1), [(true, "Mine, half wr".to_owned()), (false, "At night".to_owned()), (false, "At noon".to_owned())].into());
    assert_eq!(says(&project, "Performer").1["prompt"], "Mine, half wr");
    assert_eq!(says(&project, "Ferry").1["prompt"], "A ferry");
    let from = project.folder.reading_boxes(|written| list(written.get("Ferry").unwrap())[0].from.clone()).unwrap();
    assert_eq!(from.as_deref(), Some("answer-1"));

    page.post("history/undo", json!({})).await;
    assert_eq!(says(&project, "Ferry").1, Map::new());
    assert_eq!(page.drafts("Performer").await.1, [], "both boxes, in one step");
    assert_eq!(says(&project, "Performer").1["prompt"], "Mine, half wr");
}

/// A chat writes a draft while the person has another one open and has typed on in it, or writes that one itself. Undo of its step takes back what it wrote,
/// and leaves what they typed, also where they closed theirs meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_of_a_chats_draft_keeps_what_was_typed_in_the_open_one() {
    for (writes, closes) in [("b", false), ("b", true), ("a", false), ("a", true)] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let page = Page::of(&api, &project.id).await;
        page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "a red fox" } })).await;
        page.put("Performer", "a", 1, true, "a red fox").await;
        let typed = "a red fox at dusk, in the rain";
        page.patch("assets/Performer", json!({ "fields": { "prompt": typed } })).await;
        let write_one = DraftWrite { name: "Performer".into(), id: Some(writes.into()), tool: Some("fixture/image".into()), fields: Map::from_iter([("prompt".into(), json!("a lighthouse"))]), ..Default::default() };
        super::super::history::as_chat("Assistant", "chat:1".into(), async { write(&api, &project, &[write_one]) }).await.unwrap();
        let read: Value = page.http.get(format!("{}/history?limit=1", page.at)).send().await.unwrap().json().await.unwrap();
        if closes { page.patch("assets/Performer/drafts/a", json!({ "active": false })).await; }
        page.post("history/undo", json!({ "entry": read["entries"][0]["id"] })).await;
        let drafts = page.drafts("Performer").await.1;
        let words = if closes { drafts.iter().find(|(id, ..)| id == "a").unwrap().2.clone() } else { says(&project, "Performer").1["prompt"].as_str().unwrap().to_owned() };
        assert_eq!((words.as_str(), drafts.len()), (typed, 1), "wrote {writes}, closed: {closes}: {drafts:?}");
    }
}

/// Undo of what the assistant wrote takes its drafts whole: with what they were rewritten to since. One that a person wrote on in stays, whole too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_takes_a_draft_whole_or_leaves_it() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    let one = |words: &str| DraftWrite { name: "Performer".into(), tool: Some("fixture/image".into()), fields: Map::from_iter([("prompt".into(), json!(words))]), ..Default::default() };
    let writes = [one("At night"), one("At noon")];
    let ids = super::super::history::as_chat("Assistant", "chat:1".into(), async { write(&api, &project, &writes) }).await.unwrap();
    let put = async |id: &str, words: &str, more: Value| {
        let mut fields = json!({ "prompt": words });
        fields.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let answer = page.http.put(format!("{}/assets/Performer/drafts/{id}", page.at)).json(&json!({ "tool": "fixture/image", "fields": fields })).send().await.unwrap();
        assert!(answer.status().is_success());
    };
    put(&ids[0].0, "At night", json!({ "enhanced": { "fixture/image": { "prompt": "A dark stage." } } })).await;
    put(&ids[1].0, "At noon, in the rain", json!({})).await;
    page.post("history/undo", json!({})).await;
    let left = project.folder.reading_boxes(|written| list(written.get("Performer").unwrap())).unwrap();
    let [noon] = &left[..] else { panic!("{left:?}") };
    assert_eq!((&noon.id, noon.number, noon.tool.as_deref(), &noon.fields["prompt"]), (&ids[1].0, ids[1].1, Some("fixture/image"), &json!("At noon, in the rain")));
}

/// The same with a draft that the assistant opened: written on in, it stays open and so does what the box said before. Untouched, all of it goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_mixes_no_open_draft_with_the_one_before() {
    for typed in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = plain_tests::stage(root.path()).await;
        let page = Page::of(&api, &project.id).await;
        page.patch("assets/Performer", json!({ "tool": "fixture/image", "fields": { "prompt": "Mine", "steps": 4 } })).await;
        let write_one = DraftWrite { name: "Performer".into(), tool: Some("fixture/image".into()), fields: Map::from_iter([("prompt".into(), json!("A ferry at night"))]), open: true, ..Default::default() };
        super::super::history::as_chat("Assistant", "chat:1".into(), async { write(&api, &project, &[write_one]) }).await.unwrap();
        let chats = {
            let said: Value = page.http.get(format!("{}/history?limit=5", page.at)).send().await.unwrap().json().await.unwrap();
            said["entries"].as_array().unwrap().iter().find(|entry| entry["words"].as_str().unwrap().contains("draft")).unwrap_or_else(|| panic!("{said}"))["id"].clone()
        };
        if typed {
            page.patch("assets/Performer", json!({ "fields": { "prompt": "A ferry at night, in the rain" } })).await;
        }
        let undone = page.http.post(format!("{}/history/undo", page.at)).json(&json!({ "entry": chats })).send().await.unwrap();
        assert!(typed || undone.status().is_success(), "{}", undone.text().await.unwrap());
        let (says, drafts) = (says(&project, "Performer").1, page.drafts("Performer").await.1);
        let words = drafts.iter().map(|(_, active, words)| (*active, words.as_str())).collect::<std::collections::BTreeSet<_>>();
        match typed {
            false => assert_eq!((&says["prompt"], &says["steps"], drafts.len()), (&json!("Mine"), &json!(4), 0)),
            true => {
                assert_eq!((&says["prompt"], says.get("steps")), (&json!("A ferry at night, in the rain"), None));
                assert_eq!(words, [(true, "A ferry at night"), (false, "Mine")].into(), "the open one's words are the box's");
            }
        }
    }
}

/// Undone past its creation and back again, a box has the drafts that were written meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_box_comes_back_with_its_drafts() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let page = Page::of(&api, &project.id).await;
    page.post("assets", json!({ "name": "Ferry", "exact": true, "kind": "image" })).await;
    page.put("Ferry", "a", 1, false, "A ferry").await;
    page.post("history/undo", json!({})).await;
    assert!(project.folder.reading_boxes(|written| written.get("Ferry").is_none()).unwrap());
    page.post("history/redo", json!({})).await;
    assert_eq!(page.drafts("Ferry").await.1, [said_by("a", false, "A ferry")]);
}

/// What an earlier Cozy kept beside the project is in its boxes once it's opened, and nowhere else.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drafts_kept_beside_the_project_move_into_it() {
    let root = tempfile::tempdir().unwrap();
    let (api, project, _) = plain_tests::stage(root.path()).await;
    let (id, dir) = (project.id.clone(), project.folder.dir.clone());
    let held = project.folder.reading_boxes(|written| id_of(written.get("Performer").unwrap())).unwrap();
    project.folder.journal_write(|tx| {
        tx.execute_batch("CREATE TABLE project_drafts (box TEXT NOT NULL, id TEXT NOT NULL, number INTEGER NOT NULL, at_ms INTEGER NOT NULL, active INTEGER NOT NULL, record TEXT NOT NULL, gone_ms INTEGER, PRIMARY KEY (box, id)) STRICT, WITHOUT ROWID;")?;
        for (box_id, id, active, words) in [(held.as_str(), "a", 0, "Red"), (held.as_str(), "b", 1, "Blue"), ("a-deleted-box", "c", 1, "Gone")] {
            tx.execute("INSERT INTO project_drafts (box, id, number, at_ms, active, record) VALUES (?1, ?2, 2, ?3, ?4, ?5)", params![box_id, id, 1000 + active, active, json!(["fixture/image", { "prompt": words }]).to_string()])?;
        }
        // The same opening gives it its secret for what it has on rentals.
        tx.execute("DELETE FROM meta WHERE key = 'store_secret'", [])?;
        Ok(())
    }).unwrap();
    let mut secrets = vec![];
    drop(project);
    api.projects.close_all_open(Instant::now() + std::time::Duration::from_secs(10));
    // Opened by somebody's edit: that one's Undo takes back only itself.
    let page = Page::of(&api, &id).await;
    page.patch("assets/Slogan", json!({ "fields": { "text": "Closed" } })).await;
    page.post("history/undo", json!({})).await;
    for _ in 0..2 {
        let project = api.projects.open(&api, &dir).unwrap();
        assert_eq!(page.drafts("Performer").await.1, [said_by("b", true, "Blue"), said_by("a", false, "Red")]);
        assert!(project.folder.journal_read(beside).unwrap().is_none());
        secrets.push(project.folder.journal_read(|conn| crate::project::db::store_secret(conn, &id)).unwrap().expect("a secret"));
        assert_eq!(project.folder.reading_boxes(|written| written.get("Slogan").unwrap().get("text").cloned()).unwrap(), Some(json!("Open late")));
        drop(project);
        api.projects.close_all_open(Instant::now() + std::time::Duration::from_secs(10));
    }
    assert!(*secrets[0] == *secrets[1], "it keeps its secret");
}
