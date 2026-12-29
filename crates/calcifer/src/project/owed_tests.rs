//! No render leaves its walk without a word (cl-1833): the ways it could, each until it's owed again or its box says why.
use std::{collections::HashSet, sync::Arc, time::Duration};

use futures_util::stream::FuturesUnordered;
use serde_json::json;

use api::error::Error;
use super::{Done, Project, STOPPING, Walk, called_models_tests::{free, held, makes, renders, room_for_10, soon}, folder::{Ask, Pending, WalkFile}, plain_tests::deep, unfinished};
use crate::{api::Api, store::RunJournal as _};

/// Boat's render waits for room on the rental. `deep`.
async fn boat_waits(root: &std::path::Path) -> (Arc<Api>, Arc<Project>, Ask) {
    let (api, project) = room_for_10(root).await;
    free(&api, 52);
    makes(&api, &project, "Boat", "p-h3-image/generate").await;
    project.folder.set_machines(&["rental".into()]).unwrap();
    renders(&api, &project, json!({"names": ["Boat"], "on": [], "no_enhance": true})).await;
    soon(async { while held(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
    let ask = walk(&project).walk.asks[0].clone();
    (api, project, ask)
}

fn walk(project: &Project) -> WalkFile { project.folder.walk_now().unwrap() }

fn owes(project: &Project) -> Vec<String> { walk(project).walk.asks.iter().flat_map(|ask| ask.takes.iter()).map(|take| take.key.clone()).collect() }

/// The code of why `name` failed last.
fn why(project: &Project, name: &str) -> Option<String> {
    project.folder.lock().unwrap().asset(name).and_then(|held| held.failed.as_ref()).map(|failed| failed.error.code.clone())
}

fn sent(ask: &Ask) -> Pending {
    let take = ask.takes[0].clone();
    serde_json::from_value(json!({"job": take.key, "ask": ask.id, "asset": take.asset, "version": {}, "target": take.target, "take": take})).unwrap()
}

/// Every machine it could go to has stopped.
#[test]
fn a_render_no_machine_takes_says_so() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, ask) = boat_waits(root.path()).await;
        Walk::new(&api, &project).unsent(&ask, &ask.takes[0].key, "Boat").unwrap();
        assert_eq!((owes(&project), why(&project, "Boat").as_deref()), (vec![], Some("not_sent")));
        api.down().await.unwrap();
    });
}

/// Its turn comes, and the walk no longer holds its words.
#[test]
fn a_render_whose_words_are_gone_says_so() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = boat_waits(root.path()).await;
        project.walker.lock().unwrap().readings.clear();
        free(&api, 60);
        soon(async { while !walk(&project).walk.asks.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!(why(&project, "Boat").as_deref(), Some("render_lost"));
        api.down().await.unwrap();
    });
}

/// It waits for room, and then which machines its project chose can't be read: it ends with that, and no longer waits.
#[test]
fn a_render_thats_held_says_when_its_machines_cant_be_read() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, _) = boat_waits(root.path()).await;
        let db = rusqlite::Connection::open(project.folder.dir.join(super::db::DB)).unwrap();
        assert_eq!(db.execute("UPDATE meta SET value = 'rental' WHERE key = 'machines'", []).unwrap(), 1);
        drop(db);
        api.calcifer.machine_changed();
        soon(async { while !owes(&project).is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!((held(&project), why(&project, "Boat").as_deref()), (vec![], Some("project_machines")));
        api.down().await.unwrap();
    });
}

/// A lock cancels a render that waits: it ends in the walk first, and then in the walk that's saved. The walk goes on in between, and doesn't
/// take it for one whose words were lost. The rental that was ordered for it, which its Hub hasn't answered yet, buys nothing more (cl-1894).
#[test]
fn a_render_that_a_lock_canceled_isnt_called_lost() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, ask) = boat_waits(root.path()).await;
        let agreed = api::calcifer::Agreed { usd_micros_per_hour: 5_000_000, acknowledge_volume_key_loss: false };
        project.folder.update_walk(|walk| {
            let ask = &mut walk.walk.asks[0];
            ask.order = Some(crate::rentals::RenderOrder { sku: "rtx-5090".into(), gpus: None, agreed });
            ask.target.on = vec![api::calcifer::On::New("rtx-5090".into())];
        }).unwrap();
        let key = super::order_key(&project.id, &ask.id);
        let body = json!({"request": {"sku": "rtx-5090"}, "quote": {"price_usd_micros_per_hour": 1, "container_disk_gb": 80, "expected_price": {}}});
        api.calcifer.store().begin_ask(&crate::store::Ask {
            key: key.clone(), kind: crate::store::AskKind::Rent, hub: api.machines.hubs.default_origin(), digest: "order".into(), body: body.to_string().into(),
            machine: Some("rent-abc".into()), run: None, state: crate::store::AskState::Pending, reason: None,
        }).unwrap();
        let unsaved = api.calcifer.unsaved.lock().await;
        let (locks, locked) = (api.clone(), project.clone());
        // As `vault::end_work` calls it.
        let canceled = tokio::task::spawn_blocking(move || super::cancelled(&locks, &locked, &[super::format::ALL.to_owned()], &[], &|name| format!("{name}: the project was locked")).map(drop).map_err(|refused| refused.0));
        soon(async { while !project.walker.lock().unwrap().graph.open_jobs().is_empty() { tokio::time::sleep(Duration::from_millis(5)).await } }).await;
        // It may have gone on by itself already.
        project.asked.notify_one();
        soon(async { while !walk(&project).walk.asks.is_empty() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        drop(unsaved);
        canceled.await.unwrap().unwrap();
        let order: serde_json::Value = serde_json::from_slice(&api.calcifer.store().ask(&key).unwrap().unwrap().body).unwrap();
        assert_eq!((owes(&project), why(&project, "Boat"), order["stopped"].as_bool()), (vec![], None, Some(true)));
        api.down().await.unwrap();
    });
}

/// It's noted as sent, and no run of it was recorded: it's sent again, under the same key.
#[test]
fn a_render_noted_as_sent_without_a_run_is_owed_again() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, ask) = boat_waits(root.path()).await;
        let key = ask.takes[0].key.clone();
        // Looked at in the same write: the walk may owe it again by itself right after.
        project.folder.update_walk(|walk| {
            walk.sends(&key, sent(&ask));
            assert!(walk.walk.asks.iter().all(|ask| ask.takes.is_empty()));
        }).unwrap();
        project.asked.notify_one();
        soon(async { while owes(&project) != [key.clone()] { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        free(&api, 60);
        let store = api.projects.store(&api, &project.id).await.unwrap();
        soon(async { while store.keyed(&key).unwrap().is_none() { tokio::time::sleep(Duration::from_millis(20)).await } }).await;
        assert_eq!(why(&project, "Boat"), None);
        api.down().await.unwrap();
    });
}

/// The same after a restart, of a render that nothing says any more how it was asked for.
#[test]
fn a_render_nobody_knows_any_more_says_so() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, ask) = boat_waits(root.path()).await;
        let store = api.projects.store(&api, &project.id).await.unwrap();
        let lost = Pending { ask: "gone".into(), take: None, ..sent(&ask) };
        project.folder.update_walk(|walk| walk.sends(&ask.takes[0].key, lost)).unwrap();
        super::owe_unsent(&store).unwrap();
        assert!(walk(&project).pending.is_empty());
        assert_eq!(why(&project, "Boat").as_deref(), Some("render_lost"));
        api.down().await.unwrap();
    });
}

/// Cozy exits, and a task that a render waited for is canceled: the walk ends, and the render is still owed.
#[test]
fn a_canceled_task_fails_no_render() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        let (api, project, ask) = boat_waits(root.path()).await;
        let task = tokio::spawn(std::future::pending::<()>());
        task.abort();
        let error = unfinished(&task.await.unwrap_err(), "of_a_test");
        assert_eq!(error.code, STOPPING);
        let key = ask.takes[0].key.clone();
        let id = project.walker.lock().unwrap().graph.id(&key).unwrap();
        let walker = Walk::new(&api, &project);
        let done = Done::Sent { id, key: key.clone(), ask: Arc::new(ask), name: "Boat".into(), kind: "image".into(), inputs: None, result: Err(error) };
        let (mut work, mut followed, mut first): (_, HashSet<String>, Option<Error>) = (FuturesUnordered::new(), HashSet::new(), None);
        assert_eq!(walker.done(done, &mut work, &mut followed, &mut first).unwrap_err().code, STOPPING);
        assert_eq!((owes(&project), why(&project, "Boat")), (vec![key], None));
        drop(work);
        api.down().await.unwrap();
    });
}

/// A copy of the project goes on with none of what its original owes, and its boxes say so. The original goes on.
#[test]
fn a_copy_says_what_isnt_made_in_it() {
    deep(async {
        let root = tempfile::tempdir().unwrap();
        super::bind_calcifer(root.path()).unwrap();
        let (api, project, ask) = boat_waits(root.path()).await;
        let copy = root.path().join("copy");
        super::copied_tests::copy(&project.root, &copy);
        let copied = api.projects.open(&api, &copy).unwrap();
        assert_ne!(copied.id, project.id);
        assert_eq!((owes(&copied), why(&copied, "Boat").as_deref()), (vec![], Some("render_elsewhere")));
        assert_eq!((owes(&project), why(&project, "Boat")), (vec![ask.takes[0].key.clone()], None));
        api.down().await.unwrap();
    });
}

