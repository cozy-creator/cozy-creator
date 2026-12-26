use super::*;
use axum::response::IntoResponse;
use futures_util::StreamExt;
use std::time::Duration;

fn decoded(bytes: &[u8]) -> serde_json::Value {
    let text = std::str::from_utf8(bytes).unwrap();
    let data = text.lines().find_map(|line| line.strip_prefix("data: ")).expect("SSE data frame");
    serde_json::from_str(data).unwrap()
}

#[test]
fn scope_defaults_to_all_and_rejects_unknown_values() {
    let all = Query::<Subscription>::try_from_uri(&"/v1/events".parse().unwrap()).unwrap();
    assert!(all.scope == Scope::All);
    let runs = Query::<Subscription>::try_from_uri(&"/v1/events?scope=runs".parse().unwrap()).unwrap();
    assert!(runs.scope == Scope::Runs);
    assert!(Query::<Subscription>::try_from_uri(&"/v1/events?scope=unknown".parse().unwrap()).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runs_scope_skips_other_subscriptions_and_streams_run_updates() {
    let root = tempfile::tempdir().unwrap();
    let home = platform::paths::Home::under(root.path());
    home.open().unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config::default();
    let machines = Machines::start(calcifer.clone(), home, root.path(), &config);
    // Only the temporary controller and its event stream are under test, not machine startup.
    machines.close();
    let api = Api::new(calcifer.clone(), machines, "event-scope-test");

    let (locked, taken) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel();
    let locked_store = calcifer.clone();
    let holder = std::thread::spawn(move || {
        locked_store.store().read(|_| {
            locked.send(()).unwrap();
            // A regression must fail without leaving a locked fixture behind.
            let _ = released.recv_timeout(Duration::from_secs(2));
            Ok(())
        }).unwrap();
    });
    taken.recv().unwrap();
    let began = Instant::now();
    let runs = subscribe(api.clone(), Scope::Runs, false).await;
    assert!(runs.said.is_none());
    assert!(runs.machines_changed.is_none());
    assert!(runs.showing.is_none());
    assert!(runs.shown.is_empty());
    let response = Sse::new(futures_util::stream::unfold(runs, Watch::next)).into_response();
    let mut body = response.into_body().into_data_stream();
    let hello = decoded(&body.next().await.unwrap().unwrap());
    let first_frame_was_independent = began.elapsed() < Duration::from_secs(1);
    let _ = release.send(());
    holder.join().unwrap();
    assert!(first_frame_was_independent, "run events waited for the unrelated store read lock");
    assert_eq!(hello["type"], "hello");
    assert!(!SHOWN.lock().unwrap().contains_key(hello["stream"].as_str().unwrap()));

    let mut all = subscribe(api.clone(), Scope::All, false).await;
    assert!(all.said.is_some());
    assert!(all.machines_changed.is_some());
    assert!(all.showing.is_some());
    PROJECTS.said.send(StreamEvent::ProjectVault { id: "test-project".into(), state: "locked".into() }).unwrap();
    let submitted = calcifer.here(None, "scope-test", "scope-test", "test/echo".into(), crate::store::Task::None, &config.hub_url, b"{}".to_vec(),
        |_| async { Ok(serde_json::json!({"done": true})) }).await.unwrap();
    let update = decoded(&tokio::time::timeout(Duration::from_secs(2), body.next()).await.unwrap().unwrap().unwrap());
    assert_eq!(update["type"], "run.updated");
    assert_eq!(update["run"]["id"], submitted.run.id.to_string());
    all.arrived().unwrap();
    assert!(all.machines_stale, "default streams still refresh machine counts on run changes");
    assert!(all.pending.iter().any(|event| matches!(event, StreamEvent::ProjectVault { .. })));
    drop(all);
    api.down().await.unwrap();
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(2), body.next()).await.unwrap() {
        assert_eq!(decoded(&chunk.unwrap())["type"], "run.updated");
    }
    api.machines.close();
    calcifer.close();
}

#[test]
fn project_vault_locked_purges_replay_history_and_tombstones_cl1360() {
    let id = "proj-cl1360-lock-purge";
    let seed = snapshot_cursor_for(id).expect("snapshot cursor");
    {
        let mut history = PROJECTS.history.lock().unwrap();
        let entry = history.get_mut(id).expect("history seeded");
        let next = next_seq().unwrap();
        entry.seq = next;
        entry.assets.insert("hero".into(), next);
        entry.gone.insert("deleted_box".into(), next);
        entry.head_seq = next;
        assert!(entry.seq > seed.sequence);
    }
    PROJECTS.revs.lock().unwrap().insert(id.into(), "rev-1".into());
    project_vault(id, "locked");
    assert!(!PROJECTS.history.lock().unwrap().contains_key(id), "history must be purged immediately on lock");
    assert!(!PROJECTS.revs.lock().unwrap().contains_key(id), "revs must be purged immediately on lock");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn show_replay_gates_live_events_so_n_plus_1_never_overtakes_replay_n_cl1360() {
    let root = tempfile::tempdir().unwrap();
    let home = platform::paths::Home::under(root.path());
    home.open().unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config::default();
    let machines = Machines::start(calcifer.clone(), home, root.path(), &config);
    machines.close();
    let api = Api::new(calcifer.clone(), machines, "replay-gate-test");

    let mut watch = subscribe(api.clone(), Scope::All, false).await;
    let stream_key = watch.showing.as_ref().unwrap().0.clone();
    let pid = "proj-cl1360-order";
    let seq_n = next_seq().unwrap();
    let seq_n1 = next_seq().unwrap();

    // Mark project as currently replaying under SHOWN lock:
    {
        let mut shown = SHOWN.lock().unwrap();
        shown.get_mut(&stream_key).unwrap().replaying.insert(pid.into());
    }
    // Live event N+1 arrives before replay N finishes:
    let live_n1 = StreamEvent::ProjectChanged {
        id: pid.into(),
        rev: "rev-n1".into(),
        assets: Some(vec!["box_b".into()]),
        rows: None,
        heads: vec![],
        seq: None,
        gone: vec![],
        head: false,
        state: None,
        canvas: None,
        canvas_seq: None,
        runs: vec![],
        thumbs: vec![],
        whole: false,
        cursor: cursor(seq_n1),
    };
    watch.receive_live(live_n1);
    // Live N+1 MUST be held back in `held_live` rather than pushed to `pending` ahead of replay N!
    assert!(!watch.pending.iter().any(|e| matches!(e, StreamEvent::ProjectChanged { id, .. } if id == pid)));
    assert_eq!(watch.held_live.get(pid).map(Vec::len), Some(1));

    // Once replay_floor is at seq_n, stale events <= seq_n are dropped and > seq_n pass through:
    watch.replay_floor.insert(pid.into(), seq_n);
    watch.showing.as_ref().unwrap().finish_replay(pid);
    let stale_n = StreamEvent::ProjectChanged {
        id: pid.into(),
        rev: "rev-n".into(),
        assets: Some(vec!["box_a".into()]),
        rows: None,
        heads: vec![],
        seq: None,
        gone: vec![],
        head: false,
        state: None,
        canvas: None,
        canvas_seq: None,
        runs: vec![],
        thumbs: vec![],
        whole: false,
        cursor: cursor(seq_n),
    };
    watch.receive_live(stale_n);
    assert!(!watch.pending.iter().any(|e| matches!(e, StreamEvent::ProjectChanged { id, .. } if id == pid)));
    // And locking clears held_live and replay_floor immediately:
    watch.receive_live(StreamEvent::ProjectVault { id: pid.into(), state: "locked".into() });
    assert!(!watch.held_live.contains_key(pid));
    assert!(!watch.replay_floor.contains_key(pid));

    drop(watch);
    api.down().await.unwrap();
    api.machines.close();
    calcifer.close();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_machine_show_list_and_sse_do_not_block_on_local_startup_cl1437() {
    let root = tempfile::tempdir().unwrap();
    let home = platform::paths::Home::under(root.path());
    home.open().unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config::default();
    let machines = Machines::start(calcifer.clone(), home, root.path(), &config);
    machines.close();

    // Record a remote rental machine (`charioce`).
    calcifer
        .put_machine(&crate::store::MachineRow {
            name: "charioce".into(),
            kind: api::calcifer::MachineKind::Rental,
            trust: crate::store::Trust::Own,
            hub: String::new(),
            rental_id: Some("rent-charioce".into()),
            endpoint: None,
            key: root.path().join("charioce.pem"),
            state: api::calcifer::MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        })
        .unwrap();

    let api = Api::new(calcifer.clone(), machines, "remote-sse-test");

    // Hold `local.starting` to simulate a 22s in-process `local` machine boot right after restart.
    let local_booting = api.machines.local.starting.lock().await;

    // `GET /v1/machines/charioce` (`show`) and `GET /v1/machines` (`list`) must return immediately.
    let shown = tokio::time::timeout(Duration::from_secs(2), api.machines.show("charioce"))
        .await
        .expect("remote machine show must not wait on local startup")
        .unwrap();
    assert_eq!(shown.name, "charioce");

    let listed = tokio::time::timeout(Duration::from_secs(2), api.machines.list(false))
        .await
        .expect("machine list must not wait on local startup")
        .unwrap();
    assert!(listed.machines.iter().any(|m| m.name == "charioce"));

    // `/v1/events` SSE subscription and live remote `machine.updated` delivery must also run
    // immediately while `local` is starting.
    let watch = tokio::time::timeout(Duration::from_secs(2), subscribe(api.clone(), Scope::All, false))
        .await
        .expect("SSE subscribe must not wait on local startup");
    assert!(watch.shown.contains_key("charioce"));

    let response = Sse::new(futures_util::stream::unfold(watch, Watch::next)).into_response();
    let mut body = response.into_body().into_data_stream();
    let hello = decoded(&tokio::time::timeout(Duration::from_secs(2), body.next()).await.unwrap().unwrap().unwrap());
    assert_eq!(hello["type"], "hello");

    let mut frame = api::machine::StatusFrame::default();
    frame.node.worker_id = "worker-charioce".into();
    frame.node.phase = api::machine::NodePhase::Ready;
    api.machines.record_test_frame("charioce", frame);
    calcifer.machine_changed();

    // `PROJECTS.said` is a process-global broadcast channel, so concurrent tests in this binary
    // may emit global frames (`project.vault`, `project.gone`, `projects.changed`, `tools.changed`,
    // `appearance`) onto our `Scope::All` stream ahead of `machine.updated`. Drain any such
    // unrelated global frames within a single 2s deadline.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let updated = loop {
        let chunk = tokio::time::timeout_at(deadline, body.next())
            .await
            .expect("remote machine.updated must arrive within 2s while local is starting")
            .expect("SSE stream ended before machine.updated")
            .expect("SSE frame error");
        let ev = decoded(&chunk);
        if ev["type"].as_str() == Some("machine.updated") {
            break ev;
        }
        match ev["type"].as_str() {
            Some("project.vault" | "project.gone" | "projects.changed" | "tools.changed" | "appearance") => continue,
            other => panic!("unexpected SSE frame while awaiting machine.updated: {other:?} ({ev})"),
        }
    };
    assert_eq!(updated["type"], "machine.updated");
    assert_eq!(updated["machine"]["name"], "charioce");

    drop(body);
    drop(local_booting);
    api.down().await.unwrap();
    api.machines.close();
    calcifer.close();
}
