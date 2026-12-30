//! cl-978: cozy updates itself for a package a person installs.
use std::{io::Write as _, path::{Path, PathBuf}, sync::Arc, time::Duration};

use api::{
    calcifer::{Operation, OperationKind, Run, Status, hub::{CozyUpdate, job}, tool::InstallPackageRequest},
    error::Error,
    ids::RunId,
    machine as v1,
};
use serde_json::json;

use super::{link_tests::served, made_new, migrate_tests::build_test_api_updated_from};
use crate::{api::Api, cozy, packages_store, store::{RunJournal as _, Task}};

/// Releases with cozy `version`, whose signatures never come: an update there goes on until it's canceled.
fn releases(version: &'static str) -> url::Url {
    let (at, asked) = served(&format!("/releases-{version}/"));
    let archive = json!({"kind": "executable-zip", "target_triples": [platform::release::TARGET], "checksums": {"sha256": "0".repeat(64)}});
    let manifest = json!({"announcement_tag": format!("v{version}"), "releases": [{"app_name": "cozy", "app_version": version}], "artifacts": {"cozy.tar.gz": archive}}).to_string();
    std::thread::spawn(move || {
        let mut held = vec![];
        for (path, mut socket) in asked {
            match path.ends_with("/dist-manifest.json") {
                true => write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{manifest}", manifest.len()).unwrap(),
                false => held.push(socket),
            }
        }
    });
    at.parse().unwrap()
}

fn lacking(asks: &str) -> Error {
    packages_store::fits_this_cozy("acme/lantern", "1.0.0", &json!({"cozy": asks})).unwrap_err()
}

fn lantern() -> Option<InstallPackageRequest> {
    Some(InstallPackageRequest { package: "acme/lantern".into(), ..Default::default() })
}

async fn ended(api: &Arc<Api>, run: &RunId) -> Run {
    loop {
        let row = api.calcifer.store().run(run.as_str()).unwrap().unwrap();
        if row.settled_at_ms.is_some() { return api.calcifer.record(&row).unwrap(); }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn close(api: &Arc<Api>) {
    api.machines.close();
    api.calcifer.close();
}

/// One update for as long as it goes on, which its row in the queue cancels, and a new one when it's asked again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_canceled_update_changes_nothing_and_starts_when_asked_again() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), Some(releases("0.99.0")));
    let binary = api.machines.home.binary();
    std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
    std::fs::write(&binary, "the installed cozy").unwrap();
    let going = async || -> Operation {
        let mut told = api.calcifer.machines_changed();
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                if let Some(row) = api.calcifer.operations_with("local", &[]).into_iter().find(|row| row.stops) { return row; }
                told.changed().await.unwrap();
            }
        }).await.expect("no update to cancel")
    };
    // One in development, as this is but for a release's own tests, or kept up by hand only says what's needed.
    if cozy::by_hand(&api) { assert_eq!(cozy::update(&api, "acme/lantern", lacking(">=0.99.0"), lantern()).await.unwrap_err(), lacking(">=0.99.0")); }
    let mut before = None;
    for _ in 0..2 {
        let (to, run) = cozy::update_for(&api, "acme/lantern", lacking(">=0.99.0"), lantern()).await.unwrap();
        assert_ne!(Some(&run.id), before.as_ref());
        let row = going().await;
        assert_eq!((to.as_str(), row.display_label.as_str()), ("0.99.0", "Cozy 0.99.0"));
        assert_eq!(cozy::update_for(&api, "acme/lantern", lacking(">=0.99.0"), lantern()).await.unwrap().1.id, run.id, "one at a time");
        assert!(!api.busy().await.unwrap(), "it waits for itself");
        assert_eq!(api.calcifer.stop_operation(&row.id), Some(true));
        assert_eq!(ended(&api, &run.id).await.status, Status::Canceled);
        before = Some(run.id);
    }
    assert!(api.calcifer.operations_with("local", &[]).is_empty());
    assert_eq!(std::fs::read(&binary).unwrap(), b"the installed cozy");

    // No newer one meets it, or it's too new to come by itself.
    let newest = cozy::update_for(&api, "acme/lantern", lacking(">=0.99.5"), lantern()).await.unwrap_err();
    assert_eq!(newest.message, "acme/lantern needs Cozy 0.99.5 or newer, and the newest there is is 0.99.0. It isn't installed.");
    close(&api);
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), Some(releases("7.0.0")));
    let major = cozy::update_for(&api, "acme/lantern", lacking(">=7.0.0"), lantern()).await.unwrap_err();
    assert_eq!(major.code, "cozy_major_needed");
    close(&api);
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), Some(releases("0.0.9")));
    let none = cozy::update_for(&api, "acme/lantern", lacking(">=0.99.0"), lantern()).await.unwrap_err();
    assert_eq!(none.message, format!("acme/lantern needs Cozy 0.99.0 or newer, and the newest there is is {}. It isn't installed.", ::api::RELEASE));
    // An older one would meet it, and this one never goes back.
    let older = lacking("<0.1");
    assert_eq!(cozy::update_for(&api, "acme/lantern", older.clone(), lantern()).await.unwrap_err(), older);
    assert!(api.calcifer.store().unsettled_here().unwrap().is_empty());
    close(&api);
}

/// It waits for a run, for what Calcifer does itself, and for what an open project still owes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_update_waits_for_whatever_goes_on() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), None);
    let dir = temp.path().join("harbour");
    std::fs::create_dir(&dir).unwrap();
    let project = api.projects.open(&api, &made_new(&api, &dir, "harbour", false).unwrap()).unwrap();
    let busy = async || api.busy().await.unwrap();
    assert!(!busy().await, "an open project is no work");
    let update = api.calcifer.listed("local", None, OperationKind::Update, "Cozy 0.99.0", 0);
    assert!(!busy().await);
    let film = api.calcifer.listed("local", None, OperationKind::Edit, "harbour", 0);
    assert!(busy().await);
    drop((update, film));
    let moving = project.moving.lock().await;
    assert!(busy().await);
    drop(moving);
    // A long shot between two of its parts: nothing of it runs, and it isn't over.
    project.folder.update_lock(|lock| drop(lock.walk.runs.insert(7, None))).unwrap();
    assert!(busy().await);
    project.folder.update_lock(|lock| lock.walk.runs.clear()).unwrap();
    assert!(!busy().await);
    let (wait, waited) = tokio::sync::oneshot::channel::<()>();
    let run = api.calcifer.here(None, "k", "k", "test/own".into(), Task::None, &Default::default(), vec![], move |_| async move { let _ = waited.await; Ok(json!(null)) }).await.unwrap().run.id;
    assert!(busy().await);
    drop(wait);
    ended(&api, &run).await;
    assert!(!busy().await);
    // What another computer has going here is in the engine alone, and its package's Hub hasn't answered.
    api.machines.local_up().await.unwrap();
    assert!(!busy().await, "an engine that does nothing is no work");
    let (hub, asked) = served("/v1/packages/author/");
    let origin = hub.trim_end_matches("/v1/packages/author/").to_owned();
    let engine = api.machines.local.in_process().unwrap().1.machine();
    let spec = v1::RunSpec {
        kind: v1::RunKind::Call,
        source: Some(v1::Source::Release(v1::Release { package: "author/pier".into(), ..Default::default() })),
        entrypoint: "run".into(),
        hub: Some(v1::HubAccess { origin, ..Default::default() }),
        ..Default::default()
    };
    engine.submit_batch(v1::RunBatch { runs: vec![v1::RunRequest { id: "from-a-laptop".into(), spec }], ..Default::default() }).await.unwrap().0.remove(0).unwrap();
    assert!(api.calcifer.store().unsettled().unwrap().is_empty(), "Calcifer knows of it");
    assert!(busy().await, "another computer's run");
    engine.cancel("from-a-laptop").await.unwrap();
    tokio::time::timeout(Duration::from_secs(30), async { while busy().await { tokio::time::sleep(Duration::from_millis(20)).await } }).await.expect("it's canceled");
    drop(asked);
    close(&api);
}

/// What the person reads once the new cozy went on with it: that cozy is updated, also where the package couldn't be installed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_install_that_fails_after_the_restart_says_both() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), None);
    let own = ::api::RELEASE;
    let ask = CozyUpdate { from: "0.1.0".into(), to: own.into(), needed_by: "acme/lantern".into(), install: lantern() };
    let its = api.clone();
    let work = move |here: crate::Here| async move { cozy::run(&its, ask, &here).await };
    let run = api.calcifer.here(None, own, own, job::COZY_UPDATE.into(), Task::Update, &Default::default(), vec![], work).await.unwrap().run.id;
    let said = ended(&api, &run).await.reason.unwrap().message;
    assert!(said.starts_with(&format!("Cozy is now {own}, but acme/lantern couldn't be installed: ")), "{said}");
    close(&api);
}

/// A program that `does` something in the copy it's tried on (`$4`) and ends.
#[cfg(unix)]
fn program(at: &Path, does: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let program = at.join("newer cozy");
    std::fs::write(&program, format!("#!/bin/sh\n[ \"$1 $2 $3\" = 'calcifer --once --home' ] || exit 9\ncd \"$4\" || exit 9\n{does}\n")).unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    program
}

/// The folders that releases are tried in now.
fn trials(home: &platform::paths::Home) -> Vec<PathBuf> {
    let all = std::fs::read_dir(home.root()).unwrap().map(|file| file.unwrap().path());
    all.filter(|path| path.file_name().unwrap().to_string_lossy().starts_with("update-trial-")).collect()
}

/// Whatever a newer cozy does as it's tried, it does to a copy, which has no login in it and is gone afterwards. Cozy's own store goes on
/// meanwhile, and nothing has to be put back.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_newer_cozy_is_tried_on_a_copy_that_has_no_login_and_goes() {
    use std::os::unix::fs::PermissionsExt as _;
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), None);
    let (home, store) = (api.machines.home.clone(), api.calcifer.store());
    std::fs::write(home.config(), "huggingface_token = \"hf_secret\"\ncivitai_token = \"civ_secret\"\n[calcifer]\nport = 9123\n").unwrap();
    std::fs::create_dir_all(home.keys()).unwrap();
    std::fs::write(home.keys().join("device.pem"), "a login").unwrap();
    // Nobody but this writes there.
    store.ended_by_lock("a project", "as it was").unwrap();
    let seen = temp.path().join("seen");
    let looks = format!("ls -Rl > '{0}'; cat config.toml >> '{0}'; grep -c 'as it was' calcifer/state.db >> '{0}'", seen.display());
    let ruins = "echo ruined > calcifer/state.db; echo ruined > config.toml";
    for (ends, comes_up) in [("exit 0", true), ("exit 1", false), ("kill -9 $$", false)] {
        let program = program(temp.path(), &format!("{looks}\n{ruins}\n{ends}"));
        assert_eq!(cozy::try_out(store, &home, &program).unwrap(), Some(comes_up), "{ends}");
        let seen = std::fs::read_to_string(&seen).unwrap();
        assert!(seen.contains("port = 9123") && seen.ends_with("\n1\n"), "it has the settings and the store: {seen}");
        assert!(!seen.contains("secret") && !seen.contains("device.pem"), "{seen}");
        assert!(seen.lines().filter(|line| line.contains("state.db")).all(|line| line.starts_with("-rw-------")), "{seen}");
        assert_eq!(trials(&home), Vec::<PathBuf>::new(), "{ends}");
        assert_eq!(store.lock_owes("a project").unwrap().as_deref(), Some("as it was"), "{ends}");
        assert!(std::fs::read_to_string(home.config()).unwrap().contains("hf_secret"), "{ends}");
    }
    // One that the computer went off in goes at the next start.
    let left = home.root().join("update-trial-x");
    std::fs::create_dir_all(left.join("calcifer")).unwrap();
    std::fs::write(left.join("calcifer/state.db"), "a copy").unwrap();
    assert_eq!(std::fs::metadata(home.root()).unwrap().permissions().mode() & 0o077, 0);
    cozy::forget_trials(&home);
    assert_eq!(trials(&home), Vec::<PathBuf>::new());
    close(&api);
}

/// A deletion that leaves no trace takes the copy with it, however busily the newer cozy writes there, and the release is told to be tried
/// again. It's gone as the deletion answers, also if that comes while the copy is made. (A lock does the same:
/// `vault::locking_tests::a_lock_ends_the_trial_of_a_newer_cozy`.)
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deletion_that_leaves_no_trace_ends_a_trial() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), None);
    let home = api.machines.home.clone();
    // Large enough that copying it takes a moment.
    api.calcifer.store().write(|tx| {
        tx.execute_batch("CREATE TABLE filler (b BLOB); WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 30000) INSERT INTO filler SELECT randomblob(4000) FROM n;")?;
        Ok(())
    }).unwrap();
    let program = program(temp.path(), "i=0; while :; do i=$((i+1)); echo busy > \"calcifer/$i\"; : > runs; done");
    for (round, waits) in [("as it writes", "runs"), ("as the copy is made", "calcifer/state.db")].into_iter().cycle().take(12) {
        let trial = { let (api, home, program) = (api.clone(), home.clone(), program.clone()); std::thread::spawn(move || cozy::try_out(api.calcifer.store(), &home, &program).unwrap()) };
        let began = std::time::Instant::now();
        while trials(&home).first().is_none_or(|folder| !folder.join(waits).exists()) {
            assert!(began.elapsed() < Duration::from_secs(30), "{round}: it never came");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let ending = std::time::Instant::now();
        api.calcifer.store().lock_paid("a project").unwrap();
        assert_eq!(trials(&home), Vec::<PathBuf>::new(), "{round}: its copy is there once that's answered");
        assert!(ending.elapsed() < Duration::from_secs(15), "{round}: {:?}", ending.elapsed());
        assert_eq!(trial.join().unwrap(), None, "{round}");
        assert_eq!(trials(&home), Vec::<PathBuf>::new(), "{round}");
    }
    close(&api);
}

/// Once Homebrew installs, a Cancel is refused, and one that came before it counts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_comes_before_the_install_or_is_refused() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api_updated_from(temp.path(), None);
    let calcifer = &api.calcifer;
    let run = async |key: &str| calcifer.here(None, key, key, "test/own".into(), Task::Update, &Default::default(), vec![], |_| std::future::pending()).await.unwrap().run.id;
    let going = run("going").await;
    assert!(calcifer.past_cancel(&going));
    assert!(matches!(calcifer.cancel(&going), Err(crate::Error::Refused(why)) if why.code == "operation_goes_on"));
    assert!(!calcifer.store().run(going.as_str()).unwrap().unwrap().cancel_requested);
    let canceled = run("canceled").await;
    calcifer.cancel(&canceled).unwrap();
    assert!(!calcifer.past_cancel(&canceled));
    assert_eq!(ended(&api, &canceled).await.status, Status::Canceled);
    close(&api);
}

/// A cozy that only shows that it comes up asks nobody anything and starts no engine, whatever the copy it runs on knows: a rental, another
/// computer, a Hub.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cozy_that_is_only_tried_contacts_nobody() {
    use crate::{machines::Machines, store::{Endpoint, MachineRow, Trust}};
    use api::calcifer::{MachineKind, MachineState};
    let temp = tempfile::tempdir().unwrap();
    let home = platform::paths::Home::under(temp.path());
    home.open().unwrap();
    std::fs::create_dir_all(home.keys()).unwrap();
    std::fs::write(home.keys().join("peers.json"), r#"[{"name": "laptop", "tier": "compute", "added_at_ms": 1, "public_key": "AAAA"}]"#).unwrap();
    let there = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    there.set_nonblocking(true).unwrap();
    let address = there.local_addr().unwrap().to_string();
    let key = home.link_key(&[1u8; 32]);
    std::fs::create_dir_all(home.links_dir()).unwrap();
    std::fs::write(&key, ::api::machine::capability::MlDsa65Keypair::from_seed(&[51u8; 32]).unwrap().to_pkcs8_pem().unwrap().as_bytes()).unwrap();
    let row = |name: &str, kind, trust| MachineRow {
        name: name.into(), kind, trust, hub: format!("http://{address}"), rental_id: (kind == MachineKind::Rental).then(|| "r-1".into()),
        endpoint: Some(Endpoint { worker_id: ::api::ids::Digest::from_bytes([1u8; 32]).to_string(), address: address.clone(), addresses: vec![address.clone()], pin: [1u8; 32] }),
        key: key.clone(), state: MachineState::Ready, served: true, reason: None, tier: (kind == MachineKind::Peer).then_some(::api::machine::PeerTier::Compute),
    };
    let config = ::api::config::Config {
        hub_url: ::api::config::Origin::parse(&format!("http://{address}")).unwrap(),
        machine: ::api::config::MachineConfig { root: Some(temp.path().join("engine")), visible_devices: Some(String::new()), ..Default::default() },
        ..Default::default()
    };
    // The second time it's no trial: what's there is worth contacting.
    for still in [true, false] {
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        calcifer.put_machine(&row("pod", MachineKind::Rental, Trust::Own)).unwrap();
        calcifer.put_machine(&row("desk", MachineKind::Peer, Trust::Peer)).unwrap();
        let machines = match still {
            true => Machines::start_still(calcifer.clone(), home.clone(), temp.path(), &config),
            false => Machines::start(calcifer.clone(), home.clone(), temp.path(), &config),
        };
        let _api = crate::api::Api::new(calcifer.clone(), machines.clone(), "tried");
        let mut contacted = 0;
        for _ in 0..100 {
            contacted += usize::from(there.accept().is_ok());
            if contacted > 0 { break; }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(contacted == 0, still, "contacted {contacted} times");
        if still {
            assert!(!machines.local_runs() && !temp.path().join("engine/var/lib/cozy/machine/agent.lock").exists(), "it started the engine");
        }
        machines.close();
        calcifer.close();
    }
}
