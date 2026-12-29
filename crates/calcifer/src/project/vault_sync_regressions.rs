//! Controlled interleavings against a real pinned TLS VaultPeer. Every operation reopens project.db.
use super::*;
use super::super::{EnvelopeKind, KEYBAG_FILE, LOG_PAGE_LIMIT, SYNC_PAYLOAD_VERSION, keybag_replaced, new_generation, sealed_to_wire, stage_clone};
use automerge::AutoCommit;
use crate::project::crdt;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::PathBuf,
    sync::{LazyLock, Mutex},
};
use tokio::sync::Notify;

const PASSWORD: &str = "vault-test-passphrase";
const MEDIA: &[u8] = b"shared media";

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(crate) enum Step {
    CloneLog,
    /// Between two parts of a log, by its vault's id.
    Part,
    Asked,
    Held,
    Listed,
    Merge,
    /// Before the sync keeps its place in `project.db`.
    Place,
}

#[derive(Default)]
struct Pause {
    arrived: Notify,
    resume: Notify,
}

type Schedule = HashMap<(PathBuf, Step), Arc<Pause>>;
static PAUSES: LazyLock<Mutex<Schedule>> = LazyLock::new(Default::default);

fn pause(dir: &FsPath, step: Step) -> Arc<Pause> {
    let pause = Arc::new(Pause::default());
    PAUSES
        .lock()
        .unwrap()
        .insert((dir.to_owned(), step), pause.clone());
    pause
}

pub(crate) async fn checkpoint(dir: &FsPath, step: Step) {
    let pause = PAUSES.lock().unwrap().remove(&(dir.to_owned(), step));
    if let Some(pause) = pause {
        pause.arrived.notify_one();
        pause.resume.notified().await;
    }
}

struct Fixture {
    peer: VaultPeerServer,
    client: Machine,
    created: project_vault::CreatedKeybag,
    a: PathBuf,
    b: PathBuf,
    home: tempfile::TempDir,
}

fn password() -> SecretString {
    SecretString::from(PASSWORD.to_owned())
}

impl Fixture {
    async fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        let a = home.path().join("A");
        let b = home.path().join("B");
        let key = crate::machines::mint_key(&home.path().join("signer.pem")).unwrap();
        let peer = VaultPeerServer::start(
            &home.path().join("peer"),
            "test-vault",
            64 << 20,
            vec![(key.verifying_key(), PeerTier::VaultPeer)],
        )
        .await
        .unwrap();
        let client = client_for(&peer, key);
        let id = crate::project::new_key();
        let created = Keybag::create(&id, password()).unwrap();
        make_project(&a, &id, "Film", &[("one", "original")]);
        Self {
            home,
            a,
            b,
            peer,
            client,
            created,
        }
    }

    fn keys(&self) -> Arc<SyncKeys> {
        Arc::new(SyncKeys::derive(&self.created.secret).unwrap())
    }

    async fn sync(&self, dir: &FsPath) -> api::calcifer::project::VaultSyncResult {
        sync_project_dir(
            dir,
            self.keys(),
            &self.created.keybag.to_bytes().unwrap(),
            "nas",
            &self.client,
        )
        .await
        .unwrap()
    }

    async fn clone_to(&self, dir: &FsPath) {
        fs::create_dir(dir).unwrap();
        materialize_cloned_view(dir, dir, self.keys(), "nas", &self.client, false)
            .await
            .unwrap();
    }

    async fn replicas(&self) {
        self.sync(&self.a).await;
        self.clone_to(&self.b).await;
    }

    async fn verify_edits(&self) {
        for dir in [&self.a, &self.b, &self.a, &self.b] {
            self.sync(dir).await;
        }
        let c = self.home.path().join("C");
        self.clone_to(&c).await;
        for dir in [&self.a, &self.b, &c] {
            let at = dir.join(db::DB);
            let conn = db::open(&at).unwrap();
            let stored = db::load(&conn, &at).unwrap();
            assert_eq!(stored.written.boxes.len(), 3, "{}", dir.display());
            assert_eq!(
                box_prompts(dir),
                [
                    ("one".into(), "original".into()),
                    ("two".into(), "A".into()),
                    ("three".into(), "B".into())
                ]
                .into()
            );
            assert!(db::integrity(&conn, &at).unwrap().is_empty());
        }
    }

    async fn serve(&self) -> (reqwest::RequestBuilder, tokio::task::JoinHandle<()>) {
        let (_, url, task) = self.controller().await;
        (reqwest::Client::new().post(format!("{url}/v1/vaults/clone")), task)
    }

    /// Calcifer's own project routes, with this fixture's peer paired as `nas`.
    async fn controller(&self) -> (Arc<crate::api::Api>, String, tokio::task::JoinHandle<()>) {
        use crate::store::{Endpoint, MachineRow};
        use api::calcifer::{MachineKind, MachineState};
        let home = platform::paths::Home::under(&self.home.path().join("controller"));
        home.open().unwrap();
        fs::create_dir_all(home.calcifer()).unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config = api::config::Config {
            hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines =
            crate::machines::Machines::start(calcifer.clone(), home, self.home.path(), &config);
        calcifer
            .put_machine(&MachineRow {
                name: "nas".into(),
                kind: MachineKind::Peer,
                trust: crate::store::Trust::Peer,
                hub: String::new(),
                rental_id: None,
                endpoint: Some(Endpoint {
                    worker_id: self.peer.worker_id().into(),
                    address: self.peer.address().into(),
                    addresses: vec![],
                    pin: self.peer.cert_pin(),
                }),
                key: self.home.path().join("signer.pem"),
                state: MachineState::Ready,
                served: true,
                reason: None,
                tier: Some(PeerTier::VaultPeer),
            })
            .unwrap();
        let api = crate::api::Api::new(calcifer, machines, "clone-test");
        let routes = crate::project::routes(&api).with_state(api.clone());
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listen.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        (api, url, task)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overlapping_public_clones_leave_the_winner_intact() {
    let f = Fixture::new().await;
    let hash = write_media(&f.a, "png", MEDIA);
    f.sync(&f.a).await;
    fs::create_dir(&f.b).unwrap();
    let dest = platform::durable::canonical(&f.b).unwrap();
    let (request, server) = f.serve().await;
    let request = request.json(&serde_json::json!({
        "machine":"nas", "vault_id": f.keys().vault_id(), "dest_dir":dest,
        "passphrase":PASSWORD, "unencrypted":true
    }));
    let hold = pause(&dest, Step::CloneLog);
    let loser = request.try_clone().unwrap().send();
    tokio::pin!(loser);
    tokio::select! {
        result = &mut loser => panic!("clone stopped before log fetch: {:?}", result.unwrap().text().await),
        () = hold.arrived.notified() => {}
    }
    let winner = request.send().await.unwrap();
    assert_eq!(winner.status(), reqwest::StatusCode::CREATED);
    add_box(&dest, "local", "unsynced");
    hold.resume.notify_one();
    let conflict = loser.await.unwrap();
    assert_eq!(conflict.status(), reqwest::StatusCode::CONFLICT);
    server.abort();
    assert!(dest.join(db::DB).is_file());
    assert_eq!(box_prompts(&dest)["local"], "unsynced");
    assert_eq!(
        fs::read(dest.join(folder::FILES).join(format!("{hash}.png"))).unwrap(),
        MEDIA
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simultaneous_appends_do_not_skip_an_unseen_entry() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_box(&f.a, "two", "A");
    add_box(&f.b, "three", "B");
    let a = pause(&f.a, Step::Listed);
    let b = pause(&f.b, Step::Listed);
    let (left, right, ()) = tokio::join!(f.sync(&f.a), f.sync(&f.b), async {
        tokio::join!(a.arrived.notified(), b.arrived.notified());
        a.resume.notify_one();
        b.resume.notify_one();
    });
    assert_eq!((left.pushed_deltas, right.pushed_deltas), (1, 1));
    f.verify_edits().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn edit_after_download_is_still_pending_at_merge() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_box(&f.a, "two", "A");
    f.sync(&f.a).await;
    let hold = pause(&f.b, Step::Merge);
    tokio::join!(f.sync(&f.b), async {
        hold.arrived.notified().await;
        add_box(&f.b, "three", "B");
        hold.resume.notify_one();
    });
    f.verify_edits().await;
}

fn edit(dir: &FsPath, update: impl FnOnce(&mut folder::Lock, &mut written::Written)) {
    let at = dir.join(db::DB);
    let mut conn = db::open(&at).unwrap();
    let before = db::load(&conn, &at).unwrap();
    let mut after = before.clone();
    update(
        Arc::make_mut(&mut after.lock),
        Arc::make_mut(&mut after.written),
    );
    db::commit(
        &mut conn,
        &at,
        &before,
        &mut after,
        &db::Extra::default(),
        vec![],
        || (),
        || (),
    )
    .unwrap();
}

fn import(dir: &FsPath, media: &[u8]) -> (String, String) {
    let hash = format!("sha256:{}", write_media(dir, "png", media));
    let mut id = String::new();
    edit(dir, |lock, _| {
        let (num, _) = lock.joined_import("one", "image", [("image".into(), hash.clone())].into());
        id = lock.asset("one").unwrap().version(num).unwrap().id.clone();
    });
    (id, hash)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offline_take_collisions_keep_ids_pins_discard_and_restore() {
    for reverse in [false, true] {
        let f = Fixture::new().await;
        let shared = import(&f.a, MEDIA);
        f.replicas().await;
        let left = import(&f.a, b"take A");
        let right = import(&f.b, b"take B");
        // Pin the larger ID, which moves when two takes claim the same display number.
        let (pin, other, pinned) = if left.0 > right.0 {
            (&f.a, &f.b, &left)
        } else {
            (&f.b, &f.a, &right)
        };
        edit(pin, |_, written| {
            written.selected("one", 2, &pinned.1).unwrap()
        });
        let (first, second) = if reverse { (other, pin) } else { (pin, other) };
        for state in ["imported", "discarded", "restored"] {
            if state != "imported" {
                edit(&f.a, |lock, _| {
                    let asset = lock.asset_mut("one", "image");
                    if state == "discarded" {
                        asset.discard(2);
                    } else {
                        asset.undiscard(2);
                    }
                });
            }
            for dir in [first, second, first, second] {
                f.sync(dir).await;
            }
            let c = f.home.path().join(state);
            f.clone_to(&c).await;
            let mut expected = [shared.clone(), left.clone(), right.clone()];
            expected[1..].sort();
            for dir in [&f.a, &f.b, &c] {
                let at = dir.join(db::DB);
                let conn = db::open(&at).unwrap();
                let stored = db::load(&conn, &at).unwrap();
                let asset = stored.lock.asset("one").unwrap();
                let mut actual = asset
                    .on_record()
                    .map(|v| (v.number, v.id.clone(), v.files["image"].clone()))
                    .collect::<Vec<_>>();
                actual.sort();
                let exact = expected
                    .iter()
                    .enumerate()
                    .map(|(i, (id, hash))| (i as u32 + 1, id.clone(), hash.clone()))
                    .collect::<Vec<_>>();
                assert_eq!(actual, exact, "{state} in {}", dir.display());
                assert_eq!(asset.discarded.len(), usize::from(state == "discarded"));
                let selected = stored.written.get("one").unwrap();
                assert_eq!(
                    selected.get("approved").unwrap(),
                    folder::prefix_of(&pinned.1)
                );
                assert_eq!(selected.get("selected_version").unwrap(), 3);
                assert!(db::integrity(&conn, &at).unwrap().is_empty());
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotation_restores_from_a_complete_snapshot_with_or_without_media() {
    for media in [true, false] {
        let f = Fixture::new().await;
        let hash = media.then(|| write_media(&f.a, "png", MEDIA));
        f.sync(&f.a).await;
        add_box(&f.a, "two", "local");
        let next = new_generation(&f.a, &f.created.keybag, password()).unwrap().0;
        let keys = Arc::new(SyncKeys::derive(&next.secret).unwrap());
        let bag = next.keybag.to_bytes().unwrap();
        let result = sync_project_dir(&f.a, keys.clone(), &bag, "nas", &f.client)
            .await
            .unwrap();
        assert_eq!((result.generation, result.pushed_deltas), (2, 1));
        let (_, _, unlocked) = fetch_and_unlock_keybag(
            &f.client,
            "nas",
            &keys.vault_id(),
            Credential::Passphrase(password()),
        )
        .await
        .unwrap();
        assert_eq!(unlocked.generation(), 2);
        fs::create_dir(&f.b).unwrap();
        let clone =
            materialize_cloned_view(&f.b, &f.b, Arc::new(unlocked), "nas", &f.client, false)
                .await
                .unwrap();
        assert_eq!(clone.deltas_applied, 1);
        assert_eq!(box_prompts(&f.a), box_prompts(&f.b));
        if let Some(hash) = hash {
            assert_eq!(
                fs::read(f.b.join(folder::FILES).join(format!("{hash}.png"))).unwrap(),
                MEDIA
            );
        }
        assert_eq!(
            sync_project_dir(&f.a, keys, &bag, "nas", &f.client)
                .await
                .unwrap()
                .pushed_deltas,
            0
        );
    }
}

impl Fixture {
    async fn restore_current(&self, destination: &str, generation: u64, sha: &str) {
        let (_, _, keys) = fetch_and_unlock_keybag(
            &self.client,
            "nas",
            &self.keys().vault_id(),
            Credential::Passphrase(password()),
        )
        .await
        .unwrap();
        assert_eq!(keys.generation(), generation);
        let dest = self.home.path().join(destination);
        fs::create_dir(&dest).unwrap();
        materialize_cloned_view(&dest, &dest, Arc::new(keys), "nas", &self.client, false)
            .await
            .unwrap();
        assert_eq!(
            fs::read(dest.join(folder::FILES).join(format!("{sha}.png"))).unwrap(),
            MEDIA
        );
        let prompts = box_prompts(&dest);
        assert_eq!(prompts["one"], "original");
        assert_eq!(prompts.contains_key("two"), generation == 3);
    }
}

/// What a machine keeps of a take was never in the project's folder: it doesn't hold up a rotation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_stays_on_a_machine_does_not_hold_up_a_rotation() {
    let f = Fixture::new().await;
    let (_, digest) = import(&f.a, MEDIA);
    let left = format!("sha256:{}", "c".repeat(64));
    edit(&f.a, |lock, _| {
        lock.away(&left, "ended-rental", 9, "latents.safetensors", true);
        lock.joined_import("one", "image", [("image".into(), digest.clone()), ("latents".into(), left.clone())].into());
    });
    f.sync(&f.a).await;
    let second = new_generation(&f.a, &f.created.keybag, password()).unwrap().0;
    let keys = Arc::new(SyncKeys::derive(&second.secret).unwrap());
    sync_project_dir(&f.a, keys, &second.keybag.to_bytes().unwrap(), "nas", &f.client).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupted_rotation_restores_the_last_durable_generation() {
    let f = Fixture::new().await;
    let (_, digest) = import(&f.a, MEDIA);
    let hash = folder::hex_of(&digest);
    f.sync(&f.a).await;
    let second = new_generation(&f.a, &f.created.keybag, password()).unwrap().0;
    let keys = Arc::new(SyncKeys::derive(&second.secret).unwrap());
    sync_project_dir(
        &f.a,
        keys,
        &second.keybag.to_bytes().unwrap(),
        "nas",
        &f.client,
    )
    .await
    .unwrap();

    let third = new_generation(&f.a, &second.keybag, password()).unwrap().0;
    let keys = Arc::new(SyncKeys::derive(&third.secret).unwrap());
    let keybag = third.keybag.to_bytes().unwrap();
    let rotate = || sync_project_dir(&f.a, keys.clone(), &keybag, "nas", &f.client);
    add_box(&f.a, "two", "new");
    let media = f.a.join(folder::FILES).join(format!("{hash}.png"));

    // A local file is missing before staging.
    fs::remove_file(&media).unwrap();
    assert_eq!(rotate().await.unwrap_err().code, "vault_rotation_media");
    f.restore_current("missing", 2, hash).await;

    // A ciphertext upload succeeds, but its decrypted content fails CAS verification.
    fs::write(&media, b"broken content").unwrap();
    assert_eq!(
        rotate().await.unwrap_err().code,
        "vault_blob_digest_mismatch"
    );
    f.restore_current("verification", 2, hash).await;
    fs::write(&media, MEDIA).unwrap();

    // Abort the snapshot insertion after the keybag update inside Engine's transaction.
    let peer_db = rusqlite::Connection::open(f.peer.vaults_dir().join("vaults.sqlite3")).unwrap();
    peer_db
        .execute_batch(
            "CREATE TRIGGER interrupt_snapshot BEFORE INSERT ON log_envelopes
        BEGIN SELECT RAISE(ABORT, 'interrupted publication'); END;",
        )
        .unwrap();
    assert_eq!(rotate().await.unwrap_err().code, "vault_store_failed");
    f.restore_current("aborted", 2, hash).await;
    peer_db
        .execute_batch("DROP TRIGGER interrupt_snapshot")
        .unwrap();

    // The peer commits, but the controller is interrupted before its cursor is durable.
    let local = db::open(&f.a.join(db::DB)).unwrap();
    local
        .execute_batch(
            "CREATE TRIGGER interrupt_ack BEFORE INSERT ON meta WHEN NEW.key = 'vault_sync:v1'
        BEGIN SELECT RAISE(ABORT, 'interrupted acknowledgement'); END;",
        )
        .unwrap();
    assert!(rotate().await.is_err());
    f.restore_current("committed", 3, hash).await;
    local.execute_batch("DROP TRIGGER interrupt_ack").unwrap();
    rotate().await.unwrap();
    f.restore_current("retried", 3, hash).await;
    assert_eq!(rotate().await.unwrap().pushed_deltas, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upgrade_replays_a_skipped_entry_and_republishes_falsely_acknowledged_heads() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_box(&f.a, "two", "A");
    f.sync(&f.a).await;
    add_box(&f.b, "three", "B");
    let at = f.b.join(db::DB);
    let heads = db::read_sync_snapshot(&at).unwrap().doc.heads();
    db::update_sync_meta(&at, |raw| {
        let mut meta: serde_json::Value = serde_json::from_str(raw.unwrap()).unwrap();
        let peer = &mut meta["peers"]["nas"];
        peer.as_object_mut().unwrap().remove("generation");
        peer["last_synced_seq"] = serde_json::json!(2);
        peer["synced_heads"] = serde_json::json!(heads);
        Ok(meta.to_string())
    })
    .unwrap();
    let result = f.sync(&f.b).await;
    assert_eq!((result.pulled_deltas, result.pushed_deltas), (2, 1));
    f.verify_edits().await;
    let steady = f.sync(&f.b).await;
    assert_eq!((steady.pulled_deltas, steady.pushed_deltas), (0, 0));
}

/// What this computer remembers of the copy, as an earlier build kept it: how many entries it had, and not which was the last.
fn forget_the_entry(dir: &FsPath) {
    db::update_sync_meta(&dir.join(db::DB), |raw| {
        let mut meta: serde_json::Value = serde_json::from_str(raw.unwrap()).unwrap();
        assert!(meta["peers"]["nas"].as_object_mut().unwrap().remove("last_envelope").is_some());
        Ok(meta.to_string())
    })
    .unwrap();
}

fn store_of(f: &Fixture) -> rusqlite::Connection {
    rusqlite::Connection::open(f.home.path().join("peer/var/lib/cozy/engine/vaults/vaults.sqlite3")).unwrap()
}

/// The peer has the copy again as it was with its first `kept` entries, or none.
fn put_back(f: &Fixture, kept: u64) {
    let store = store_of(f);
    store.execute("DELETE FROM log_envelopes WHERE seq > ?1", [kept]).unwrap();
    store.execute("UPDATE vaults SET next_seq = ?1 + 1", [kept]).unwrap();
    if kept == 0 {
        store.execute_batch("DELETE FROM active_keybags; DELETE FROM vaults").unwrap();
    }
}

/// The copy on the peer is lost, or an older one is put back, and then has as many entries again as this computer last saw. The same if that
/// was before an update: nobody is told then, and the edits get there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replaced_copy_gets_every_computers_edits() {
    for (kept, a_first, updated) in [(0, false, false), (0, true, false), (1, false, false), (1, true, false), (0, false, true), (1, false, true)] {
        let f = Fixture::new().await;
        add_box(&f.a, "deleted", "A");
        f.replicas().await;
        add_box(&f.a, "two", "A");
        // The older copy still has it, and so does the other computer.
        edit(&f.a, |_, written| written.boxes.retain(|held| held.name != "deleted"));
        assert!(!f.sync(&f.a).await.replaced);
        put_back(&f, kept);
        if updated {
            [&f.a, &f.b].map(|dir| forget_the_entry(dir));
        }
        if a_first {
            assert!(f.sync(&f.a).await.replaced);
        }
        assert_eq!(f.sync(&f.b).await.replaced, kept == 0 && !updated, "{kept}");
        add_box(&f.b, "three", "B");
        f.sync(&f.b).await;
        if !a_first && !updated {
            // New keys put nothing in place of what this computer hasn't read.
            let next = f.created.keybag.new_generation(password()).unwrap();
            let keys = Arc::new(SyncKeys::derive(&next.secret).unwrap());
            let rotated = sync_project_dir(&f.a, keys, &next.keybag.to_bytes().unwrap(), "nas", &f.client).await;
            assert_eq!(rotated.unwrap_err().code, "vault_rotation_pending");
        }
        assert_eq!(f.sync(&f.a).await.replaced, !a_first && !updated, "{kept}");
        f.verify_edits().await;
        for dir in [&f.a, &f.b] {
            let steady = f.sync(dir).await;
            assert_eq!((steady.pulled_deltas, steady.pushed_deltas, steady.replaced), (0, 0, false));
        }
    }
}

/// An older copy is put back while a sync runs, and another computer syncs to it: there are as many entries again as that sync had read when
/// its own comes behind them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_replaced_while_a_sync_runs_gets_every_computers_edits() {
    for step in [Step::Listed, Step::Merge] {
        let f = Fixture::new().await;
        f.replicas().await;
        add_box(&f.a, "two", "first");
        f.sync(&f.a).await;
        edit(&f.a, |_, written| written.boxes.iter_mut().find(|held| held.name == "two").unwrap().set("prompt", serde_json::json!("A")));
        let running = pause(&f.a, step);
        tokio::join!(f.sync(&f.a), async {
            running.arrived.notified().await;
            put_back(&f, 1);
            add_box(&f.b, "three", "B");
            f.sync(&f.b).await;
            running.resume.notify_one();
        });
        assert!(f.sync(&f.a).await.replaced);
        names::settled(&f, &[&f.b, &f.a]).await;
        f.verify_edits().await;
    }
}

/// The copy is replaced as a sync is about to read it, or between two parts of a long log, and has as many entries again. That sync keeps
/// nothing of it, whether it has something to send or not, and the next one reads it whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_replaced_while_it_is_read_gets_every_computers_edits() {
    for (long, unsent) in [(false, false), (false, true), (true, false), (true, true)] {
        let f = Fixture::new().await;
        let (keys, keybag) = (f.keys(), f.created.keybag.to_bytes().unwrap());
        let vault_id = keys.vault_id();
        let set = |dir: &FsPath, name: &str, words: &str| edit(dir, |_, written| written.boxes.iter_mut().find(|held| held.name == name).unwrap().set("prompt", serde_json::json!(words)));
        let grow = async || {
            for _ in 0..LOG_PAGE_LIMIT {
                let nothing = serde_json::json!({"version": SYNC_PAYLOAD_VERSION, "automerge_b64": ""});
                let entry = keys.seal_envelope(EnvelopeKind::Delta, nothing.to_string().as_bytes()).unwrap();
                f.client.post_vault_log(&vault_id, &sealed_to_wire(entry)).await.unwrap();
            }
        };
        f.replicas().await;
        add_box(&f.a, "two", if unsent { "first" } else { "A" });
        f.sync(&f.a).await;
        add_box(&f.b, "three", "first");
        f.sync(&f.b).await;
        if long {
            grow().await;
        }
        if unsent {
            set(&f.a, "two", "A");
        }
        let running = if long { pause(FsPath::new(&vault_id), Step::Part) } else { pause(&f.a, Step::Listed) };
        let (stopped, ()) = tokio::join!(sync_project_dir(&f.a, f.keys(), &keybag, "nas", &f.client), async {
            running.arrived.notified().await;
            put_back(&f, 1);
            f.sync(&f.b).await;
            set(&f.b, "three", "B");
            f.sync(&f.b).await;
            if long {
                grow().await;
            }
            running.resume.notify_one();
        });
        assert_eq!(stopped.unwrap_err().code, "vault_copy_replaced", "{long} {unsent}");
        assert!(f.sync(&f.a).await.replaced, "{long} {unsent}");
        names::settled(&f, &[&f.b, &f.a]).await;
        f.verify_edits().await;
    }
}

/// The copy is put back and has as many entries again by the time new keys reach it, the last one another computer's: the rotation replaces
/// only the log it read, and that computer's edit stays, also when the rotation is tried again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rotation_names_the_last_entry_it_replaces() {
    // Whether an earlier build kept the place, without which entry was the last.
    for updated in [false, true] {
        let f = Fixture::new().await;
        f.replicas().await;
        add_box(&f.a, "two", "A");
        f.sync(&f.a).await;
        if updated {
            forget_the_entry(&f.a);
        }
        let next = new_generation(&f.a, &f.created.keybag, password()).unwrap().0;
        let (keys, keybag) = (Arc::new(SyncKeys::derive(&next.secret).unwrap()), next.keybag.to_bytes().unwrap());
        let rotate = || sync_project_dir(&f.a, keys.clone(), &keybag, "nas", &f.client);
        let running = pause(&f.a, Step::Merge);
        let (rotated, ()) = tokio::join!(rotate(), async {
            running.arrived.notified().await;
            put_back(&f, 1);
            add_box(&f.b, "three", "B");
            assert_eq!(f.sync(&f.b).await.remote_latest_seq, 2);
            running.resume.notify_one();
        });
        assert_eq!(rotated.unwrap_err().code, "vault_rotation_conflict", "{updated}");
        assert_eq!(rotate().await.unwrap_err().code, "vault_rotation_pending", "{updated}");
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        assert_eq!(box_prompts(&c), box_prompts(&f.b), "{updated}");
    }
}

/// This computer's own `project.db` is replaced by an earlier one while a sync runs, before it merges or before it keeps its place. The next
/// syncs bring back all that the copy has, and until then new keys replace nothing of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_put_back_while_a_sync_runs_gets_its_edits_again() {
    // Whether the earlier one is from before the last sync too, and whether that sync has something to read.
    for (older, read, step) in [(false, false, Step::Merge), (true, false, Step::Merge), (true, true, Step::Merge), (false, true, Step::Place), (true, true, Step::Place)] {
        let case = format!("{older} {read} {}", step == Step::Place);
        let f = Fixture::new().await;
        f.replicas().await;
        let (at, earlier) = (f.a.join(db::DB), f.home.path().join("earlier.db"));
        db::open(&at).unwrap().execute("VACUUM INTO ?1", [earlier.to_str().unwrap()]).unwrap();
        add_box(&f.a, "two", "A");
        if older {
            f.sync(&f.a).await;
            f.sync(&f.b).await;
        }
        if read {
            add_box(&f.b, "three", "B");
            f.sync(&f.b).await;
        }
        let running = pause(&f.a, step);
        let keybag = f.created.keybag.to_bytes().unwrap();
        let (synced, ()) = tokio::join!(sync_project_dir(&f.a, f.keys(), &keybag, "nas", &f.client), async {
            running.arrived.notified().await;
            for end in ["", "-wal", "-shm"] {
                let _ = fs::remove_file(f.a.join(format!("{}{end}", db::DB)));
            }
            fs::copy(&earlier, &at).unwrap();
            running.resume.notify_one();
        });
        let merged_into = older && read && step == Step::Merge;
        assert_eq!(synced.err().map(|e| e.code.clone()), merged_into.then(|| "vault_project_replaced".into()), "{case}");
        let next = new_generation(&f.a, &f.created.keybag, password()).unwrap().0;
        let keys = Arc::new(SyncKeys::derive(&next.secret).unwrap());
        let rotated = sync_project_dir(&f.a, keys, &next.keybag.to_bytes().unwrap(), "nas", &f.client).await;
        assert_eq!(rotated.unwrap_err().code, "vault_rotation_pending", "{case}");
        if !read {
            f.sync(&f.b).await;
            add_box(&f.b, "three", "B");
        }
        names::settled(&f, &[&f.b, &f.a]).await;
        f.verify_edits().await;
    }
}

/// Two computers send at once, so that one's entry comes after one it hasn't read. Then the copy is lost, or put back to where that one stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_entry_sent_behind_anothers_is_missed_too() {
    for (first, kept) in [(false, 1), (false, 2), (true, 0), (true, 1)] {
        let f = Fixture::new().await;
        if first {
            // Neither has synced with this machine: B is a copy of the folder.
            fs::create_dir_all(f.b.join(folder::FILES)).unwrap();
            fs::copy(f.a.join(db::DB), f.b.join(db::DB)).unwrap();
        } else {
            f.replicas().await;
        }
        add_box(&f.a, "two", "A");
        add_box(&f.b, "three", "B");
        names::at_once(&f, &[&f.a, &f.b], Step::Listed).await;
        let behind = [&f.a, &f.b].map(|dir| {
            let meta = db::sync_meta(&dir.join(db::DB)).unwrap();
            !super::super::parse_sync_meta(meta.as_deref()).peers["nas"].applied_envelopes.is_empty()
        });
        assert!(behind[0] != behind[1], "{first} {kept}");
        put_back(&f, kept);
        let order = if behind[0] { [&f.b, &f.a] } else { [&f.a, &f.b] };
        f.sync(order[0]).await;
        assert!(f.sync(order[1]).await.replaced, "{first} {kept}");
        names::settled(&f, &order).await;
        f.verify_edits().await;
    }
}

/// The first sync after an update has no id to look for. New keys from before it are published all the same: the old ones are gone. An
/// earlier build kept no record of what they replace, so a passphrase and recovery secret set here have to say it first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn new_keys_from_before_an_update_reach_the_copy() {
    for earlier in [false, true] {
        let f = Fixture::new().await;
        f.sync(&f.a).await;
        forget_the_entry(&f.a);
        let old = &f.created.keybag;
        let mut next = if earlier { old.new_generation(password()).unwrap() } else { new_generation(&f.a, old, password()).unwrap().0 };
        let keys = Arc::new(SyncKeys::derive(&next.secret).unwrap());
        let sync = async |keybag: &Keybag| sync_project_dir(&f.a, keys.clone(), &keybag.to_bytes().unwrap(), "nas", &f.client).await;
        if earlier {
            assert_eq!(sync(&next.keybag).await.unwrap_err().code, "vault_copy_keys");
            let before = next.keybag.clone();
            next.keybag.change_passphrase(&next.secret, password()).unwrap();
            next.keybag.replace_recovery(&next.secret).unwrap();
            keybag_replaced(&f.a, Some(&before), &next.keybag).unwrap();
        }
        for sent in [1, 0] {
            let synced = sync(&next.keybag).await.unwrap();
            assert_eq!((synced.generation, synced.pushed_deltas, synced.replaced), (2, sent, false), "{earlier}");
        }
    }
}

/// Few entries make more than one answer may hold, and the document more than one entry: a sync that reads the whole log and a clone ask
/// for fewer at a time, and the sync sends only what the log lacks.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_log_larger_than_one_answer_is_read() {
    use base64::Engine as _;
    let f = Fixture::new().await;
    for number in 1..=4u32 {
        let text: Vec<u8> = (0..80_000u32).flat_map(|at| Sha256::digest([number.to_le_bytes(), at.to_le_bytes()].concat())).collect();
        let text = Some(base64::engine::general_purpose::STANDARD.encode(text));
        edit(&f.a, |lock, _| lock.asset_mut("one", "image").list(folder::Version { id: format!("take-{number}"), number, text, ..Default::default() }));
        f.sync(&f.a).await;
    }
    let log: i64 = store_of(&f).query_row("SELECT SUM(size_bytes) FROM log_envelopes", [], |row| row.get(0)).unwrap();
    assert!(log > 16 << 20, "{log}");
    forget_the_entry(&f.a);
    edit(&f.a, |lock, _| lock.asset_mut("one", "image").list(folder::Version { id: "take-5".into(), number: 5, text: Some("short".into()), ..Default::default() }));
    assert_eq!(f.sync(&f.a).await.pulled_deltas, 4);
    let last: i64 = store_of(&f).query_row("SELECT size_bytes FROM log_envelopes ORDER BY seq DESC LIMIT 1", [], |row| row.get(0)).unwrap();
    assert!(last < 1 << 20, "{last}");
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    let at = c.join(db::DB);
    assert_eq!(db::load(&db::open(&at).unwrap(), &at).unwrap().lock.asset("one").unwrap().versions.len(), 5);
}

/// One computer approves a take while another deletes it for good: whoever has the approval has the file.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_approved_file_stays_though_its_take_is_deleted_for_good() {
    for b_first in [false, true] {
        let f = Fixture::new().await;
        let [_, (id, approved)] = [import(&f.a, MEDIA), import(&f.a, b"approved elsewhere")];
        let file = |dir: &FsPath| dir.join(folder::FILES).join(format!("{}.png", folder::hex_of(&approved)));
        edit(&f.a, |lock, _| {
            let path = format!("files/{}.png", folder::hex_of(&approved));
            lock.files.insert(approved.clone(), folder::File { path, ext: ".png".into(), row: true, ..Default::default() });
        });
        f.replicas().await;
        edit(&f.b, |_, written| written.selected_version("one", 2, Some(&id), &approved).unwrap());
        edit(&f.a, |lock, _| {
            let one = lock.asset_mut("one", "image");
            one.discard(2);
            one.clear_discarded(None);
            lock.files.remove(&approved);
        });
        fs::remove_file(file(&f.a)).unwrap();
        names::settled(&f, &if b_first { [&f.b, &f.a] } else { [&f.a, &f.b] }).await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        for dir in [&f.a, &f.b, &c] {
            let at = dir.join(db::DB);
            let stored = db::load(&db::open(&at).unwrap(), &at).unwrap();
            let held = stored.written.get("one").unwrap().get("approved");
            assert!(file(dir).exists() && crate::project::format::approved_file(held, &stored.lock).is_some(), "{b_first} {}", dir.display());
        }
    }
}

/// A take deleted for good, whose file older entries still name and another computer still has: it doesn't come back with a sync that reads
/// the whole log, as each project's first one after an update does, nor with the other computer's next edit, nor in a clone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_deleted_for_good_does_not_come_back() {
    let f = Fixture::new().await;
    let [(_, used), (_, gone)] = [import(&f.a, MEDIA), import(&f.a, b"deleted for good")];
    let file = |dir: &FsPath, hash: &str| dir.join(folder::FILES).join(format!("{}.png", folder::hex_of(hash)));
    edit(&f.a, |lock, _| {
        for hash in [&used, &gone] {
            let path = format!("files/{}.png", folder::hex_of(hash));
            lock.files.insert(hash.clone(), folder::File { path, ext: ".png".into(), row: true, ..Default::default() });
        }
        lock.asset_mut("one", "image").discard(2);
    });
    f.replicas().await;
    edit(&f.a, |lock, _| {
        lock.asset_mut("one", "image").clear_discarded(None);
        lock.files.remove(&gone);
    });
    fs::remove_file(file(&f.a, &gone)).unwrap();
    f.sync(&f.a).await;
    forget_the_entry(&f.a);
    // One still in use that is missing here does come.
    fs::remove_file(file(&f.a, &used)).unwrap();
    for edit_of_b in ["two", "three"] {
        let synced = f.sync(&f.a).await;
        assert!(synced.pulled_deltas > 0 && !synced.replaced, "{edit_of_b}");
        assert_eq!([&used, &gone].map(|hash| file(&f.a, hash).exists()), [true, false], "{edit_of_b}");
        let at = f.a.join(db::DB);
        assert!(!db::load(&db::open(&at).unwrap(), &at).unwrap().lock.files.contains_key(&gone), "{edit_of_b}");
        add_box(&f.b, edit_of_b, "B");
        assert!(file(&f.b, &gone).exists());
        f.sync(&f.b).await;
    }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    assert_eq!([&used, &gone].map(|hash| file(&c, hash).exists()), [true, false]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotation_refuses_to_hide_a_concurrent_old_generation_edit() {
    let f = Fixture::new().await;
    f.replicas().await;
    let next = new_generation(&f.a, &f.created.keybag, password()).unwrap().0;
    let keys = Arc::new(SyncKeys::derive(&next.secret).unwrap());
    let bag = next.keybag.to_bytes().unwrap();
    let hold = pause(&f.a, Step::Listed);
    let (result, ()) = tokio::join!(
        sync_project_dir(&f.a, keys, &bag, "nas", &f.client),
        async {
            hold.arrived.notified().await;
            add_box(&f.b, "two", "published after list");
            f.sync(&f.b).await;
            hold.resume.notify_one();
        }
    );
    assert_eq!(result.unwrap_err().code, "vault_rotation_conflict");
    let restored = f.home.path().join("restored");
    f.clone_to(&restored).await;
    assert_eq!(box_prompts(&restored), box_prompts(&f.b));
}

#[test]
fn take_numbering_is_stable_across_partial_merges() {
    let temp = tempfile::tempdir().unwrap();
    let base_stored = db::Stored {
        written: Arc::new(written::Written {
            head: vec![],
            boxes: vec![written::Boxed {
                id: "asset".into(),
                name: "one".into(),
                fields: vec![],
                at: None,
            }],
        }),
        ..Default::default()
    };
    let mut root_doc = crdt::Document::new(temp.path());
    root_doc
        .initialize(crdt::value(
            &base_stored,
            &[],
            &serde_json::Value::Null,
            Some(("proj".into(), "Test".into())),
        ))
        .unwrap();
    let root_bytes = root_doc.doc.save();

    let branch_bytes = |id: &str| {
        let mut doc = crdt::Document::from_automerge(
            AutoCommit::load(&root_bytes).unwrap(),
            temp.path(),
        )
        .unwrap();
        let mut after = base_stored.clone();
        let asset = Arc::make_mut(&mut after.lock).asset_mut("one", "image");
        asset.id = "asset".into();
        asset.list(folder::Version {
            id: id.into(),
            number: 2,
            text: Some(id.into()),
            ..Default::default()
        });
        doc.update_stored(&base_stored, &after, &[]).unwrap();
        doc.doc.save()
    };
    let branches: BTreeMap<&str, Vec<u8>> = ["a", "b", "c"]
        .into_iter()
        .map(|id| (id, branch_bytes(id)))
        .collect();

    for order in [["a", "b", "c"], ["c", "b", "a"], ["b", "c", "a"]] {
        let mut merged = crdt::Document::from_automerge(
            AutoCommit::load(&root_bytes).unwrap(),
            temp.path(),
        )
        .unwrap();
        for id in order {
            merged.merge_incremental(&[branches[id].clone()]).unwrap();
        }
        let assets = merged.project_assets(&BTreeMap::new()).unwrap();
        let asset = &assets["one"];
        for (index, id) in ["a", "b", "c"].into_iter().enumerate() {
            let num = index as u32 + 2;
            assert_eq!(asset.version(num).unwrap().id, id);
            assert_eq!(asset.text_of(num), Some(id));
        }
        assert_eq!(asset.numbered, 4);
    }
}

fn import_on(dir: &FsPath, box_name: &str, media: &[u8]) -> (String, String) {
    let hash = format!("sha256:{}", write_media(dir, "png", media));
    let mut id = String::new();
    edit(dir, |lock, _| {
        let (num, _) =
            lock.joined_import(box_name, "image", [("image".into(), hash.clone())].into());
        id = lock
            .asset(box_name)
            .unwrap()
            .version(num)
            .unwrap()
            .id
            .clone();
    });
    (id, hash)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn box_rename_and_name_reuse_converge_across_live_sync_and_clone() {
    for reverse in [false, true] {
        let f = Fixture::new().await;
        let t1 = import_on(&f.a, "one", b"take 1 original");
        f.replicas().await;

        // Replica A renames "one" -> "two", then creates a brand-new box named "one" with a new take.
        edit(&f.a, |lock, written| {
            written.renamed("one", "two").unwrap();
            crate::project::renamed(lock, "one", "two");
        });
        add_box(&f.a, "one", "reused name");
        let t2 = import_on(&f.a, "one", b"take 2 new one");

        // Replica B (still offline on the old name) imports another take into the original box.
        let t3 = import_on(&f.b, "one", b"take 3 offline on old one");

        let (first, second) = if reverse {
            (&f.b, &f.a)
        } else {
            (&f.a, &f.b)
        };
        for dir in [first, second, first, second] {
            f.sync(dir).await;
        }
        let c = f.home.path().join(format!("clone-{reverse}"));
        f.clone_to(&c).await;

        for dir in [&f.a, &f.b, &c] {
            let at = dir.join(db::DB);
            let conn = db::open(&at).unwrap();
            let stored = db::load(&conn, &at).unwrap();
            assert_eq!(
                box_prompts(dir),
                [
                    ("one".into(), "reused name".into()),
                    ("two".into(), "original".into()),
                ]
                .into(),
                "{}",
                dir.display()
            );
            let renamed = stored.lock.asset("two").expect("renamed asset under two");
            let reused = stored.lock.asset("one").expect("reused asset under one");
            assert_ne!(renamed.id, reused.id);
            assert_eq!(renamed.name, "two");
            assert_eq!(reused.name, "one");
            let renamed_ids: BTreeSet<_> = renamed.versions.iter().map(|v| v.id.as_str()).collect();
            assert_eq!(
                renamed_ids,
                BTreeSet::from([t1.0.as_str(), t3.0.as_str()]),
                "{}",
                dir.display()
            );
            let reused_ids: BTreeSet<_> = reused.versions.iter().map(|v| v.id.as_str()).collect();
            assert_eq!(
                reused_ids,
                BTreeSet::from([t2.0.as_str()]),
                "{}",
                dir.display()
            );
            assert!(db::integrity(&conn, &at).unwrap().is_empty());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offline_duplicate_box_names_and_tombstones_reconcile_without_conflict() {
    let f = Fixture::new().await;
    f.replicas().await;
    add_box(&f.a, "dup", "from A");
    let ta = import_on(&f.a, "dup", b"dup take A");
    add_box(&f.b, "dup", "from B");
    let tb = import_on(&f.b, "dup", b"dup take B");

    for dir in [&f.a, &f.b, &f.a, &f.b] {
        f.sync(dir).await;
    }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    for dir in [&f.a, &f.b, &c] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let all_takes: BTreeSet<_> = stored
            .lock
            .assets
            .values()
            .flat_map(|a| a.versions.iter().map(|v| v.id.as_str()))
            .collect();
        assert!(all_takes.contains(ta.0.as_str()), "{}", dir.display());
        assert!(all_takes.contains(tb.0.as_str()), "{}", dir.display());
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }

    // Verify reconcile_take_pins never re-keys a tombstone entry onto a live box key.
    let at = f.a.join(db::DB);
    let mut snapshot = db::read_sync_snapshot(&at).unwrap();
    let live_id = snapshot.lock.asset("one").map(|a| a.id.clone()).unwrap_or_else(|| {
        let conn = db::open(&at).unwrap();
        db::load(&conn, &at).unwrap().written.boxes[0].id.clone()
    });
    snapshot.lock.assets.insert(
        format!("one{}1", folder::TOMBSTONE),
        folder::Asset {
            id: live_id,
            name: "one".into(),
            deleted_ms: Some(1),
            ..Default::default()
        },
    );
    snapshot.doc.reconcile_take_pins(&mut snapshot.lock).unwrap();
    assert!(snapshot
        .lock
        .assets
        .contains_key(&format!("one{}1", folder::TOMBSTONE)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_discard_and_take_import_converge_and_preserve_restore() {
    let f = Fixture::new().await;
    let t1 = import_on(&f.a, "one", b"take 1 shared");
    f.replicas().await;

    // Offline: A discards T1 while B concurrently imports T2.
    edit(&f.a, |lock, _| {
        lock.asset_mut("one", "image").discard(1);
    });
    let t2 = import_on(&f.b, "one", b"take 2 from B");

    // Force the exact concurrent push race: both list seq 1, A commits seq 2 first,
    // then B commits seq 3 (recording seq 3 in applied_envelopes with a gap at seq 2).
    let hold_b = pause(&f.b, Step::Listed);
    let sync_b = f.sync(&f.b);
    tokio::pin!(sync_b);
    tokio::select! {
        _ = &mut sync_b => panic!("B finished before Listed checkpoint"),
        () = hold_b.arrived.notified() => {}
    }
    let left = f.sync(&f.a).await;
    hold_b.resume.notify_one();
    let right = sync_b.await;
    assert_eq!((left.pushed_deltas, right.pushed_deltas), (1, 1));

    // Converge A and B, then clone fresh replica C.
    for dir in [&f.a, &f.b, &f.a, &f.b] {
        f.sync(dir).await;
    }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;

    for dir in [&f.a, &f.b, &c] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let asset = stored.lock.asset("one").unwrap();
        let active: Vec<_> = asset.versions.iter().map(|v| v.id.as_str()).collect();
        let discarded: Vec<_> = asset.discarded.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(active, vec![t2.0.as_str()], "active takes in {}", dir.display());
        assert_eq!(
            discarded,
            vec![t1.0.as_str()],
            "discarded takes in {}",
            dir.display()
        );
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }

    // Now B restores T1; verify A, B, and fresh clone D all converge to restored T1 + T2.
    edit(&f.b, |lock, _| {
        lock.asset_mut("one", "image").undiscard(1);
    });
    let pushed_restore = f.sync(&f.b).await;
    assert_eq!(pushed_restore.pushed_deltas, 1);
    f.sync(&f.a).await;
    let d = f.home.path().join("D");
    f.clone_to(&d).await;

    for dir in [&f.a, &f.b, &d] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let asset = stored.lock.asset("one").unwrap();
        assert!(asset.discarded.is_empty(), "discarded in {}", dir.display());
        let active: BTreeSet<_> = asset.versions.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(
            active,
            BTreeSet::from([t1.0.as_str(), t2.0.as_str()]),
            "restored takes in {}",
            dir.display()
        );
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }
    let noop_a = f.sync(&f.a).await;
    let noop_b = f.sync(&f.b).await;
    assert_eq!((noop_a.pushed_deltas, noop_a.pulled_deltas), (0, 0));
    assert_eq!((noop_b.pushed_deltas, noop_b.pulled_deltas), (0, 0));
}

#[test]
fn stage_clone_handles_bare_relative_path_and_guards_before_creating_dirs() {
    // Bare relative path must normalize empty parent to "." instead of failing with ENOENT.
    let bare = format!("cozy-bare-rel-clone-{}", crate::project::new_key());
    let (dest, stage) = stage_clone(FsPath::new(&bare)).expect("bare relative stage_clone");
    let expected = platform::durable::canonical(FsPath::new("."))
        .unwrap()
        .join(&bare);
    assert_eq!(dest, expected);
    assert!(stage.path().is_dir());
    drop(stage);

    // Refusing a clone under an encrypted project must NOT create missing subdirectories.
    let home = tempfile::tempdir().unwrap();
    let enc = home.path().join("encrypted-proj");
    fs::create_dir(&enc).unwrap();
    let created = Keybag::create(&crate::project::new_key(), password()).unwrap();
    created.keybag.save(&enc.join(KEYBAG_FILE)).unwrap();

    let nested = enc.join("new-sub").join("deep").join("cloned");
    let err = stage_clone(&nested).unwrap_err();
    assert_eq!(err.code, "vault_nested_project");
    assert!(
        !enc.join("new-sub").exists(),
        "stage_clone must not create subdirectories under a refused encrypted parent"
    );

    #[cfg(unix)]
    {
        let link = home.path().join("enc-link");
        std::os::unix::fs::symlink(&enc, &link).unwrap();
        let via_link = link.join("via-link-sub").join("cloned");
        let err = stage_clone(&via_link).unwrap_err();
        assert_eq!(err.code, "vault_nested_project");
        assert!(
            !enc.join("via-link-sub").exists(),
            "stage_clone must resolve symlinks before creating subdirectories"
        );
    }

    // Refusing a `.cozy-*` folder name must NOT create missing parent directories.
    let missing_parent = home.path().join("never-created");
    let err = stage_clone(&missing_parent.join(".cozy-clone-bad")).unwrap_err();
    assert_eq!(err.code, "project_own_folder");
    assert!(!missing_parent.exists());
}

/// Strips `ROOT["assets"]` from `project.db`'s Automerge document (while preserving SQLite
/// `lock_assets`/`versions` rows) to simulate a pre-`cl-1386` database on disk.
fn strip_assets_namespace_for_legacy_db(dir: &FsPath) {
    use automerge::transaction::Transactable;
    let at = dir.join(db::DB);
    let conn = db::open(&at).unwrap();
    let mut doc = db::document(&conn, &at).unwrap();
    doc.doc.delete(automerge::ROOT, "assets").unwrap();
    doc.doc.commit();
    let bytes = doc.doc.save();
    let heads: Vec<String> = doc.doc.get_heads().iter().map(ToString::to_string).collect();
    let heads_json = serde_json::to_string(&heads).unwrap();
    conn.execute(
        "UPDATE crdt_document SET snapshot = ?1, heads = ?2 WHERE id = 1",
        rusqlite::params![bytes, heads_json],
    )
    .unwrap();
    // Clear ROWS_AT so any subsequent load/integrity sees the exact state cleanly without stale digest.
    conn.execute("DELETE FROM meta WHERE key = 'rows_at'", []).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lazy_migration_on_vault_sync_and_v2_envelope_omits_lock_assets() {
    let f = Fixture::new().await;
    let hash1 = format!("sha256:{}", write_media(&f.a, "png", b"legacy take 1"));
    let hash2 = format!("sha256:{}", write_media(&f.a, "png", b"legacy take 2"));
    edit(&f.a, |lock, _| {
        let asset = lock.asset_mut("one", "image");
        asset.list(folder::Version {
            id: "legacy-v1".into(),
            number: 1,
            files: [("image".into(), hash1.clone())].into(),
            text: Some("shared legacy prompt".into()),
            ..Default::default()
        });
        asset.list(folder::Version {
            id: "legacy-v2".into(),
            number: 2,
            files: [("image".into(), hash2.clone())].into(),
            text: Some("shared legacy prompt".into()),
            ..Default::default()
        });
        asset.numbered = 2;
    });
    strip_assets_namespace_for_legacy_db(&f.a);
    assert!(
        !db::read_sync_snapshot(&f.a.join(db::DB))
            .unwrap()
            .doc
            .has_assets_namespace()
    );

    // Syncing lazily migrates SQLite lock_assets/versions into ROOT["assets"] and emits a v2 envelope.
    let pushed = f.sync(&f.a).await;
    assert_eq!(pushed.pushed_deltas, 1);
    assert!(
        db::read_sync_snapshot(&f.a.join(db::DB))
            .unwrap()
            .doc
            .has_assets_namespace()
    );

    // Inspect the raw encrypted log entry on the peer: must be version = 2 with lock_assets = None!
    let keys = f.keys();
    let batch = f.client.get_vault_log(&keys.vault_id(), 0, 16).await.unwrap();
    assert_eq!(batch.entries.len(), 1);
    let sealed = super::super::wire_to_sealed(&batch.entries[0].envelope).unwrap();
    let plaintext = keys.open_envelope(&sealed).unwrap();
    let payload: super::super::SyncEnvelopePayload = serde_json::from_slice(&plaintext).unwrap();
    assert_eq!(payload.version, 2);
    assert!(
        payload.lock_assets.is_none(),
        "v2 envelopes must omit legacy lock_assets snapshots"
    );

    // Fresh clone reconstructs all takes purely from Automerge ROOT["assets"].
    f.clone_to(&f.b).await;
    let at_b = f.b.join(db::DB);
    let conn_b = db::open(&at_b).unwrap();
    let stored_b = db::load(&conn_b, &at_b).unwrap();
    let asset_b = stored_b.lock.asset("one").unwrap();
    assert_eq!(asset_b.versions.len(), 2);
    assert_eq!(asset_b.version(1).unwrap().id, "legacy-v1");
    assert_eq!(asset_b.version(2).unwrap().id, "legacy-v2");
    assert_eq!(asset_b.text_of(1), Some("shared legacy prompt"));
    assert_eq!(asset_b.text_of(2), Some("shared legacy prompt"));
    assert!(db::integrity(&conn_b, &at_b).unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pulling_legacy_v1_envelope_imports_lock_assets_once_into_crdt() {
    use base64::Engine as _;
    let f = Fixture::new().await;
    let media1 = b"v1 envelope take 1";
    let media2 = b"v1 envelope take 2 discarded";
    let sha1 = write_media(&f.a, "png", media1);
    let sha2 = write_media(&f.a, "png", media2);
    let hash1 = format!("sha256:{sha1}");
    let hash2 = format!("sha256:{sha2}");

    edit(&f.a, |lock, _| {
        let asset = lock.asset_mut("one", "image");
        asset.list(folder::Version {
            id: "v1-take-a".into(),
            number: 1,
            files: [("image".into(), hash1.clone())].into(),
            text: Some("v1 prompt text".into()),
            ..Default::default()
        });
        asset.list(folder::Version {
            id: "v1-take-b".into(),
            number: 2,
            files: [("image".into(), hash2.clone())].into(),
            text: Some("v1 prompt text".into()),
            ..Default::default()
        });
        asset.discard(2);
        asset.numbered = 2;
    });
    // Strip ROOT["assets"] to produce a genuine legacy v1 Automerge snapshot + lock_assets payload.
    strip_assets_namespace_for_legacy_db(&f.a);
    let mut snap = db::read_sync_snapshot(&f.a.join(db::DB)).unwrap();
    assert!(!snap.doc.has_assets_namespace());
    let keys = f.keys();
    let vault_id = keys.vault_id();

    // Publish keybag + encrypted blobs + a genuine legacy version = 1 envelope directly to the peer.
    f.client
        .put_vault_keybag(&vault_id, f.created.keybag.to_bytes().unwrap(), None)
        .await
        .unwrap();
    for (sha, ext) in [(&sha1, "png"), (&sha2, "png")] {
        let blob_id = keys.opaque_blob_id(sha);
        let plain_path = f.a.join(folder::FILES).join(format!("{sha}.{ext}"));
        super::super::upload_encrypted_blob(
            None,
            &f.client,
            "nas",
            &vault_id,
            &blob_id,
            1,
            &plain_path,
            Arc::clone(&keys),
        )
        .await
        .unwrap();
    }
    let legacy_payload = super::super::SyncEnvelopePayload {
        version: 1,
        project_code: snap.project_code.clone(),
        project_key: snap.project_key.clone(),
        automerge_b64: base64::engine::general_purpose::STANDARD.encode(snap.doc.doc.save()),
        media_files: BTreeMap::from([(sha1.clone(), "png".into()), (sha2.clone(), "png".into())]),
        media_lengths: BTreeMap::new(),
        lock_assets: Some(snap.lock.assets.clone()),
        lock_files: Some(snap.lock.files.clone()),
    };
    let sealed = keys
        .seal_envelope(
            project_vault::sync::EnvelopeKind::Snapshot,
            &serde_json::to_vec(&legacy_payload).unwrap(),
        )
        .unwrap();
    f.client
        .post_vault_log(&vault_id, &super::super::sealed_to_wire(sealed))
        .await
        .unwrap();

    // 1. Fresh v2 clone pulls the v1 envelope and imports lock_assets into ROOT["assets"].
    f.clone_to(&f.b).await;
    let at_b = f.b.join(db::DB);
    let conn_b = db::open(&at_b).unwrap();
    assert!(db::document(&conn_b, &at_b).unwrap().has_assets_namespace());
    let stored_b = db::load(&conn_b, &at_b).unwrap();
    let asset_b = stored_b.lock.asset("one").unwrap();
    assert_eq!(
        asset_b.versions.iter().map(|v| (v.number, v.id.as_str())).collect::<Vec<_>>(),
        vec![(1, "v1-take-a")]
    );
    assert_eq!(
        asset_b.discarded.iter().map(|v| (v.number, v.id.as_str())).collect::<Vec<_>>(),
        vec![(2, "v1-take-b")]
    );
    assert_eq!(asset_b.text_of(1), Some("v1 prompt text"));
    assert_eq!(asset_b.text_of(2), Some("v1 prompt text"));
    assert!(db::integrity(&conn_b, &at_b).unwrap().is_empty());
    drop(conn_b);

    // 2. Syncing the v2 clone publishes the migrated v2 delta (lock_assets: None), then reaches steady state.
    let pushed = f.sync(&f.b).await;
    assert_eq!(pushed.pushed_deltas, 1);
    let steady = f.sync(&f.b).await;
    assert_eq!((steady.pushed_deltas, steady.pulled_deltas), (0, 0));

    // 3. Another v2 replica pulling the combined log (v1 + v2) uses Automerge as single source of truth.
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    let at_c = c.join(db::DB);
    let conn_c = db::open(&at_c).unwrap();
    let stored_c = db::load(&conn_c, &at_c).unwrap();
    let asset_c = stored_c.lock.asset("one").unwrap();
    assert_eq!(asset_c.versions.len(), 1);
    assert_eq!(asset_c.discarded.len(), 1);
    assert_eq!(asset_c.text_of(2), Some("v1 prompt text"));
    assert!(db::integrity(&conn_c, &at_c).unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn add_wins_purged_tombstone_beats_concurrent_metadata_edit_and_never_reuses_number() {
    let f = Fixture::new().await;
    let t1 = import_on(&f.a, "one", b"keep take 1");
    let t2 = import_on(&f.a, "one", b"discard and purge take 2");
    edit(&f.a, |lock, _| {
        lock.asset_mut("one", "image").discard(2);
    });
    f.replicas().await;

    // Offline: Peer A purges discarded take 2 while Peer B edits metadata on take 2.
    edit(&f.a, |lock, _| {
        lock.asset_mut("one", "image").clear_discarded(None);
    });
    edit(&f.b, |lock, _| {
        let asset = lock.asset_mut("one", "image");
        asset.undiscard(2);
        let v2 = asset.versions.iter_mut().find(|v| v.id == t2.0).unwrap();
        v2.metadata.insert(
            "image".into(),
            serde_json::Map::from_iter([("note".into(), serde_json::json!("edited offline by B"))]),
        );
    });

    for dir in [&f.a, &f.b, &f.a, &f.b] {
        f.sync(dir).await;
    }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;

    for dir in [&f.a, &f.b, &c] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let asset = stored.lock.asset("one").unwrap();
        assert_eq!(
            asset.versions.iter().map(|v| (v.number, v.id.as_str())).collect::<Vec<_>>(),
            vec![(1, t1.0.as_str())],
            "purged take must stay gone in {}",
            dir.display()
        );
        assert!(asset.discarded.is_empty(), "purged take must not reappear in {}", dir.display());
        assert_eq!(asset.numbered, 2, "purged take number must stay reserved in {}", dir.display());
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }

    // Creating a new take on Peer B must take number 3, never reusing purged number 2.
    let t3 = import_on(&f.b, "one", b"new take 3");
    for dir in [&f.b, &f.a] {
        f.sync(dir).await;
    }
    let d = f.home.path().join("D");
    f.clone_to(&d).await;
    for dir in [&f.a, &f.b, &d] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let asset = stored.lock.asset("one").unwrap();
        assert_eq!(
            asset.versions.iter().map(|v| (v.number, v.id.as_str())).collect::<Vec<_>>(),
            vec![(1, t1.0.as_str()), (3, t3.0.as_str())],
            "number 2 must never be reused in {}",
            dir.display()
        );
        assert_eq!(asset.numbered, 3);
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }
}

/// What the project's own reader makes of the copy in `dir`: each box's prompt. It refuses a project with one name twice.
fn read_boxes(dir: &FsPath) -> BTreeMap<String, String> {
    let at = dir.join(db::DB);
    let conn = db::open(&at).unwrap();
    let stored = db::load(&conn, &at).unwrap();
    assert_eq!(db::integrity(&conn, &at).unwrap(), Vec::<String>::new(), "{}", dir.display());
    crate::project::format::Doc::of(&folder::Folder::at(dir), &stored.written, &stored.lock).unwrap_or_else(|error| panic!("{}: {}", dir.display(), error.message));
    box_prompts(dir)
}

fn crdt_names(dir: &FsPath) -> BTreeMap<String, String> {
    db::read_sync_snapshot(&dir.join(db::DB)).unwrap().doc.names()
}

/// `dir` open in a Calcifer of its own: the project, its folder, and where it answers.
async fn calcifer(f: &Fixture, home: &str, dir: &FsPath) -> (Arc<crate::project::Project>, PathBuf, String) {
    let root = f.home.path().join(home);
    fs::create_dir(&root).unwrap();
    let api = crate::project::migrate_tests::build_test_api(&root);
    let (project, dir) = names::open_with(&api, dir);
    let routes = crate::project::routes(&api).with_state(api);
    let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}/v1/projects/{}", listen.local_addr().unwrap(), project.id);
    tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
    (project, dir, at)
}

/// Computers that each set a field the box didn't have, or are the first to edit a project from before the header's stamp.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_field_two_computers_set_is_there_once() {
    use serde_json::json;
    for a_first in [true, false] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.boxes[0].set("tool", json!("qwen-image-2/image")));
        import(&f.a, MEDIA);
        f.replicas().await;
        let c = f.home.path().join("C");
        f.clone_to(&c).await;
        // The third has a newer build, whose stamp is another: nobody can set that, so no note tells of it.
        for (dir, own, stamp) in [(&f.a, "x/a", 2), (&c, "x/c", 3)] {
            edit(dir, |_, written| {
                written.head.push(("request_vocab".into(), json!(stamp)));
                written.boxes[0].set("seed", json!(3));
                written.boxes[0].set("lora", json!([own]));
                written.boxes[0].set("enhanced", json!({"qwen-image-2/image": {"prompt": own}}));
            });
        }
        let (a, b) = (calcifer(&f, "calcifer-a", &f.a).await, calcifer(&f, "calcifer-b", &f.b).await);
        let http = reqwest::Client::new();
        let set = async |at: &str, fields: serde_json::Value| {
            let said = http.patch(format!("{at}/assets/one")).json(&json!({"fields": fields})).send().await.unwrap();
            assert!(said.status().is_success(), "{}", said.text().await.unwrap());
        };
        set(&a.2, json!({"seed": 1, "megapixels": 2, "negative_prompt": "no rain", "description": "a cat"})).await;
        set(&b.2, json!({"seed": 2, "megapixels": 2, "negative_prompt": "no fog", "description": "a cat"})).await;
        for (at, x) in [(&a.2, 10.0), (&b.2, 20.0)] {
            let said = http.patch(format!("{at}/canvas")).json(&json!({"cards": {"one": {"x": x, "y": x}}})).send().await.unwrap();
            assert!(said.status().is_success(), "{}", said.text().await.unwrap());
        }
        let (first, second) = if a_first { (&a, &b) } else { (&b, &a) };
        for (project, dir, _) in [first, second, first] {
            f.sync_open(dir, project).await.unwrap();
        }
        let alike = |dirs: &[&PathBuf]| {
            let held = names::opened(dirs[0]);
            for dir in dirs {
                read_boxes(dir);
                let is = names::opened(dir);
                assert_eq!((&is.written, &is.conflicts), (&held.written, &held.conflicts), "{}", dir.display());
            }
            held
        };
        let held = alike(&[&a.1, &b.1]);
        let times = |key: &str| held.written.boxes[0].fields.iter().chain(&held.written.head).filter(|(is, _)| is == key).count();
        assert_eq!(["seed", "megapixels", "description", "request_vocab"].map(times), [1; 4], "{:?}", held.written);
        // Told of the single value that differed, and of the text that didn't stand.
        let (is, was) = if held.written.boxes[0].get("seed") == Some(&json!(1)) { (1, 2) } else { (2, 1) };
        let lost = if held.written.boxes[0].get("negative_prompt") == Some(&json!("no rain")) { "no fog" } else { "no rain" };
        assert_eq!(held.conflicts[..], [
            format!("More than one computer set `seed` of one before they synced. It's {is} now, and was {was} on another. This goes once it's changed."),
            format!("Two texts were written for `negative_prompt` of one at once. One stands, and the other was: {lost} (This goes once it's changed.)"),
        ]);
        for (method, path, told) in [("DELETE", "assets/one", 0), ("POST", "history/undo", 2)] {
            let said = http.request(method.parse().unwrap(), format!("{}/{path}", b.2)).send().await.unwrap();
            assert!(said.status().is_success(), "{method} {path}: {}", said.text().await.unwrap());
            assert_eq!(names::opened(&b.1).conflicts.len(), told, "{method} {path}: {:?}", names::opened(&b.1).conflicts);
        }

        // One sends a text as it stands while the other writes on in it, and each sets another field.
        names::settled(&f, &[&c, &a.1, &b.1]).await;
        let words = names::opened(&a.1).written.boxes[0].get("negative_prompt").cloned().unwrap();
        let on = format!("{}, no people", words.as_str().unwrap());
        set(&b.2, json!({"negative_prompt": on, "aspect_ratio": "4:3"})).await;
        set(&a.2, json!({"negative_prompt": words, "turbo": true})).await;
        names::settled(&f, &[&a.1, &b.1, &c]).await;
        let merged = alike(&[&a.1, &b.1, &c]);
        assert_eq!(["negative_prompt", "aspect_ratio", "turbo"].map(|field| merged.written.boxes[0].get(field).cloned().unwrap()), [json!(on), json!("4:3"), json!(true)]);
        assert!(matches!(&merged.conflicts[..], [seed] if seed.contains("`seed` of one")), "{:?}", merged.conflicts);

        // An edit on top of it, undone and done again.
        set(&b.2, json!({"seed": 7})).await;
        let edited = names::opened(&b.1);
        assert!(edited.conflicts.is_empty(), "{:?}", edited.conflicts);
        for (way, held) in [("undo", &merged), ("redo", &edited)] {
            let said = http.post(format!("{}/history/{way}", b.2)).send().await.unwrap();
            assert!(said.status().is_success(), "{way}: {}", said.text().await.unwrap());
            names::settled(&f, &[&b.1, &a.1, &c]).await;
            assert_eq!(alike(&[&b.1, &a.1, &c]).written.boxes, held.written.boxes, "{way}");
        }
        for at in [&a.2, &b.2] {
            assert!(http.delete(format!("{at}/assets/one")).send().await.unwrap().status().is_success());
        }
        names::settled(&f, &[&a.1, &b.1, &c]).await;
        assert_eq!(alike(&[&a.1, &b.1, &c]).conflicts[..], [] as [String; 0]);
    }
}

/// Two computers edit apart and sync: Undo takes back the entry it names on either of them, down to where they parted, and Redo brings
/// it all back. An edit the sync didn't keep is passed over, and of a text the sync put together from both, each edit takes its own out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_after_a_sync_takes_back_what_it_names() {
    use api::calcifer::project::{History, HistoryStep, HistoryStepped};
    use serde_json::json;
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        written.boxes[0].set("tool", json!("qwen-image-2/image"));
        written.boxes[0].set("seed", json!(9));
        written.boxes[0].set("description", json!("a red door"));
    });
    f.replicas().await;
    let one = |dir: &FsPath| names::opened(dir).written.boxes[0].map();
    let start = one(&f.a);
    let (a, b) = (calcifer(&f, "calcifer-a", &f.a).await, calcifer(&f, "calcifer-b", &f.b).await);
    let http = reqwest::Client::new();
    // The numbers are the same on both.
    for (at, edits) in [
        (&a.2, [json!({"megapixels": 1}), json!({"seed": 1}), json!({"seed": 3, "description": "a red door over the sea"}), json!({"description": "a red door over the wide sea"})]),
        (&b.2, [json!({"negative_prompt": "of B"}), json!({"seed": 2}), json!({"description": "one boat, a red door"}), json!({"turbo": true})]),
    ] {
        for fields in edits {
            let said = http.patch(format!("{at}/assets/one")).json(&json!({"fields": fields})).send().await.unwrap();
            assert!(said.status().is_success(), "{}", said.text().await.unwrap());
        }
    }
    for (project, dir, _) in [&a, &b, &a] {
        f.sync_open(dir, project).await.unwrap();
    }
    let merged = one(&a.1);
    assert_eq!(one(&b.1), merged);

    for (at, dir, other) in [(&a.2, &a.1, &b.1), (&b.2, &b.1, &a.1)] {
        let history = async || http.get(format!("{at}/history")).send().await.unwrap().json::<History>().await.unwrap();
        let step = async |way: &str, asked: &HistoryStep| {
            let said = http.post(format!("{at}/history/{way}")).json(asked).send().await.unwrap();
            assert!(said.status().is_success(), "{way} {asked:?}: {}", said.text().await.unwrap());
            said.json::<HistoryStepped>().await.unwrap()
        };
        let listed = history().await;
        assert_eq!(listed.entries.len(), 8, "{listed:?}");
        // As the page does it: the entry the answer before named.
        let (mut next, mut undone) = (listed.undo, vec![]);
        while let Some(id) = next {
            let was = one(dir);
            let done = step("undo", &HistoryStep { entry: Some(id.clone()), ..Default::default() }).await;
            let [entry] = &done.entries[..] else { panic!("{done:?}") };
            assert_eq!(entry.id, id);
            let is = one(dir);
            let moved: Vec<&str> = ["megapixels", "seed", "description", "negative_prompt", "turbo"].into_iter().filter(|field| was.get(*field) != is.get(*field)).collect();
            assert!(!moved.is_empty() && moved.iter().all(|field| entry.words.contains(field)), "{}: {moved:?}", entry.words);
            undone.push(id);
            next = done.undo;
        }
        assert_eq!((undone.len(), one(dir)), (7, start.clone()));
        let left: Vec<_> = history().await.entries.into_iter().filter(|entry| entry.undone.is_none()).collect();
        let [lost] = &left[..] else { panic!("{left:?}") };
        assert_eq!(lost.words, "Set seed on one");
        let named = http.post(format!("{at}/history/undo")).json(&json!({"entry": lost.id})).send().await.unwrap();
        let (status, said) = (named.status(), named.text().await.unwrap());
        assert!(status == 409 && said.contains("one's seed changed since"), "{status}: {said}");

        let mut next = history().await.redo;
        while let Some(id) = next {
            assert_eq!(Some(&id), undone.pop().as_ref());
            next = step("redo", &HistoryStep { entry: Some(id), ..Default::default() }).await.redo;
        }
        assert!(undone.is_empty(), "{undone:?}");
        assert_eq!(one(dir), merged);
        names::settled(&f, &[dir, other]).await;
        assert_eq!(one(other), merged);
    }
}

/// The other ways a merge keeps one of two edits. On either computer Undo gets past the one it didn't keep, to before the box they both
/// set was added, and Redo back to what was merged. A box that comes back has what the other computer wrote in it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn undo_gets_past_what_a_sync_did_not_keep() {
    use api::calcifer::project::HistoryStepped;
    use serde_json::json;
    let set = ("assets/one", Some(json!({"fields": {"description": "of A"}})));
    let delete = ("assets/one", None);
    let rename = |to: &str| ("rename", Some(json!({"from": "one", "to": to})));
    for (what, of_a, of_b) in [
        ("both delete it", &delete, &delete),
        ("one edits it, then the other deletes it", &set, &delete),
        ("one deletes it, then the other edits it", &delete, &set),
        ("both rename it", &rename("uno"), &rename("eins")),
        ("one renames it, then the other deletes it", &rename("uno"), &delete),
        ("one deletes it, then the other renames it", &delete, &rename("eins")),
    ] {
        let f = Fixture::new().await;
        edit(&f.a, |_, written| written.stamp_vocab());
        let boxes = |dir: &FsPath| names::opened(dir).written.boxes.iter().map(|held| (held.name.clone(), held.map())).collect::<BTreeMap<_, _>>();
        let start = boxes(&f.a);
        let http = reqwest::Client::new();
        let a = calcifer(&f, "calcifer-a", &f.a).await;
        let made = http.post(format!("{}/assets", a.2)).json(&json!({"tool": "qwen-image-2/image", "name": "two"})).send().await.unwrap();
        assert!(made.status().is_success(), "{}", made.text().await.unwrap());
        f.sync_open(&a.1, &a.0).await.unwrap();
        f.clone_to(&f.b).await;
        let b = calcifer(&f, "calcifer-b", &f.b).await;
        for (at, own, (route, body)) in [(&a.2, json!({"megapixels": 1}), of_a), (&b.2, json!({"megapixels": 4}), of_b)] {
            let asked = [
                http.patch(format!("{at}/assets/two")).json(&json!({"fields": own})),
                match (*route, body) {
                    ("rename", Some(body)) => http.post(format!("{at}/rename")).json(body),
                    (route, Some(body)) => http.patch(format!("{at}/{route}")).json(body),
                    (route, None) => http.delete(format!("{at}/{route}")),
                },
            ];
            for ask in asked {
                let said = ask.send().await.unwrap();
                assert!(said.status().is_success(), "{what}: {}", said.text().await.unwrap());
            }
        }
        for (project, dir, _) in [&a, &b, &a] {
            f.sync_open(dir, project).await.unwrap();
        }
        let merged = boxes(&a.1);
        assert_eq!(boxes(&b.1), merged, "{what}");
        for (at, dir, other) in [(&a.2, &a.1, &b.1), (&b.2, &b.1, &a.1)] {
            for (way, back) in [("undo", &start), ("redo", &merged)] {
                loop {
                    let said = http.post(format!("{at}/history/{way}")).json(&json!({})).send().await.unwrap();
                    let (status, said) = (said.status(), said.text().await.unwrap());
                    if status == 409 && said.contains("history_empty") {
                        break;
                    }
                    assert!(status.is_success(), "{what}, {way}: {said}");
                    let done: HistoryStepped = serde_json::from_str(&said).unwrap();
                    assert_eq!(done.entries.len(), 1, "{what}, {way}: {done:?}");
                    if what.contains("edits it") && way == "undo" && done.entries[0].words == "Deleted one" {
                        assert_eq!(boxes(dir)["one"]["description"], "of A", "{what}");
                    }
                }
                assert_eq!(&boxes(dir), back, "{what}, {way} on {}", dir.display());
            }
            names::settled(&f, &[dir, other]).await;
            assert_eq!(boxes(other), merged, "{what}");
        }
    }
}

/// cl-1477: two computers each add `hero`, and a `shot` that reads it. The project still opens, each shot reads the hero it was
/// written for, and the takes and the places on the board stay with their boxes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn boxes_two_computers_added_under_one_name_both_stay() {
    for merged_first in ["A", "B", "both at once"] {
        let f = Fixture::new().await;
        f.replicas().await;
        let mut takes = BTreeMap::new();
        for (dir, by, x) in [(&f.a, "A", 10.0), (&f.b, "B", 20.0)] {
            add_box(dir, "hero", by);
            add_box(dir, "shot", &format!("{by} <hero> and <one>"));
            takes.insert(by, import_on(dir, "hero", by.as_bytes()).0);
            let at = dir.join(db::DB);
            let mut conn = db::open(&at).unwrap();
            let before = db::load(&conn, &at).unwrap();
            let mut after = before.clone();
            let card = |x, attached_to: Option<&str>| api::calcifer::project::Card { x, y: 0.0, w: None, attached_to: attached_to.map(str::to_owned), collapsed: false };
            for (name, card) in [("hero", card(x, None)), ("shot", card(x, Some("hero")))] {
                Arc::make_mut(&mut after.canvas).insert(name.into(), db::CardRow { name: name.into(), card, seq: 1, by: by.into() });
            }
            db::commit(&mut conn, &at, &before, &mut after, &db::Extra::default(), vec![], || (), || ()).unwrap();
        }
        // Each says every box that goes by another name than it had there, or came with.
        let ids = |dir: &FsPath| -> BTreeMap<String, String> { crdt_names(dir).into_iter().map(|(id, name)| (name, id)).collect() };
        let (a_ids, b_ids) = (ids(&f.a), ids(&f.b));
        let told = |synced: api::calcifer::project::VaultSyncResult| {
            let mut told: Vec<_> = synced.renamed.into_iter().map(|held| (held.from, held.to, held.ours)).collect();
            told.sort();
            told
        };
        // The one of the lowest id keeps the name, so whose is renamed is this run's chance.
        let parted = |ours: &BTreeMap<String, String>, theirs: &BTreeMap<String, String>| -> Vec<(String, String, bool)> {
            ["hero", "shot"].map(|name| (name.to_owned(), format!("{name}_2"), ours[name] > theirs[name])).to_vec()
        };
        let own = |told: Vec<(String, String, bool)>| -> Vec<_> { told.into_iter().filter(|(.., ours)| *ours).collect() };
        if merged_first == "both at once" {
            // Each lists before the other sent anything, then each merges what the other sent before either sends its merge.
            for step in [Step::Listed, Step::Merge] {
                let (a, b) = (pause(&f.a, step), pause(&f.b, step));
                let (left, right, ()) = tokio::join!(f.sync(&f.a), f.sync(&f.b), async {
                    tokio::join!(a.arrived.notified(), b.arrived.notified());
                    a.resume.notify_one();
                    b.resume.notify_one();
                });
                let expected = if step == Step::Merge { (parted(&a_ids, &b_ids), parted(&b_ids, &a_ids)) } else { Default::default() };
                assert_eq!((told(left), told(right)), expected);
            }
            f.sync(&f.a).await;
            f.sync(&f.b).await;
        } else {
            let (first, second, sent, merged) = if merged_first == "B" { (&f.a, &f.b, &a_ids, &b_ids) } else { (&f.b, &f.a, &b_ids, &a_ids) };
            assert!(told(f.sync(first).await).is_empty());
            assert_eq!(told(f.sync(second).await), parted(merged, sent));
            // The other hears of its own.
            assert_eq!(told(f.sync(first).await), own(parted(sent, merged)));
        }
        let c = f.home.path().join("C");
        f.clone_to(&c).await;

        let read = read_boxes(&f.a);
        assert_eq!(read.keys().collect::<Vec<_>>(), ["hero", "hero_2", "one", "shot", "shot_2"]);
        for dir in [&f.a, &f.b, &c] {
            assert_eq!(read_boxes(dir), read, "{}", dir.display());
            let at = dir.join(db::DB);
            let stored = db::load(&db::open(&at).unwrap(), &at).unwrap();
            for hero in ["hero", "hero_2"] {
                let by = read[hero].as_str();
                assert_eq!(stored.lock.asset(hero).unwrap().versions.iter().map(|take| &take.id).collect::<Vec<_>>(), [&takes[by]]);
                let shot = read.iter().find(|(name, said)| name.starts_with("shot") && said.starts_with(by)).unwrap();
                assert_eq!(*shot.1, format!("{by} <{hero}> and <one>"));
                let (hero, shot) = (&stored.canvas[&crate::project::graph::name_key(hero)], &stored.canvas[&crate::project::graph::name_key(shot.0)]);
                assert_eq!((hero.card.x, shot.card.x), (shot.card.x, if by == "A" { 10.0 } else { 20.0 }));
                assert_eq!(shot.card.attached_to.as_deref(), Some(hero.name.as_str()));
            }
        }
        for dir in [&f.a, &f.b] {
            let still = f.sync(dir).await;
            assert_eq!((still.pushed_deltas, still.pulled_deltas), (0, 0));
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_way_concurrent_discard_restore_rename_reuse_collision_and_pin_stability() {
    let f = Fixture::new().await;
    let shared = import_on(&f.a, "one", b"shared take 1");
    f.replicas().await;
    let c = f.home.path().join("C");
    f.clone_to(&c).await;

    // 3-way offline divergence:
    // - Replica A renames "one" -> "renamed_one", creates a brand-new box "one" with a take,
    //   and discards `shared` on "renamed_one".
    edit(&f.a, |lock, written| {
        written.renamed("one", "renamed_one").unwrap();
        crate::project::renamed(lock, "one", "renamed_one");
        lock.asset_mut("renamed_one", "image").discard(1);
    });
    add_box(&f.a, "one", "reused box prompt");
    let t_reused = import_on(&f.a, "one", b"reused box take");

    // - Replica B and Replica C (both offline on the old name "one") import colliding take #2
    //   with IDENTICAL media bytes! Replica C pins its take using `selected_version_id`.
    let identical_media = b"identical media bytes for collision pin test";
    let tb = import_on(&f.b, "one", identical_media);
    let tc = import_on(&c, "one", identical_media);
    assert_eq!(tb.1, tc.1, "both takes share identical media hash");
    edit(&c, |_, written| {
        written
            .selected_version("one", 2, Some(&tc.0), &tc.1)
            .unwrap();
    });

    // Converge all 3 replicas purely via Automerge CRDT.
    for dir in [&f.a, &f.b, &c, &f.a, &f.b, &c] {
        f.sync(dir).await;
    }
    let d = f.home.path().join("D");
    f.clone_to(&d).await;

    let mut colliding = [tb.0.clone(), tc.0.clone()];
    colliding.sort();
    let expected_tc_num: u32 = if colliding[0] == tc.0 { 2 } else { 3 };

    for dir in [&f.a, &f.b, &c, &d] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let renamed = stored.lock.asset("renamed_one").expect("renamed_one asset");
        let reused = stored.lock.asset("one").expect("reused one asset");
        assert_ne!(renamed.id, reused.id);
        assert_eq!(
            renamed.discarded.iter().map(|v| (v.number, v.id.as_str())).collect::<Vec<_>>(),
            vec![(1, shared.0.as_str())],
            "shared discarded in {}",
            dir.display()
        );
        assert_eq!(
            renamed.versions.iter().map(|v| (v.number, v.id.as_str())).collect::<Vec<_>>(),
            vec![(2, colliding[0].as_str()), (3, colliding[1].as_str())],
            "colliding takes in {}",
            dir.display()
        );
        assert_eq!(
            reused.versions.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(),
            vec![t_reused.0.as_str()],
            "reused box takes in {}",
            dir.display()
        );
        let boxed = stored.written.get("renamed_one").unwrap();
        assert_eq!(
            boxed.get("selected_version_id").and_then(serde_json::Value::as_str),
            Some(tc.0.as_str()),
            "selected_version_id preserved in {}",
            dir.display()
        );
        assert_eq!(
            boxed.get("selected_version").and_then(serde_json::Value::as_u64),
            Some(u64::from(expected_tc_num)),
            "selected_version reconciled unambiguously in {}",
            dir.display()
        );
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }

    // Concurrent metadata edits to distinct keys on `tb` + concurrent restore of `shared`!
    edit(&f.a, |lock, _| {
        let v = lock
            .asset_mut("renamed_one", "image")
            .versions
            .iter_mut()
            .find(|v| v.id == tb.0)
            .unwrap();
        v.metadata
            .entry("image".into())
            .or_default()
            .insert("from_a".into(), serde_json::json!(true));
    });
    edit(&f.b, |lock, _| {
        let v = lock
            .asset_mut("renamed_one", "image")
            .versions
            .iter_mut()
            .find(|v| v.id == tb.0)
            .unwrap();
        v.metadata
            .entry("image".into())
            .or_default()
            .insert("from_b".into(), serde_json::json!("ok"));
    });
    edit(&c, |lock, _| {
        lock.asset_mut("renamed_one", "image").undiscard(1);
    });

    for dir in [&f.a, &f.b, &c, &f.a, &f.b, &c] {
        f.sync(dir).await;
    }
    let e = f.home.path().join("E");
    f.clone_to(&e).await;

    for dir in [&f.a, &f.b, &c, &e] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let renamed = stored.lock.asset("renamed_one").unwrap();
        assert!(renamed.discarded.is_empty(), "shared restored in {}", dir.display());
        assert_eq!(renamed.versions.len(), 3);
        let tb_ver = renamed.versions.iter().find(|v| v.id == tb.0).unwrap();
        let img_meta = tb_ver.metadata.get("image").expect("merged image metadata");
        assert_eq!(img_meta.get("from_a"), Some(&serde_json::json!(true)));
        assert_eq!(img_meta.get("from_b"), Some(&serde_json::json!("ok")));
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }

    // Steady-state no-op across all 3 active replicas.
    for dir in [&f.a, &f.b, &c] {
        let res = f.sync(dir).await;
        assert_eq!((res.pushed_deltas, res.pulled_deltas), (0, 0));
    }
}

#[test]
fn per_version_incremental_delta_is_o1_on_large_take_history() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("proj");
    make_project(&dir, "proj-o1", "O1 Test", &[("hero", "prompt")]);
    edit(&dir, |lock, _| {
        let asset = lock.asset_mut("hero", "image");
        for n in 1..=40u32 {
            // Distinct pseudo-random hex prompt per take so full doc is non-trivial even compressed.
            let mut prompt = String::new();
            for chunk in 0..8u32 {
                let digest = Sha256::digest(format!("take-{n}-chunk-{chunk}").as_bytes());
                prompt.push_str(&hex::encode(digest));
            }
            asset.list(folder::Version {
                id: format!("take-{n:03}"),
                number: n,
                files: [("image".into(), format!("sha256:{n:064x}"))].into(),
                text: Some(prompt),
                ..Default::default()
            });
        }
        asset.numbered = 40;
    });
    let at = dir.join(db::DB);
    let mut snap_before = db::read_sync_snapshot(&at).unwrap();
    let full_bytes = snap_before.doc.doc.save().len();
    let before_heads = snap_before.doc.doc.get_heads();
    assert!(full_bytes > 8_000, "expected substantial full doc, got {full_bytes}");

    // Toggle `discarded` on a single take: must emit a tiny O(1) Automerge delta (1 op).
    edit(&dir, |lock, _| {
        lock.asset_mut("hero", "image").discard(20);
    });
    let mut snap_after = db::read_sync_snapshot(&at).unwrap();
    let delta_bytes = snap_after.doc.doc.save_after(&before_heads).len();
    let changes = snap_after.doc.doc.get_changes(&before_heads);
    assert_eq!(changes.len(), 1, "expected exactly 1 incremental Automerge change");
    assert_eq!(
        changes[0].len(),
        1,
        "toggling discarded on 1 of 40 takes must emit exactly 1 Automerge op, got {}",
        changes[0].len()
    );
    assert!(
        delta_bytes < 512,
        "toggling discarded on 1 of 40 takes must produce O(1) Automerge delta (got {delta_bytes} bytes vs {full_bytes} full)"
    );
}

#[path = "vault_keybag_sync_tests.rs"]
mod keybag;

#[path = "vault_sync_names_tests.rs"]
mod names;

#[path = "vault_sync_values_tests.rs"]
mod values;

#[path = "vault_sync_undo_tests.rs"]
mod undo;

#[path = "vault_sync_words_tests.rs"]
mod words;

#[path = "vault_sync_texts_tests.rs"]
mod texts;

#[path = "vault_sync_tools_tests.rs"]
mod tools;

/// Takes in a form that this Cozy can't read, which come with a sync: their box says so, each time it's read. Deleted here and brought back,
/// they're there on both computers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn takes_this_cozy_cant_read_come_with_a_sync_and_stay() {
    let f = Fixture::new().await;
    edit(&f.a, |lock, _| lock.asset_mut("one", "image").list(folder::Version { id: "take-1".into(), number: 1, text: Some("a lamp".into()), ..Default::default() }));
    let load = |dir: &FsPath| {
        let at = dir.join(db::DB);
        db::load(&db::open(&at).unwrap(), &at).unwrap()
    };
    let id = load(&f.a).written.get("one").unwrap().id.clone();
    crate::project::newer_tests::unreadable(&f.a, &id, "take-1");
    f.replicas().await;
    let unread = |dir: &FsPath| load(dir).lock.asset("one").map_or(0, |held| held.unread.len());
    assert_eq!((unread(&f.b), unread(&f.b)), (1, 1));
    let boxed = load(&f.b).written.get("one").unwrap().clone();
    edit(&f.b, |lock, written| {
        written.removed("one").map(drop).unwrap();
        lock.set_aside("one", &id, None, BTreeSet::new());
    });
    for dir in [&f.b, &f.a] { f.sync(dir).await; }
    assert!(load(&f.a).written.get("one").is_none());
    edit(&f.b, |lock, written| {
        assert!(lock.restore("one", &id));
        written.boxes.push(boxed);
    });
    for dir in [&f.b, &f.a] { f.sync(dir).await; }
    assert_eq!((unread(&f.a), unread(&f.b)), (1, 1));
    for dir in [&f.a, &f.b] {
        let at = dir.join(db::DB);
        let take = db::document(&db::open(&at).unwrap(), &at).unwrap().record_in("assets", &id).unwrap()["versions"]["take-1"].clone();
        assert_eq!((take["purged"].clone(), take["files"][0]["in"].clone()), (serde_json::json!(false), serde_json::json!("another shape")), "{}", dir.display());
    }
}

/// Two computers upscale the same take to the same size, and one picks its own (cl-1912). Both upscales are on both computers, called alike there, the
/// picked one is picked, and the box has no take more.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upscales_of_one_take_made_on_two_computers_come_together() {
    let upscale = |dir: &FsPath, media: &'static [u8], at: i64| {
        let id = crate::project::new_key();
        let (made, sha256) = (id.clone(), format!("sha256:{}", write_media(dir, "png", media)));
        edit(dir, move |lock, _| {
            let take = lock.asset("one").unwrap().versions[0].id.clone();
            let of = folder::UpscaleOf { take, size: "2K".into(), nth: 1 };
            let mut version = folder::Version { id: made, files: BTreeMap::from([("image".to_owned(), sha256)]), upscale_of: Some(of), created_at_ms: Some(at), ..Default::default() };
            version.number = lock.number_for("one", "image", &version);
            lock.asset_mut("one", "image").list(version);
        });
        id
    };
    let f = Fixture::new().await;
    import(&f.a, MEDIA);
    f.replicas().await;
    let (later, first) = (upscale(&f.a, b"upscale A", 20), upscale(&f.b, b"upscale B", 10));
    let picked = later.clone();
    edit(&f.a, move |lock, _| crate::project::assets::set_metadata(lock, "one", 1, folder::UPSCALE, folder::picking(&picked)));
    import(&f.b, b"take of B");
    for dir in [&f.a, &f.b, &f.a, &f.b] { f.sync(dir).await; }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    for dir in [&f.a, &f.b, &c] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let asset = stored.lock.asset("one").unwrap();
        let take = &asset.versions[0];
        let called: Vec<_> = asset.upscales(take, &stored.lock.files).into_iter().map(|(upscale, of)| (upscale.id.clone(), of.size, of.nth)).collect();
        assert_eq!(called, [(first.clone(), "2K".to_owned(), 1), (later.clone(), "2K".to_owned(), 2)], "in {}", dir.display());
        assert_eq!(asset.picked(take).map(|upscale| &upscale.id), Some(&later), "in {}", dir.display());
        assert_eq!(asset.versions.iter().map(|take| take.number).collect::<Vec<_>>(), [1, 2], "the box's own takes");
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }
}

/// One computer deletes a take for good while another upscales it: the upscale goes with its take, with its file, on both and in a clone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_upscale_goes_with_the_take_that_another_computer_deleted_for_good() {
    let f = Fixture::new().await;
    let (take, _) = import(&f.a, MEDIA);
    import(&f.a, b"a take that stays");
    f.replicas().await;
    edit(&f.a, |lock, _| {
        let one = lock.asset_mut("one", "image");
        one.discard(1);
        one.clear_discarded(None);
    });
    let id = crate::project::new_key();
    let sha256 = format!("sha256:{}", write_media(&f.b, "png", b"an upscale of it"));
    let (made, file, of) = (id.clone(), sha256.clone(), take.clone());
    edit(&f.b, move |lock, _| {
        let path = format!("files/{}.png", folder::hex_of(&file));
        lock.files.insert(file.clone(), folder::File { path, ext: ".png".into(), row: true, ..Default::default() });
        let of = folder::UpscaleOf { take: of, size: "2K".into(), nth: 1 };
        let mut version = folder::Version { id: made, files: BTreeMap::from([("image".to_owned(), file)]), upscale_of: Some(of), ..Default::default() };
        version.number = lock.number_for("one", "image", &version);
        lock.asset_mut("one", "image").list(version);
    });
    for dir in [&f.a, &f.b, &f.a] { f.sync(dir).await; }
    let load = |dir: &FsPath| { let at = dir.join(db::DB); db::load(&db::open(&at).unwrap(), &at).unwrap() };
    let films = |dir: &FsPath| load(dir).lock.asset("one").unwrap().films.iter().map(|film| film.id.clone()).collect::<Vec<_>>();
    let file = |dir: &FsPath| dir.join(folder::FILES).join(format!("{}.png", folder::hex_of(&sha256)));
    for dir in [&f.a, &f.b] {
        assert!(file(dir).exists() && load(dir).lock.has_left_alone(), "it's there without its take in {}", dir.display());
        // As it is right after the sync where the project is open, else as it opens.
        let folder = folder::Folder::at(dir);
        crate::project::upscales::follow("synced", &folder).unwrap();
        assert_eq!(films(dir), Vec::<String>::new(), "{}", dir.display());
        crate::project::purge::purge(&folder, crate::project::now_ms()).unwrap();
        assert!(!file(dir).exists(), "the purge took its file in {}", dir.display());
    }
    names::settled(&f, &[&f.a, &f.b]).await;
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    for dir in [&f.a, &f.b, &c] {
        assert_eq!((films(dir), load(dir).lock.asset("one").unwrap().versions.len(), file(dir).exists()), (vec![], 1, false), "{}", dir.display());
    }
}

/// Two computers each have a film made of a shot, and each chooses another of an older one (cl-1845). Both films and both choices are on both computers, a
/// shot plays the same film there, and the box's own takes keep their numbers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn films_of_shots_and_what_two_computers_chose_come_together() {
    let says = |inputs: &str| folder::MadeFor { inputs: inputs.into(), along: vec![folder::Along { frame: 12, inputs: "a pin".into(), until: None }] };
    let film = |dir: &FsPath, media: &'static [u8], seq: u32| {
        let id = crate::project::new_key();
        let (made, sha256) = (id.clone(), format!("sha256:{}", write_media(dir, "mp4", media)));
        edit(dir, move |lock, _| {
            let of = folder::OfShot { shot: "s1".into(), made_for: BTreeMap::from([(says("first").key(), says("first"))]), seq, frames: 120, holds: 124, ..Default::default() };
            let mut version = folder::Version { id: made, files: BTreeMap::from([("video".to_owned(), sha256)]), of_shot: Some(of), ..Default::default() };
            version.number = lock.number_for("one", "image", &version);
            lock.asset_mut("one", "image").list(version);
        });
        id
    };
    let chooses = |dir: &FsPath, id: &str, words: &'static str| {
        let id = id.to_owned();
        edit(dir, move |lock, _| {
            let of = lock.asset_mut("one", "image").films.iter_mut().find(|film| film.id == id).unwrap().of_shot.as_mut().unwrap();
            of.seq = 9;
            of.made_for.insert(says(words).key(), says(words));
        });
    };
    let f = Fixture::new().await;
    import(&f.a, MEDIA);
    let (old, older) = (film(&f.a, b"film 1", 1), film(&f.a, b"film 2", 2));
    f.replicas().await;
    let (left, right) = (film(&f.a, b"film A", 3), film(&f.b, b"film B", 3));
    // The same film for other words on each, and then another film on each at the same time.
    chooses(&f.a, &old, "said on A");
    chooses(&f.b, &old, "said on B");
    chooses(&f.b, &older, "said on B");
    import(&f.b, b"take of B");
    for dir in [&f.a, &f.b, &f.a, &f.b] { f.sync(dir).await; }
    let c = f.home.path().join("C");
    f.clone_to(&c).await;
    for dir in [&f.a, &f.b, &c] {
        let at = dir.join(db::DB);
        let conn = db::open(&at).unwrap();
        let stored = db::load(&conn, &at).unwrap();
        let asset = stored.lock.asset("one").unwrap();
        let films: BTreeSet<&str> = asset.films.iter().map(|film| film.id.as_str()).collect();
        assert_eq!(films, BTreeSet::from([&old, &older, &left, &right].map(String::as_str)), "films in {}", dir.display());
        assert_eq!(asset.films.iter().map(|film| film.number).collect::<BTreeSet<_>>().len(), 4, "each has its number");
        assert_eq!(asset.versions.iter().map(|take| take.number).collect::<Vec<_>>(), [1, 2], "the box's own takes");
        let chosen = asset.films.iter().find(|film| film.id == old).unwrap().of_shot.as_ref().unwrap();
        for words in ["first", "said on A", "said on B"] { assert!(chosen.suits(&says(words), 100), "{words} in {}", dir.display()); }
        assert_eq!(asset.films_of("s1")[0].id, old.clone().max(older.clone()), "what plays in {}", dir.display());
        assert!(db::integrity(&conn, &at).unwrap().is_empty());
    }
}
