//! Controlled interleavings against a real pinned TLS VaultPeer. Every operation reopens project.db.
use super::*;
use super::super::{KEYBAG_FILE, stage_clone};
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
    Listed,
    Merge,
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
            vec![(key.verifying_key().to_bytes(), PeerTier::VaultPeer)],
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
        let routes = crate::project::routes(&api).with_state(api);
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/vaults/clone", listen.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listen, routes).await.unwrap() });
        (reqwest::Client::new().post(url), task)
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
        let next = f.created.keybag.new_generation(password()).unwrap();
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupted_rotation_restores_the_last_durable_generation() {
    let f = Fixture::new().await;
    let (_, digest) = import(&f.a, MEDIA);
    let hash = folder::hex_of(&digest);
    f.sync(&f.a).await;
    let second = f.created.keybag.new_generation(password()).unwrap();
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

    let third = second.keybag.new_generation(password()).unwrap();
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotation_refuses_to_hide_a_concurrent_old_generation_edit() {
    let f = Fixture::new().await;
    f.replicas().await;
    let next = f.created.keybag.new_generation(password()).unwrap();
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
    use std::collections::BTreeMap;
    let branch = |id: &str| {
        let mut lock = folder::Lock::default();
        let asset = lock.asset_mut("one", "image");
        asset.id = "asset".into();
        asset.list(folder::Version {
            id: id.into(),
            number: 2,
            text: Some(id.into()),
            ..Default::default()
        });
        lock.assets
    };
    for order in [["a", "b", "c"], ["c", "b", "a"], ["b", "c", "a"]] {
        let mut assets = BTreeMap::new();
        for id in order {
            db::merge_assets(&mut assets, &branch(id)).unwrap();
        }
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
        let discarded: Vec<_> = asset
            .discarded
            .iter()
            .map(|v| (v.id.as_str(), v.discard_rev))
            .collect();
        assert_eq!(active, vec![t2.0.as_str()], "active takes in {}", dir.display());
        assert_eq!(
            discarded,
            vec![(t1.0.as_str(), 1)],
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
        let active: BTreeMap<_, _> = asset
            .versions
            .iter()
            .map(|v| (v.id.as_str(), v.discard_rev))
            .collect();
        assert_eq!(
            active,
            BTreeMap::from([(t1.0.as_str(), 2), (t2.0.as_str(), 0)]),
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
