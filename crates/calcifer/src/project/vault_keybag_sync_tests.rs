//! A changed passphrase or recovery secret reaches a synced copy, through the routes a client uses and a real
//! pinned-TLS VaultPeer.
use super::*;
use super::super::super::{LOG_PAGE_LIMIT, first_generation, keybag_replaced, new_generation, scan_local_media};
use api::calcifer::project::VaultSyncResult;
use crate::project::vault::locking_tests::{TestVault, VAULT_TEST_SERIAL, open_test_vault};
use serde_json::{Value, json};

const OLD: &str = "the first passphrase";
const NEW: &str = "the second passphrase";

/// One computer's unlocked project, beside the peer it syncs with.
struct Owner {
    f: Fixture,
    vault: TestVault,
    view: PathBuf,
    url: String,
    server: tokio::task::JoinHandle<()>,
    clones: std::cell::Cell<u32>,
}

impl Owner {
    async fn new() -> Self {
        let f = Fixture::new().await;
        let (api, url, server) = f.controller().await;
        let vault = open_test_vault(&api, f.home.path(), "film", OLD);
        let view = crate::project::vault::sync_context(&vault.root).unwrap().view;
        Self { f, vault, view, url, server, clones: Default::default() }
    }

    async fn with_content() -> Self {
        let owner = Self::new().await;
        write_media(&owner.view, "png", MEDIA);
        add_box(&owner.view, "one", "original");
        owner
    }

    fn vault_id(&self) -> String {
        project_vault::sync::opaque_vault_id(&self.vault.id)
    }

    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let sent = reqwest::Client::new().post(format!("{}{path}", self.url)).json(&body).send().await.unwrap();
        (sent.status().as_u16(), sent.json().await.unwrap())
    }

    /// `cozy vault <action>`.
    async fn change(&self, body: Value) -> Value {
        let (status, changed) = self.post(&format!("/v1/projects/{}/vault", self.vault.id), body).await;
        assert_eq!(status, 200, "{changed}");
        changed
    }

    async fn sync(&self) -> Value {
        let (status, synced) = self.post(&format!("/v1/projects/{}/vault/sync", self.vault.id), json!({"machine": "nas"})).await;
        assert_eq!(status, 200, "{synced}");
        synced
    }

    /// What `cozy vault status` says the copy opens with.
    async fn copy_status(&self) -> Value {
        let asked = reqwest::get(format!("{}/v1/projects/{}/vault/status", self.url, self.vault.id)).await.unwrap();
        let status: Value = asked.json().await.unwrap();
        status["peers"][0]["keys"].clone()
    }

    /// `cozy vault clone` with `credential`: its boxes, or what refused it.
    async fn clone_with(&self, credential: (&str, &str)) -> Result<BTreeMap<String, String>, String> {
        self.clones.set(self.clones.get() + 1);
        let dest = platform::durable::canonical(self.f.home.path()).unwrap().join(format!("clone-{}", self.clones.get()));
        let (status, reply) = self
            .post("/v1/vaults/clone", json!({"machine": "nas", "vault_id": self.vault_id(), "dest_dir": dest,
                credential.0: credential.1, "unencrypted": true}))
            .await;
        match status {
            201 => {
                let files = fs::read_dir(dest.join(folder::FILES)).unwrap().count();
                assert_eq!(files, 1, "the clone holds the project's media");
                Ok(box_prompts(&dest))
            }
            _ => Err(reply["error"]["code"].as_str().unwrap_or_default().to_owned()),
        }
    }

    /// Everything the peer holds of the project's content: its log, and each blob's file with when it was written.
    fn content(&self) -> (Vec<(i64, String)>, BTreeMap<PathBuf, std::time::SystemTime>) {
        let peer = rusqlite::Connection::open(self.f.peer.vaults_dir().join("vaults.sqlite3")).unwrap();
        let mut log = peer.prepare("SELECT seq, envelope_id FROM log_envelopes ORDER BY seq").unwrap();
        let log = log.query_map([], |row| Ok((row.get(0)?, row.get(1)?))).unwrap().collect::<Result<_, _>>().unwrap();
        let blobs = fs::read_dir(self.f.peer.vaults_dir().join(self.vault_id()).join("blobs")).unwrap()
            .map(|entry| entry.unwrap())
            .map(|entry| (entry.path(), entry.metadata().unwrap().modified().unwrap()))
            .collect();
        (log, blobs)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.server.abort();
    }
}

/// What a copy opens with, as the sync and status routes say it.
fn keys(passphrase: &str, recovery: &str) -> Value {
    json!({"passphrase": passphrase, "recovery": recovery})
}

fn current() -> Value {
    keys("current", "current")
}

fn sent(synced: &Value) -> [u64; 3] {
    ["pushed_deltas", "uploaded_blobs", "uploaded_bytes"].map(|field| synced[field].as_u64().unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_changed_passphrase_reaches_the_copy_without_its_content() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let boxes = box_prompts(&owner.view);
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Ok(boxes.clone()));
    let content = owner.content();

    let changed = owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    assert_eq!(changed["stale_copies"], json!(["nas"]));
    assert_eq!(owner.copy_status().await, keys("outdated", "current"));
    let synced = owner.sync().await;
    assert_eq!(owner.copy_status().await, current());
    assert_eq!(owner.clone_with(("passphrase", NEW)).await, Ok(boxes));
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Err("vault_unlock_failed".into()));
    assert_eq!(sent(&synced), [0, 0, 0]);
    assert_eq!(owner.content(), content, "a new passphrase sends none of the project's content");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replaced_recovery_secret_reaches_the_copy_without_its_content() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    let secret = |changed: Value| changed["recovery_secret"].as_str().unwrap().to_owned();
    let first = secret(owner.change(json!({"action": "recovery"})).await);
    owner.sync().await;
    let boxes = box_prompts(&owner.view);
    assert_eq!(owner.clone_with(("recovery_secret", &first)).await, Ok(boxes.clone()));
    let content = owner.content();

    let second = secret(owner.change(json!({"action": "recovery"})).await);
    let synced = owner.sync().await;
    assert_eq!(owner.clone_with(("recovery_secret", &second)).await, Ok(boxes));
    assert_eq!(owner.clone_with(("recovery_secret", &first)).await, Err("vault_unlock_failed".into()));
    assert_eq!(sent(&synced), [0, 0, 0]);
    assert_eq!(owner.content(), content, "a new recovery secret sends none of the project's content");
}

/// Another device's clone of the project, and its keybag as it last changed it.
struct OtherDevice {
    dir: PathBuf,
    keybag: Keybag,
    secret: project_vault::ProjectSecret,
}

impl OtherDevice {
    async fn clone_of(owner: &Owner, passphrase: &str) -> Self {
        let (keybag, secret, keys) = fetch_and_unlock_keybag(&owner.f.client, "nas", &owner.vault_id(),
            Credential::Passphrase(SecretString::from(passphrase.to_owned()))).await.unwrap();
        let dir = owner.f.home.path().join("other-device");
        fs::create_dir(&dir).unwrap();
        materialize_cloned_view(&dir, &dir, Arc::new(keys), "nas", &owner.f.client, false).await.unwrap();
        Self { dir, keybag, secret }
    }

    async fn change_and_sync(&mut self, owner: &Owner, passphrase: &str) -> Value {
        self.change(|keybag, secret| keybag.change_passphrase(secret, SecretString::from(passphrase.to_owned())).unwrap());
        self.sync(owner).await
    }

    fn change<T>(&mut self, change: impl FnOnce(&mut Keybag, &project_vault::ProjectSecret) -> T) -> T {
        let mut keybag = self.keybag.clone();
        let changed = change(&mut keybag, &self.secret);
        keybag_replaced(&self.dir, Some(&self.keybag), &keybag).unwrap();
        self.keybag = keybag;
        changed
    }

    /// What the copy opens with after.
    async fn sync(&self, owner: &Owner) -> Value {
        let keys = Arc::new(SyncKeys::derive(&self.secret).unwrap());
        let synced: VaultSyncResult =
            sync_project_dir(&self.dir, keys, &self.keybag.to_bytes().unwrap(), "nas", &owner.f.client).await.unwrap();
        json!(synced.keys)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_passphrase_set_on_another_device_is_kept_until_this_one_sets_a_later_one() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let mut other = OtherDevice::clone_of(&owner, OLD).await;
    assert_eq!(other.change_and_sync(&owner, "theirs").await, current());

    // This device's own is the older one.
    assert_eq!(owner.sync().await["keys"], keys("different", "current"));
    assert!(owner.clone_with(("passphrase", "theirs")).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Err("vault_unlock_failed".into()));
    assert_eq!(owner.copy_status().await, keys("different", "current"));

    // Set here after this device saw theirs, so later than it.
    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    assert_eq!(owner.copy_status().await, keys("outdated", "current"));
    assert_eq!(owner.sync().await["keys"], current());
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", "theirs")).await, Err("vault_unlock_failed".into()));

    // Both set one, neither having seen the other's: the copy keeps what it has, and says so.
    owner.change(json!({"action": "passphrase", "passphrase": "ours again"})).await;
    other.keybag = fetch_and_unlock_keybag(&owner.f.client, "nas", &owner.vault_id(),
        Credential::Passphrase(SecretString::from(NEW.to_owned()))).await.unwrap().0;
    other.change_and_sync(&owner, "theirs again").await;
    assert_eq!(owner.sync().await["keys"], keys("different", "current"));
    assert!(owner.clone_with(("passphrase", "theirs again")).await.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_synced_before_keybags_were_tracked_updates_its_copy() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let forget = || db::update_sync_meta(&owner.view.join(db::DB), |raw| {
        let mut meta: Value = serde_json::from_str(raw.unwrap()).unwrap();
        meta.as_object_mut().unwrap().remove("came_after");
        meta["peers"]["nas"].as_object_mut().unwrap().remove("keybag").unwrap();
        Ok(meta.to_string())
    }).unwrap();

    // Changed since: what it replaced is known.
    forget();
    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    let synced = owner.sync().await;
    assert_eq!((&synced["keys"], sent(&synced)), (&current(), [0, 0, 0]));
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());

    // Changed before: the copy's may be another device's newer one, so it stays until this device's next change.
    owner.change(json!({"action": "passphrase", "passphrase": "third"})).await;
    forget();
    assert_eq!(owner.sync().await["keys"], keys("different", "current"));
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
    owner.change(json!({"action": "passphrase", "passphrase": "fourth"})).await;
    assert_eq!(owner.sync().await["keys"], current());
    assert!(owner.clone_with(("passphrase", "fourth")).await.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_interrupted_passphrase_update_finishes_on_the_next_sync() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let content = owner.content();

    // Stopped after the copy took the new keybag, before this device saved that it did.
    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    let local = db::open(&owner.view.join(db::DB)).unwrap();
    local.execute_batch("CREATE TRIGGER interrupt_ack BEFORE INSERT ON meta WHEN NEW.key = 'vault_sync:v1'
        BEGIN SELECT RAISE(ABORT, 'interrupted acknowledgement'); END;").unwrap();
    let (status, _) = owner.post(&format!("/v1/projects/{}/vault/sync", owner.vault.id), json!({"machine": "nas"})).await;
    assert_ne!(status, 200);
    local.execute_batch("DROP TRIGGER interrupt_ack").unwrap();
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());

    // Changed again before the retry.
    owner.change(json!({"action": "passphrase", "passphrase": "third"})).await;
    let synced = owner.sync().await;
    assert_eq!((&synced["keys"], sent(&synced)), (&current(), [0, 0, 0]));
    assert!(owner.clone_with(("passphrase", "third")).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", NEW)).await, Err("vault_unlock_failed".into()));
    assert_eq!(owner.content(), content);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotated_keys_replace_the_copy_s_keybag_and_content() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let boxes = box_prompts(&owner.view);
    let (old_log, old_blobs) = owner.content();
    let first = Keybag::load(&owner.vault.root.join(KEYBAG_FILE)).unwrap();
    let (mut rotated, copies) = new_generation(&owner.view, &first, SecretString::from("rotated".to_owned())).unwrap();
    assert_eq!(copies, ["nas"]);
    let keys = Arc::new(SyncKeys::derive(&rotated.secret).unwrap());
    let sync = async |keybag: &Keybag| sync_project_dir(&owner.view, keys.clone(), &keybag.to_bytes().unwrap(), "nas", &owner.f.client).await;

    // Interrupted as the peer switches: the copy opens as it did.
    let peer = rusqlite::Connection::open(owner.f.peer.vaults_dir().join("vaults.sqlite3")).unwrap();
    peer.execute_batch("CREATE TRIGGER interrupt_snapshot BEFORE INSERT ON log_envelopes
        BEGIN SELECT RAISE(ABORT, 'interrupted publication'); END;").unwrap();
    assert!(sync(&rotated.keybag).await.is_err());
    peer.execute_batch("DROP TRIGGER interrupt_snapshot").unwrap();
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Ok(boxes.clone()));

    // The passphrase changed again before the retry: the rotation carries the latest.
    let before = rotated.keybag.clone();
    rotated.keybag.change_passphrase(&rotated.secret, SecretString::from(NEW.to_owned())).unwrap();
    keybag_replaced(&owner.view, Some(&before), &rotated.keybag).unwrap();
    let synced = sync(&rotated.keybag).await.unwrap();
    assert_eq!((synced.generation, synced.pushed_deltas, json!(synced.keys)), (2, 1, current()));
    assert_eq!(owner.clone_with(("passphrase", NEW)).await, Ok(boxes));
    for refused in [OLD, "rotated"] {
        assert_eq!(owner.clone_with(("passphrase", refused)).await, Err("vault_unlock_failed".into()));
    }
    // What a clone reads is the new generation's alone, its media sent again under the new key.
    let log = owner.f.client.get_vault_log(&owner.vault_id(), 0, LOG_PAGE_LIMIT).await.unwrap();
    assert_eq!(log.entries.iter().map(|entry| entry.envelope.generation).collect::<Vec<_>>(), [2]);
    let sha = scan_local_media(&owner.view).unwrap().into_keys().next().unwrap();
    let blobs = owner.content().1;
    assert!(blobs.keys().any(|path| path.ends_with(keys.opaque_blob_id(&sha))));
    println!("log rows on the peer {} -> {}, blob files {} -> {}", old_log.len(), owner.content().0.len(), old_blobs.len(), blobs.len());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_passphrase_and_a_recovery_secret_set_on_two_devices_both_stay() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    let secret = |changed: Value| changed["recovery_secret"].as_str().unwrap().to_owned();
    let refused = || Err("vault_unlock_failed".to_owned());
    let first = secret(owner.change(json!({"action": "recovery"})).await);
    owner.sync().await;
    let mut other = OtherDevice::clone_of(&owner, OLD).await;

    // The recovery secret there, the passphrase here.
    let second = other.change(|keybag, secret| keybag.replace_recovery(secret).unwrap().expose().to_owned());
    assert_eq!(other.sync(&owner).await, current());
    assert_eq!(owner.sync().await["keys"], keys("current", "different"));
    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    assert_eq!(owner.copy_status().await, keys("outdated", "different"));
    let synced = owner.sync().await;
    assert_eq!((&synced["keys"], sent(&synced)), (&keys("current", "different"), [0, 0, 0]));
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
    assert!(owner.clone_with(("recovery_secret", &second)).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, refused());
    assert_eq!(owner.clone_with(("recovery_secret", &first)).await, refused());

    // The passphrase there, the recovery secret here.
    assert_eq!(other.sync(&owner).await, keys("different", "current"));
    assert_eq!(other.change_and_sync(&owner, "theirs").await, current());
    let third = secret(owner.change(json!({"action": "recovery"})).await);
    assert_eq!(owner.sync().await["keys"], keys("different", "current"));
    assert!(owner.clone_with(("passphrase", "theirs")).await.is_ok());
    assert!(owner.clone_with(("recovery_secret", &third)).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", NEW)).await, refused());
    assert_eq!(owner.clone_with(("recovery_secret", &second)).await, refused());
}

/// A project whose copy holds a passphrase another device set, which this device has seen.
async fn with_theirs() -> Owner {
    let owner = Owner::with_content().await;
    owner.sync().await;
    let mut other = OtherDevice::clone_of(&owner, OLD).await;
    other.change_and_sync(&owner, "theirs").await;
    assert_eq!(owner.sync().await["keys"], keys("different", "current"));
    owner
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_passphrase_change_that_was_never_saved_replaces_nothing_on_the_copy() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = with_theirs().await;
    // Stopped after the change was recorded, before the new keybag was saved: the old one is still the project's.
    let old = Keybag::load(&owner.vault.root.join(KEYBAG_FILE)).unwrap();
    let secret = |passphrase: &str| SecretString::from(passphrase.to_owned());
    let mut new = old.clone();
    new.change_passphrase(&old.unlock(Credential::Passphrase(secret(OLD))).unwrap(), secret(NEW)).unwrap();
    assert_eq!(keybag_replaced(&owner.view, Some(&old), &new).unwrap(), ["nas"]);

    assert_eq!(owner.sync().await["keys"], keys("different", "current"));
    assert!(owner.clone_with(("passphrase", "theirs")).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Err("vault_unlock_failed".into()));

    // Made again, it goes.
    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    assert_eq!(owner.sync().await["keys"], current());
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_passphrase_changed_as_a_sync_begins_is_the_one_it_sends() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = with_theirs().await;
    let begun = pause(&owner.view, Step::Asked);
    let (synced, ()) = tokio::join!(owner.sync(), async {
        begun.arrived.notified().await;
        owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
        begun.resume.notify_one();
    });
    assert_eq!(synced["keys"], current());
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Err("vault_unlock_failed".into()));
}

/// Two computers, each with a change to another slot, sync at once: the copy has both changes, and what they replaced opens nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn computers_that_sync_at_once_keep_each_others_keys() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let mut other = OtherDevice::clone_of(&owner, OLD).await;
    let recovery = other.change(|keybag, secret| keybag.replace_recovery(secret).unwrap().expose().to_owned());
    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    // The other has read the copy's keybag as this one replaces it.
    let read = pause(&other.dir, Step::Held);
    let (theirs, ours) = tokio::join!(other.sync(&owner), async {
        read.arrived.notified().await;
        let ours = owner.sync().await["keys"].clone();
        read.resume.notify_one();
        ours
    });
    assert_eq!((ours, theirs), (current(), keys("different", "current")));
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok() && owner.clone_with(("recovery_secret", &recovery)).await.is_ok());
    assert_eq!(owner.clone_with(("passphrase", OLD)).await, Err("vault_unlock_failed".into()));
}

/// Its passphrase changed twice since a third computer read it, the second time by one that never had the first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_sync_puts_no_replaced_passphrase_back() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let mut slow = OtherDevice::clone_of(&owner, OLD).await;
    let dir = owner.f.home.path().join("slow-device");
    fs::rename(&slow.dir, &dir).unwrap();
    slow.dir = dir;
    slow.change(|keybag, secret| { keybag.replace_recovery(secret).unwrap(); });
    let read = pause(&slow.dir, Step::Held);
    let (theirs, ()) = tokio::join!(slow.sync(&owner), async {
        read.arrived.notified().await;
        owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
        owner.sync().await;
        OtherDevice::clone_of(&owner, NEW).await.change_and_sync(&owner, "the third passphrase").await;
        read.resume.notify_one();
    });
    assert_eq!(theirs, keys("different", "current"));
    assert!(owner.clone_with(("passphrase", "the third passphrase")).await.is_ok());
    for replaced in [OLD, NEW] {
        assert_eq!(owner.clone_with(("passphrase", replaced)).await, Err("vault_unlock_failed".into()));
    }
}

/// The same unencrypted project on two computers, encrypted on each: the machine's copy stays that of the one whose keybag came
/// first, however their syncs meet. The other is told, and sends nothing there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_encrypted_on_two_computers_keeps_the_first_ones_copy() {
    for meet in [None, Some(Step::Held), Some(Step::Listed)] {
        let f = Fixture::new().await;
        write_media(&f.a, "png", MEDIA);
        let id = f.created.keybag.project_id();
        make_project(&f.b, id, "Film", &[("one", "theirs")]);
        let theirs = Keybag::create(id, SecretString::from(NEW.to_owned())).unwrap();
        let (our_raw, their_raw) = (f.created.keybag.to_bytes().unwrap(), theirs.keybag.to_bytes().unwrap());
        let their_keys = Arc::new(SyncKeys::derive(&theirs.secret).unwrap());
        let first = || sync_project_dir(&f.a, f.keys(), &our_raw, "nas", &f.client);
        let second = || sync_project_dir(&f.b, their_keys.clone(), &their_raw, "nas", &f.client);
        let refused = match meet {
            None => {
                first().await.unwrap();
                second().await
            }
            // The second looked before the first one's keybag was there.
            Some(Step::Held) => {
                let looked = pause(&f.b, Step::Held);
                tokio::join!(second(), async { looked.arrived.notified().await; first().await.unwrap(); looked.resume.notify_one(); }).0
            }
            // The first one's keybag is there, its content isn't yet.
            Some(step) => {
                let began = pause(&f.a, step);
                let (ours, theirs) = tokio::join!(first(), async { began.arrived.notified().await; let theirs = second().await; began.resume.notify_one(); theirs });
                ours.unwrap();
                theirs
            }
        }.unwrap_err();
        assert!(refused.code == "vault_copy_other_key" && refused.message.contains("nas"), "{}: {}", refused.code, refused.message);
        assert_eq!(second().await.unwrap_err().code, "vault_copy_other_key");
        assert_eq!(first().await.unwrap().pushed_deltas, 0);
        let copy = f.home.path().join("copy");
        f.clone_to(&copy).await;
        assert_eq!((box_prompts(&copy), scan_local_media(&copy).unwrap().len()), (box_prompts(&f.a), 1));

        // Another machine takes the second one's.
        let other = Fixture::new().await;
        assert!(sync_project_dir(&f.b, their_keys.clone(), &their_raw, "other", &other.client).await.unwrap().pushed_deltas > 0);
    }
}

/// Two computers with one key, and no copy yet, send their first keybag at once: the later one keeps the other's passphrase.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_first_keybags_at_once_make_one_copy() {
    let f = Fixture::new().await;
    make_project(&f.b, f.created.keybag.project_id(), "Film", &[("one", "theirs")]);
    let mut changed = f.created.keybag.clone();
    changed.change_passphrase(&f.created.secret, SecretString::from(NEW.to_owned())).unwrap();
    keybag_replaced(&f.b, Some(&f.created.keybag), &changed).unwrap();
    let (our_raw, their_raw) = (f.created.keybag.to_bytes().unwrap(), changed.to_bytes().unwrap());
    let looked = pause(&f.a, Step::Held);
    let (ours, theirs) = tokio::join!(sync_project_dir(&f.a, f.keys(), &our_raw, "nas", &f.client), async {
        looked.arrived.notified().await;
        let theirs = sync_project_dir(&f.b, f.keys(), &their_raw, "nas", &f.client).await.unwrap();
        looked.resume.notify_one();
        theirs
    });
    assert_eq!((json!(ours.unwrap().keys), json!(theirs.keys)), (keys("different", "current"), current()));
    let opens = async |passphrase: &str| fetch_and_unlock_keybag(&f.client, "nas", &f.keys().vault_id(), Credential::Passphrase(SecretString::from(passphrase.to_owned()))).await.map(drop).map_err(|why| why.code.clone());
    assert_eq!((opens(NEW).await, opens(PASSWORD).await), (Ok(()), Err("vault_unlock_failed".into())));
}

/// A machine that can't compare keybags is to be updated: nothing goes on there until it is. One whose answers never match ends the sync.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_machine_that_cannot_compare_keybags_is_refused() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    let tag = |tag| owner.f.peer.give_keybag_tag(tag);
    let refused = async |code: &str| {
        let (status, said) = owner.post(&format!("/v1/projects/{}/vault/sync", owner.vault.id), json!({"machine": "nas"})).await;
        assert_eq!((status, &said["error"]["code"]), (409, &json!(code)), "{said}");
        said["error"].to_string()
    };
    tag(Some(None));
    assert!(refused("vault_keybag_unsupported").await.contains("Update Cozy on nas"));
    assert_eq!(owner.f.client.list_vaults().await.unwrap().vaults[0].latest_seq, 0, "no content went there");
    tag(None);
    assert_eq!(owner.sync().await["keys"], current());

    owner.change(json!({"action": "passphrase", "passphrase": NEW})).await;
    let content = owner.content();
    tag(Some(None));
    refused("vault_keybag_unsupported").await;
    tag(Some(Some("\"another\"")));
    refused("vault_keybag_changed").await;
    assert_eq!(owner.content(), content);
    assert!(owner.clone_with(("passphrase", OLD)).await.is_ok(), "the copy's keybag is as it was");
    tag(None);
    assert_eq!(owner.sync().await["keys"], current());
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
}

/// A rotation carries the passphrase and recovery secret of the computer it's made on. It replaces only those it came after: one set
/// on another computer stays until a later one is set here.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rotation_names_the_keybag_it_replaces() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    // Set there before the rotation is sent, and while it is.
    for during in [false, true] {
        let owner = Owner::with_content().await;
        owner.sync().await;
        let mut other = OtherDevice::clone_of(&owner, OLD).await;
        if !during { assert_eq!(other.change_and_sync(&owner, "theirs").await, current()); }
        let first = Keybag::load(&owner.vault.root.join(KEYBAG_FILE)).unwrap();
        let mut rotated = new_generation(&owner.view, &first, SecretString::from(OLD.to_owned())).unwrap().0;
        let keys = Arc::new(SyncKeys::derive(&rotated.secret).unwrap());
        let sync = async |keybag: &Keybag| sync_project_dir(&owner.view, keys.clone(), &keybag.to_bytes().unwrap(), "nas", &owner.f.client).await;

        owner.f.peer.give_keybag_tag(Some(None));
        assert_eq!(sync(&rotated.keybag).await.unwrap_err().code, "vault_keybag_unsupported");
        owner.f.peer.give_keybag_tag(None);
        if during {
            let began = pause(&owner.view, Step::Listed);
            let (refused, _) = tokio::join!(sync(&rotated.keybag), async {
                began.arrived.notified().await;
                assert_eq!(other.change_and_sync(&owner, "theirs").await, current());
                began.resume.notify_one();
            });
            assert_eq!(refused.unwrap_err().code, "vault_keybag_changed");
        }
        let log = owner.content().0;
        for _ in 0..2 {
            let refused = sync(&rotated.keybag).await.unwrap_err();
            assert!(refused.code == "vault_copy_keys" && refused.message.contains("nas has a different passphrase, and Cozy can't tell"), "{refused:?}");
            assert!(refused.remedy.as_deref().is_some_and(|advice| advice.contains("cozy vault passphrase") && !advice.contains("recovery")), "{refused:?}");
        }
        assert_eq!(owner.content().0, log);
        assert!(owner.clone_with(("passphrase", "theirs")).await.is_ok());
        assert_eq!(owner.clone_with(("passphrase", OLD)).await, Err("vault_unlock_failed".into()));

        // What it advises works.
        let before = rotated.keybag.clone();
        rotated.keybag.change_passphrase(&rotated.secret, SecretString::from(NEW.to_owned())).unwrap();
        keybag_replaced(&owner.view, Some(&before), &rotated.keybag).unwrap();
        let synced = sync(&rotated.keybag).await.unwrap();
        assert_eq!((synced.generation, json!(synced.keys)), (2, current()));
        assert_eq!(owner.clone_with(("passphrase", NEW)).await, Ok(box_prompts(&owner.view)));
        assert_eq!(owner.clone_with(("passphrase", "theirs")).await, Err("vault_unlock_failed".into()));
    }
}

/// Another computer's copy, under a key of its own, isn't what a rotation here replaces.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rotated_project_leaves_the_copy_of_another_computer() {
    let f = Fixture::new().await;
    let id = f.created.keybag.project_id();
    make_project(&f.b, id, "Film", &[("one", "theirs")]);
    let password = || SecretString::from(NEW.to_owned());
    let theirs = new_generation(&f.b, &Keybag::create(id, password()).unwrap().keybag, password()).unwrap().0;
    let (our_raw, their_raw) = (f.created.keybag.to_bytes().unwrap(), theirs.keybag.to_bytes().unwrap());
    let their_keys = Arc::new(SyncKeys::derive(&theirs.secret).unwrap());
    // The first one's keybag is there, its content isn't yet.
    let began = pause(&f.a, Step::Listed);
    let (ours, theirs) = tokio::join!(sync_project_dir(&f.a, f.keys(), &our_raw, "nas", &f.client), async {
        began.arrived.notified().await;
        let theirs = sync_project_dir(&f.b, their_keys, &their_raw, "nas", &f.client).await;
        began.resume.notify_one();
        theirs
    });
    assert_eq!(theirs.unwrap_err().code, "vault_copy_other_key");
    ours.unwrap();
    let copy = f.home.path().join("copy");
    f.clone_to(&copy).await;
    assert_eq!(box_prompts(&copy), box_prompts(&f.a));
}

/// Decrypted and encrypted again, a project has new keys, its code, and its copy is still its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_encrypted_again_replaces_its_copy() {
    let f = Fixture::new().await;
    f.sync(&f.a).await;
    let password = || SecretString::from(NEW.to_owned());
    let (again, copies) = first_generation(&f.a, f.created.keybag.project_id(), "RMJ6YQHWB", 2, password()).unwrap();
    assert_eq!((copies, again.keybag.info().code), (vec!["nas".to_owned()], "RMJ6YQHWB".to_owned()));
    let keys = Arc::new(SyncKeys::derive(&again.secret).unwrap());
    let synced = sync_project_dir(&f.a, keys.clone(), &again.keybag.to_bytes().unwrap(), "nas", &f.client).await.unwrap();
    assert_eq!((synced.generation, json!(synced.keys)), (2, current()));
    assert!(fetch_and_unlock_keybag(&f.client, "nas", &keys.vault_id(), Credential::Passphrase(password())).await.is_ok());
}

/// Keys made by a newer Cozy stay on the copy, whatever they have that this one doesn't know.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rotation_leaves_the_keys_a_newer_cozy_made() {
    let _serial = VAULT_TEST_SERIAL.lock().await;
    let owner = Owner::with_content().await;
    owner.sync().await;
    let first = Keybag::load(&owner.vault.root.join(KEYBAG_FILE)).unwrap();
    let rotated = new_generation(&owner.view, &first, SecretString::from(NEW.to_owned())).unwrap().0;
    let derived = Arc::new(SyncKeys::derive(&rotated.secret).unwrap());
    let with = |field: &str, value: Value| {
        let mut held: Value = serde_json::from_slice(&first.to_bytes().unwrap()).unwrap();
        held[field] = value;
        serde_json::to_vec(&held).unwrap()
    };
    let log = owner.content().0;
    let newer = [with("format_version", json!(2)), with("added_since", json!("?")), with("envelope_suite", json!("another")), with("passphrase_envelope", json!({"kdf": "another"}))];
    let sync = async || sync_project_dir(&owner.view, derived.clone(), &rotated.keybag.to_bytes().unwrap(), "nas", &owner.f.client).await;
    let put = async |keybag: Vec<u8>| {
        let tag = owner.f.client.get_vault_keybag(&owner.vault_id()).await.unwrap().1;
        owner.f.client.put_vault_keybag(&owner.vault_id(), keybag, tag.as_ref()).await.unwrap();
    };
    for held in newer {
        put(held.clone()).await;
        let refused = sync().await.unwrap_err();
        assert!(refused.code == "vault_keybag_unknown" && refused.message.contains("newer Cozy"), "{refused:?}");
        // Nor does a sync without a rotation.
        assert_eq!(owner.sync().await["keys"], keys("different", "different"));
        assert_eq!(owner.f.client.get_vault_keybag(&owner.vault_id()).await.unwrap().0, held);
        assert_eq!(owner.content().0, log);
    }
    put(first.to_bytes().unwrap()).await;
    assert_eq!(json!(sync().await.unwrap().keys), current());
    assert!(owner.clone_with(("passphrase", NEW)).await.is_ok());
}
