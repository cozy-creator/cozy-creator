//! End-to-end client/server zero-knowledge vault sync integration tests.
//!
//! Spins up a real pinned-TLS Engine `/v1/vaults/*` peer server (`cozy_runtime::in_process::VaultPeerServer`)
//! backed by a real `VaultStore`, connects Calcifer's real `machine_client::Machine`, and drives
//! `project_vault::sync::SyncKeys` + `vault_sync` against real Cozy `project.db` + `files/` folders.
use std::{fs, path::Path as FsPath, sync::Arc};

use api::{error::Kind, machine::PeerTier};
use api::machine::capability::MlDsa65Keypair;
use cozy_runtime::in_process::VaultPeerServer;
use project_vault::{Credential, Keybag, SecretString, sync::SyncKeys};
use sha2::{Digest as _, Sha256};

use super::{
    super::{db, folder, written},
    fetch_and_unlock_keybag, materialize_cloned_view, sync_project_dir,
};
use crate::machine_client::{Auth, Machine};

fn make_project(dir: &FsPath, project_id: &str, name: &str, boxes: &[(&str, &str)]) {
    fs::create_dir_all(dir.join(folder::FILES)).unwrap();
    let db_path = dir.join(db::DB);
    let mut doc_written = written::Written::default();
    for (box_name, prompt) in boxes {
        doc_written.boxes.push(written::Boxed {
            id: String::new(),
            name: (*box_name).to_owned(),
            fields: vec![
                ("kind".to_owned(), serde_json::json!("image")),
                ("prompt".to_owned(), serde_json::json!(prompt)),
            ],
            at: None,
        });
    }
    let stored = db::Stored {
        written: Arc::new(doc_written),
        ..Default::default()
    };
    db::create(&db_path, &stored, &[], &[]).unwrap();
    let mut conn = db::open(&db_path).unwrap();
    db::set_identity(&mut conn, &db_path, project_id, name, Some("SyncCode1")).unwrap();
    db::set_key(&conn, &db_path, "SYNC", true).unwrap();
}

fn add_box(dir: &FsPath, box_name: &str, prompt: &str) {
    let db_path = dir.join(db::DB);
    let mut conn = db::open(&db_path).unwrap();
    let before = db::load(&conn, &db_path).unwrap();
    let mut after = before.clone();
    Arc::make_mut(&mut after.written)
        .boxes
        .push(written::Boxed {
            id: String::new(),
            name: box_name.to_owned(),
            fields: vec![
                ("kind".to_owned(), serde_json::json!("image")),
                ("prompt".to_owned(), serde_json::json!(prompt)),
            ],
            at: None,
        });
    db::commit(
        &mut conn,
        &db_path,
        &before,
        &mut after,
        &db::Extra::default(),
        vec![],
        || (),
        || (),
    )
    .unwrap();
}

fn write_media(dir: &FsPath, ext: &str, bytes: &[u8]) -> String {
    let sha = hex::encode(Sha256::digest(bytes));
    fs::create_dir_all(dir.join(folder::FILES)).unwrap();
    fs::write(dir.join(folder::FILES).join(format!("{sha}.{ext}")), bytes).unwrap();
    sha
}

fn box_prompts(dir: &FsPath) -> std::collections::BTreeMap<String, String> {
    let db_path = dir.join(db::DB);
    let conn = db::open(&db_path).unwrap();
    let stored = db::load(&conn, &db_path).unwrap();
    stored
        .written
        .boxes
        .iter()
        .map(|b| {
            let prompt = b
                .get("prompt")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            (b.name.clone(), prompt)
        })
        .collect()
}

fn dir_contains_bytes(root: &FsPath, needle: &[u8]) -> bool {
    let Ok(entries) = fs::read_dir(root) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if dir_contains_bytes(&path, needle) {
                return true;
            }
        } else if let Ok(data) = fs::read(&path)
            && data.windows(needle.len()).any(|window| window == needle)
        {
            return true;
        }
    }
    false
}

fn client_for(server: &VaultPeerServer, signing_key: MlDsa65Keypair) -> Machine {
    Machine::new(
        server.address(),
        server.cert_pin(),
        Auth::Key {
            key: Arc::new(signing_key),
            pin: server.cert_pin(),
            legacy_rental_worker: None,
        },
    )
    .expect("construct pinned-TLS machine client")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn push_clone_bidirectional_sync_idempotency_and_zero_knowledge() {
    let temp = tempfile::tempdir().unwrap();
    let peer_root = temp.path().join("peer-engine");
    let proj_a = temp.path().join("machine-a");
    let proj_b = temp.path().join("machine-b-clone");

    let vault_peer_key = MlDsa65Keypair::from_seed(&[0x11u8; 32]).unwrap();
    let compute_only_key = MlDsa65Keypair::from_seed(&[0x22u8; 32]).unwrap();
    let server = VaultPeerServer::start(
        &peer_root,
        "home-nas-worker",
        64 << 20,
        vec![
            (vault_peer_key.verifying_key(), PeerTier::VaultPeer),
            (compute_only_key.verifying_key(), PeerTier::Compute),
        ],
    )
    .await
    .expect("start real pinned-TLS engine vault peer");

    let peer_client = client_for(&server, vault_peer_key);
    let compute_client = client_for(&server, compute_only_key);

    let project_id = "proj-zk-e2e-001";
    let passphrase = "correct-horse-battery-staple-zk";
    let created = Keybag::create(project_id, SecretString::from(passphrase.to_owned())).unwrap();
    let keybag_bytes = created.keybag.to_bytes().unwrap();
    let keys = Arc::new(SyncKeys::derive(&created.secret).unwrap());

    // Machine A creates a project with a distinctive secret prompt canary and a multi-chunk (>128 KiB) media blob.
    let prompt_canary_a = "ZK_CANARY_PROMPT_ALPHA_928374";
    let media_canary_a = b"ZK_CANARY_MEDIA_BYTES_ALPHA_556677";
    let mut media_a = vec![0x5au8; 150_000];
    media_a[1024..1024 + media_canary_a.len()].copy_from_slice(media_canary_a);
    media_a[140_000..140_000 + media_canary_a.len()].copy_from_slice(media_canary_a);

    make_project(
        &proj_a,
        project_id,
        "Secret Film",
        &[("scene-1", prompt_canary_a)],
    );
    let sha_a = write_media(&proj_a, "png", &media_a);

    // Non-VaultPeer (Compute-only) machine is refused with 403 vault_tier_required and an actionable hint.
    let refused = sync_project_dir(
        &proj_a,
        Arc::clone(&keys),
        &keybag_bytes,
        "rental-gpu",
        &compute_client,
    )
    .await
    .expect_err("compute-only peer must be refused 403");
    assert_eq!(refused.kind, Kind::Forbidden);
    assert_eq!(refused.code, "vault_tier_required");
    assert!(
        refused.next.iter().any(|n| n.contains("--vault-sync")),
        "expected actionable --vault-sync hint, got: {:?}",
        refused.next
    );

    // 1. Initial push from Machine A to VaultPeer.
    let push1 = sync_project_dir(
        &proj_a,
        Arc::clone(&keys),
        &keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("initial push");
    assert_eq!(push1.project_id, project_id);
    assert_eq!(push1.vault_id, keys.vault_id());
    assert_eq!(push1.pushed_deltas, 1);
    assert_eq!(push1.pulled_deltas, 0);
    assert_eq!(push1.uploaded_blobs, 1);
    assert_eq!(push1.downloaded_blobs, 0);
    assert_eq!(push1.remote_latest_seq, 1);
    assert!(push1.remote_bytes > 0);

    // 2. Idempotent re-sync: 0 pushed deltas, 0 pulled deltas, 0 re-uploaded blobs!
    let push2 = sync_project_dir(
        &proj_a,
        Arc::clone(&keys),
        &keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("idempotent second sync");
    assert_eq!(push2.pushed_deltas, 0);
    assert_eq!(push2.pulled_deltas, 0);
    assert_eq!(push2.uploaded_blobs, 0);
    assert_eq!(push2.downloaded_blobs, 0);
    assert_eq!(push2.remote_latest_seq, 1);

    // 3. Clone into a fresh directory (Machine B) using only vault_id + passphrase.
    let (cloned_keybag, cloned_secret, cloned_keys) = fetch_and_unlock_keybag(
        &peer_client,
        "nas",
        &keys.vault_id(),
        Credential::Passphrase(SecretString::from(passphrase.to_owned())),
    )
    .await
    .expect("fetch & unlock remote keybag");
    assert_eq!(cloned_keybag.project_id(), project_id);
    assert_eq!(cloned_secret.generation(), 1);
    let cloned_keybag_bytes = cloned_keybag.to_bytes().unwrap();
    let cloned_keys = Arc::new(cloned_keys);

    fs::create_dir_all(&proj_b).unwrap();
    let cloned = materialize_cloned_view(
        &proj_b,
        &proj_b,
        Arc::clone(&cloned_keys),
        "nas",
        &peer_client,
        false,
    )
    .await
    .expect("clone into fresh directory");
    assert_eq!(cloned.project_id, project_id);
    assert_eq!(cloned.deltas_applied, 1);
    assert_eq!(cloned.blobs_downloaded, 1);
    assert_eq!(cloned.bytes_downloaded, media_a.len() as u64);

    // Verify exact CRDT & media byte-for-byte parity + SQLite projection integrity on clone!
    assert_eq!(box_prompts(&proj_b), box_prompts(&proj_a));
    assert_eq!(
        fs::read(proj_b.join(folder::FILES).join(format!("{sha_a}.png"))).unwrap(),
        media_a
    );
    let b_conn = db::open(&proj_b.join(db::DB)).unwrap();
    assert!(
        db::integrity(&b_conn, &proj_b.join(db::DB))
            .unwrap()
            .is_empty(),
        "cloned project.db must pass full integrity check"
    );
    drop(b_conn);

    // Re-syncing freshly cloned Machine B is also an immediate no-op!
    let b_noop = sync_project_dir(
        &proj_b,
        Arc::clone(&cloned_keys),
        &cloned_keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("post-clone noop sync");
    assert_eq!(b_noop.pushed_deltas, 0);
    assert_eq!(b_noop.pulled_deltas, 0);
    assert_eq!(b_noop.uploaded_blobs, 0);
    assert_eq!(b_noop.downloaded_blobs, 0);

    // 4. Bidirectional concurrent edits:
    //    Machine A adds scene-2 + media_a2; Machine B adds scene-3 + media_b3 offline.
    let prompt_canary_a2 = "ZK_CANARY_CONCURRENT_A_441122";
    let prompt_canary_b3 = "ZK_CANARY_CONCURRENT_B_778899";
    let media_a2 = b"ZK_CANARY_MEDIA_A2_PAYLOAD_BYTES".to_vec();
    let media_b3 = b"ZK_CANARY_MEDIA_B3_PAYLOAD_BYTES".to_vec();

    add_box(&proj_a, "scene-2", prompt_canary_a2);
    let sha_a2 = write_media(&proj_a, "png", &media_a2);

    add_box(&proj_b, "scene-3", prompt_canary_b3);
    let sha_b3 = write_media(&proj_b, "png", &media_b3);

    // Machine A pushes its concurrent edit (uploads ONLY media_a2, not media_a!).
    let sync_a = sync_project_dir(
        &proj_a,
        Arc::clone(&keys),
        &keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("A pushes concurrent edit");
    assert_eq!(sync_a.pushed_deltas, 1);
    assert_eq!(sync_a.pulled_deltas, 0);
    assert_eq!(sync_a.uploaded_blobs, 1);
    assert_eq!(sync_a.downloaded_blobs, 0);

    // Machine B syncs: pulls A's delta + media_a2, merges CRDT, and pushes B's delta + media_b3!
    let sync_b = sync_project_dir(
        &proj_b,
        Arc::clone(&cloned_keys),
        &cloned_keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("B bidirectional sync");
    assert_eq!(sync_b.pulled_deltas, 1);
    assert_eq!(sync_b.downloaded_blobs, 1);
    assert_eq!(sync_b.pushed_deltas, 1);
    assert_eq!(sync_b.uploaded_blobs, 1);

    // Machine A syncs again: pulls B's delta + media_b3, pushes NOTHING back!
    let sync_a_final = sync_project_dir(
        &proj_a,
        Arc::clone(&keys),
        &keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("A pulls B's merged delta");
    assert_eq!(sync_a_final.pulled_deltas, 1);
    assert_eq!(sync_a_final.downloaded_blobs, 1);
    assert_eq!(sync_a_final.pushed_deltas, 0);
    assert_eq!(sync_a_final.uploaded_blobs, 0);

    // Both A and B have converged to identical CRDT boxes and identical byte-for-byte media!
    let prompts_a = box_prompts(&proj_a);
    let prompts_b = box_prompts(&proj_b);
    assert_eq!(prompts_a, prompts_b);
    assert_eq!(prompts_a.len(), 3);
    assert_eq!(prompts_a["scene-1"], prompt_canary_a);
    assert_eq!(prompts_a["scene-2"], prompt_canary_a2);
    assert_eq!(prompts_a["scene-3"], prompt_canary_b3);

    for (sha, expected) in [
        (&sha_a, &media_a),
        (&sha_a2, &media_a2),
        (&sha_b3, &media_b3),
    ] {
        let name = format!("{sha}.png");
        assert_eq!(
            fs::read(proj_a.join(folder::FILES).join(&name)).unwrap(),
            *expected
        );
        assert_eq!(
            fs::read(proj_b.join(folder::FILES).join(&name)).unwrap(),
            *expected
        );
    }

    // Both databases pass full SQLite <-> Automerge integrity checks.
    for dir in [&proj_a, &proj_b] {
        let conn = db::open(&dir.join(db::DB)).unwrap();
        assert!(db::integrity(&conn, &dir.join(db::DB)).unwrap().is_empty());
    }

    // A chat's question comes over as it was sent, its numbers' types too: the model is sent it again, and reads only what differs.
    let sent = r#"{"references":[{"at":2.0,"file":"sha256:ab","key":"image_1"}],"scale":-3,"seed":18446744073709551615,"steps":4,"text":"A fox"}"#;
    {
        let db_path = proj_a.join(db::DB);
        let mut conn = db::open(&db_path).unwrap();
        let before = db::load(&conn, &db_path).unwrap();
        let mut after = before.clone();
        let turn = super::super::chat::Turn { prompt: serde_json::from_str(sent).unwrap(), ..Default::default() };
        Arc::make_mut(&mut after.lock).asset_mut("scene-2", "text").list(folder::Version { number: 1, turn: Some(turn), ..Default::default() });
        db::commit(&mut conn, &db_path, &before, &mut after, &db::Extra::default(), vec![], || (), || ()).unwrap();
    }
    sync_project_dir(&proj_a, Arc::clone(&keys), &keybag_bytes, "nas", &peer_client).await.expect("A pushes its answer");
    sync_project_dir(&proj_b, Arc::clone(&cloned_keys), &cloned_keybag_bytes, "nas", &peer_client).await.expect("B pulls it");
    let db_path = proj_b.join(db::DB);
    let held = db::load(&db::open(&db_path).unwrap(), &db_path).unwrap();
    let turn = held.lock.asset("scene-2").unwrap().versions[0].turn.clone().unwrap();
    assert_eq!(turn.prompt.to_string(), sent);

    // 5. Server-side zero-knowledge guarantee: ZERO plaintext prompts, project name, or media bytes
    //    exist anywhere inside the Engine peer's `vaults/` directory on disk!
    for canary in [
        prompt_canary_a.as_bytes(),
        prompt_canary_a2.as_bytes(),
        prompt_canary_b3.as_bytes(),
        media_canary_a.as_slice(),
        media_a2.as_slice(),
        media_b3.as_slice(),
        b"Secret Film".as_slice(),
        b"scene-1".as_slice(),
        b"scene-2".as_slice(),
        b"scene-3".as_slice(),
    ] {
        assert!(
            !dir_contains_bytes(server.vaults_dir(), canary),
            "server vault directory leaked plaintext canary: {:?}",
            String::from_utf8_lossy(canary)
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn clone_refuses_compute_tier_and_wrong_passphrase() {
    let temp = tempfile::tempdir().unwrap();
    let peer_root = temp.path().join("peer-engine");
    let proj_a = temp.path().join("machine-a");

    let vault_peer_key = MlDsa65Keypair::from_seed(&[0x33u8; 32]).unwrap();
    let compute_only_key = MlDsa65Keypair::from_seed(&[0x44u8; 32]).unwrap();
    let server = VaultPeerServer::start(
        &peer_root,
        "home-nas-worker-2",
        16 << 20,
        vec![
            (vault_peer_key.verifying_key(), PeerTier::VaultPeer),
            (compute_only_key.verifying_key(), PeerTier::Compute),
        ],
    )
    .await
    .expect("start vault peer server");

    let peer_client = client_for(&server, vault_peer_key);
    let compute_client = client_for(&server, compute_only_key);

    let project_id = "proj-zk-e2e-002";
    let created = Keybag::create(
        project_id,
        SecretString::from("right-passphrase".to_owned()),
    )
    .unwrap();
    let keybag_bytes = created.keybag.to_bytes().unwrap();
    let keys = Arc::new(SyncKeys::derive(&created.secret).unwrap());
    make_project(
        &proj_a,
        project_id,
        "Locked Film",
        &[("shot-1", "secret shot")],
    );

    sync_project_dir(
        &proj_a,
        Arc::clone(&keys),
        &keybag_bytes,
        "nas",
        &peer_client,
    )
    .await
    .expect("push initial project");

    // Compute-only peer refused 403 on clone keybag fetch.
    let err = fetch_and_unlock_keybag(
        &compute_client,
        "rental",
        &keys.vault_id(),
        Credential::Passphrase(SecretString::from("right-passphrase".to_owned())),
    )
    .await
    .expect_err("compute-only peer must refuse clone");
    assert_eq!(err.kind, Kind::Forbidden);
    assert_eq!(err.code, "vault_tier_required");

    // Wrong passphrase fails client-side authentication with Kind::Credential.
    let err = fetch_and_unlock_keybag(
        &peer_client,
        "nas",
        &keys.vault_id(),
        Credential::Passphrase(SecretString::from("wrong-passphrase".to_owned())),
    )
    .await
    .expect_err("wrong passphrase must fail unlock");
    assert_eq!(err.kind, Kind::Credential);
    assert_eq!(err.code, "vault_unlock_failed");
}

#[test]
fn scan_local_media_accepts_valid_cas_and_skips_symlinks_and_corrupt_zero_byte_files() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("proj");
    let files_dir = dir.join(folder::FILES);
    fs::create_dir_all(&files_dir).unwrap();

    // Valid regular content-addressed media file.
    let valid_bytes = b"real image bytes";
    let valid_sha = write_media(&dir, "png", valid_bytes);

    // Corrupt 0-byte file whose filename claims a non-empty SHA-256 hash.
    let corrupt_sha = "a".repeat(64);
    fs::write(files_dir.join(format!("{corrupt_sha}.png")), b"").unwrap();

    // Invalid filename (not 64 hex chars) and dotfile.
    fs::write(files_dir.join("not-a-sha.png"), b"ignored").unwrap();
    fs::write(files_dir.join(format!(".{valid_sha}.png")), b"ignored").unwrap();

    #[cfg(unix)]
    {
        let outside = temp.path().join("outside.png");
        fs::write(&outside, b"outside secret").unwrap();
        let link_sha = "b".repeat(64);
        std::os::unix::fs::symlink(&outside, files_dir.join(format!("{link_sha}.png"))).unwrap();
    }

    let found = super::scan_local_media(&dir).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found.get(&valid_sha).map(String::as_str), Some("png"));
}

/// A file that can't be looked at isn't left out in silence: the backup would lack it and be called done.
#[cfg(unix)]
#[test]
fn a_file_that_cannot_be_looked_at_stops_the_scan() {
    use std::os::unix::fs::PermissionsExt as _;
    let temp = tempfile::tempdir().unwrap();
    assert!(super::scan_local_media(temp.path()).unwrap().is_empty(), "a project may have no files yet");
    let files = temp.path().join(folder::FILES);
    fs::create_dir(&files).unwrap();
    let sha = write_media(temp.path(), "png", b"bytes");
    // Its files can be listed, and none of them looked at.
    fs::set_permissions(&files, fs::Permissions::from_mode(0o600)).unwrap();
    let scanned = super::scan_local_media(temp.path());
    fs::set_permissions(&files, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(scanned.unwrap_err().code, "vault_sync_io");
    assert!(super::scan_local_media(temp.path()).unwrap().contains_key(&sha));
}

#[path = "vault_sync_regressions.rs"]
mod regressions;
pub(super) use regressions::{Step, checkpoint};
