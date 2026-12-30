//! Actual native database/receipt recovery. Driver, media and inference roundtrips
//! are qualified separately by the installed cross-platform CLI fixture.
use super::*;

#[test]
fn rejected_vault_credentials_have_a_specific_error() {
    let rejected = key(project_vault::Error::Unlock);
    assert_eq!(rejected.kind, Kind::Credential);
    assert_eq!(rejected.code, "vault_unlock_failed");
}
use super::super::{db, written};
use base64::{Engine as _, engine::general_purpose::STANDARD};

const FIXTURE: &str = "project::vault::decrypt_tests::native_plain_recovery_fixture";
const RESTART: &str = "project::vault::decrypt_tests::native_plain_journal_restart_fixture";

#[test]
fn vault_inventory_matches_copied_file_and_byte_totals() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    let target = temp.path().join("target");
    fs::create_dir_all(source.join("files")).unwrap();
    fs::create_dir(&target).unwrap();
    fs::write(source.join("files/first"), b"retained").unwrap();
    fs::write(source.join("files/second"), b"media").unwrap();
    fs::write(source.join("empty"), []).unwrap();
    #[cfg(unix)]
    fs::set_permissions(source.join("files"), std::os::unix::fs::PermissionsExt::from_mode(0o500)).unwrap();
    fs::write(source.join("project.db-wal"), [1u8; 100]).unwrap();
    fs::write(source.join("project.db-shm"), [2u8; 100]).unwrap();
    let mut progress = Progress::quiet();
    progress.begin_inventory();
    walk_tree(&source, None, FsPath::new(""), false, false, &mut progress).unwrap();
    assert_eq!(progress.counts(), (0, 3, 0, 13));
    walk_tree(&source, Some(&target), FsPath::new(""), false, false, &mut progress).unwrap();
    assert_eq!(progress.counts(), (3, 3, 13, 13));
    assert_eq!(fs::metadata(target.join("files")).unwrap().permissions(), fs::metadata(source.join("files")).unwrap().permissions());
    assert!(!target.join("project.db-wal").exists());
    assert!(!target.join("project.db-shm").exists());
    // What the copy must hold is what was read of the original, not what the disk made of it since.
    save_snapshot(&target, &progress.read).unwrap();
    assert!(snapshot_holds(&target, true).unwrap());
    fs::write(target.join("files/first"), b"lost for").unwrap();
    save_snapshot(&target, &progress.read).unwrap();
    assert!(!snapshot_holds(&target, true).unwrap());
    #[cfg(unix)]
    open_up(temp.path()).unwrap();
}

#[cfg(unix)]
#[test]
fn legacy_missing_media_is_skipped_but_live_external_link_is_refused() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    let target = temp.path().join("target");
    fs::create_dir_all(source.join("files")).unwrap();
    fs::create_dir(&target).unwrap();
    fs::write(source.join("files/retained.jpg"), b"retained original bytes").unwrap();
    symlink(temp.path().join("missing.jpg"), source.join("files/missing.jpg")).unwrap();
    let mut progress = Progress::quiet();
    walk_tree(&source, None, FsPath::new(""), false, false, &mut progress).unwrap();
    walk_tree(&source, Some(&target), FsPath::new(""), false, false, &mut progress).unwrap();
    assert_eq!(progress.skipped(), vec![PathBuf::from("files/missing.jpg")]);
    assert_eq!(fs::read(target.join("files/retained.jpg")).unwrap(), b"retained original bytes");
    assert!(fs::symlink_metadata(target.join("files/missing.jpg")).is_err());
    assert!(fs::symlink_metadata(source.join("files/missing.jpg")).unwrap().file_type().is_symlink());

    let outside = temp.path().join("outside.jpg");
    fs::write(&outside, b"outside the project").unwrap();
    symlink(outside, source.join("files/external.jpg")).unwrap();
    let error = walk_tree(&source, None, FsPath::new(""), false, false, &mut Progress::quiet()).unwrap_err();
    assert_eq!(error.code, "vault_symlink");
    assert!(error.message.contains("files/external.jpg"));

    let absent_directory = temp.path().join("absent-directory");
    let invalid_root = temp.path().join("invalid-root");
    fs::create_dir(&invalid_root).unwrap();
    symlink(absent_directory, invalid_root.join("files")).unwrap();
    assert_eq!(walk_tree(&invalid_root, None, FsPath::new(""), false, false, &mut Progress::quiet()).unwrap_err().code, "vault_symlink");
}

#[test]
fn decrypt_recovery_and_plain_retention() {
    let owned = tempfile::tempdir().unwrap();
    let home_dir = owned.path().join("home");
    std::fs::create_dir_all(&home_dir).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", FIXTURE, "--nocapture"])
        .env("COZY_DECRYPT_FIXTURE", owned.path())
        .env("HOME", &home_dir)
        .env("USERPROFILE", &home_dir)
        .env("LOCALAPPDATA", &home_dir)
        .output().unwrap();
    print!("{}", String::from_utf8_lossy(&output.stdout));
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "native decrypt fixture: {}", output.status);
    owned.close().expect("native decrypt fixture cleanup");
}

fn list_what_it_holds(copy: &FsPath) {
    let mut files = vec![];
    snapshot_files(copy, copy, &mut files).unwrap();
    save_snapshot(copy, &files).unwrap();
}

fn native_project(path: &FsPath, id: &str) {
    fs::create_dir_all(path).unwrap();
    let at = path.join(db::DB);
    db::create(&at, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    let mut conn = db::open(&at).unwrap();
    db::set_identity(&mut conn, &at, id, "Retained project", Some("Proof123")).unwrap();
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;").unwrap();
}

#[test]
fn encrypted_cleanup_preserves_good_sources_and_recorded_policy() {
    // Real keybags, native SQLite and durable directory receipts. Installed CLI
    // tests separately exercise the actual mount/copy/verify provider path.
    let temp = tempfile::tempdir().unwrap();
    let id = format!("source-policy-{}", fresh());
    let created = Keybag::create(&id, SecretString::from("synthetic source policy".to_owned())).unwrap();
    for (name, remove_source) in [("legacy-keep", false), ("default-remove", true)] {
        let root = temp.path().join(name);
        fs::create_dir(&root).unwrap();
        created.keybag.save(&root.join(KEYBAG_FILE)).unwrap();
        fs::create_dir(root.join(BACKING)).unwrap();
        let saved = temp.path().join(format!(".cozy-project-source-{name}"));
        native_project(&saved, &id);
        fs::write(saved.join("retained.txt"), b"sole good original").unwrap();
        let record = Conversion { root: root.clone(), staged: temp.path().join(format!(".cozy-vault-stage-{name}")),
            saved: saved.clone(), key_id: created.keybag.info().key_id, remove_source, source_id: Some(directory_id(&saved).unwrap()), root_id: None, staged_id: None, ready: false, internal: false, source_key: None, backing_id: None, verified: false, plain: None, source_files: vec![], target_files: vec![], copied: false, switched: None, settled: None, forms: false };
        let mut wrong = record.clone();
        wrong.key_id.push_str("-mismatch");
        save_conversion(&wrong).unwrap();
        assert!(finish_conversion(&root).is_err());
        assert!(recover_conversion(&root).is_err());
        assert_eq!(fs::read(saved.join("retained.txt")).unwrap(), b"sole good original");
        save_conversion(&record).unwrap();
        // Restart sees a replacement, but may not delete the original before an
        // authorized reopen finishes its private journal/verification sequence.
        recover_conversion(&root).unwrap();
        assert!(Keybag::load(&root.join(KEYBAG_FILE)).unwrap()
            .unlock(Credential::Passphrase(SecretString::from("incorrect synthetic passphrase".to_owned()))).is_err());
        assert!(saved.join("retained.txt").is_file() && receipt_path(&root).is_file());
        if remove_source {
            finish_conversion(&root).unwrap();
            assert!(!saved.exists());
            assert!(!receipt_path(&root).exists());
        } else {
            // A legacy conversion that kept a separate plaintext copy refuses to drop
            // its receipt until that copy is resolved/removed (afdeb3a5bc).
            assert_eq!(finish_conversion(&root).unwrap_err().code, "vault_cleanup_pending");
            assert!(saved.join("retained.txt").is_file() && receipt_path(&root).is_file());
            fs::remove_dir_all(&saved).unwrap();
            finish_conversion(&root).unwrap();
            assert!(!receipt_path(&root).exists());
        }
    }
    // A cancelled copy before the first rename removes only its owned stage,
    // even when its already-recorded policy requests eventual source removal.
    let root = temp.path().join("cancelled-copy");
    native_project(&root, &id);
    let before = hash(&root.join(db::DB)).unwrap();
    let staged = temp.path().join(".cozy-vault-stage-cancelled");
    fs::create_dir(&staged).unwrap();
    created.keybag.save(&staged.join(KEYBAG_FILE)).unwrap();
    fs::create_dir(staged.join(BACKING)).unwrap();
    save_conversion(&Conversion { root: root.clone(), staged: staged.clone(), saved: temp.path().join(".cozy-project-source-cancelled"),
        key_id: created.keybag.info().key_id, remove_source: true, source_id: None, root_id: None, staged_id: Some(directory_id(&staged).unwrap()), ready: false, internal: false, source_key: None, backing_id: None, verified: false, plain: None, source_files: vec![], target_files: vec![], copied: false, switched: None, settled: None, forms: false }).unwrap();
    recover_conversion(&root).unwrap();
    assert_eq!(hash(&root.join(db::DB)).unwrap(), before);
    assert!(!staged.exists() && !receipt_path(&root).exists());
}

fn staged(root: &FsPath, name: &str, bag: &Keybag) -> Conversion {
    let directory = root.join(name);
    fs::create_dir(&directory).unwrap();
    bag.save(&directory.join(KEYBAG_FILE)).unwrap();
    // No provider is mocked or invoked: this is the durable layout after the
    // original encrypted provider has closed, identified by its real keybag.
    fs::create_dir(directory.join(BACKING)).unwrap();
    fs::write(directory.join(BACKING).join("sealed"), name).unwrap();
    let suffix = fresh();
    let stage = directory.join(format!(".cozy-vault-stage-{suffix}"));
    let saved = directory.join(format!(".cozy-project-source-{suffix}"));
    fs::create_dir(&saved).unwrap();
    native_project(&stage, &bag.info().project_id);
    fs::write(stage.join("retained.txt"), b"unchanged retained bytes").unwrap();
    list_what_it_holds(&stage);
    Conversion {
        root: directory.clone(),
        staged: stage.clone(),
        saved: saved.clone(),
        key_id: bag.info().key_id,
        remove_source: true,
        source_id: Some(directory_id(&saved).unwrap()),
        root_id: Some(directory_id(&directory).unwrap()),
        staged_id: Some(directory_id(&stage).unwrap()),
        ready: false,
        internal: true,
        source_key: None,
        backing_id: None,
        verified: false,
        plain: Some(PlainConversion {
            project_id: bag.info().project_id,
            generation: bag.info().generation,
            ready: false,
            source_id: directory_id(&directory).unwrap(),
            staged_id: directory_id(&stage).unwrap(),
            cleanup_started: false,
        }),
        source_files: encrypted_files(&directory).unwrap(),
        target_files: vec![],
        copied: false,
        switched: None,
        settled: None, forms: false,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_plain_recovery_fixture() {
    let Some(root) = std::env::var_os("COZY_DECRYPT_FIXTURE").map(PathBuf::from) else { return };
    let id = format!("decrypt-{}", fresh());
    let created = Keybag::create_generation(&id, 2, SecretString::from("native fixture passphrase".to_owned())).unwrap();

    // A killed copy (including a partial plaintext file) leaves the encrypted
    // original authoritative. Only the recorded stage is removed on restart.
    let copying = staged(&root, "copying", &created.keybag);
    fs::write(copying.staged.join("partial"), b"partial copy").unwrap();
    save_conversion(&copying).unwrap();
    assert!(finish_conversion(&copying.root).is_err());
    assert!(receipt_path(&copying.root).is_file() && copying.staged.join("partial").is_file());
    recover_conversion(&copying.root).unwrap();
    assert!(copying.root.join(KEYBAG_FILE).is_file());
    assert!(!copying.staged.exists() && !receipt_path(&copying.root).exists());

    // Replacing an owned stage or redirecting its receipt must never delete
    // either that replacement or another directory.
    let mut changed = staged(&root, "replaced", &created.keybag);
    let actual = changed.staged_id;
    changed.staged_id.as_mut().unwrap()[1] ^= 1;
    save_conversion(&changed).unwrap();
    assert!(recover_conversion(&changed.root).is_err());
    assert!(changed.root.join(KEYBAG_FILE).is_file() && changed.staged.join("retained.txt").is_file());
    changed.staged_id = actual;
    let true_stage = changed.staged.clone();
    let elsewhere = root.join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    changed.staged = elsewhere.join(true_stage.file_name().unwrap());
    fs::create_dir(&changed.staged).unwrap();
    fs::write(changed.staged.join("unrelated"), b"preserve me").unwrap();
    save_conversion(&changed).unwrap();
    assert!(recover_conversion(&changed.root).is_err());
    assert_eq!(fs::read(changed.staged.join("unrelated")).unwrap(), b"preserve me");
    changed.staged = true_stage;
    save_conversion(&changed).unwrap();
    recover_conversion(&changed.root).unwrap();

    // Crash after moving the encrypted backing aside, before moving the staged plaintext in.
    // The native database, immutable bytes and generation survive recovery.
    let mut ready = staged(&root, "current", &created.keybag);
    let readonly = ready.staged.join("readonly.txt");
    fs::write(&readonly, b"retained readonly bytes").unwrap();
    let mut permissions = fs::metadata(&readonly).unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&readonly, permissions).unwrap();
    let object = fresh();
    fs::create_dir(ready.staged.join(JOURNAL_DIR)).unwrap();
    fs::write(ready.staged.join(JOURNAL_DIR).join(&object), serde_json::to_vec(&PrivateRecord {
        project_id: id.clone(), context: "retained-history".into(), data: STANDARD.encode(b"old journal bytes"),
    }).unwrap()).unwrap();
    fs::create_dir_all(ready.staged.join(".vault-machine/objects")).unwrap();
    fs::write(ready.staged.join(".vault-machine/objects/source"), b"original immutable source").unwrap();
    fs::create_dir_all(ready.staged.join(".vault-machine/generations")).unwrap();
    fs::write(ready.staged.join(".vault-machine/generations/rebuildable"), b"old physical environment").unwrap();
    list_what_it_holds(&ready.staged);
    sync_tree(&ready.staged).unwrap();
    ready.plain.as_mut().unwrap().ready = true;
    save_conversion(&ready).unwrap();
    fs::rename(ready.root.join(BACKING), ready.saved.join(BACKING)).unwrap();
    fs::rename(ready.root.join(KEYBAG_FILE), ready.saved.join(KEYBAG_FILE)).unwrap();
    assert!(keeps_index(&ready.root), "the durable receipt must retain a project mid-transition");
    recover_conversion(&ready.root).unwrap();
    assert!(!ready.saved.exists() && !ready.staged.exists() && !receipt_path(&ready.root).exists());
    assert_eq!(plain_project_id(&ready.root).as_deref(), Some(id.as_str()));
    assert_eq!(fs::read(ready.root.join("readonly.txt")).unwrap(), b"retained readonly bytes");
    assert!(fs::metadata(ready.root.join("readonly.txt")).unwrap().permissions().readonly());
    assert_eq!(fs::read(ready.root.join("retained.txt")).unwrap(), b"unchanged retained bytes");
    let noted = crate::private_io::retained_scope(&ready.root, &id).unwrap().unwrap().storage;
    assert_eq!((noted.generation, noted.ordinary), (2, true));

    // A future re-encryption copies retained closure but rebuilds environments
    // whose absolute physical mount paths are no longer valid.
    let next = root.join("next-copy"); fs::create_dir(&next).unwrap();
    copy_tree(&ready.root, &next).unwrap();
    assert_eq!(fs::read(next.join(".vault-machine/objects/source")).unwrap(), b"original immutable source");
    assert!(!next.join(".vault-machine/generations").exists());
    assert!(!next.join(api::machine::LOCAL_PRIVATE_MARKER).exists());

    // Crash after moving staged files in, with the source still retained, is also
    // recoverable; tampering with its FileId refuses cleanup first.
    let mut installed = staged(&root, "installed", &created.keybag);
    installed.plain.as_mut().unwrap().ready = true;
    save_conversion(&installed).unwrap();
    fs::rename(installed.root.join(BACKING), installed.saved.join(BACKING)).unwrap();
    fs::rename(installed.root.join(KEYBAG_FILE), installed.saved.join(KEYBAG_FILE)).unwrap();
    move_children(&installed.staged, &installed.root, &[]).unwrap();
    installed.source_id.as_mut().unwrap()[1] ^= 1;
    save_conversion(&installed).unwrap();
    assert!(recover_conversion(&installed.root).is_err());
    assert!(installed.saved.join(KEYBAG_FILE).is_file() && installed.root.join("retained.txt").is_file());
    installed.source_id.as_mut().unwrap()[1] ^= 1;
    save_conversion(&installed).unwrap(); recover_conversion(&installed.root).unwrap();

    // Deletion may have removed the old keybag before a crash. Its durable
    // cleanup authorization and original directory ID make this retry safe.
    let mut cleanup = staged(&root, "partial-cleanup", &created.keybag);
    cleanup.plain.as_mut().unwrap().ready = true;
    save_conversion(&cleanup).unwrap();
    fs::rename(cleanup.root.join(BACKING), cleanup.saved.join(BACKING)).unwrap();
    fs::rename(cleanup.root.join(KEYBAG_FILE), cleanup.saved.join(KEYBAG_FILE)).unwrap();
    move_children(&cleanup.staged, &cleanup.root, &[]).unwrap();
    cleanup.plain.as_mut().unwrap().cleanup_started = true;
    save_conversion(&cleanup).unwrap();
    fs::remove_file(cleanup.saved.join(KEYBAG_FILE)).unwrap();
    assert!(cleanup.saved.join(BACKING).exists());
    recover_pending_plain(&cleanup.root).unwrap();
    assert!(cleanup.root.join("retained.txt").is_file() && !cleanup.saved.exists());
    assert!(!receipt_path(&cleanup.root).exists());
    assert!(recover_pending_plain(&cleanup.root).is_err(), "a missing receipt must not mask an earlier durability error");

    // An overlapping public recovery skips an owned operation instead of
    // capturing its old receipt. A second intent at the SAME path survives.
    let serial = staged(&root, "serialized", &created.keybag); save_conversion(&serial).unwrap();
    let operation_guard = operating(&serial.root);
    let writer = try_transition(&serial.root).unwrap();
    let before = fs::read(receipt_path(&serial.root)).unwrap();
    let contender = std::thread::spawn({ let path = serial.root.clone(); move || recover_conversion(&path) });
    contender.join().unwrap().unwrap();
    assert_eq!(fs::read(receipt_path(&serial.root)).unwrap(), before);
    assert!(serial.staged.join("retained.txt").exists());
    recover_under_guards(&serial.root, false).unwrap();
    assert!(!receipt_path(&serial.root).exists());
    let mut next_intent = serial.clone(); let suffix = fresh();
    next_intent.staged = serial.root.join(format!(".cozy-vault-stage-{suffix}"));
    next_intent.saved = serial.root.join(format!(".cozy-project-source-{suffix}"));
    fs::create_dir(&next_intent.staged).unwrap();
    fs::create_dir(&next_intent.saved).unwrap();
    next_intent.staged_id = Some(directory_id(&next_intent.staged).unwrap());
    next_intent.source_id = Some(directory_id(&next_intent.saved).unwrap());
    next_intent.plain.as_mut().unwrap().staged_id = directory_id(&next_intent.staged).unwrap();
    save_conversion(&next_intent).unwrap();
    let next_bytes = fs::read(receipt_path(&serial.root)).unwrap();
    drop(operation_guard);
    let contender = std::thread::spawn({ let path = serial.root.clone(); move || recover_conversion(&path) });
    contender.join().unwrap().unwrap();
    assert_eq!(fs::read(receipt_path(&serial.root)).unwrap(), next_bytes);
    drop(writer);
    recover_conversion(&serial.root).unwrap();
    assert!(!next_intent.staged.exists() && serial.root.join(KEYBAG_FILE).exists());

    // A read lease prevents recovery writes. Pending plaintext never becomes
    // an ordinary fallback, including when the receipt path is a directory.
    let mut read_held = staged(&root, "read-held", &created.keybag);
    read_held.plain.as_mut().unwrap().ready = true; save_conversion(&read_held).unwrap();
    fs::rename(read_held.root.join(BACKING), read_held.saved.join(BACKING)).unwrap();
    fs::rename(read_held.root.join(KEYBAG_FILE), read_held.saved.join(KEYBAG_FILE)).unwrap();
    move_children(&read_held.staged, &read_held.root, &[]).unwrap();
    let reader = read_gate(&read_held.root).await.unwrap();
    recover_conversion(&read_held.root).unwrap();
    assert!(receipt_path(&read_held.root).is_file());
    assert!(view(&read_held.root).is_err());
    let bytes = fs::read(receipt_path(&read_held.root)).unwrap();
    fs::remove_file(receipt_path(&read_held.root)).unwrap();
    fs::create_dir(receipt_path(&read_held.root)).unwrap();
    assert!(view(&read_held.root).is_err());
    fs::remove_dir(receipt_path(&read_held.root)).unwrap();
    fs::write(receipt_path(&read_held.root), bytes).unwrap();
    drop(reader);
    recover_conversion(&read_held.root).unwrap();
    assert_eq!(view(&read_held.root).unwrap(), read_held.root);

    // An installed encrypted transaction still awaits unlock's journal/source
    // cleanup. A new storage action cannot overwrite that durable intent.
    let mut unfinished = staged(&root, "unfinished-encrypted", &created.keybag);
    unfinished.plain = None;
    unfinished.ready = true;
    unfinished.backing_id = Some(directory_id(&unfinished.root.join(BACKING)).unwrap());
    save_conversion(&unfinished).unwrap();
    let operation_guard = operating(&unfinished.root);
    let custody = try_transition(&unfinished.root).unwrap();
    recover_under_guards(&unfinished.root, false).unwrap();
    let before = fs::read(receipt_path(&unfinished.root)).unwrap();
    for action in ["encrypt", "rotate", "decrypt"] {
        assert_eq!(require_transition_ready(&unfinished.root, action).unwrap_err().code, "vault_cleanup_pending");
        assert_eq!(fs::read(receipt_path(&unfinished.root)).unwrap(), before);
    }
    for action in ["lock", "activity", "passphrase", "recovery"] { require_transition_ready(&unfinished.root, action).unwrap(); }
    drop(custody); drop(operation_guard);

    // Rebinding an older pre-move pointer is reconstructed from the real index
    // and native ID in a FRESH process, not by keeping this test's static map.
    let mut pointer = PAYLOAD_PREFIX.to_vec();
    pointer.extend(serde_json::to_vec(&ProtectedPayload { project_id: id.clone(), root: root.join("before-move"), context: "retained-history".into(), object }).unwrap());
    fs::write(root.join("pointer"), &pointer).unwrap();
    fs::write(root.join("current-root"), ready.root.to_string_lossy().as_bytes()).unwrap();
    let controller = root.join("controller");
    let store = crate::store::Store::open(&controller.join("state.db")).unwrap();
    store.project_opened(&id, "Retained", &ready.root, None, None).unwrap();
    store.project_opened("missing", "Missing", &root.join("missing"), None, None).unwrap();
    drop(store);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", RESTART, "--nocapture"]).env("COZY_DECRYPT_FIXTURE", &root).output().unwrap();
    print!("{}", String::from_utf8_lossy(&output.stdout));
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "plaintext restart fixture");

    // A normal copied document receives its own ID. Its inherited old marker
    // cannot grant the original namespace, but its ordinary identity stays usable.
    let copy = root.join("foreign-copy"); fs::create_dir(&copy).unwrap();
    copy_tree_at(&ready.root, &copy, FsPath::new(""), false, false).unwrap();
    {
        let at = copy.join(db::DB); let mut conn = db::open(&at).unwrap();
        db::set_identity(&mut conn, &at, "new-copy-id", "Copy", Some("Copy1234")).unwrap();
        conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;").unwrap();
    }
    KEY_ROOTS.lock().unwrap().insert(id.clone(), copy.clone());
    register_plain_root(&copy, "new-copy-id").unwrap();
    assert_ne!(KEY_ROOTS.lock().unwrap().get(&id), Some(&copy));
    assert!(crate::private_io::retained_scope(&copy, "new-copy-id").unwrap().is_none());
    assert!(crate::private_io::retained_view(&copy, &id).is_err());
    assert_eq!(plain_project_id(&copy).as_deref(), Some("new-copy-id"));
    let copied_db = hash(&copy.join(db::DB)).unwrap();
    assert_eq!(plain_generation_for_encrypt(&copy, "new-copy-id").unwrap(), 1);
    assert_eq!(hash(&copy.join(db::DB)).unwrap(), copied_db);
    assert!(!copy.join(KEYBAG_FILE).exists());
    let fresh_stage = root.join("fresh-copy-stage"); fs::create_dir(&fresh_stage).unwrap();
    copy_tree(&copy, &fresh_stage).unwrap();
    assert_eq!(plain_project_id(&fresh_stage).as_deref(), Some("new-copy-id"));
    assert_eq!(fs::read(fresh_stage.join(".vault-machine/objects/source")).unwrap(), b"original immutable source");
    assert_eq!(fs::read_dir(fresh_stage.join(JOURNAL_DIR)).unwrap().count(), 1);
    assert!(!fresh_stage.join(api::machine::LOCAL_PRIVATE_MARKER).exists());
    assert!(!fresh_stage.join(".vault-machine/generations").exists());
    let fresh_scope = crate::private_io::descriptor_for_mounted(&fresh_stage, "new-copy-id", 1).unwrap();
    assert_eq!(fresh_scope.storage.project_id, "new-copy-id");
    assert_eq!(fresh_scope.storage.generation, 1);
    assert_ne!(KEY_ROOTS.lock().unwrap().get(&id), Some(&fresh_stage));
    let marker_path = copy.join(api::machine::LOCAL_PRIVATE_MARKER);
    let marker_bytes = fs::read(&marker_path).unwrap(); fs::write(&marker_path, b"{}").unwrap();
    assert!(plain_generation_for_encrypt(&copy, "new-copy-id").is_err());
    assert_eq!(fs::read(&marker_path).unwrap(), b"{}");
    assert_eq!(hash(&copy.join(db::DB)).unwrap(), copied_db);
    fs::write(&marker_path, marker_bytes).unwrap();

    // The original list predicate is demonstrably false between the renames.
    // The real indexed/named functions must retain the ID throughout that gap,
    // and the actual GET handler must remain Pending while the writer owns the gate.
    let home = platform::paths::Home::under(&root.join("api-home")); home.open().unwrap();
    fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config { hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
    let machines = crate::machines::Machines::start(calcifer.clone(), home, &root, &config);
    let api = crate::api::Api::new(calcifer, machines, "native-decrypt-fixture");
    api.calcifer.store().project_opened(&id, "Gap", &copying.root, None, None).unwrap();
    // Hold the transition gate from another thread/holder (matching a real concurrent
    // storage transition vs GET /vault; same-task reads are refused as gate_self_wait).
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let writer_thread = std::thread::spawn({
        let root = copying.root.clone();
        move || {
            let _writer = try_transition(&root).unwrap();
            held_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        }
    });
    held_rx.recv().unwrap();
    let converting = Converting::begin(&copying.root).unwrap();
    let gap = root.join("gap-encrypted-source"); fs::rename(&copying.root, &gap).unwrap();
    assert!(!super::super::Folder::is_project(&copying.root) && !encrypted(&copying.root));
    assert!(super::super::indexed(&api).unwrap().iter().any(|project| project.id == id));
    assert_eq!(super::super::named(&api, &id).unwrap(), copying.root);
    let mut reading = Box::pin(read(State(api.clone()), Path(id.clone())));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(std::future::Future::poll(reading.as_mut(), &mut context).is_pending(), "GET answered a transient plaintext status during the rename gap");
    fs::rename(&gap, &copying.root).unwrap();
    drop(converting);
    release_tx.send(()).unwrap();
    writer_thread.join().unwrap();
    let response = reading.await.unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    let observed: VaultStatus = serde_json::from_slice(&bytes).unwrap();
    assert!(observed.encrypted && observed.state == "locked");
    api.down().await.unwrap();

    #[cfg(windows)]
    for directory in [&ready.root, &next, &copy, &fresh_stage] {
        let path = directory.join("readonly.txt");
        let mut permissions = fs::metadata(&path).unwrap().permissions(); permissions.set_readonly(false);
        fs::set_permissions(path, permissions).unwrap();
    }
    println!("{}", serde_json::json!({"copying_rollback":true,"ready_rename_recovery":true,"installed_recovery":true,
        "changed_file_ids_refused":true,"escaped_path_preserved":true,"readonly_bytes_and_permissions":true,
        "retained_source_preserved_caches_rebuilt":true,"foreign_copy_marker_denied":true,
        "foreign_copy_fresh_staging_preserves_retained_bytes":true,"malformed_marker_refused_without_mutation":true,
        "partial_cipher_cleanup_retry":true,"encryption_finisher_preserves_plain_intent":true,
        "contended_recovery_skips_without_old_snapshot":true,"replacement_receipt_survives_contention":true,
        "own_read_pending_plain_refused":true,"non_file_receipt_fails_closed":true,"unfinished_encrypted_intent_preserved":true,
        "original_gap_predicate_false":true,"index_and_named_survive_rename_gap":true,"status_waits_for_transition":true}));
}

#[test]
fn native_plain_journal_restart_fixture() {
    let Some(root) = std::env::var_os("COZY_DECRYPT_FIXTURE").map(PathBuf::from) else { return };
    let pointer = fs::read(root.join("pointer")).unwrap();
    assert!(open_payload("retained-history", &pointer).unwrap().is_none());
    let controller = root.join("controller");
    let calcifer = crate::Calcifer::open(&controller).unwrap();
    assert_eq!(open_payload("retained-history", &pointer).unwrap().unwrap(), b"old journal bytes");
    assert!(open_payload("other-context", &pointer).is_err());
    let current = PathBuf::from(fs::read_to_string(root.join("current-root")).unwrap());
    assert_eq!(payload_root(&pointer).unwrap(), Some(current));
    drop(calcifer);
    println!("{}", serde_json::json!({"fresh_process_index_rehydrates_moved_plain_journal":true,"journal_context_preserved":true,"stale_index_skipped":true}));
}

thread_local! {
    /// How many more steps of a storage change this thread takes before one stops. None: no end.
    static STEPS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// What happens before a step, after how many others.
    static BEFORE: std::cell::RefCell<Option<(usize, Box<dyn FnOnce()>)>> = const { std::cell::RefCell::new(None) };
    /// What happens before each.
    pub(super) static EACH: std::cell::RefCell<Option<Box<dyn FnMut()>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn step() -> Result<(), Error> {
    let now = BEFORE.with_borrow_mut(|before| {
        if let Some((left @ 1.., _)) = before { *left -= 1; return None; }
        before.take()
    });
    if let Some((_, happens)) = now { happens(); }
    EACH.with_borrow_mut(|each| if let Some(each) = each { each() });
    match STEPS.get() {
        Some(0) => Err(error("interrupted", "the test stopped here")),
        left => { STEPS.set(left.map(|left| left - 1)); Ok(()) }
    }
}

/// Runs `change` until its `after`th step; whether it got to its end first.
fn stopped(after: usize, change: impl FnOnce() -> Result<(), Error>) -> bool {
    STEPS.set(Some(after));
    let outcome = change();
    STEPS.set(None);
    match outcome {
        Ok(()) => false,
        Err(why) => { assert_eq!(why.code, "interrupted", "{}", why.message); true }
    }
}

/// Ends `change` before its `after`th step as a killed Calcifer does, with nothing of it going on; whether it got to its end first.
fn killed(after: usize, change: impl FnOnce()) -> bool {
    BEFORE.set(Some((after, Box::new(|| std::panic::resume_unwind(Box::new("killed"))))));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(change));
    BEFORE.set(None);
    match outcome {
        Err(why) if !why.is::<&str>() => std::panic::resume_unwind(why),
        outcome => outcome.is_err(),
    }
}

const CLIP: &[u8] = b"a clip only this project has";

/// A project's first keys and the ones that replace them, made once: a passphrase is slow to wrap with on purpose.
static KEYS: LazyLock<[project_vault::CreatedKeybag; 2]> = LazyLock::new(|| {
    let passphrase = || SecretString::from("switch passphrase".to_owned());
    let first = Keybag::create(&format!("switch-{}", fresh()), passphrase()).unwrap();
    let second = first.keybag.new_generation(passphrase()).unwrap();
    [first, second]
});

fn listing(folder: &FsPath) -> Files {
    let mut files = vec![];
    snapshot_files(folder, folder, &mut files).unwrap();
    files.sort();
    files
}

/// A project whose replacement is copied and verified, just before it is switched in: encrypted, or under new keys.
struct Replacing {
    _home: tempfile::TempDir,
    api: Arc<Api>,
    id: String,
    root: PathBuf,
    /// What the replacement reads as once mounted.
    view: PathBuf,
    record: Conversion,
    created: &'static project_vault::CreatedKeybag,
    rekeyed: bool,
}

impl Drop for Replacing {
    fn drop(&mut self) {
        self.close();
        locking_tests::remove_outsides(&self.api.machines.hubs.home().vault_views().unwrap());
        LOCKING.lock().unwrap().remove(&self.root);
    }
}

impl Replacing {
    fn new(rekeyed: bool) -> Self { Self::at("film", rekeyed) }

    fn at(folder: &str, rekeyed: bool) -> Self {
        let home = tempfile::tempdir().unwrap();
        let api = locking_tests::make_api(home.path());
        let base = platform::durable::canonical(home.path()).unwrap();
        let (root, view) = (base.join(folder), base.join("view"));
        let [first, second] = &*KEYS;
        let created = if rekeyed { second } else { first };
        let id = first.keybag.info().project_id;
        if rekeyed {
            fs::create_dir_all(root.join(BACKING)).unwrap();
            fs::write(root.join(BACKING).join("sealed"), CLIP).unwrap();
            fs::write(root.join(BACKING).join(".config.pb"), "the old keys'").unwrap();
            first.keybag.save(&root.join(KEYBAG_FILE)).unwrap();
        } else {
            native_project(&root, &id);
            fs::write(root.join("clip.mp4"), CLIP).unwrap();
        }
        native_project(&view, &id);
        fs::write(view.join("clip.mp4"), CLIP).unwrap();
        list_what_it_holds(&view);
        let source_files = if rekeyed { encrypted_files(&root).unwrap() } else { listing(&root) };
        let suffix = fresh();
        let (staged, saved) = (root.join(format!(".cozy-vault-stage-{suffix}")), root.join(format!(".cozy-project-source-{suffix}")));
        fs::create_dir_all(staged.join(BACKING)).unwrap();
        fs::create_dir(&saved).unwrap();
        fs::write(staged.join(BACKING).join("sealed"), created.keybag.info().key_id).unwrap();
        fs::write(staged.join(BACKING).join(".config.pb"), "the new keys'").unwrap();
        created.keybag.save(&staged.join(KEYBAG_FILE)).unwrap();
        let target_files = encrypted_files(&staged).unwrap();
        let record = Conversion {
            root: root.clone(), staged: staged.clone(), saved: saved.clone(), key_id: created.keybag.info().key_id, remove_source: true,
            source_id: Some(directory_id(&saved).unwrap()), root_id: Some(directory_id(&root).unwrap()), staged_id: Some(directory_id(&staged).unwrap()),
            ready: true, internal: true, source_key: rekeyed.then(|| first.keybag.info().key_id),
            backing_id: Some(directory_id(&staged.join(BACKING)).unwrap()), verified: true, plain: None, source_files, target_files, copied: false, switched: None, settled: None, forms: false,
        };
        save_conversion(&record).unwrap();
        Self { _home: home, api, id, root, view, record, created, rekeyed }
    }

    /// Switched by an earlier build, which hadn't verified it, and open.
    fn unverified(rekeyed: bool) -> Self {
        let project = Self::new(rekeyed);
        save_conversion(&Conversion { verified: false, ..project.record.clone() }).unwrap();
        switch_storage(&project.record).unwrap();
        project.open();
        project
    }

    /// Its folder with the project in both forms, as a backup copied over one from before a storage change has it.
    fn both_forms(newer: &str) -> Self {
        let project = Self::new(false);
        let Conversion { staged, saved, .. } = &project.record;
        move_children(staged, &project.root, &[]).unwrap();
        for at in [staged, saved] { fs::remove_dir(at).unwrap(); }
        fs::remove_file(receipt_path(&project.root)).unwrap();
        fs::remove_file(project.view.join(TRANSITION_VERIFY)).unwrap();
        let [plain, encrypted] = [&project.root, &project.view].map(|at| at.join(db::DB));
        fs::copy(&plain, &encrypted).unwrap();
        let named = |at: &FsPath, name: &str| db::set_identity(&mut db::open(at).unwrap(), at, &project.id, name, None).unwrap();
        match newer {
            "plain" => named(&plain, "edited since"),
            "encrypted" => named(&encrypted, "edited since"),
            // A file that was still on its machine has come since.
            "a plain file" => {
                db::open(&encrypted).unwrap().execute_batch("INSERT INTO lock_files VALUES ('00', '{}')").unwrap();
                db::open(&plain).unwrap().execute_batch("UPDATE meta SET value = value + 1 WHERE key = 'seq'").unwrap();
            }
            // The list of the decryption it's from is still there.
            "plain, listed" => {
                named(&plain, "edited since");
                let files: Files = listing(&project.root).into_iter().filter(|(path, _)| !path.starts_with(BACKING) && path != FsPath::new(KEYBAG_FILE)).collect();
                save_snapshot(&project.root, &files).unwrap();
            }
            "each" => { named(&plain, "edited here"); named(&encrypted, "edited there"); }
            "same" => {}
            _ => fs::write(&plain, "no database").unwrap(),
        }
        project
    }

    /// Where its original goes when it can't be compared any more.
    fn aside(&self) -> PathBuf {
        self.root.with_file_name(if self.rekeyed { "film-old-keys-copy" } else { "film-unencrypted-copy" })
    }

    /// Where that is once the project is open: a readable one goes in.
    fn kept(&self) -> PathBuf { if self.rekeyed { self.aside() } else { self.view.join(TAKEN_IN).join(self.aside().file_name().unwrap()) } }

    fn take_in(&self) { take_in(&self.api, &self.root, &mut Progress::quiet()).unwrap(); }

    /// Open, its original moved out beside it.
    fn set_aside(rekeyed: bool) -> Self {
        let project = Self::unverified(rekeyed);
        project.used();
        finish_or_set_aside(&project.root).unwrap();
        assert!(project.original_is_whole(&project.aside()));
        project
    }

    /// Its replacement mounted, as an unlock or a restarted Calcifer adopting the live mount leaves it. The vault clock is kept from looking
    /// at it: a recovery during a look leaves everything for the next time.
    fn open(&self) {
        LOCKING.lock().unwrap().insert(self.root.clone());
        locking_tests::hold(&self.api, &self.root, &self.view, self.created.keybag.clone(), self.created.secret.duplicate());
        self.api.calcifer.store().project_opened(&self.id, "film", &self.root, None, None).unwrap();
    }

    fn close(&self) {
        SESSIONS.lock().unwrap().remove(&self.root);
        forget_views(&self.root);
        KEY_ROOTS.lock().unwrap().remove(&self.id);
        TRUSTED_KEYS.lock().unwrap().remove(&self.root);
    }

    /// Any use of an open project writes its database.
    fn used(&self) {
        let before = hash(&self.view.join(db::DB)).unwrap();
        let conn = db::open(&self.view.join(db::DB)).unwrap();
        conn.execute_batch("INSERT OR REPLACE INTO meta (key, value) VALUES ('used', 'yes'); PRAGMA wal_checkpoint(TRUNCATE);").unwrap();
        assert_ne!(hash(&self.view.join(db::DB)).unwrap(), before);
    }

    /// The same, locked again: only its encrypted files say it.
    fn used_and_locked(&self) {
        std::thread::sleep(Duration::from_millis(20));
        fs::write(self.root.join(BACKING).join("sealed"), b"used since").unwrap();
    }

    fn unlock(&self) -> Result<VaultChanged, Error> {
        let mut ask = VaultAsk { action: "unlock".into(), passphrase: Some("switch passphrase".into()), recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        tokio::task::block_in_place(|| operate(&self.api, &self.root, &mut ask, &mut Progress::quiet()))
    }

    /// The original, whole, in `at`.
    fn original_is_whole(&self, at: &FsPath) -> bool {
        let clip = if self.rekeyed { at.join(BACKING).join("sealed") } else { at.join("clip.mp4") };
        fs::read(clip).is_ok_and(|bytes| bytes == CLIP)
            && if self.rekeyed { at.join(KEYBAG_FILE).is_file() } else { plain_project_id(at).as_deref() == Some(&self.id) }
    }

    /// Its original, still in its folder, is said to be there, and what it is.
    fn names_its_original_inside(&self) {
        let kept = status(&self.root).kept;
        assert!(kept.len() == 1 && kept[0].contains(self.record.saved.to_str().unwrap()) && kept[0].contains("Unlock the project"), "{kept:?}");
        assert_eq!(kept[0].contains("an unencrypted copy"), !self.rekeyed, "{kept:?}");
    }

    /// Its record of them goes as it's looked at, unless the vault clock is looking at it too: then the next time.
    fn forgets_its_copies(&self) -> bool {
        (0..100).any(|_| {
            if !self.root.join(KEPT_COPIES).exists() { return true; }
            std::thread::sleep(Duration::from_millis(20));
            kept_copies(&self.root);
            false
        })
    }

    /// Of the folder it's in, sent as a package, nothing is its or its copy's.
    fn is_no_package_source(&self) {
        let sent = api::code::source_files(self.root.parent().unwrap(), &mut vec![]).unwrap();
        assert!(!sent.iter().any(|file| file.to_string_lossy().starts_with("film")), "{sent:?}");
    }

    /// Its folder copied elsewhere and the copy put back in its place, as from a backup.
    #[cfg(unix)]
    fn put_back(&self) {
        let backup = self.root.with_file_name("backup");
        assert!(std::process::Command::new("cp").arg("-a").arg(&self.root).arg(&backup).status().unwrap().success());
        fs::remove_dir_all(&self.root).unwrap();
        fs::rename(&backup, &self.root).unwrap();
    }

    /// Its folder copied to another disk or computer, as it is now, under a Calcifer that never saw the original.
    #[cfg(unix)]
    fn copied(&self) -> Self {
        let home = tempfile::tempdir().unwrap();
        let api = locking_tests::make_api(home.path());
        let base = platform::durable::canonical(home.path()).unwrap();
        for from in [&self.root, &self.view] { assert!(std::process::Command::new("cp").arg("-a").args([from, &base]).status().unwrap().success()); }
        let root = base.join("film");
        let [staged, saved] = [&self.record.staged, &self.record.saved].map(|path| root.join(path.file_name().unwrap()));
        let record = Conversion { root: root.clone(), staged, saved, ..self.record.clone() };
        Self { _home: home, api, id: self.id.clone(), view: base.join("view"), root, record, created: self.created, rekeyed: self.rekeyed }
    }

    fn cleaned_up(&self) -> bool {
        !self.record.saved.exists() && !self.record.staged.exists() && !receipt_path(&self.root).exists()
            && ["encrypt", "decrypt", "rotate"].iter().all(|action| require_transition_ready(&self.root, action).is_ok())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_storage_change_stopped_at_any_step_finishes_or_undoes_itself() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for rekeyed in [false, true] {
        let (mut undone, mut finished) = (0, 0);
        for after in 0.. {
            let project = Replacing::new(rekeyed);
            let cut = stopped(after, || {
                switch_storage(&project.record)?;
                project.open();
                finish_conversion(&project.root)
            });
            if !cut { assert!(project.cleaned_up()); break; }
            // The restart, before anyone unlocks it, itself stopped at each step in turn.
            project.close();
            let mut again = 0;
            while stopped(again, || recover_conversion(&project.root)) { again += 1; }
            if !internal_target(&project.record).unwrap() {
                assert!(project.original_is_whole(&project.root) && project.cleaned_up(), "step {after}");
                undone += 1;
                continue;
            }
            project.open();
            project.used();
            // Its removal may have stopped partway too.
            let _ = fs::remove_file(project.record.saved.join("clip.mp4"));
            let mut again = 0;
            while !project.cleaned_up() {
                assert!(again < 9, "step {after}");
                // What stops the cleanup never stops the project's use.
                assert!(!stopped(again, || view(&project.root).map(drop)));
                again += 1;
            }
            assert_eq!(fs::read(project.view.join("clip.mp4")).unwrap(), CLIP);
            finished += 1;
        }
        println!("rekeyed={rekeyed}: {undone} stops undone, {finished} finished");
        assert!(undone >= 3 && finished >= 3);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_storage_change_stopped_while_copying_undoes_itself() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (rekeyed, ready) in [(false, false), (true, false), (false, true), (true, true)] {
        let project = Replacing::new(rekeyed);
        save_conversion(&Conversion { ready, verified: ready, ..project.record.clone() }).unwrap();
        // The undoing itself stopped at each step in turn, the first time with the stage partly removed.
        fs::remove_file(project.record.staged.join(KEYBAG_FILE)).unwrap();
        let mut again = 0;
        while stopped(again, || recover_conversion(&project.root)) { again += 1; }
        assert!(again >= 2 && project.original_is_whole(&project.root) && project.cleaned_up());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_storage_change_left_unfinished_is_undone_beside_the_answers_after_a_start() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    project.api.calcifer.store().project_opened(&project.id, "film", &project.root, None, None).unwrap();
    super::super::resume(&project.api);
    start_tests::until("undone", || project.cleaned_up()).await;
    assert!(project.original_is_whole(&project.root));

    // Before the first answer too, when an order waits for its project.
    let project = Replacing::new(false);
    assert!(!super::super::owes_work(&project.root) && project.cleaned_up() && project.original_is_whole(&project.root));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decryption_left_at_any_step_is_finished_and_its_project_taken_up_after_a_start() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let id = format!("left-{}", fresh());
    let created = Keybag::create(&id, SecretString::from("left passphrase".to_owned())).unwrap();
    for after in 0.. {
        let home = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(home.path()).unwrap();
        let api = locking_tests::make_api(&base);
        let mut record = staged(&base, "film", &created.keybag);
        let code = api.calcifer.store().project_opened(&id, "film", &record.root, None, None).unwrap();
        // The next Calcifer has only its folder.
        api.calcifer.store().project_locked(&id, &record.root).unwrap();
        let conn = rusqlite::Connection::open(record.staged.join(db::DB)).unwrap();
        conn.execute("UPDATE meta SET value = ?1 WHERE key = 'code'", [&code]).unwrap();
        conn.execute("INSERT INTO walk (id, record) VALUES (1, '{}')", []).unwrap();
        drop(conn);
        list_what_it_holds(&record.staged);
        record.plain.as_mut().unwrap().ready = true;
        record.verified = true;
        save_conversion(&record).unwrap();
        let cut = stopped(after, || recover_internal(&record));
        KEY_ROOTS.lock().unwrap().remove(&id);

        super::super::resume(&api);
        // Its key is registered as it opens, which only its work has the pass do.
        let row = || api.calcifer.store().known_projects().unwrap().remove(0);
        start_tests::until(&format!("taken up, left at step {after}"), || !row().key.is_empty()).await;
        assert_eq!((row().id, plain_project_id(&record.root)), (id.clone(), Some(id.clone())), "step {after}");
        for name in [&id, &code] { assert_eq!(super::super::known(&api, name).unwrap().path, record.root, "step {after}"); }
        start_tests::closed(&api);
        if !cut { assert!(after >= 6, "{after} steps"); break; }
    }
}

/// Encrypted no more, a project is known by the id and code in its `project.db`, with one row. While that can't be read, its row stays as
/// it is, and so does the row of a copy of a project in another folder.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plain_project_is_known_by_its_own_id() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(home.path()).unwrap();
    let api = locking_tests::make_api(&base);
    let store = api.calcifer.store();
    let keybag = &KEYS[0].keybag;
    let id = keybag.info().project_id;
    let [root, copy] = ["film", "copy"].map(|name| base.join(name));
    let code = super::super::code::derived(&id);
    for folder in [&copy, &root] {
        fs::create_dir(folder).unwrap();
        keybag.save(&folder.join(KEYBAG_FILE)).unwrap();
        assert_eq!(store.project_opened(&id, "film", folder, None, None).unwrap(), code);
        store.project_locked(&id, folder).unwrap();
    }
    let plain = |folder: &FsPath| {
        native_project(folder, &id);
        rusqlite::Connection::open(folder.join(db::DB)).unwrap().execute("UPDATE meta SET value = ?1 WHERE key = 'code'", [&code]).unwrap();
        let _ = fs::remove_file(folder.join(KEYBAG_FILE));
    };
    let known = |folder: &FsPath| super::super::indexed(&api).unwrap().into_iter().filter(|entry| entry.path == folder).map(|entry| (entry.id, entry.code)).collect::<Vec<_>>();
    let stands_in = |known: Vec<(String, String)>| known.len() == 1 && known[0].0.starts_with(super::super::LOCKED) && known[0].1.is_empty();

    fs::remove_file(root.join(KEYBAG_FILE)).unwrap();
    fs::write(root.join(db::DB), b"no database").unwrap();
    assert!(stands_in(known(&root)));
    fs::remove_file(root.join(db::DB)).unwrap();

    // It had a row of its own, for a folder that's gone.
    store.project_opened(&id, "film", &base.join("gone"), None, Some(&code)).unwrap();
    plain(&root);
    for _ in 0..2 { assert_eq!(known(&root), [(id.clone(), code.clone())]); }
    assert_eq!(store.project_roots().unwrap().iter().filter(|(known, _)| *known == id).count(), 1);

    plain(&copy);
    assert!(stands_in(known(&copy)));
    for name in [&id, &code] { assert_eq!(super::super::known(&api, name).unwrap().path, root); }
    assert_eq!(known(&root), [(id, code)]);
}

/// Encrypted no more, a project keeps its id and code: also while something else reads its `project.db`, and while its code can't be read
/// its row stays as it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_keeps_its_id_and_code() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let home = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(home.path()).unwrap();
    let api = locking_tests::make_api(&base);
    let (store, root, id) = (api.calcifer.store(), base.join("film"), KEYS[0].keybag.info().project_id);
    fs::create_dir(&root).unwrap();
    KEYS[0].keybag.save(&root.join(KEYBAG_FILE)).unwrap();
    let code = super::super::code::generate();
    store.project_opened(&id, "film", &root, None, Some(&code)).unwrap();
    store.project_locked(&id, &root).unwrap();
    native_project(&root, &id);
    fs::remove_file(root.join(KEYBAG_FILE)).unwrap();
    let conn = rusqlite::Connection::open(root.join(db::DB)).unwrap();
    let known = || super::super::indexed(&api).unwrap().into_iter().map(|entry| (entry.id, entry.code)).collect::<Vec<_>>();

    conn.execute("UPDATE meta SET value = CAST(x'ff' AS TEXT) WHERE key = 'code'", []).unwrap();
    let row = known();
    assert!(row.len() == 1 && row[0].0.starts_with(super::super::LOCKED) && row[0].1.is_empty(), "{row:?}");

    conn.execute("UPDATE meta SET value = ?1 WHERE key = 'code'", [&code]).unwrap();
    // Nothing can switch it to its log meanwhile, as an open for writing does.
    conn.execute_batch("BEGIN; SELECT * FROM meta;").unwrap();
    assert_eq!(known(), [(id.clone(), code.clone())]);
    drop(conn);
    for name in [&id, &code] { assert_eq!(super::super::known(&api, name).unwrap().path, root); }
    assert_eq!(tokio::task::block_in_place(|| api.projects.open(&api, &root)).unwrap().code, code);
}

/// An encrypted project has only its folder in the index, however far a change of it went: closed, or open but not read yet.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_index_has_only_the_folder_of_an_encrypted_project() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for open in [false, true] {
        let project = Replacing::new(false);
        let store = project.api.calcifer.store();
        let code = store.project_opened(&project.id, "film", &project.root, None, None).unwrap();
        store.project_keyed(&project.id, &project.root, &["FILM".into()], &[], false, std::iter::empty()).unwrap();
        switch_storage(&project.record).unwrap();
        if open {
            locking_tests::clocks_off(&project.root);
            locking_tests::hold(&project.api, &project.root, &project.view, project.created.keybag.clone(), project.created.secret.duplicate());
        }
        let mut ask = VaultAsk { action: "encrypt".into(), passphrase: Some("switch passphrase".into()), recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        let refused = tokio::task::block_in_place(|| operate(&project.api, &project.root, &mut ask, &mut Progress::quiet())).map(|changed| changed.vault).unwrap_err();
        assert!(encrypted(&project.root), "{refused:?}");
        let rows = store.project_roots().unwrap();
        assert!(rows.len() == 1 && rows[0].0.starts_with(super::super::LOCKED), "open: {open}, {rows:?}");
        assert_eq!(store.read(|conn| Ok(conn.query_row("SELECT COUNT(*) FROM project_keys", [], |row| row.get::<_, i64>(0))?)).unwrap(), 0, "open: {open}");
        let known = store.known_projects().unwrap().remove(0);
        assert_eq!((known.id == project.id, known.code == code, known.key == "FILM"), (open, open, open), "{known:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_key_change_left_at_any_step_is_ended_and_its_index_row_with_it_after_a_start() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for after in 0.. {
        let project = Replacing::new(true);
        let store = project.api.calcifer.store();
        store.project_opened(&project.id, "film", &project.root, None, None).unwrap();
        store.project_keyed(&project.id, &project.root, &["FILM".into()], &[], false, std::iter::empty()).unwrap();
        let cut = stopped(after, || switch_storage(&project.record));
        super::super::resume(&project.api);
        start_tests::until(&format!("ended, left at step {after}"), || store.known_projects().unwrap()[0].id.starts_with(super::super::LOCKED)).await;
        assert!(locked_now(&project.root) && store.known_projects().unwrap()[0].code.is_empty(), "step {after}");
        assert_eq!(store.read(|conn| Ok(conn.query_row("SELECT COUNT(*) FROM project_keys", [], |row| row.get::<_, i64>(0))?)).unwrap(), 0, "step {after}");
        if !cut { assert!(after >= 3, "{after} steps"); break; }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_read_at_a_start_has_its_storage_change_ended_after_the_read() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    let store = project.api.calcifer.store();
    store.project_opened(&project.id, "film", &project.root, None, None).unwrap();
    let entry = store.known_projects().unwrap().remove(0);
    let read = read_gate(&project.root).await.unwrap();
    assert!(!scrub_index(&project.api, &entry, false), "it doesn't wait");
    let api = project.api.clone();
    let waiting = tokio::task::spawn_blocking(move || while !scrub_index(&api, &entry, true) {});
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!waiting.is_finished() && receipt_path(&project.root).exists());
    drop(read);
    waiting.await.unwrap();
    assert!(project.cleaned_up() && project.original_is_whole(&project.root));
}

/// A stop in the middle of a write leaves a journal that only an open for writing can roll back.
#[test]
fn work_in_a_database_left_mid_write_is_owed() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("film");
    native_project(&root, "mid-write");
    assert!(!super::super::owes_work(&root) && !super::super::owes_work(&temp.path().join("gone")));
    let (at, journal) = (root.join(db::DB), root.join("project.db-journal"));
    let conn = rusqlite::Connection::open(&at).unwrap();
    conn.execute("INSERT INTO walk (id, record) VALUES (1, '{}')", []).unwrap();
    conn.execute_batch("PRAGMA cache_size = 1; BEGIN IMMEDIATE; CREATE TABLE spill (x BLOB);
        INSERT INTO spill WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 400) SELECT randomblob(4000) FROM n;").unwrap();
    let left = [&at, &journal].map(|path| fs::read(path).unwrap());
    conn.execute_batch("ROLLBACK").unwrap();
    drop(conn);
    for (path, bytes) in [&at, &journal].into_iter().zip(left) { fs::write(path, bytes).unwrap(); }
    assert!(super::super::owes_work(&root));
    assert!(journal.exists(), "it only looked");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_used_project_keeps_its_source_until_it_opens() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    assert!(status(&project.root).kept.is_empty(), "not switched: the original is the project");
    switch_storage(&project.record).unwrap();
    project.used_and_locked();
    for _ in 0..2 {
        recover_conversion(&project.root).unwrap();
        assert!(project.original_is_whole(&project.record.saved));
        assert!(status(&project.root).encrypted);
        project.names_its_original_inside();
    }
    // Its database unreadable: nothing shows the source is no longer needed.
    project.open();
    let database = fs::read(project.view.join(db::DB)).unwrap();
    fs::write(project.view.join(db::DB), b"not a database").unwrap();
    view(&project.root).unwrap();
    assert!(project.original_is_whole(&project.record.saved));
    assert_eq!(project.unlock().map(drop).unwrap_err().code, "vault_identity");
    let kept = status(&project.root).kept;
    assert!(kept.len() == 1 && kept[0].contains("keep this copy") && !kept[0].contains("Unlock"), "{kept:?}");
    fs::write(project.view.join(db::DB), database).unwrap();
    view(&project.root).unwrap();
    assert!(project.cleaned_up() && status(&project.root).kept.is_empty());
}

/// Every file and folder under `folder`, by its path in it, and what each file holds.
#[cfg(unix)]
fn contents(folder: &FsPath) -> BTreeMap<PathBuf, Option<[u8; 32]>> {
    let (mut held, mut unread) = (BTreeMap::new(), vec![folder.to_owned()]);
    while let Some(at) = unread.pop() {
        for entry in fs::read_dir(at).unwrap() {
            let path = entry.unwrap().path();
            held.insert(path.strip_prefix(folder).unwrap().to_owned(), path.is_file().then(|| hash(&path).unwrap()));
            if path.is_dir() { unread.push(path); }
        }
    }
    held
}

/// A copy of a project's folder is a backup of it: made while a storage change was stopped at any step, it opens whole, finishes or
/// undoes that change with its own files, and names the original in it until that's gone. The project it was copied from isn't touched.
#[cfg(unix)]
fn a_copy_finishes_or_undoes(rekeyed: bool) {
    let (mut undone, mut finished) = (0, 0);
    for after in 0.. {
        let project = Replacing::new(rekeyed);
        let cut = stopped(after, || {
            switch_storage(&project.record)?;
            project.open();
            finish_conversion(&project.root)
        });
        if !cut { break; }
        project.close();
        let before = contents(&project.root);
        let whole = Replacing::copied(&project);
        // One whose copying missed a file of its encrypted data: nothing shows that it holds all its original did.
        let partial = Replacing::copied(&project);
        fs::remove_file(partial.view.join("clip.mp4")).unwrap();
        for at in [&partial.root, &partial.record.staged].map(|at| at.join(BACKING).join("sealed")) {
            if fs::read(&at).is_ok_and(|held| held == partial.created.keybag.info().key_id.as_bytes()) { fs::remove_file(at).unwrap(); }
        }
        // Of the folders its views are in, the mark whose they are.
        for at in [&partial.root, &partial.record.staged, &partial.record.saved] {
            if at.is_dir() { fs::create_dir_all(at.join(RUNTIME_DIR).join("one").join("view")).unwrap(); }
        }
        // One that has something the change didn't take over.
        let edited = Replacing::copied(&project);
        let added = edited.record.saved.join("added");
        let listed = conversion(&edited.root).unwrap().is_some_and(|record| !record.source_files.is_empty());
        if edited.record.saved.is_dir() && listed { fs::write(&added, CLIP).unwrap(); }
        // One whose replacement was used since.
        let used = Replacing::copied(&project);
        let sealed = (has_keys(&used.root, &used.record.key_id) && !used.record.staged.join(BACKING).exists()).then(|| used.root.join(BACKING).join("sealed"));
        if let Some(sealed) = &sealed {
            fs::write(sealed, "used since").unwrap();
            // Its use also removed one.
            let mut record = conversion(&used.root).unwrap().unwrap();
            record.target_files.push((FsPath::new(BACKING).join("removed"), [7; 32]));
            save_conversion(&record).unwrap();
        }
        let kept_use = || assert!(sealed.as_ref().is_none_or(|at| fs::read(at).unwrap() == b"used since"), "step {after}");
        for (copy, missed, in_use) in [(whole, false, false), (partial, true, false), (edited, false, false), (used, false, sealed.is_some())] {
            let before = contents(&copy.root);
            // Looked at by a list or a start, it stays as it is until someone opens it.
            recover_conversion(&copy.root).unwrap();
            assert_eq!(contents(&copy.root), before, "step {after}");
            recover_opening(&copy.root).unwrap();
            if !Keybag::load(&copy.root.join(KEYBAG_FILE)).is_ok_and(|bag| bag.info().key_id == copy.record.key_id) {
                assert!(copy.original_is_whole(&copy.root) && copy.cleaned_up() && !in_use, "step {after}");
                undone += 1;
                continue;
            }
            let original = copy.original_is_whole(&copy.record.saved);
            let more = copy.record.saved.join("added").exists();
            if original { copy.names_its_original_inside(); }
            copy.open();
            let told = copy.unlock().unwrap().vault.kept;
            assert!(copy.cleaned_up(), "step {after}");
            assert_eq!(more, copy.kept().join("added").exists(), "step {after}: {told:?}");
            if more { finished += 1; continue; }
            if sealed.as_ref().is_some_and(|at| at.starts_with(&copy.root)) { kept_use(); }
            let aside = missed && original;
            assert_eq!((told.len(), copy.original_is_whole(&copy.kept())), (usize::from(aside) + usize::from(missed), aside), "step {after}: {told:?}");
            assert!(!missed || told[0].contains("the copying missed clip.mp4"), "step {after}: {told:?}");
            finished += 1;
        }
        assert_eq!(contents(&project.root), before, "step {after}: the original");
    }
    println!("rekeyed={rekeyed}: {undone} copies undone, {finished} finished");
    assert!(undone >= 6 && finished >= 6);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_made_at_any_step_of_an_encryption_finishes_or_undoes_it() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    a_copy_finishes_or_undoes(false);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_made_at_any_step_of_a_rotation_finishes_or_undoes_it() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    a_copy_finishes_or_undoes(true);
}

/// Copies what is at `path` of `from` to `to`, if it's there.
#[cfg(unix)]
fn copy_all(from: &FsPath, to: &FsPath, path: &FsPath) {
    let at = from.join(path);
    if at.is_dir() {
        fs::create_dir_all(to.join(path)).unwrap();
        for entry in fs::read_dir(at).unwrap() { copy_all(from, to, &path.join(entry.unwrap().file_name())); }
    } else if at.is_file() {
        fs::create_dir_all(to.join(path).parent().unwrap()).unwrap();
        fs::copy(at, to.join(path)).unwrap();
    }
}

/// What a program leaves in `to` that listed a folder as `before`, and had copied the first `read` of what it listed as the folder became
/// `after`. It lists a change's two folders with the rest (`ahead`), or as it gets to them.
#[cfg(unix)]
fn torn(before: &FsPath, after: &FsPath, to: &FsPath, read: usize, backwards: bool, ahead: bool) -> bool {
    let list = |at: &FsPath| {
        let mut names: Vec<_> = fs::read_dir(at).unwrap().map(|entry| PathBuf::from(entry.unwrap().file_name())).collect();
        names.sort();
        if backwards { names.reverse(); }
        names
    };
    let mut listed = vec![];
    for name in list(before) {
        let inner = if ahead && name.to_string_lossy().starts_with(".cozy-") { list(&before.join(&name)) } else { vec![] };
        listed.push((name.clone(), !inner.is_empty()));
        listed.extend(inner.into_iter().map(|child| (name.join(child), false)));
    }
    for (at, (path, folder)) in listed.iter().enumerate() {
        if *folder { fs::create_dir_all(to.join(path)).unwrap(); } else { copy_all(if at < read { before } else { after }, to, path); }
    }
    read < listed.len()
}

/// A storage change of a small project, and what copies of its folder made meanwhile are checked against.
#[cfg(unix)]
struct Changing { home: tempfile::TempDir, record: Conversion, replacing: Option<Replacing>, made: Files, target: Files }

#[cfg(unix)]
impl Changing {
    /// `kind`, its replacement complete and yet to be switched in. The receipt is still the one from before that.
    fn new(kind: &str) -> Self {
        let home = tempfile::tempdir().unwrap();
        let replacing = (kind != "decrypt").then(|| Replacing::new(kind == "rotate"));
        let record = replacing.as_ref().map_or_else(|| staged(&platform::durable::canonical(home.path()).unwrap(), "film", &KEYS[0].keybag), |project| project.record.clone());
        let target = if kind == "decrypt" { listing(&record.staged) } else { record.target_files.clone() };
        save_conversion(&Conversion { ready: false, verified: false, target_files: vec![], ..record.clone() }).unwrap();
        Self { home, record, replacing, made: target.clone(), target }
    }

    fn finish(&self) { self.go().unwrap(); }

    fn go(&self) -> Result<(), Error> {
        let mut ready = Conversion { verified: true, ..self.record.clone() };
        if let Some(plain) = &mut ready.plain { plain.ready = true; }
        save_conversion(&ready)?;
        let Some(project) = &self.replacing else { return recover_internal(&ready) };
        switch_storage(&ready)?;
        project.open();
        finish_conversion(&project.root)?;
        project.close();
        Ok(())
    }

    /// After a stop: Calcifer starts again, and the project is unlocked if it's encrypted now.
    fn go_on(&self) {
        if let Some(project) = &self.replacing { project.close(); }
        recover_conversion(&self.record.root).unwrap();
        if let Some(project) = self.replacing.as_ref().filter(|project| receipt_path(&project.root).exists()) {
            project.open();
            finish_conversion(&project.root).unwrap();
            project.close();
        }
    }

    /// Whether `places` together have each of `files`, as it was.
    fn whole(places: &[&FsPath], files: &Files) -> bool {
        files.iter().all(|(path, held)| places.iter().any(|at| hash(&at.join(path)).is_ok_and(|now| now == *held)))
    }

    /// What the project's files under `at` hold, but for Cozy's own records of a change.
    fn held(at: &FsPath) -> std::collections::BTreeSet<[u8; 32]> {
        contents(at).into_iter().filter(|(path, _)| {
            ![TRANSITION_RECEIPT, TRANSITION_VERIFY, KEPT_COPIES, "owner", api::machine::LOCAL_PRIVATE_MARKER].contains(&path.file_name().unwrap().to_str().unwrap())
        }).filter_map(|(_, held)| held).collect()
    }

    /// Opens the copy of its folder at `root`, alone in the folder it's in, stopped at `each_step` in turn if asked. Nothing it has is lost,
    /// and what isn't the project is beside it and named, as is what's missing. Which way it went.
    fn opens_with_nothing_lost(&self, root: &FsPath, each_step: bool, made: &str) -> &'static str {
        use std::os::unix::fs::PermissionsExt as _;
        let beside = root.parent().unwrap();
        let [saved, stage] = [&self.record.saved, &self.record.staged].map(|path| root.join(path.file_name().unwrap()));
        for at in [&saved, &stage] { if at.exists() { fs::set_permissions(at, fs::Permissions::from_mode(0o755)).unwrap(); } }
        let (source, copied) = (&self.record.source_files, Self::held(root));
        let replaced = Self::whole(&[root, &stage], &self.target);
        let had_source = Self::whole(&[root, &saved], source);
        let had_whole = replaced || had_source;
        // The change may have ended before its receipt was copied: then nothing shows what's missing.
        let known = receipt_path(root).exists();
        // Of a decryption that wasn't done yet, nothing readable stays. Once it's in place, someone may have used it.
        let used = root.join(db::DB).exists();
        let unused = self.replacing.is_none() && known && !used && !conversion(root).unwrap().unwrap().plain.unwrap().ready;
        let mut again = 0;
        let opened = loop {
            STEPS.set(each_step.then_some(again));
            let opened = recover_opening(root);
            STEPS.set(None);
            match opened { Err(why) if why.code == "interrupted" => again += 1, opened => break opened }
        };
        if let Err(why) = opened {
            assert!(why.code == "vault_copy_incomplete" && !had_whole && Self::held(root) == copied, "{made}: {}", why.message);
            return "refused, all of it kept";
        }
        let mut missing = false;
        if receipt_path(root).exists() {
            // Under the replacement's keys, it's unlocked.
            let project = self.replacing.as_ref().unwrap();
            let home = tempfile::tempdir().unwrap();
            let view = platform::durable::canonical(home.path()).unwrap().join("view");
            copy_all(&project.view, &view, FsPath::new(""));
            fs::write(view.join("clip.mp4"), CLIP).unwrap();
            list_what_it_holds(&view);
            missing = !replaced;
            if missing { fs::remove_file(view.join("clip.mp4")).unwrap(); }
            locking_tests::hold(&project.api, root, &view, project.created.keybag.clone(), project.created.secret.duplicate());
            finish_or_set_aside(root).unwrap();
            assert!(!missing || kept_copies(root)[0].contains("the copying missed clip.mp4"), "{made}: {:?}", kept_copies(root));
            SESSIONS.lock().unwrap().remove(root);
            forget_views(root);
            KEY_ROOTS.lock().unwrap().remove(&project.id);
            TRUSTED_KEYS.lock().unwrap().remove(root);
            fs::remove_dir_all(root.join(RUNTIME_DIR)).unwrap();
        }
        let (kept, places) = (kept_copies(root), fs::read_dir(beside).unwrap().map(|entry| entry.unwrap().path()).collect::<Vec<_>>());
        assert!(!receipt_path(root).exists() && listing(root).iter().all(|(path, _)| !path.to_string_lossy().starts_with(".cozy-")), "{made}: {kept:?}");
        assert!(!known || stray_parts(root).is_empty(), "{made}: {kept:?}");
        // Copied twice, it may have a file as it was made and as it was used: then the used one is beside it.
        let target = if Self::whole(&[root], &self.made) { &self.made } else { &self.target };
        let whole = |at: &FsPath| Self::whole(&[at], source) || Self::whole(&[at], target);
        assert!(!unused || !had_source || places.len() == 1, "{made}: {kept:?}");
        let there = Self::held(beside);
        assert!(!used || self.replacing.is_some() || there == copied || self.target.iter().all(|(_, held)| there.contains(held)), "{made}: {kept:?}");
        assert!(if known && had_whole { places.iter().any(|at| whole(at)) } else { Self::held(beside) == copied }, "{made}: {kept:?}");
        assert!(whole(root) || !had_source || !known, "{made}: {kept:?}");
        assert!(whole(root) || missing || !known || kept[0].contains("the copying "), "{made}: {kept:?}");
        // Of an encrypted project, the replacement has no file of the source.
        let theirs = |at: &FsPath| source.iter().any(|(path, _)| !target.iter().any(|(other, _)| other == path) && at.join(path).exists());
        assert!(!known || !places.iter().any(|at| Self::whole(&[at], target) && theirs(at)), "{made}: {kept:?}");
        // What may have the missing files isn't said to be safe to delete.
        assert!(whole(root) || kept.iter().all(|line| !line.contains("then delete the copy")), "{made}: {kept:?}");
        for aside in places.iter().filter(|at| *at != root) {
            assert!(kept.iter().any(|line| line.contains(aside.to_str().unwrap())), "{made}: {aside:?} {kept:?}");
            assert_eq!(fs::metadata(aside).unwrap().permissions().mode() & 0o777, 0o700, "{made}: {aside:?}");
        }
        match (whole(root), places.len()) {
            (false, _) if !known => "missing files, and no receipt in it",
            (true, 1) => "whole",
            (true, _) => "whole, and the rest beside it",
            (false, 1) => "missing files",
            (false, _) if had_whole => "missing files, and a whole one beside it",
            (false, _) => "missing files, and the rest beside it",
        }
    }
}

/// A copy whose storage has anything but files and folders in it is refused, and says what that is. Nothing outside it changes.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_with_links_in_its_storage_is_refused() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let link = |to: &FsPath, at: &FsPath| { fs::create_dir_all(at.parent().unwrap()).unwrap(); std::os::unix::fs::symlink(to, at).unwrap(); };
    for kind in ["twice", "saved", "whole", "listed", "deep", "keys", "pipe", "elsewhere"] {
        let project = Replacing::new(!matches!(kind, "twice" | "elsewhere"));
        let copy = project.copied();
        let outside = copy.root.with_file_name("outside");
        fs::create_dir(&outside).unwrap();
        for name in ["a.db", "a.db-wal", "sealed"] { fs::write(outside.join(name), name).unwrap(); }
        let (backing, saved) = (copy.root.join(BACKING), &copy.record.saved);
        let mut list = |path: PathBuf| {
            let mut record: Conversion = serde_json::from_slice(&fs::read(receipt_path(&copy.root)).unwrap()).unwrap();
            record.source_files.push((path, hash(&outside.join("a.db")).unwrap()));
            fs::write(receipt_path(&copy.root), serde_json::to_vec(&record).unwrap()).unwrap();
        };
        let at = match kind {
            "twice" => {
                for (at, held) in [(&copy.root, "one"), (saved, "another")] { fs::write(at.join("notes.txt"), held).unwrap(); }
                saved.join(TWICE)
            }
            "saved" => { fs::write(backing.join("added"), "of neither").unwrap(); saved.join(BACKING) }
            "whole" | "listed" => {
                fs::rename(&backing, saved.join(BACKING)).unwrap();
                if kind == "listed" { list(FsPath::new(BACKING).join("a.db")); }
                backing.clone()
            }
            "keys" => { fs::rename(copy.root.join(KEYBAG_FILE), saved.join(KEYBAG_FILE)).unwrap(); copy.root.join(KEYBAG_FILE) }
            "deep" | "pipe" => backing.join("folder/one"),
            // Anywhere else in a project a link is only a link.
            _ => { list("linked/a.db".into()); copy.root.join("linked") }
        };
        if kind == "pipe" { fs::create_dir(at.parent().unwrap()).unwrap(); assert!(std::process::Command::new("mkfifo").arg(&at).status().unwrap().success()); } else { link(&outside, &at); }
        let before = (contents(&outside), contents(&copy.root));
        for _ in 0..2 {
            let opened = recover_opening(&copy.root);
            assert_eq!(contents(&outside), before.0, "{kind}");
            if kind == "elsewhere" { opened.unwrap(); break; }
            let why = opened.unwrap_err();
            assert!(why.code == "vault_copy_link" && why.message.contains(at.to_str().unwrap()), "{kind}: {}", why.message);
            if kind != "twice" { assert_eq!(contents(&copy.root), before.1, "{kind}"); }
        }
    }
}

/// Of a copy's records, only ordinary files are read.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_with_pipes_for_records_is_looked_at() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let copy = Replacing::new(true).copied();
    for name in [KEPT_COPIES, TRANSITION_VERIFY, TRANSITION_RECEIPT] {
        let at = copy.root.join(name);
        let _ = fs::remove_file(&at);
        assert!(std::process::Command::new("mkfifo").arg(&at).status().unwrap().success());
    }
    assert!(status(&copy.root).kept.is_empty() && listed(&copy.root).is_empty() && lacks(&copy.root).is_none());
    assert_eq!(recover_opening(&copy.root).unwrap_err().code, "vault_recovery");
}

/// A file the copying caught twice may be one file under two names.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_with_one_file_under_two_names_opens() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(true);
    let copy = project.copied();
    let twice = copy.record.saved.join(BACKING);
    fs::create_dir(&twice).unwrap();
    fs::hard_link(copy.root.join(BACKING).join("sealed"), twice.join("sealed")).unwrap();
    recover_opening(&copy.root).unwrap();
    assert!(copy.original_is_whole(&copy.root) && copy.cleaned_up());
}

/// The copying read a database's log while the project was open, and the database once a storage change had closed it: the log is older.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_with_an_older_log_of_a_database_has_its_last_edits() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    let at = project.root.join(db::DB);
    let conn = db::open(&at).unwrap();
    conn.execute_batch("PRAGMA wal_autocheckpoint = 0; CREATE TABLE edits (n INTEGER PRIMARY KEY, text TEXT)").unwrap();
    let edit = |rows: std::ops::Range<i32>, text: &str| for n in rows { conn.execute("INSERT OR REPLACE INTO edits VALUES (?1, ?2)", rusqlite::params![n, text.repeat(30)]).unwrap(); };
    edit(0..200, "early");
    // The engine's log, unlike the project's, is listed.
    let engines = "objects.sqlite3-wal";
    let index = fs::read(project.root.join("project.db-shm")).unwrap();
    let logs = [("project.db-wal", "project.db-wal"), (engines, "project.db-wal")].map(|(name, from)| (name, fs::read(project.root.join(from)).unwrap()));
    let early = fs::read(&at).unwrap();
    edit(100..2000, "late");
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    drop(conn);
    for (name, _) in &logs { let _ = fs::remove_file(project.root.join(name)); }
    for (name, held) in [("objects.sqlite3", &b"the engine's"[..]), (engines, b"")] { fs::write(project.root.join(name), held).unwrap(); }
    let mut record = project.record.clone();
    record.source_files.iter_mut().find(|(path, _)| path == FsPath::new(db::DB)).unwrap().1 = hash(&at).unwrap();
    record.source_files.extend(["objects.sqlite3", engines].map(|name| (name.into(), hash(&project.root.join(name)).unwrap())));
    save_conversion(&record).unwrap();
    let copy = project.copied();
    for (name, held) in logs.iter().map(|(name, held)| (*name, held)).chain([("project.db-shm", &index)]) { fs::write(copy.root.join(name), held).unwrap(); }
    recover_opening(&copy.root).unwrap();
    let holds = |copy: &Replacing, text: &str| -> i32 {
        rusqlite::Connection::open(copy.root.join(db::DB)).unwrap().query_row("SELECT COUNT(*) FROM edits WHERE text LIKE ?1", [format!("{text}%")], |row| row.get(0)).unwrap()
    };
    let (late, kept) = (holds(&copy, "late"), kept_copies(&copy.root));
    assert!(late == 1900 && copy.cleaned_up() && kept.len() == 1 && kept[0].contains(copy.aside().to_str().unwrap()), "{late} {kept:?}");
    for (name, held) in &logs { assert_eq!(fs::read(copy.aside().join(TWICE).join(name)).unwrap(), *held, "{name}"); }
    assert_eq!(fs::read(copy.root.join(engines)).unwrap(), b"");

    // An empty log and an index are as a look at a closed project leaves them.
    let copy = project.copied();
    for (name, held) in [("project.db-wal", &vec![]), ("project.db-shm", &index), ("objects.sqlite3-shm", &index)] { fs::write(copy.root.join(name), held).unwrap(); }
    recover_opening(&copy.root).unwrap();
    assert!(holds(&copy, "late") == 1900 && kept_copies(&copy.root).is_empty() && !copy.aside().exists(), "{:?}", kept_copies(&copy.root));

    // With the database it belongs to, it stays: together they are an earlier version, and that's said.
    let copy = project.copied();
    for (name, held) in logs.iter().map(|(name, held)| (*name, held)).chain([(db::DB, &early)]) { fs::write(copy.root.join(name), held).unwrap(); }
    recover_opening(&copy.root).unwrap();
    assert!(holds(&copy, "early") == 200 && kept_copies(&copy.root)[0].contains(db::DB), "{:?}", kept_copies(&copy.root));
}

/// The names of encrypted files don't say what they are: a log is one that isn't listed, or that was empty then, which leaves its header.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encrypted_copy_with_an_older_log_has_its_last_edits() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let [database, log] = ["k3v9", "p8d2"].map(|name| FsPath::new(BACKING).join(name));
    let header = b"sixteen bytes...";
    for (emptied, both) in [(false, false), (false, true), (true, false), (true, true)] {
        let case = format!("listed as empty: {emptied}, with its database: {both}");
        let changing = Changing::new("decrypt");
        let mut record = changing.record.clone();
        fs::write(record.root.join(&database), "the database").unwrap();
        if emptied { fs::write(record.root.join(&log), header).unwrap(); }
        for path in [Some(&database), emptied.then_some(&log)].into_iter().flatten() { record.source_files.push((path.clone(), hash(&record.root.join(path)).unwrap())); }
        save_conversion(&Conversion { ready: false, verified: false, target_files: vec![], ..record.clone() }).unwrap();
        let root = changing.home.path().join("copy/film");
        copy_all(&record.root, &root, FsPath::new(""));
        let root = platform::durable::canonical(&root).unwrap();
        let held = [&header[..], b"a log"].concat();
        fs::write(root.join(&log), &held).unwrap();
        if both { fs::write(root.join(&database), "as it was").unwrap(); }
        recover_opening(&root).unwrap();
        let (aside, kept) = (root.with_file_name("film-encrypted-copy"), kept_copies(&root));
        let read = |at: PathBuf| fs::read(at).ok();
        if both {
            // Together they are an earlier version, and that's said.
            assert!(read(root.join(&log)) == Some(held) && read(root.join(&database)).unwrap() == b"as it was" && kept[0].contains(&format!("another version of {} of its encrypted files. The project's database may be damaged.", 1 + usize::from(emptied))), "{case}: {kept:?}");
        } else {
            assert!(!receipt_path(&root).exists() && Changing::whole(&[&root], &record.source_files), "{case}");
            assert_eq!(read(root.join(&log)), emptied.then(|| header.to_vec()), "{case}");
            assert_eq!(read(aside.join(TWICE).join(&log)), Some(held), "{case}");
            assert!(kept.len() == 1 && kept[0].contains(aside.to_str().unwrap()), "{case}: {kept:?}");
        }
    }
}

/// The copying read an encrypted project's log and its index while the project was open, and the database once it was closed. The change's
/// list has what a close leaves.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_encrypted_copy_with_the_log_of_an_open_project_has_its_last_edits() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let sealed = |held: &[u8]| [&b"sixteen bytes..."[..], held].concat();
    let names = [(db::DB, "k3v9"), ("project.db-wal", "p8d2"), ("project.db-shm", "x5s1")].map(|(name, stored)| (name, FsPath::new(BACKING).join(stored)));
    let view = tempfile::tempdir().unwrap();
    let conn = platform::durable::sealed::open(&view.path().join(db::DB), rusqlite::OpenFlags::default(), std::time::Duration::ZERO).unwrap();
    conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0; CREATE TABLE edits (n INTEGER PRIMARY KEY, text TEXT)").unwrap();
    let edit = |rows: std::ops::Range<i32>, text: &str| for n in rows { conn.execute("INSERT OR REPLACE INTO edits VALUES (?1, ?2)", rusqlite::params![n, text.repeat(30)]).unwrap(); };
    edit(0..200, "early");
    let open: Vec<_> = names[1..].iter().map(|(name, stored)| (stored, sealed(&fs::read(view.path().join(name)).unwrap()))).collect();
    edit(100..2000, "late");
    drop(conn);
    let changing = Changing::new("decrypt");
    let mut record = changing.record.clone();
    for (name, stored) in &names {
        let Ok(held) = fs::read(view.path().join(name)) else { continue };
        fs::write(record.root.join(stored), sealed(&held)).unwrap();
        record.source_files.push((stored.clone(), hash(&record.root.join(stored)).unwrap()));
    }
    save_conversion(&Conversion { ready: false, verified: false, target_files: vec![], ..record.clone() }).unwrap();
    let root = changing.home.path().join("copy/film");
    copy_all(&record.root, &root, FsPath::new(""));
    let root = platform::durable::canonical(&root).unwrap();
    for (stored, held) in &open { fs::write(root.join(stored), held).unwrap(); }
    recover_opening(&root).unwrap();
    // As its provider would show them.
    let read = tempfile::tempdir().unwrap();
    for (name, stored) in &names { if let Ok(held) = fs::read(root.join(stored)) { fs::write(read.path().join(name), &held[16..]).unwrap(); } }
    let conn = rusqlite::Connection::open(read.path().join(db::DB)).unwrap();
    let late: i64 = conn.query_row("SELECT COUNT(*) FROM edits WHERE text LIKE 'late%'", [], |row| row.get(0)).unwrap();
    assert_eq!(late, 1900, "{:?}", kept_copies(&root));
}

/// Stopped as an older log goes out, the copy still has a file of that name, and goes on as the version it is.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_older_log_going_out_can_stop_anywhere() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let [database, log] = ["k3v9", "p8d2"].map(|name| FsPath::new(BACKING).join(name));
    for after in 0.. {
        let changing = Changing::new("decrypt");
        let mut record = changing.record.clone();
        for (path, held) in [(&database, "the database"), (&log, "sixteen bytes...")] {
            fs::write(record.root.join(path), held).unwrap();
            record.source_files.push((path.clone(), hash(&record.root.join(path)).unwrap()));
        }
        save_conversion(&Conversion { ready: false, verified: false, target_files: vec![], ..record.clone() }).unwrap();
        let root = changing.home.path().join("copy/film");
        copy_all(&record.root, &root, FsPath::new(""));
        let root = platform::durable::canonical(&root).unwrap();
        fs::write(root.join(&log), "sixteen bytes... and a log").unwrap();
        let ended = !stopped(after, || recover_opening(&root));
        recover_opening(&root).unwrap();
        assert!(!receipt_path(&root).exists() && Changing::whole(&[&root], &record.source_files), "stopped at step {after}: {:?}", kept_copies(&root));
        assert_eq!(fs::read(root.with_file_name("film-encrypted-copy").join(TWICE).join(&log)).unwrap(), b"sixteen bytes... and a log", "stopped at step {after}");
        if ended { assert!(after > 5, "{after} steps"); return; }
    }
}

/// A program that keeps the folder on two computers may still be at it, and would take what a start moved for deleted.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_leaves_a_copy_as_it_is() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (rekeyed, after) in [(true, 0), (true, 2), (true, 20), (false, 1), (false, 20)] {
        let project = Replacing::new(rekeyed);
        stopped(after, || switch_storage(&project.record));
        for changing in [true, false] {
            let copy = project.copied();
            if !changing { fs::remove_file(receipt_path(&copy.root)).unwrap(); }
            let runtime = copy.root.join(RUNTIME_DIR).join("one");
            fs::create_dir_all(runtime.join("view")).unwrap();
            for (at, held) in [(runtime.with_file_name("owner"), RUNTIME_MARKER), (runtime.join("supervisor.lock"), b""), (runtime.join("view/clip.mp4"), CLIP)] { fs::write(at, held).unwrap(); }
            copy.api.calcifer.store().project_opened(&copy.id, "film", &copy.root, None, None).unwrap();
            let entry = copy.api.calcifer.store().known_projects().unwrap().remove(0);
            let all = || (contents(&copy.root), fs::read_dir(copy.root.parent().unwrap()).unwrap().count());
            let before = all();
            assert!(scrub_index(&copy.api, &entry, false));
            assert!(all() == before, "rekeyed {rekeyed}, step {after}, changing {changing}");
        }
    }
}

/// A storage change whose first receipt can't be saved, as on a full disk, leaves nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_storage_change_that_can_t_begin_leaves_no_folders() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    let folder = project.root.with_file_name("other");
    let record = Conversion { root: folder.clone(), staged: folder.join("stage"), saved: folder.join("saved"), ..project.record.clone() };
    for at in [&record.staged, &record.saved, &receipt_path(&folder)] { fs::create_dir_all(at).unwrap(); }
    begin_conversion(&record).unwrap_err();
    assert!(!record.staged.exists() && !record.saved.exists());
}

/// A copy made while a storage change went from any of its steps to any later one opens, or is refused, with nothing lost.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_made_while_a_storage_change_goes_on_loses_nothing() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for kind in ["encrypt", "rotate", "decrypt"] {
        let mut changing = Changing::new(kind);
        // The folder as each step finds it, the first one while the replacement is still being made.
        let (states, copies) = (changing.home.path().join("states"), changing.home.path().join("copies"));
        let taken = std::rc::Rc::new(std::cell::Cell::new(0));
        let take = { let (root, states, taken) = (changing.record.root.clone(), states.clone(), taken.clone()); move || {
            copy_all(&root, &states.join(taken.get().to_string()), FsPath::new(""));
            taken.set(taken.get() + 1);
        } };
        EACH.set(Some(Box::new(take.clone())));
        changing.finish();
        EACH.set(None);
        take();
        let (mut seen, mut counts) = (std::collections::BTreeSet::new(), BTreeMap::<&str, usize>::new());
        let steps = taken.get();
        for (first, then) in (0..steps).flat_map(|first| (first..steps).map(move |then| (first, then))) {
            for (backwards, ahead, over, again) in [(false, false, false, false), (false, true, false, false), (true, false, false, false), (true, true, false, false),
                (false, true, true, false), (true, false, true, false), (false, false, false, true), (true, false, false, true)] {
                for read in 0.. {
                    let root = copies.join(seen.len().to_string()).join("film");
                    fs::create_dir_all(&root).unwrap();
                    // Over an earlier copy, of before one of its files was changed.
                    if over {
                        for (path, _) in &changing.record.source_files { copy_all(&states.join("0"), &root, path); }
                        // Of encrypted files, once the one that has a name both sides use.
                        let stale = if kind == "rotate" && backwards { FsPath::new(BACKING).join("sealed") } else { changing.record.source_files[0].0.clone() };
                        fs::write(root.join(stale), "as it was before").unwrap();
                    }
                    let [first_state, then_state] = [first, then].map(|state| states.join(state.to_string()));
                    let more = if again {
                        // Copied whole once, and later again over that one, which stopped halfway.
                        copy_all(&first_state, &root, FsPath::new(""));
                        let mut names: Vec<_> = fs::read_dir(&then_state).unwrap().map(|entry| PathBuf::from(entry.unwrap().file_name())).collect();
                        names.sort();
                        if backwards { names.reverse(); }
                        for name in names.iter().take(read) { copy_all(&then_state, &root, name); }
                        read < names.len()
                    } else { torn(&first_state, &then_state, &root, read, backwards, ahead) };
                    // A decrypted one that was used since: with its database in place, it's a project.
                    let retained = root.join("retained.txt");
                    if again && kind == "decrypt" && root.join(db::DB).exists() && retained.exists() {
                        fs::write(&retained, "used since").unwrap();
                        for (path, held) in &mut changing.target { if *path == FsPath::new("retained.txt") { *held = hash(&retained).unwrap(); } }
                    }
                    if seen.insert(contents(&root)) {
                        let way = changing.opens_with_nothing_lost(&root, seen.len() % 4 == 0, &format!("{kind} {first}-{then}, read {read}, backwards {backwards}, ahead {ahead}, over {over}, again {again}"));
                        *counts.entry(way).or_default() += 1;
                    } else { fs::remove_dir_all(root.parent().unwrap()).unwrap(); }
                    changing.target = changing.made.clone();
                    if !more { break; }
                }
            }
        }
        println!("{kind}: {steps} steps, {} copies: {counts:?}", seen.len());
        assert!(seen.len() > 30 && counts.keys().any(|way| way.starts_with("missing")), "{kind}: {counts:?}");
    }
}

/// Two copies of one project, each caught in the middle of the same change, and one of them opened twice: each is settled on its own.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copies_opened_at_once_are_settled_each_on_its_own() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for rekeyed in [false, true] {
        for after in 0..4 {
            let project = Replacing::new(rekeyed);
            assert!(stopped(after, || switch_storage(&project.record)));
            let copies = [project.copied(), project.copied()];
            let start = std::sync::Barrier::new(3);
            std::thread::scope(|scope| for at in [0, 0, 1] {
                let (root, start) = (&copies[at].root, &start);
                scope.spawn(move || { start.wait(); recover_opening(root).unwrap(); });
            });
            for copy in copies {
                recover_opening(&copy.root).unwrap();
                assert!(copy.original_is_whole(&copy.root) && copy.cleaned_up() && status(&copy.root).kept.is_empty(), "step {after}: {:?}", status(&copy.root).kept);
            }
        }
    }
}

/// A copy of the folder made while the project was open has its files, unencrypted, where they were mounted: named until it's opened,
/// which moves them out beside it wherever it's stopped. A stage's go with the stage.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_of_an_open_project_has_its_open_files_moved_out() {
    use std::os::unix::fs::PermissionsExt as _;
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let copied = |project: &Replacing, at: &FsPath| {
        let view = at.join(RUNTIME_DIR).join("one/view");
        fs::create_dir_all(&view).unwrap();
        fs::write(at.join(RUNTIME_DIR).join("owner"), RUNTIME_MARKER).unwrap();
        native_project(&view, &project.id);
        fs::write(view.join("clip.mp4"), CLIP).unwrap();
        fs::set_permissions(&view, fs::Permissions::from_mode(0o755)).unwrap();
        fs::create_dir(view.join(REMOTE_SCOPE_DIR)).unwrap();
        fs::write(remote_scope_path(&view), b"{}").unwrap();
        view
    };
    let as_locked = |at: &FsPath| { let mut held = contents(at); held.remove(&FsPath::new(REMOTE_SCOPE_DIR).join(REMOTE_SCOPE_FILE)); held };
    for after in 0.. {
        let project = Replacing::new(false);
        // Its change was going too.
        copied(&project, &project.record.staged);
        switch_storage(&project.record).unwrap();
        remove_stage(&project.record.staged).unwrap();
        assert!(!project.record.staged.exists() && !project.aside().exists());
        project.open();
        finish_conversion(&project.root).unwrap();
        project.close();
        let view = copied(&project, &project.root);
        // Its lock owed a machine's clean-up.
        if after % 2 == 1 { fs::write(view.with_file_name(OWED_MARK), b"").unwrap(); }
        let held = as_locked(&view);
        let told = |at: &FsPath| { let kept = status(&project.root).kept; assert!(kept.len() == 1 && kept[0].contains(COPIED_OPEN) && kept[0].contains(at.to_str().unwrap()), "step {after}: {kept:?}"); };
        told(&view);
        let cut = stopped(after, || retire_orphaned_views(&project.root));
        told(&if project.aside().exists() { project.aside() } else { view.clone() });
        retire_orphaned_views(&project.root).unwrap();
        told(&project.aside());
        assert!(contents(&project.aside()) == held && !view.parent().unwrap().exists());
        assert_eq!(fs::metadata(project.aside()).unwrap().permissions().mode() & 0o777, 0o700);
        if !cut { assert!(after >= 2); break; }
    }
    // Beside its original it doesn't open, but they're moved out all the same.
    let project = Replacing::new(false);
    switch_storage(&project.record).unwrap();
    project.api.calcifer.store().project_opened(&project.id, "film", &project.root, None, None).unwrap();
    let second = project.root.with_file_name("second");
    fs::create_dir(&second).unwrap();
    project.created.keybag.save(&second.join(KEYBAG_FILE)).unwrap();
    let view = copied(&project, &second);
    let held = as_locked(&view);
    let mut ask = VaultAsk { action: "unlock".into(), passphrase: Some("switch passphrase".into()), recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
    let refused = tokio::task::block_in_place(|| operate(&project.api, &second, &mut ask, &mut Progress::quiet())).map(drop).unwrap_err();
    assert_eq!((refused.code.as_str(), contents(&project.root.with_file_name("second-unencrypted-copy")) == held), ("vault_project_copy", true), "{}", refused.message);

    // Only what is in the project's own folder.
    let elsewhere = project.root.with_file_name("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    fs::write(elsewhere.join("note"), CLIP).unwrap();
    fs::set_permissions(&elsewhere, fs::Permissions::from_mode(0o755)).unwrap();
    let runtime = second.join(RUNTIME_DIR).join("two");
    fs::create_dir(&runtime).unwrap();
    std::os::unix::fs::symlink(&elsewhere, runtime.join("view")).unwrap();
    let kept = status(&second).kept;
    retire_orphaned_views(&second).unwrap();
    assert_eq!((status(&second).kept, runtime.exists()), (kept, false));
    assert_eq!((fs::metadata(&elsewhere).unwrap().permissions().mode() & 0o777, fs::read(elsewhere.join("note")).unwrap().as_slice()), (0o755, CLIP));
}

/// What [`take_down`] had moved within a part and couldn't delete.
#[cfg(unix)]
fn leaving_in(part: &FsPath, id: &str) -> BTreeMap<PathBuf, Option<[u8; 32]>> {
    let view = part.join(format!("{LEAVING}one"));
    fs::create_dir_all(&view).unwrap();
    native_project(&view, id);
    fs::write(view.join("clip.mp4"), CLIP).unwrap();
    contents(&view)
}

/// An encrypted project, open, with a part of an earlier change that has no receipt, and what the part's view held.
#[cfg(unix)]
fn with_a_part() -> (Replacing, PathBuf, BTreeMap<PathBuf, Option<[u8; 32]>>) {
    let project = Replacing::new(false);
    switch_storage(&project.record).unwrap();
    project.open();
    finish_conversion(&project.root).unwrap();
    let part = project.root.join(".cozy-vault-stage-left");
    fs::create_dir_all(part.join(BACKING)).unwrap();
    fs::write(part.join(BACKING).join("sealed"), CLIP).unwrap();
    let held = leaving_in(&part, &project.id);
    (project, part, held)
}

/// It goes out in two, each called what it is, also if both are `closed`.
#[cfg(unix)]
fn a_part_goes_out_in_two(locks: bool, closed: bool) {
    use std::os::unix::fs::PermissionsExt as _;
    let (project, part, held) = with_a_part();
    let mode = |at: &FsPath, mode| fs::set_permissions(at, fs::Permissions::from_mode(mode)).unwrap();
    if closed { for at in [&part.join(format!("{LEAVING}one")), &part] { mode(at, 0o300); } }
    assert!(status(&project.root).kept.iter().any(|said| said.contains(part.to_str().unwrap()) && said.contains("unencrypted")), "{:?}", status(&project.root).kept);
    if locks { take_in_before_lock(&project.api, &project.root, &mut Progress::quiet()); }
    else {
        project.close();
        recover_opening(&project.root).unwrap();
    }
    if !locks || closed {
        assert!(project.aside().exists(), "{:?}", status(&project.root).kept);
        assert!(readable_beside(&project.root).is_some_and(|why| why.message.contains(project.aside().to_str().unwrap())));
        if closed { mode(&project.aside(), 0o700); }
        assert!(contents(&project.aside()) == held);
        if !locks { project.open(); }
        project.take_in();
    }
    let told = status(&project.root).kept;
    let other = project.root.with_file_name("film-encrypted-copy");
    assert_eq!(fs::read_dir(&other).unwrap().map(|entry| entry.unwrap().file_name()).collect::<Vec<_>>(), [BACKING], "{told:?}");
    assert!(project.kept().exists() && contents(&project.kept()) == held && !part.exists() && readable_beside(&project.root).is_none(), "{told:?}");
}

/// One that can't be moved stays, named as unencrypted, and its project opens.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_part_that_can_t_go_stays() {
    use std::os::unix::fs::PermissionsExt as _;
    if rustix::process::geteuid().is_root() { return; }
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let mode = |at: &FsPath, mode| fs::set_permissions(at, fs::Permissions::from_mode(mode)).unwrap();
    let named = |root: &FsPath, part: &FsPath| status(root).kept.iter().any(|said| said.contains(part.to_str().unwrap()) && said.contains("unencrypted"));
    let (project, part, held) = with_a_part();
    let view = part.join(format!("{LEAVING}one"));
    mode(&view, 0o100);
    project.close();
    recover_opening(&project.root).unwrap();
    assert!(view.exists() && named(&project.root, &part) && !all_encrypted(&project.root), "{:?}", status(&project.root).kept);
    mode(&view, 0o700);
    recover_opening(&project.root).unwrap();
    assert!(!part.exists() && contents(&project.aside()) == held, "{:?}", status(&project.root).kept);

    // Nor does one keep anybody out whose inside can't be read.
    let (project, part, _) = with_a_part();
    let runtime = part.join(RUNTIME_DIR);
    fs::create_dir(&runtime).unwrap();
    for at in [&runtime, &part.join(BACKING), &part.join(format!("{LEAVING}one"))] { mode(at, 0); }
    project.close();
    recover_opening(&project.root).unwrap();
    assert!(part.exists() && named(&project.root, &part), "{:?}", status(&project.root).kept);
    for at in [&runtime, &part.join(BACKING), &part.join(format!("{LEAVING}one"))] { mode(at, 0o700); }

    // Nor does one hold up what else is to go in before a lock.
    let project = Replacing::set_aside(false);
    let part = project.root.join(".cozy-vault-stage-left");
    fs::create_dir_all(part.join(BACKING)).unwrap();
    leaving_in(&part, &project.id);
    let view = part.join(format!("{LEAVING}one"));
    mode(&view, 0o100);
    take_in_before_lock(&project.api, &project.root, &mut Progress::quiet());
    assert!(!project.aside().exists() && project.original_is_whole(&project.kept()) && view.exists() && named(&project.root, &part), "{:?}", status(&project.root).kept);
    mode(&view, 0o700);

    // The side of a copy that goes, where it's settled.
    let project = Replacing::new(true);
    leaving_in(&project.record.staged, &project.id);
    fs::write(project.root.join(BACKING).join("more"), CLIP).unwrap();
    let mut record = project.record.clone();
    record.source_files = encrypted_files(&project.root).unwrap();
    save_conversion(&record).unwrap();
    let copy = Replacing::copied(&project);
    fs::write(copy.root.join(BACKING).join("more"), "used since").unwrap();
    let view = copy.record.staged.join(format!("{LEAVING}one"));
    mode(&view, 0o100);
    recover_opening(&copy.root).unwrap();
    assert!(view.exists() && copy.original_is_whole(&copy.root) && !receipt_path(&copy.root).exists() && named(&copy.root, &copy.record.staged), "{:?}", status(&copy.root).kept);
    mode(&view, 0o700);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_part_goes_out_in_two_as_its_project_opens() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for closed in [false, true] { a_part_goes_out_in_two(false, closed); }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_part_goes_out_in_two_before_its_project_locks() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for closed in [false, true] { a_part_goes_out_in_two(true, closed); }
}

/// The same where a copy is settled: with the side of the change that `stays`, or with the one that goes.
#[cfg(unix)]
fn a_side_goes_out_in_two(stays: bool) {
    let project = Replacing::new(stays);
    let held = leaving_in(&project.record.staged, &project.id);
    let copy = Replacing::copied(&project);
    // Its original came without its keys, or was used since.
    if stays { fs::remove_file(copy.root.join(KEYBAG_FILE)).unwrap(); } else { fs::write(copy.root.join("clip.mp4"), "edited since").unwrap(); }
    recover_opening(&copy.root).unwrap();
    let told = status(&copy.root).kept;
    assert_eq!(has_keys(&copy.root, &copy.record.key_id), stays, "{told:?}");
    let left = |at: &FsPath| at.exists() && contents(at).keys().any(|path| path.to_string_lossy().contains(LEAVING));
    assert!(!left(&copy.root) && !left(&copy.root.with_file_name("film-encrypted-copy")), "{told:?}");
    let out = copy.root.with_file_name("film-unencrypted-copy");
    assert!(out.exists() && contents(&out) == held, "{told:?}");
    assert!(told.iter().any(|said| said.contains(COPIED_OPEN) && said.contains(out.to_str().unwrap())), "{told:?}");
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_side_of_a_copy_that_goes_does_so_in_two() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    a_side_goes_out_in_two(false);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_side_of_a_copy_that_stays_leaves_out_what_was_going() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    a_side_goes_out_in_two(true);
}

/// The same, put back where the project was.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_put_back_from_a_copy_finishes_its_cleanup() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    switch_storage(&project.record).unwrap();
    project.put_back();
    project.names_its_original_inside();
    project.open();
    assert!(project.unlock().unwrap().vault.kept.is_empty() && project.cleaned_up());
}

/// A change under way holds its project's guards. Whichever path a request names the folder by, it finds them held, and leaves the
/// change's stage and receipt alone.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_under_way_is_left_alone_by_every_path_to_its_project() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (by_link, rekeyed) in [(false, false), (true, false), (false, true)] {
        let project = Replacing::new(rekeyed);
        save_conversion(&Conversion { ready: false, verified: false, ..project.record.clone() }).unwrap();
        let copied = project.record.staged.join(BACKING).join("copied-so-far");
        fs::write(&copied, CLIP).unwrap();
        let folder = project.root.parent().unwrap();
        std::os::unix::fs::symlink(folder, folder.join("linked")).unwrap();
        std::os::unix::fs::symlink(&project.root, folder.join("film-link")).unwrap();
        fs::create_dir(folder.join("elsewhere")).unwrap();
        let (linked, link, dotted) = (folder.join("linked/film"), folder.join("film-link"), folder.join("elsewhere/../film"));

        let change = if by_link { linked.clone() } else { project.root.clone() };
        let ((held, holding), (done, over)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
        let change = std::thread::spawn(move || {
            let _guards = (operating(&change), try_transition(&change).unwrap(), Converting::begin(&change).unwrap());
            held.send(()).unwrap();
            let _ = over.recv();
        });
        holding.recv().unwrap();
        for path in [&project.root, &linked, &link, &dotted] {
            // An index row kept by that path too.
            project.api.calcifer.store().project_opened(&project.id, "film", path, None, None).unwrap();
            let named = path.to_str().unwrap();
            assert!(operating_now(path).is_none() && try_transition(path).is_none() && try_read_gate(path).is_none() && lock_waiting(path), "{named}");
            let asked = [
                recover_conversion(path),
                view(path).map(drop),
                location(&project.api, named).map(drop),
                super::super::named(&project.api, named).map(drop),
                super::super::named(&project.api, "film").map(drop),
                tokio::task::block_in_place(|| project.api.projects.open(&project.api, path)).map(drop),
            ];
            assert!(copied.is_file() && receipt_path(&project.root).is_file() && project.original_is_whole(&project.root), "{named}: {:?}", asked.map(|asked| asked.map_err(|why| why.message.clone())));
            assert_eq!(view(path).unwrap_err().code, "vault_busy", "{named}");
        }
        done.send(()).unwrap();
        change.join().unwrap();

        // Stopped there, any of them puts it right.
        recover_conversion(if by_link { &link } else { &dotted }).unwrap();
        assert!(!copied.exists() && project.original_is_whole(&project.root) && project.cleaned_up());
    }
}

/// The folder moved while a change of it is under way, itself or the one above it: found where it is now, by its path or the old one,
/// it's held as before. Once the change ends, nothing is.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_under_way_is_left_alone_where_its_folder_moved() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (above, linked, rekeyed) in [(true, true, false), (true, true, true), (false, true, true), (false, false, false)] {
        let project = Replacing::at("was/film", rekeyed);
        save_conversion(&Conversion { ready: false, verified: false, ..project.record.clone() }).unwrap();
        let copied = PathBuf::from(project.record.staged.file_name().unwrap()).join(BACKING).join("copied-so-far");
        fs::write(project.root.join(&copied), CLIP).unwrap();
        project.api.calcifer.store().project_opened(&project.id, "film", &project.root, None, None).unwrap();
        let ((held, holding), (done, over)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel::<()>());
        let change = std::thread::spawn({ let root = project.root.clone(); move || {
            let _guards = (operating(&root), try_transition(&root).unwrap(), Converting::begin(&root).unwrap());
            held.send(()).unwrap();
            let _ = over.recv();
        } });
        holding.recv().unwrap();
        let now = moved(&project.root, above, linked);
        let paths = [Some(now.clone()), linked.then(|| project.root.clone())];
        for path in paths.iter().flatten() {
            assert!(operating_now(path).is_none() && try_transition(path).is_none() && try_read_gate(path).is_none() && lock_waiting(path) && converting(path), "{}", path.display());
            let asked = [recover_conversion(path), view(path).map(drop), location(&project.api, path.to_str().unwrap()).map(drop), super::super::named(&project.api, "film").map(drop)];
            assert!(now.join(&copied).is_file() && receipt_path(&now).is_file() && project.original_is_whole(&now), "{:?}", asked.map(|asked| asked.map_err(|why| why.message.clone())));
            assert_eq!(view(path).unwrap_err().code, "vault_busy", "{}", path.display());
        }
        done.send(()).unwrap();
        change.join().unwrap();

        assert!(paths.iter().flatten().all(|path| operating(path).root == now && !converting(path) && !lock_waiting(path)));
        recovered(&now);
        assert!(!now.join(&copied).exists() && !receipt_path(&now).exists() && project.original_is_whole(&now));
    }
}

/// [`recover_conversion`], which leaves a project the vault clock is looking at for the next time: here once it has looked.
#[cfg(unix)]
fn recovered(root: &FsPath) {
    let _operation = operating(root);
    let _access = (0..).find_map(|_| { std::thread::yield_now(); try_transition(root) });
    recover_under_guards(root, true).unwrap();
}

/// `root` moved to a folder beside its own, or its own folder renamed (`above`), with a link left in its place if `linked`: where it is.
#[cfg(unix)]
fn moved(root: &FsPath, above: bool, linked: bool) -> PathBuf {
    let (from, to) = if above { let folder = root.parent().unwrap(); (folder, folder.with_file_name("now")) } else { (root, root.with_file_name("now")) };
    fs::rename(from, &to).unwrap();
    if linked { std::os::unix::fs::symlink(&to, from).unwrap(); }
    if above { to.join(root.file_name().unwrap()) } else { to }
}

/// The folder moved at any step of a change, and asked for where it is now: the change goes on alone, and the project ends whole. The
/// answer is an error only where the project still has the keys it had.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_whose_folder_moves_at_any_step_ends_whole() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (above, linked, rekeyed) in [(true, true, false), (true, true, true), (false, true, false), (false, true, true), (true, false, false), (false, false, true)] {
        for after in 0.. {
            let project = Replacing::at("was/film", rekeyed);
            project.api.calcifer.store().project_opened(&project.id, "film", &project.root, None, None).unwrap();
            let (tell, told) = std::sync::mpsc::channel();
            let (root, api, id) = (project.root.clone(), project.api.clone(), project.id.clone());
            BEFORE.set(Some((after, Box::new(move || {
                let now = moved(&root, above, linked);
                // Another request's thread.
                let asked = std::thread::spawn({ let now = now.clone(); move || {
                    recover_conversion(&now).unwrap();
                    api.calcifer.store().known_project(&id).unwrap().unwrap();
                    operating_now(&now).is_none() && try_read_gate(&now).is_none()
                } });
                tell.send((now, asked.join().unwrap())).unwrap();
            }))));
            let guards = (operating(&project.root), try_transition(&project.root).unwrap());
            let converting = Converting::begin(&project.root).unwrap();
            let answer = switched(&project.record, || { project.open(); drop(converting); Ok(()) });
            let done = matches!(answer, Ok(None));
            BEFORE.set(None);
            let Ok((now, held)) = told.try_recv() else { assert!(done && after >= 6, "{after} steps"); break };
            let step = format!("above={above} linked={linked} rekeyed={rekeyed} step {after}: {:?}", answer.as_ref().map_err(|why| &why.message));
            assert!(held, "{step}");
            // A link in the project's own place isn't its folder, and with none nothing is there: the change stops, and is finished or
            // undone where the folder is.
            assert!(done || !(above && linked), "{step}");
            drop(guards);
            recovered(&now);
            if Keybag::load(&now.join(KEYBAG_FILE)).is_ok_and(|bag| bag.info().key_id == project.record.key_id) {
                let saved = now.join(project.record.saved.file_name().unwrap());
                assert!(answer.is_ok() && now.join(BACKING).is_dir() && (!saved.exists() || (!done && project.original_is_whole(&saved))), "{step}");
            } else {
                assert!(answer.is_err() && project.original_is_whole(&now), "{step}");
            }
        }
    }
}

/// An operation that waited while the folder moved goes on where the folder is.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_operation_that_waited_goes_on_where_the_folder_moved() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::at("was/film", true);
    let first = operating(&project.root);
    let lock = operation(&project.root);
    let next = tokio::task::spawn_blocking({ let (api, root) = (project.api.clone(), project.root.clone()); move || {
        let mut ask = VaultAsk { action: "lock".into(), passphrase: None, recovery_secret: None, idle_timeout_s: None, max_duration_s: None };
        operate(&api, &root, &mut ask, &mut Progress::quiet()).map(|changed| changed.vault.path)
    } });
    // Held here, by the first operation, and by the one waiting for it.
    while Arc::strong_count(&lock) < 3 { std::thread::yield_now(); }
    let now = moved(&project.root, true, true);
    drop(first);
    assert_eq!(next.await.unwrap().unwrap(), now);
}

/// What's open of a project whose folder moved isn't taken for a dead Calcifer's while its session lasts.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recovery_where_a_folder_moved_leaves_its_open_view() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::at("was/film", false);
    switch_storage(&project.record).unwrap();
    project.used_and_locked();
    project.open();
    let open = project.root.join(RUNTIME_DIR).join("one");
    fs::create_dir_all(open.join("view")).unwrap();
    fs::write(open.with_file_name("owner"), RUNTIME_MARKER).unwrap();
    RUNTIMES.lock().unwrap().insert(project.root.clone(), (open.clone(), None));
    let now = moved(&project.root, true, true);
    let left = now.join(RUNTIME_DIR).join("one");
    recovered(&now);
    assert!(left.is_dir() && receipt_path(&now).is_file());
    project.close();
    recovered(&now);
    assert!(!left.exists());
}

/// Its open view, by a path its folder moved to, is no project of its own: it's refused, and the id in it stays.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_view_whose_folder_moved_is_not_taken_for_a_copy() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::at("was/film", false);
    switch_storage(&project.record).unwrap();
    project.open();
    let view = project.root.join(RUNTIME_DIR).join("one/view");
    fs::create_dir_all(&view).unwrap();
    native_project(&view, &project.id);
    ROOTS.lock().unwrap().insert(view.clone(), project.root.clone());
    for linked in [true, false] {
        let now = moved(&project.root, true, linked);
        let seen = now.join(view.strip_prefix(&project.root).unwrap());
        let refused = super::super::identify(&project.api, &seen).map(|identified| identified.id).unwrap_err();
        assert_eq!((refused.code.as_str(), db::identity(&db::open(&seen.join(db::DB)).unwrap()).unwrap().0), ("project_gone", project.id.clone()));
        let was = project.root.parent().unwrap();
        if linked { fs::remove_file(was).unwrap(); }
        fs::rename(now.parent().unwrap(), was).unwrap();
    }
}

/// The index names a folder as requests for it do, though a folder above it has moved and left a link: it's one project, not a copy.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_whose_folder_moved_behind_a_link_is_the_one_it_was() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    fs::remove_file(receipt_path(&project.root)).unwrap();
    let (was, now) = (project.root.with_file_name("was"), project.root.with_file_name("now"));
    fs::create_dir(&now).unwrap();
    std::os::unix::fs::symlink(&now, &was).unwrap();
    fs::rename(&project.root, now.join("film")).unwrap();
    let (store, root) = (project.api.calcifer.store(), now.join("film"));
    let database = root.join(db::DB);
    db::set_meta(&db::open(&database).unwrap(), &database, "code", None).unwrap();
    store.project_opened(&project.id, "film", &was.join("film"), None, None).unwrap();
    assert_eq!(super::super::identify(&project.api, &root).map_err(|why| why.message.clone()).unwrap().id, project.id);
    assert_eq!(super::super::named(&project.api, "film").unwrap(), root);
    assert_eq!(store.known_projects().unwrap().iter().map(|known| known.path.clone()).collect::<Vec<_>>(), [root.clone()]);
    fs::remove_file(&was).unwrap();
    assert_eq!(store.known_project(&project.id).unwrap().unwrap().path, root, "kept so");
}

/// An index that can't be written still says what it knows.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_that_can_t_be_written_is_still_read() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    let link = project.root.with_file_name("link");
    std::os::unix::fs::symlink(&project.root, &link).unwrap();
    let store = project.api.calcifer.store();
    store.project_opened(&project.id, "film", &link, None, None).unwrap();
    let index = rusqlite::Connection::open(project.api.machines.hubs.home().calcifer().join("state.db")).unwrap();
    index.execute_batch("CREATE TRIGGER full BEFORE UPDATE ON projects BEGIN SELECT RAISE(FAIL, 'database or disk is full'); END").unwrap();
    assert_eq!(store.known_project(&project.id).unwrap().unwrap().path, link);
    assert_eq!(store.known_projects().unwrap().len(), 1);
    index.execute_batch("DROP TRIGGER full").unwrap();
    assert_eq!(store.known_project(&project.id).unwrap().unwrap().path, project.root);
}

/// The folder whose disk doesn't answer, and how many requests wait on it.
static STALLED: Mutex<Option<PathBuf>> = Mutex::new(None);
static WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn resolving(root: &FsPath) {
    let stalled = || STALLED.lock().unwrap().as_deref() == Some(root);
    if !stalled() { return; }
    WAITING.fetch_add(1, Ordering::SeqCst);
    while stalled() { std::thread::sleep(Duration::from_millis(5)); }
    WAITING.fetch_sub(1, Ordering::SeqCst);
}

/// A request waiting on one project's disk holds up no other project.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_whose_disk_stalls_holds_up_no_other() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let (stalled, other) = (Replacing::new(false), Replacing::new(false));
    let api = stalled.api.clone();
    let asks: [(&str, Box<dyn Fn(&FsPath) + Send + Sync>); 7] = [
        ("a read", Box::new(|root| drop(try_read_gate(root)))),
        ("a change", Box::new(|root| drop(try_transition(root)))),
        ("a wait for its reads", Box::new(reads_ended)),
        ("a conversion", Box::new(|root| drop(Converting::begin(root)))),
        ("an upload", Box::new(|root| { lock_waiting(root); })),
        ("whether it's converting", Box::new(|root| { converting(root); })),
        ("what holds it", Box::new(move |root| { still_holding(&api, root, &locked(root)); })),
    ];
    for (what, ask) in asks {
        *STALLED.lock().unwrap() = Some(stalled.root.clone());
        let answered = std::thread::scope(|threads| {
            threads.spawn(|| ask(&stalled.root));
            while WAITING.load(Ordering::SeqCst) == 0 { std::thread::sleep(Duration::from_millis(5)); }
            let (say, said) = std::sync::mpsc::channel();
            let root = other.root.clone();
            threads.spawn(move || { let _ = say.send((try_read_gate(&root).is_some(), Converting::begin(&root).is_some())); });
            let answered = said.recv_timeout(Duration::from_secs(5));
            *STALLED.lock().unwrap() = None;
            answered
        });
        assert_eq!(answered, Ok((true, true)), "{what}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_renamed_before_its_cleanup_opens_and_finishes_it() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (rekeyed, by_hand, switched) in [(false, false, true), (true, false, true), (false, true, true), (false, true, false), (true, true, false)] {
        let mut project = Replacing::new(rekeyed);
        if switched {
            switch_storage(&project.record).unwrap();
            project.used_and_locked();
        }
        let renamed = project.root.with_file_name("renamed");
        if by_hand { fs::rename(&project.root, &renamed).unwrap(); }
        else { tokio::task::block_in_place(|| relocate(&project.api, &project.root, &Relocation::Rename(renamed.clone()))).unwrap(); }
        for path in [&mut project.record.staged, &mut project.record.saved] { *path = renamed.join(path.file_name().unwrap()); }
        project.root = renamed.clone();

        recover_conversion(&renamed).unwrap();
        if switched {
            project.names_its_original_inside();
            project.open();
            project.unlock().unwrap();
        } else {
            assert!(project.original_is_whole(&renamed), "put back where it is now");
        }
        assert!(project.cleaned_up() && status(&renamed).kept.is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_an_earlier_build_left_unverified_never_loses_its_source() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for rekeyed in [false, true] {
        // Not used yet: it verifies on unlock, and is done.
        let project = Replacing::unverified(rekeyed);
        view(&project.root).unwrap();
        assert!(project.original_is_whole(&project.record.saved), "nothing verified it yet");
        assert!(project.unlock().unwrap().vault.kept.is_empty());
        assert!(project.cleaned_up());

        // Used since: its source moves out whole, and storage changes work again.
        let project = Replacing::unverified(rekeyed);
        project.used();
        view(&project.root).unwrap();
        assert_eq!(require_transition_ready(&project.root, "rotate").unwrap_err().code, "vault_cleanup_pending");
        let told = project.unlock().unwrap().vault.kept;
        assert!(told.len() == 1 && told[0].contains(project.kept().to_str().unwrap()), "{told:?}");
        assert!(project.original_is_whole(&project.kept()) && project.cleaned_up());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_moved_out_is_told_of_until_it_is_gone_wherever_the_move_stopped() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for rekeyed in [false, true] {
        let mut moved = 0;
        for after in 0.. {
            let project = Replacing::unverified(rekeyed);
            project.used();
            // The reply is lost either way.
            let cut = stopped(after, || project.unlock().map(drop));
            let (aside, kept) = (project.aside(), project.kept());
            // One that couldn't go in ends no unlock.
            let cut = cut || aside.exists() && aside != kept;
            let told = || status(&project.root).kept;
            if cut {
                if aside.exists() { assert!(told().len() == 1 && told()[0].contains(aside.to_str().unwrap()), "step {after}: {:?}", told()); }
                else if kept.exists() { assert!(told().len() == 1 && told()[0].contains(kept.to_str().unwrap()), "step {after}: {:?}", told()); }
                else if receipt_path(&project.root).exists() { project.names_its_original_inside(); }
                moved += usize::from(aside.exists());
                project.is_no_package_source();
                project.unlock().unwrap();
            }
            project.is_no_package_source();
            assert!(project.original_is_whole(&kept) && project.cleaned_up() && aside.exists() == rekeyed, "step {after}");
            for _ in 0..2 {
                assert!(told().len() == 1 && told()[0].contains(kept.to_str().unwrap()), "step {after}: {:?}", told());
            }
            assert_eq!(told()[0].contains("which the old passphrase and recovery secret still open"), rekeyed);
            assert_eq!(project.unlock().unwrap().vault.kept, told());
            fs::remove_dir_all(&kept).unwrap();
            assert!(told().is_empty() && project.forgets_its_copies());
            if !cut { break; }
        }
        assert!(moved >= 4, "{moved} stops after the move");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_the_copy_cozy_moved_out_is_called_that() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let mut after = 0;
    let project = loop {
        let project = Replacing::unverified(false);
        project.used();
        assert!(stopped(after, || project.unlock().map(drop)));
        if project.root.join(KEPT_COPIES).exists() && !project.aside().exists() { break project; }
        after += 1;
    };
    let told = || status(&project.root).kept;
    // Someone's own folder takes the name first.
    let (theirs, second) = (project.aside(), project.root.with_file_name("film-unencrypted-copy-2"));
    fs::create_dir(&theirs).unwrap();
    fs::write(theirs.join("mine.txt"), b"not Cozy's").unwrap();
    project.names_its_original_inside();
    finish_or_set_aside(&project.root).unwrap();
    assert!(told().len() == 1 && told()[0].contains(second.to_str().unwrap()), "{:?}", told());
    assert!(project.original_is_whole(&second) && theirs.join("mine.txt").is_file());

    // Both on another disk now, so neither folder is the one it was: the copy still holds this project.
    let copied = project.root.with_file_name("copied");
    fs::rename(&second, &copied).unwrap();
    fs::create_dir(&second).unwrap();
    copy_tree(&copied, &second).unwrap();
    assert!(told().len() == 1 && told()[0].contains(second.to_str().unwrap()), "{:?}", told());

    // The person encrypts it: it isn't an unencrypted copy any more.
    project.created.keybag.save(&second.join(KEYBAG_FILE)).unwrap();
    assert!(told().is_empty());
    fs::remove_file(second.join(KEYBAG_FILE)).unwrap();

    fs::remove_dir_all(&second).unwrap();
    assert!(told().is_empty() && project.forgets_its_copies());
    fs::create_dir(&second).unwrap();
    assert!(told().is_empty());
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readable_copy_goes_into_its_encrypted_project_whole() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let mut halves = 0;
    for after in 0.. {
        let project = Replacing::set_aside(false);
        let (aside, kept, told) = (project.aside(), project.kept(), || status(&project.root).kept);
        let original = contents(&aside);
        assert!(told().len() == 1 && told()[0].contains(aside.to_str().unwrap()) && told()[0].contains("Lock the project and Cozy takes it in"), "{:?}", told());
        let cut = killed(after, || project.take_in());
        let held = |at: &FsPath| if at.exists() { contents(at) } else { BTreeMap::new() };
        let (outside, inside) = (held(&aside), held(&kept));
        for (path, bytes) in &original { assert!([&outside, &inside].iter().any(|held| held.get(path) == Some(bytes)), "step {after}: {}", path.display()); }
        // Nothing goes outside before all of it is in.
        assert!(outside == original || inside == original, "step {after}");
        halves += usize::from(!outside.is_empty() && outside != original);
        assert!(told().len() == 1 && told()[0].contains(if aside.exists() { &aside } else { &kept }.to_str().unwrap()), "step {after}: {:?}", told());
        // Both folders copied to another disk: it goes on there too.
        #[cfg(unix)]
        {
            let copy = Replacing::copied(&project);
            if aside.exists() { assert!(std::process::Command::new("cp").arg("-a").args([&aside, &copy.aside()]).status().unwrap().success()); }
            copy.open();
            copy.take_in();
            assert!(!copy.aside().exists() && contents(&copy.kept()) == original, "step {after}, copied");
            copy.close();
            project.open();
        }
        project.take_in();
        assert!(!aside.exists() && contents(&kept) == original, "step {after}");
        assert!(told().len() == 1 && told()[0].contains(kept.to_str().unwrap()) && told()[0].contains("took into the project"), "step {after}: {:?}", told());
        // The next storage change takes it along as it is.
        let next = project.root.with_file_name("next");
        fs::create_dir(&next).unwrap();
        copy_tree(&project.view, &next).unwrap();
        assert!(contents(&next.join(TAKEN_IN).join(kept.file_name().unwrap())) == original);
        project.close();
        assert!(told().len() == 1 && told()[0].contains(TAKEN_IN), "{:?}", told());
        if !cut { break; }
    }
    assert!(halves > 0);

    // Stopped with all of it in, and edited outside since: that's a copy of its own.
    let project = (0..).find_map(|after| {
        let project = Replacing::set_aside(false);
        assert!(killed(after, || project.take_in()));
        kept(&project.root)[0].whole.then_some(project)
    }).unwrap();
    fs::write(project.aside().join("clip.mp4"), b"edited since").unwrap();
    project.take_in();
    assert!(project.original_is_whole(&project.kept()) && !project.aside().exists());
    assert_eq!(fs::read(project.kept().with_file_name("film-unencrypted-copy-2").join("clip.mp4")).unwrap(), b"edited since");
    assert_eq!(status(&project.root).kept.len(), 2);

    // What a write of the log left as it was cut short is no file of the project: it goes, and a storage change leaves it behind.
    let (project, left) = (Replacing::set_aside(false), ".project.db-wal.4711.2.tmp");
    for at in [&project.aside(), &project.view] { fs::write(at.join(left), b"a log").unwrap(); }
    project.take_in();
    assert!(!project.aside().exists() && project.original_is_whole(&project.kept()) && !project.kept().join(left).exists());
    let next = project.root.with_file_name("next");
    fs::create_dir(&next).unwrap();
    copy_tree(&project.view, &next).unwrap();
    assert!(!next.join(left).exists());
}

/// Stopped anywhere, and then changed outside, a copy has lost nothing: neither what went in before nor what it is now. `emptied`: stopped
/// with its last file gone, and a file manager has left one there.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readable_copy_changed_after_a_stop_loses_nothing() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for emptied in [false, true] {
        let mut last = 0;
        for after in 0.. {
            let project = Replacing::set_aside(false);
            let (aside, database) = (project.aside(), project.aside().join(db::DB));
            let original = contents(&aside);
            if !killed(after, || project.take_in()) { break; }
            let was_whole = kept(&project.root)[0].whole;
            let left: Vec<PathBuf> = if aside.exists() { contents(&aside).into_iter().filter(|(_, bytes)| bytes.is_some()).map(|(path, _)| aside.join(path)).collect() } else { vec![] };
            let only_database = left == [database.clone()];
            last += usize::from(only_database);
            if emptied {
                if !only_database { continue; }
                fs::remove_file(&database).unwrap();
                fs::write(aside.join("Thumbs.db"), b"a file manager's").unwrap();
            } else {
                for file in &left {
                    if *file == database { rusqlite::Connection::open(file).unwrap().execute_batch("PRAGMA user_version = 7").unwrap(); } else { fs::write(file, b"edited since").unwrap(); }
                }
            }
            let edited = if aside.exists() { contents(&aside) } else { BTreeMap::new() };
            project.take_in();
            let held: Vec<_> = fs::read_dir(project.view.join(TAKEN_IN)).unwrap().map(|copy| contents(&copy.unwrap().path())).collect();
            for (path, bytes) in edited.iter().chain(original.iter().filter(|_| was_whole)).filter(|(_, bytes)| bytes.is_some()) {
                assert!(held.iter().any(|copy| copy.get(path) == Some(bytes)), "step {after}, emptied {emptied}: {}", path.display());
            }
            assert!(!aside.exists() && status(&project.root).kept.len() == held.len(), "step {after}, emptied {emptied}");
        }
        assert!(last > 0);
    }
}

/// Somebody opens it as a project of its own while it's copied in: it stays as it is, and what was copied so far goes.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readable_copy_opened_while_it_goes_in_stays() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let mut opened = 0;
    for after in 0.. {
        let project = Replacing::set_aside(false);
        let aside = project.aside();
        let original = contents(&aside);
        let copying = Arc::new(AtomicBool::new(false));
        let open = {
            let (api, root, aside, copying) = (project.api.clone(), project.root.clone(), aside.clone(), copying.clone());
            move || if !kept(&root)[0].whole {
                api.calcifer.store().project_opened("its own", "copy", &aside, None, None).unwrap();
                copying.store(true, Ordering::Release);
            }
        };
        BEFORE.set(Some((after, Box::new(open))));
        project.take_in();
        BEFORE.set(None);
        if !copying.load(Ordering::Acquire) { break; }
        opened += 1;
        let told = status(&project.root).kept;
        assert!(contents(&aside) == original && !project.kept().exists() && told.len() == 1 && told[0].contains("is an unencrypted project with files of this one"), "step {after}: {told:?}");
    }
    assert!(opened > 0);
}

/// However long it takes, its project stays open for it, and its idle time begins again after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readable_copy_goes_in_past_its_project_s_limits() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::set_aside(false);
    let session = held(&project.root).unwrap();
    let long_ago = super::super::now_ms() - 60_000;
    {
        let mut session = session.lock().unwrap();
        (session.idle, session.maximum, session.active_ms, session.began_ms) = (1, 0, long_ago, long_ago);
        session.timer = timer(1, 0);
    }
    let told = Arc::new(AtomicBool::new(false));
    BEFORE.set(Some((1, Box::new({
        let (session, told) = (session.clone(), told.clone());
        move || {
            std::thread::sleep(Duration::from_secs(2));
            let session = session.lock().unwrap();
            // What serves the view has no deadline while it's told that work goes on.
            told.store(!expired(&session) && session.last_touch.is_some_and(|(_, held, ..)| held == hold_code(Hold::Working)), Ordering::Release);
        }
    }))));
    project.take_in();
    BEFORE.set(None);
    assert!(told.load(Ordering::Acquire) && !project.aside().exists());

    LOCKING.lock().unwrap().remove(&project.root);
    // The clock may be looking itself just then: this look does nothing until that one is done.
    start_tests::until("its idle time begins again", || {
        look(&project.api, &tokio::runtime::Handle::current(), project.root.clone());
        let session = session.lock().unwrap();
        session.timer.held() == Hold::Nothing && session.active_ms > long_ago + 60_000
    }).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_readable_copy_that_can_t_go_in_stays_and_says_why() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::set_aside(false);
    let aside = project.aside();
    let stays = |why: &str| {
        let before = fs::read_dir(&aside).unwrap().count();
        project.take_in();
        let told = status(&project.root).kept;
        assert!(told.len() == 1 && told[0].contains(aside.to_str().unwrap()) && told[0].contains(why), "{why}: {told:?}");
        assert!(project.original_is_whole(&aside) && fs::read_dir(&aside).unwrap().count() == before && !project.kept().exists(), "{why}");
    };
    let large = aside.join("large");
    fs::File::create(&large).unwrap().set_len(platform::durable::space(&aside).unwrap().free * 2).unwrap();
    stays("the disk hasn't enough space");
    fs::remove_file(&large).unwrap();
    #[cfg(unix)]
    {
        // To a file that's there, and to one on a drive that isn't: the link says where that is.
        for target in ["clip.mp4", "no drive/clip.mp4"] {
            let link = aside.join("a private name");
            std::os::unix::fs::symlink(aside.join(target), &link).unwrap();
            stays("there's a link or another special file in it");
            assert!(!fs::read_to_string(project.root.join(KEPT_COPIES)).unwrap().contains("a private name"));
            fs::remove_file(&link).unwrap();
        }
    }
    let reading = try_read_gate(&aside).unwrap();
    stays("its files are in use");
    drop(reading);
    // A copy of the project's folder names it too, but it's the project's.
    #[cfg(unix)]
    {
        let copy = Replacing::copied(&project);
        copy.open();
        copy.take_in();
        assert!(project.original_is_whole(&aside) && !copy.view.join(TAKEN_IN).exists());
    }
    assert!(project.unlock().is_ok() && project.original_is_whole(&project.kept()) && !aside.exists());

    // The person made it a project of its own.
    let project = Replacing::set_aside(false);
    let other = project.root.with_file_name("other");
    native_project(&other, "another project");
    fs::copy(other.join(db::DB), project.aside().join(db::DB)).unwrap();
    project.take_in();
    let told = status(&project.root).kept;
    assert!(project.aside().join("clip.mp4").is_file() && told[0].contains("is an unencrypted project with files of this one"), "{told:?}");
}

/// A folder can have the project twice, encrypted and not. The newer one opens, and the encrypted one if neither has all the other has.
/// The other stays whole, wherever that stopped.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_in_both_forms_opens_as_its_newer_version() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for newer in ["plain", "a plain file", "plain, listed", "encrypted", "each", "same", "unreadable"] {
        // Stopped at each step once each way: a test has only so many files to open.
        for after in if ["plain", "encrypted"].contains(&newer) { 0.. } else { 99.. } {
            let project = Replacing::both_forms(newer);
            let plain = newer.contains("plain");
            let (root, base) = (&project.root, project.root.parent().unwrap());
            let told = status(root).kept;
            assert!(told.len() == 1 && told[0].contains("has the project twice"), "{newer}: {told:?}");
            assert_eq!(status(root).state, "storage_update_required", "one of them can be read");
            assert_eq!(plain_is_newer(root, &project.view).unwrap(), plain, "{newer}");
            let database = fs::read(root.join(db::DB)).unwrap();
            let sealed = contents(&root.join(BACKING));
            let whole = |at: &FsPath| fs::read(at.join(db::DB)).is_ok_and(|held| held == database) && fs::read(at.join("clip.mp4")).is_ok_and(|held| held == CLIP);
            let still_sealed = |at: &FsPath| at.join(KEYBAG_FILE).is_file() && contents(&at.join(BACKING)) == sealed;
            let info = project.created.keybag.info();
            let cut = stopped(after, || keep_form(root, &info, plain));
            // As the next opening does.
            recover_opening(root).unwrap();
            if both_forms(root) { keep_form(root, &info, plain).unwrap(); }
            if plain {
                let aside = base.join("film-encrypted-copy");
                assert!(whole(root) && !encrypted(root) && still_sealed(&aside) && !aside.join(db::DB).exists(), "{newer}, step {after}");
                let told = status(root).kept;
                assert!(told.len() == 1 && told[0].contains(aside.to_str().unwrap()) && told[0].contains("an earlier version of the project, still encrypted"), "{newer}, step {after}: {told:?}");
            } else {
                assert!(still_sealed(root) && !root.join(db::DB).exists(), "{newer}, step {after}");
                project.open();
                let told = project.unlock().unwrap().vault.kept;
                assert!(told.len() == 1 && still_sealed(root), "{newer}, step {after}: {told:?}");
                assert!(whole(&project.kept()), "{newer}, step {after}: {told:?}");
            }
            assert!(project.cleaned_up(), "{newer}, step {after}");
            if !cut { break; }
        }
    }
}

/// If the encrypted version can't be read whole, neither is touched, and the answer says where the other is.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_in_both_forms_stays_if_its_encrypted_version_can_t_be_read() {
    use std::os::unix::fs::FileExt as _;
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::both_forms("plain");
    let database = project.view.join(db::DB);
    let conn = db::open(&database).unwrap();
    let page: u64 = conn.query_row("SELECT (rootpage - 1) * (SELECT page_size FROM pragma_page_size) FROM sqlite_schema WHERE name = 'lock_files'", [], |row| row.get(0)).unwrap();
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    drop(conn);
    fs::OpenOptions::new().write(true).open(&database).unwrap().write_all_at(&[0xff; 512], page).unwrap();
    let refused = plain_is_newer(&project.root, &project.view).unwrap_err();
    assert!(refused.message.contains("nothing was changed") && refused.message.contains(project.root.to_str().unwrap()), "{refused:?}");
}

/// Beside its original, the unencrypted version of the two opens too, as a copy with an id of its own. An encrypted one doesn't.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_newer_unencrypted_version_opens_beside_its_original() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::both_forms("plain");
    let original = project.root.with_file_name("original");
    native_project(&original, &project.id);
    project.api.calcifer.store().project_opened(&project.id, "film", &original, None, None).unwrap();
    assert_eq!(refuse_beside_original(&project.api, &project.root, &project.id).unwrap_err().code, "vault_project_copy");
    keep_form(&project.root, &project.created.keybag.info(), true).unwrap();
    let opened = tokio::task::block_in_place(|| opened_as_itself(&project.api, &project.root)).unwrap();
    assert!(opened.id != project.id && opened.root == project.root, "{}", opened.id);
}

/// The record of a project's copies comes with its folder, and so does what's in the project.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_project_s_own_copy_goes_into_its_own_place() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for kind in ["into", "back", "linked", "linked deeper", "known", "named"] {
        let project = Replacing::set_aside(false);
        let base = project.root.parent().unwrap().to_owned();
        let outside = base.join("outside");
        native_project(&outside, "outside");
        let mut aside = project.aside();
        let into = |at: &FsPath, whole: bool| {
            let mut copies = kept(&project.root);
            (copies[0].into, copies[0].whole) = (Some(at.to_owned()), whole);
            fs::write(project.root.join(KEPT_COPIES), serde_json::to_vec(&copies).unwrap()).unwrap();
        };
        match kind {
            "into" => into(&outside, false),
            "back" => into(&FsPath::new(TAKEN_IN).join("../../outside"), false),
            "linked" => std::os::unix::fs::symlink(&outside, project.view.join(TAKEN_IN)).unwrap(),
            "linked deeper" => {
                into(&FsPath::new(TAKEN_IN).join("one"), false);
                fs::create_dir_all(project.view.join(TAKEN_IN).join("one")).unwrap();
                std::os::unix::fs::symlink(&outside, project.view.join(TAKEN_IN).join("one/runs")).unwrap();
                fs::create_dir_all(aside.join("runs")).unwrap();
                fs::write(aside.join("runs/one"), CLIP).unwrap();
            }
            "known" => { project.api.calcifer.store().project_opened("another", "film", &aside, None, None).unwrap(); }
            _ => {
                let other = base.join("film-2");
                fs::rename(&aside, &other).unwrap();
                let mut copies = kept(&project.root);
                copies[0].path = other.clone();
                fs::write(project.root.join(KEPT_COPIES), serde_json::to_vec(&copies).unwrap()).unwrap();
                aside = other;
            }
        }
        let before = (contents(&aside), contents(&outside), fs::read_dir(&base).unwrap().count());
        project.take_in();
        assert!((contents(&aside), contents(&outside), fs::read_dir(&base).unwrap().count()) == before, "{kind}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_verified_original_goes_before_the_project_is_unlocked() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for rekeyed in [false, true] {
        for after in 0.. {
            let project = Replacing::new(rekeyed);
            switch_storage(&project.record).unwrap();
            let cut = killed(after, || recover_conversion(&project.root).unwrap());
            recover_conversion(&project.root).unwrap();
            assert!(project.cleaned_up() && status(&project.root).kept.is_empty(), "step {after}");
            if !cut { break; }
        }
        // Written to since it was read back: only once it's open, and can be read, does its original go.
        let project = Replacing::new(rekeyed);
        switch_storage(&project.record).unwrap();
        project.used_and_locked();
        recover_conversion(&project.root).unwrap();
        assert!(project.original_is_whole(&project.record.saved));
        project.names_its_original_inside();
    }
}

/// The record of a project's copies comes with its folder, so it isn't told of just any folder that record names.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_copy_known_by_its_folder_is_told_of() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::set_aside(false);
    let (aside, other) = (project.aside(), project.root.with_file_name("other"));
    fs::create_dir(&other).unwrap();
    let mut records: Vec<serde_json::Value> = serde_json::from_slice(&fs::read(project.root.join(KEPT_COPIES)).unwrap()).unwrap();
    records.push(serde_json::json!({ "path": other, "unencrypted": true }));
    records.push(serde_json::json!({ "path": other, "unencrypted": true, "id": [0, 0] }));
    fs::write(project.root.join(KEPT_COPIES), serde_json::to_vec(&records).unwrap()).unwrap();
    let told = status(&project.root).kept;
    assert!(told.len() == 1 && told[0].contains(aside.to_str().unwrap()), "{told:?}");
    assert_eq!(copies_left_by_deleting(&project.root).len(), 1);
}

/// A project in a folder that is a package: the package is captured, as publishing does, without it and without what Cozy kept of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_package_is_captured_without_the_project_in_its_folder() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::set_aside(false);
    let folder = project.root.parent().unwrap();
    fs::write(folder.join("cozy.toml"), b"[package]\nname = \"fixture\"\n").unwrap();
    // Only what this test put there is the package's.
    let package = folder.join("package");
    fs::create_dir(&package).unwrap();
    project.close();
    for at in [folder.join("cozy.toml"), project.root.clone(), project.aside()] { fs::rename(&at, package.join(at.file_name().unwrap())).unwrap(); }

    let headers = axum::http::HeaderMap::from_iter([(header::AUTHORIZATION, HeaderValue::from_static("Bearer vault-locking-test"))]);
    let ask = serde_json::from_value(serde_json::json!({ "path": package })).unwrap();
    let code = crate::maintenance_source::capture(State(project.api.clone()), headers, axum::Json(ask)).await.map_err(|why| why.0.message.clone()).unwrap();
    let plan = api::code::plan(&package).unwrap();
    assert_eq!(plan.files().collect::<Vec<_>>(), [package.join("cozy.toml")]);
    assert_eq!(BTreeSet::from_iter(plan.left()), BTreeSet::from([&"film (a Cozy project)".to_owned(), &"film-unencrypted-copy (a Cozy project)".to_owned()]));
    assert_eq!(plan.stage(None).unwrap().code().tree, code.0.tree);
}

/// In a process of its own, so that what it deletes goes to a trash of its own.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deleting_a_project_names_the_copies_its_record_goes_with() {
    let Some(trash) = std::env::var_os("COZY_TRASH_FIXTURE").map(PathBuf::from) else {
        let trash = tempfile::tempdir().unwrap();
        let name = "project::vault::decrypt_tests::deleting_a_project_names_the_copies_its_record_goes_with";
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"])
            .env("COZY_TRASH_FIXTURE", trash.path()).env("XDG_DATA_HOME", trash.path()).output().unwrap();
        assert!(ran.status.success(), "{}{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr));
        return assert!(trash.path().join("Trash/files/film").is_dir());
    };
    for (inside, rekeyed) in [(true, false), (false, false), (false, true)] {
        let project = if inside { Replacing::new(rekeyed) } else { Replacing::set_aside(rekeyed) };
        if inside {
            switch_storage(&project.record).unwrap();
            project.used_and_locked();
        } else { project.close(); }
        project.api.calcifer.store().project_opened(&project.id, "film", &project.root, None, None).unwrap();
        let named = Path(project.root.to_str().unwrap().to_owned());
        let deleted = super::super::delete_project(State(project.api.clone()), named).await.map_err(|why| why.0.message.clone()).unwrap().0;
        assert!(deleted.trashed.unwrap().starts_with(&trash) && !project.root.exists());
        let [told] = deleted.kept.as_slice() else { panic!("{:?}", deleted.kept) };
        assert_eq!(told.contains("an unencrypted copy"), !rekeyed, "{told}");
        assert_eq!(told.contains("Also in the trash"), inside, "{told}");
        assert!(inside || told.contains(project.aside().to_str().unwrap()) && project.original_is_whole(&project.aside()), "{told}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_was_kept_beside_a_project_outlives_its_storage_changes_and_moves() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::new(false);
    let folder = project.root.parent().unwrap();
    let aside = folder.join("film-old-keys-copy");
    fs::create_dir(&aside).unwrap();
    fs::write(project.root.join(KEPT_COPIES), serde_json::to_vec(&[KeptCopy::new(aside.clone(), directory_id(&aside).unwrap(), false, false)]).unwrap()).unwrap();
    let copied = folder.join("copied");
    fs::create_dir(&copied).unwrap();
    copy_tree(&project.root, &copied).unwrap();
    assert!(copied.join("clip.mp4").is_file() && !copied.join(KEPT_COPIES).exists());
    switch_storage(&project.record).unwrap();
    let names = |root: &FsPath, aside: &FsPath| kept_copies(root).iter().filter(|line| line.contains(aside.to_str().unwrap())).count();
    assert_eq!(names(&project.root, &aside), 1);

    let moved = folder.join("moved");
    fs::create_dir(&moved).unwrap();
    for at in [&project.root, &aside] { fs::rename(at, moved.join(at.file_name().unwrap())).unwrap(); }
    assert_eq!(names(&moved.join("film"), &moved.join("film-old-keys-copy")), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_project_that_can_t_be_recovered_leaves_the_others_found() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let other = Replacing::new(false);
    fs::remove_file(receipt_path(&other.root)).unwrap();
    let store = other.api.calcifer.store();
    store.project_opened(&other.id, "film", &other.root, None, None).unwrap();
    // A decryption an earlier build left unverified, one of its files edited since.
    let created = Keybag::create(&format!("stuck-{}", fresh()), SecretString::from("stuck passphrase".to_owned())).unwrap();
    let mut record = staged(other.root.parent().unwrap(), "stuck", &created.keybag);
    record.plain.as_mut().unwrap().ready = true;
    save_conversion(&record).unwrap();
    fs::write(record.staged.join("retained.txt"), b"edited since").unwrap();
    let id = created.keybag.info().project_id;
    store.project_opened(&id, "stuck", &record.root, None, None).unwrap();

    for _ in 0..2 {
        assert_eq!(super::super::known(&other.api, "film").unwrap().path, other.root);
        assert_eq!(super::super::known(&other.api, "stuck").unwrap().path, record.root);
    }
    assert_eq!(view(&record.root).unwrap_err().code, "vault_verify");
    assert!(record.saved.join(KEYBAG_FILE).is_file() && record.saved.join(BACKING).is_dir());
}

/// Nothing in a read-only folder can be deleted, nor can the folder be moved. What Cozy deletes goes all the same, and in the project it's
/// read-only as before.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_read_only_folder_holds_up_no_storage_change() {
    use std::os::unix::fs::PermissionsExt as _;
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let elsewhere = tempfile::tempdir().unwrap();
    let mode = |at: &FsPath| fs::metadata(at).unwrap().permissions().mode() & 0o777;
    let made = |at: PathBuf| {
        fs::create_dir_all(&at).unwrap();
        fs::write(at.join("clip"), CLIP).unwrap();
        fs::set_permissions(&at, fs::Permissions::from_mode(0o500)).unwrap();
        at
    };
    let still = |at: &FsPath| fs::read(at.join("clip")).is_ok_and(|held| held == CLIP) && mode(at) == 0o500;
    let outside = made(elsewhere.path().join("finished"));
    for kind in ["encrypt", "rotate", "decrypt"] {
        let mut undone = 0;
        for after in 0.. {
            let change = Changing::new(kind);
            let (root, staged, saved) = (&change.record.root, &change.record.staged, &change.record.saved);
            let was_encrypted = encrypted(root);
            // In each side, with a link to one that's neither's. In the unencrypted one at its top too.
            for (side, unencrypted) in [(root, kind == "encrypt"), (staged, kind == "decrypt")] {
                let deeper = made(if unencrypted { side.clone() } else { side.join(BACKING) }.join("clips/finished"));
                std::os::unix::fs::symlink(&outside, deeper.with_file_name("link")).unwrap();
                if unencrypted { made(side.join("finished")); }
            }
            let cut = stopped(after, || change.go());
            if cut { change.go_on(); }
            assert!(!saved.exists() && !staged.exists() && !receipt_path(root).exists(), "{kind}, step {after}");
            let holds = if encrypted(root) { root.join(BACKING).join("clips/finished") } else { assert!(still(&root.join("clips/finished"))); root.join("finished") };
            assert!(still(&holds) && still(&outside), "{kind}, step {after}: {holds:?}");
            undone += usize::from(cut && encrypted(root) == was_encrypted && kind != "rotate");
            open_up(&root.join("clips/link")).or_else(|why| if why.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(why) }).unwrap();
            assert!(still(&outside));
            // So that the test's own folder can go.
            open_up(root).unwrap();
            if !cut { break; }
        }
        assert_eq!(undone > 0, kind != "rotate", "{kind}: {undone} undone");
    }
    let project = Replacing::unverified(false);
    project.used();
    // One in another.
    let deeper = made(project.record.saved.join("clips/finished/cut"));
    fs::set_permissions(deeper.parent().unwrap(), fs::Permissions::from_mode(0o500)).unwrap();
    finish_or_set_aside(&project.root).unwrap();
    project.take_in();
    assert!(!project.aside().exists() && project.kept().join("clips/finished/cut/clip").is_file());
    open_up(elsewhere.path()).unwrap();
}

/// Nor does it keep a copy shut that was made of the project's folder in the middle of one, the folder's mode copied with it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_copy_made_in_a_storage_change_opens_with_a_read_only_folder_in_it() {
    use std::os::unix::fs::PermissionsExt as _;
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let read_only = |at: &FsPath| for at in [at, up(at)] { fs::set_permissions(at, fs::Permissions::from_mode(0o500)).unwrap(); };
    for kind in ["encrypt", "rotate", "decrypt"] {
        for after in 0.. {
            let mut change = Changing::new(kind);
            let (root, staged) = (&change.record.root.clone(), &change.record.staged.clone());
            let of = |side: &FsPath, unencrypted: bool| if unencrypted { side.join("finished/cut") } else { side.join(BACKING).join("clips/finished/cut") };
            for (side, unencrypted, name, files) in [(root, kind == "encrypt", "clip", &mut change.record.source_files), (staged, kind == "decrypt", "new", &mut change.record.target_files)] {
                let at = of(side, unencrypted);
                fs::create_dir_all(&at).unwrap();
                fs::write(at.join(name), name).unwrap();
                files.push((at.join(name).strip_prefix(side).unwrap().to_owned(), hash(&at.join(name)).unwrap()));
                read_only(&at);
            }
            save_conversion(&Conversion { ready: false, verified: false, target_files: vec![], ..change.record.clone() }).unwrap();
            let cut = stopped(after, || change.go());
            let elsewhere = tempfile::tempdir().unwrap();
            let copy = platform::durable::canonical(elsewhere.path()).unwrap().join("film");
            assert!(std::process::Command::new("cp").arg("-a").args([root, &copy]).status().unwrap().success());
            if kind == "rotate" && receipt_path(&copy).exists() {
                // It caught both sides' files in one place, as the change moved them.
                let at = of(&copy, false);
                open_up(up(&at)).unwrap();
                fs::create_dir_all(&at).unwrap();
                for name in ["clip", "new"] { fs::write(at.join(name), name).unwrap(); }
                read_only(&at);
            }
            if let Some(project) = &change.replacing { project.close(); }
            recover_opening(&copy).unwrap_or_else(|why| panic!("{kind}, step {after}: {}", why.message));
            let has = ["clip", "new"].map(|name| of(&copy, !encrypted(&copy)).join(name).is_file());
            assert!(has[0] != has[1], "{kind}, step {after}: {:?}", listing(elsewhere.path()));
            for at in [root, &copy] { open_up(at).unwrap(); }
            if !cut { break; }
        }
    }
}

/// Makes the storage change's folder `part` one that can't be deleted: by another writer's mark, or `closed`, which root can delete.
pub(super) fn undeletable(part: &FsPath, closed: bool) {
    let at = part.join(if closed { "closed" } else { RUNTIME_DIR });
    fs::create_dir_all(&at).unwrap();
    fs::write(at.join("owner"), "someone's").unwrap();
    #[cfg(unix)]
    if closed { fs::set_permissions(&at, std::os::unix::fs::PermissionsExt::from_mode(0o300)).unwrap(); }
}

/// [`undeletable`]'s ways, for who runs this.
pub(super) fn ways() -> &'static [bool] {
    #[cfg(unix)]
    if !rustix::process::geteuid().is_root() { return &[false, true]; }
    &[false]
}

/// A disk lists a folder in an order of its own, and deleting goes by it: here what can't be deleted comes after what says that the folder was
/// encrypted, which is gone by then.
#[cfg(unix)]
#[test]
fn what_stays_of_an_encrypted_folder_is_not_taken_for_readable() {
    use std::os::unix::fs::PermissionsExt;
    if rustix::process::geteuid().is_root() { return; }
    let home = tempfile::tempdir().unwrap();
    // The first folder in which this disk lists the closed one last, whether it goes by the names or by who came first.
    let closed = (0..4096).flat_map(|i| [(i, false), (i, true)]).find_map(|(i, first)| {
        let mut both = [BACKING.to_owned(), format!("closed{i}")].map(|name| home.path().join(format!("{i}-{first}")).join(name));
        if first { both.reverse(); }
        both.iter().for_each(|at| fs::create_dir_all(at).unwrap());
        fs::read_dir(both[0].parent().unwrap()).unwrap().last().unwrap().ok().map(|entry| entry.path()).filter(|last| !last.ends_with(BACKING))
    }).unwrap();
    let part = closed.parent().unwrap();
    fs::write(closed.join("owner"), "someone's").unwrap();
    fs::set_permissions(&closed, PermissionsExt::from_mode(0o300)).unwrap();
    assert!(delete(part).is_err() && closed.exists() && !readable_part(part));
    fs::set_permissions(&closed, PermissionsExt::from_mode(0o700)).unwrap();
    delete(part).unwrap();
    assert!(!part.exists());
    // All of it can go but the folder itself: it's empty then, and counts as gone.
    let part = home.path().join("closed/part");
    fs::create_dir_all(part.join(BACKING)).unwrap();
    fs::set_permissions(part.parent().unwrap(), PermissionsExt::from_mode(0o500)).unwrap();
    assert!(delete(&part).is_err() && part.exists() && emptied(&part).unwrap());
    fs::set_permissions(part.parent().unwrap(), PermissionsExt::from_mode(0o700)).unwrap();
}

/// A stage copied while its view was open holds that view's files unencrypted. While any of them can't be deleted, the stage is readable,
/// also when it's asked again.
#[cfg(unix)]
#[test]
fn what_stays_of_a_view_in_an_encrypted_folder_is_readable() {
    use std::os::unix::fs::PermissionsExt;
    if rustix::process::geteuid().is_root() { return; }
    let home = tempfile::tempdir().unwrap();
    let staged = home.path().join("stage");
    let view = staged.join(RUNTIME_DIR).join("one/view");
    fs::create_dir_all(staged.join(BACKING)).unwrap();
    fs::create_dir_all(view.join("closed")).unwrap();
    fs::write(staged.join(RUNTIME_DIR).join("owner"), RUNTIME_MARKER).unwrap();
    fs::write(view.join("closed/clip.mp4"), CLIP).unwrap();
    fs::set_permissions(view.join("closed"), PermissionsExt::from_mode(0o300)).unwrap();
    assert!(readable_part(&staged));
    for _ in 0..2 { assert!(take_down(&staged).is_err() && !view.exists() && readable_part(&staged)); }
    let left = fs::read_dir(&staged).unwrap().map(|entry| entry.unwrap().path().join("closed")).find(|at| at.exists()).unwrap();
    fs::set_permissions(left, PermissionsExt::from_mode(0o700)).unwrap();
    take_down(&staged).unwrap();
    assert!(!staged.exists());
}

/// Once a decryption is through, or an encryption undone, a folder of it that can't be deleted keeps nobody out of the project. It moves
/// out if it can, encrypted as it is, and the project's status names it for as long as it's there.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_s_folder_that_can_t_go_keeps_no_unencrypted_project_shut() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    for (kind, &closed) in ["decrypt", "encrypt"].into_iter().flat_map(|kind| ways().iter().map(move |closed| (kind, closed))) {
        let change = Changing::new(kind);
        let (root, staged, saved) = (&change.record.root, &change.record.staged, &change.record.saved);
        undeletable(&if !closed { staged.clone() } else if kind == "encrypt" { staged.join(BACKING) } else { root.join(BACKING) }, closed);
        if kind == "decrypt" { assert_eq!(change.go().unwrap_err().code, "vault_cleanup_pending"); }
        recover_conversion(root).unwrap();
        // As whoever opens it does.
        let open = || recover_opening(root).and_then(|()| view(root)).unwrap_or_else(|why| panic!("{kind}: {}", why.message));
        assert_eq!(open(), *root);
        let beside = root.with_file_name(format!("{}-encrypted-copy", root.file_name().unwrap().to_str().unwrap()));
        let left = if closed { &beside } else { staged };
        let names = || kept_copies(root).iter().filter(|said| said.contains(left.to_str().unwrap())).count();
        assert_eq!((&open(), names(), receipt_path(root).exists(), status(root).state.as_str()), (root, 1, false, "plain"), "{kind}");
        assert_eq!((beside.exists(), saved.exists(), staged.exists() && holds_files(staged).unwrap()), (closed, false, !closed), "{kind}");
        #[cfg(unix)]
        if closed {
            assert!(beside.join(BACKING).join("closed").exists() && !readable_part(&beside), "{kind}");
            fs::set_permissions(beside.join(BACKING).join("closed"), std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        }
        fs::remove_dir_all(left).unwrap();
        assert_eq!((&open(), names()), (root, 0), "{kind}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decryption_stopped_at_any_step_finishes_after_its_files_are_used() {
    let home = tempfile::tempdir().unwrap();
    let base = platform::durable::canonical(home.path()).unwrap();
    let created = Keybag::create(&format!("plain-{}", fresh()), SecretString::from("plain passphrase".to_owned())).unwrap();
    #[cfg(unix)]
    let mut missed = [0, 0];
    for after in 0.. {
        let mut record = staged(&base, &format!("film-{after}"), &created.keybag);
        record.plain.as_mut().unwrap().ready = true;
        record.verified = true;
        save_conversion(&record).unwrap();
        // It was a copy that lacks a file.
        keep_lacks(&record.root, Some(Lacks { missed: vec![FsPath::new(BACKING).join("lost")], other: vec![] })).unwrap();
        let cut = stopped(after, || recover_internal(&record));
        #[cfg(unix)]
        if cut {
            let before = contents(&record.root);
            let copy = base.join(format!("copy-{after}"));
            assert!(std::process::Command::new("cp").arg("-a").args([&record.root, &copy]).status().unwrap().success());
            let place = |of: &str| KEY_ROOTS.lock().unwrap().get(of).cloned();
            let original = place(&created.keybag.info().project_id);
            let mut again = 0;
            while stopped(again, || recover_opening(&copy)) { again += 1; }
            assert_eq!(plain_project_id(&copy), Some(created.keybag.info().project_id));
            // Encrypted again, its keys come after those the original had.
            assert_eq!(plain_generation_for_encrypt(&copy, &created.keybag.info().project_id).unwrap(), created.keybag.info().generation + 1, "step {after}");
            assert!(fs::read_dir(&copy).unwrap().all(|entry| !entry.unwrap().file_name().to_string_lossy().starts_with(".cozy-")) && !receipt_path(&copy).exists(), "step {after}");
            assert_eq!(fs::read(copy.join("retained.txt")).unwrap(), b"unchanged retained bytes");
            // One whose copying missed a file: its encrypted original isn't removed, unless it was gone already.
            let partial = base.join(format!("partial-{after}"));
            assert!(std::process::Command::new("cp").arg("-a").args([&record.root, &partial]).status().unwrap().success());
            let source = partial.join(record.saved.file_name().unwrap());
            let (switched, kept) = (partial.join("retained.txt"), source.join(KEYBAG_FILE).is_file());
            if switched.is_file() {
                fs::remove_file(&switched).unwrap();
                recover_opening(&partial).unwrap();
                // Whole, that one is the project again, and the rest of the replacement is beside it.
                assert_eq!((encrypted(&partial), !kept_copies(&partial).is_empty()), (kept, true), "step {after}: {:?}", kept_copies(&partial));
                missed[usize::from(kept)] += 1;
            }
            assert_eq!((contents(&record.root), place(&created.keybag.info().project_id)), (before, original), "step {after}: the original");
        }
        // A person's edit to a file already in its place.
        let note = record.root.join("retained.txt");
        let edited = cut && note.is_file();
        if edited { fs::write(&note, b"edited since").unwrap(); }
        let mut again = 0;
        while stopped(again, || recover_conversion(&record.root)) { again += 1; }
        assert!(!record.saved.exists() && !record.staged.exists() && !receipt_path(&record.root).exists(), "step {after}");
        assert_eq!(plain_project_id(&record.root), Some(created.keybag.info().project_id));
        assert_eq!(fs::read(&note).unwrap(), if edited { &b"edited since"[..] } else { &b"unchanged retained bytes"[..] });
        if !cut { assert!(after >= 6, "{after} steps"); break; }
    }
    #[cfg(unix)]
    {
        println!("copies that missed a file, their source gone and kept: {missed:?}");
        assert!(missed.iter().all(|times| *times > 0), "{missed:?}");
    }

    // A file gone missing: the encrypted original stays, and the refusal says where.
    let mut record = staged(&base, "missing", &created.keybag);
    record.plain.as_mut().unwrap().ready = true;
    record.verified = true;
    save_conversion(&record).unwrap();
    fs::remove_file(record.staged.join("retained.txt")).unwrap();
    let why = recover_conversion(&record.root).unwrap_err();
    assert!(why.message.contains(record.saved.to_str().unwrap()), "{}", why.message);
    assert!(record.saved.join(KEYBAG_FILE).is_file() && record.saved.join(BACKING).is_dir());
}

/// The record of the copies beside a project, unreadable for a moment, isn't written anew with only what's added.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_record_of_copies_that_cannot_be_read_stays() {
    let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
    let project = Replacing::set_aside(false);
    let (record, another) = (project.root.join(KEPT_COPIES), project.root.join("another"));
    let was = fs::read(&record).unwrap();
    let allow = |mode| fs::set_permissions(&record, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
    fs::create_dir(&another).unwrap();
    allow(0);
    assert!(set_aside(&project.root, &another, KeptCopy::opened).is_err());
    allow(0o600);
    assert_eq!(fs::read(&record).unwrap(), was);
    assert!(another.is_dir(), "nothing was moved that isn't recorded");
    set_aside(&project.root, &another, KeptCopy::opened).unwrap();
    assert_eq!(kept(&project.root).len(), 2);
}
