use super::*;
use super::super::written::Boxed;
use automerge::transaction::Transactable;

fn current(path: &Path) -> Connection {
    let mut written = Written::default();
    written.boxes.push(Boxed { name: "art".into(), fields: vec![("prompt".into(), serde_json::json!("initial"))], ..Default::default() });
    create(path, &Stored { written: Arc::new(written), ..Default::default() }, &[], &[]).unwrap();
    let mut conn = open(path).unwrap();
    set_identity(&mut conn, path, "project-current", "Current", Some("12345678A")).unwrap();
    conn
}

fn changed(before: &Stored, words: &str) -> Stored {
    let mut after = before.clone();
    Arc::make_mut(&mut after.written).boxes[0].fields[0].1 = serde_json::json!(words);
    after
}

#[test]
fn open_never_creates_and_create_never_replaces_existing_paths() {
    let temp = tempfile::tempdir().unwrap();
    let absent = temp.path().join(DB);
    assert!(open(&absent).is_err());
    assert!(!absent.exists());
    let empty = temp.path().join("project.db.new");
    std::fs::write(&empty, []).unwrap();
    assert_eq!(open(&empty).err().unwrap().code, "project_db_version");
    assert_eq!(create(&empty, &Stored::default(), &[], &[]).unwrap_err().code, "project_db_exists");
    assert_eq!(std::fs::metadata(empty).unwrap().len(), 0);
}

#[test]
fn a_first_open_a_power_loss_cut_off_is_put_back() {
    let temp = tempfile::tempdir().unwrap();
    let (made, path) = (temp.path().join("made.db"), temp.path().join(DB));
    drop(current(&made));
    let conn = Connection::open(&made).unwrap();
    conn.execute_batch("PRAGMA journal_mode=DELETE; PRAGMA cache_size=2; CREATE TABLE filler(x);
        WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 200) INSERT INTO filler SELECT zeroblob(900) FROM n;
        BEGIN; UPDATE filler SET x = zeroblob(901);").unwrap();
    std::fs::copy(&made, &path).unwrap();
    std::fs::copy(temp.path().join("made.db-journal"), temp.path().join("project.db-journal")).unwrap();
    let opened = open(&path).unwrap();
    assert_eq!(identity(&opened).unwrap().0, "project-current");
    assert_eq!(opened.query_row("SELECT MAX(LENGTH(x)) FROM filler", [], |row| row.get::<_, i64>(0)).unwrap(), 900);
}

#[test]
fn unsupported_schema_refuses_before_writable_setup_or_backup() {
    // v0.29.0's is 7, and updating doesn't open it.
    for (version, newer) in [(0, false), (1, false), (3, false), (7, false), (8, true)] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join(DB);
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT); INSERT INTO meta VALUES('id','preserve-me');").unwrap();
        conn.pragma_update(None, "user_version", version).unwrap();
        drop(conn);
        let before = std::fs::read(&path).unwrap();
        let refused = open(&path).err().unwrap();
        assert_eq!((refused.code.as_str(), refused.message.contains("a newer Cozy")), ("project_db_version", newer));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(!temp.path().join("project.db.v1").exists());
        assert!(!temp.path().join("project.db.new").exists());
        assert!(!temp.path().join("project.db-wal").exists());
    }
}

#[test]
fn unsupported_native_format_preserves_existing_backup_and_stage() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let conn = Connection::open(&path).unwrap();
    conn.execute_batch("CREATE TABLE crdt_document(id INTEGER PRIMARY KEY,format INTEGER,snapshot BLOB,heads TEXT); INSERT INTO crdt_document VALUES(1,999,X'00','[]'); PRAGMA user_version=1;").unwrap();
    drop(conn);
    let backup = temp.path().join("project.db.v1");
    let stage = temp.path().join("project.db.new");
    std::fs::write(&backup, b"owner's existing backup").unwrap();
    std::fs::write(&stage, b"owner's existing stage").unwrap();
    let before = std::fs::read(&path).unwrap();
    let refused = open(&path).err().unwrap();
    assert_eq!((refused.code.as_str(), refused.message.contains("a newer Cozy")), ("project_db_version", true));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(std::fs::read(backup).unwrap(), b"owner's existing backup");
    assert_eq!(std::fs::read(stage).unwrap(), b"owner's existing stage");
    assert!(!temp.path().join("project.db-wal").exists());
}

#[test]
fn unsupported_committed_wal_version_does_not_change_database_or_wal() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let writer = current(&path);
    writer.pragma_update(None, "user_version", 2).unwrap();
    let wal = temp.path().join("project.db-wal");
    let before = (std::fs::read(&path).unwrap(), std::fs::read(&wal).unwrap());
    assert_eq!(open(&path).err().unwrap().code, "project_db_version");
    assert_eq!((std::fs::read(&path).unwrap(), std::fs::read(&wal).unwrap()), before);
    assert!(!temp.path().join("project.db.v1").exists());
}

#[test]
fn current_native_append_and_committed_wal_reload_remain_authoritative() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let mut writer = current(&path);
    let before = load(&writer, &path).unwrap();
    let old: Vec<u8> = writer.query_row("SELECT snapshot FROM crdt_document WHERE id=1", [], |row| row.get(0)).unwrap();
    let mut after = changed(&before, "current native words");
    assert!(commit(&mut writer, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap().is_some());
    let appended: Vec<u8> = writer.query_row("SELECT snapshot FROM crdt_document WHERE id=1", [], |row| row.get(0)).unwrap();
    assert!(appended.len() > old.len() && appended.starts_with(&old));
    writer.execute("UPDATE fields SET value='\"projection only\"'", []).unwrap();
    let reader = open(&path).unwrap();
    let loaded = load(&reader, &path).unwrap();
    assert_eq!(loaded.written.boxes[0].fields[0].1, serde_json::json!("current native words"));
    assert_eq!(identity(&reader), Some(("project-current".into(), "Current".into())));
    assert_eq!(reader.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0)).unwrap(), VERSION);
}

#[test]
fn stale_native_commit_rolls_back_projection_and_canonical_state() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let mut first = current(&path);
    let mut second = open(&path).unwrap();
    let before = load(&first, &path).unwrap();
    let stale = load(&second, &path).unwrap();
    let mut winning = changed(&before, "winner");
    commit(&mut first, &path, &before, &mut winning, &Extra::default(), vec![], || (), || ()).unwrap();
    let mut losing = changed(&stale, "stale");
    assert_eq!(commit(&mut second, &path, &stale, &mut losing, &Extra::default(), vec![], || (), || ()).unwrap_err().code, "project_changed");
    assert_eq!(load(&second, &path).unwrap().written.boxes[0].fields[0].1, serde_json::json!("winner"));
    let projection: String = second.query_row("SELECT value FROM fields WHERE field='prompt'", [], |row| row.get(0)).unwrap();
    assert_eq!(projection, "\"winner\"");
}

#[test]
fn native_corruption_and_missing_identity_never_fall_back_to_sql() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let conn = current(&path);
    conn.execute("UPDATE crdt_document SET snapshot=X'00' WHERE id=1", []).unwrap();
    assert!(load(&conn, &path).is_err());
    assert!(identity(&conn).is_none());
    let fresh = temp.path().join("unidentified.db");
    create(&fresh, &Stored::default(), &[], &[]).unwrap();
    let fresh_conn = open(&fresh).unwrap();
    assert!(identity(&fresh_conn).is_some(), "fresh initialization supplies a native identity");
    let mut native = read_document(&fresh_conn, &fresh).unwrap();
    native.doc.delete(automerge::ROOT, "identity").unwrap();
    let tx = fresh_conn.unchecked_transaction().unwrap();
    save_document(&tx, &fresh, &mut native, 0, None).unwrap();
    tx.commit().unwrap();
    set_meta(&fresh_conn, &fresh, "id", Some("sql-only")).unwrap();
    assert!(load(&fresh_conn, &fresh).is_ok(), "the native stream and its recorded heads still match");
    assert!(identity(&fresh_conn).is_none());
}

#[test]
fn local_only_mutations_do_not_commit_automerge_or_break_integrity() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let mut conn = current(&path);
    let before = load(&conn, &path).unwrap();
    let mut after = before.clone();
    {
        let lock = Arc::make_mut(&mut after.lock);
        let asset = lock.asset_mut("art", "image");
        asset.list(Version {
            id: "v1-id".into(),
            number: 1,
            files: BTreeMap::from([("image".into(), "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into())]),
            text: Some("initial prompt".into()),
            run: Some(10),
            ..Default::default()
        });
        asset.numbered = 1;
    }
    commit(&mut conn, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
    assert!(integrity(&conn, &path).unwrap().is_empty());

    let heads_before: String = conn.query_row("SELECT heads FROM crdt_document WHERE id = 1", [], |r| r.get(0)).unwrap();
    let snap_before: Vec<u8> = conn.query_row("SELECT snapshot FROM crdt_document WHERE id = 1", [], |r| r.get(0)).unwrap();

    // Mutate only local-only fields: Asset.tried, Asset.failed, Asset.numbered, Version.run,
    // plus a pure local-only remnant asset with no versions.
    let loaded = load(&conn, &path).unwrap();
    let mut local_only = loaded.clone();
    {
        let lock = Arc::make_mut(&mut local_only.lock);
        let asset = lock.asset_mut("art", "image");
        asset.tried = Some(super::super::folder::Tried { inputs: "abc".into(), seed: 99 });
        asset.failed = Some(super::super::folder::Failed {
            inputs: Some("abc".into()),
            error: Error::new(Kind::Unavailable, "render_failed", "gpu timeout"),
            run: Some(11),
        });
        asset.numbered = 2;
        asset.versions[0].run = Some(42);

        let remnant = lock.asset_mut("draft_only", "image");
        remnant.tried = Some(super::super::folder::Tried { inputs: "xyz".into(), seed: 7 });
        remnant.numbered = 1;
    }
    commit(&mut conn, &path, &loaded, &mut local_only, &Extra::default(), vec![], || (), || ()).unwrap();

    let heads_after: String = conn.query_row("SELECT heads FROM crdt_document WHERE id = 1", [], |r| r.get(0)).unwrap();
    let snap_after: Vec<u8> = conn.query_row("SELECT snapshot FROM crdt_document WHERE id = 1", [], |r| r.get(0)).unwrap();
    assert_eq!(heads_after, heads_before, "local-only mutations must not advance Automerge heads");
    assert_eq!(snap_after, snap_before, "local-only mutations must not append Automerge bytes");
    assert!(integrity(&conn, &path).unwrap().is_empty(), "local-only mutations must not break db::integrity");

    // Fast-path load preserves all local-only fields.
    let reloaded = load(&conn, &path).unwrap();
    let art = reloaded.lock.asset("art").unwrap();
    assert_eq!(art.tried.as_ref().map(|t| t.seed), Some(99));
    assert_eq!(art.failed.as_ref().map(|f| f.error.code.as_str()), Some("render_failed"));
    assert_eq!(art.numbered, 2);
    assert_eq!(art.versions[0].run, Some(42));
    assert_eq!(reloaded.lock.asset("draft_only").and_then(|a| a.tried.as_ref()).map(|t| t.seed), Some(7));

    // Document-fallback load (simulated by clearing ROWS_AT) also preserves local-only fields.
    conn.execute("DELETE FROM meta WHERE key = ?1", [ROWS_AT]).unwrap();
    let fallback = load(&conn, &path).unwrap();
    let art_fb = fallback.lock.asset("art").unwrap();
    assert_eq!(art_fb.tried.as_ref().map(|t| t.seed), Some(99));
    assert_eq!(art_fb.failed.as_ref().map(|f| f.error.code.as_str()), Some("render_failed"));
    assert_eq!(art_fb.numbered, 2);
    assert_eq!(art_fb.versions[0].run, Some(42));
    assert_eq!(fallback.lock.asset("draft_only").and_then(|a| a.tried.as_ref()).map(|t| t.seed), Some(7));
}

#[test]
fn lazy_migration_of_legacy_db_expands_delta_text_on_first_write_and_keeps_load_non_mutating() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let mut conn = current(&path);
    let before = load(&conn, &path).unwrap();
    let mut with_takes = before.clone();
    {
        let lock = Arc::make_mut(&mut with_takes.lock);
        let asset = lock.asset_mut("art", "image");
        asset.list(Version {
            id: "v1".into(),
            number: 1,
            files: BTreeMap::from([("image".into(), "sha256:1111111111111111111111111111111111111111111111111111111111111111".into())]),
            text: Some("shared fox prompt".into()),
            ..Default::default()
        });
        asset.list(Version {
            id: "v2".into(),
            number: 2,
            files: BTreeMap::from([("image".into(), "sha256:2222222222222222222222222222222222222222222222222222222222222222".into())]),
            text: Some("shared fox prompt".into()),
            ..Default::default()
        });
        asset.list(Version {
            id: "v3".into(),
            number: 3,
            files: BTreeMap::from([("image".into(), "sha256:3333333333333333333333333333333333333333333333333333333333333333".into())]),
            text: Some("second prompt".into()),
            ..Default::default()
        });
        asset.numbered = 3;
        // Confirm Asset::list delta-compressed v2.text to None in SQLite.
        assert_eq!(asset.version(2).unwrap().text, None);
    }
    commit(&mut conn, &path, &before, &mut with_takes, &Extra::default(), vec![], || (), || ()).unwrap();

    // Simulate a legacy pre-ROOT["assets"] project.db by removing ROOT["assets"] from the Automerge doc.
    {
        let mut legacy_doc = read_document(&conn, &path).unwrap();
        legacy_doc.doc.delete(automerge::ROOT, "assets").unwrap();
        legacy_doc.doc.commit();
        let kept = rows_kept(&conn, &path).unwrap().unwrap();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).unwrap();
        save_document(&tx, &path, &mut legacy_doc, 10, None).unwrap();
        keep_rows_at(&tx, &path, kept).unwrap();
        tx.commit().unwrap();
    }
    assert!(!read_document(&conn, &path).unwrap().has_assets_namespace());

    // Read-only load() must succeed without mutating crdt_document.
    let snap_before_load: Vec<u8> = conn.query_row("SELECT snapshot FROM crdt_document WHERE id = 1", [], |r| r.get(0)).unwrap();
    let loaded = load(&conn, &path).unwrap();
    assert_eq!(loaded.lock.asset("art").unwrap().versions.len(), 3);
    assert_eq!(loaded.lock.asset("art").unwrap().text_of(2), Some("shared fox prompt"));
    let snap_after_load: Vec<u8> = conn.query_row("SELECT snapshot FROM crdt_document WHERE id = 1", [], |r| r.get(0)).unwrap();
    assert_eq!(snap_before_load, snap_after_load, "db::load must stay non-mutating");
    assert!(!read_document(&conn, &path).unwrap().has_assets_namespace());

    // First CRDT write (even a box edit that does not touch lock.assets) lazily migrates
    // SQLite lock_assets/versions into ROOT["assets"] with full expanded text.
    let mut edited = changed(&loaded, "updated box words");
    commit(&mut conn, &path, &loaded, &mut edited, &Extra::default(), vec![], || (), || ()).unwrap();
    let migrated_doc = read_document(&conn, &path).unwrap();
    assert!(migrated_doc.has_assets_namespace());
    assert!(integrity(&conn, &path).unwrap().is_empty());

    // Verify v2 stored FULL expanded prompt text in Automerge, independent of v1.
    let after_mig = load(&conn, &path).unwrap();
    let mut purged_v1 = after_mig.clone();
    {
        let asset = Arc::make_mut(&mut purged_v1.lock).asset_mut("art", "image");
        asset.discard(1);
        asset.clear_discarded(None);
    }
    commit(&mut conn, &path, &after_mig, &mut purged_v1, &Extra::default(), vec![], || (), || ()).unwrap();
    let doc_after_purge = read_document(&conn, &path).unwrap();
    let projected = doc_after_purge.project_assets(&BTreeMap::new()).unwrap();
    let art_proj = &projected["art"];
    assert_eq!(art_proj.versions.iter().map(|v| v.number).collect::<Vec<_>>(), vec![2, 3]);
    assert_eq!(art_proj.text_of(2), Some("shared fox prompt"));
    assert_eq!(art_proj.text_of(3), Some("second prompt"));
    assert_eq!(art_proj.numbered, 3);
    assert!(integrity(&conn, &path).unwrap().is_empty());
}
