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

/// Until 2026-12-30 a note could hang on a box: a column more, which counted in the rows' digest.
#[test]
fn a_project_whose_canvas_has_a_column_more_opens_and_saves() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let row = |name: &str, x, collapsed| CardRow { name: name.into(), card: api::calcifer::project::Card { x, y: 20.0, w: Some(240.0), collapsed }, seq: 1, by: "page".into() };
    let mut canvas = BTreeMap::from([("art".to_owned(), row("art", 10.0, false)), ("note".to_owned(), row("note", 400.0, true))]);
    let mut written = Written::default();
    for name in ["art", "note"] {
        written.boxes.push(Boxed { name: name.into(), fields: vec![("text".into(), serde_json::json!(format!("words of {name}")))], ..Default::default() });
    }
    create(&path, &Stored { written: Arc::new(written), canvas: Arc::new(canvas.clone()), ..Default::default() }, &[], &[]).unwrap();
    let mut conn = open(&path).unwrap();
    set_identity(&mut conn, &path, "project-old", "Old", None).unwrap();

    let Kept { mut digest, .. } = rows_kept(&conn, &path).unwrap().unwrap();
    conn.execute_batch("ALTER TABLE canvas ADD COLUMN attached_to TEXT; UPDATE canvas SET attached_to = 'art' WHERE key = 'note';").unwrap();
    for (key, held) in &canvas {
        let now = canvas_row(key, held);
        let mut was = now.to_vec();
        was.insert(7, if key == "note" { Sql::Text("art".into()) } else { Sql::Null });
        digest.flip(CANVAS, &now);
        digest.flip(CANVAS, &was);
    }
    let tx = conn.unchecked_transaction().unwrap();
    keep_rows_at(&tx, &path, Kept { digest, by: "the Cozy before".into() }).unwrap();
    tx.commit().unwrap();
    drop(conn);

    let mut conn = open(&path).unwrap();
    let before = load(&conn, &path).unwrap();
    assert_eq!(*before.canvas, canvas);
    assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());
    canvas.insert("art".into(), row("art", 90.0, false));
    let mut after = Stored { canvas: Arc::new(canvas.clone()), ..before.clone() };
    commit(&mut conn, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
    drop(conn);

    let conn = open(&path).unwrap();
    let again = load(&conn, &path).unwrap();
    assert!(again.rows_held);
    assert_eq!((&*again.canvas, &again.written.boxes), (&canvas, &before.written.boxes));
    assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());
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
    let old = stream(&writer, &path).unwrap().bytes;
    let mut after = changed(&before, "current native words");
    assert!(commit(&mut writer, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap().is_some());
    let appended = stream(&writer, &path).unwrap().bytes;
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
    save_document(&tx, &fresh, &mut native, None).unwrap();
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

    let Stream { bytes: snap_before, heads: heads_before, .. } = stream(&conn, &path).unwrap();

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

    let Stream { bytes: snap_after, heads: heads_after, .. } = stream(&conn, &path).unwrap();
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
        save_document(&tx, &path, &mut legacy_doc, None).unwrap();
        keep_rows_at(&tx, &path, kept).unwrap();
        tx.commit().unwrap();
    }
    assert!(!read_document(&conn, &path).unwrap().has_assets_namespace());

    // Read-only load() must succeed without mutating crdt_document.
    let snap_before_load = stream(&conn, &path).unwrap().bytes;
    let loaded = load(&conn, &path).unwrap();
    assert_eq!(loaded.lock.asset("art").unwrap().versions.len(), 3);
    assert_eq!(loaded.lock.asset("art").unwrap().text_of(2), Some("shared fox prompt"));
    let snap_after_load = stream(&conn, &path).unwrap().bytes;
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

fn count(conn: &Connection, of: &str) -> i64 {
    conn.query_row(&format!("SELECT COUNT(*) FROM {of}"), [], |row| row.get(0)).unwrap()
}

fn edited(conn: &mut Connection, path: &Path, words: &str) -> Stored {
    let before = load(conn, path).unwrap();
    let mut after = changed(&before, words);
    commit(conn, path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
    after
}

/// Words that don't get shorter as they're stored.
fn noise(of: usize, bytes: usize) -> String {
    (0..bytes / 64).map(|n| hex::encode(Sha256::digest([of.to_le_bytes(), n.to_le_bytes()].concat()))).collect()
}

#[test]
fn an_edit_writes_a_row_and_leaves_the_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let mut conn = current(&path);
    edited(&mut conn, &path, &noise(0, 40_000));
    let snapshot = |conn: &Connection| conn.query_row("SELECT format, snapshot, heads FROM crdt_document", [], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?, row.get::<_, String>(2)?))).unwrap();
    let (was, rows) = (snapshot(&conn), count(&conn, "crdt_tail"));
    let mut held = load(&conn, &path).unwrap();
    for n in 1..=5 {
        let mut after = held.clone();
        Arc::make_mut(&mut after.written).boxes[0].fields.push((format!("seed{n}"), serde_json::json!(n)));
        commit(&mut conn, &path, &held, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
        held = after;
    }
    assert_eq!(snapshot(&conn), was);
    assert_eq!(count(&conn, "crdt_tail"), rows + 5);
    let longest: i64 = conn.query_row("SELECT MAX(length(bytes)) FROM (SELECT bytes FROM crdt_tail ORDER BY n DESC LIMIT 5)", [], |row| row.get(0)).unwrap();
    assert!(longest < 2_000, "{longest} bytes for a number in a box");
    assert_eq!(load(&open(&path).unwrap(), &path).unwrap().written, held.written);
    assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());

    // A row that's missing between others is said, and never read as an older project.
    conn.execute("DELETE FROM crdt_tail WHERE n = (SELECT MAX(n) - 1 FROM crdt_tail)", []).unwrap();
    assert!(read_document(&conn, &path).is_err());
}

#[test]
fn an_older_project_stays_as_it_is_until_its_first_edit() {
    for missing in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join(DB);
        let mut conn = current(&path);
        edited(&mut conn, &path, "written before");
        as_whole(&conn, &path);
        conn.execute("INSERT INTO ops (id, seq, at_ms, by, words, edits, changes) VALUES (1, 1, 1, 'page', ?1, '[]', '[]')", [format!("juniper lantern {}", noise(0, 20_000))]).unwrap();
        if missing {
            conn.execute("INSERT INTO crdt_changes (hash, seq, actor, bytes) VALUES (?1, 1, 'x', X'00')", ["ab".repeat(32)]).unwrap();
        }
        let old = stream(&conn, &path).unwrap();
        assert_eq!((old.format, old.added), (WHOLE, old.bytes.len() as i64));
        drop(conn);

        let mut conn = open(&path).unwrap();
        assert_eq!(load(&conn, &path).unwrap().written.boxes[0].fields[0].1, serde_json::json!("written before"));
        assert_eq!(identity(&conn), Some(("project-current".into(), "Current".into())));
        assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());
        assert_eq!((stored_as(&conn).unwrap(), has_table(&conn, "crdt_changes").unwrap(), has_table(&conn, "crdt_tail").unwrap()), (WHOLE, true, false), "read, and nothing else");

        edited(&mut conn, &path, "written since");
        assert_eq!((stored_as(&conn).unwrap(), count(&conn, "crdt_tail")), (TAILED, 1));
        let snapshot: Vec<u8> = conn.query_row("SELECT snapshot FROM crdt_document", [], |row| row.get(0)).unwrap();
        assert!(snapshot == old.bytes, "its document is stored as it was");
        for table in ["crdt_changes", "ops", "run_files", "project_diagnostics", "project_headers", "journal_migrations"] {
            assert!(!has_table(&conn, table).unwrap(), "{table}");
        }
        assert_eq!(has_table(&conn, "crdt_changes_apart").unwrap(), missing);
        assert_eq!(load(&conn, &path).unwrap().written.boxes[0].fields[0].1, serde_json::json!("written since"));
        assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());
        // The words its tables had aren't left in the file.
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
        let file = std::fs::read(&path).unwrap();
        let last = noise(0, 20_000);
        for words in ["juniper lantern", &last[last.len() - 64..]] {
            assert!(!file.windows(words.len()).any(|at| at == words.as_bytes()), "{words}");
        }
    }
}

#[test]
fn an_older_projects_history_and_director_chat_stay_as_its_tables_go() {
    let op = |id: u64, scope: &str| OpRow {
        uid: format!("op-{id}"),
        id,
        at_ms: id as i64,
        by: r#"{"via":"page"}"#.into(),
        words: format!("change {id}"),
        edits: "[]".into(),
        changes: "[]".into(),
        undone: None,
        scope: scope.into(),
    };
    let turn = |id: &str, ord: i64| DirectorTurnRow { box_id: "box-1".into(), turn_id: id.into(), ord, after_id: None, record: format!(r#"{{"question":"{id}"}}"#) };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    let mut conn = current(&path);
    let before = load(&conn, &path).unwrap();
    let mut after = changed(&before, "with a chat");
    let extra = Extra { ops: vec![op(1, "canvas"), op(2, "node:box-1")], director_turns: vec![turn("first", 1), turn("second", 2)], ..Default::default() };
    commit(&mut conn, &path, &before, &mut after, &extra, vec![], || (), || ()).unwrap();
    as_whole(&conn, &path);
    for row in read_document(&conn, &path).unwrap().ops().unwrap() {
        conn.execute("INSERT INTO ops (id, seq, at_ms, by, words, edits, changes, undone, scope) VALUES (?1, 1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)", params![row.id as i64, row.at_ms, row.by, row.words, row.edits, row.changes, row.undone, row.scope]).unwrap();
    }
    drop(conn);

    let mut conn = open(&path).unwrap();
    let before = load(&conn, &path).unwrap();
    let mut after = before.clone();
    let extra = Extra { ops: vec![op(3, "node:box-1")], director_turns: vec![turn("third", 3)], director_turn_ids_gone: vec![("box-1".into(), "first".into())], ..Default::default() };
    commit(&mut conn, &path, &before, &mut after, &extra, vec![], || (), || ()).unwrap();
    assert_eq!((stored_as(&conn).unwrap(), has_table(&conn, "ops").unwrap()), (TAILED, false));
    drop(conn);

    let conn = open(&path).unwrap();
    let doc = read_document(&conn, &path).unwrap();
    let mut ops = doc.ops().unwrap();
    ops.sort_by_key(|row| row.id);
    assert_eq!(ops.iter().map(|row| (row.id, row.words.as_str(), row.scope.as_str())).collect::<Vec<_>>(), [(1, "change 1", "canvas"), (2, "change 2", "node:box-1"), (3, "change 3", "node:box-1")]);
    let turns = vec![turn("second", 2), turn("third", 3)];
    assert_eq!(doc.director_turns().unwrap(), turns);
    assert_eq!(read_director_turns(&conn, &path, "box-1").unwrap(), turns);
    assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());
}

/// A save stops at every page of the log, in the middle of one, or with one of them never written, and the log's copy into the database stops
/// anywhere: the project is as before the save or as after it, and goes on.
#[test]
fn a_save_that_stops_anywhere_is_there_whole_or_not_at_all() {
    for step in ["the first edit of an older project", "an edit", "an edit that writes the document whole first"] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join(DB);
        let log = temp.path().join(WAL);
        let mut conn = current(&path);
        if step.ends_with("whole first") {
            (0..4).for_each(|n| drop(edited(&mut conn, &path, &noise(n, 45_000))));
        }
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
        // The last thing that's sure stands in the log, too.
        edited(&mut conn, &path, "sure");
        if step.starts_with("the first") {
            as_whole(&conn, &path);
        }
        let mut held = load(&conn, &path).unwrap();
        held.crdt = Some(Arc::new(read_document(&conn, &path).unwrap()));
        // Its pages' end: room is made for the log ahead of them.
        let end = |log: &[u8]| {
            let page = 24 + u32::from_be_bytes(log[8..12].try_into().unwrap()) as usize;
            32 + log[32..].chunks_exact(page).take_while(|frame| frame[8..16] == log[16..24]).count() * page
        };
        let sure = end(&std::fs::read(&log).unwrap());
        let mut after = changed(&held, "new");
        commit(&mut conn, &path, &held, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
        let (base, mut whole) = (std::fs::read(&path).unwrap(), std::fs::read(&log).unwrap());
        whole.truncate(end(&whole));
        let page = u32::from_be_bytes(whole[8..12].try_into().unwrap()) as usize;
        assert!(whole.len() > sure, "{step}");

        let lost = tempfile::tempdir().unwrap();
        let at = lost.path().join(DB);
        let mut seen: Vec<(String, i64, String)> = vec![];
        let mut found = |base: &[u8], log: &[u8]| {
            let _ = std::fs::remove_file(lost.path().join("project.db-shm"));
            std::fs::write(&at, base).unwrap();
            std::fs::write(lost.path().join(WAL), log).unwrap();
            let mut conn = open(&at).unwrap();
            let words: String = conn.query_row("SELECT value FROM fields WHERE field = 'prompt'", [], |row| row.get(0)).unwrap();
            let stands = stream(&conn, &at).unwrap();
            let tables: String = conn.query_row("SELECT group_concat(name) FROM (SELECT name FROM sqlite_schema ORDER BY name)", [], |row| row.get(0)).unwrap();
            let state = (words.clone(), stands.format, hex::encode(Sha256::digest([stands.bytes.as_slice(), tables.as_bytes()].concat())));
            assert_eq!(conn.query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0)).unwrap(), "ok", "{step}");
            if !seen.contains(&state) {
                assert_eq!(load(&conn, &at).unwrap().written.boxes[0].fields[0].1.to_string(), words, "{step}");
                assert_eq!(integrity(&conn, &at).unwrap(), Vec::<String>::new(), "{step}");
                edited(&mut conn, &at, "goes on");
                assert_eq!(load(&conn, &at).unwrap().written.boxes[0].fields[0].1, serde_json::json!("goes on"), "{step}");
                assert_eq!(integrity(&conn, &at).unwrap(), Vec::<String>::new(), "{step}");
                seen.push(state);
            }
            words
        };
        // The first page that ends the last save. It may stand there again, to fill a sector.
        let ends = |at: usize| whole[at + 4..at + 8] != [0; 4];
        let mut last = whole.len() - 24 - page;
        while last > sure && ends(last - 24 - page) {
            last -= 24 + page;
        }
        assert!(ends(last), "{step}");
        for from in (sure..whole.len()).step_by(24 + page) {
            let says = |there: bool| if there { "\"new\"" } else { "\"sure\"" };
            for more in [0, 12, 24, 24 + page / 2] {
                assert_eq!(found(&base, &whole[..from + more]), says(from > last), "{step}: {} of {}", from + more, whole.len());
            }
            let mut holed = whole.clone();
            holed[from..from + 24 + page].fill(0);
            assert_eq!(found(&base, &holed), says(from > last), "{step}: without the page at {from}");
        }
        assert_eq!(found(&base, &whole), "\"new\"", "{step}");
        // The log's copy into the database.
        conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |_| Ok(())).unwrap();
        let copied = std::fs::read(&path).unwrap();
        for to in (0..=copied.len()).step_by(page) {
            let half = [&copied[..to], base.get(to..).unwrap_or_default()].concat();
            assert_eq!(found(&half, &whole), "\"new\"", "{step}: {to} of {} copied", copied.len());
        }
        // Before, after, and between them the document written whole.
        assert_eq!(seen.len(), if step.ends_with("whole first") { 3 } else { 2 }, "{step}: {seen:?}");
    }
}

#[test]
fn a_long_tail_is_written_whole_at_the_first_edit_after_it_was_read() {
    for old in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join(DB);
        let mut conn = current(&path);
        let mut held = edited(&mut conn, &path, "short");
        for n in 0..4 {
            let mut after = changed(&held, &noise(n, 45_000));
            commit(&mut conn, &path, &held, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
            held = after;
        }
        assert!(count(&conn, "crdt_tail") >= 5, "none in the middle of the work");
        if old {
            as_whole(&conn, &path);
        }
        let long = stream(&conn, &path).unwrap();
        assert!(long.added > FOLD, "{}", long.added);
        let heads = held.heads.clone();
        drop(conn);

        let mut conn = open(&path).unwrap();
        let mut before = load(&conn, &path).unwrap();
        before.crdt = Some(Arc::new(read_document(&conn, &path).unwrap()));
        // Somebody else is writing: it stays as it is, and nobody waited.
        let other = open(&path).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert!(fold(&conn, &path, before.crdt.as_deref().unwrap()).is_err());
        other.execute_batch("ROLLBACK").unwrap();
        assert!(stream(&conn, &path).unwrap().bytes == long.bytes);
        // Nor is it written whole where there's only room for the edit, which goes on. (What an older project drops makes room.)
        if !old {
            let full = temp.path().join("full.db");
            conn.execute("VACUUM INTO ?1", [full.to_str().unwrap()]).unwrap();
            let mut tight = open(&full).unwrap();
            let pages: i64 = tight.pragma_query_value(None, "page_count", |row| row.get(0)).unwrap();
            tight.pragma_update(None, "max_page_count", pages + 8).unwrap();
            let mut after = changed(&before, "with little room");
            commit(&mut tight, &full, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
            let now = stream(&tight, &full).unwrap();
            assert!(now.bytes.starts_with(&long.bytes) && now.bytes.len() > long.bytes.len());
            assert_eq!(load(&tight, &full).unwrap().written, after.written);
        }

        // What isn't an edit of it leaves it alone, too.
        let mut after = before.clone();
        Arc::make_mut(&mut after.lock).asset_mut("art", "image").numbered = 7;
        commit(&mut conn, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
        assert!(stream(&conn, &path).unwrap().bytes == long.bytes);
        before = after;

        let mut after = changed(&before, "after the opening");
        commit(&mut conn, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
        let now = stream(&conn, &path).unwrap();
        assert_eq!((now.format, count(&conn, "crdt_tail")), (TAILED, 1));
        assert!(now.added < 10_000, "{}", now.added);
        assert_eq!(after.crdt.as_deref().unwrap().added, 0);
        let mut doc = read_document(&conn, &path).unwrap();
        assert!(doc.has(&heads), "with all that was written before");
        assert_eq!(load(&conn, &path).unwrap().written, after.written);
        assert_eq!(integrity(&conn, &path).unwrap(), Vec::<String>::new());
    }
}

/// The pages of `path` once all of its log is in it, as a database without one.
fn pages(conn: &Connection, path: &Path) -> Vec<Vec<u8>> {
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
    let mut all = std::fs::read(path).unwrap();
    all[18..20].fill(1);
    all.chunks(4096).map(<[u8]>::to_vec).collect()
}

/// Whatever part of an edit a database has: it agrees with itself only if that's all of the edit or none, as far as anything of the project
/// says. And it stands only without any of it, as a page of `meta` or the document is one in which nothing need show.
#[test]
fn a_part_of_an_edit_shows() {
    let temp = tempfile::tempdir().unwrap();
    let (path, part) = (temp.path().join(DB), temp.path().join("part.db"));
    let mut conn = current(&path);
    fn boxed(n: usize) -> Boxed {
        Boxed { id: format!("box-{n}"), name: format!("note_{n}"), fields: vec![("text".into(), serde_json::json!(format!("Part {n} of the harbour. ").repeat(n % 9 + 1)))], ..Default::default() }
    }
    let save = |conn: &mut Connection, change: &dyn Fn(&mut Stored)| {
        let before = load(conn, &path).unwrap();
        let mut after = before.clone();
        change(&mut after);
        commit(conn, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
    };
    save(&mut conn, &|after| Arc::make_mut(&mut after.written).boxes.extend((0..150).map(boxed)));
    for n in 0..5 {
        save(&mut conn, &|after| Arc::make_mut(&mut after.written).boxes[n * 20].fields[0].1 = serde_json::json!(format!("draft {n}")));
    }
    type Change = dyn Fn(&mut Stored);
    let changes: [&Change; 5] = [
        &|after| Arc::make_mut(&mut after.written).boxes[70].fields[0].1 = serde_json::json!("The crane turns."),
        &|after| Arc::make_mut(&mut after.written).boxes[70].fields[0].1 = serde_json::json!("The tide comes in. ".repeat(500)),
        &|after| Arc::make_mut(&mut after.written).boxes.push(boxed(200)),
        &|after| drop(Arc::make_mut(&mut after.written).boxes.pop()),
        &|after| Arc::make_mut(&mut after.written).boxes[70].name = "quay".into(),
    ];
    let said = |conn: &Connection| {
        let rows = |table: &str| {
            let mut rows = conn.prepare(&format!("SELECT * FROM {table} ORDER BY 1, 2")).unwrap();
            let columns = rows.column_count();
            let rows = rows.query_map([], |row| (0..columns).map(|at| row.get::<_, Sql>(at)).collect::<rusqlite::Result<Vec<_>>>()).unwrap();
            format!("{:?}", rows.collect::<Vec<_>>())
        };
        ["meta", HEAD, BOXES, FIELDS, CANVAS, "crdt_document", "crdt_tail"].map(rows)
    };
    for (kind, change) in changes.into_iter().enumerate() {
        let was = (pages(&conn, &path), said(&conn));
        save(&mut conn, change);
        let log = std::fs::read(temp.path().join("project.db-wal")).unwrap();
        for frame in log[32..].chunks_exact(4096 + 24).take_while(|frame| frame[8..16] == log[16..24]) {
            let number = u32::from_be_bytes(frame[..4].try_into().unwrap()) as usize;
            assert!(number == 1 || was.0.get(number - 1).is_none_or(|page| page[..] != frame[24..]), "edit {kind} writes page {number} as it was");
        }
        let is = (pages(&conn, &path), said(&conn));
        let changed: Vec<_> = (0..was.0.len().max(is.0.len())).filter(|at| was.0.get(*at) != is.0.get(*at)).collect();
        assert!((3..=14).contains(&changed.len()), "edit {kind}: {changed:?}");
        let mut stood = 0;
        for some in 0..1_usize << changed.len() {
            let copied: Vec<_> = changed.iter().enumerate().filter(|(bit, _)| some >> bit & 1 == 1).map(|(_, at)| *at).filter(|at| *at < is.0.len()).collect();
            let mut mix = was.0.clone();
            for at in &copied {
                mix.resize(mix.len().max(at + 1), vec![0; 4096]);
                mix[*at] = is.0[*at].clone();
            }
            std::fs::write(&part, mix.concat()).unwrap();
            let left = Connection::open(&part).unwrap();
            let has: Vec<_> = copied.iter().map(|at| *at as u32 + 1).collect();
            let (agrees, stands) = (agrees(&left, &part).unwrap_or(false), stands(&left, &has, &part).unwrap_or(false));
            if agrees {
                stood += 1;
                let now = said(&left);
                assert!(now == was.1 || now == is.1, "edit {kind} with pages {has:?} of {changed:?}");
                assert!(!stands || now == was.1, "edit {kind} stands with pages {has:?} of {changed:?}");
            }
            assert!(agrees || !stands);
            assert!(!has.is_empty() || stands, "edit {kind}: not even before it");
        }
        assert!(stood >= 2, "edit {kind}: neither before nor after it");
    }
}

/// The check of a project with a box of several megabytes sorts it in memory, not in a file.
#[cfg(target_os = "linux")]
#[test]
fn a_large_box_is_sorted_in_memory() {
    use rustix::fs::inotify::{CreateFlags, Reader, WatchFlags, add_watch, init};
    const FIXTURE: &str = "COZY_SORT_FIXTURE";
    // Where SQLite puts its temporary files is one process's: of its own here.
    let Some(dir) = std::env::var_os(FIXTURE).map(std::path::PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("temporary")).unwrap();
        let ran = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", "project::db::tests::a_large_box_is_sorted_in_memory", "--nocapture"])
            .env(FIXTURE, dir.path()).env("SQLITE_TMPDIR", dir.path().join("temporary")).output().unwrap();
        assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stderr));
        return;
    };
    let path = dir.join(DB);
    let mut conn = current(&path);
    let before = load(&conn, &path).unwrap();
    let mut after = before.clone();
    Arc::make_mut(&mut after.written).boxes[0].fields = ["prompt", "description", "text"].map(|field| (field.into(), serde_json::json!("harbour ".repeat(200_000)))).into();
    commit(&mut conn, &path, &before, &mut after, &Extra::default(), vec![], || (), || ()).unwrap();
    let seen = init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC).unwrap();
    add_watch(&seen, dir.join("temporary"), WatchFlags::CREATE | WatchFlags::MODIFY).unwrap();
    let written = || Reader::new(&seen, &mut [std::mem::MaybeUninit::uninit(); 4096]).next().is_ok();
    assert!(integrity(&connect(&path, true).unwrap(), &path).unwrap().is_empty());
    assert!(!written());
    std::fs::write(dir.join("temporary").join("seen"), "").unwrap();
    assert!(written());
}

#[test]
fn of_two_that_make_a_projects_secret_at_once_one_does() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(DB);
    drop(current(&path));
    let (path, start) = (&path, &std::sync::Barrier::new(8));
    let made: std::collections::BTreeSet<[u8; 32]> = std::thread::scope(|scope| {
        let each: Vec<_> = (0..8).map(|_| scope.spawn(move || {
            let mut conn = open(path).unwrap();
            conn.busy_timeout(std::time::Duration::from_secs(10)).unwrap();
            start.wait();
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).unwrap();
            let secret = make_store_secret(&tx, "project-current").unwrap();
            tx.commit().unwrap();
            *secret
        })).collect();
        each.into_iter().map(|one| one.join().unwrap()).collect()
    });
    assert_eq!(made.len(), 1);

    // Another project's is never replaced, nor taken for none.
    let mut conn = open(path).unwrap();
    let kept = |conn: &Connection| meta(conn, "store_secret");
    let before = kept(&conn);
    let tx = conn.transaction().unwrap();
    assert!(store_secret(&tx, "project-another").is_err() && make_store_secret(&tx, "project-another").is_err());
    tx.commit().unwrap();
    assert!(before.is_some() && kept(&conn) == before);
    // Renamed, it keeps it. A copy, which gets another id, has its original's no more.
    let id = identity(&conn).unwrap().0;
    set_identity(&mut conn, path, &id, "renamed", None).unwrap();
    assert_eq!(kept(&conn), before);
    set_identity(&mut conn, path, "project-another", "copy", None).unwrap();
    assert_eq!(kept(&conn), None);
}

/// `ROWS_FORM` changes with what a build reads in a document, or a later one would take rows for all there is that lack what it knows: here
/// each kind of thing a project holds is read, with something unknown in each, a value and a draft changed twice at once, two takes of one number, and a
/// deleted box with a take that's gone for good and one that can't be read.
#[test]
fn the_rows_form_is_what_a_document_reads_as() {
    use automerge::{ActorId, AutoCommit, ObjId, ObjType, ROOT, ReadDoc as _};
    fn put(doc: &mut AutoCommit, within: &ObjId, key: &str, value: &serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                let made = doc.put_object(within, key, ObjType::Map).unwrap();
                map.iter().for_each(|(key, value)| put(doc, &made, key, value));
            }
            serde_json::Value::Array(items) => {
                let made = doc.put_object(within, key, ObjType::List).unwrap();
                items.iter().enumerate().for_each(|(at, item)| doc.insert(&made, at, item.as_str().unwrap()).unwrap());
            }
            serde_json::Value::String(text) => doc.put(within, key, text.as_str()).unwrap(),
            serde_json::Value::Bool(is) => doc.put(within, key, *is).unwrap(),
            other => doc.put(within, key, other.as_i64().unwrap()).unwrap(),
        }
    }
    let temp = tempfile::tempdir().unwrap();
    super::super::newer_tests::full(temp.path());
    super::super::newer_tests::new_everywhere(temp.path());
    let path = temp.path().join(DB);
    let conn = open(&path).unwrap();
    let mut here = read_document(&conn, &path).unwrap().doc.with_actor(ActorId::from(&[1u8][..]));
    let sha = |digit: &str| format!("sha256:{}", digit.repeat(64));
    let assets = here.get(ROOT, "assets").unwrap().unwrap().1;
    put(&mut here, &assets, "box-9", &serde_json::json!({
        "present": true, "name": "mooring", "kind": "image", "deleted_ms": 5, "held": sha("7"), "held_media": [sha("8")], "purged_media": [sha("9")],
        "versions": {
            "take-7": {"original_number": 1, "files": {"still-1": sha("7")}, "execution_ms": 3},
            "take-8": {"original_number": 2, "files": {"still-1": sha("9")}, "purged": true},
            "take-9": {"original_number": 2, "files": ["in another shape"]},
        },
    }));
    let within = |doc: &AutoCommit, path: &[&str]| path.iter().fold(ROOT, |held, key| doc.get(&held, *key).unwrap().unwrap().1);
    let fields = within(&here, &["boxes", "box-1", "fields"]);
    let draft = |number: i64| serde_json::json!({"number": number, "at_ms": 7, "tool": "painter/image", "fields": {"prompt": "A lamp at noon", "from_a_newer_cozy": true}});
    put(&mut here, &fields, "drafts", &serde_json::json!({"open": "draft-2", "kept": {"draft-1": draft(3), "draft-2": draft(4)}}));
    let mut there = here.fork().with_actor(ActorId::from(&[2u8][..]));
    for (doc, tone) in [(&mut here, "warm"), (&mut there, "dim")] {
        let (take, draft) = (within(doc, &["assets", "box-1", "versions", "take-2"]), within(doc, &["boxes", "box-1", "fields", "drafts", "kept", "draft-1", "fields"]));
        doc.put(&fields, "tone-1", tone).unwrap();
        doc.put(&take, "original_number", 1).unwrap();
        doc.put(&draft, "prompt", tone).unwrap();
    }
    here.merge(&mut there).unwrap();
    set_document(&conn, &mut here);
    conn.execute("DELETE FROM meta WHERE key = ?1", [ROWS_AT]).unwrap();

    let read = load(&conn, &path).unwrap();
    assert!(!read.conflicts.is_empty() && read.lock.assets["lantern"].discarded[0].number == 2, "{:?}", read.conflicts);
    let (deleted, mooring) = read.lock.assets.iter().find(|(_, held)| held.id == "box-9").unwrap();
    assert!(deleted.contains(TOMBSTONE) && mooring.versions.len() == 1 && mooring.unread[0].number == 3, "{deleted}: {mooring:?}");
    let tx = conn.unchecked_transaction().unwrap();
    all_rows(&tx, &path, &read).unwrap();
    // What can't be read isn't in a record.
    let unread: Vec<_> = read.lock.assets.values().flat_map(|held| &held.unread).map(|take| (&take.id, take.number, take.discarded, &take.hashes)).collect();
    assert!(unread.len() == 1, "all but take-9 can be read: {unread:?}");
    let mut said = format!("{:?}\n{}\n{unread:?}\n", read.conflicts, json(&read.lock.assets));
    for table in [HEAD, BOXES, FIELDS, CANVAS] {
        let mut rows = tx.prepare(&format!("SELECT * FROM {table} ORDER BY 1, 2")).unwrap();
        said += &format!("{table} {:?}\n", rows.column_names().collect::<Vec<_>>());
        let columns = rows.column_count();
        for row in rows.query_map([], |row| (0..columns).map(|at| row.get::<_, Sql>(at)).collect::<rusqlite::Result<Vec<_>>>()).unwrap() {
            said += &format!("{:?}\n", row.unwrap());
        }
    }
    assert!(said.contains("draft-1"));
    let form = &hex::encode(Sha256::digest(&said))[..16];
    assert_eq!(ROWS_FORM, form, "what a document reads as has changed: write this into ROWS_FORM. It read:\n{said}");
}
