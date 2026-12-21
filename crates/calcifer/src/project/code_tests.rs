use super::*;

#[test]
fn public_codes_preserve_current_identity_and_lookup() {
    let root = tempfile::tempdir().unwrap();
    let home_dir = root.path().join("home");
    std::fs::create_dir_all(&home_dir).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "project::code_tests::public_code_fixture", "--nocapture"])
        .env("COZY_PROJECT_CODE_ROOT", root.path())
        .env("HOME", &home_dir)
        .env("USERPROFILE", &home_dir)
        .env("LOCALAPPDATA", &home_dir)
        .output().unwrap();
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_code_fixture() {
    let Some(root) = std::env::var_os("COZY_PROJECT_CODE_ROOT").map(PathBuf::from) else { return };
    let home = platform::paths::Home::under(&root.join("cozy"));
    home.open().unwrap();
    std::fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config { hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
    let machines = crate::machines::Machines::start(calcifer.clone(), home, &root, &config);
    let api = crate::api::Api::new(calcifer, machines, "project-code-fixture");
    let dir = root.join("current");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join(db::DB);
    db::create(&path, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    let mut conn = db::open(&path).unwrap();
    let id = "project-native-kept-id".to_owned();
    db::set_identity(&mut conn, &path, &id, "Current", None).unwrap();
    let unsupported = root.join("unsupported");
    std::fs::create_dir(&unsupported).unwrap();
    let unsupported_id = "project-unsupported".to_owned();
    rusqlite::Connection::open(unsupported.join(db::DB)).unwrap()
        .pragma_update(None, "user_version", 9999).unwrap();
    api.calcifer.store().write(|tx| {
        tx.execute("INSERT INTO projects (id, path, used_at_ms) VALUES (?1, ?2, 42)", rusqlite::params![id, dir.to_string_lossy()])?;
        tx.execute("INSERT INTO projects (id, path, used_at_ms) VALUES (?1, ?2, 43)", rusqlite::params![unsupported_id, unsupported.to_string_lossy()])?;
        Ok(())
    }).unwrap();

    // Listing assigns every project a code, its only address (cl-1171): one whose DB is unsupported too.
    let listed = indexed(&api).unwrap();
    assert_eq!(listed.len(), 2);
    let current = listed.iter().find(|entry| entry.id == id).unwrap();
    let code = current.code.clone();
    assert_eq!(code::parse(&code), Some(code.clone()));
    assert_eq!(current.used_at_ms, 42);
    let unsupported_code = listed.iter().find(|entry| entry.id == unsupported_id).unwrap().code.clone();
    assert_eq!(code::parse(&unsupported_code), Some(unsupported_code.clone()));
    assert_eq!(known(&api, &unsupported_id).unwrap().path, unsupported);
    let refusal = api.projects.get(&api, &unsupported_id).err().expect("unsupported DB is refused when opened");
    assert_eq!(refusal.0.code, "project_db_version");
    assert_eq!(db::identity(&conn), Some((id.clone(), "Current".into())));
    assert_eq!(db::meta(&conn, "code"), Some(code.clone()));
    // `identify` preserves the native id and code while adopting the folder's name (cl-1097).
    let identified = identify(&api, &dir).unwrap();
    assert_eq!((identified.id, identified.name, identified.code), (id.clone(), "current".into(), code.clone()));
    assert_eq!(identify(&api, &dir).unwrap().code, code);
    db::set_meta(&conn, &path, "code", None).unwrap();
    assert_eq!(identify(&api, &dir).unwrap().code, code);
    assert_eq!(db::meta(&conn, "code"), Some(code.clone()));
    assert_eq!(known(&api, &code.to_ascii_lowercase()).unwrap().id, id);
    assert_eq!(known(&api, "current").unwrap().id, id);
    assert_eq!(named(&api, dir.to_str().unwrap()).unwrap(), dir);

    // A code remains authoritative when another project's display name is identical.
    let other = root.join("other");
    std::fs::create_dir(&other).unwrap();
    made_new(&api, &other, &code, false).unwrap();
    let Identified { id: other_id, code: other_code, .. } = identify(&api, &other).unwrap();
    assert_ne!(other_code, code);
    assert_eq!(known(&api, &code).unwrap().id, id);
    assert_eq!(known(&api, &other_id).unwrap().id, other_id);

    // All API records carry the public code while their id stays canonical.
    assert_eq!(opened(id.clone(), code.clone(), String::new(), &dir).code, code);
    let project = api.projects.get(&api, &code).unwrap();
    let state = model::of(&api, &project).await.unwrap().state(&project, true);
    assert_eq!(state.id, id);
    assert_eq!(state.code, code);
    let Json(listed) = list(State(api.clone()), Query(Page { limit: None, before: None })).await.unwrap();
    assert_eq!(listed.projects.iter().find(|entry| entry.id == id).unwrap().code, code);
    drop(project);

    // A copied database gets a new identity and code without changing the source.
    let copy = root.join("copy");
    std::fs::create_dir(&copy).unwrap();
    let copy_path = copy.join(db::DB);
    db::create(&copy_path, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    db::set_identity(&mut db::open(&copy_path).unwrap(), &copy_path, &id, "Current", Some(&code)).unwrap();
    let Identified { id: copy_id, code: copy_code, .. } = identify(&api, &copy).unwrap();
    assert_ne!(copy_id, id);
    assert_ne!(copy_code, code);
    assert_eq!(db::meta(&conn, "code"), Some(code));
}

#[test]
fn project_runs_refuses_old_schema_while_healthy_project_lists() {
    let root = tempfile::tempdir().unwrap();
    let home_dir = root.path().join("home");
    std::fs::create_dir_all(&home_dir).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "project::code_tests::project_runs_old_schema_fixture", "--nocapture"])
        .env("COZY_PROJECT_RUNS_ROOT", root.path())
        .env("HOME", &home_dir)
        .env("USERPROFILE", &home_dir)
        .env("LOCALAPPDATA", &home_dir)
        .output().unwrap();
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn project_runs_old_schema_fixture() {
    let Some(root) = std::env::var_os("COZY_PROJECT_RUNS_ROOT").map(PathBuf::from) else { return };
    let home = platform::paths::Home::under(&root.join("cozy"));
    home.open().unwrap();
    std::fs::create_dir_all(home.calcifer()).unwrap();
    let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
    let config = api::config::Config { hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
    let machines = crate::machines::Machines::start(calcifer.clone(), home, &root, &config);
    let api = crate::api::Api::new(calcifer, machines, "project-runs-old-schema-fixture");

    // Register a healthy current-schema project with one recorded run.
    let healthy_dir = root.join("healthy");
    std::fs::create_dir(&healthy_dir).unwrap();
    let healthy_db = healthy_dir.join(db::DB);
    db::create(&healthy_db, &db::Stored { written: written::Written::default().into(), ..Default::default() }, &[], &[]).unwrap();
    let healthy_id = "project-healthy".to_owned();
    let mut healthy_conn = db::open(&healthy_db).unwrap();
    db::set_identity(&mut healthy_conn, &healthy_db, &healthy_id, "Healthy", None).unwrap();
    drop(healthy_conn);

    // Register an older-schema (user_version = 1) project alongside it in state.db.
    let old_dir = root.join("old-schema");
    std::fs::create_dir(&old_dir).unwrap();
    let old_id = "project-old-schema".to_owned();
    rusqlite::Connection::open(old_dir.join(db::DB)).unwrap()
        .pragma_update(None, "user_version", 1).unwrap();

    api.calcifer.store().write(|tx| {
        tx.execute("INSERT INTO projects (id, path, used_at_ms) VALUES (?1, ?2, 100)", rusqlite::params![healthy_id, healthy_dir.to_string_lossy()])?;
        tx.execute("INSERT INTO projects (id, path, used_at_ms) VALUES (?1, ?2, 101)", rusqlite::params![old_id, old_dir.to_string_lossy()])?;
        Ok(())
    }).unwrap();

    let store = api.projects.store(&api, &healthy_id).await.unwrap();
    let run_id = api::ids::RunId::mint([7u8; 12]);
    crate::store::RunStore::Project(store).submit("test-key", "test-digest", crate::store::NewRun {
        project: Some(healthy_id.clone()),
        id: run_id.clone(),
        kind: api::calcifer::Kind::Call,
        target: "test/echo".into(),
        hub: None,
        machine: None,
        pinned: false,
        spec: api::machine::RunSpec::default(),
        out_dir: super::landing(&healthy_dir),
        warnings: vec![],
        inputs: vec![],
        wants: None,
        agreed: None,
        stays: vec![],
        batch: String::new(),
        job: None,
        task: crate::store::Task::None,
    }).unwrap();

    // Global project listing succeeds even with an older-schema project in state.db.
    let Json(listed) = list(State(api.clone()), Query(Page { limit: None, before: None })).await.unwrap();
    assert!(listed.projects.iter().any(|p| p.id == healthy_id));
    assert!(listed.projects.iter().any(|p| p.id == old_id));

    // Listing runs of the healthy project succeeds and returns its run.
    let Json(healthy_runs) = crate::api::project_list(
        State(api.clone()),
        Path(healthy_id.clone()),
        Ok(Query(crate::api::Listing::default())),
    ).await.unwrap();
    assert_eq!(healthy_runs.runs.len(), 1);
    assert_eq!(healthy_runs.runs[0].id, run_id);

    // Direct single-project access to the old-schema project still fails loudly with project_db_version.
    let refusal = crate::api::project_list(
        State(api.clone()),
        Path(old_id.clone()),
        Ok(Query(crate::api::Listing::default())),
    ).await.err().expect("old-schema project must refuse direct run listing");
    assert_eq!(refusal.0.code, "project_db_version");
    assert_eq!(refusal.0.kind, api::error::Kind::Validation);
    assert_eq!(refusal.0.http_status(), 400);
}
